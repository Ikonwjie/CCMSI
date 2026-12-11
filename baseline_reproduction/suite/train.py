import argparse
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig
from suite.configuration import ROOT, DATASETS, comparison_config
from suite.data import load_data
from suite.provenance import implementation_sha256, pretrained_hashes


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(True, warn_only=True)


def make_model(case, training_data, checkpoint_dir):
    from baselines.adapter import make_model as make_paper_baseline
    return make_paper_baseline(case, training_data, checkpoint_dir)


def configure_trainable(model, case, epoch=0):
    if not hasattr(model, "set_train_stage"):
        return
    protocol = case["train_protocol"]
    if protocol == "legacy_late_unfreeze":
        stage = "adapter_warmup" if epoch < case["freeze_epochs"] else "late_unfreeze"
        model.set_train_stage(stage, unfreeze_last_n=case["unfreeze_last_n"])
    elif protocol == "frozen_attention_ffn_train_norm":
        model.set_train_stage("adapter_warmup", unfreeze_last_n=0)
        for block in model.gpt_blocks:
            for module in block.modules():
                if isinstance(module, nn.LayerNorm) or module.__class__.__name__.endswith("RMSNorm"):
                    for parameter in module.parameters(recurse=False):
                        parameter.requires_grad_(True)
        for parameter in model.ln_f.parameters():
            parameter.requires_grad_(True)
        if hasattr(model,"backbone_embedding_norm"):
            for parameter in model.backbone_embedding_norm.parameters():
                parameter.requires_grad_(True)
    else:
        raise ValueError(f"Unknown train_protocol {protocol}")


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {name: p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for name,p in model.named_parameters():
            if p.requires_grad:
                if name not in self.shadow:
                    self.shadow[name] = p.detach().clone()
                else:
                    self.shadow[name].lerp_(p.detach(), 1-self.decay)

    @contextmanager
    def applied(self, model):
        backup = {}
        with torch.no_grad():
            for name,p in model.named_parameters():
                if name in self.shadow:
                    backup[name] = p.detach().clone()
                    p.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name,p in model.named_parameters():
                    if name in backup:
                        p.copy_(backup[name])


class NoEMA:


    def update(self, model):
        return None

    @contextmanager
    def applied(self, model):
        yield


def evaluate(model, loader, dataset, case, device, save_path=None, apply_test_noise=False):
    model.eval()
    totals = {k: 0.0 for k in ("sq","abs","raw_sq","raw_abs","window_sq","window_abs","smape","mape","mase")}
    count, offset, mase_count, mase_undefined_series = 0, 0, 0, 0
    predictions, targets = [], []
    is_m4 = case["dataset"] == "M4"
    scaler = getattr(dataset, "scaler", None)
    scale = torch.tensor(np.asarray(scaler.scale_),device=device,dtype=torch.float32).view(1,1,-1) if scaler is not None else 1.0
    with torch.no_grad():
        for index,batch in enumerate(loader):
            x,y,x_mark,y_mask = batch
            x = x.float().to(device)
            if apply_test_noise:
                from suite.input_noise import add_input_noise
                x = add_input_noise(x, case.get("test_noise_factor", 0.0), case.get("test_noise_seed", 2026), offset)
            true = y[:, -case["pred_len"]:].float().to(device)
            group_size = case.get("zero_shot_group_size", x.shape[-1])
            if group_size <= 0 or x.shape[-1] % group_size:
                raise ValueError("Target channels must be divisible by the source channel count")
            group_predictions = []
            for group in x.split(group_size, dim=-1):
                if case["model"] == "ccmsi":
                    prediction = model(group, mode="eval")
                else:
                    marks_enc = None if is_m4 else x_mark.float().to(device)
                    marks_dec = None if is_m4 else y_mask.float().to(device)
                    prediction = model(group, mode="eval", x_mark_enc=marks_enc, x_mark_dec=marks_dec)
                group_predictions.append(prediction[0] if isinstance(prediction, tuple) else prediction)
            pred = torch.cat(group_predictions, dim=-1)
            if pred.shape != true.shape or not torch.isfinite(pred).all():
                raise RuntimeError(f"Invalid predictions: {pred.shape} vs {true.shape}, finite={torch.isfinite(pred).all().item()}")
            mask = y_mask[:, -case["pred_len"]:].float().to(device) if is_m4 else torch.ones_like(true)
            error = pred - true
            valid = float(mask.sum().item())
            totals["sq"] += float((error.square()*mask).sum().item())
            totals["abs"] += float((error.abs()*mask).sum().item())
            totals["raw_sq"] += float(((error*scale).square()*mask).sum().item())
            totals["raw_abs"] += float(((error*scale).abs()*mask).sum().item())
            window_scale = x.std(dim=1,keepdim=True,unbiased=False).clamp_min(1e-5)
            totals["window_sq"] += float(((error/window_scale).square()*mask).sum().item())
            totals["window_abs"] += float(((error/window_scale).abs()*mask).sum().item())
            if is_m4:
                totals["smape"] += float((200*error.abs()/(pred.abs()+true.abs()).clamp_min(1e-8)*mask).sum().item())
                totals["mape"] += float((100*error.abs()/true.abs().clamp_min(1e-8)*mask).sum().item())
                series = dataset.train_timeseries[offset:offset+len(x)]
                lag = int(case["seasonal_period"])
                denominators = []
                for history in series:
                    history = np.asarray(history,dtype=float)
                    denominators.append(float(np.abs(history[lag:]-history[:-lag]).mean()) if len(history)>lag else 0.0)
                denom = torch.tensor(denominators,device=device,dtype=error.dtype).view(-1,1,1)

                eligible = (denom > 0).to(error.dtype)
                mase_undefined_series += int((denom <= 0).sum().item())
                mase_mask = mask * eligible
                mase_count += float(mase_mask.sum().item())
                totals["mase"] += float((error.abs()/denom.clamp_min(1e-8)*mase_mask).sum().item())
            count += valid
            offset += len(x)
            if save_path:
                predictions.append(pred.cpu().numpy())
                targets.append(true.cpu().numpy())
    if count == 0:
        raise ValueError("No valid evaluation targets")
    metrics = {"mse": totals["sq"]/count, "mae": totals["abs"]/count,
               "raw_mse": totals["raw_sq"]/count,"raw_mae": totals["raw_abs"]/count,
               "window_scaled_mse": totals["window_sq"]/count,"window_scaled_mae": totals["window_abs"]/count}
    if is_m4:
        metrics.update({name:totals[name]/count for name in ("smape","mape")})
        if mase_count:
            metrics["mase"] = totals["mase"]/mase_count
    if save_path:
        np.savez_compressed(save_path,pred=np.concatenate(predictions),true=np.concatenate(targets))
    metadata = {"evaluated_elements":int(count),"evaluated_samples":offset}
    if is_m4:
        metadata.update(mase_evaluated_elements=int(mase_count),mase_undefined_series=mase_undefined_series,
                        mase_undefined_policy="excluded from MASE only; report coverage",owa="not computed without Naive2")
    return metrics, metadata


def training_loss(pred, target, mask, case):
    if case["task_loss"] == "smape":
        return (200*(pred-target).abs()/(pred.abs()+target.abs()).clamp_min(1e-8)*mask).sum()/mask.sum().clamp_min(1)
    return (pred-target).square().mean()


def train_weather_timellm_accumulated_batch(model, optimizer, x, target, target_mask,
                                           marks_enc, marks_dec, case, epoch, index):

    microbatch_size = case.get("microbatch_size")
    if (case["model"] != "timellm" or case["dataset"] != "Weather" or
            case["batch_size"] != 16 or type(microbatch_size) is not int or
            microbatch_size != 8):
        raise ValueError("Microbatch accumulation is restricted to Time-LLM Weather, batch=16/microbatch=8")
    if x.shape[0] != target.shape[0] or x.shape[0] != target_mask.shape[0]:
        raise ValueError("Effective-batch tensors have inconsistent sample counts")
    from baselines.adapter import task_loss as baseline_task_loss
    optimizer.zero_grad(set_to_none=True)
    batch_loss = 0.0
    batch_size = x.shape[0]
    for start in range(0, batch_size, microbatch_size):
        end = min(start + microbatch_size, batch_size)
        pred, auxiliary = model(x[start:end], mode="train",
                                x_mark_enc=marks_enc[start:end], x_mark_dec=marks_dec[start:end])
        task_objective = baseline_task_loss(pred, target[start:end], target_mask[start:end], case)


        loss = (task_objective + auxiliary) * ((end-start) / batch_size)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss at epoch {epoch+1}, batch {index}, microbatch {start//microbatch_size}")
        loss.backward()
        batch_loss += float(loss.detach().item())
    torch.nn.utils.clip_grad_norm_(model.parameters(), case["gradient_clip"])
    optimizer.step()
    return batch_loss


def measure_efficiency(model, train_loader, test_loader, case, device):
    from suite.efficiency import profile_model
    from baselines.adapter import task_loss
    def prepare(loader):
        sample,target,marks_enc,marks_dec=next(iter(loader))
        return (sample.float().to(device),target[:,-case['pred_len']:].float().to(device),
                marks_enc.float().to(device),marks_dec.float().to(device))
    training_inputs,test_inputs=prepare(train_loader),prepare(test_loader)
    def forward(current_model, inputs, training):
        if case['model']=='ccmsi':
            return current_model(inputs[0],mode='train' if training else 'eval')
        return current_model(inputs[0],mode='train' if training else 'eval',
                             x_mark_enc=None if case['dataset']=='M4' else inputs[2],
                             x_mark_dec=None if case['dataset']=='M4' else inputs[3])
    def objective(output, inputs):
        pred,aux=output
        mask=inputs[3][:,-case['pred_len']:] if case['dataset']=='M4' else torch.ones_like(inputs[1])
        return task_loss(pred,inputs[1],mask,case)+aux
    return profile_model(model,test_inputs,forward,objective,
                         lambda ps:torch.optim.Adam(ps,lr=case['learning_rate'],weight_decay=case['weight_decay']),
                         device,warmup=10,repeats=50,training_inputs=training_inputs)


def save_checkpoint(model, case, path, *, epoch, validation_score, progress, backbone_sha256):
    compact=case["train_protocol"]=="frozen_attention_ffn_train_norm"
    state=model.state_dict()
    if compact:
        trained={name for name,p in model.named_parameters() if p.requires_grad}
        all_parameters={name for name,_ in model.named_parameters()}
        state={name:value for name,value in state.items() if name in trained or name not in all_parameters}
    torch.save({"state_dict":state,"state_format":"trainable_and_buffers" if compact else "full",
                "case":case,"epoch":epoch,"validation_score":validation_score,
                "progress":progress,"ema_applied":case["model"] == "ccmsi", "backbone_sha256":backbone_sha256,
                "backbone_revision":getattr(getattr(model,"config",None),"backbone_revision",None)},path)


def restore_checkpoint(model, checkpoint):
    if checkpoint.get("state_format","full")=="full":
        model.load_state_dict(checkpoint["state_dict"],strict=True)
        return
    missing,unexpected=model.load_state_dict(checkpoint["state_dict"],strict=False)
    frozen={name for name,p in model.named_parameters() if not p.requires_grad}
    if unexpected or set(missing)-frozen:
        raise RuntimeError(f"Compact checkpoint mismatch: unexpected={unexpected}, missing trainable/buffers={set(missing)-frozen}")
    current_revision=getattr(getattr(model,"config",None),"backbone_revision",None)
    if current_revision!=checkpoint.get("backbone_revision"):
        raise RuntimeError("Compact checkpoint requires the same local pretrained backbone revision")


def run_case(case):
    if case.get('evaluation_mode') == 'profile_only':
        raise ValueError('Use train_and_profile or scripts/run_computational_cost.py with a completed training run')
    if case.get('max_train_batches', 0) or case.get('max_eval_batches', 0):
        raise ValueError('Experiments require complete training, validation and test loaders')
    os.chdir(ROOT)
    set_seed(case["seed"])
    device = torch.device(case.get("device","cuda:0"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --cpu explicitly")
    experiment_dir = ROOT / __import__('suite.configuration',fromlist=['DIRECTORIES']).DIRECTORIES[case["experiment"]]
    output = experiment_dir / "results" / case["case_id"]
    checkpoint_dir = experiment_dir / "checkpoints" / case["case_id"]
    output.mkdir(parents=True,exist_ok=True)
    checkpoint_dir.mkdir(parents=True,exist_ok=True)
    record = {**case,"status":"running","config":case,"comparison_config":comparison_config(case),
              "mode":case.get("evaluation_mode","supervised"),"metrics":{},
              "hardware":{"torch":torch.__version__,"cuda":torch.version.cuda,"visible_gpus":os.environ.get("CUDA_VISIBLE_DEVICES"),
                          "device":str(device),"gpu_name":torch.cuda.get_device_name(device) if device.type=="cuda" else None},
              "started_at":time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    signature=implementation_sha256()
    record["implementation_sha256"]=signature
    record["config"]={**case,"implementation_sha256":signature}
    record["comparison_config"]["implementation_sha256"]=signature
    write_json(output/"result.json",record)
    started = time.perf_counter()
    try:
        record['backbone_sha256'] = pretrained_hashes(case)
        train_data,train_loader,train_meta = load_data(case,"train")
        val_data,val_loader,val_meta = load_data(case,"val",scaler=getattr(train_data,"scaler",None))
        test_data,test_loader,test_meta = load_data(case,"test",scaler=getattr(train_data,"scaler",None))
        record["data_protocol"] = {"train":train_meta,"val":val_meta,"test":test_meta}
        model = make_model(case,train_data,checkpoint_dir).float().to(device)
        if hasattr(model,"resolved_config"):
            record["resolved_baseline_config"]=model.resolved_config
        configure_trainable(model,case)
        record["parameters"] = {"total":sum(p.numel() for p in model.parameters()),
                                "trainable_initial":sum(p.numel() for p in model.parameters() if p.requires_grad)}
        optimizer = torch.optim.Adam(model.parameters(),lr=case["learning_rate"],weight_decay=case["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=case["epochs"])
        ema = EMA(model,case["ema_decay"]) if case["model"] == "ccmsi" else NoEMA()
        best, patience_count, best_epoch, history = float("inf"),0,-1,[]
        epoch_count = case["epochs"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        training_start = time.perf_counter()
        for epoch in range(epoch_count):
            configure_trainable(model,case,epoch)
            model.train()
            progress = (epoch+1)/case["epochs"]
            for method in ("set_training_progress","set_gumbel_tau_progress"):
                if hasattr(model,method):
                    getattr(model,method)(progress)
            epoch_start, total_loss, steps = time.perf_counter(),0.,0
            for index,(x,y,x_mark,mask) in enumerate(train_loader):
                x=x.float().to(device)
                target=y[:, -case["pred_len"]:].float().to(device)
                target_mask=mask[:, -case["pred_len"]:].float().to(device)
                if case.get("microbatch_size") is not None:
                    marks_enc = x_mark.float().to(device)
                    marks_dec = mask.float().to(device)
                    batch_loss = train_weather_timellm_accumulated_batch(
                        model,optimizer,x,target,target_mask,marks_enc,marks_dec,case,epoch,index)
                else:
                    optimizer.zero_grad(set_to_none=True)
                    if case["model"] == "ccmsi":
                        pred, auxiliary = model(x,mode="train")
                    else:
                        marks_enc = None if case["dataset"] == "M4" else x_mark.float().to(device)
                        marks_dec = None if case["dataset"] == "M4" else mask.float().to(device)
                        pred, auxiliary = model(x,mode="train",x_mark_enc=marks_enc,x_mark_dec=marks_dec)
                    if case["model"] == "ccmsi":
                        task_objective = training_loss(pred,target,target_mask,case)
                    else:
                        from baselines.adapter import task_loss as baseline_task_loss
                        task_objective = baseline_task_loss(pred,target,target_mask,case)
                    loss=task_objective+auxiliary
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite training loss at epoch {epoch+1}, batch {index}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),case["gradient_clip"])
                    optimizer.step()
                    batch_loss = float(loss.item())
                ema.update(model)
                total_loss += batch_loss
                steps += 1
            with ema.applied(model):
                val_metrics,_ = evaluate(model,val_loader,val_data,case,device)
                score = val_metrics["smape" if case["dataset"] == "M4" else "mse"]
                if score < best:
                    best,patience_count,best_epoch=score,0,epoch+1
                    save_checkpoint(model,case,checkpoint_dir/"best.pt",epoch=best_epoch,validation_score=best,
                                    progress=progress,backbone_sha256=record['backbone_sha256'])
                else:
                    patience_count += 1
            history.append({"epoch":epoch+1,"training_loss":total_loss/max(steps,1),
                            "steps":steps,"validation":val_metrics,"seconds":time.perf_counter()-epoch_start,
                            "learning_rate":optimizer.param_groups[0]["lr"]})
            print(json.dumps({"case_id":case["case_id"],**history[-1]},ensure_ascii=False),flush=True)
            scheduler.step()
            write_json(output/"history.json",history)
            if patience_count >= case["patience"]:
                break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record["training_seconds"] = time.perf_counter()-training_start
        record["peak_training_memory_bytes"] = torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
        best_state=torch.load(checkpoint_dir/"best.pt",map_location=device,weights_only=False)
        restore_checkpoint(model,best_state)
        for method in ("set_training_progress","set_gumbel_tau_progress"):
            if hasattr(model,method):
                getattr(model,method)(best_state["progress"])
        pred_path=output/"predictions.npz" if case.get("save_predictions") else None
        metrics,evaluation_meta=evaluate(model,test_loader,test_data,case,device,
                                       save_path=pred_path,apply_test_noise=True)
        if case["dataset"] == "M4":
            from suite.m4_metrics import add_owa
            add_owa(metrics, evaluation_meta, test_data, case)
        record.update(metrics=metrics,status="completed",
                      best_epoch=best_epoch,epochs_completed=len(history),checkpoint=str(checkpoint_dir/"best.pt"),
                      evaluation=evaluation_meta,checkpoint_selection="validation_only",elapsed_seconds=time.perf_counter()-started)
        record["checkpoint_format"]=best_state.get("state_format","full")
        del best_state
        if case.get("evaluation_mode")=="train_and_profile":
            del optimizer,scheduler,ema
            model.zero_grad(set_to_none=True)
            if device.type=="cuda":
                torch.cuda.empty_cache()
            record["efficiency"]=measure_efficiency(model,train_loader,test_loader,case,device)
            record["efficiency"]["weights"]="validation-selected checkpoint"
            record["efficiency"]["training_total_seconds"]=record["training_seconds"]

        for target_ds in case.get("zero_shot_targets",[]):
            transfer_case={**case,**DATASETS[target_ds],"dataset":target_ds,"zero_shot":True,
                           "evaluation_mode":"zero_shot","source_dataset":case["dataset"],
                           "zero_shot_group_size":case["enc_in"],
                           "batch_size":1 if target_ds=="Electricity" else min(case["batch_size"],4)}
            transfer_case["data_path"] = case["target_data_paths"][target_ds]
            for boundary in ("train_end", "val_end", "test_end"):
                transfer_case.pop(boundary, None)
            target_data,target_loader,target_meta=load_data(transfer_case,"test",scaler=None)
            transfer_metrics,transfer_eval=evaluate(model,target_loader,target_data,transfer_case,device)
            transfer_record={**record,**transfer_case,"config":{**transfer_case,"implementation_sha256":signature},"metrics":transfer_metrics,
                             "mode":"zero_shot","source_checkpoint":record["checkpoint"],
                             "data_protocol":{"source_train":train_meta,"target_test":target_meta},
                             "comparison_config":comparison_config(transfer_case),"evaluation":transfer_eval,
                             "case_id":case["case_id"]+"_to_"+target_ds}
            transfer_record["comparison_config"]["implementation_sha256"]=signature
            write_json(output/("zero_shot_"+target_ds)/"result.json",transfer_record)
        record["elapsed_seconds"]=time.perf_counter()-started
        write_json(output/"result.json",record)
        return record
    except Exception as exc:
        record.update(status="failed",error=f"{type(exc).__name__}: {exc}",elapsed_seconds=time.perf_counter()-started)
        write_json(output/"result.json",record)
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--case-file",required=True)
    args=parser.parse_args()
    run_case(json.loads(Path(args.case_file).read_text()))


if __name__ == "__main__":
    main()
