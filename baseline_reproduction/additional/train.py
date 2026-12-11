#!/usr/bin/env python

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from utils.linux_runtime import configure_environment
configure_environment()
import numpy as np
import torch
from baseline_reproduction.additional.runtime import Baseline
from baseline_reproduction.additional.configuration import validate_runtime
from data_provider.reproduction_csv import prepare_csv
from run_experiment import backbone_record, make_loader, select_channels
from utils.reproduction import PROJECT_ROOT, write_json, set_random_seed, environment_record
from baseline_reproduction.additional.checkpoint import pack, restore
from baseline_reproduction.suite.provenance import implementation_sha256


def precision(c):

    return torch.autocast(device_type=torch.device(c["device"]).type,dtype=torch.bfloat16) if c["model_name"]=="FreqLLM" else contextlib.nullcontext()


@torch.no_grad()
def evaluate(model,dataset,c,output=None):
    model.eval()
    sums=np.zeros(2,dtype=np.float64);count=0;offset=0;arrays={}
    for x,y,origins in make_loader(dataset,c):
        with precision(c):pred,_=model(x.to(c["device"]),origins)
        pred,y=select_channels(pred.float(),y.to(c["device"]),c)
        if pred.shape!=y.shape:raise ValueError(f"Prediction shape {pred.shape} != {y.shape}")
        diff=(pred.double()-y.double()).cpu().numpy()
        if not np.isfinite(diff).all():raise ValueError("Nonfinite baseline evaluation")
        sums += [np.square(diff).sum(),np.abs(diff).sum()];count+=diff.size
        if output is not None and c["save_predictions"]:
            if not arrays:
                for name in ("predictions","targets"):
                    arrays[name]=np.lib.format.open_memmap(output/f"{name}.npy",mode="w+",dtype="float32",shape=(len(dataset),*pred.shape[1:]))
                arrays["origins"]=np.lib.format.open_memmap(output/"origins.npy",mode="w+",dtype="int64",shape=(len(dataset),))
            stop=offset+len(pred);arrays["predictions"][offset:stop]=pred.cpu().numpy();arrays["targets"][offset:stop]=y.cpu().numpy();arrays["origins"][offset:stop]=origins.numpy();offset=stop
    for array in arrays.values():array.flush()
    if not count:
        raise ValueError("Empty evaluation dataset")
    return dict(MSE=float(sums[0]/count),MAE=float(sums[1]/count),evaluated_elements=count,evaluated_windows=len(dataset))


def fit(model,sets,c,run_dir,checkpoint_path=None):
    checkpoint_path = checkpoint_path or run_dir / "selection.pt"
    o=c["baseline_options"];name=c["model_name"]
    parameters=[p for p in model.parameters() if p.requires_grad]
    factory=torch.optim.AdamW if name=="TimeCMA" else torch.optim.Adam
    optimizer=factory(parameters,lr=c["learning_rate"],weight_decay=c["weight_decay"])
    loader=make_loader(sets["train"],c,training=True)
    steps=len(loader)
    schedule=o.get("lradj","constant")
    scheduler=None
    if name=="TimeCMA":scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=min(c["epochs"],50),eta_min=1e-6)
    elif schedule=="COS":scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=o.get("tmax",20),eta_min=o.get("eta_min",1e-8))
    elif schedule=="TST":scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=c["learning_rate"],epochs=c["epochs"],steps_per_epoch=steps,pct_start=o.get("pct_start",0.2))
    best=math.inf;stale=0;best_epoch=0
    for epoch in range(c["epochs"]):
        model.train();mse_sum=aux_sum=elements=0
        for step,(x,y,origins) in enumerate(loader):
            if step>=steps:break
            optimizer.zero_grad(set_to_none=True)
            with precision(c):
                pred,aux=model(x.to(c["device"]),origins)
                pred,y=select_channels(pred.float(),y.to(c["device"]),c)
                if pred.shape!=y.shape:raise ValueError(f"Prediction shape {pred.shape} != {y.shape}")
                mse=torch.nn.functional.mse_loss(pred,y);loss=mse+aux
            if not torch.isfinite(loss):raise ValueError("Nonfinite training loss")
            loss.backward()
            if name=="TimeCMA":torch.nn.utils.clip_grad_norm_(parameters,5.0,error_if_nonfinite=True)
            optimizer.step()
            if scheduler is not None and schedule=="TST":scheduler.step()
            mse_sum+=mse.item()*y.numel();aux_sum+=float(aux)*y.numel();elements+=y.numel()
        metrics=evaluate(model,sets["val"],c)
        row={"epoch":epoch+1,"train_MSE":mse_sum/elements,"auxiliary_loss":aux_sum/elements,"validation":metrics,"learning_rate":optimizer.param_groups[0]["lr"]}
        with (run_dir/"epochs.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
        print(json.dumps(row),flush=True)
        if metrics["MSE"]<best:
            best=metrics["MSE"];stale=0;best_epoch=epoch+1
            state,omitted=pack(model,c["compact_checkpoint"])
            torch.save(dict(model=state,frozen_omitted=omitted,config=c,epoch=best_epoch,validation_MSE=best),checkpoint_path)
        else:stale+=1
        if stale>=c["patience"]:break
        if scheduler is not None:
            if schedule!="TST":scheduler.step()
        elif schedule in {"type1","type2","type4"}:
            e=epoch+1;initial=c["learning_rate"]
            if name=="S2IP-LLM":
                rate=initial*(o.get("decay_fac",0.75)**e if schedule=="type4" else 0.9**max(0,e-(3 if schedule=="type1" else 1)))
            elif schedule=="type2":rate={2:5e-5,4:1e-5,6:5e-6,8:1e-6,10:5e-7,15:1e-7,20:5e-8}.get(e,optimizer.param_groups[0]["lr"])
            else:rate=initial*0.5**(e-1)
            for group in optimizer.param_groups:group["lr"]=rate
    restore(model,torch.load(checkpoint_path,map_location=c["device"],weights_only=True))
    return best_epoch,best


def run_case(case):

    import copy
    c = copy.deepcopy(case["baseline_runtime_config"])
    validate_runtime(c)
    if torch.device(c["device"]).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --cpu explicitly")
    if c["model_name"] == "FreqLLM" and torch.device(c["device"]).type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The imported FreqLLM forward requires bfloat16 support")
    root = Path(os.environ.get("BASELINE_OUTPUT_ROOT", PROJECT_ROOT / "baseline_reproduction/outputs"))
    folder = root / case["suite"] / "results" / case["case_id"]
    checkpoint = root / case["suite"] / "checkpoints" / case["case_id"] / "selection.pt"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    signature = implementation_sha256()
    record = {**case, "config": {**case, "implementation_sha256": signature},
              "implementation_sha256": signature, "status": "running", "mode": "supervised",
              "metrics": {}, "protocol_version": case.get("protocol_version", "imported-r2-long-term-v1")}
    write_json(folder / "result.json", record)
    write_json(folder / "config.json", c)
    start = time.monotonic()
    try:
        set_random_seed(c["seed"], c["deterministic"])
        sets, _, metadata = prepare_csv(c)
        weights = backbone_record(c) if c["model_name"] not in {"TimeMixer", "TimeXer"} else {}
        write_json(folder / "data.json", metadata)
        write_json(folder / "backbone.json", weights)
        write_json(folder / "environment.json", environment_record())

        (folder / "epochs.jsonl").write_text("")
        model = Baseline(c, metadata, weights)
        write_json(folder / "trainable_parameters.json",
                   {n: list(p.shape) for n, p in model.named_parameters() if p.requires_grad})
        epoch, val = fit(model, sets, c, folder, checkpoint)
        metrics = evaluate(model, sets["test"], c, folder)
        record.update(status="completed",
                      metrics={"mse": metrics["MSE"], "mae": metrics["MAE"]},
                      best_epoch=epoch, validation_MSE=val,
                      epochs_completed=len((folder / "epochs.jsonl").read_text().splitlines()),
                      checkpoint=str(checkpoint), data_protocol=metadata,
                      evaluation=metrics, backbone_sha256=weights,
                      resolved_baseline_config=c["baseline_options"],
                      optimizer="AdamW" if c["model_name"] == "TimeCMA" else "Adam",
                      precision="bf16_autocast" if c["model_name"] == "FreqLLM" else "float32",
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      elapsed_seconds=time.monotonic()-start)
        write_json(folder / "result.json", record)
        print(f"Completed: {folder}", flush=True)
        return record
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      elapsed_seconds=time.monotonic()-start)
        write_json(folder / "result.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-file", type=Path, required=True)
    args = parser.parse_args()
    run_case(json.loads(args.case_file.read_text()))


if __name__ == "__main__":
    main()
