import argparse
import csv
import gc
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from utils.linux_runtime import configure_environment

configure_environment()

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_provider.m4 import M4Data, M4_FREQUENCIES, read_m4_csv
from data_provider.reproduction_csv import prepare_csv
from models.model_dual import BALM_MedualTime
from utils.m4_metrics import series_errors, summarize_errors
from utils.training import EMA, forecast_loss
from utils.reproduction import environment_record, file_sha256, load_config, resolve_path, seed_worker, set_random_seed, validate_config, write_json


def parse_overrides(items):
    overrides = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"Expected key=value, got {item}")
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            overrides[key] = value
    return overrides


def make_model(config, prototypes, metadata, initial_centroids=None):
    if config["vocab_embedding_mode"] == "numerical":
        from models.numerical_control import NumericalControl, ccmsi_parameter_budget
        budget = (config["numerical_target_parameters"] if config["numerical_budget_basis"] == "total"
                  else ccmsi_parameter_budget(config, "trainable"))
        return NumericalControl(config, budget).to(config["device"])
    fingerprint_payload = {"data": metadata, "seed": config["seed"], "patch_len": config["patch_len"], "stride": config["stride"], "mode_clusters": config["mode_clusters"], "max_patches": config["max_centroid_patches"], "algorithm": "sample-before-minibatch-kmeans-v1"}
    fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True).encode()).hexdigest()
    model_config = dict(config)
    model_config["cross_vocab_path"] = str(resolve_path(config["cross_vocab_path"]))
    model_config.update(backbone_path=str(resolve_path(config["backbone_path"])), num_hidden_layers=config["gpt_layers"], ts_config=SimpleNamespace(context_points=config["seq_len"], patch_len=config["patch_len"], stride=config["stride"], vars=config["enc_in"]), data_name=config["data"], experiment_seed=config["seed"], prototype_train_series=prototypes, prototype_fingerprint=fingerprint, initial_mode_centroids=initial_centroids, strict_prototypes=True, centroid_cache_dir=str(resolve_path(config["centroid_cache_dir"])), embd_pdrop=config["dropout"], gumbel_tau=config["gumbel_tau_start"], syncbridge_layers=config["bridge_layers"], syncbridge_scale=config["bridge_scale"], anticollapse_agreement_center=config["agreement_center"], anticollapse_agreement_width=config["agreement_width"], use_straight_through_tokens=False)
    model = BALM_MedualTime(SimpleNamespace(**model_config)).to(config["device"])
    model.config.prototype_train_series = None
    return model


def make_loader(dataset, config, training=False):
    generator = torch.Generator().manual_seed(config["seed"])
    return DataLoader(dataset, batch_size=config["batch_size"] if training else config["eval_batch_size"], shuffle=training, drop_last=False, num_workers=config["num_workers"], worker_init_fn=seed_worker, generator=generator, pin_memory=str(config["device"]).startswith("cuda"))


def select_channels(prediction, target, config):
    if config["features"] == "MS":
        return prediction[..., -1:], target[..., -1:]
    return prediction, target


@torch.no_grad()
def evaluate(model, dataset, config, output_dir=None, apply_test_noise=False):
    model.eval()
    square_sum = absolute_sum = smape_sum = 0.0
    count = offset = 0
    saved = {}
    collect = [] if config["task"] == "m4" else None
    noise_index = 0
    for inputs, targets, origins in make_loader(dataset, config):
        if apply_test_noise:
            from utils.input_noise import add_input_noise
            inputs = add_input_noise(inputs, config["test_noise_factor"], config["test_noise_seed"], noise_index)
        noise_index += len(inputs)
        inputs = inputs.to(config["device"])
        group_size = config.get("zero_shot_group_size", inputs.shape[-1])
        if group_size <= 0 or inputs.shape[-1] % group_size:
            raise ValueError("Target channels must be divisible by the source channel count")
        prediction = torch.cat([model(group, mode="test")
                                for group in inputs.split(group_size, dim=-1)], dim=-1)
        prediction, targets = select_channels(prediction, targets.to(config["device"]), config)
        if prediction.shape != targets.shape:
            raise ValueError(f"Prediction shape {prediction.shape} differs from target shape {targets.shape}")
        difference = (prediction.double() - targets.double()).cpu().numpy()
        if not np.isfinite(difference).all():
            raise ValueError("Non-finite evaluation output")
        square_sum += float(np.square(difference).sum())
        absolute_sum += float(np.abs(difference).sum())
        count += difference.size
        pred_array, true_array = prediction.cpu().numpy(), targets.cpu().numpy()
        if hasattr(dataset, "inverse_batch"):
            pred_array = dataset.inverse_batch(pred_array, origins.numpy())
            true_array = dataset.inverse_batch(true_array, origins.numpy())
        if collect is not None:
            collect.append(pred_array[..., 0])
            smape_sum += float((200 * np.abs(pred_array - true_array) /
                                np.maximum(np.abs(pred_array) + np.abs(true_array), 1e-8)).sum())
        if output_dir is not None and config["save_predictions"]:
            if not saved:
                for name in ("predictions", "targets"):
                    saved[name] = np.lib.format.open_memmap(output_dir / f"{name}.npy", mode="w+", dtype=pred_array.dtype, shape=(len(dataset), *pred_array.shape[1:]))
                saved["origins"] = np.lib.format.open_memmap(output_dir / "origins.npy", mode="w+", dtype=np.int64, shape=(len(dataset),))
            stop = offset + len(pred_array)
            saved["predictions"][offset:stop] = pred_array
            saved["targets"][offset:stop] = true_array
            saved["origins"][offset:stop] = origins.numpy()
            offset = stop
    for array in saved.values():
        array.flush()
    if not count:
        raise ValueError("Empty evaluation dataset")
    metrics = {"MSE": square_sum / count, "MAE": absolute_sum / count,
               "evaluated_elements": count, "evaluated_windows": len(dataset)}
    if collect is not None:
        metrics["sMAPE"] = smape_sum / count
    return metrics, np.concatenate(collect) if collect is not None else None


def fit(model, train, validation, config, run_dir, phase="selection", epoch_budget=None):
    budget = epoch_budget or config["epochs"]
    optimizer_class = torch.optim.AdamW if config["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = optimizer_class((p for p in model.parameters() if p.requires_grad),
                                lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=budget)
                 if config["scheduler"] == "cosine" else None)
    ema = EMA(model, config["ema_decay"])
    loader = make_loader(train, config, training=True)
    best_loss, best_epoch, stale = float("inf"), 0, 0
    checkpoint_path = run_dir / f"{phase}.pt"
    for epoch in range(budget):
        progress = epoch / max(budget - 1, 1)
        model.set_training_progress(progress)
        model.set_gumbel_tau_progress(progress)
        model.train()
        loss_sum = auxiliary_sum = elements = 0
        for inputs, targets, origins in loader:
            optimizer.zero_grad(set_to_none=True)
            predictions, auxiliary = model(inputs.to(config["device"]), mode="train")
            predictions, targets = select_channels(predictions, targets.to(config["device"]), config)
            objective = forecast_loss(predictions, targets, origins, train, config)
            loss = objective + auxiliary
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                           config["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            loss_sum += objective.item() * targets.numel()
            auxiliary_sum += auxiliary.item() * targets.numel()
            elements += targets.numel()
        with ema.applied(model):
            validation_metrics = evaluate(model, validation, config)[0] if validation is not None else None
            monitor_key = "sMAPE" if config["task_loss"] == "smape" else "MSE"
            monitor = validation_metrics[monitor_key] if validation_metrics is not None else None
            if monitor is None or monitor < best_loss:
                best_loss = monitor if monitor is not None else best_loss
                best_epoch, stale = epoch + 1, 0
                torch.save({"model": model.state_dict(), "config": config, "epoch": best_epoch,
                            "progress": progress, "phase": phase}, checkpoint_path)
            else:
                stale += 1
        record = {"phase": phase, "epoch": epoch + 1, "train_loss": loss_sum / elements,
                  "task_loss": config["task_loss"], "cooperation_loss": auxiliary_sum / elements,
                  "validation": validation_metrics, "selection_metric": monitor_key,
                  "learning_rate": optimizer.param_groups[0]["lr"], "ema_decay": config["ema_decay"],
                  "progress": progress, "gumbel_tau": model.gumbel_tau}
        with (run_dir / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        if scheduler is not None:
            scheduler.step()
        if stale >= config["patience"]:
            break
    checkpoint = torch.load(checkpoint_path, map_location=config["device"], weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.set_training_progress(checkpoint["progress"])
    model.set_gumbel_tau_progress(checkpoint["progress"])
    return best_epoch, checkpoint_path


def backbone_record(config):
    root = resolve_path(config["backbone_path"])
    if not root.is_dir() or not (root / "config.json").is_file():
        raise FileNotFoundError(f"Prepare local backbone weights first: {root}; see scripts/prepare_backbone.py")
    files = sorted(root.glob("*.safetensors")) + sorted(root.glob("pytorch_model*.bin"))
    if not files:
        raise FileNotFoundError(f"No backbone weights in {root}")
    hashes = {path.name: file_sha256(path) for path in [root / "config.json", *files]}
    if config["vocab_embedding_mode"] == "cross_vocab":
        cross_root = resolve_path(config["cross_vocab_path"])
        cross_files = sorted(cross_root.glob("*.safetensors")) + sorted(cross_root.glob("pytorch_model*.bin"))
        if not cross_files:
            raise FileNotFoundError(f"Prepare RoBERTa-base weights first: {cross_root}")
        hashes.update({"cross_vocab/" + path.name: file_sha256(path)
                       for path in [cross_root / "config.json", *cross_files]})
    return hashes


def check_resources(config):
    if config["vocab_embedding_mode"] == "numerical":
        path = resolve_path(config["root_path"]) / config["data_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        return {"data": str(path), "backbone": "none; numerical-only GPT-NL"}
    from transformers import AutoConfig
    root = resolve_path(config["backbone_path"])
    metadata = AutoConfig.from_pretrained(root, local_files_only=True)
    if metadata.model_type != config["backbone_kind"] or metadata.hidden_size != config["hidden_size"]:
        raise ValueError("Local backbone type/width differs from the configuration")
    if config["gpt_layers"] > metadata.num_hidden_layers:
        raise ValueError("Requested more blocks than the backbone contains")
    if not (list(root.glob("*.safetensors")) or list(root.glob("pytorch_model*.bin"))):
        raise FileNotFoundError(f"Missing local model weights: {root}")
    for index in (root / "model.safetensors.index.json", root / "pytorch_model.bin.index.json"):
        if index.is_file():
            missing = [name for name in set(json.loads(index.read_text())["weight_map"].values())
                       if not (root / name).is_file()]
            if missing:
                raise FileNotFoundError(f"Missing backbone shards: {missing}")
    if config["task"] == "m4":
        paths = [resolve_path(config["root_path"]) / folder / f"{config['frequency']}-{suffix}.csv"
                 for folder, suffix in (("Train", "train"), ("Test", "test"))]
        paths.append(resolve_path(config["naive2_path"]))
    else:
        paths = [resolve_path(config["root_path"]) / config["data_path"]]
        for target in config["zero_shot_targets"]:
            target_config = target_configuration(config, target)
            paths.append(resolve_path(target_config["root_path"]) / target_config["data_path"])
    if config["source_checkpoint"]:
        paths.append(resolve_path(config["source_checkpoint"]))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if config["vocab_embedding_mode"] == "cross_vocab":
        cross_root = resolve_path(config["cross_vocab_path"])
        cross_metadata = AutoConfig.from_pretrained(cross_root, local_files_only=True)
        if cross_metadata.model_type != "roberta" or cross_metadata.hidden_size != 768 or cross_metadata.vocab_size != 50265:
            raise ValueError("CrossVocab requires RoBERTa-base (50265 x 768)")
        if not (list(cross_root.glob("*.safetensors")) or list(cross_root.glob("pytorch_model*.bin"))):
            raise FileNotFoundError(f"Missing RoBERTa weights: {cross_root}")
    return {"status": "resources_ready", "backbone": str(root), "data_files": [str(p) for p in paths]}


def target_configuration(source, target):
    spec = load_config(resolve_path(f"configs/long_term/{target}.json"))

    return {**source, "data": target, "root_path": spec["root_path"], "data_path": spec["data_path"], "enc_in": spec["enc_in"],
            "scale": True, "percent": 100, "source_dataset": source["data"],
            "zero_shot_group_size": source["enc_in"]}


def evaluate_targets(model, config, run_dir, checkpoint_path, source_result):
    output = []
    for target in config["zero_shot_targets"]:
        target_config = target_configuration(config, target)
        datasets, prototypes, metadata = prepare_csv(target_config, evaluation_only=True)
        assert not prototypes and metadata["scaler_fit_interval"][0] == 0
        target_dir = run_dir / f"zero_shot_{target}"
        target_dir.mkdir(parents=True)
        metrics, _ = evaluate(model, datasets["test"], target_config, target_dir)
        result = {**source_result, "config": target_config, "metrics": metrics,
                  "evaluation_mode": "zero_shot", "source_dataset": config["data"],
                  "source_checkpoint": str(checkpoint_path.resolve()),
                  "target_training": False, "target_scaler_fitting": True,
                  "target_scaler_protocol": "target_training_split_only",
                  "data_sha256": metadata["file_sha256"], "test_sha256": metadata["file_sha256"]}
        write_json(target_dir / "data.json", metadata)
        write_json(target_dir / "metrics.json", result)
        output.append(str(target_dir / "metrics.json"))
    return output


def run(config):
    validate_config(config)
    if str(config["device"]).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --set device=cpu explicitly for CPU runs")
    weights = {} if config["vocab_embedding_mode"] == "numerical" else backbone_record(config)
    set_random_seed(config["seed"], config["deterministic"])
    restored = None
    if config["source_checkpoint"]:
        checkpoint_path = resolve_path(config["source_checkpoint"])
        restored = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        ignored = {"source_checkpoint", "output_dir", "centroid_cache_dir", "device", "save_predictions", "num_workers", "eval_batch_size", "root_path", "backbone_path"}
        mismatched = [key for key in config if key not in ignored and restored["config"].get(key) != config[key]]
        if mismatched:
            raise ValueError(f"Source checkpoint configuration differs: {mismatched}")
        metadata = json.loads((checkpoint_path.parent / "data.json").read_text())
        if json.loads((checkpoint_path.parent / "backbone.json").read_text()) != weights:
            raise ValueError("Source checkpoint requires the original backbone weights")
        prototypes = []
    elif config["task"] == "m4":
        naive_path = resolve_path(config["naive2_path"])
        if not naive_path.is_file():
            raise FileNotFoundError(f"Official Naive2 forecasts required for OWA: {naive_path}")
        data = M4Data(config)
        train, validation = data.train, data.validation
        prototypes, metadata = data.prototype_series(), data.metadata()
    else:
        datasets, prototypes, metadata = prepare_csv(config)
        train, validation = datasets["train"], datasets["val"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = resolve_path(config["output_dir"]) / f"{config['task']}_{config['frequency'] or config['data']}_H{config['pred_len']}_s{config['seed']}_{timestamp}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.json", config)
    environment = environment_record()
    write_json(run_dir / "environment.json", environment)
    write_json(run_dir / "data.json", metadata)
    write_json(run_dir / "backbone.json", weights)
    try:
        model = make_model(config, prototypes, metadata,
                           restored["model"]["mode_centroids_patch"] if restored else None)
        if hasattr(model, "budget_metadata"):
            write_json(run_dir / "parameter_budget.json", model.budget_metadata)
        write_json(run_dir / "trainable_parameters.json", {name: list(parameter.shape) for name, parameter in model.named_parameters() if parameter.requires_grad})
        if restored:
            model.load_state_dict(restored["model"])
            model.set_training_progress(restored["progress"])
            model.set_gumbel_tau_progress(restored["progress"])
            best_epoch = restored["epoch"]
        else:
            best_epoch, checkpoint_path = fit(model, train, validation, config, run_dir)
        if config["validation_only"]:
            if restored:
                raise ValueError("Validation-only tuning cannot reuse a source checkpoint")
            validation_metrics, _ = evaluate(model, validation, config)
            write_json(run_dir / "validation_metrics.json", {
                "status": "validation_only", "config": config, "metrics": validation_metrics,
                "checkpoint": str(checkpoint_path), "test_evaluated": False,
                "source_sha256": environment["source_sha256"]})
            return run_dir
        if config["task"] == "m4" and config["m4_refit"]:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            set_random_seed(config["seed"], config["deterministic"])
            metadata = data.metadata(refit=True)
            write_json(run_dir / "refit_data.json", metadata)
            model = make_model(config, data.prototype_series(refit=True), metadata)
            _, checkpoint_path = fit(model, data.full_training(), None, config, run_dir, phase="refit", epoch_budget=best_epoch)
        if restored:
            result = {"status": "measured", "config": config, "metrics": {},
                      "best_selection_epoch": best_epoch, "checkpoint": str(checkpoint_path),
                      "data_sha256": metadata["file_sha256"], "test_sha256": None,
                      "backbone_sha256": weights, "source_sha256": environment["source_sha256"],
                      "evaluation_mode": "source_checkpoint_reused", "protocol_version": "grouped-zero-shot-v4"}
            result["target_results"] = evaluate_targets(model, config, run_dir, checkpoint_path, result)
            write_json(run_dir / "metrics.json", result)
            print(f"Completed target evaluation: {run_dir}", flush=True)
            return run_dir
        if config["task"] == "m4":
            test, test_hash = data.test_data()
            np.savez(run_dir / "scaler.npz", ids=np.asarray(data.identifiers), mean=test.means, scale=test.scales)
        else:
            test, test_hash = datasets["test"], metadata["file_sha256"]
        metrics, predictions = evaluate(model, test, config, run_dir, apply_test_noise=True)
        if config["collect_diagnostics"]:
            from utils.mechanism_diagnostics import diagnose
            write_json(run_dir / "diagnostics.json", diagnose(model, make_loader(test, config), config, run_dir))
        if config["task"] == "m4":
            period = M4_FREQUENCIES[config["frequency"]]["period"]
            targets = np.stack(test.targets)
            if config["save_predictions"]:
                np.save(run_dir / "targets.npy", targets[..., None])
            baseline = read_m4_csv(naive_path)
            if any(identifier not in baseline or len(baseline[identifier]) < config["pred_len"] for identifier in data.identifiers):
                raise ValueError("Naive2 forecasts are missing IDs or horizon values")
            baseline_predictions = np.stack([baseline[identifier][:config["pred_len"]] for identifier in data.identifiers])
            smape, mase = series_errors(data.histories, targets, predictions, period)
            baseline_smape, baseline_mase = series_errors(data.histories, targets, baseline_predictions, period)
            metrics = summarize_errors(smape, mase, baseline_smape, baseline_mase)
            with (run_dir / "per_series.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["id", "sMAPE", "MASE", "Naive2_sMAPE", "Naive2_MASE"])
                writer.writerows(zip(data.identifiers, smape, mase, baseline_smape, baseline_mase))
            write_json(run_dir / "naive2.json", {"path": str(naive_path), "sha256": file_sha256(naive_path), "source": "Mcompetitions/M4-methods official submission-Naive2"})
        result = {"status": "measured", "config": config, "metrics": metrics, "best_selection_epoch": best_epoch, "checkpoint": checkpoint_path.name, "data_sha256": metadata["file_sha256"], "test_sha256": test_hash, "backbone_sha256": weights, "source_sha256": environment["source_sha256"], "protocol_version": "ccmsi-manuscript-aligned-v3"}
        if config["task"] == "zero_shot":
            result["protocol_version"] = "grouped-zero-shot-v4"
        result["target_results"] = evaluate_targets(model, config, run_dir, checkpoint_path, result)
        write_json(run_dir / "metrics.json", result)
        print(f"Completed: {run_dir}", flush=True)
        return run_dir
    except Exception as error:
        write_json(run_dir / "failure.json", {"error_type": type(error).__name__, "message": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description="CCMSI public experiment configurations and local-backbone training/evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check local resources without training")
    args = parser.parse_args()
    config = validate_config(load_config(resolve_path(args.config), parse_overrides(args.set)))
    if args.dry_run:
        print(json.dumps(config, indent=2))
    elif args.check:
        print(json.dumps(check_resources(config), indent=2))
    else:
        run(config)


if __name__ == "__main__":
    main()
