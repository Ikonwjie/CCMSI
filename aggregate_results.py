import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data_provider.m4 import M4_FREQUENCIES
from utils.m4_metrics import summarize_errors
from utils.reproduction import resolve_path, write_json


def signature(result, m4=False):
    excluded = {"seed", "pred_len", "output_dir", "centroid_cache_dir", "source_checkpoint"}
    if m4:
        excluded.add("frequency")
        excluded.add("seq_len")
    config = {key: value for key, value in result["config"].items() if key not in excluded}
    if m4:
        config["input_to_horizon_ratio"] = result["config"]["seq_len"] / result["config"]["pred_len"]
    return json.dumps({"config": config, "backbone": result["backbone_sha256"], "source": result["source_sha256"], "protocol": result["protocol_version"]}, sort_keys=True)


def repeated_summary(per_seed):
    metrics = next(iter(per_seed.values()))
    return {key: {"mean": float(np.mean([row[key] for row in per_seed.values()])), "std": float(np.std([row[key] for row in per_seed.values()], ddof=1)) if len(per_seed) > 1 else None} for key in metrics}


def aggregate_forecasts(records, expected_seeds):
    groups = defaultdict(dict)
    for result, path in records:
        config = result["config"]
        if not all(metric in result["metrics"] for metric in ("MSE", "MAE")):
            continue
        key = (signature(result), config["pred_len"], result["data_sha256"])
        seed = config["seed"]
        if seed in groups[key]:
            raise ValueError(f"Duplicate run for seed {seed}: {path}")
        groups[key][seed] = result
    output = []
    for runs in groups.values():
        if set(runs) != set(expected_seeds):
            raise ValueError(f"Incomplete seed grid: got {sorted(runs)}, expected {expected_seeds}")
        example = next(iter(runs.values()))
        c = example["config"]
        per_seed = {str(seed): {k: result["metrics"][k] for k in ("MSE", "MAE")}
                    for seed, result in runs.items()}
        output.append({"task": c["task"], "dataset": c["data"],
                       "source_dataset": c.get("source_dataset", ""),
                       "pred_len": c["pred_len"], "seq_len": c["seq_len"], "percent": c["percent"],
                       "backbone": c["backbone_kind"], "vocabulary": c["vocab_embedding_mode"],
                       "ablation": c["ablation_module"],
                       "backbone_initialization": c["backbone_initialization"],
                       "agreement_focus_enabled": c["agreement_focus_enabled"],
                       "p2t_anchor_radius": c["p2t_anchor_radius"],
                       "training_selection": c.get("training_selection", "gumbel"),
                       "inference_selection": c.get("inference_selection", "argmax"),
                       "test_noise_factor": c.get("test_noise_factor", 0.0),
                       "sensitivity_axis": c.get("sensitivity_axis"),
                       "soft_vocab_topk": c["soft_vocab_topk"], "bridge_layers": c["bridge_layers"],
                       "mode_clusters": c["mode_clusters"], "p2t_topk": c["p2t_topk"],
                       "adapter_coop_weight": c["adapter_coop_weight"], "per_seed": per_seed,
                       "summary": repeated_summary(per_seed), "signature": signature(example)})
    return output


def four_horizon_means(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["task"] in {"long_term", "low_data", "zero_shot", "vocabulary", "selection", "sensitivity", "backbone"}:
            groups[row["signature"]].append(row)
    output = []
    for group in groups.values():
        if len(group) != 4 or {r["pred_len"] for r in group} != {96, 192, 336, 720}:
            continue
        seeds = set(group[0]["per_seed"])
        if any(set(r["per_seed"]) != seeds for r in group):
            raise ValueError("Horizon rows have different seed sets")
        per_seed = {seed: {metric: float(np.mean([r["per_seed"][seed][metric] for r in group]))
                           for metric in ("MSE", "MAE")} for seed in seeds}
        output.append({**group[0], "pred_len": "Avg(96,192,336,720)",
                       "per_seed": per_seed, "summary": repeated_summary(per_seed)})
    return output


def aggregate_m4(records, expected_seeds, allow_partial=False):
    runs = {}
    for result, path in records:
        config = result["config"]
        pair = (config["seed"], config["frequency"])
        if pair in runs:
            raise ValueError(f"Duplicate M4 run {pair}")
        runs[pair] = result, path
    frequencies = {frequency for _, frequency in runs} if allow_partial else set(M4_FREQUENCIES)
    expected = {(seed, frequency) for seed in expected_seeds for frequency in frequencies}
    if set(runs) != expected:
        raise ValueError(f"M4 requires all six frequencies for every seed: missing {expected - set(runs)}, extra {set(runs) - expected}")
    if len({signature(result, m4=True) for result, _ in runs.values()}) != 1:
        raise ValueError("M4 runs use inconsistent configurations, weights or code")
    naive_hashes = set()
    errors = {}
    for frequency in sorted(frequencies):
        hashes = {(runs[seed, frequency][0]["data_sha256"], runs[seed, frequency][0]["test_sha256"]) for seed in expected_seeds}
        if len(hashes) != 1:
            raise ValueError(f"M4 data differs between seeds for {frequency}")
        baseline_reference = None
        for seed in expected_seeds:
            result, path = runs[seed, frequency]
            naive_hashes.add(json.loads((path.parent / "naive2.json").read_text(encoding="utf-8"))["sha256"])
            with (path.parent / "per_series.csv").open(encoding="utf-8", newline="") as stream:
                rows = sorted(csv.DictReader(stream), key=lambda row: row["id"])
            identifiers = [row["id"] for row in rows]
            if len(identifiers) != len(set(identifiers)) or len(rows) != result["metrics"]["series_count"]:
                raise ValueError("M4 duplicate IDs or inconsistent series count")
            if result["config"]["strict_m4_counts"] and len(rows) != M4_FREQUENCIES[frequency]["count"]:
                raise ValueError(f"Incomplete official M4 subset: {frequency}")
            arrays = np.asarray([[float(row[key]) for row in rows] for key in ("sMAPE", "MASE", "Naive2_sMAPE", "Naive2_MASE")])
            baseline = (identifiers, arrays[2:].tolist())
            if baseline_reference is not None and baseline != baseline_reference:
                raise ValueError("M4 series IDs or Naive2 errors differ across seeds")
            baseline_reference = baseline
            recalculated = summarize_errors(*arrays)
            if any(not np.isclose(recalculated[key], result["metrics"][key], rtol=1e-10, atol=1e-10) for key in ("sMAPE", "MASE", "OWA")):
                raise ValueError("M4 metrics.json does not match per_series.csv")
            errors[seed, frequency] = arrays
    if len(naive_hashes) != 1:
        raise ValueError("M4 runs use different Naive2 reference files")
    groups = {"Yearly": ["Yearly"], "Quarterly": ["Quarterly"], "Monthly": ["Monthly"], "Others": ["Weekly", "Daily", "Hourly"], "Average": list(M4_FREQUENCIES)}
    output = []
    for name, members in groups.items():
        if not set(members) <= frequencies:
            continue
        per_seed = {}
        for seed in expected_seeds:
            metrics = summarize_errors(*np.concatenate([errors[seed, frequency] for frequency in members], axis=1))
            per_seed[str(seed)] = {key: metrics[key] for key in ("sMAPE", "MASE", "OWA")}
        output.append({"subset": name, "per_seed": per_seed, "summary": repeated_summary(per_seed)})
    return output


def aggregate(manifest_path, expected_seeds, output_dir, allow_partial_m4=False):
    if len(set(expected_seeds)) != len(expected_seeds) or not expected_seeds:
        raise ValueError("Expected seeds must be unique and nonempty")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or len(manifest["jobs"]) != manifest["expected_jobs"]:
        raise ValueError("Cannot aggregate an unfinished batch")
    records = []
    for job in manifest["jobs"]:
        if job["returncode"] or not job["metrics"]:
            raise ValueError("Batch contains a failed job")
        path = Path(job["metrics"])
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["status"] != "measured":
            raise ValueError("Only measured run outputs may be aggregated")
        records.append((result, path))
    if not records:
        raise ValueError("No completed runs")
    m4_records = [record for record in records if record[0]["config"]["task"] == "m4"]
    forecast_records = [r for r in records if r[0]["config"]["task"] != "m4"]
    target_paths = set()
    for result, _ in list(forecast_records):
        for target_path in result.get("target_results", []):
            path = Path(target_path)
            if path in target_paths:
                raise ValueError(f"Duplicate target result: {path}")
            target_paths.add(path)
            target = json.loads(path.read_text())
            if target["status"] != "measured" or target.get("target_training") is not False:
                raise ValueError(f"Invalid zero-shot target result: {path}")
            forecast_records.append((target, path))
    rows = aggregate_forecasts(forecast_records, expected_seeds)
    reports = {"forecasting": rows, "long_term_four_horizon_mean": four_horizon_means(rows)}
    if m4_records:
        m4_groups = defaultdict(list)
        for record in m4_records:
            m4_groups[signature(record[0], m4=True)].append(record)
        reports["m4"] = []
        for records_in_group in m4_groups.values():
            configuration = records_in_group[0][0]["config"]
            identifiers = {key:configuration[key] for key in ("p2t_topk", "p2t_anchor_radius", "mode_clusters", "agreement_focus_enabled")}
            reports["m4"].extend({**row, **identifiers} for row in aggregate_m4(records_in_group, expected_seeds, allow_partial_m4))
    output_dir = Path(output_dir)
    for name, report in reports.items():
        if not report:
            continue
        clean = [{k: v for k, v in row.items() if k != "signature"} for row in report]
        write_json(output_dir / f"{name}.json", {"status": "aggregated_measured_runs", "seeds": expected_seeds,
                   "std_ddof": 1, "manifest": str(manifest_path), "rows": clean})
        flattened = []
        for row in clean:
            identifiers = {k: v for k, v in row.items() if k not in {"per_seed", "summary"}}
            for metric, stats in row["summary"].items():
                flattened.append({**identifiers, "metric": metric, "mean": stats["mean"], "sample_std": stats["std"]})
        fields = list(dict.fromkeys(k for row in flattened for k in row))
        with (output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(flattened)
        print(output_dir / f"{name}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output-dir")
    parser.add_argument("--allow-partial-m4", action="store_true", help="For explicitly subset-only experiments such as Yearly radius ablations")
    args = parser.parse_args()
    aggregate(args.manifest, args.seeds, args.output_dir or Path(args.manifest).parent / "summary", args.allow_partial_m4)


if __name__ == "__main__":
    main()
