import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aggregate_results import repeated_summary, signature
from utils.reproduction import write_json


def flatten(values, prefix=""):
    output = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            output.update(flatten(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            output[name] = value
    return output


def aggregate(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete" or len(manifest["jobs"]) != manifest["expected_jobs"]:
        raise ValueError("Diagnostics require a complete batch")
    groups = defaultdict(dict)
    records = {}
    for job in manifest["jobs"]:
        if job["returncode"]:
            raise ValueError("Failed batch job")
        metrics_path = Path(job["metrics"])
        result = json.loads(metrics_path.read_text())
        diagnostic = json.loads((metrics_path.parent / "diagnostics.json").read_text())
        if result["status"] != "measured" or diagnostic["status"] != "measured_checkpoint_diagnostics":
            raise ValueError("Only measured diagnostics can be aggregated")
        key = (signature(result), result["config"]["pred_len"])
        seed = str(result["config"]["seed"])
        if seed in groups[key]:
            raise ValueError("Duplicate seed in diagnostic group")
        groups[key][seed] = flatten(diagnostic)
        records[key] = result["config"]
    complete = []
    for key, per_seed in groups.items():
        if set(per_seed) != {"42", "43", "44"}:
            raise ValueError("Diagnostics require seeds 42,43,44")
        complete.append({"signature": key[0], "pred_len": key[1], "config": records[key],
                         "per_seed": per_seed, "summary": repeated_summary(per_seed)})
    horizon_groups = defaultdict(list)
    for row in complete:
        horizon_groups[row["signature"]].append(row)
    averages = []
    for rows in horizon_groups.values():
        if len(rows) == 4 and {row["pred_len"] for row in rows} == {96,192,336,720}:
            common = set.intersection(*(set(row["per_seed"]["42"]) for row in rows))
            per_seed = {seed: {metric: sum(row["per_seed"][seed][metric] for row in rows) / 4
                               for metric in common} for seed in ("42", "43", "44")}
            averages.append({**rows[0], "pred_len": "Avg", "per_seed": per_seed, "summary": repeated_summary(per_seed)})
    output = [{key:value for key,value in row.items() if key != "signature"} for row in complete + averages]
    write_json(manifest_path.parent / "diagnostics_summary.json", {"status": "aggregated_measured_diagnostics",
        "std_ddof": 1, "averaging": "within_seed_horizons_then_across_seed_statistics", "rows": output})
    flat = []
    for row in output:
        config = row["config"]
        identifiers = {key:config[key] for key in ("data","seq_len","vocab_embedding_mode","backbone_initialization",
            "ablation_module","mode_clusters","p2t_topk","p2t_anchor_radius","agreement_focus_enabled")}
        for metric, values in row["summary"].items():
            flat.append({**identifiers, "pred_len":row["pred_len"],"metric":metric,**values})
    if flat:
        with (manifest_path.parent / "diagnostics_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    arguments = parser.parse_args()
    aggregate(arguments.manifest)
