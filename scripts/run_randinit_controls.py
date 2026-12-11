import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_batch import expand_suite
from run_experiment import parse_overrides, run
from utils.reproduction import resolve_path, write_json


def main():
    parser = argparse.ArgumentParser(description="Validation-only RandInit search; test data are evaluated only after selection")
    parser.add_argument("--suite", default="configs/suites/randinit_tuning.json")
    parser.add_argument("--datasets", default="ETTh1,Weather,Electricity")
    parser.add_argument("--horizons", default="96,192,336,720")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    suite = json.loads(resolve_path(args.suite).read_text())
    allowed_datasets = set(args.datasets.split(","))
    allowed_horizons = {int(value) for value in args.horizons.split(",")}
    jobs = [config for _, _, config in expand_suite(suite, parse_overrides(args.set))
            if config["data"] in allowed_datasets and config["pred_len"] in allowed_horizons]
    if not jobs or {config["data"] for config in jobs} != allowed_datasets:
        parser.error("Unknown or empty dataset selection")
    if any(not config["validation_only"] or config["backbone_initialization"] != "random" for config in jobs):
        parser.error("Search trials must be validation-only RandInit configurations")
    print(json.dumps({"validation_trials": len(jobs), "selection": "mean validation MSE across selected horizons; seed 42",
                      "test_runs": len(allowed_datasets) * len(allowed_horizons) * 3}))
    if args.dry_run:
        return
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = resolve_path("results/randinit_selected") / identifier
    manifest = {"status": "running", "expected_jobs": len(allowed_datasets) * len(allowed_horizons) * 3,
                "jobs": [], "selection": {}}
    try:
        for dataset in sorted(allowed_datasets):
            dataset_jobs = [config for config in jobs if config["data"] == dataset]
            trials = {}
            for config in dataset_jobs:
                if config["seed"] != 42:
                    raise ValueError("Validation search uses seed 42; final evaluation uses 42,43,44")
                run_dir = run(config)
                result = json.loads((run_dir / "validation_metrics.json").read_text())
                if result["status"] != "validation_only" or result["test_evaluated"]:
                    raise ValueError("A search trial evaluated test data")
                key = tuple(config[name] for name in ("learning_rate", "weight_decay", "dropout"))
                trials.setdefault(key, []).append((config, result["metrics"]["MSE"], str(run_dir)))
            for values in trials.values():
                if len(values) != len(allowed_horizons) or {row[0]["pred_len"] for row in values} != allowed_horizons:
                    raise ValueError("Incomplete horizon grid in validation search")
            winner = min(trials, key=lambda key: sum(row[1] for row in trials[key]) / len(trials[key]))
            manifest["selection"][dataset] = {"parameters": dict(zip(("learning_rate", "weight_decay", "dropout"), winner)),
                "criterion": "mean_validation_MSE_over_horizons", "validation_seed": 42,
                "trials": [{"parameters": list(key), "validation_MSE": sum(row[1] for row in values) / len(values),
                            "runs": [row[2] for row in values]} for key, values in trials.items()]}
            for selected, seed in itertools.product(trials[winner], (42, 43, 44)):
                config = {**selected[0], "validation_only": False, "seed": seed,
                          "output_dir": str(directory / "runs")}
                config_path = directory / "configs" / f"{dataset}_H{config['pred_len']}_s{seed}.json"
                write_json(config_path, config)
                run_dir = run(config)
                manifest["jobs"].append({"returncode": 0, "metrics": str(run_dir / "metrics.json"), "config": str(config_path)})
                write_json(directory / "manifest.json", manifest)
        manifest["status"] = "complete"
        write_json(directory / "manifest.json", manifest)
        print(f"Aggregate: python aggregate_results.py --manifest {directory / 'manifest.json'}")
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(directory / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
