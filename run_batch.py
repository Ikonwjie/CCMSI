import argparse
import itertools
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone

from run_experiment import parse_overrides, check_resources
from utils.reproduction import PROJECT_ROOT, load_config, resolve_path, validate_config, write_json


def expand_suite(suite, extra=None):
    keys = list(suite.get("grid", {}))
    combinations = list(itertools.product(*(suite.get("grid", {})[key] for key in keys)))
    for path, variant in itertools.product(suite["configs"], suite.get("variants", [{}])):
        for values in combinations:
            overrides = {**suite.get("overrides", {}), **dict(zip(keys, values)), **variant, **(extra or {})}
            yield path, overrides, validate_config(load_config(resolve_path(path), overrides))


def main():
    parser = argparse.ArgumentParser(description="Sequential, fail-fast multi-seed experiment suite")
    parser.add_argument("--suite", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check resources without training")
    parser.add_argument("--datasets", help="Comma-separated dataset names")
    parser.add_argument("--seeds", help="Comma-separated seeds in the suite")
    parser.add_argument("--horizons", help="Comma-separated prediction lengths")
    parser.add_argument("--lookbacks", help="Comma-separated input lengths")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    suite = json.loads(resolve_path(args.suite).read_text(encoding="utf-8"))
    jobs = list(expand_suite(suite, parse_overrides(args.set)))
    for field, raw in (("data", args.datasets), ("seed", args.seeds), ("pred_len", args.horizons), ("seq_len", args.lookbacks)):
        if raw:
            allowed = set(raw.split(","))
            jobs = [job for job in jobs if str(job[2][field]) in allowed]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        jobs = jobs[:args.limit]
    if not jobs:
        parser.error("No configurations match the filters")
    if args.check and not args.dry_run:
        checked = set()
        for _, _, config in jobs:
            key = tuple(str(config[k]) for k in ("backbone_path", "hidden_size", "gpt_layers", "root_path", "data_path", "frequency", "source_checkpoint", "vocab_embedding_mode"))
            if key not in checked:
                print(json.dumps(check_resources(config)))
                checked.add(key)
        print(f"Resources checked for {len(jobs)} configurations; no training launched")
        return
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    batch_dir = resolve_path("results/batches") / batch_id
    manifest = {"status": "running", "suite": args.suite, "jobs": [], "expected_jobs": len(jobs)}
    for index, (path, overrides, config) in enumerate(jobs):
        job_dir = resolve_path(config["output_dir"]) / batch_id / f"job_{index:03d}"
        overrides["output_dir"] = str(job_dir)
        command = [sys.executable, str(PROJECT_ROOT / "run_experiment.py"), "--config", str(resolve_path(path))]
        for key, value in overrides.items():
            command += ["--set", f"{key}={json.dumps(value)}"]
        if args.dry_run:
            print(json.dumps({"index": index, "command": command}, ensure_ascii=False))
            continue
        write_json(batch_dir / "manifest.json", manifest)
        completed = subprocess.run(command, cwd=PROJECT_ROOT)
        result_name = "validation_metrics.json" if config["validation_only"] else "metrics.json"
        results = list(job_dir.glob(f"*/{result_name}"))
        record = {"index": index, "command": command, "returncode": completed.returncode, "metrics": str(results[0]) if len(results) == 1 else None}
        manifest["jobs"].append(record)
        if completed.returncode or len(results) != 1:
            manifest["status"] = "failed"
            write_json(batch_dir / "manifest.json", manifest)
            raise SystemExit(f"Job failed; inspect {batch_dir / 'manifest.json'}")
        write_json(batch_dir / "manifest.json", manifest)
    if not args.dry_run:
        manifest["status"] = "complete"
        write_json(batch_dir / "manifest.json", manifest)
        print(f"Aggregate with: python aggregate_results.py --manifest {batch_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
