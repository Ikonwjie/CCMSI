#!/usr/bin/env python

from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
ORIGINAL_MODELS = ("calf", "timellm", "gpt4ts", "patchtst", "itransformer", "crossformer", "timesnet", "micn", "dlinear")
ADDITIONAL_MODELS = ("timemixer", "timexer", "timecma", "s2ip", "fsca", "freqllm")
MODELS = ORIGINAL_MODELS + ADDITIONAL_MODELS
SUITES = ("long_term", "m4", "reduced_data", "short_ett", "source_short_term", "zero_shot_source", "weather_short", "noise", "lookback")


def selections(raw):
    return {part.strip() for part in raw.split(",") if part.strip()}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=(*SUITES, "all"), default="long_term")
    p.add_argument("--profile", choices=("public", "recorded"), default="public",
                   help="public: complete three-seed settings; recorded: retained recorded configurations")
    p.add_argument("--models", default="all", help="Comma-separated model identifiers")
    p.add_argument("--datasets", help="ETTh1,ETTh2,ETTm1,ETTm2,Weather,Electricity,Traffic or M4")
    p.add_argument("--horizons", help="Comma-separated prediction lengths")
    p.add_argument("--lookbacks", help="Filter input lengths, e.g. 96,192,336,512")
    p.add_argument("--seeds", help="Filter seeds in the selected profile")
    p.add_argument("--percent", help="Filter training percentages; low-data suites contain only 10,25,50")
    p.add_argument("--groups", help="M4 seasonal groups, comma separated")
    p.add_argument("--limit", type=int)
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("BASELINE_DATA_ROOT", ROOT.parent / "dataset")))
    p.add_argument("--gpt2-path", type=Path, default=Path(os.environ["GPT2_PATH"]) if os.environ.get("GPT2_PATH") else None)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    p.add_argument("--naive2-path", type=Path, help="M4 Naive2 CSV; defaults to the M4 data directory")
    p.add_argument("--gpus", default="0", help="Physical GPU indices; one independent process per GPU")
    p.add_argument("--cpu", action="store_true", help="Run sequentially on CPU")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dry-run", action="store_true", help="List selected cases without importing torch or loading resources")
    p.add_argument("--export-configs", type=Path, help="Export selected complete configurations as JSON without training or loading resources")
    p.add_argument("--check", action="store_true", help="Check local data and model resources")
    p.add_argument("--rerun", action="store_true", help="Rerun an existing case in this output directory")
    return p


def select_cases(args):
    allowed = set(MODELS) if args.models == "all" else selections(args.models)
    if not allowed or allowed - set(MODELS):
        raise ValueError(f"Unknown/empty model selection: {sorted(allowed - set(MODELS))}")
    if args.models != "all" and allowed & set(ADDITIONAL_MODELS):
        if args.profile != "public" or args.suite not in {"long_term", "lookback", "all"}:
            raise ValueError("Imported baselines support public long_term and lookback suites")
    cases = []
    for suite in SUITES if args.suite == "all" else [args.suite]:
        if args.profile == "public":
            from public_grid import public_cases
            cases.extend(public_cases(suite))
            if suite in {"long_term", "lookback"}:
                from additional.configuration import public_cases as additional_cases
                cases.extend(additional_cases(suite))
        else:
            if suite in {"noise", "lookback"}:
                if args.suite == "all":
                    continue
                raise ValueError("Noise/lookback settings are available in --profile public")
            cases.extend(json.loads((ROOT / "configs" / f"{suite}.json").read_text())["cases"])
    cases = [c for c in cases if c["model"] in allowed]
    for field, raw in (("dataset", args.datasets), ("pred_len", args.horizons), ("seed", args.seeds),
                       ("percent", args.percent), ("seasonal_patterns", args.groups), ("seq_len", args.lookbacks)):
        if raw:
            values = selections(raw)
            cases = [c for c in cases if str(c.get(field, "")) in values]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("No cases match this selection; use --dry-run without the filters")
    return cases


def find_data(root, dataset):
    candidates = [root / "ETT-small" / f"{dataset}.csv", root / f"{dataset}.csv"]
    if dataset == "Weather":
        candidates = [root / "weather/weather.csv", root / "ETT-small/weather.csv", root / "weather.csv"]
    elif dataset in {"Electricity", "Traffic"}:
        filename = dataset.lower() + ".csv"
        candidates = [root / dataset.lower() / filename, root / "ETT-small" / filename, root / filename]
    elif dataset == "M4":
        candidates = [root / "m4", root / "M4", root]
        return next((p for p in candidates if (p / "Train").is_dir() and (p / "Test").is_dir()), candidates[0])
    return next((p for p in candidates if p.is_file()), candidates[0])


def local_gpt2(explicit):
    if explicit:
        path = explicit.expanduser().resolve()
    else:
        from transformers.utils.hub import cached_file
        try:
            path = Path(cached_file("gpt2", "config.json", local_files_only=True)).parent
        except (OSError, TypeError) as exc:
            raise FileNotFoundError("Local GPT-2 not found. Pass --gpt2-path /path/to/gpt2 or set GPT2_PATH; nothing is downloaded.") from exc
    required = ["config.json", "vocab.json", "merges.txt"]
    missing = [name for name in required if not (path / name).is_file()]
    if not any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json")):
        missing.append("GPT-2 weights")
    if missing:
        raise FileNotFoundError(f"Incomplete local GPT-2 at {path}: {missing}")
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "gpt2" or config.get("n_embd") != 768 or config.get("n_layer") != 12 or config.get("n_head") != 12:
        raise ValueError("These experiments require local GPT-2 base: hidden=768, pretrained layers=12, heads=12; the retained layer count is model-specific")
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if (path / name).is_file():
            index = json.loads((path / name).read_text())
            absent = [part for part in set(index["weight_map"].values()) if not (path / part).is_file()]
            if absent:
                raise FileNotFoundError(f"Missing GPT-2 weight shards: {absent}")
    return path


def prepare_cases(cases, args):
    data_root = args.data_root.expanduser().resolve()
    need_llm = any(c["model"] in {"calf", "timellm", "gpt4ts", "timecma", "s2ip", "fsca", "freqllm"} for c in cases)
    gpt2 = str(local_gpt2(args.gpt2_path)) if need_llm else "unused"
    prepared = []
    for original in cases:
        if original["model"] in ADDITIONAL_MODELS:
            from additional.configuration import prepare_case
            prepared.append(prepare_case(original, find_data(data_root, original["dataset"]),
                                         gpt2, args.output_dir.expanduser().resolve(),
                                         "cpu" if args.cpu else "cuda:0"))
            continue
        c = copy.deepcopy(original)
        c["root_path"] = str(find_data(data_root, "M4") if c["dataset"] == "M4" else data_root)
        c["data_path"] = str(find_data(data_root, c["dataset"]))
        if c["dataset"] == "M4":
            c["naive2_path"] = str(args.naive2_path.expanduser().resolve() if args.naive2_path
                                   else Path(c["root_path"]) / "submission-Naive2.csv")
        c["device"] = "cpu" if args.cpu else "cuda:0"
        c["backbone_path"] = gpt2
        arch = c["baseline_resolved_config"]
        if "backbone_path" in arch:
            arch["backbone_path"] = gpt2
        for key in ("word_embedding_path",):
            if arch.get(key):
                arch[key] = str(ROOT / arch[key])

        c["target_data_paths"] = {name: str(find_data(data_root, name)) for name in c.get("zero_shot_targets", [])}
        prepared.append(c)
    return prepared


def preflight(cases):
    from additional.configuration import check_dependencies
    check_dependencies(cases)
    expected = json.loads((ROOT / "configs/data_sha256.json").read_text())
    if any(c["model"] == "calf" for c in cases):
        pca = ROOT.parent / "weights/calf/wte_pca_500.pt"
        if not pca.is_file():
            raise FileNotFoundError("Run python scripts/prepare_calf.py --gpt2-path /path/to/gpt2")
    checked = set()
    for c in cases:
        paths = [(c["dataset"], Path(c["data_path"]))]
        paths += [(name, Path(path)) for name, path in c.get("target_data_paths", {}).items()]
        if c["dataset"] == "M4":
            group = c["seasonal_patterns"]
            paths = [("M4", Path(c["root_path"]) / folder / f"{group}-{suffix}.csv")
                     for folder, suffix in (("Train", "train"), ("Test", "test"))]
            paths.append(("Naive2", Path(c["naive2_path"])))
        for name, path in paths:
            if path in checked:
                continue
            if not path.is_file():
                raise FileNotFoundError(f"Missing local data: {path}; check --data-root.")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if name in expected and digest != expected[name]:
                raise ValueError(f"Unexpected dataset checksum: {path}; SHA256={digest}")
            print(f"DATA OK {path}", flush=True)
            checked.add(path)
    print(f"CHECK OK: {len(cases)} configurations; local data and resources ready", flush=True)


def gpu_inventory():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
                            text=True, capture_output=True, check=True)
    return dict(line.strip().split(", ", 1) for line in result.stdout.splitlines() if line.strip())


def busy_gpus(inventory):
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits"],
                            text=True, capture_output=True, check=True)
    busy = set(result.stdout.splitlines())
    return {index for index, uuid in inventory.items() if uuid in busy}


def execute(cases, args):
    from suite.provenance import implementation_sha256
    signature = implementation_sha256()
    out = args.output_dir.expanduser().resolve()
    resources = ["cpu"] if args.cpu else args.gpus.split(",")
    if len(set(resources)) != len(resources) or (not args.cpu and any(not r.isdigit() for r in resources)):
        raise ValueError("--gpus must contain distinct physical GPU indices")
    inventory = {} if args.cpu else gpu_inventory()
    if not args.cpu and set(resources) - set(inventory):
        raise ValueError(f"Selected GPUs are unavailable: {resources}")
    queue = []
    skipped = 0
    for c in cases:
        result_path = out / c["suite"] / "results" / c["case_id"] / "result.json"
        if result_path.exists() and not args.rerun:
            previous = json.loads(result_path.read_text())
            if previous.get("status") == "completed":
                old = dict(previous["config"])
                old.pop("implementation_sha256", None)
                if old != c or previous.get("implementation_sha256") != signature:
                    raise ValueError(f"Existing output has different configuration/code: {result_path}; use a new --output-dir")
                skipped += 1
                continue
        queue.append(c)
    running = {}
    failures = []
    try:
        while queue or running:
            for resource, (proc, c, handle, log) in list(running.items()):
                code = proc.poll()
                if code is not None:
                    handle.close()
                    del running[resource]
                    print(f"{'DONE' if code == 0 else 'FAILED'} {c['suite']} {c['case_id']} log={log}", flush=True)
                    if code:
                        failures.append({"suite": c["suite"], "case_id": c["case_id"], "exit_code": code, "log": str(log)})
            occupied = set() if args.cpu or not queue else busy_gpus(inventory)
            if queue and not running and all(r in occupied for r in resources):
                raise RuntimeError(f"Selected GPUs {resources} are busy; no training was launched. Retry with available --gpus.")
            for resource in resources:
                if not queue or resource in running or resource in occupied:
                    continue
                c = queue.pop(0)
                folder = out / c["suite"]
                casefile = folder / "cases" / (c["case_id"] + ".json")
                casefile.parent.mkdir(parents=True, exist_ok=True)
                casefile.write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n")
                log = folder / "logs" / (c["case_id"] + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                handle = log.open("w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if args.cpu else resource,
                           BASELINE_DATA_ROOT=str(args.data_root.expanduser().resolve()), BASELINE_OUTPUT_ROOT=str(out),
                           BASELINE_SUITE=c["suite"], OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
                cmd = [sys.executable, "-m", "suite.train", "--case-file", str(casefile)]
                if c["model"] in ADDITIONAL_MODELS:
                    cmd = [sys.executable, str(ROOT / "additional/train.py"), "--case-file", str(casefile)]
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                running[resource] = (proc, c, handle, log)
                print(f"START GPU={resource} {c['suite']} {c['case_id']} log={log}", flush=True)
            if running:
                time.sleep(1)
    finally:
        for proc, _, handle, _ in running.values():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
    from aggregate import aggregate
    aggregate(out)
    print(json.dumps({"selected": len(cases), "skipped_completed": skipped, "failures": failures}, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


def main():
    args = parser().parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    cases = select_cases(args)
    print(json.dumps({"cases": len(cases), "by_suite": dict(Counter(c["suite"] for c in cases)),
                      "by_model": dict(Counter(c["model"] for c in cases))}, ensure_ascii=False, indent=2))
    if args.export_configs:
        args.export_configs.parent.mkdir(parents=True, exist_ok=True)
        args.export_configs.write_text(json.dumps({"status": "planned_unmeasured", "cases": cases}, indent=2) + "\n")
        print(f"Exported {len(cases)} configurations: {args.export_configs}")
        return
    if args.dry_run:
        for c in cases:
            print(f"{c['suite']:18} {c['model']:12} {c['dataset']:8} {c.get('seasonal_patterns', ''):10} L={c['seq_len']} H={c['pred_len']} p={c['percent']} seed={c['seed']}")
        return
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cases = prepare_cases(cases, args)
    preflight(cases)
    if not args.check:
        execute(cases, args)


if __name__ == "__main__":
    main()
