import copy
import hashlib
import json
from pathlib import Path

if __package__:
    from .paper_protocol import align_case
else:
    from paper_protocol import align_case

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)


def public_cases(suite):
    source_suite = "long_term" if suite in {"reduced_data", "noise", "lookback"} else suite
    templates = json.loads((ROOT / "configs" / f"{source_suite}.json").read_text())["cases"]
    if suite in {"long_term", "reduced_data", "lookback"}:
        extra = json.loads((ROOT / "configs/additional_datasets.json").read_text())["cases"]
        templates += extra
    if suite == "reduced_data":
        templates = [{**c, "percent": percent, "experiment": "reduced_data",
                      "scaler_fit_percent": 100, "scaler_fit_protocol": "full_training_split"}
                     for c in templates for percent in (10, 25, 50)]
    if suite == "noise":
        templates = [{**c, "test_noise_factor": factor, "test_noise_seed": 2026}
                     for c in templates if c["dataset"] == "ETTh1" and c["pred_len"] == 96
                     and c["model"] in {"calf", "patchtst", "timesnet", "dlinear"}
                     for factor in (0.0, 0.1, 0.3, 0.5)]
    if suite == "lookback":
        templates = [{**case, "seq_len": length} for case in templates
                     if case["model"] in {"calf", "patchtst", "dlinear", "itransformer"}
                     and case["dataset"] in {"ETTh1", "ETTm2", "Weather", "Electricity"}
                     for length in (96, 192, 336, 512)]
    if suite == "zero_shot_source":
        templates = [{**case, "zero_shot_targets": [*case["zero_shot_targets"], "Weather"]}
                     if case["dataset"] == "ETTh1" else case for case in templates]
    seen = set()
    output = []
    for template in templates:

        key = tuple(template.get(k) for k in ("model", "dataset", "seq_len", "pred_len", "percent", "seasonal_patterns", "test_noise_factor", "channel_independent"))
        if key in seen:
            continue
        seen.add(key)
        for seed in SEEDS:
            c = copy.deepcopy(template)
            c.pop("case_id", None)
            c.update(seed=seed, epochs=20, patience=5, suite=suite, profile="public")
            c = align_case(c)
            digest = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
            c["case_id"] = f"public_{c['model']}_{c['dataset']}_h{c['pred_len']}_s{seed}_{digest}"
            output.append(c)
    return output
