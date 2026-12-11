import copy
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"timemixer": "TimeMixer", "timexer": "TimeXer", "timecma": "TimeCMA",
         "s2ip": "S2IP-LLM", "fsca": "FSCA", "freqllm": "FreqLLM"}
KEYS = {name: key for key, name in NAMES.items()}
LLM_MODELS = {"timecma", "s2ip", "fsca", "freqllm"}


def public_cases(suite="long_term"):
    templates = json.loads((ROOT / "configs/additional_long_term.json").read_text())["cases"]
    if suite == "lookback":
        templates = [{**case, "seq_len": length} for case in templates
                     if case["model"] in {"timemixer", "timexer"}
                     for length in (96, 192, 336, 512)]
    output = []
    for template in templates:
        for seed in (42, 43, 44):
            case = copy.deepcopy(template)
            case.update(seed=seed, profile="public", suite=suite, protocol_version="manuscript-aligned-v3")
            runtime = case["baseline_runtime_config"]
            runtime["seq_len"] = runtime["baseline_options"]["seq_len"] = case["seq_len"]
            runtime["seed"] = runtime["baseline_options"]["seed"] = seed
            digest = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:12]
            case["case_id"] = f"public_{case['model']}_{case['dataset']}_h{case['pred_len']}_s{seed}_{digest}"
            output.append(case)
    return output


def prepare_case(case, data_path, gpt2_path, output_root, device):
    case = copy.deepcopy(case)
    case.update(root_path=str(data_path.parent), data_path=str(data_path), device=device,
                backbone_path=gpt2_path)
    runtime = case["baseline_runtime_config"]
    runtime.update(root_path=str(data_path.parent), data_path=data_path.name, device=device,
                   backbone_path=gpt2_path)
    options = runtime["baseline_options"]
    options.update(device=device, backbone_path=gpt2_path)
    if case["model"] == "timecma":
        options["prompt_cache_dir"] = str(output_root / "timecma_embeddings")
    return case


def check_dependencies(cases):
    if any(c["model"] == "fsca" for c in cases) and importlib.util.find_spec("torch_geometric") is None:
        raise ModuleNotFoundError("FSCA requires torch-geometric==2.3.0; install requirements.txt")


def validate_runtime(config):
    if config.get("max_train_batches", 0) or config.get("max_eval_batches", 0):
        raise ValueError("Experiments require complete training, validation and test loaders")
    if config["model_name"] not in KEYS:
        raise ValueError("Unknown imported baseline")
    if config["data"] not in {"ETTh1", "ETTm2", "Weather", "Electricity"}:
        raise ValueError("The imported matrix covers ETTh1, ETTm2, Weather and Electricity")
    allowed_lengths = {96, 192, 336, 512} if config["model_name"] in {"TimeMixer", "TimeXer"} else {96}
    if config["task"] != "long_term" or config["seq_len"] not in allowed_lengths or config["percent"] != 100:
        raise ValueError(f"The imported recipe requires long_term, L in {sorted(allowed_lengths)} and full training data")
    if config["pred_len"] not in {96, 192, 336, 720}:
        raise ValueError("Unsupported imported horizon")
    for key in ("batch_size", "eval_batch_size", "epochs", "patience"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be positive")
    options = config["baseline_options"]
    if config['model_name'] == 'FSCA' and (not options.get('pretrain') or not options.get('is_gpt')):
        raise ValueError('FSCA experiments require the local pretrained GPT-2 backbone')
    if config['model_name'] == 'S2IP-LLM' and not options.get('pretrained'):
        raise ValueError('S2IP-LLM experiments require the local pretrained GPT-2 backbone')
    for key in ("seed", "seq_len", "pred_len", "enc_in", "batch_size", "device", "backbone_path"):
        if options[key] != config[key]:
            raise ValueError(f"Baseline options disagree with runtime: {key}")
    if not config["scale"] or config["scaler_fit_protocol"] != "full_training_split":
        raise ValueError("Imported experiments use a full-training-split StandardScaler")
    return config
