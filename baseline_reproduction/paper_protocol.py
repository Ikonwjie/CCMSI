def align_case(case):
    architecture = case["baseline_resolved_config"]
    model = case["model"]
    case["protocol_version"] = "manuscript-aligned-v3"
    case["epochs"] = 10 if model == "itransformer" else 20
    case["learning_rate"] = {"calf": 0.0005, "timellm": 0.01}.get(model, 0.0001)
    architecture["recommended_learning_rate"] = case["learning_rate"]
    if model == "itransformer" and architecture["d_model"] not in {256, 512}:
        architecture["d_ff"] = round(architecture["d_ff"] * 256 / architecture["d_model"])
        architecture["d_model"] = 256
    if model == "timesnet" and architecture["d_model"] not in {16, 32, 64}:
        architecture["d_ff"] = round(architecture["d_ff"] * 64 / architecture["d_model"])
        architecture["d_model"] = 64
    if model == "gpt4ts":
        architecture["n_heads"] = 12
    for key in ("seq_len", "enc_in"):
        architecture[key] = case[key]
    architecture["dec_in"] = architecture["c_out"] = case["enc_in"]
    if case["suite"] == "zero_shot_source":
        if case["enc_in"] != 7 or case["features"] != "M":
            raise ValueError("Zero-shot source training requires seven channels")
        case.update(scale=True, scaler_fit_percent=100, scaler_fit_protocol="full_training_split",
                    zero_shot_scaler_protocol="dataset_training_split", channel_independent=False,
                    protocol_version="grouped-zero-shot-v4")
    return case
