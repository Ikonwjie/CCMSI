import math
import tempfile
from pathlib import Path

import numpy as np
import torch


def kernel_local_share(patches, radius, neighborhood=2):
    positions = torch.arange(patches, dtype=torch.float64)
    distances = (positions[:, None] - positions[None, :]).abs()
    weights = torch.softmax((-distances / 2).masked_fill(distances > radius, -torch.inf), dim=-1)
    return float((weights * (distances <= neighborhood)).sum(dim=-1).mean())


@torch.no_grad()
def diagnose(model, loader, config, run_dir):
    if not hasattr(model, "p2t_adapter") or config["inference_selection"] != "argmax":
        raise ValueError("Mechanism diagnostics require CCMSI with deterministic argmax inference")
    previous_training = model.training
    model.eval()
    model._diagnostics_enabled = True
    tokens_used = set()
    sequence_count = token_count_sum = transition_count = anchor_count = 0
    drift_sum = entropy_sum = 0.0
    bridges = {}
    modes = config["mode_clusters"]
    gamma_sum = np.zeros(modes, dtype=np.float64)
    try:
        with tempfile.TemporaryDirectory(prefix="diagnostic_", dir=run_dir) as temporary:
            root = Path(temporary)
            with (root / "distances.bin").open("wb") as distances_file, (root / "switches.bin").open("wb") as switches_file, (root / "gamma.bin").open("wb") as gamma_file:
                for inputs, _, _ in loader:
                    model(inputs.to(config["device"]), mode="test")
                    record = model._last_diagnostics
                    tokens = record["token_ids"].cpu().numpy()
                    if (tokens < 0).any():
                        raise ValueError("Token diagnostics require a discrete vocabulary branch")
                    tokens_used.update(np.unique(tokens).tolist())
                    sequence_count += len(tokens)
                    token_count_sum += sum(len(np.unique(row)) for row in tokens)
                    distances = record["patch_l2"].cpu().numpy().astype(np.float64).reshape(-1)
                    switches = (tokens[:, 1:] != tokens[:, :-1]).astype(np.uint8).reshape(-1)
                    distances.tofile(distances_file)
                    switches.tofile(switches_file)
                    transition_count += len(distances)
                    drift_sum += record["cosine_drift"].double().sum().item()
                    gamma_tensor = record["basis_weights"]
                    if gamma_tensor is not None:
                        gamma = gamma_tensor.cpu().numpy().astype(np.float64).reshape(-1, modes)
                        gamma.tofile(gamma_file)
                        gamma_sum += gamma.sum(axis=0)
                        entropy_sum += float(-(gamma * np.log(np.maximum(gamma, 1e-12))).sum())
                        anchor_count += len(gamma)
                    for layer, values in record["bridges"].items():
                        summary = bridges.setdefault(layer, {"positions": 0, "above_077": 0, "gate_sum": 0.0,
                                                              "agreement_sum": 0.0, "stability_sum": 0.0})
                        summary["positions"] += values["agreement"].numel()
                        summary["above_077"] += int((values["agreement"] > 0.77).sum())
                        summary["gate_sum"] += values["bridge_gate"].double().sum().item()
                        summary["agreement_sum"] += values["agreement"].double().sum().item()
                        summary["stability_sum"] += values["stability_gate"].double().sum().item()
            if not sequence_count or not transition_count:
                raise ValueError("Diagnostics require nonempty sequences with at least two patches")
            distances = np.memmap(root / "distances.bin", dtype=np.float64, mode="r")
            switches = np.memmap(root / "switches.bin", dtype=np.uint8, mode="r")
            threshold = float(np.quantile(distances, 0.8))
            smooth_count = abrupt_count = smooth_switches = abrupt_switches = 0
            for start in range(0, transition_count, 100000):
                smooth = distances[start:start + 100000] <= threshold
                changed = np.array(switches[start:start + 100000])
                smooth_count += int(smooth.sum())
                abrupt_count += int((~smooth).sum())
                smooth_switches += int(changed[smooth].sum())
                abrupt_switches += int(changed[~smooth].sum())
            del distances, switches
            relative_variation = {}
            if anchor_count:
                gamma = np.memmap(root / "gamma.bin", dtype=np.float64, mode="r", shape=(anchor_count, modes))
                mean_gamma = gamma_sum / anchor_count
                for name in ("translation_a", "translation_b"):
                    bases = getattr(model.p2t_adapter, name).detach().cpu().double().flatten(1)
                    gram = (bases @ bases.T).numpy()
                    norm_sum = centered_sum = 0.0
                    for start in range(0, anchor_count, 10000):
                        chunk = np.array(gamma[start:start + 10000])
                        centered = chunk - mean_gamma
                        norm_sum += np.sqrt(np.maximum(np.einsum("bi,ij,bj->b", chunk, gram, chunk), 0)).sum()
                        centered_sum += np.sqrt(np.maximum(np.einsum("bi,ij,bj->b", centered, gram, centered), 0)).sum()
                    relative_variation[name] = float(centered_sum / norm_sum) if norm_sum else None
                del gamma
            patches = (config["seq_len"] - config["patch_len"]) // config["stride"] + 1
            entropy = entropy_sum / anchor_count if anchor_count else None
            return {
                "status": "measured_checkpoint_diagnostics", "scope": "complete_test_split",
                "sequence_unit": "one channel in one test window", "sequences": sequence_count,
                "transitions": transition_count, "anchors": anchor_count,
                "overall_tsr": (smooth_switches + abrupt_switches) / transition_count,
                "smooth_tsr": smooth_switches / smooth_count if smooth_count else None,
                "abrupt_tsr": abrupt_switches / abrupt_count if abrupt_count else None,
                "smooth_threshold_quantile": 0.8, "smooth_patch_l2_threshold": threshold,
                "threshold_ties": "assigned_to_smooth", "adjacent_cosine_drift": drift_sum / transition_count,
                "distinct_tokens": len(tokens_used), "mean_distinct_tokens_per_sequence": token_count_sum / sequence_count,
                "vocabulary_size": model.text_embedding_bank.shape[0], "mode_entropy": entropy,
                "normalized_mode_entropy": entropy / math.log(modes) if entropy is not None and modes > 1 else None,
                "relative_dynamic_variation": relative_variation,
                "analytic_local_weight_share": kernel_local_share(patches, config["p2t_anchor_radius"]),
                "bridge_lambda": float(model.selective_bridge.bridge_scale),
                "bridge_layers": {layer: {"agreement_above_077_share": values["above_077"] / values["positions"],
                                          "mean_agreement": values["agreement_sum"] / values["positions"],
                                          "mean_stability": values["stability_sum"] / values["positions"],
                                          "mean_gate": values["gate_sum"] / values["positions"]}
                                  for layer, values in bridges.items()},
            }
    finally:
        model._diagnostics_enabled = False
        model._last_diagnostics = {}
        model.train(previous_training)
