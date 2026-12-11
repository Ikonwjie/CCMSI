from __future__ import annotations

import os
from pathlib import Path
import hashlib
import re
import shlex
import sys
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from torch import nn


HERE = Path(__file__).resolve().parent
FIG10 = HERE / "fig10_source"
PAPER_BASELINES = ("calf", "timellm", "gpt4ts", "patchtst", "itransformer",
                   "crossformer", "timesnet", "micn", "dlinear")
TSL_NAMES = {"patchtst": "PatchTST", "itransformer": "iTransformer",
             "crossformer": "Crossformer", "timesnet": "TimesNet",
             "micn": "MICN", "dlinear": "DLinear"}


def resolve_config(case: dict) -> dict:

    kind = case["model"].lower()
    if kind not in PAPER_BASELINES:
        raise ValueError(f"Unknown baseline: {kind}")
    if "baseline_resolved_config" not in case:
        raise ValueError("Use a saved case from configs/: baseline_resolved_config is required")
    resolved = dict(case["baseline_resolved_config"])
    expected = {"seq_len": int(case["seq_len"]), "pred_len": int(case["pred_len"]),
                "enc_in": int(case["enc_in"]), "dec_in": int(case["enc_in"]),
                "c_out": int(case["enc_in"]), "baseline_kind": kind}
    wrong = {key: (resolved.get(key), value) for key, value in expected.items()
             if resolved.get(key) != value}
    if wrong:
        raise ValueError(f"Saved model configuration disagrees with case: {wrong}")
    if kind in {"calf", "timellm", "gpt4ts"}:
        if not Path(resolved["backbone_path"]).is_dir():
            raise FileNotFoundError("Pass an existing GPT-2 directory using --gpt2-path or GPT2_PATH")
    if kind == "timellm" and resolved.get("llm_model") != "GPT2":
        raise ValueError("This reproduction package preserves the recorded GPT-2 experiments")
    if kind == "gpt4ts" and (not resolved.get("pretrain") or not resolved.get("is_gpt")):
        raise ValueError("GPT4TS experiments require the local pretrained GPT-2 backbone")
    if kind == "calf":
        resolved["word_embedding_path"] = str(HERE.parents[1] / "weights/calf/wte_pca_500.pt")
        if not Path(resolved["word_embedding_path"]).is_file():
            raise FileNotFoundError("Run python scripts/prepare_calf.py --gpt2-path /path/to/gpt2")
    return resolved


class PaperBaseline(nn.Module):
    def __init__(self, case: dict, device: torch.device):
        super().__init__()
        self.kind = case["model"].lower()
        self.resolved_config = resolve_config(case)
        self.expected_channels = int(case["enc_in"])
        cfg = SimpleNamespace(**self.resolved_config)
        if self.kind in TSL_NAMES:
            from importlib import import_module
            model_class = import_module(f"baselines.vendor_tsl.models.{TSL_NAMES[self.kind]}").Model
            if self.kind == "patchtst":
                self.model = model_class(cfg, patch_len=cfg.patch_len, stride=cfg.stride)
            else:
                self.model = model_class(cfg)
        else:


            if str(FIG10) not in sys.path:
                sys.path.insert(0, str(FIG10))
            if self.kind == "calf":
                from fig10_vendor.calf.models.CALF import Model
                self.model = Model(cfg, device)
            elif self.kind == "gpt4ts":
                from fig10_vendor.gpt4ts import GPT4TS
                self.model = GPT4TS(cfg, device)
            elif self.kind == "timellm":
                from fig10_vendor.timellm.models.TimeLLM import Model
                self.model = Model(cfg)
        self.to(device=device, dtype=torch.float32)

    def _time_mark(self, mark: torch.Tensor | None, x: torch.Tensor,
                   expected_len: int, label: str) -> torch.Tensor | None:
        if mark is None:
            return None
        if mark.ndim != 3 or mark.shape[:2] != (x.shape[0], expected_len):
            raise ValueError(f"{label} mark must be [batch,{expected_len},features]; got {tuple(mark.shape)}")


        expected_width = 4 if self.resolved_config["freq"] == "h" else 5
        if mark.shape[-1] == 5 and expected_width == 4:
            mark = mark[..., 1:]
        if mark.shape[-1] != expected_width:
            raise ValueError(f"{label} mark has {mark.shape[-1]} features; {self.kind} expects {expected_width}")
        if not torch.isfinite(mark).all() or bool((mark.abs() > 0.51).any()):
            raise ValueError(f"{label} mark must contain normalized timeF features in [-0.5,0.5]")
        return mark.to(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor, mode: str = "eval",
                x_mark_enc: torch.Tensor | None = None,
                x_mark_dec: torch.Tensor | None = None):
        if x.ndim != 3 or x.shape[-1] != self.expected_channels:
            raise ValueError(f"{self.kind} requires {self.expected_channels} channels; got {tuple(x.shape)}")
        if self.kind == "calf":
            result = self.model(x)
            prediction = result["outputs_time"]
            if mode == "train":
                criterion = nn.L1Loss()
                features = sum(0.8 ** i * criterion(a, b) for i, (a, b) in enumerate(
                    zip(result["intermidiate_time"][::-1], result["intermidiate_text"][::-1])))
                auxiliary = criterion(prediction, result["outputs_text"]) + 0.01 * features
                return prediction, auxiliary
        elif self.kind == "gpt4ts":
            prediction = self.model(x, 0)
        else:
            label_len = min(int(self.resolved_config["label_len"]), x.shape[1])
            decoder = torch.cat((x[:, -label_len:], x.new_zeros(x.shape[0],
                                  int(self.resolved_config["pred_len"]), x.shape[2])), dim=1)
            if self.kind in {"timesnet", "micn", "itransformer"}:
                if (x_mark_enc is None) != (x_mark_dec is None):
                    raise ValueError("Encoder and decoder time marks must be provided together")
                mark_enc = self._time_mark(x_mark_enc, x, x.shape[1], "encoder")
                future = self._time_mark(x_mark_dec, x,
                    x_mark_dec.shape[1] if x_mark_dec is not None else 0, "decoder")
                if future is not None and future.shape[1] < self.resolved_config["pred_len"]:
                    raise ValueError("Decoder time marks do not cover the prediction horizon")
                mark_dec = (torch.cat((mark_enc[:, -label_len:], future[:, -self.resolved_config["pred_len"]:]), dim=1)
                            if mark_enc is not None and future is not None else None)
            else:
                mark_enc = mark_dec = None
            prediction = self.model(x, mark_enc, decoder, mark_dec)
        if prediction.shape != (x.shape[0], self.resolved_config["pred_len"], x.shape[2]):
            raise RuntimeError(f"{self.kind} returned invalid shape {tuple(prediction.shape)}")
        return (prediction, prediction.new_zeros(())) if mode == "train" else prediction


def make_model(case: dict, training_data=None, checkpoint_dir=None) -> PaperBaseline:

    return PaperBaseline(case, torch.device(case.get("device", "cuda:0")))


def task_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, case: dict) -> torch.Tensor:

    if case.get("task_loss") == "smape":
        return (200 * (pred - target).abs() / (pred.abs() + target.abs()).clamp_min(1e-8) * mask).sum() / mask.sum().clamp_min(1)
    if case["model"] == "calf":
        return nn.functional.smooth_l1_loss(pred, target) if case["dataset"] == "Weather" else nn.functional.l1_loss(pred, target)
    return nn.functional.mse_loss(pred, target)


def recommended_learning_rate(case: dict) -> float:
    return float(resolve_config(case)["recommended_learning_rate"])
