from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from data_provider.m4 import M4Meta, load_m4_group_values

SUITE_ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "ETTh1": {"file": "ETTh1.csv", "enc_in": 7, "freq": "h", "train_end": 8640, "val_end": 11520, "test_end": 14400},
    "ETTh2": {"file": "ETTh2.csv", "enc_in": 7, "freq": "h", "train_end": 8640, "val_end": 11520, "test_end": 14400},
    "ETTm1": {"file": "ETTm1.csv", "enc_in": 7, "freq": "15min", "train_end": 34560, "val_end": 46080, "test_end": 57600},
    "ETTm2": {"file": "ETTm2.csv", "enc_in": 7, "freq": "15min", "train_end": 34560, "val_end": 46080, "test_end": 57600},
    "Weather": {"file": "weather.csv", "enc_in": 21, "freq": "10min"},
    "Exchange": {"file": "exchange_rate.csv", "enc_in": 8, "freq": "d"},
    "Electricity": {"file": "electricity.csv", "enc_in": 321, "freq": "h"},
    "Traffic": {"file": "traffic.csv", "enc_in": 862, "freq": "h"},
    "Illness": {"file": "national_illness.csv", "enc_in": 7, "freq": "w", "train_end": 676, "val_end": 773, "test_end": 966},
}
ALIASES = {"weather": "Weather", "exchange": "Exchange", "exchange_rate": "Exchange", "electricity": "Electricity", "ECL": "Electricity", "illness": "Illness", "ILI": "Illness", "traffic": "Traffic"}


def _case(case: Any) -> dict:
    return dict(case) if isinstance(case, Mapping) else vars(case).copy()


def _percent(case: dict) -> float:
    value = float(case.get("percent", case.get("train_percent", 100)))
    if not 0 < value <= 100:
        raise ValueError("Training percent must be in (0, 100].")
    return value


def reduced_training_prefix(train_end: int, seq_len: int, pred_len: int, percent: float) -> tuple[int, int, int]:

    n_full = int(train_end) - int(seq_len) - int(pred_len) + 1
    if n_full <= 0:
        raise ValueError("The full training split has no complete forecast window.")
    n_used = max(1, math.floor(n_full * float(percent) / 100))
    return int(seq_len) + int(pred_len) - 1 + n_used, n_used, n_full


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _worker_seed(worker_id: int) -> None:
    del worker_id
    np.random.seed(torch.initial_seed() % (2**32))


class ForecastWindowDataset(Dataset):


    def __init__(self, case: Any, split: str, scaler: StandardScaler | None = None):
        case = _case(case)
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.flag = split
        name = case.get("dataset", case.get("data", case.get("data_name", "ETTh1")))
        self.data_name = ALIASES.get(name, name)
        spec = DATASETS.get(self.data_name, {})
        self.seq_len = int(case.get("seq_len", 96))
        self.pred_len = int(case.get("pred_len", 96))
        self.label_len = int(case.get("label_len", min(48, self.seq_len)))
        if not 0 <= self.label_len <= self.seq_len:
            raise ValueError("label_len must be between 0 and seq_len.")
        self.percent = _percent(case)
        self.channel_independent = bool(case.get("channel_independent", False))
        self.zero_shot = bool(case.get("zero_shot", False))
        self.scale = bool(case.get("scale", True))
        if self.zero_shot and self.scale and case.get("zero_shot_scaler_protocol") != "dataset_training_split":
            raise ValueError("Standardized zero-shot evaluation requires an explicit scaler protocol")
        root = Path(case.get("root_path", SUITE_ROOT / "dataset" / "ETT-small"))
        if not root.is_absolute():
            root = SUITE_ROOT / root
        data_file = Path(case.get("data_path", spec.get("file", "")))
        self.path = data_file if data_file.is_absolute() else root / data_file
        if not self.path.is_file():
            raise FileNotFoundError(f"Local data file missing: {self.path}")
        self.file_sha256 = _hash_file(self.path)
        frame = pd.read_csv(self.path)
        if "date" not in frame.columns:
            raise ValueError(f"Expected a date column in {self.path}")
        features = case.get("features", "M")
        target = case.get("target", "OT")
        cols = [target] if features == "S" else [col for col in frame.columns if col != "date"]
        if features == "MS":
            cols = [col for col in cols if col != target] + [target]
        values = frame[cols].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite observations in {self.path}; define imputation from train only before use.")
        total = len(values)
        train_end = int(case.get("train_end", spec.get("train_end", int(total * 0.7))))
        val_end = int(case.get("val_end", spec.get("val_end", total - int(total * 0.2))))
        test_end = int(case.get("test_end", spec.get("test_end", total)))
        if not self.seq_len < train_end < val_end < test_end <= total:
            raise ValueError(f"Invalid temporal boundaries: {train_end}, {val_end}, {test_end}, total={total}")
        self.train_prefix_end, n_used, n_full = reduced_training_prefix(train_end, self.seq_len, self.pred_len, self.percent)
        scaler_fit_percent = float(case.get("scaler_fit_percent", self.percent))
        full_training_scaler = case.get("scaler_fit_protocol") == "full_training_split"
        limit = 100 if full_training_scaler else self.percent
        if not 0 < scaler_fit_percent <= limit:
            raise ValueError("scaler_fit_percent exceeds the selected scaling protocol.")
        if full_training_scaler and scaler_fit_percent != 100:
            raise ValueError("Recorded full_training_split protocol requires scaler_fit_percent=100.")
        scaler_fit_end, scaler_windows, _ = reduced_training_prefix(train_end, self.seq_len, self.pred_len, scaler_fit_percent)
        self.scaler = scaler if self.scale else None
        if self.scale:
            if self.scaler is None:
                self.scaler = StandardScaler().fit(values[: scaler_fit_end])
            elif int(self.scaler.n_samples_seen_) != scaler_fit_end:
                raise ValueError("Provided scaler was not fitted on the configured permitted training prefix.")
            standardized = self.scaler.transform(values).astype(np.float32)
        else:
            standardized = values.astype(np.float32)

        self.centroid_training_segment = standardized[: self.train_prefix_end].copy() if not self.zero_shot else np.empty((0, values.shape[1]), dtype=np.float32)
        self.training_segment = self.centroid_training_segment
        self.training_segment_sha256 = hashlib.sha256(self.training_segment.tobytes()).hexdigest()
        self.original_enc_in = values.shape[1]
        self.enc_in = 1 if self.channel_independent else self.original_enc_in
        starts = {"train": 0, "val": train_end - self.seq_len, "test": val_end - self.seq_len}
        ends = {"train": self.train_prefix_end, "val": val_end, "test": test_end}
        self.border1, self.border2 = starts[split], ends[split]
        self.data_x = standardized[self.border1 : self.border2]
        self.data_y = self.data_x
        timestamps = pd.to_datetime(frame["date"])


        from utils.timefeatures import time_features
        frequency = case.get("freq", spec.get("freq", "h"))
        stamp = time_features(pd.DatetimeIndex(timestamps), freq=frequency).T.astype(np.float32)
        self.data_stamp = stamp[self.border1 : self.border2]
        self.n_windows = len(self.data_x) - self.seq_len - self.pred_len + 1
        if self.n_windows <= 0:
            raise ValueError(f"Split {split} has no complete forecast window for L={self.seq_len}, H={self.pred_len}.")
        self.metadata = {
            "dataset": self.data_name, "split": split, "is_m4": False,
            "data_file": str(self.path), "data_sha256": self.file_sha256,
            "columns": cols, "enc_in": self.enc_in, "original_enc_in": self.original_enc_in,
            "freq": frequency, "time_feature_encoding": "frequency_normalized_timeF",
            "seq_len": self.seq_len,
            "label_len": self.label_len, "pred_len": self.pred_len, "percent": self.percent,
            "percent_definition": "available_training_forecast_windows_nested_temporal_prefix",
            "train_end_full": train_end, "train_prefix_end": self.train_prefix_end,
            "train_windows_full": n_full, "train_windows_used": n_used,
            "effective_window_percent": 100 * n_used / n_full,
            "raw_training_row_percent": 100 * self.train_prefix_end / train_end,
            "val_end": val_end, "test_end": test_end,
            "split_start_including_context": self.border1, "split_end": self.border2,
            "forecast_start_first": self.border1 + self.seq_len,
            "n_windows": self.n_windows, "n_examples": len(self),
            "scale": self.scale, "zero_shot": self.zero_shot,
            "zero_shot_scaler_protocol": case.get("zero_shot_scaler_protocol"),
            "scaler_mean": self.scaler.mean_.tolist() if self.scaler is not None else None,
            "scaler_scale": self.scaler.scale_.tolist() if self.scaler is not None else None,
            "scaler_fit_percent": scaler_fit_percent if self.scale else None,
            "scaler_fit_rows": scaler_fit_end if self.scale else 0,
            "scaler_fit_window_count": scaler_windows if self.scale else 0,
            "training_segment_sha256": self.training_segment_sha256,
            "channel_independent": self.channel_independent,
        }

    def __len__(self):
        return self.n_windows * (self.original_enc_in if self.channel_independent else 1)

    def sample_info(self, index: int) -> dict:
        channel = index // self.n_windows if self.channel_independent else None
        start = index % self.n_windows if self.channel_independent else index
        return {"forecast_start": self.border1 + start + self.seq_len, "channel": channel}

    def __getitem__(self, index: int):
        channel = index // self.n_windows if self.channel_independent else None
        start = index % self.n_windows if self.channel_independent else index
        end = start + self.seq_len
        y_start = end - self.label_len
        x = self.data_x[start:end]
        y = self.data_y[y_start : end + self.pred_len]
        if channel is not None:
            x, y = x[:, channel : channel + 1], y[:, channel : channel + 1]
        return x, y, self.data_stamp[start:end], self.data_stamp[y_start : end + self.pred_len]

    def inverse_transform(self, data):
        array = np.asarray(data)
        if not self.scale:
            return array
        if array.shape[-1] != self.original_enc_in:
            raise ValueError("inverse_transform requires the original channel dimension; channel-flattened experiments should use scale=False.")
        shape = array.shape
        return self.scaler.inverse_transform(array.reshape(-1, self.original_enc_in)).reshape(shape)


class M4HoldoutDataset(Dataset):


    def __init__(self, case: Any, split: str):
        case = _case(case)
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.flag = split
        self.group = case.get("seasonal_patterns", case.get("m4_group", "Monthly"))
        if self.group not in M4Meta.seasonal_patterns:
            raise ValueError(f"Unknown M4 seasonal group: {self.group}")
        self.pred_len = int(case.get("pred_len", M4Meta.horizons_map[self.group]))
        if self.pred_len != M4Meta.horizons_map[self.group]:
            raise ValueError("Use the official horizon for each M4 group.")
        self.seq_len = int(case.get("seq_len", self.pred_len * 2))
        self.label_len = int(case.get("label_len", self.pred_len))
        if not 0 <= self.label_len <= self.seq_len:
            raise ValueError("label_len must be between 0 and seq_len.")
        self.percent = _percent(case)
        self.enc_in = self.original_enc_in = 1
        self.scale = False
        root = Path(case.get("root_path", SUITE_ROOT / "dataset" / "M4"))
        if not root.is_absolute():
            root = SUITE_ROOT / root
        ids, official_train = load_m4_group_values(str(root), self.group, True)
        if any(len(series) <= self.pred_len for series in official_train):
            raise ValueError("Every M4 training series must have history before the validation holdout.")
        official_test = None
        if split == "test":
            test_ids, official_test = load_m4_group_values(str(root), self.group, False)
            if not np.array_equal(ids, test_ids):
                raise ValueError("M4 Train/Test series IDs do not align.")
        order = np.random.default_rng(int(case.get("data_subset_seed", 20260929))).permutation(len(ids))
        used = max(1, math.floor(len(ids) * self.percent / 100))
        selected = order[:used] if split == "train" else np.arange(len(ids))
        self.ids = ids[selected]
        self.series_ids = self.ids
        self.official_train_timeseries = [np.asarray(official_train[i], dtype=np.float32) for i in selected]
        self.train_timeseries = [series[:-self.pred_len] for series in self.official_train_timeseries] if split != "test" else self.official_train_timeseries
        self.test_timeseries = [series[-self.pred_len:] for series in self.official_train_timeseries] if split == "val" else ([np.asarray(official_test[i], dtype=np.float32) for i in selected] if split == "test" else [])
        self.window_sampling_limit = int(M4Meta.history_size[self.group] * self.pred_len)
        self.metadata = {
            "dataset": "M4", "split": split, "is_m4": True, "m4_group": self.group,
            "root_path": str(root), "seq_len": self.seq_len, "label_len": self.label_len,
            "pred_len": self.pred_len, "enc_in": 1, "original_enc_in": 1,
            "seasonal_period": M4Meta.frequency_map[self.group], "percent": self.percent,
            "percent_definition": "nested_training_series_subset_fixed_data_subset_seed",
            "training_series_full": len(ids), "training_series_used": used,
            "n_examples": len(self), "validation_holdout_per_series": self.pred_len,
            "official_test_used": split == "test", "scale": False,
        }

        patches = []
        if split == "train":
            for series in self.train_timeseries:
                sd = max(float(np.std(series)), 1e-5)
                patches.append(((series - np.mean(series)) / sd)[:, None].astype(np.float32))

        self.centroid_training_series = patches
        self.training_series = patches
        self.training_segment = np.concatenate(patches, axis=0) if patches else np.empty((0, 1), dtype=np.float32)
        self.centroid_training_segment = self.training_segment
        digest = hashlib.sha256()
        for series in patches:
            digest.update(str(len(series)).encode("ascii"))
            digest.update(series.tobytes())
        self.training_segment_sha256 = digest.hexdigest()
        self.metadata["training_segment_sha256"] = self.training_segment_sha256
        self.metadata["training_segments_must_not_cross_series"] = True

    def __len__(self):
        return len(self.ids)

    def sample_info(self, index: int) -> dict:
        return {"series_id": str(self.ids[index])}

    def __getitem__(self, index: int):
        series = self.train_timeseries[index]
        if self.flag == "train":
            low = max(1, len(series) - self.window_sampling_limit)
            cut = np.random.randint(low, len(series)) if len(series) > low else low
            future = series[cut : cut + self.pred_len]
        else:
            cut = len(series)
            future = self.test_timeseries[index][: self.pred_len]
        history = series[max(0, cut - self.seq_len) : cut]
        label = series[max(0, cut - self.label_len) : cut]
        x = np.zeros((self.seq_len, 1), dtype=np.float32)
        x_mask = np.zeros_like(x)
        y = np.zeros((self.label_len + self.pred_len, 1), dtype=np.float32)
        y_mask = np.zeros_like(y)
        x[-len(history) :, 0] = history
        x_mask[-len(history) :, 0] = 1
        if len(label):
            y[self.label_len - len(label) : self.label_len, 0] = label
            y_mask[self.label_len - len(label) : self.label_len, 0] = 1
        y[self.label_len : self.label_len + len(future), 0] = future
        y_mask[self.label_len : self.label_len + len(future), 0] = 1
        return x, y, x_mask, y_mask


def load_data(case: Any, split: str, *, scaler: StandardScaler | None = None, generator: torch.Generator | None = None):

    case = _case(case)
    name = case.get("dataset", case.get("data", case.get("data_name", "ETTh1")))
    is_m4 = str(name).lower() == "m4"
    dataset = M4HoldoutDataset(case, split) if is_m4 else ForecastWindowDataset(case, split, scaler=scaler)
    if generator is None:
        generator = torch.Generator().manual_seed(int(case.get("seed", 42)))
    loader = DataLoader(
        dataset, batch_size=int(case.get("batch_size", 8)), shuffle=split == "train",
        num_workers=int(case.get("num_workers", 0)), drop_last=False,
        pin_memory=bool(case.get("pin_memory", True)), generator=generator,
        worker_init_fn=_worker_seed,
    )
    metadata = dict(dataset.metadata)
    metadata.update(batch_size=loader.batch_size, num_workers=loader.num_workers, drop_last=False, shuffle=split == "train")
    return dataset, loader, metadata
