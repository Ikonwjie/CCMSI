# -*- coding: utf-8 -*-


import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass()
class M4Meta:
    seasonal_patterns = ["Yearly", "Quarterly", "Monthly", "Weekly", "Daily", "Hourly"]
    horizons = [6, 8, 18, 13, 14, 48]
    frequencies = [1, 4, 12, 1, 1, 24]
    horizons_map = {
        "Yearly": 6,
        "Quarterly": 8,
        "Monthly": 18,
        "Weekly": 13,
        "Daily": 14,
        "Hourly": 48,
    }
    frequency_map = {
        "Yearly": 1,
        "Quarterly": 4,
        "Monthly": 12,
        "Weekly": 1,
        "Daily": 1,
        "Hourly": 24,
    }
    history_size = {
        "Yearly": 1.5,
        "Quarterly": 1.5,
        "Monthly": 1.5,
        "Weekly": 10,
        "Daily": 10,
        "Hourly": 10,
    }


def _series_from_frame(frame: pd.DataFrame):
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
    return [row[~np.isnan(row)] for row in values]


def _load_group_csv(root_path: str, seasonal_pattern: str, training: bool):
    split_dir = "Train" if training else "Test"
    split_name = "train" if training else "test"
    csv_path = os.path.join(root_path, split_dir, f"{seasonal_pattern}-{split_name}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"M4 file not found: {csv_path}")
    return pd.read_csv(csv_path)


def load_m4_group_values(root_path: str, seasonal_pattern: str, training: bool):
    frame = _load_group_csv(root_path, seasonal_pattern, training=training)
    ids = frame.iloc[:, 0].astype(str).to_numpy()
    return ids, _series_from_frame(frame)


@dataclass()
class M4Dataset:
    ids: np.ndarray
    groups: np.ndarray
    frequencies: np.ndarray
    horizons: np.ndarray
    values: np.ndarray

    @staticmethod
    def load(training: bool = True, dataset_file: str = "./dataset/M4") -> "M4Dataset":
        info_file = os.path.join(dataset_file, "M4-info.csv")
        if not os.path.exists(info_file):
            raise FileNotFoundError(f"M4 info file not found: {info_file}")

        info = pd.read_csv(info_file)
        value_by_id = {}
        for seasonal_pattern in M4Meta.seasonal_patterns:
            ids, series_list = load_m4_group_values(
                dataset_file,
                seasonal_pattern,
                training=training,
            )
            for ts_id, series in zip(ids, series_list):
                value_by_id[str(ts_id)] = np.asarray(series, dtype=np.float32)

        aligned_values = np.empty(len(info), dtype=object)
        for idx, ts_id in enumerate(info["M4id"].astype(str).tolist()):
            aligned_values[idx] = value_by_id[ts_id]

        return M4Dataset(
            ids=info["M4id"].astype(str).to_numpy(),
            groups=info["SP"].astype(str).to_numpy(),
            frequencies=info["Frequency"].to_numpy(),
            horizons=info["Horizon"].to_numpy(),
            values=aligned_values,
        )
