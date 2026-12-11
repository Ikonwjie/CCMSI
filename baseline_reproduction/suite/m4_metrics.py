import csv
import hashlib
from pathlib import Path

import numpy as np


def add_owa(metrics, evaluation, dataset, case):
    count = int(evaluation["evaluated_samples"])
    identifiers = [str(x) for x in dataset.ids[:count]]
    wanted = set(identifiers)
    path = Path(case["naive2_path"])
    predictions = {}
    horizon = case["pred_len"]
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.reader(stream):
            if row and row[0] in wanted:
                if row[0] in predictions:
                    raise ValueError(f"Duplicate Naive2 ID: {row[0]}")
                predictions[row[0]] = np.asarray(row[1:1 + horizon], dtype=np.float32)
    if set(predictions) != wanted:
        raise ValueError("Naive2 forecasts do not cover the evaluated M4 series")
    smapes, mases = [], []
    lag = int(case["seasonal_period"])
    for index, identifier in enumerate(identifiers):
        history = np.asarray(dataset.train_timeseries[index], dtype=np.float64)
        true = np.asarray(dataset.test_timeseries[index][:horizon], dtype=np.float32)
        pred = predictions[identifier]
        scale = float(np.abs(history[lag:] - history[:-lag]).mean())
        if len(pred) != horizon or len(true) != horizon or not np.isfinite(pred).all() or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid M4 Naive2 forecast or seasonal denominator: {identifier}")
        error = np.abs(pred - true)
        smapes.append(float(np.mean(200 * error / np.maximum(np.abs(pred) + np.abs(true), 1e-8))))
        mases.append(float(error.mean()) / scale)
    if evaluation["mase_undefined_series"] or evaluation["mase_evaluated_elements"] != evaluation["evaluated_elements"]:
        raise ValueError("OWA requires matching complete MASE coverage")
    smape, mase = float(np.mean(smapes)), float(np.mean(mases))
    if smape <= 0 or mase <= 0:
        raise ValueError("Naive2 scores must be positive")
    metrics.update(naive2_smape=smape, naive2_mase=mase, n_series=count,
                   owa=0.5 * (metrics["smape"] / smape + metrics["mase"] / mase))
    evaluation.update(owa="ID-aligned Naive2; mean of per-series scores",
                      naive2_path=str(path), naive2_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
