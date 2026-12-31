"""Metrik dan pelaksana eksperimen multi-seed.

Aturan kelas: tidak ada angka tunggal. Setiap hasil dilaporkan sebagai
rata-rata plus simpangan baku dari beberapa seed dan beberapa lipatan.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from .seeds import DEFAULT_SEEDS, set_all_seeds

# --------------------------------------------------------------------------
# Metrik
# --------------------------------------------------------------------------


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """ECE: seberapa jauh probabilitas yang dikeluarkan model dari kenyataan."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def evaluate_classification(y_true, y_pred, y_prob=None, minority_label=1) -> dict:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }
    labels = pd.Series(y_true).unique()
    if len(labels) == 2:
        out["f1_minoritas"] = f1_score(y_true, y_pred, pos_label=minority_label)
        if y_prob is not None:
            out["roc_auc"] = roc_auc_score(y_true, y_prob)
            out["pr_auc"] = average_precision_score(y_true, y_prob)
            out["brier"] = brier_score_loss(y_true, y_prob)
            out["ece"] = expected_calibration_error(y_true, y_prob)
    return out


def evaluate_regression(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }
    nz = y_true != 0
    if nz.any():
        out["mape"] = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100)
    return out


def mase(y_true, y_pred, y_train, seasonality: int = 1) -> float:
    """Mean Absolute Scaled Error terhadap baseline naive musiman.

    MASE < 1 berarti model mengalahkan baseline naive. Selalu laporkan ini:
    banyak model rumit ternyata kalah dari 'nilai minggu lalu'.
    """
    y_train = np.asarray(y_train, dtype=float)
    denom = np.mean(np.abs(y_train[seasonality:] - y_train[:-seasonality]))
    if denom == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))) / denom)


def smape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denom != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def pinball_loss(y_true, y_quantile, quantile: float) -> float:
    """Kerugian pinball untuk ramalan probabilistik (Case 06, 07, 09, 13)."""
    y_true = np.asarray(y_true, dtype=float)
    y_quantile = np.asarray(y_quantile, dtype=float)
    diff = y_true - y_quantile
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def interval_coverage(y_true, lower, upper) -> dict:
    """Cakupan empiris dan lebar rata-rata interval prediksi."""
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return {
        "cakupan": float(np.mean((y_true >= lower) & (y_true <= upper))),
        "lebar_rata2": float(np.mean(upper - lower)),
    }


def forecast_metrics(y_true, y_pred, y_train, seasonality: int = 1) -> dict:
    out = evaluate_regression(y_true, y_pred)
    out["smape"] = smape(y_true, y_pred)
    out["mase"] = mase(y_true, y_pred, y_train, seasonality)
    return out


# --------------------------------------------------------------------------
# Pelaksana eksperimen
# --------------------------------------------------------------------------


def run_experiment(
    name: str,
    model_factory: Callable[[int], object],
    X: pd.DataFrame,
    y: Sequence,
    splits_factory: Callable[[], Iterable[tuple[np.ndarray, np.ndarray]]],
    task: str = "classification",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    minority_label: int = 1,
) -> pd.DataFrame:
    """Latih dan evaluasi satu model pada banyak seed dan banyak lipatan.

    `model_factory(seed)` harus mengembalikan estimator baru yang BELUM
    dilatih (sebaiknya berupa Pipeline, supaya seluruh pra-pemrosesan ikut
    dipasang hanya pada data latih).
    """
    y = np.asarray(y)
    rows = []
    for seed in seeds:
        set_all_seeds(seed)
        for fold, (train_idx, test_idx) in enumerate(splits_factory()):
            model = model_factory(seed)
            model.fit(X.iloc[train_idx], y[train_idx])
            y_pred = model.predict(X.iloc[test_idx])
            if task == "classification":
                y_prob = None
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X.iloc[test_idx])
                    if proba.shape[1] == 2:
                        y_prob = proba[:, 1]
                scores = evaluate_classification(
                    y[test_idx], y_pred, y_prob, minority_label=minority_label
                )
            else:
                scores = evaluate_regression(y[test_idx], y_pred)
            rows.append({"model": name, "seed": seed, "fold": fold, **scores})
    return pd.DataFrame(rows)


def run_many(
    models: dict[str, Callable[[int], object]],
    X: pd.DataFrame,
    y: Sequence,
    splits_factory,
    task: str = "classification",
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> pd.DataFrame:
    """Jalankan beberapa model pada pembagian data yang persis sama."""
    frames = [
        run_experiment(name, factory, X, y, splits_factory, task=task, seeds=seeds)
        for name, factory in models.items()
    ]
    return pd.concat(frames, ignore_index=True)
