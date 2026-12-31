"""Pembagian data yang benar.

Aturan kelas: data berdimensi waktu TIDAK PERNAH dibagi secara acak, dan data
yang punya struktur kelompok (kabupaten, gedung, pasien, mahasiswa) dibagi
per kelompok supaya model tidak "mengintip" kelompok yang sama saat dilatih.
"""

from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

Split = tuple[np.ndarray, np.ndarray]


def time_holdout(dates: Sequence, test_frac: float = 0.2) -> Split:
    """Satu pembagian berbasis waktu: data terbaru menjadi data uji."""
    d = pd.to_datetime(pd.Series(list(dates))).reset_index(drop=True)
    order = np.argsort(d.values, kind="stable")
    n_test = max(1, int(round(len(order) * test_frac)))
    return order[:-n_test], order[-n_test:]


def rolling_origin(
    dates: Sequence,
    n_splits: int = 5,
    horizon: int = 1,
    min_train_frac: float = 0.5,
) -> Iterator[Split]:
    """Rolling-origin evaluation untuk deret waktu.

    Setiap lipatan melatih pada seluruh data sampai titik asal, lalu menguji
    pada `horizon` periode unik berikutnya. Inilah protokol yang dipakai di
    Case 06, 07, 09, dan 13.
    """
    d = pd.to_datetime(pd.Series(list(dates))).reset_index(drop=True)
    periods = np.sort(d.unique())
    n_periods = len(periods)
    start = max(1, int(n_periods * min_train_frac))
    usable = n_periods - start - horizon + 1
    if usable < n_splits:
        n_splits = max(1, usable)
    step = max(1, usable // n_splits)
    for k in range(n_splits):
        cut = start + k * step
        if cut + horizon > n_periods:
            break
        train_periods = periods[:cut]
        test_periods = periods[cut : cut + horizon]
        train_idx = np.flatnonzero(d.isin(train_periods).to_numpy())
        test_idx = np.flatnonzero(d.isin(test_periods).to_numpy())
        if len(train_idx) and len(test_idx):
            yield train_idx, test_idx


def grouped_kfold(groups: Sequence, n_splits: int = 5) -> Iterator[Split]:
    """K-fold yang menjaga satu kelompok tidak pecah antara latih dan uji."""
    g = np.asarray(list(groups))
    n_splits = min(n_splits, len(pd.unique(g)))
    splitter = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(g))
    for train_idx, test_idx in splitter.split(dummy, groups=g):
        yield train_idx, test_idx


def stratified_kfold(y: Sequence, n_splits: int = 5, seed: int = 0) -> Iterator[Split]:
    """K-fold berstrata, hanya untuk data TANPA dimensi waktu dan kelompok."""
    y = np.asarray(list(y))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y):
        yield train_idx, test_idx


def describe_split(dates: Sequence | None, train_idx, test_idx) -> str:
    """Satu baris ringkasan untuk ditempel ke bagian Metode artikel."""
    txt = f"latih n={len(train_idx)}, uji n={len(test_idx)}"
    if dates is not None:
        d = pd.to_datetime(pd.Series(list(dates))).reset_index(drop=True)
        txt += (
            f" | latih {d.iloc[train_idx].min().date()}..{d.iloc[train_idx].max().date()}"
            f" | uji {d.iloc[test_idx].min().date()}..{d.iloc[test_idx].max().date()}"
        )
    return txt
