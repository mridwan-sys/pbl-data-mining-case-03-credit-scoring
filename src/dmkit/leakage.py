"""Pemeriksaan kebocoran data.

Kebocoran adalah penyebab nomor satu artikel mahasiswa ditolak: angkanya
terlalu bagus karena model melihat sesuatu yang di dunia nyata belum ada.
Jalankan `full_report` sebelum melaporkan hasil apa pun.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def duplicate_rows_between(train: pd.DataFrame, test: pd.DataFrame, subset=None) -> int:
    """Jumlah baris data uji yang identik dengan baris data latih."""
    cols = list(subset) if subset else list(train.columns)
    merged = test[cols].merge(train[cols].drop_duplicates(), on=cols, how="inner")
    return len(merged)


def time_order_violation(dates, train_idx, test_idx) -> bool:
    """True bila ada data latih yang terjadi SETELAH data uji dimulai."""
    d = pd.to_datetime(pd.Series(list(dates))).reset_index(drop=True)
    return bool(d.iloc[train_idx].max() >= d.iloc[test_idx].min())


def suspicious_features(
    X: pd.DataFrame, y, auc_threshold: float = 0.95, corr_threshold: float = 0.95
) -> pd.DataFrame:
    """Fitur tunggal yang nyaris sempurna memprediksi target.

    Hampir selalu ini berarti fitur tersebut sebenarnya turunan dari target
    (contoh klasik: kolom 'tanggal_penutupan_rekening' pada model prediksi
    penutupan rekening).
    """
    y = np.asarray(y)
    is_classification = pd.Series(y).nunique() <= 20 and pd.api.types.is_integer_dtype(
        pd.Series(y).dtype
    )
    rows = []
    for col in X.columns:
        s = pd.to_numeric(X[col], errors="coerce")
        if s.notna().sum() < 10 or s.nunique() < 2:
            continue
        mask = s.notna()
        try:
            if is_classification and pd.Series(y).nunique() == 2:
                score = roc_auc_score(y[mask.to_numpy()], s[mask])
                score = max(score, 1 - score)
                if score >= auc_threshold:
                    rows.append({"fitur": col, "ukuran": "AUC", "nilai": round(score, 4)})
            else:
                corr = abs(np.corrcoef(s[mask], y[mask.to_numpy()])[0, 1])
                if corr >= corr_threshold:
                    rows.append({"fitur": col, "ukuran": "|korelasi|", "nilai": round(corr, 4)})
        except Exception:
            continue
    return pd.DataFrame(rows)


def full_report(
    X: pd.DataFrame,
    y,
    train_idx=None,
    test_idx=None,
    dates=None,
    id_cols=None,
) -> dict:
    """Ringkasan semua pemeriksaan; cetak hasilnya di notebook milestone."""
    report: dict[str, object] = {}
    susp = suspicious_features(X, y)
    report["fitur_mencurigakan"] = susp
    report["jumlah_fitur_mencurigakan"] = len(susp)

    if train_idx is not None and test_idx is not None:
        overlap = len(np.intersect1d(train_idx, test_idx))
        report["indeks_tumpang_tindih"] = overlap
        dup = duplicate_rows_between(X.iloc[train_idx], X.iloc[test_idx], subset=id_cols)
        report["baris_duplikat_latih_uji"] = dup
        if dates is not None:
            report["pelanggaran_urutan_waktu"] = time_order_violation(dates, train_idx, test_idx)

    report["lolos"] = (
        report.get("jumlah_fitur_mencurigakan", 0) == 0
        and report.get("indeks_tumpang_tindih", 0) == 0
        and report.get("baris_duplikat_latih_uji", 0) == 0
        and not report.get("pelanggaran_urutan_waktu", False)
    )
    return report


def print_report(report: dict) -> None:
    print("=" * 62)
    print("PEMERIKSAAN KEBOCORAN DATA")
    print("=" * 62)
    for key, value in report.items():
        if isinstance(value, pd.DataFrame):
            if len(value):
                print(f"{key}:")
                print(value.to_string(index=False))
            else:
                print(f"{key}: tidak ada")
        else:
            print(f"{key}: {value}")
    print("=" * 62)
    if not report.get("lolos", False):
        print("PERIKSA ULANG sebelum melaporkan hasil.")
