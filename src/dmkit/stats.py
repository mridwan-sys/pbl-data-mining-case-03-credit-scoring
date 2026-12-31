"""Uji signifikansi untuk membandingkan model.

Selisih akurasi 0,3% tanpa uji statistik bukan temuan. Modul ini menyediakan
tiga uji yang paling sering diminta reviewer jurnal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

# Nilai kritis q_alpha untuk uji Nemenyi (Demsar, 2006), alpha = 0.05,
# indeks = jumlah model yang dibandingkan.
_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}


def wilcoxon_compare(a, b, alternative: str = "two-sided") -> dict:
    """Uji Wilcoxon signed-rank untuk dua model pada lipatan yang sama."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    if np.allclose(diff, 0):
        return {"statistic": 0.0, "p_value": 1.0, "selisih_rata2": 0.0, "signifikan_0.05": False}
    stat, p = sps.wilcoxon(a, b, alternative=alternative)
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "selisih_rata2": float(np.mean(diff)),
        "signifikan_0.05": bool(p < 0.05),
    }


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """Uji McNemar untuk dua pengklasifikasi pada data uji yang sama."""
    y_true = np.asarray(y_true)
    correct_a = np.asarray(pred_a) == y_true
    correct_b = np.asarray(pred_b) == y_true
    n01 = int(np.sum(correct_a & ~correct_b))
    n10 = int(np.sum(~correct_a & correct_b))
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0, "signifikan_0.05": False}
    # uji binomial eksak, tepat juga untuk sampel kecil
    p = float(sps.binomtest(min(n01, n10), n, 0.5).pvalue)
    return {"n01": n01, "n10": n10, "p_value": p, "signifikan_0.05": bool(p < 0.05)}


def friedman_nemenyi(scores: pd.DataFrame, higher_is_better: bool = True) -> dict:
    """Uji Friedman untuk >2 model, dilanjutkan jarak kritis Nemenyi.

    `scores`: baris = dataset/lipatan, kolom = model.
    """
    values = scores.to_numpy(dtype=float)
    n_datasets, k = values.shape
    if k < 2:
        raise ValueError("butuh minimal dua model")
    stat, p = sps.friedmanchisquare(*[values[:, j] for j in range(k)])
    ranked = np.apply_along_axis(
        lambda row: sps.rankdata(-row if higher_is_better else row), 1, values
    )
    mean_ranks = pd.Series(ranked.mean(axis=0), index=scores.columns).sort_values()
    q = _Q05.get(k)
    cd = float(q * np.sqrt(k * (k + 1) / (6 * n_datasets))) if q else float("nan")
    pairs = []
    cols = list(scores.columns)
    for i in range(k):
        for j in range(i + 1, k):
            delta = abs(mean_ranks[cols[i]] - mean_ranks[cols[j]])
            pairs.append(
                {
                    "model_a": cols[i],
                    "model_b": cols[j],
                    "selisih_peringkat": round(float(delta), 3),
                    "berbeda_nyata": bool(delta > cd) if cd == cd else None,
                }
            )
    return {
        "friedman_statistic": float(stat),
        "friedman_p": float(p),
        "signifikan_0.05": bool(p < 0.05),
        "peringkat_rata2": mean_ranks,
        "critical_difference": cd,
        "perbandingan_pasangan": pd.DataFrame(pairs),
    }


def bootstrap_ci(values, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Selang kepercayaan bootstrap untuk rata-rata sebuah metrik."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(values.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def compare_from_results(results: pd.DataFrame, metric: str, higher_is_better: bool = True) -> dict:
    """Jalankan uji yang tepat langsung dari keluaran `evaluate.run_many`."""
    wide = results.pivot_table(
        index=["seed", "fold"], columns="model", values=metric, aggfunc="mean"
    ).dropna()
    if wide.shape[1] == 2:
        a, b = wide.columns
        res = wilcoxon_compare(wide[a], wide[b])
        res["uji"] = f"Wilcoxon signed-rank ({a} vs {b})"
        return res
    res = friedman_nemenyi(wide, higher_is_better=higher_is_better)
    res["uji"] = "Friedman + Nemenyi"
    return res
