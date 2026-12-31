"""Case 03 - eksperimen terkunci (pengganti Minggu 6, pilihan 3).

Data Home Credit Default Risk tidak memiliki tanggal pengajuan, sehingga
pembagian berbasis waktu tidak dapat dilakukan. Sebagai gantinya protokol
dikunci sebagai berikut:

  * Validasi silang bertingkat 5 lipatan, diulang dengan beberapa seed
    (default 0, 1, 2 -> 15 lipatan). Semua model memakai lipatan yang SAMA.
  * Seluruh pra-pemrosesan (isi median, standardisasi) dipasang di dalam
    Pipeline, hanya pada data latih tiap lipatan (tidak ada kebocoran).
  * Kalibrasi isotonic dipasang di dalam data latih tiap lipatan.
  * Ambang dievaluasi pada grid 0,05-0,95; biaya FN=5, FP=1.
  * Audit keadilan per kelompok umur pada setiap ambang.

Pemakaian (dari folder dm-pbl-starter, venv aktif):
    python case03_eksperimen.py                 # protokol lengkap
    python case03_eksperimen.py --seeds 0       # uji cepat, 5 lipatan saja

Minggu 9-10: tambahkan model baru HANYA di fungsi daftar_model(). Jangan ubah
protokol (lipatan, seed, biaya, grid ambang) setelah skrip ini dikunci.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from dmkit import evaluate, reporting
from dmkit.seeds import set_all_seeds

# ---------------------------------------------------------------------------
# PROTOKOL TERKUNCI - jangan diubah setelah Minggu 6
# ---------------------------------------------------------------------------
N_LIPATAN = 5
SEEDS_DEFAULT = "0,1,2"
BIAYA_FN = 5.0
BIAYA_FP = 1.0
GRID_AMBANG = np.round(np.arange(0.05, 0.96, 0.05), 2)
KALIBRASI_CV = 3


def daftar_model(seed: int) -> dict:
    """Model dasar (belum terkalibrasi). Tambah model baru di sini (Minggu 9-10)."""
    return {
        "Regresi Logistik": Pipeline([
            ("isi", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("isi", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                           random_state=seed, n_jobs=-1)),
        ]),
        # Minggu 9-10 (boosting menangani nilai kosong sendiri, tanpa imputasi)
        "XGBoost": XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05,
                                 eval_metric="logloss", tree_method="hist",
                                 random_state=seed, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                                   random_state=seed, n_jobs=-1, verbose=-1),
    }
# ---------------------------------------------------------------------------


def tabel_ambang(y_true, prob) -> list[dict]:
    rows = []
    for t in GRID_AMBANG:
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows.append({
            "ambang": float(t), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "recall": tp / (tp + fn) if (tp + fn) else np.nan,
            "presisi": tp / (tp + fp) if (tp + fp) else np.nan,
            "total_biaya": BIAYA_FN * fn + BIAYA_FP * fp,
        })
    return rows


def keadilan(y_true, prob, grup) -> list[dict]:
    rows = []
    for t in GRID_AMBANG:
        pred = (prob >= t).astype(int)
        for g in np.unique(grup):
            m = grup == g
            tn, fp, fn, tp = confusion_matrix(y_true[m], pred[m], labels=[0, 1]).ravel()
            rows.append({
                "ambang": float(t), "grup": g, "n": int(m.sum()),
                "tingkat_seleksi": float(pred[m].mean()),
                "recall": tp / (tp + fn) if (tp + fn) else np.nan,
                "FPR": fp / (fp + tn) if (fp + tn) else np.nan,
            })
    return rows


def rata_std(df: pd.DataFrame, by: list[str], kolom: list[str]) -> pd.DataFrame:
    agg = df.groupby(by)[kolom].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for k in kolom:
        out[k] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(agg[(k, "mean")], agg[(k, "std")].fillna(0))]
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description="Case 03 - eksperimen terkunci")
    ap.add_argument("--csv", default="data/processed/kredit.csv")
    ap.add_argument("--target", default="TARGET")
    ap.add_argument("--grup", default="kelompok_umur")
    ap.add_argument("--seeds", default=SEEDS_DEFAULT, help="mis. 0,1,2")
    ap.add_argument("--outdir", default="results/case03_terkunci")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    y = df[args.target].to_numpy()
    grup = df[args.grup].astype(str).to_numpy()
    X = df.drop(columns=[args.target, args.grup]).select_dtypes(include="number")
    print(f"data: {len(df)} baris, {X.shape[1]} fitur, proporsi positif {y.mean():.4f}")
    print(f"protokol: {N_LIPATAN} lipatan x seed {seeds} = {N_LIPATAN * len(seeds)} lipatan\n")

    metrik, ambang_rows, adil_rows = [], [], []
    mulai = time.time()
    for seed in seeds:
        skf = StratifiedKFold(n_splits=N_LIPATAN, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            set_all_seeds(seed)
            for nama, model in daftar_model(seed).items():
                varian = {
                    nama: model,
                    f"{nama} + kalibrasi": CalibratedClassifierCV(
                        daftar_model(seed)[nama], method="isotonic", cv=KALIBRASI_CV),
                }
                for nama_v, m in varian.items():
                    t0 = time.time()
                    m.fit(X.iloc[tr], y[tr])
                    prob = m.predict_proba(X.iloc[te])[:, 1]
                    skor = evaluate.evaluate_classification(y[te], (prob >= 0.5).astype(int), prob)
                    metrik.append({"model": nama_v, "seed": seed, "fold": fold, **skor})
                    kunci = {"model": nama_v, "seed": seed, "fold": fold}
                    ambang_rows += [{**kunci, **r} for r in tabel_ambang(y[te], prob)]
                    adil_rows += [{**kunci, **r} for r in keadilan(y[te], prob, grup[te])]
                    print(f"seed {seed} lipatan {fold}  {nama_v:<30} "
                          f"AUC {skor['roc_auc']:.4f}  ECE {skor['ece']:.4f}  ({time.time() - t0:.0f} dtk)")

    hasil = pd.DataFrame(metrik)
    ambang = pd.DataFrame(ambang_rows)
    adil = pd.DataFrame(adil_rows)

    # Simpan data mentah per lipatan (dipakai Minggu 11-12)
    reporting.save_results(hasil, out, name="case03")
    ambang.to_csv(out / "ambang_per_lipatan.csv", index=False)
    adil.to_csv(out / "keadilan_per_lipatan.csv", index=False)

    # Ringkasan
    print("\n" + "=" * 62)
    print(f"KINERJA DAN KALIBRASI (rata-rata ± simpangan baku, {len(hasil) // hasil['model'].nunique()} lipatan)")
    print("=" * 62)
    ringkas = reporting.summarize(hasil, metrics=["roc_auc", "pr_auc", "brier", "ece", "accuracy"])
    print(ringkas.to_string(index=False))

    biaya = ambang.groupby(["model", "ambang"])["total_biaya"].mean().reset_index()
    terbaik = biaya.loc[biaya.groupby("model")["total_biaya"].idxmin()]
    pada_05 = biaya[biaya["ambang"] == 0.5].set_index("model")["total_biaya"]
    terbaik = terbaik.assign(biaya_pada_0_5=terbaik["model"].map(pada_05))
    terbaik["hemat_vs_0_5"] = 1 - terbaik["total_biaya"] / terbaik["biaya_pada_0_5"]
    print("\nAMBANG TERBAIK PER MODEL (biaya rata-rata per lipatan)")
    print(terbaik.round(4).to_string(index=False))

    ambang_ringkas = rata_std(ambang, ["model", "ambang"], ["recall", "presisi", "total_biaya"])
    ambang_ringkas.to_csv(out / "tabel_ambang_ringkas.csv", index=False)

    adil_terbaik = adil.merge(terbaik[["model", "ambang"]], on=["model", "ambang"])
    adil_ringkas = rata_std(adil_terbaik, ["model", "ambang", "grup"], ["tingkat_seleksi", "recall", "FPR"])
    adil_ringkas.to_csv(out / "keadilan_ringkas.csv", index=False)
    print("\nAUDIT KEADILAN pada ambang terbaik tiap model")
    print(adil_ringkas.to_string(index=False))

    # Catatan protokol (bukti bahwa skrip terkunci)
    protokol = {
        "tanggal_jalan": datetime.now().isoformat(timespec="seconds"),
        "csv": args.csv,
        "csv_sha256": hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),
        "n_baris": int(len(df)), "n_fitur": int(X.shape[1]),
        "proporsi_positif": float(y.mean()),
        "pembagian": f"StratifiedKFold({N_LIPATAN}, shuffle=True) x seeds {seeds}",
        "kalibrasi": f"isotonic, CalibratedClassifierCV(cv={KALIBRASI_CV}) di dalam data latih",
        "biaya_fn": BIAYA_FN, "biaya_fp": BIAYA_FP,
        "grid_ambang": GRID_AMBANG.tolist(),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "durasi_menit": round((time.time() - mulai) / 60, 1),
    }
    (out / "protokol.json").write_text(json.dumps(protokol, indent=2), encoding="utf-8")
    print(f"\nSelesai dalam {protokol['durasi_menit']} menit. Disimpan ke {out}/")


if __name__ == "__main__":
    main()
