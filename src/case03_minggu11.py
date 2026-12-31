"""Case 03 - Minggu 11: kurva trade-off (RQ2), SHAP, dan ablasi umur.

Tiga keluaran:
  1. Kurva trade-off: recall, selisih recall antar kelompok, dan biaya total
     terhadap ambang, untuk semua model terkalibrasi. Dibaca dari hasil
     protokol terkunci (results/case03_terkunci), tanpa melatih ulang.
  2. SHAP untuk XGBoost: fitur paling berpengaruh, dan perbandingan kontribusi
     fitur antara kelompok umur. Memakai TreeSHAP bawaan XGBoost (pred_contribs).
  3. Ablasi umur: XGBoost + kalibrasi dengan dan tanpa DAYS_BIRTH pada 5 lipatan
     seed 0 yang sama dengan protokol terkunci.

Pemakaian (dari folder dm-pbl-starter, venv aktif):
    python -u case03_minggu11.py | Tee-Object results\\log_minggu11.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

# Warna tetap per model (urutan tetap, divalidasi untuk buta warna)
WARNA = {"Regresi Logistik + kalibrasi": "#2a78d6", "XGBoost + kalibrasi": "#eb6834",
         "LightGBM + kalibrasi": "#1baf7a", "Random Forest + kalibrasi": "#eda100"}
PENANDA = {"Regresi Logistik + kalibrasi": "o", "XGBoost + kalibrasi": "s",
           "LightGBM + kalibrasi": "^", "Random Forest + kalibrasi": "D"}
WARNA_GRUP = {"<30": "#2a78d6", ">=30": "#eb6834"}
TINTA, TINTA2, GARIS, LATAR = "#1f1f1e", "#5f5e5a", "#e6e5e0", "#fcfcfb"
AMBANG_TERPILIH = 0.15
BIAYA_FN, BIAYA_FP = 5.0, 1.0


def rapikan(ax, judul=None):
    ax.set_facecolor(LATAR)
    ax.set_axisbelow(True)
    if judul:
        ax.set_title(judul, loc="left", fontsize=10, color=TINTA)
    ax.grid(axis="y", color=GARIS, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=TINTA2, labelsize=8.5)


def buat_xgb(seed=0):
    return XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05,
                         eval_metric="logloss", tree_method="hist",
                         random_state=seed, n_jobs=-1)


# ---------------------------------------------------------------------------
# 1. Kurva trade-off
# ---------------------------------------------------------------------------
def kurva_tradeoff(dir_terkunci: Path, out: Path) -> None:
    ambang = pd.read_csv(dir_terkunci / "ambang_per_lipatan.csv")
    adil = pd.read_csv(dir_terkunci / "keadilan_per_lipatan.csv")
    mentah = pd.read_csv(dir_terkunci / "case03_mentah.csv")
    models = [m for m in WARNA if m in set(ambang["model"])]

    ece = mentah.groupby("model")["ece"].mean()
    sel = (adil.groupby(["model", "seed", "fold", "ambang"])
           .agg(selisih_recall=("recall", lambda s: s.max() - s.min()),
                selisih_seleksi=("tingkat_seleksi", lambda s: s.max() - s.min()),
                rasio_seleksi=("tingkat_seleksi", lambda s: s.max() / s.min() if s.min() > 0 else np.nan))
           .reset_index())
    gab = ambang.merge(sel, on=["model", "seed", "fold", "ambang"])
    ring = gab.groupby(["model", "ambang"])[
        ["recall", "presisi", "total_biaya", "selisih_recall", "selisih_seleksi", "rasio_seleksi"]
    ].agg(["mean", "std"])
    ring.columns = [f"{a}_{b}" for a, b in ring.columns]
    ring = ring.reset_index()
    ring["ece_model"] = ring["model"].map(ece)
    ring.to_csv(out / "tradeoff_ringkasan.csv", index=False)

    panel = [("recall_mean", "recall_std", "a. Recall (gagal bayar yang tertangkap)"),
             ("selisih_recall_mean", "selisih_recall_std", "b. Selisih recall antar kelompok umur"),
             ("total_biaya_mean", "total_biaya_std", "c. Biaya total per lipatan (FN=5, FP=1)")]
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 9.6), dpi=150, sharex=True)
    fig.patch.set_facecolor(LATAR)
    for ax, (kol, kol_sd, judul) in zip(axes, panel):
        for m in models:
            d = ring[(ring["model"] == m) & (ring["ambang"] <= 0.6)]
            label = f"{m.replace(' + kalibrasi', '')} (ECE {ece[m]:.4f})"
            ax.plot(d["ambang"], d[kol], color=WARNA[m], marker=PENANDA[m],
                    markersize=4.5, linewidth=2, label=label)
            ax.fill_between(d["ambang"], d[kol] - d[kol_sd], d[kol] + d[kol_sd],
                            color=WARNA[m], alpha=0.12, linewidth=0)
        ax.axvline(AMBANG_TERPILIH, color="#9a9990", linewidth=1, linestyle="--")
        rapikan(ax, judul)
    axes[0].text(AMBANG_TERPILIH + 0.01, axes[0].get_ylim()[1] * 0.95, "ambang terpilih 0,15",
                 fontsize=8, color=TINTA2, va="top")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right",
                   title="Model terkalibrasi", title_fontsize=8)
    axes[-1].set_xlabel("Ambang keputusan", color=TINTA2)
    fig.suptitle("RQ2 · Trade-off kinerja, keadilan, dan biaya terhadap ambang",
                 x=0.02, ha="left", fontsize=11.5, color=TINTA)
    fig.text(0.02, 0.005, "Pita = ± simpangan baku dari 15 lipatan. ECE tidak bergantung pada ambang, "
             "sehingga dicantumkan per model di legenda.", fontsize=7.5, color=TINTA2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(out / "tradeoff_ambang.png", facecolor=LATAR)
    plt.close(fig)

    pilih = ring[ring["ambang"] == AMBANG_TERPILIH][
        ["model", "recall_mean", "total_biaya_mean", "selisih_recall_mean",
         "selisih_seleksi_mean", "rasio_seleksi_mean", "ece_model"]].round(4)
    print("=" * 62)
    print(f"1. TRADE-OFF pada ambang {AMBANG_TERPILIH} (rata-rata 15 lipatan)")
    print("=" * 62)
    print(pilih.to_string(index=False))


# ---------------------------------------------------------------------------
# 2. SHAP
# ---------------------------------------------------------------------------
def shap_xgb(X, y, grup, out: Path, n_sampel: int, top: int) -> None:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    tr, te = next(skf.split(X, y))  # lipatan 0 seed 0, sama dengan protokol terkunci
    model = buat_xgb(0).fit(X.iloc[tr], y[tr])
    rng = np.random.default_rng(0)
    idx = rng.choice(te, size=min(n_sampel, len(te)), replace=False)
    Xs = X.iloc[idx]
    kontrib = model.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)
    sv = pd.DataFrame(kontrib[:, :-1], columns=X.columns, index=Xs.index)

    imp = sv.abs().mean().sort_values(ascending=False)
    imp_df = imp.rename("rata2_abs_shap").reset_index().rename(columns={"index": "fitur"})
    imp_df["peringkat"] = np.arange(1, len(imp_df) + 1)
    imp_df.to_csv(out / "shap_kepentingan.csv", index=False)

    # bar kepentingan (satu seri, satu warna)
    t = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * top + 1.2), dpi=150)
    fig.patch.set_facecolor(LATAR)
    ax.barh(t.index, t.values, color="#2a78d6", height=0.65)
    for i, v in enumerate(t.values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=7.5, color=TINTA2)
    rapikan(ax, f"SHAP · {top} fitur paling berpengaruh (XGBoost, rata-rata |SHAP|, log-odds)")
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GARIS, linewidth=0.8)
    fig.tight_layout(); fig.savefig(out / "shap_kepentingan.png", facecolor=LATAR); plt.close(fig)

    # beeswarm memakai paket shap bila tersedia
    try:
        import shap
        shap.summary_plot(sv.values, Xs, max_display=top, show=False)
        plt.gcf().set_dpi(150)
        plt.tight_layout(); plt.savefig(out / "shap_beeswarm.png", dpi=150); plt.close("all")
        ada_beeswarm = True
    except Exception as exc:  # noqa: BLE001
        print(f"(beeswarm dilewati: {exc})")
        ada_beeswarm = False

    # kontribusi per kelompok umur: fitur mana yang mendorong risiko kelompok muda naik
    g = pd.Series(grup[idx], index=Xs.index)
    per_grup = sv.groupby(g).mean().T
    per_grup["selisih_<30_minus_>=30"] = per_grup.get("<30", 0) - per_grup.get(">=30", 0)
    per_grup = per_grup.reindex(per_grup["selisih_<30_minus_>=30"].abs()
                                .sort_values(ascending=False).index)
    per_grup.round(5).to_csv(out / "shap_per_grup.csv")

    k = per_grup.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    fig.patch.set_facecolor(LATAR)
    pos = np.arange(len(k)); h = 0.38
    for j, (gr, off) in enumerate([("<30", h / 2 + 0.01), (">=30", -h / 2 - 0.01)]):
        if gr in k.columns:
            ax.barh(pos + off, k[gr], height=h, color=WARNA_GRUP[gr], label=gr)
    ax.axvline(0, color="#9a9990", linewidth=1)
    ax.set_yticks(pos); ax.set_yticklabels(k.index)
    rapikan(ax, "SHAP · rata-rata kontribusi per kelompok umur (positif = menaikkan risiko)")
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GARIS, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8.5, title="Kelompok umur", title_fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "shap_per_grup.png", facecolor=LATAR); plt.close(fig)

    print("\n" + "=" * 62)
    print(f"2. SHAP (XGBoost, lipatan 0 seed 0, {len(Xs)} baris uji)")
    print("=" * 62)
    print(imp_df.head(top).round(4).to_string(index=False))
    if "DAYS_BIRTH" in imp.index:
        print(f"\nPeringkat DAYS_BIRTH: {int(imp_df.loc[imp_df['fitur'] == 'DAYS_BIRTH', 'peringkat'].iloc[0])} "
              f"dari {len(imp)} fitur")
    print("\nFitur dengan selisih kontribusi terbesar antar kelompok umur:")
    print(per_grup.head(10).round(4).to_string())
    print(f"\nBeeswarm: {'dibuat' if ada_beeswarm else 'tidak dibuat'}")


# ---------------------------------------------------------------------------
# 3. Ablasi umur
# ---------------------------------------------------------------------------
def ablasi_umur(X, y, grup, out: Path, kolom_umur: list[str]) -> None:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    rows = []
    varian = {"dengan umur": X.columns.tolist(),
              "tanpa umur": [c for c in X.columns if c not in kolom_umur]}
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        for nama, kol in varian.items():
            m = CalibratedClassifierCV(buat_xgb(0), method="isotonic", cv=3)
            m.fit(X.iloc[tr][kol], y[tr])
            prob = m.predict_proba(X.iloc[te][kol])[:, 1]
            pred = (prob >= AMBANG_TERPILIH).astype(int)
            tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
            baris = {"varian": nama, "fold": fold, "roc_auc": roc_auc_score(y[te], prob),
                     "total_biaya": BIAYA_FN * fn + BIAYA_FP * fp}
            for gr in np.unique(grup):
                mk = grup[te] == gr
                tn_, fp_, fn_, tp_ = confusion_matrix(y[te][mk], pred[mk], labels=[0, 1]).ravel()
                baris[f"seleksi_{gr}"] = pred[mk].mean()
                baris[f"recall_{gr}"] = tp_ / (tp_ + fn_) if (tp_ + fn_) else np.nan
                baris[f"FPR_{gr}"] = fp_ / (fp_ + tn_) if (fp_ + tn_) else np.nan
            rows.append(baris)
            print(f"  lipatan {fold}  {nama:<12} AUC {baris['roc_auc']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "ablasi_umur_per_lipatan.csv", index=False)
    ring = df.drop(columns="fold").groupby("varian").agg(["mean", "std"])
    ring.columns = [f"{a}_{b}" for a, b in ring.columns]
    ring = ring.reset_index()
    if {"seleksi_<30_mean", "seleksi_>=30_mean"} <= set(ring.columns):
        ring["rasio_seleksi"] = ring["seleksi_<30_mean"] / ring["seleksi_>=30_mean"]
        ring["rasio_FPR"] = ring["FPR_<30_mean"] / ring["FPR_>=30_mean"]
    ring.to_csv(out / "ablasi_umur.csv", index=False)
    print("\n" + "=" * 62)
    print(f"3. ABLASI UMUR (XGBoost + kalibrasi, 5 lipatan seed 0, ambang {AMBANG_TERPILIH})")
    print(f"   kolom dibuang pada 'tanpa umur': {kolom_umur}")
    print("=" * 62)
    tampil = [c for c in ["varian", "roc_auc_mean", "total_biaya_mean", "seleksi_<30_mean",
                          "seleksi_>=30_mean", "rasio_seleksi", "FPR_<30_mean", "FPR_>=30_mean",
                          "rasio_FPR"] if c in ring.columns]
    print(ring[tampil].round(4).T.to_string(header=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Case 03 - Minggu 11")
    ap.add_argument("--csv", default="data/processed/kredit.csv")
    ap.add_argument("--target", default="TARGET")
    ap.add_argument("--grup", default="kelompok_umur")
    ap.add_argument("--terkunci", default="results/case03_terkunci")
    ap.add_argument("--outdir", default="results/case03_minggu11")
    ap.add_argument("--n-shap", type=int, default=5000)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--kolom-umur", default="DAYS_BIRTH")
    ap.add_argument("--tanpa-ablasi", action="store_true")
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    kurva_tradeoff(Path(args.terkunci), out)

    df = pd.read_csv(args.csv)
    y = df[args.target].to_numpy()
    grup = df[args.grup].astype(str).to_numpy()
    X = df.drop(columns=[args.target, args.grup]).select_dtypes(include="number")
    shap_xgb(X, y, grup, out, args.n_shap, args.top)

    if not args.tanpa_ablasi:
        kolom = [c for c in args.kolom_umur.split(",") if c in X.columns]
        if kolom:
            ablasi_umur(X, y, grup, out, kolom)
        else:
            print(f"\nAblasi dilewati: kolom {args.kolom_umur} tidak ada di data")
    print(f"\nDisimpan ke {out}/")


if __name__ == "__main__":
    main()
