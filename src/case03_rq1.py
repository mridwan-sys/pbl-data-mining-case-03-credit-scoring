"""Case 03 - RQ1: kurva belajar TabPFN vs gradient boosting.

RQ1: Apakah tabular foundation model (TabPFN) menyamai gradient boosting pada
data kredit, dan pada ukuran data latih berapa keunggulannya berbalik?

Protokol:
  * Tiap seed: 5.000 baris data uji tetap (bertingkat), sisanya menjadi kolam latih.
  * Dari kolam latih diambil sampel bertingkat bersarang: sampel 500 baris adalah
    bagian dari sampel 1.000, dan seterusnya. Semua model memakai sampel yang SAMA.
  * TabPFN hanya dijalankan sampai --tabpfn-maks baris (berat di CPU).

Pemakaian (dari folder dm-pbl-starter, venv aktif):
    pip install tabpfn
    python -u case03_rq1.py | Tee-Object results\\log_rq1.txt
    python -u case03_rq1.py --tanpa-tabpfn          # boosting saja
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from dmkit import evaluate, reporting
from dmkit.seeds import set_all_seeds

# Warna kategori tetap per model (urutan tetap, divalidasi untuk buta warna)
WARNA = {"Regresi Logistik": "#2a78d6", "XGBoost": "#eb6834",
         "LightGBM": "#1baf7a", "TabPFN": "#eda100"}
PENANDA = {"Regresi Logistik": "o", "XGBoost": "s", "LightGBM": "^", "TabPFN": "D"}


def buat_model(nama: str, seed: int):
    if nama == "Regresi Logistik":
        return Pipeline([("isi", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, random_state=seed))])
    if nama == "XGBoost":
        return XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05,
                             eval_metric="logloss", tree_method="hist",
                             random_state=seed, n_jobs=-1)
    if nama == "LightGBM":
        return LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                              random_state=seed, n_jobs=-1, verbose=-1)
    if nama == "TabPFN":
        from tabpfn import TabPFNClassifier
        try:
            return TabPFNClassifier(device="cpu", random_state=seed,
                                    ignore_pretraining_limits=True)
        except TypeError:  # versi tabpfn lama tanpa argumen ini
            return TabPFNClassifier(device="cpu")
    raise ValueError(nama)


def urutan_bersarang(y: np.ndarray, seed: int) -> np.ndarray:
    """Urutan indeks sehingga setiap awalan berukuran n tetap bertingkat."""
    rng = np.random.default_rng(seed)
    pos = rng.permutation(np.flatnonzero(y == 1))
    neg = rng.permutation(np.flatnonzero(y == 0))
    p = len(pos) / len(y)
    urut, ip, ineg = [], 0, 0
    for k in range(1, len(y) + 1):
        if ip < len(pos) and (ip < round(k * p) or ineg >= len(neg)):
            urut.append(pos[ip]); ip += 1
        else:
            urut.append(neg[ineg]); ineg += 1
    return np.array(urut)


def gambar(ringkas: pd.DataFrame, metrik: str, judul: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    ujung = []
    for nama in [m for m in WARNA if m in set(ringkas["model"])]:
        d = ringkas[ringkas["model"] == nama].sort_values("ukuran")
        ax.errorbar(d["ukuran"], d[f"{metrik}_mean"], yerr=d[f"{metrik}_std"],
                    color=WARNA[nama], marker=PENANDA[nama], markersize=6, linewidth=2,
                    elinewidth=1, capsize=3, label=nama)
        ujung.append([nama, d["ukuran"].iloc[-1], d[f"{metrik}_mean"].iloc[-1]])
    # label langsung di ujung garis, digeser supaya tidak bertumpuk
    y0, y1 = ax.get_ylim()
    jarak = 0.05 * (y1 - y0)
    ujung.sort(key=lambda u: u[2])
    ujung[0].append(ujung[0][2])
    for i in range(1, len(ujung)):
        ujung[i].append(max(ujung[i][2], ujung[i - 1][-1] + jarak))
    for nama, x, _, y_label in ujung:
        ax.annotate(nama, (x, y_label), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color="#3d3d3a", annotation_clip=False)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(sorted(ringkas["ukuran"].unique()))
    ax.set_xticklabels([f"{u:,}".replace(",", ".") for u in sorted(ringkas["ukuran"].unique())])
    ax.set_xlabel("Ukuran data latih (baris, skala log)", color="#3d3d3a")
    ax.set_ylabel(metrik.upper().replace("_", "-"), color="#3d3d3a")
    ax.set_title(judul, loc="left", fontsize=11, color="#1f1f1e")
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors="#5f5e5a", labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Case 03 - RQ1 kurva belajar")
    ap.add_argument("--csv", default="data/processed/kredit.csv")
    ap.add_argument("--target", default="TARGET")
    ap.add_argument("--grup", default="kelompok_umur")
    ap.add_argument("--ukuran", default="500,1000,2000,5000,10000,20000,50000")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-uji", type=int, default=5000)
    ap.add_argument("--tabpfn-maks", type=int, default=5000)
    ap.add_argument("--tanpa-tabpfn", action="store_true")
    ap.add_argument("--outdir", default="results/case03_rq1")
    args = ap.parse_args()

    ukuran = [int(u) for u in args.ukuran.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    y_all = df[args.target].to_numpy()
    X_all = df.drop(columns=[args.target, args.grup]).select_dtypes(include="number")

    model_list = ["Regresi Logistik", "XGBoost", "LightGBM"]
    if not args.tanpa_tabpfn:
        try:
            import tabpfn  # noqa: F401
            model_list.append("TabPFN")
        except ImportError:
            print("tabpfn belum terpasang (pip install tabpfn) -> TabPFN dilewati\n")

    rows = []
    for seed in seeds:
        set_all_seeds(seed)
        idx_kolam, idx_uji = train_test_split(np.arange(len(y_all)), test_size=args.n_uji,
                                              stratify=y_all, random_state=seed)
        X_uji, y_uji = X_all.iloc[idx_uji], y_all[idx_uji]
        urut = idx_kolam[urutan_bersarang(y_all[idx_kolam], seed)]
        for n in ukuran:
            if n > len(urut):
                continue
            pilih = urut[:n]
            X_tr, y_tr = X_all.iloc[pilih], y_all[pilih]
            for nama in model_list:
                if nama == "TabPFN" and n > args.tabpfn_maks:
                    continue
                t0 = time.time()
                try:
                    m = buat_model(nama, seed)
                    m.fit(X_tr, y_tr)
                    prob = m.predict_proba(X_uji)[:, 1]
                except Exception as exc:  # noqa: BLE001
                    print(f"  {nama} gagal pada n={n}: {exc}")
                    if nama == "TabPFN":
                        model_list.remove("TabPFN")
                        print("  TabPFN dilewati untuk sisa eksperimen.")
                    continue
                skor = evaluate.evaluate_classification(y_uji, (prob >= 0.5).astype(int), prob)
                durasi = time.time() - t0
                rows.append({"model": nama, "seed": seed, "fold": 0, "ukuran": n,
                             "detik": durasi, **skor})
                print(f"seed {seed}  n={n:>6}  {nama:<17} AUC {skor['roc_auc']:.4f}  "
                      f"PR-AUC {skor['pr_auc']:.4f}  ECE {skor['ece']:.4f}  ({durasi:.0f} dtk)")

    hasil = pd.DataFrame(rows)
    hasil.to_csv(out / "rq1_mentah.csv", index=False)

    metrik = ["roc_auc", "pr_auc", "ece", "brier", "detik"]
    agg = hasil.groupby(["model", "ukuran"])[metrik].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.fillna(0).reset_index()
    agg.to_csv(out / "rq1_ringkasan_angka.csv", index=False)

    tabel = hasil.assign(model_ukuran=hasil["model"] + " | n=" + hasil["ukuran"].astype(str))
    tabel = reporting.summarize(tabel.drop(columns=["model", "ukuran"]).rename(
        columns={"model_ukuran": "model"}), metrics=["roc_auc", "pr_auc", "ece"])
    reporting.to_markdown(tabel, out / "rq1_tabel.md", caption="RQ1: kinerja per ukuran data latih")

    pivot = agg.pivot(index="ukuran", columns="model", values="roc_auc_mean").round(4)
    print("\n" + "=" * 62)
    print("RQ1 - ROC-AUC rata-rata per ukuran data latih")
    print("=" * 62)
    print(pivot.to_string())
    if "TabPFN" in pivot.columns:
        boost = pivot[[c for c in ("XGBoost", "LightGBM") if c in pivot.columns]].max(axis=1)
        selisih = (pivot["TabPFN"] - boost).dropna()
        print("\nTabPFN dikurangi boosting terbaik (positif = TabPFN unggul):")
        print(selisih.round(4).to_string())

    gambar(agg, "roc_auc", "RQ1 · ROC-AUC terhadap ukuran data latih", out / "rq1_kurva_auc.png")
    gambar(agg, "pr_auc", "RQ1 · PR-AUC terhadap ukuran data latih", out / "rq1_kurva_prauc.png")
    print(f"\nDisimpan ke {out}/")


if __name__ == "__main__":
    main()
