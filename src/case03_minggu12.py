"""Case 03 - Minggu 12: uji signifikansi.

Bagian 1 - Perbandingan 8 model pada protokol terkunci (15 lipatan, tanpa latih ulang)
    Friedman + Nemenyi, lalu XGBoost + kalibrasi vs setiap model lain dengan
    Wilcoxon signed-rank dan corrected resampled t-test (Nadeau & Bengio, 2003),
    nilai p dikoreksi Holm. Metrik: ROC-AUC, PR-AUC, ECE, Brier, biaya pada
    ambang 0,15, dan rasio tingkat seleksi <30 / >=30.
Bagian 2 - Ablasi umur pada 15 lipatan (3 seed, lipatan sama dengan protokol terkunci)
Bagian 3 - RQ1: bootstrap berpasangan TabPFN vs boosting pada data uji yang sama

Mengapa ada corrected t-test? Lipatan validasi silang berulang tidak saling
bebas (data latihnya tumpang tindih), sehingga Wilcoxon biasa cenderung terlalu
optimis. Uji Nadeau-Bengio mengoreksi varians untuk hal itu. Laporkan keduanya;
klaim "berbeda nyata" sebaiknya bersandar pada uji yang terkoreksi.

Pemakaian (dari folder dm-pbl-starter, venv aktif):
    python -u case03_minggu12.py --bagian 1,2 | Tee-Object results\\log_minggu12a.txt
    python -u case03_minggu12.py --bagian 3   | Tee-Object results\\log_minggu12b.txt
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from dmkit import stats

ACUAN = "XGBoost + kalibrasi"
AMBANG = 0.15
BIAYA_FN, BIAYA_FP = 5.0, 1.0
RASIO_UJI_LATIH = 1 / 4  # 5 lipatan: data uji 20%, data latih 80%


# ---------------------------------------------------------------------------
# Alat uji
# ---------------------------------------------------------------------------
def corrected_ttest(d) -> float:
    """Corrected resampled t-test (Nadeau & Bengio, 2003). Mengembalikan nilai p dua sisi."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 1.0 if np.isclose(d.mean(), 0) else 0.0
    t = d.mean() / np.sqrt((1 / n + RASIO_UJI_LATIH) * var)
    return float(2 * sps.t.sf(abs(t), df=n - 1))


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    urut = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    terbesar = 0.0
    for r, i in enumerate(urut):
        terbesar = max(terbesar, (m - r) * p[i])
        adj[i] = min(1.0, terbesar)
    return adj


def uji_berpasangan(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = stats.wilcoxon_compare(a, b)
    return {"selisih_rata2": float(np.mean(a - b)), "p_wilcoxon": w["p_value"],
            "p_ttest_terkoreksi": corrected_ttest(a - b)}


# ---------------------------------------------------------------------------
# Bagian 1
# ---------------------------------------------------------------------------
def bagian1(dir_terkunci: Path, out: Path) -> None:
    mentah = pd.read_csv(dir_terkunci / "case03_mentah.csv")
    ambang = pd.read_csv(dir_terkunci / "ambang_per_lipatan.csv")
    adil = pd.read_csv(dir_terkunci / "keadilan_per_lipatan.csv")

    biaya = ambang[np.isclose(ambang["ambang"], AMBANG)][["model", "seed", "fold", "total_biaya"]]
    a = adil[np.isclose(adil["ambang"], AMBANG)]
    rasio = (a.pivot_table(index=["model", "seed", "fold"], columns="grup",
                           values="tingkat_seleksi").reset_index())
    rasio["rasio_seleksi"] = rasio["<30"] / rasio[">=30"]
    data = (mentah.merge(biaya, on=["model", "seed", "fold"])
            .merge(rasio[["model", "seed", "fold", "rasio_seleksi"]], on=["model", "seed", "fold"]))

    metrik = {"roc_auc": True, "pr_auc": True, "ece": False, "brier": False,
              "total_biaya": False, "rasio_seleksi": False}
    ringkas_friedman, pasangan = [], []
    print("=" * 66)
    print("BAGIAN 1 - 8 model, 15 lipatan protokol terkunci")
    print("=" * 66)
    for m, lebih_tinggi_baik in metrik.items():
        wide = data.pivot_table(index=["seed", "fold"], columns="model", values=m)
        fr = stats.friedman_nemenyi(wide, higher_is_better=lebih_tinggi_baik)
        peringkat = fr["peringkat_rata2"]
        ringkas_friedman.append({"metrik": m, "friedman_p": fr["friedman_p"],
                                 "critical_difference": fr["critical_difference"],
                                 "terbaik": peringkat.index[0],
                                 "peringkat_acuan": float(peringkat[ACUAN])})
        print(f"\n[{m}] Friedman p = {fr['friedman_p']:.2e}, CD Nemenyi = {fr['critical_difference']:.2f}")
        print("  peringkat rata-rata (1 = terbaik): " +
              ", ".join(f"{k} {v:.2f}" for k, v in peringkat.items()))

        baris = []
        for lain in wide.columns:
            if lain == ACUAN:
                continue
            r = uji_berpasangan(wide[ACUAN], wide[lain])
            selisih_peringkat = abs(peringkat[ACUAN] - peringkat[lain])
            baris.append({"metrik": m, "acuan": ACUAN, "pembanding": lain, **r,
                          "nemenyi_berbeda": bool(selisih_peringkat > fr["critical_difference"])})
        b = pd.DataFrame(baris)
        b["p_wilcoxon_holm"] = holm(b["p_wilcoxon"])
        b["p_ttest_holm"] = holm(b["p_ttest_terkoreksi"])
        b["signifikan_terkoreksi"] = b["p_ttest_holm"] < 0.05
        pasangan.append(b)
        tampil = b[["pembanding", "selisih_rata2", "p_wilcoxon_holm", "p_ttest_holm",
                    "signifikan_terkoreksi"]]
        print(f"  {ACUAN} dikurangi pembanding:")
        print(tampil.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    pd.DataFrame(ringkas_friedman).to_csv(out / "bagian1_friedman.csv", index=False)
    pd.concat(pasangan).to_csv(out / "bagian1_pasangan.csv", index=False)


# ---------------------------------------------------------------------------
# Bagian 2
# ---------------------------------------------------------------------------
def buat_xgb(seed: int):
    return XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05,
                         eval_metric="logloss", tree_method="hist",
                         random_state=seed, n_jobs=-1)


def bagian2(X, y, grup, out: Path, seeds, kolom_umur) -> None:
    print("\n" + "=" * 66)
    print(f"BAGIAN 2 - Ablasi umur, 5 lipatan x seed {seeds} (buang: {kolom_umur})")
    print("=" * 66)
    varian = {"dengan umur": list(X.columns),
              "tanpa umur": [c for c in X.columns if c not in kolom_umur]}
    rows = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            for nama, kol in varian.items():
                t0 = time.time()
                m = CalibratedClassifierCV(buat_xgb(seed), method="isotonic", cv=3)
                m.fit(X.iloc[tr][kol], y[tr])
                prob = m.predict_proba(X.iloc[te][kol])[:, 1]
                pred = (prob >= AMBANG).astype(int)
                tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
                r = {"varian": nama, "seed": seed, "fold": fold,
                     "roc_auc": roc_auc_score(y[te], prob), "total_biaya": BIAYA_FN * fn + BIAYA_FP * fp}
                for gr in ("<30", ">=30"):
                    mk = grup[te] == gr
                    tn_, fp_, fn_, tp_ = confusion_matrix(y[te][mk], pred[mk], labels=[0, 1]).ravel()
                    r[f"seleksi_{gr}"] = pred[mk].mean()
                    r[f"recall_{gr}"] = tp_ / (tp_ + fn_) if (tp_ + fn_) else np.nan
                    r[f"FPR_{gr}"] = fp_ / (fp_ + tn_) if (fp_ + tn_) else np.nan
                r["rasio_seleksi"] = r["seleksi_<30"] / r["seleksi_>=30"]
                r["rasio_FPR"] = r["FPR_<30"] / r["FPR_>=30"]
                r["selisih_recall"] = abs(r["recall_<30"] - r["recall_>=30"])
                rows.append(r)
                print(f"  seed {seed} lipatan {fold}  {nama:<12} AUC {r['roc_auc']:.4f}  "
                      f"rasio seleksi {r['rasio_seleksi']:.2f}  ({time.time() - t0:.0f} dtk)")
    df = pd.DataFrame(rows)
    df.to_csv(out / "bagian2_ablasi_per_lipatan.csv", index=False)

    hasil = []
    for m in ["roc_auc", "total_biaya", "rasio_seleksi", "rasio_FPR", "selisih_recall"]:
        w = df.pivot_table(index=["seed", "fold"], columns="varian", values=m)
        r = uji_berpasangan(w["tanpa umur"], w["dengan umur"])
        hasil.append({"metrik": m, "dengan_umur": w["dengan umur"].mean(),
                      "tanpa_umur": w["tanpa umur"].mean(), "selisih_tanpa_minus_dengan": r["selisih_rata2"],
                      "lipatan_tanpa_lebih_besar": int((w["tanpa umur"] > w["dengan umur"]).sum()),
                      "n_lipatan": len(w), "p_wilcoxon": r["p_wilcoxon"],
                      "p_ttest_terkoreksi": r["p_ttest_terkoreksi"]})
    h = pd.DataFrame(hasil)
    h["p_ttest_holm"] = holm(h["p_ttest_terkoreksi"])
    h.to_csv(out / "bagian2_ablasi_uji.csv", index=False)
    print("\nRingkasan ablasi (tanpa umur dikurangi dengan umur):")
    print(h.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


# ---------------------------------------------------------------------------
# Bagian 3
# ---------------------------------------------------------------------------
def auc_cepat(y, p) -> float:
    r = sps.rankdata(p)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bagian3(X, y, out: Path, seeds, ukuran, besar, n_uji, n_boot) -> None:
    from case03_rq1 import buat_model, urutan_bersarang

    print("\n" + "=" * 66)
    print(f"BAGIAN 3 - RQ1 bootstrap berpasangan, ukuran {ukuran}, pembanding besar {besar}")
    print("=" * 66)
    cache = out / "bagian3_probabilitas.csv"
    if cache.exists():
        prob = pd.read_csv(cache)
        print(f"memakai probabilitas tersimpan: {cache}")
    else:
        rows = []
        try:
            import tabpfn  # noqa: F401
            model_kecil = ("XGBoost", "LightGBM", "TabPFN")
        except ImportError:
            print("tabpfn belum terpasang -> hanya boosting (perbandingan TabPFN dilewati)")
            model_kecil = ("XGBoost", "LightGBM")
        rencana = [(n, m) for n in ukuran for m in model_kecil]
        rencana += [(besar, m) for m in ("XGBoost", "LightGBM")] if besar else []
        for seed in seeds:
            idx_kolam, idx_uji = train_test_split(np.arange(len(y)), test_size=n_uji,
                                                  stratify=y, random_state=seed)
            urut = idx_kolam[urutan_bersarang(y[idx_kolam], seed)]
            for n, nama in rencana:
                t0 = time.time()
                pilih = urut[:n]
                m = buat_model(nama, seed)
                m.fit(X.iloc[pilih], y[pilih])
                p = m.predict_proba(X.iloc[idx_uji])[:, 1]
                rows.append(pd.DataFrame({"seed": seed, "ukuran": n, "model": nama,
                                          "baris": idx_uji, "y": y[idx_uji], "prob": p}))
                print(f"  seed {seed}  n={n:>6}  {nama:<9} AUC {auc_cepat(y[idx_uji], p):.4f}  "
                      f"({time.time() - t0:.0f} dtk)")
        prob = pd.concat(rows, ignore_index=True)
        prob.to_csv(cache, index=False)

    pasangan = [(("TabPFN", n), (b, n)) for n in ukuran for b in ("XGBoost", "LightGBM")]
    if besar:
        n_max = max(ukuran)
        pasangan += [(("TabPFN", n_max), (b, besar)) for b in ("XGBoost", "LightGBM")]

    rng = np.random.default_rng(0)
    hasil = []
    for (ma, na), (mb, nb) in pasangan:
        per_seed, boot = [], []
        for seed in sorted(prob["seed"].unique()):
            A = prob[(prob.seed == seed) & (prob.model == ma) & (prob.ukuran == na)].sort_values("baris")
            B = prob[(prob.seed == seed) & (prob.model == mb) & (prob.ukuran == nb)].sort_values("baris")
            if A.empty or B.empty:
                continue
            yy, pa, pb = A["y"].to_numpy(), A["prob"].to_numpy(), B["prob"].to_numpy()
            per_seed.append(auc_cepat(yy, pa) - auc_cepat(yy, pb))
            ipos, ineg = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
            d = np.empty(n_boot)
            for k in range(n_boot):  # bootstrap bertingkat pada baris uji
                ii = np.concatenate([rng.choice(ipos, len(ipos)), rng.choice(ineg, len(ineg))])
                d[k] = auc_cepat(yy[ii], pa[ii]) - auc_cepat(yy[ii], pb[ii])
            boot.append(d)
        if not boot:
            continue
        gab = np.mean(boot, axis=0)  # rata-rata selisih antar seed, per ulangan bootstrap
        p = 2 * min((gab <= 0).mean(), (gab >= 0).mean())
        lo, hi = np.quantile(gab, [0.025, 0.975])
        hasil.append({"A": f"{ma} n={na}", "B": f"{mb} n={nb}",
                      "selisih_auc_rata2": float(np.mean(per_seed)),
                      "ci95_bawah": float(lo), "ci95_atas": float(hi),
                      "p_bootstrap": float(max(p, 1 / n_boot)),
                      "seed_A_unggul": f"{sum(s > 0 for s in per_seed)}/{len(per_seed)}"})
    h = pd.DataFrame(hasil)
    if h.empty:
        print("\nTidak ada pasangan TabPFN untuk diuji (TabPFN tidak berjalan).")
        return
    h["p_holm"] = holm(h["p_bootstrap"])
    h["signifikan"] = h["p_holm"] < 0.05
    h.to_csv(out / "bagian3_rq1_bootstrap.csv", index=False)
    print(f"\nSelisih ROC-AUC (A dikurangi B), bootstrap bertingkat {n_boot}x per seed:")
    print(h.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Case 03 - Minggu 12 uji signifikansi")
    ap.add_argument("--bagian", default="1,2,3")
    ap.add_argument("--csv", default="data/processed/kredit.csv")
    ap.add_argument("--target", default="TARGET")
    ap.add_argument("--grup", default="kelompok_umur")
    ap.add_argument("--terkunci", default="results/case03_terkunci")
    ap.add_argument("--outdir", default="results/case03_minggu12")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--kolom-umur", default="DAYS_BIRTH")
    ap.add_argument("--ukuran", default="1000,2000,5000", help="ukuran RQ1 untuk TabPFN dan boosting")
    ap.add_argument("--pembanding-besar", type=int, default=50000,
                    help="ukuran boosting pembanding TabPFN terbesar (0 = lewati)")
    ap.add_argument("--n-uji", type=int, default=5000)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    bagian = {int(b) for b in args.bagian.split(",")}
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    mulai = time.time()

    if 1 in bagian:
        bagian1(Path(args.terkunci), out)
    if bagian & {2, 3}:
        df = pd.read_csv(args.csv)
        y = df[args.target].to_numpy()
        grup = df[args.grup].astype(str).to_numpy()
        X = df.drop(columns=[args.target, args.grup]).select_dtypes(include="number")
        if 2 in bagian:
            bagian2(X, y, grup, out, seeds, [c for c in args.kolom_umur.split(",") if c in X.columns])
        if 3 in bagian:
            bagian3(X, y, out, seeds, [int(u) for u in args.ukuran.split(",")],
                    args.pembanding_besar, args.n_uji, args.n_boot)
    print(f"\nSelesai dalam {(time.time() - mulai) / 60:.1f} menit. Disimpan ke {out}/")


if __name__ == "__main__":
    main()
