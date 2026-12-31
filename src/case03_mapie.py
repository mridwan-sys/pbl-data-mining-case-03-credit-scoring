"""Case 03 - Langkah 4c: prediksi konformal dengan MAPIE.

Prediksi konformal mengganti satu tebakan ("lancar") dengan HIMPUNAN jawaban
yang dijamin memuat label sebenarnya dengan peluang minimal tingkat keyakinan
(mis. 90%). Untuk kredit artinya:
    {lancar}           -> model yakin peminjam lancar
    {gagal bayar}      -> model yakin peminjam gagal bayar
    {lancar, gagal}    -> model ragu -> tinjau manual oleh petugas

Protokol (lipatan sama dengan protokol terkunci, 5 lipatan x 3 seed):
  * Data latih tiap lipatan dibagi 75% untuk melatih XGBoost, 25% untuk
    kalibrasi konformal; dievaluasi pada data uji lipatan itu.
  * Metode 1 - LAC marginal (MAPIE SplitConformalClassifier).
  * Metode 2 - LAC per kelompok umur (Mondrian): kuantil dihitung terpisah per
    kelompok, sehingga jaminan cakupan berlaku di tiap kelompok.
  * Dilaporkan: cakupan empiris (keseluruhan, per kelas, per kelompok umur),
    rata-rata ukuran himpunan, dan persentase kasus "ragu".

Pemakaian (dari folder dm-pbl-starter, venv aktif):
    python -u case03_mapie.py | Tee-Object results\\log_mapie.txt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mapie
import numpy as np
import pandas as pd
from mapie.classification import SplitConformalClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

KEYAKINAN = [0.80, 0.90, 0.95]


def buat_xgb(seed: int):
    return XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.05,
                         eval_metric="logloss", tree_method="hist",
                         random_state=seed, n_jobs=-1)


def kuantil_lac(skor: np.ndarray, keyakinan: float) -> float:
    n = len(skor)
    tingkat = min(1.0, np.ceil((n + 1) * keyakinan) / n)
    return float(np.quantile(skor, tingkat, method="higher"))


def ringkas(himpunan: np.ndarray, y: np.ndarray, grup: np.ndarray) -> dict:
    """himpunan: array bool (n, 2) -> kolom 0 = lancar, 1 = gagal bayar."""
    tercakup = himpunan[np.arange(len(y)), y]
    ukuran = himpunan.sum(axis=1)
    r = {"cakupan": tercakup.mean(),
         "cakupan_lancar": tercakup[y == 0].mean(),
         "cakupan_gagal_bayar": tercakup[y == 1].mean(),
         "ukuran_rata2": ukuran.mean(),
         "persen_ragu": (ukuran == 2).mean(),
         "persen_kosong": (ukuran == 0).mean()}
    for g in np.unique(grup):
        m = grup == g
        r[f"cakupan_{g}"] = tercakup[m].mean()
        r[f"ragu_{g}"] = (ukuran[m] == 2).mean()
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description="Case 03 - prediksi konformal")
    ap.add_argument("--csv", default="data/processed/kredit.csv")
    ap.add_argument("--target", default="TARGET")
    ap.add_argument("--grup", default="kelompok_umur")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--outdir", default="results/case03_mapie")
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    y = df[args.target].to_numpy().astype(int)
    grup = df[args.grup].astype(str).to_numpy()
    X = df.drop(columns=[args.target, args.grup]).select_dtypes(include="number")
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"MAPIE {mapie.__version__} | data {len(df)} baris | keyakinan {KEYAKINAN}\n")

    rows, cek_selisih = [], []
    mulai = time.time()
    for seed in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            t0 = time.time()
            i_fit, i_cal = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
            model = buat_xgb(seed).fit(X.iloc[i_fit], y[i_fit])
            p_cal = model.predict_proba(X.iloc[i_cal])
            p_te = model.predict_proba(X.iloc[te])
            skor_cal = 1 - p_cal[np.arange(len(i_cal)), y[i_cal]]  # skor LAC

            # Metode 1: MAPIE (model sudah dilatih -> prefit=True)
            mp = SplitConformalClassifier(estimator=model, confidence_level=KEYAKINAN,
                                          conformity_score="lac", prefit=True)
            mp.conformalize(X.iloc[i_cal], y[i_cal])
            _, himp = mp.predict_set(X.iloc[te])  # (n, 2 kelas, n_keyakinan)

            for k, cl in enumerate(KEYAKINAN):
                h_mapie = himp[:, :, k].astype(bool)
                rows.append({"metode": "LAC marginal (MAPIE)", "keyakinan": cl, "seed": seed,
                             "fold": fold, **ringkas(h_mapie, y[te], grup[te])})
                # pemeriksaan silang: implementasi sendiri harus sama dengan MAPIE
                q = kuantil_lac(skor_cal, cl)
                h_sendiri = (1 - p_te) <= q
                cek_selisih.append(float((h_sendiri != h_mapie).mean()))

                # Metode 2: Mondrian per kelompok umur
                h_mon = np.zeros_like(h_sendiri)
                for g in np.unique(grup):
                    mc, mt = grup[i_cal] == g, grup[te] == g
                    qg = kuantil_lac(skor_cal[mc], cl)
                    h_mon[mt] = (1 - p_te[mt]) <= qg
                rows.append({"metode": "LAC per kelompok umur (Mondrian)", "keyakinan": cl,
                             "seed": seed, "fold": fold, **ringkas(h_mon, y[te], grup[te])})
            r90 = [r for r in rows if r["seed"] == seed and r["fold"] == fold
                   and r["keyakinan"] == 0.9 and r["metode"].startswith("LAC marginal")][0]
            print(f"seed {seed} lipatan {fold}  cakupan 90%: {r90['cakupan']:.3f}  "
                  f"ragu {r90['persen_ragu']:.3f}  ({time.time() - t0:.0f} dtk)")

    hasil = pd.DataFrame(rows)
    hasil.to_csv(out / "konformal_per_lipatan.csv", index=False)
    kol = [c for c in hasil.columns if c not in ("metode", "keyakinan", "seed", "fold")]
    agg = hasil.groupby(["metode", "keyakinan"])[kol].agg(["mean", "std"])
    tabel = pd.DataFrame(index=agg.index)
    for c in kol:
        tabel[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(agg[(c, "mean")], agg[(c, "std")])]
    tabel = tabel.reset_index()
    tabel.to_csv(out / "konformal_ringkasan.csv", index=False)

    print("\n" + "=" * 70)
    print(f"PREDIKSI KONFORMAL (XGBoost, {len(hasil) // (2 * len(KEYAKINAN))} lipatan)")
    print("=" * 70)
    utama = ["metode", "keyakinan", "cakupan", "cakupan_lancar", "cakupan_gagal_bayar",
             "ukuran_rata2", "persen_ragu"]
    print(tabel[utama].to_string(index=False))
    grup_kol = ["metode", "keyakinan"] + [c for c in tabel.columns if c.startswith(("cakupan_<", "cakupan_>", "ragu_"))]
    print("\nPer kelompok umur:")
    print(tabel[grup_kol].to_string(index=False))
    print(f"\nPemeriksaan silang MAPIE vs hitungan sendiri: rata-rata selisih himpunan "
          f"{np.mean(cek_selisih):.4%} (wajar < 1%, beda cara pembulatan kuantil)")
    print(f"\nSelesai dalam {(time.time() - mulai) / 60:.1f} menit. Disimpan ke {out}/")


if __name__ == "__main__":
    main()
