"""Menyiapkan data/processed/kredit.csv dari data Home Credit Default Risk (Case 03).

Pemakaian (dari folder dm-pbl-starter, venv aktif):
    python siapkan_kredit.py                    # semua baris
    python siapkan_kredit.py --sampel 100000    # sampel bertingkat 100 ribu baris

Masukan : data/raw/home-credit-default-risk/ (zip hasil unduhan Kaggle atau
          application_train.csv yang sudah diekstrak)
Keluaran: data/processed/kredit.csv           fitur numerik + TARGET + kelompok_umur
          data/processed/ringkasan_kolom.csv  tipe dan proporsi kosong per kolom
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

NAMA_FILE = "application_train.csv"


def baca_application_train(folder: Path) -> pd.DataFrame:
    csv = folder / NAMA_FILE
    if csv.exists():
        print(f"membaca {csv}")
        return pd.read_csv(csv)
    zips = sorted(folder.glob("*.zip"))
    if not zips:
        raise SystemExit(f"Tidak ada {NAMA_FILE} atau file .zip di {folder}. Unduh dulu dari Kaggle.")
    with zipfile.ZipFile(zips[0]) as zf:
        if NAMA_FILE not in zf.namelist():
            raise SystemExit(f"{NAMA_FILE} tidak ada di dalam {zips[0].name}")
        print(f"membaca {NAMA_FILE} langsung dari {zips[0].name}")
        with zf.open(NAMA_FILE) as f:
            return pd.read_csv(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Siapkan kredit.csv untuk Case 03")
    ap.add_argument("--masukan", default="data/raw/home-credit-default-risk")
    ap.add_argument("--keluaran", default="data/processed/kredit.csv")
    ap.add_argument("--sampel", type=int, default=None, help="jumlah baris sampel bertingkat")
    ap.add_argument("--batas-umur", type=int, default=30)
    args = ap.parse_args()

    df = baca_application_train(Path(args.masukan))
    n_awal, k_awal = df.shape
    print(f"data mentah: {n_awal} baris, {k_awal} kolom")

    # 1. Umur dari DAYS_BIRTH (hari sebelum tanggal pengajuan, bernilai negatif)
    umur = -df["DAYS_BIRTH"] / 365.25
    df["kelompok_umur"] = (umur < args.batas_umur).map(
        {True: f"<{args.batas_umur}", False: f">={args.batas_umur}"}
    )

    # 2. Anomali yang dikenal: DAYS_EMPLOYED = 365243 berarti tidak bekerja / tidak tercatat
    n_anomali = int((df["DAYS_EMPLOYED"] == 365243).sum())
    df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = float("nan")

    # 3. Ambil fitur numerik saja, buang ID (bukan fitur)
    numerik = df.select_dtypes(include="number").columns.drop(["SK_ID_CURR", "TARGET"])
    keluar = df[list(numerik) + ["TARGET", "kelompok_umur"]]

    # 4. Sampel bertingkat: proporsi TARGET tetap sama
    if args.sampel and args.sampel < len(keluar):
        frac = args.sampel / len(keluar)
        keluar = keluar.groupby("TARGET", group_keys=False).sample(frac=frac, random_state=0)
        keluar = keluar.sample(frac=1.0, random_state=0).reset_index(drop=True)

    path = Path(args.keluaran)
    path.parent.mkdir(parents=True, exist_ok=True)
    keluar.to_csv(path, index=False)

    ringkasan = pd.DataFrame({
        "kolom": keluar.columns,
        "tipe": [str(t) for t in keluar.dtypes],
        "proporsi_kosong": keluar.isna().mean().round(4).values,
    })
    ringkasan.to_csv(path.parent / "ringkasan_kolom.csv", index=False)

    # Angka untuk data_card.md
    print("\n" + "=" * 62)
    print("RINGKASAN UNTUK data_card.md")
    print("=" * 62)
    print(f"Data mentah            : {n_awal} baris, {k_awal} kolom")
    print(f"Data keluaran          : {len(keluar)} baris, {keluar.shape[1]} kolom "
          f"({len(numerik)} fitur numerik + TARGET + kelompok_umur)")
    print(f"Kolom non-numerik dibuang: {k_awal - len(numerik) - 2} (plus SK_ID_CURR)")
    print(f"Anomali DAYS_EMPLOYED=365243 diganti kosong: {n_anomali} baris (data mentah)")
    print(f"TARGET=1 (gagal bayar) : {int(keluar['TARGET'].sum())} "
          f"({keluar['TARGET'].mean():.2%})")
    print("\nPer kelompok umur:")
    print(keluar.groupby("kelompok_umur")["TARGET"].agg(n="size", proporsi_gagal_bayar="mean")
          .round(4).to_string())
    paling_kosong = ringkasan.sort_values("proporsi_kosong", ascending=False).head(5)
    print("\n5 kolom paling banyak kosong:")
    print(paling_kosong.to_string(index=False))
    print(f"\nDisimpan: {path} dan {path.parent / 'ringkasan_kolom.csv'}")


if __name__ == "__main__":
    main()
