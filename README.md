# Case 03 — Prediksi gagal bayar kredit

Kode dan dokumentasi sumber data untuk artikel yang disiapkan ke *Scientific Journal of
Informatics* (SJI), Universitas Islam Syekh-Yusuf.

**Tim:** Muhamad Fahri Ardiansyah, Ryan Adiputra, Mohamad Jepri Ananda, Hisyam Mufti Ramadhan

**Pembimbing:** Mohammad Ridwan, Program Studi Sistem Informasi

## Repositori ini tidak memuat dataset

Yang disetor ke sini hanya kode, skrip atau petunjuk pengunduhan data, gambar dan tabel
hasil, serta dokumentasi sumber data di bawah. Yang **tidak** disetor: berkas dataset dalam
bentuk apa pun, salinan data mentah maupun hasil pembersihannya, data pribadi, serta
kredensial atau token.

Alasannya, data yang dipakai adalah milik pihak lain, dan mengunggahnya ulang sering
melanggar ketentuan penyedianya. Syarat reproduktibilitas jurnal tetap terpenuhi selama
pembaca bisa menempuh tiga hal: mengetahui dari mana data diperoleh, mengunduhnya sendiri,
lalu menjalankan kode yang sama. Tiga hal itulah yang didokumentasikan di bawah.

Berkas berekstensi data sudah diblokir lewat `.gitignore`. Kalau sebuah berkas data
terlanjur ter-*commit*, jangan hanya dihapus pada commit berikutnya, karena riwayat Git
masih menyimpannya. Laporkan ke pembimbing supaya riwayatnya dibersihkan.

## Sumber data

Case ini memakai **data sekunder**. Datanya tidak diunggah ke repositori ini. Lengkapi
tabel di bawah supaya pembaca artikel dapat mengunduhnya sendiri.

| Hal | Isi |
|---|---|
| Nama dataset | Home Credit Default Risk, berkas `application_train.csv` |
| Penyedia | Home Credit, melalui kompetisi Kaggle (2018) |
| Tautan unduh | https://www.kaggle.com/competitions/home-credit-default-risk/data |
| Lisensi atau ketentuan pakai | Aturan kompetisi Kaggle (tab Rules), disetujui sebelum mengunduh |
| Boleh diunggah ulang? | Tidak |
| Tanggal diunduh | 29 Oktober 2026 |
| Jumlah baris dan kolom | 307.511 baris, 122 kolom (mentah); 100.000 baris, 104 fitur numerik (sampel bertingkat) |
| Versi atau rilis | Kompetisi 2018 |

Rincian variabel, pembersihan, dan keterbatasan: [hasil/kartu-data.md](hasil/kartu-data.md).

### Cara mengunduh

1. Masuk ke akun Kaggle, buka tautan unduh di atas, lalu setujui aturan kompetisinya.
2. Unduh `home-credit-default-risk.zip`.
3. Simpan zip itu di `data/raw/home-credit-default-risk/`. Folder `data/` tidak ikut disetor.

## Cara menjalankan

Semua perintah dijalankan dari folder utama repositori.

```
pip install -r requirements.txt
python src/siapkan_kredit.py --sampel 100000
python src/case03_eksperimen.py
python src/case03_rq1.py
python src/case03_minggu11.py
python src/case03_minggu12.py
python src/case03_mapie.py
```

Tabel dan gambar artikel dibuat dari keluaran di atas:

```
mkdir keluaran
python src/ulang_oof.py data/processed/kredit.csv keluaran
python src/gambar3_4.py results keluaran
```

`tabel_gambar2_5.py` membaca `oof_seed0.csv` dan `kredit.csv` dari satu folder, jadi salin
`data/processed/kredit.csv` ke `keluaran/` dulu, lalu:

```
python src/tabel_gambar2_5.py results keluaran keluaran
```

TabPFN memerlukan akun Prior Labs untuk mengunduh modelnya. Tanpa TabPFN, jalankan
`python src/case03_rq1.py --tanpa-tabpfn`.

| Skrip | Isi |
|---|---|
| `siapkan_kredit.py` | sampel bertingkat, pembersihan, kelompok umur |
| `case03_eksperimen.py` | empat model, kalibrasi, sapuan ambang, audit keadilan (5 lipatan x 3 seed) |
| `case03_rq1.py` | kurva belajar TabPFN dan boosting |
| `case03_minggu11.py` | SHAP dan ablasi umur |
| `case03_minggu12.py` | Friedman-Nemenyi, corrected t-test, bootstrap |
| `case03_mapie.py` | prediksi konformal |
| `ulang_oof.py`, `tabel_gambar2_5.py`, `gambar3_4.py` | tabel dan gambar artikel |
| `dmkit/` | perkakas bersama kelas |

## Keluaran

Setiap angka yang masuk ke naskah harus bisa dihasilkan ulang oleh kode di `src/`.
Daftar di bawah menghubungkan tabel dan gambar artikel dengan skrip penghasilnya.

| Keluaran di artikel | Dihasilkan oleh | Berkas di `hasil/` |
|---|---|---|
| Tabel 1 | `case03_eksperimen.py`, `tabel_gambar2_5.py` | `tabel1.md` |
| Tabel 2 | `case03_eksperimen.py`, `tabel_gambar2_5.py` | `tabel2.md` |
| Tabel 3 | `case03_rq1.py`, `tabel_gambar2_5.py` | `tabel3.md` |
| Gambar 1 | digambar terpisah (diagram alur) | `gambar1.png` |
| Gambar 2 | `ulang_oof.py`, `tabel_gambar2_5.py` | `gambar2.png` |
| Gambar 3 | `gambar3_4.py` | `gambar3.png` |
| Gambar 4 | `gambar3_4.py` | `gambar4.png` |
| Gambar 5 | `tabel_gambar2_5.py` | `gambar5.png` |

Ambang optimal 0,15 berlaku untuk rasio biaya FN : FP = 5 : 1.

## Catatan reproduktibilitas

| Hal | Isi |
|---|---|
| Versi Python | 3.14.4 |
| Seed acak | 0, 1, 2 |
| Perkiraan waktu jalan | eksperimen utama 23,7 menit di laptop; TabPFN di CPU jauh lebih lama |
| Kebutuhan memori | belum diukur |

Protokol lengkap beserta sidik jari berkas data: [hasil/protokol.json](hasil/protokol.json).

## Status

- [x] Sumber data terdokumentasi
- [x] Kode praproses
- [x] Kode pemodelan
- [x] Kode evaluasi
- [x] Gambar hasil lengkap
- [x] Seluruh angka naskah terisi dari keluaran kode
- [ ] Naskah lolos `tools/cek-placeholder.py`

## Memeriksa naskah sebelum setor

`tools/cek-placeholder.py` memeriksa berkas .docx dan melaporkan penanda yang masih
tersisa, jumlah gambar, serta referensi yang belum dirujuk:

```
pip install python-docx
python tools/cek-placeholder.py "Artikel-Case-03-*.docx"
```

## Case lain pada proyek yang sama

- Case 01: [Prevalensi stunting tingkat kabupaten](https://github.com/mridwan-sys/pbl-data-mining-case-01-stunting)
- Case 02: [Deteksi hoaks lintas bahasa daerah](https://github.com/mridwan-sys/pbl-data-mining-case-02-hoaks-bahasa-daerah)
- Case 04: [Identifikasi dini dropout mahasiswa](https://github.com/mridwan-sys/pbl-data-mining-case-04-dropout)
- Case 06: [Prakiraan PM2.5 harian Jakarta](https://github.com/mridwan-sys/pbl-data-mining-case-06-pm25-jakarta)
- Case 07: [Prakiraan harga pangan hierarkis](https://github.com/mridwan-sys/pbl-data-mining-case-07-harga-pangan)
- Case 08: [Deteksi pencucian uang berbasis graf](https://github.com/mridwan-sys/pbl-data-mining-case-08-aml-graf)
- Case 09: [Prakiraan konsumsi energi bangunan](https://github.com/mridwan-sys/pbl-data-mining-case-09-energi-bangunan)
- Case 10: [Aksesibilitas transportasi umum ke faskes](https://github.com/mridwan-sys/pbl-data-mining-case-10-akses-faskes)

## Lisensi

Kode pada repositori ini memakai lisensi MIT, lihat [LICENSE](LICENSE). Lisensi itu berlaku
untuk kode saja, bukan untuk data pihak ketiga yang dirujuk di atas.
