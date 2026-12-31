# Kartu Data (Data Card) — Case 03 Credit Scoring

## Identitas
- **Nama dataset**: Home Credit Default Risk — berkas `application_train.csv`
- **Sumber / tautan**: Kompetisi Kaggle, https://www.kaggle.com/competitions/home-credit-default-risk
- **Tanggal unduh**: 29 Oktober 2026
- **Lisensi dan ketentuan pemakaian**: tunduk pada aturan kompetisi Kaggle (tab Rules), yang disetujui sebelum mengunduh. Dipakai hanya untuk keperluan akademik/non-komersial.
- **Apakah boleh disebarluaskan ulang?** Tidak. Data mentah tidak diunggah ke repositori atau dilampirkan di artikel; yang dilaporkan hanya hasil agregat. Pembaca diarahkan ke halaman kompetisi.

## Cakupan
- **Unit analisis**: satu baris = satu pengajuan pinjaman (aplikasi) dari satu klien, diidentifikasi oleh `SK_ID_CURR`.
- **Jumlah baris / kolom**: data mentah 307.511 baris, 122 kolom; setelah disiapkan (sampel) 100.000 baris, 106 kolom (104 fitur numerik + `TARGET` + `kelompok_umur`).
- **Periode waktu**: tidak disebutkan dalam data. Tidak ada kolom tanggal pengajuan; kolom waktu (`DAYS_*`) relatif terhadap tanggal pengajuan masing-masing.
- **Cakupan wilayah**: tidak disebutkan oleh penyedia data.

## Kamus variabel
Daftar lengkap tipe dan proporsi kosong ada di `data/processed/ringkasan_kolom.csv`. Arti tiap kolom ada di `HomeCredit_columns_description.csv` (ikut terunduh dalam zip Kaggle). Kolom utama:

| Kolom | Tipe | Satuan | Keterangan | Proporsi kosong |
|---|---|---|---|---|
| TARGET | biner | - | 1 = klien mengalami kesulitan pembayaran, 0 = lainnya | 0 |
| kelompok_umur | kategori | - | turunan: umur = -DAYS_BIRTH / 365,25, dibagi `<30` dan `>=30` | 0 |
| DAYS_BIRTH | bilangan bulat | hari | umur klien saat mengajukan, bernilai negatif | 0 |
| DAYS_EMPLOYED | bilangan | hari | lama bekerja sebelum mengajukan, bernilai negatif | 17,97% |
| AMT_INCOME_TOTAL | bilangan | mata uang lokal | penghasilan klien | 0,00% |
| AMT_CREDIT | bilangan | mata uang lokal | jumlah kredit yang diajukan | 0,00% |
| AMT_ANNUITY | bilangan | mata uang lokal | angsuran per periode | 0,00% |
| EXT_SOURCE_1/2/3 | bilangan 0–1 | skor | skor dari sumber data eksternal (dinormalisasi) | 56,50% / 0,21% / 20,02% |

## Target
- **Variabel target**: `TARGET`
- **Definisi operasional**: bernilai 1 bila klien terlambat membayar lebih dari X hari pada setidaknya satu dari Y angsuran pertama (menurut deskripsi penyedia data; nilai X dan Y tidak diungkapkan). Selain itu bernilai 0.
- **Distribusi kelas**: TARGET=1 sebanyak 8.073 baris (8,07%) pada data sampel. Per kelompok umur: `<30` n=14.688 (14,7%), proporsi gagal bayar 11,18%; `>=30` n=85.312 (85,3%), proporsi gagal bayar 7,54%. Tingkat dasar gagal bayar kelompok muda sekitar 1,5 kali kelompok tua, dan perbedaan ini perlu diperhitungkan saat membaca audit keadilan.

## Pembersihan yang dilakukan
1. Membuat kolom `kelompok_umur` dari `DAYS_BIRTH` (batas 30 tahun) untuk audit keadilan.
2. Mengganti nilai anomali `DAYS_EMPLOYED = 365243` (sekitar 1.000 tahun, menandakan tidak bekerja/tidak tercatat) menjadi kosong: 55.374 baris (18,0% dari data mentah).
3. Membuang `SK_ID_CURR` (ID, bukan fitur) dan seluruh kolom non-numerik (16 kolom).
4. Nilai kosong diisi median (regresi logistik dan random forest, di dalam Pipeline) atau ditangani langsung oleh XGBoost dan LightGBM; lihat `src/case03_eksperimen.py`.
5. Sampel bertingkat 100.000 baris berdasarkan TARGET (proporsi kelas dipertahankan), seed 0.

## Keterbatasan yang diketahui
- Kelas tidak seimbang (sekitar 8% gagal bayar), sehingga akurasi bukan metrik utama.
- Tidak ada tanggal pengajuan, sehingga dipakai validasi silang bertingkat acak, bukan pembagian berbasis waktu.
- Kolom kategori (mis. jenis kelamin, pendidikan, pekerjaan) belum dipakai sebagai fitur pada tahap ini.
- Banyak kolom memiliki proporsi kosong tinggi, hingga 69,79% (mis. `COMMONAREA_AVG/MODE/MEDI`, `NONLIVINGAPARTMENTS_*`); lihat `ringkasan_kolom.csv`.
- Hanya tabel `application_train`; tabel pendukung (bureau, previous_application, dll.) belum digabung.

## Risiko privasi
- Data sudah dianonimkan oleh penyedia: tidak ada nama, alamat, atau nomor identitas; klien hanya dikenali lewat `SK_ID_CURR`.
- Atribut sensitif (umur, jenis kelamin) ada di data dan dipakai hanya untuk audit keadilan, dilaporkan secara agregat.
