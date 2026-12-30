# Laporan kualitas data (2026-12-29)

## 1. Lowongan Karirhub
File: `karirhub_latest.csv`. 20.514 baris. 33 kolom.

**Nilai kosong per kolom**

| Kolom | Kosong | Persen |
|---|---|---|
| title | 0 | 0.0% |
| published_at | 0 | 0.0% |
| min_education | 1115 | 5.4% |
| region_name | 0 | 0.0% |
| qualification | 5 | 0.0% |
| skills | 9150 | 44.6% |
| job_function | 0 | 0.0% |

**Temuan assessing**

* Duplikat `vacancy_id`: 0 baris (0.0%).
* Tanggal tayang tidak terbaca: 0; di luar periode 2026-10-01 s.d. 2026-12-31: 0.
* Sumber Kalibrr (dikecualikan): 1676 (8.2%).
* Lokasi nasional tanpa kab/kota: 3313 (16.1%); dihitung di tingkat nasional saja.
* Label pendidikan tak dikenal: tidak ada.
* Kuota ekstrem (> 50, aturan 3×IQR): 89 lowongan; kuota dibatasi agar tidak mendominasi agregat.
* Nama kab/kota tidak cocok referensi: 24 nama (contoh: kab adm kep seribu, kab banyuasin, kab batanghari, kab fak fak, kab gunungkidul, kab kep siau tagulandang biaro, kab labuhanbatu, kab labuhanbatu selatan).

**Distribusi jenjang setelah pembersihan**

| Jenjang | Lowongan | Persen |
|---|---|---|
| SMA | 7662 | 40.7% |
| Universitas | 3806 | 20.2% |
| SMK | 2988 | 15.9% |
| Diploma | 2451 | 13.0% |
| Tidak disebut | 1114 | 5.9% |
| SMP | 416 | 2.2% |
| <=SD | 401 | 2.1% |

**Langkah pembersihan (sebelum → sesudah)**

| Langkah | Sebelum | Sesudah | Terbuang |
|---|---|---|---|
| Hapus duplikat vacancy_id | 20514 | 20514 | 0 |
| Buang sumber Kalibrr | 20514 | 18838 | 1676 |
| Buang tanggal tidak terbaca | 18838 | 18838 | 0 |
| Batasi periode 2026-10-01 s.d. 2026-12-31 | 18838 | 18838 | 0 |
| Buang judul kosong | 18838 | 18838 | 0 |

## 2. Data BPS
* `bps_tpt_kabkota.csv` tahun 2023: 514 kab/kota, 0 kab/kota referensi tidak ada.
* `bps_tpt_kabkota.csv` tahun 2024: 514 kab/kota, 0 kab/kota referensi tidak ada.
* `bps_tpt_kabkota.csv` tahun 2025: 514 kab/kota, 0 kab/kota referensi tidak ada.
* Penganggur > angkatan kerja: 0 baris. TPT tercatat berbeda > 0,2 poin dari hitungan ulang: 16 baris.
* Sumber angkatan kerja kab/kota 2025: estimasi 359, bps_provinsi 155.
* `bps_prov_pendidikan.csv`: 38 provinsi, label pendidikan tak dikenal: tidak ada, nama provinsi tak cocok: tidak ada.
* Sumber porsi jenjang penganggur per provinsi: estimasi_porsi_nasional 38 provinsi.
* `bps_konteks_kabkota.csv`: 514 baris.

**Sumber dan estimasi (dari tools/bps_to_csv.py)**

- TPT kab/kota: var 2824, tahun [2021, 2022, 2023, 2024, 2025]; tahun analisis 2025, 514 kab/kota.
- TPT nasional: baris INDONESIA var 543 dan 2394; tahun 2021 s.d. 2023 dari reference/tpt_nasional_bps.csv.
- Angkatan kerja kab/kota 2025: 155 dari tabel BPS provinsi, 359 ESTIMASI (sisa AK provinsi Agustus 2025 dibagi menurut jumlah penduduk 2025, reference/penduduk_kabkota_2025.csv; 513 kab/kota punya angka penduduk). Tabel dipakai: 1100: var288, var589; 1300: var473; 1400: var149; 1700: var609; 1800: var49; 3400: var368; 5300: var1407, var545; 6400: var37; 7300: var1770; 7400: var399
- Penganggur per jenjang nasional: var 674 (Agustus 2025); TPT per jenjang: var 1179 (2025). AK per jenjang = penganggur / TPT x 100.
- Penganggur per jenjang per provinsi (Agustus 2025): 0 provinsi dari tabel BPS provinsi (porsi jenjang tabel x penganggur provinsi var 2394), 38 provinsi ESTIMASI (porsi jenjang nasional). AK per jenjang = penganggur / TPT jenjang nasional x 100 (estimasi).
- Konteks kab/kota: IPM dan proporsi informal memakai NILAI PROVINSI (var 2207/494, 2153/1162); pct_perkotaan = 100 untuk Kota, 0 untuk Kabupaten (proksi). PDRB per kapita tidak tersedia.