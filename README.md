# Pengangguran vs lowongan kerja di Indonesia: data mining

Apakah lowongan yang tersedia cocok dengan pendidikan para penganggur? Proyek ini membandingkan data
pengangguran BPS (Sakernas Agustus 2025) dengan 18.838 lowongan Karirhub Kemnaker yang tayang Oktober
s.d. Desember 2026, lalu menggali polanya dengan empat model.

Final project Celerates CAMP Batch 5 (Data Analyst & Business Intelligence).

**Dashboard:** _URL Streamlit menyusul_

## Temuan utama

* Lulusan SD ke bawah menyumbang 16,1% penganggur, tetapi hanya 3,3% kuota lowongan meminta mereka.
* Lulusan Diploma sebaliknya: 2,0% penganggur berbanding 11,7% kuota lowongan.
* Secara nasional ada 156 penganggur per lowongan Karirhub yang jenjangnya diketahui.

## Alur

```
Lowongan Karirhub ─► assessing & cleaning ─┐
                                           ├─► data warehouse ─► model M1-M4 ─► CSV agregat ─► dashboard Streamlit
Data BPS ──────────────────────────────────┘   (PostgreSQL)                    (data/export/)
```

## Model

Target ditetapkan sebelum melihat data uji. Angka diambil dari `data/export/model_ringkasan.csv`.

| Model | Tujuan | Metode | Metrik | Target | Hasil |
|---|---|---|---|---|---|
| M1 | Mengenali jenjang pendidikan dari teks lowongan, lalu mengisi lowongan yang tidak mencantumkannya | Klasifikasi teks (TF-IDF, regresi logistik) | macro-F1 data uji | ≥ 0,75 | 0,78 (baseline 0,12) |
| M2 | Mengelompokkan 514 kab/kota menurut kepadatan lowongan, TPT, dan status kota | K-Means, 4 klaster | silhouette | ≥ 0,35 | 0,39 |
| M3 | Memperkirakan risiko TPT kab/kota di atas angka nasional | Regresi logistik, 5-fold | ROC-AUC | ≥ 0,75 | 0,77 (baseline 0,67) |
| M4 | Menemukan keterampilan yang diminta bersama | FP-Growth, 30 aturan | lift terendah | ≥ 1,5 | 7,60 |

TPT = tingkat pengangguran terbuka.

## Struktur folder

| Folder | Isi |
|---|---|
| `app/` | Dashboard Streamlit dan dependensinya |
| `models/` | `train.py`: melatih dan mengevaluasi M1 s.d. M4 |
| `notebooks/` | Wrangling, EDA, dan pemodelan beserta penjelasan dan hasilnya |
| `analysis/` | `assess_clean.py`: assessing, cleaning, dan laporan kualitas data |
| `data/export/` | Hasil agregat dan model yang dibaca dashboard |

## Menjalankan dashboard

Cukup isi repo ini. Database dan kredensial tidak diperlukan.

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Untuk Streamlit Community Cloud, pilih `app/streamlit_app.py` sebagai main file. Secrets tidak diperlukan.

## Yang tidak disertakan

Pengumpulan data (crawler dan unduhan BPS), data warehouse PostgreSQL, dan dashboard Tableau adalah bagian dari
proyek yang sama, tetapi tidak ada di repo ini. Data mentah tingkat lowongan juga tidak disertakan. Akibatnya:

* Notebook dapat dibaca lengkap dengan grafik dan hasilnya, tetapi tidak dapat dijalankan ulang hanya dari repo ini.
  Tabel yang menampilkan baris lowongan satu per satu sudah dikosongkan.
* `models/train.py` membutuhkan data warehouse tersebut (koneksi lewat variabel lingkungan `PG_DSN`).
* `analysis/assess_clean.py` membutuhkan data mentah dan tabel referensi wilayah.

## Sumber data dan batasan

* **Karirhub Kemnaker** (<https://karirhub.kemnaker.go.id>), diambil 29 Desember 2026. Lowongan yang berasal dari
  Kalibrr dikecualikan. Portal ini hanya memuat sebagian lowongan di Indonesia, jadi bandingkan porsinya, bukan jumlah mutlaknya.
* **BPS** (<https://webapi.bps.go.id>). Penganggur per jenjang hanya resmi di tingkat nasional; angka provinsi dan
  kab/kota adalah estimasi. Angkatan kerja 359 dari 514 kab/kota juga estimasi.
* Provinsi dengan kurang dari 100 lowongan dan kab/kota dengan kurang dari 50 lowongan tidak ditampilkan pada perbandingan kesenjangan.
