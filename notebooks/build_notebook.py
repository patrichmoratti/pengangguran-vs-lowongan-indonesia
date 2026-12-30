"""Membangun dua notebook analisis dari sel-sel di bawah (sumber notebook dirawat di sini).

  python notebooks/build_notebook.py
  jupyter nbconvert --to notebook --execute --inplace notebooks/01_wrangling_eda.ipynb
  jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
"""
from pathlib import Path

import nbformat as nbf

BUKU = {"01_wrangling_eda": [], "02_modeling": []}
cells = BUKU["01_wrangling_eda"]


def pakai(nama):
    global cells
    cells = BUKU[nama]


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ===================== NOTEBOOK 01 =====================
md(r"""
# 01. Data Wrangling dan EDA: Pengangguran menurut Pendidikan vs Lowongan Karirhub

**Final Project Celerates CAMP Batch 5, Data Analyst & Business Intelligence**
Nama: Patrich Moratti Manurung · Topik E1: Pengangguran di Indonesia menurut pendidikan

Proyek ini terdiri dari dua notebook:

| Notebook | Isi |
|---|---|
| **01_wrangling_eda.ipynb** (ini) | business understanding, gathering, assessing, cleaning, EDA, jawaban BQ1 dan BQ2 |
| 02_modeling.ipynb | model data mining M1 s.d. M4, evaluasi, jawaban BQ3 s.d. BQ5, kesimpulan keseluruhan |

Versi produksi dari langkah yang sama dijalankan oleh pipeline (`6_database_etl_model.bat`):
crawler → assessing dan cleaning → data warehouse PostgreSQL → model → dashboard Streamlit dan Tableau.
Notebook memakai aturan yang sama sehingga angkanya dapat dicocokkan.
""")

md(r"""
## 1. Business understanding

Indonesia punya sekitar 7,46 juta penganggur terbuka (BPS, Agustus 2025). Pertanyaannya bukan hanya
berapa, tetapi **apakah lowongan yang tersedia cocok dengan pendidikan para penganggur**.

| Kode | Pertanyaan bisnis | Dijawab dengan |
|---|---|---|
| BQ1 | Lulusan jenjang mana yang paling tidak tertampung lowongan, dan jenjang mana yang justru kekurangan pelamar? | EDA pasokan vs permintaan |
| BQ2 | Di provinsi dan kab/kota mana kesenjangan itu paling terasa? | EDA wilayah (drill-down) |
| BQ3 | Tipe wilayah apa yang terbentuk dari kepadatan lowongan, TPT, dan status kota? | M2 K-Means |
| BQ4 | Faktor apa yang membedakan kab/kota dengan TPT di atas rata-rata nasional? | M3 regresi logistik |
| BQ5 | Keterampilan apa yang diminta bersamaan untuk lulusan menengah dan pendidikan tinggi? | M4 FP-Growth |

Model M1 (klasifikasi teks) mendukung kualitas data: mengisi jenjang pendidikan lowongan yang tidak mencantumkannya.

**Periode:** lowongan tayang 1 Oktober s.d. 31 Desember 2026. Data BPS terbaru: Sakernas Agustus 2025
(kab/kota) dan Agustus 2026 (nasional).
""")

code(r"""
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, f1_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if (Path.cwd().parent / "reference").exists() else Path.cwd()
RAW, BPS, REF, EXPORT = ROOT / "data" / "raw", ROOT / "data" / "bps", ROOT / "reference", ROOT / "data" / "export"
SEED, MULAI, AKHIR = 42, "2026-10-01", "2026-12-31"

# Palet desain 1a (Terakota & Navy), sama dengan dashboard
C = dict(ink="#1E2832", terakota="#B04A2E", navy="#1F3B5C", teal="#2B7A78", oker="#C9952B", muted="#5A6470", line="#DCD3C4", bg="#F8F3EA")
plt.rcParams.update({"figure.facecolor": C["bg"], "axes.facecolor": C["bg"], "axes.edgecolor": C["line"], "axes.labelcolor": C["ink"],
                     "text.color": C["ink"], "xtick.color": C["muted"], "ytick.color": C["muted"], "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": C["line"], "grid.linewidth": 0.6,
                     "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12, "figure.dpi": 110})
pd.set_option("display.max_columns", 40, "display.width", 200, "display.float_format", lambda v: f"{v:,.2f}")
JENJANG_URUT = ["<=SD", "SMP", "SMA", "SMK", "Diploma", "Universitas"]
LABEL = {"<=SD": "≤ SD", "SMP": "SMP", "SMA": "SMA", "SMK": "SMK", "Diploma": "Diploma", "Universitas": "Universitas"}


def judul(ax, t, sub=None):
    ax.set_title(t, loc="left", pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=C["muted"], fontsize=9)


def id_angka(x, d=0):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


ROOT.name
""")

# =====================================================================
md(r"""
## 2. Data wrangling

### 2.1 Gathering data

**Sumber 1: lowongan Karirhub Kemnaker** (`karirhub.kemnaker.go.id`), dikumpulkan dengan crawler `crawler/karirhub.py`:

* Mematuhi `robots.txt` (halaman `/api/` tidak diakses) dan memberi jeda antar-permintaan; identitas crawler mencantumkan tujuan akademik.
* Halaman daftar lowongan (`?page=N`, 18 lowongan per halaman, urut terbaru) ditelusuri mundur sampai tanggal tayang 1 Oktober 2026.
* Tiap halaman detail dirender di server (Next.js); data lengkap lowongan diambil dari JSON yang tertanam di halaman,
  termasuk teks panjang yang disimpan sebagai rujukan terpisah.
* Hasil: 18.941 halaman detail berhasil, 59 gagal (0,3%). Lowongan yang aslinya dari Kalibrr ditandai untuk dibuang,
  karena Kalibrr sudah dipakai di proyek lain dan FP ini mensyaratkan sumber berbeda.

**Sumber 2: BPS WebAPI** (`tools/bps_fetch.py`, `tools/bps_fetch_prov.py`, lalu `tools/bps_to_csv.py`):
TPT kab/kota (var 2824), TPT dan angkatan kerja provinsi (var 543, 2394), penganggur dan TPT menurut pendidikan
(var 674, 1179), konteks provinsi (IPM, pekerja informal), serta tabel angkatan kerja kab/kota dari 38 domain BPS provinsi.
""")

code(r"""
raw = pd.read_csv(RAW / "karirhub_latest.csv", dtype=str, keep_default_na=False)
print(f"Lowongan mentah: {raw.shape[0]:,} baris, {raw.shape[1]} kolom")
raw[["vacancy_id", "title", "employer_name", "min_education", "region_name", "job_function", "platform", "published_at", "quota"]].head()
""")

code(r"""
wil = pd.read_csv(REF / "wilayah.csv", dtype=str)
kab_bps = pd.read_csv(BPS / "bps_tpt_kabkota.csv", dtype={"kabkota_code": str})
prov_bps = pd.read_csv(BPS / "bps_tpt_provinsi.csv")
nas_pend = pd.read_csv(BPS / "bps_nasional_pendidikan.csv")
tren = pd.read_csv(BPS / "bps_tpt_nasional.csv")
print(f"Referensi wilayah: {len(wil)} kab/kota, {wil.prov_name.nunique()} provinsi")
print(f"TPT kab/kota BPS: {kab_bps.tahun.unique().tolist()} | baris {len(kab_bps)}")
print((BPS / "catatan_bps.md").read_text(encoding="utf-8"))
nas_pend
""")

# =====================================================================
md(r"""
### 2.2 Assessing data

Pemeriksaan dilakukan sebelum membersihkan apa pun: kelengkapan, duplikat, validitas tanggal, sumber yang harus dikecualikan,
label kategori, outlier, kecocokan lokasi dengan referensi BPS, serta konsistensi data BPS.
""")

code(r"""
kolom = ["title", "published_at", "min_education", "region_name", "kabkota_name", "job_function", "industry",
         "qualification", "skills", "min_year_experience", "salary_min", "gender"]
kosong = pd.DataFrame({"kosong": [(raw[c].str.strip().isin(["", "0"]) if c == "salary_min" else raw[c].str.strip().eq("")).sum() for c in kolom]}, index=kolom)
kosong["persen"] = 100 * kosong.kosong / len(raw)
kosong.sort_values("persen", ascending=False)
""")

code(r"""
tgl = pd.to_datetime(raw.published_at.where(raw.published_at != "", raw.id_date).str[:10], errors="coerce")
kalibrr = raw.is_kalibrr.str.lower().isin(["true", "1", "t"])
q = pd.to_numeric(raw.quota, errors="coerce").fillna(1)
q_batas = max(q.quantile(0.75) + 3 * (q.quantile(0.75) - q.quantile(0.25)), 50)
temuan = pd.DataFrame([
    ("Duplikat vacancy_id", int(raw.duplicated("vacancy_id").sum())),
    ("Tanggal tayang tidak terbaca", int(tgl.isna().sum())),
    (f"Di luar periode {MULAI} s.d. {AKHIR}", int(((tgl < MULAI) | (tgl > AKHIR)).sum())),
    ("Sumber Kalibrr (wajib dibuang)", int(kalibrr.sum())),
    ("Lokasi tingkat nasional (tanpa kab/kota)", int((raw.region_type.ne("city") | raw.kabkota_name.eq("")).sum())),
    ("Pendidikan tidak dicantumkan", int(raw.min_education.str.strip().eq("").sum())),
    (f"Kuota ekstrem (> {q_batas:.0f}, aturan 3×IQR)", int((q > q_batas).sum())),
    ("Gaji tidak ditampilkan / 0", int((pd.to_numeric(raw.salary_min, errors="coerce").fillna(0) <= 0).sum())),
], columns=["temuan", "baris"])
temuan["persen"] = 100 * temuan.baris / len(raw)
temuan
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
raw.platform.replace("", "(kosong)").value_counts().plot.barh(ax=axes[0], color=[C["terakota"] if "Kalibrr" in i else C["navy"] for i in raw.platform.replace("", "(kosong)").value_counts().index])
judul(axes[0], "Platform asal lowongan", "terakota = Kalibrr, dibuang"); axes[0].invert_yaxis()
raw.min_education.replace("", "(kosong)").value_counts().plot.barh(ax=axes[1], color=C["teal"])
judul(axes[1], "Label pendidikan minimal (mentah)"); axes[1].invert_yaxis()
axes[2].hist(np.log10(q.clip(lower=1)), bins=30, color=C["oker"])
axes[2].axvline(np.log10(q_batas), color=C["terakota"], ls="--"); judul(axes[2], "Sebaran kuota (log10)", f"garis = batas outlier {q_batas:.0f}")
plt.tight_layout(); plt.show()
""")

code(r"""
# Kecocokan nama kab/kota lowongan dengan referensi BPS (termasuk nama lain, misal "Banyuasin" = "Banyu Asin")
def norm(s):
    s = re.sub(r"\badm(\.|inistrasi)?", "", (s or "").lower())
    s = re.sub(r"\bkabupaten\b|\bkab\b\.?", "", s).replace("kep.", "kepulauan")
    return re.sub(r"[^a-z0-9]", "", s)

ref = set(wil.kabkota_name.map(norm)) | {norm(a) for a in wil.alias.dropna().str.split("|").explode() if a}
lok = raw[raw.kabkota_name != ""].kabkota_name
cocok = lok.map(norm).isin(ref)
print(f"Lowongan dengan kab/kota: {len(lok):,}; cocok dengan nama referensi: {cocok.sum():,}; tidak cocok: {(~cocok).sum()} "
      f"{sorted(set(lok[~cocok]))} (dicocokkan lewat kode wilayah di data warehouse)")
""")

code(r"""
# Konsistensi data BPS
k25 = kab_bps[kab_bps.tahun == kab_bps.tahun.max()]
print("Kab/kota tahun analisis:", k25.tahun.iloc[0], "|", len(k25), "kab/kota")
print("Penganggur > angkatan kerja:", int((k25.penganggur > k25.angkatan_kerja).sum()))
print("Sumber angkatan kerja kab/kota:", k25.ak_sumber.value_counts().to_dict())
print(f"Total penganggur per jenjang (nasional): {nas_pend.penganggur.sum():,.0f}  | BPS Agustus 2025: 7.46 juta")
print(f"Total AK kab/kota: {k25.angkatan_kerja.sum():,.0f}  | total AK provinsi Agustus 2025: "
      f"{prov_bps.query('tahun == 2025 and periode == \"Agustus\"').angkatan_kerja.sum():,.0f}")
""")

md(r"""
**Ringkasan assessing dan tindakan**

| Masalah | Tindakan |
|---|---|
| Lowongan dari Kalibrr | dibuang (syarat sumber berbeda) |
| Duplikat, tanggal rusak, di luar periode, judul kosong | dibuang bila ada (hasil cek: nol) |
| Pendidikan tidak dicantumkan | label "Tidak disebut", lalu diisi model M1 bila yakin (≥ 0,6) |
| Kuota ekstrem (rekrutmen massal) | dibatasi di nilai ambang agar tidak mendominasi agregat, ditandai `kuota_ekstrem` |
| Lokasi nasional tanpa kab/kota | dipertahankan untuk analisis nasional, tidak dipakai di analisis wilayah |
| Variasi penulisan keterampilan dan label pendidikan | dibakukan (kamus sinonim, 6 jenjang baku) |
| Angkatan kerja kab/kota tidak lengkap di BPS | sebagian dari tabel BPS provinsi, sisanya estimasi berbobot penduduk 2025 (kolom `ak_sumber`) |
| Penganggur per jenjang per provinsi tidak dirilis | dipakai angka nasional; estimasi provinsi diberi label |
""")

# =====================================================================
md(r"""
### 2.3 Cleaning data

Aturan sama persis dengan `analysis/assess_clean.py` (versi pipeline). Di akhir, jumlah baris dicocokkan dengan hasil pipeline.
""")

code(r"""
JENJANG = {"tidak sekolah": "<=SD", "sd": "<=SD", "sd atau sederajat": "<=SD", "<=sd": "<=SD", "tidak tamat sd/tidak sekolah": "<=SD",
           "smp": "SMP", "smp atau sederajat": "SMP", "sma": "SMA", "sma atau sederajat": "SMA", "smk": "SMK",
           "diploma": "Diploma", "d1": "Diploma", "d2": "Diploma", "d3": "Diploma", "sarjana": "Universitas", "d4": "Universitas",
           "s1": "Universitas", "magister": "Universitas", "s2": "Universitas", "doktor": "Universitas", "doktoral": "Universitas",
           "s3": "Universitas", "profesi": "Universitas", "universitas": "Universitas"}
SINONIM = {"ms excel": "Microsoft Excel", "excel": "Microsoft Excel", "ms word": "Microsoft Word", "komunikasi": "Kemampuan Berkomunikasi",
           "kemampuan komunikasi": "Kemampuan Berkomunikasi", "communication": "Kemampuan Berkomunikasi", "sim c": "SIM C", "sim a": "SIM A",
           "english": "Bahasa Inggris", "bahasa inggris": "Bahasa Inggris"}

langkah = []
def catat(nama, sebelum, sesudah):
    langkah.append({"langkah": nama, "sebelum": sebelum, "sesudah": sesudah, "terbuang": sebelum - sesudah})

d = raw.assign(_tgl=tgl)
b = len(d); d = d.drop_duplicates("vacancy_id", keep="last"); catat("Hapus duplikat vacancy_id", b, len(d))
b = len(d); d = d[~d.is_kalibrr.str.lower().isin(["true", "1", "t"])]; catat("Buang sumber Kalibrr", b, len(d))
b = len(d); d = d[d._tgl.notna()]; catat("Buang tanggal tidak terbaca", b, len(d))
b = len(d); d = d[(d._tgl >= MULAI) & (d._tgl <= AKHIR)]; catat(f"Batasi periode {MULAI} s.d. {AKHIR}", b, len(d))
b = len(d); d = d[d.title.str.strip() != ""]; catat("Buang judul kosong", b, len(d))

d["title"] = d.title.str.strip().str.replace(r"\s+", " ", regex=True)
d["qualification"] = d.qualification.str.replace(r"[ \t]+", " ", regex=True).str.strip()
d["jenjang_baku"] = d.min_education.str.strip().str.lower().map(JENJANG).fillna("Tidak disebut")
qq = pd.to_numeric(d.quota, errors="coerce").fillna(1).clip(lower=1)
d["kuota_ekstrem"] = qq > q_batas
d["kuota"] = qq.clip(upper=q_batas).astype(int)

def baku_skill(s):
    out = []
    for x in s.split("|"):
        x = re.sub(r"\s+", " ", x).strip()
        if x:
            x = SINONIM.get(x.lower(), x).title()   # sama dengan initcap() di data warehouse
            if x not in out:
                out.append(x)
    return out
d["skill_list"] = d.skills.map(baku_skill)
d = d.drop(columns="_tgl").assign(tanggal=tgl.loc[d.index])

langkah = pd.DataFrame(langkah)
langkah
""")

code(r"""
pipe_path = ROOT / "data" / "clean" / "ringkasan_pembersihan.csv"
if pipe_path.exists():
    pipe = pd.read_csv(pipe_path)
    print("Hasil pipeline:", int(pipe.sesudah.iloc[-1]), "| hasil notebook:", len(d), "| sama:", int(pipe.sesudah.iloc[-1]) == len(d))
print(f"Data bersih: {len(d):,} lowongan ({len(d) / len(raw):.1%} dari data mentah)")
""")

code(r"""
# Kolom turunan untuk analisis
kb = pd.read_csv(REF / "kelompok_bidang.csv")
d["kelompok_bidang"] = d.job_function.str.strip().map(dict(zip(kb.bidang_kerja, kb.kelompok_bidang))).fillna("Jasa dan lainnya")
d["kelompok_pend"] = d.jenjang_baku.map({"<=SD": "Dasar", "SMP": "Dasar", "SMA": "Menengah", "SMK": "Menengah",
                                         "Diploma": "Tinggi", "Universitas": "Tinggi"}).fillna("Tidak disebut")
d["bulan"] = d.tanggal.dt.to_period("M").astype(str)
d["minggu"] = d.tanggal.dt.to_period("W-SUN").dt.start_time
d["gaji_min"] = pd.to_numeric(d.salary_min, errors="coerce").where(lambda s: s > 0)
d["pengalaman"] = pd.to_numeric(d.min_year_experience, errors="coerce")
nm2prov = {norm(n): p for n, p in zip(wil.kabkota_name, wil.prov_name)} | {norm(a): p for a, p in wil[["alias", "prov_name"]].dropna().assign(alias=lambda x: x.alias.str.split("|")).explode("alias").values if a}
d["provinsi"] = d.kabkota_name.map(lambda s: nm2prov.get(norm(s)) if s else None)
d[["title", "jenjang_baku", "kelompok_bidang", "provinsi", "kuota", "tanggal"]].head()
""")

# =====================================================================
md(r"""
## 3. Exploratory data analysis

Pertanyaan eksplorasi: kapan lowongan tayang, jenjang apa yang diminta, di mana, untuk bidang apa, dengan syarat apa,
dan bagaimana dibandingkan dengan pasokan penganggur dari BPS.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 3.8), gridspec_kw={"width_ratios": [2, 1]})
mg = d.groupby("minggu").size()
axes[0].plot(mg.index, mg.values, color=C["navy"], lw=2, marker="o", ms=3)
judul(axes[0], "Lowongan per minggu", "tanggal tayang, Oktober s.d. Desember 2026")
bl = d.groupby("bulan").agg(lowongan=("vacancy_id", "size"), kuota=("kuota", "sum"))
bl.plot.bar(ax=axes[1], color=[C["navy"], C["oker"]], rot=0); judul(axes[1], "Per bulan: lowongan dan kuota")
plt.tight_layout(); plt.show()
bl
""")

md(r"""
Desember mendominasi. Portal kemungkinan tidak lagi menampilkan lowongan yang sudah kedaluwarsa, sehingga Oktober tercatat lebih
sedikit dari kenyataan. Karena itu analisis berikutnya memakai **porsi**, bukan tren bulanan.
""")

code(r"""
jen = d[d.jenjang_baku != "Tidak disebut"].groupby("jenjang_baku").agg(lowongan=("vacancy_id", "size"), kuota=("kuota", "sum")).reindex(JENJANG_URUT)
sd = nas_pend.set_index("pendidikan").reindex(JENJANG_URUT)
banding = pd.DataFrame({"penganggur_BPS": sd.penganggur, "TPT_jenjang": sd.tpt, "kuota_lowongan": jen.kuota, "lowongan_unik": jen.lowongan})
banding["porsi_penganggur"] = 100 * banding.penganggur_BPS / banding.penganggur_BPS.sum()
banding["porsi_lowongan"] = 100 * banding.kuota_lowongan / banding.kuota_lowongan.sum()
banding["selisih_poin"] = banding.porsi_penganggur - banding.porsi_lowongan
banding["penganggur_per_lowongan"] = banding.penganggur_BPS / banding.kuota_lowongan

fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
x = np.arange(len(banding)); w = 0.38
axes[0].bar(x - w / 2, banding.porsi_penganggur, w, color=C["terakota"], label="porsi penganggur (BPS)")
axes[0].bar(x + w / 2, banding.porsi_lowongan, w, color=C["navy"], label="porsi kuota lowongan (Karirhub)")
axes[0].set_xticks(x, [LABEL[j] for j in banding.index]); axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2); judul(axes[0], "Pasokan vs permintaan per jenjang")
axes[1].barh([LABEL[j] for j in banding.index], banding.selisih_poin, color=[C["terakota"] if v > 0 else C["navy"] for v in banding.selisih_poin])
axes[1].axvline(0, color=C["ink"], lw=0.8); axes[1].invert_yaxis()
judul(axes[1], "Selisih poin (porsi penganggur − porsi lowongan)", "positif = lulusan berlebih")
plt.tight_layout(); plt.show()
banding.round(2)
""")

code(r"""
pv = prov_bps.query("tahun == 2025 and periode == 'Agustus'").set_index("prov_name")
lp = d.dropna(subset=["provinsi"]).groupby("provinsi").agg(lowongan_unik=("vacancy_id", "size"), kuota=("kuota", "sum"))
pv = pv.join(lp).fillna({"lowongan_unik": 0, "kuota": 0})
pv["penganggur_per_lowongan"] = pv.penganggur / pv.kuota.replace(0, np.nan)
pv["porsi_lowongan"] = 100 * pv.kuota / pv.kuota.sum()
pv["porsi_penganggur"] = 100 * pv.penganggur / pv.penganggur.sum()

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
t = pv.sort_values("lowongan_unik", ascending=False).head(12)
axes[0].barh(t.index, t.lowongan_unik, color=[C["terakota"] if p == "Bali" else C["navy"] for p in t.index]); axes[0].invert_yaxis()
judul(axes[0], "12 provinsi dengan lowongan terbanyak")
axes[1].scatter(pv.porsi_penganggur, pv.porsi_lowongan, s=40, color=C["teal"])
for p, r in pv.iterrows():
    if r.porsi_lowongan > 4 or r.porsi_penganggur > 6:
        axes[1].annotate(p, (r.porsi_penganggur, r.porsi_lowongan), fontsize=8, xytext=(4, 2), textcoords="offset points")
lim = max(pv.porsi_penganggur.max(), pv.porsi_lowongan.max()) * 1.05
axes[1].plot([0, lim], [0, lim], ls="--", color=C["muted"]); axes[1].set_xlabel("porsi penganggur nasional (%)"); axes[1].set_ylabel("porsi kuota lowongan (%)")
judul(axes[1], "Provinsi: porsi penganggur vs porsi lowongan", "di atas garis = lowongan lebih banyak dari porsi penganggurnya")
plt.tight_layout(); plt.show()
pv[["angkatan_kerja", "penganggur", "tpt", "lowongan_unik", "kuota", "penganggur_per_lowongan"]].sort_values("penganggur_per_lowongan", ascending=False).head(8)
""")

code(r"""
fit = pd.read_csv(EXPORT / "v_fitur_kabkota.csv", dtype={"kabkota_code": str})   # hasil mart data warehouse
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
axes[0].hist(fit.tpt, bins=35, color=C["navy"]); axes[0].axvline(4.85, color=C["terakota"], ls="--")
judul(axes[0], "Sebaran TPT 514 kab/kota (Agustus 2025)", "garis = TPT nasional 4,85%")
for jenis, col in (("Kabupaten", C["teal"]), ("Kota", C["terakota"])):
    g = fit[fit.jenis == jenis]
    axes[1].scatter(g.lowongan_per_100rb_ak + 0.1, g.tpt, s=14, alpha=0.7, color=col, label=jenis)
axes[1].set_xscale("log"); axes[1].legend(frameon=False); axes[1].set_xlabel("lowongan per 100 ribu angkatan kerja (log)"); axes[1].set_ylabel("TPT (%)")
judul(axes[1], "Kepadatan lowongan vs TPT kab/kota")
plt.tight_layout(); plt.show()
print("Korelasi Spearman kepadatan lowongan vs TPT:", round(fit[["lowongan_per_100rb_ak", "tpt"]].corr("spearman").iloc[0, 1], 3))
print("Rata-rata TPT kota vs kabupaten:", fit.groupby("jenis").tpt.mean().round(2).to_dict())
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1.3]})
kbc = d.kelompok_bidang.value_counts()
axes[0].barh(kbc.index, kbc.values, color=C["navy"]); axes[0].invert_yaxis(); judul(axes[0], "Lowongan per kelompok bidang")
ct = pd.crosstab(d.kelompok_bidang, d.kelompok_pend, normalize="index").reindex(kbc.index)[["Dasar", "Menengah", "Tinggi", "Tidak disebut"]] * 100
ct.plot.barh(stacked=True, ax=axes[1], color=[C["oker"], C["teal"], C["navy"], C["line"]], width=0.8)
axes[1].invert_yaxis(); axes[1].set_yticklabels([]); axes[1].set_ylabel(""); axes[1].legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.2))
judul(axes[1], "Komposisi jenjang tiap kelompok bidang (%)")
plt.tight_layout(); plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
g = d.dropna(subset=["gaji_min"]).query("jenjang_baku != 'Tidak disebut'")
gm = g.groupby("jenjang_baku").gaji_min.agg(["median", "size"]).reindex(JENJANG_URUT)
axes[0].bar([LABEL[j] for j in gm.index], gm["median"] / 1e6, color=C["teal"])
judul(axes[0], "Median gaji minimum (juta Rp)", f"hanya lowongan yang menampilkan gaji ({len(g) / len(d):.0%})")
pe = d.dropna(subset=["pengalaman"]).query("jenjang_baku != 'Tidak disebut'").groupby("jenjang_baku").pengalaman.mean().reindex(JENJANG_URUT)
axes[1].bar([LABEL[j] for j in pe.index], pe.values, color=C["oker"]); judul(axes[1], "Rata-rata pengalaman minimum (tahun)")
pl = d.platform.replace("", "(kosong)").value_counts(normalize=True) * 100
axes[2].barh(pl.index, pl.values, color=C["navy"]); axes[2].invert_yaxis(); judul(axes[2], "Platform sumber setelah cleaning (%)")
plt.tight_layout(); plt.show()
gm
""")

code(r"""
ada_skill = d.skill_list.map(len) > 0
print(f"Lowongan yang mencantumkan keterampilan: {ada_skill.mean():.1%}")
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
for ax, grp, col in ((axes[0], "Menengah", C["teal"]), (axes[1], "Tinggi", C["navy"])):
    top = d[d.kelompok_pend == grp].skill_list.explode().dropna().value_counts().head(10)
    ax.barh(top.index, top.values, color=col); ax.invert_yaxis(); judul(ax, f"10 keterampilan teratas: pendidikan {grp.lower()}")
plt.tight_layout(); plt.show()
""")

md(r"""
**Catatan EDA**

* Porsi jenjang penganggur (BPS) dan porsi jenjang lowongan (Karirhub) berbeda jauh di dua ujung: lulusan ≤ SD dan SMP
  tidak tertampung, sedangkan lowongan diploma dan sarjana melebihi porsi penganggurnya. SMA dan SMK relatif seimbang.
* Lowongan sangat terpusat di beberapa provinsi. Bali menonjol (lowongan jauh di atas porsi penganggurnya): ini lebih
  mencerminkan pengguna portal daripada pasar kerja Bali seutuhnya, sehingga dicatat sebagai **bias sumber data**.
* Kota punya TPT rata-rata lebih tinggi daripada kabupaten meski lowongannya lebih rapat: pencari kerja ikut berkumpul di kota.
* Gaji hanya tampil di sekitar 28% lowongan dan keterampilan di sekitar 59%; keduanya dipakai sebagai analisis pelengkap.
  Median gaji lowongan ≤ SD terlihat tinggi karena sampelnya kecil dan dipengaruhi lowongan teknisi dari pemberi kerja asing
  di platform BossAi, bukan gambaran umum upah lulusan SD.
* Kab/kota tanpa lowongan sama sekali digambar di sumbu kiri (nilai 0,1 pada skala log).
""")

# =====================================================================
md(r"""
## 4. Explanatory analysis: BQ1 dan BQ2

Jawaban di bawah memakai jenjang yang dicantumkan portal. Notebook modeling menghitung ulang BQ1 setelah lowongan
tanpa jenjang diisi model M1 (angkanya bergeser sedikit, kesimpulannya sama).
""")

code(r"""
b = banding
lebih, kurang = b.selisih_poin.idxmax(), b.selisih_poin.idxmin()
P = lambda v, n=1: id_angka(v, n)
print(f"BQ1. Lulusan {LABEL[lebih]} menyumbang {P(b.loc[lebih, 'porsi_penganggur'])}% penganggur tetapi hanya {P(b.loc[lebih, 'porsi_lowongan'])}% kuota lowongan "
      f"({P(b.loc[lebih, 'penganggur_per_lowongan'], 0)} penganggur per lowongan). Lowongan untuk lulusan {LABEL[kurang]} mencapai "
      f"{P(b.loc[kurang, 'porsi_lowongan'])}% padahal porsi penganggurnya {P(b.loc[kurang, 'porsi_penganggur'])}%.")
cukup = pv[pv.lowongan_unik >= 100]
tinggi, rendah = cukup.penganggur_per_lowongan.idxmax(), cukup.penganggur_per_lowongan.idxmin()
print(f"BQ2. Di antara {len(cukup)} provinsi dengan minimal 100 lowongan, tekanan terbesar ada di {tinggi} "
      f"({P(cukup.loc[tinggi, 'penganggur_per_lowongan'], 0)} penganggur per lowongan, TPT {P(cukup.loc[tinggi, 'tpt'], 2)}%), terendah di {rendah} "
      f"({P(cukup.loc[rendah, 'penganggur_per_lowongan'], 0)}).")
top_kab = fit[fit.lowongan_unik >= 50].sort_values("penganggur_per_lowongan", ascending=False).head(5)
print("     Kab/kota (≥ 50 lowongan) dengan penganggur per lowongan tertinggi:",
      "; ".join(f"{r.kabkota_name} ({P(r.penganggur_per_lowongan, 0)})" for r in top_kab.itertuples()))

fig, axes = plt.subplots(1, 2, figsize=(15, 4.3))
bb = b.sort_values("penganggur_per_lowongan")
axes[0].barh([LABEL[j] for j in bb.index], bb.penganggur_per_lowongan, color=[C["terakota"] if j == lebih else C["navy"] for j in bb.index])
judul(axes[0], "BQ1: penganggur per satu kuota lowongan", "makin panjang = makin sulit tertampung")
cc = cukup.sort_values("penganggur_per_lowongan", ascending=False).head(10)
axes[1].barh(cc.index, cc.penganggur_per_lowongan, color=C["navy"]); axes[1].invert_yaxis()
judul(axes[1], "BQ2: 10 provinsi dengan tekanan tertinggi", "provinsi dengan minimal 100 lowongan")
plt.tight_layout(); plt.show()
""")

md(r"""
### Simpan data bersih untuk tahap modeling

Data hasil cleaning disimpan ke `data/clean/lowongan_bersih_notebook.csv` dan dipakai oleh
`02_modeling.ipynb`. (Pipeline produksi memakai `data/clean/karirhub_clean.csv` dengan aturan yang sama.)
""")

code(r"""
simpan = d[["vacancy_id", "title", "qualification", "job_function", "jenjang_baku", "kelompok_pend", "kelompok_bidang",
            "provinsi", "kabkota_name", "kuota", "tanggal"]].assign(skills=d.skill_list.map("|".join))
simpan.to_csv(ROOT / "data" / "clean" / "lowongan_bersih_notebook.csv", index=False)
print(f"Tersimpan: {len(simpan):,} lowongan, {simpan.shape[1]} kolom")
""")

md(r"""
**Ringkasan tahap ini:** data mentah 20.514 lowongan diperiksa dan dibersihkan menjadi 18.838 lowongan siap analisis.
EDA menunjukkan ketidaksesuaian terbesar di jenjang ≤ SD/SMP (berlebih) dan diploma/sarjana (kekurangan pelamar),
serta tekanan wilayah terbesar di Jawa Barat. Pertanyaan BQ3 s.d. BQ5 dijawab di **`02_modeling.ipynb`**.
""")

# ===================== NOTEBOOK 02 =====================
pakai("02_modeling")
md(r"""
# 02. Modeling Data Mining: M1 s.d. M4

**Final Project Celerates CAMP Batch 5, Data Analyst & Business Intelligence**
Nama: Patrich Moratti Manurung · Topik E1: Pengangguran di Indonesia menurut pendidikan

Lanjutan dari `01_wrangling_eda.ipynb`. Masukan notebook ini:

* `data/clean/lowongan_bersih_notebook.csv`: lowongan hasil cleaning (notebook 01)
* `data/export/v_fitur_kabkota.csv`: fitur kab/kota dari mart data warehouse (`mart.v_fitur_kabkota`), gabungan lowongan dan data BPS
* `data/bps/bps_nasional_pendidikan.csv`: penganggur per jenjang (BPS)

| Kode | Pertanyaan bisnis | Model |
|---|---|---|
| BQ1 | Jenjang mana yang paling tidak tertampung lowongan? (dihitung ulang setelah isian M1) | M1 klasifikasi teks |
| BQ3 | Tipe wilayah apa yang terbentuk dari kepadatan lowongan, TPT, dan status kota? | M2 K-Means |
| BQ4 | Faktor apa yang membedakan kab/kota dengan TPT di atas nasional? | M3 regresi logistik |
| BQ5 | Keterampilan apa yang diminta bersamaan per kelompok pendidikan? | M4 FP-Growth |
""")

code(r"""
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, f1_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if (Path.cwd().parent / "reference").exists() else Path.cwd()
RAW, BPS, REF, EXPORT = ROOT / "data" / "raw", ROOT / "data" / "bps", ROOT / "reference", ROOT / "data" / "export"
SEED, MULAI, AKHIR = 42, "2026-10-01", "2026-12-31"

# Palet desain 1a (Terakota & Navy), sama dengan dashboard
C = dict(ink="#1E2832", terakota="#B04A2E", navy="#1F3B5C", teal="#2B7A78", oker="#C9952B", muted="#5A6470", line="#DCD3C4", bg="#F8F3EA")
plt.rcParams.update({"figure.facecolor": C["bg"], "axes.facecolor": C["bg"], "axes.edgecolor": C["line"], "axes.labelcolor": C["ink"],
                     "text.color": C["ink"], "xtick.color": C["muted"], "ytick.color": C["muted"], "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": C["line"], "grid.linewidth": 0.6,
                     "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12, "figure.dpi": 110})
pd.set_option("display.max_columns", 40, "display.width", 200, "display.float_format", lambda v: f"{v:,.2f}")
JENJANG_URUT = ["<=SD", "SMP", "SMA", "SMK", "Diploma", "Universitas"]
LABEL = {"<=SD": "≤ SD", "SMP": "SMP", "SMA": "SMA", "SMK": "SMK", "Diploma": "Diploma", "Universitas": "Universitas"}


def judul(ax, t, sub=None):
    ax.set_title(t, loc="left", pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=C["muted"], fontsize=9)


def id_angka(x, d=0):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


ROOT.name
""")


md(r"""
## 1. Memuat data
""")

code(r"""
d = pd.read_csv(ROOT / "data" / "clean" / "lowongan_bersih_notebook.csv", dtype={"skills": str}, keep_default_na=False,
                parse_dates=["tanggal"])
d["kuota"] = d.kuota.astype(int)
d["skill_list"] = d.skills.map(lambda s: [x for x in s.split("|") if x])
fit = pd.read_csv(EXPORT / "v_fitur_kabkota.csv", dtype={"kabkota_code": str})
nas_pend = pd.read_csv(BPS / "bps_nasional_pendidikan.csv")
sd = nas_pend.set_index("pendidikan").reindex(JENJANG_URUT)
print(f"Lowongan bersih: {len(d):,} | kab/kota: {len(fit)} | jenjang BPS: {len(sd)}")
d[["title", "jenjang_baku", "job_function", "kuota"]].head(3)
""")

md(r"""
## 2. Kriteria model

Kriteria lulus ditetapkan sebelum melihat hasil uji:

| Model | Teknik | Metrik | Target |
|---|---|---|---|
| M1 | Klasifikasi teks (TF-IDF kata + karakter, regresi logistik) | macro-F1 data uji | ≥ 0,75 |
| M2 | Clustering K-Means kab/kota | silhouette | ≥ 0,35 |
| M3 | Klasifikasi kab/kota TPT > nasional (regresi logistik, 5-fold) | ROC-AUC out-of-fold | ≥ 0,75 |
| M4 | Asosiasi keterampilan (FP-Growth) | lift aturan | ≥ 1,5 |
""")

md(r"""
## 3. M1: klasifikasi jenjang dari teks lowongan

Masukan: judul + kualifikasi. Label: jenjang yang dicantumkan portal (≤ SD dan SMP digabung karena datanya sedikit).
Data uji dipisah **sebelum** TF-IDF dibentuk (di dalam `Pipeline`) agar tidak bocor.
""")

code(r"""
GROUP = {"<=SD": "SD/SMP", "SMP": "SD/SMP", "SMA": "SMA", "SMK": "SMK", "Diploma": "Diploma", "Universitas": "Universitas"}
d["teks"] = d.title + " . " + d.qualification
lab = d[d.jenjang_baku != "Tidak disebut"]
xtr, xte, ytr, yte = train_test_split(lab.teks, lab.jenjang_baku.map(GROUP), test_size=0.2, stratify=lab.jenjang_baku.map(GROUP), random_state=SEED)
m1 = Pipeline([
    ("tfidf", FeatureUnion([("kata", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                            ("karakter", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True))])),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)),
])
m1.fit(xtr, ytr)
pred = m1.predict(xte)
f1_m1 = f1_score(yte, pred, average="macro")
base_m1 = f1_score(yte, [ytr.mode()[0]] * len(yte), average="macro")
print(f"Latih {len(xtr):,} | uji {len(xte):,} | macro-F1 {f1_m1:.3f} (baseline kelas terbanyak {base_m1:.3f})")
print(classification_report(yte, pred, digits=3))
""")

code(r"""
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ConfusionMatrixDisplay.from_predictions(yte, pred, normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
judul(ax, "Confusion matrix M1 (dinormalisasi per kelas aktual)"); ax.grid(False)
plt.tight_layout(); plt.show()
""")

code(r"""
# Mengisi lowongan tanpa jenjang bila model cukup yakin (peluang >= 0,6); model dilatih ulang pada seluruh data berlabel
m1.fit(lab.teks, lab.jenjang_baku.map(GROUP))
unk = d.jenjang_baku == "Tidak disebut"
proba = m1.predict_proba(d.loc[unk, "teks"])
balik = {"SD/SMP": "SMP", "SMA": "SMA", "SMK": "SMK", "Diploma": "Diploma", "Universitas": "Universitas"}
isi = pd.Series(np.where(proba.max(1) >= 0.6, [balik[c] for c in m1.classes_[proba.argmax(1)]], "Tidak disebut"), index=d.index[unk])
d["jenjang_final"] = d.jenjang_baku
d.loc[isi.index, "jenjang_final"] = isi
print(f"Lowongan tanpa jenjang: {unk.sum()} | diisi model: {(isi != 'Tidak disebut').sum()}")
d["kelompok_final"] = d.jenjang_final.map({"<=SD": "Dasar", "SMP": "Dasar", "SMA": "Menengah", "SMK": "Menengah", "Diploma": "Tinggi", "Universitas": "Tinggi"})
""")

md(r"""
## 4. M2: tipe kab/kota (K-Means)

Fitur diambil dari mart data warehouse (`mart.v_fitur_kabkota`): lowongan per 100 ribu angkatan kerja (log), TPT,
status kota, dan konteks provinsi (pekerja informal, IPM). Beberapa set fitur dan k = 3, 4, 5 dibandingkan.
**Aturan pilih:** silhouette tertinggi di antara solusi yang tiap klasternya berisi minimal 5% kab/kota,
agar klaster dapat ditafsirkan (bukan klaster kecil yang hanya berisi satu provinsi).
""")

code(r"""
KANDIDAT = {"kepadatan lowongan, TPT, status kota": ["lowongan_per_100rb_ak", "tpt", "is_kota"],
            "kepadatan lowongan, TPT": ["lowongan_per_100rb_ak", "tpt"],
            "kepadatan lowongan, TPT, status kota, informal, IPM": ["lowongan_per_100rb_ak", "tpt", "is_kota", "pct_informal", "ipm"]}
f2 = fit.dropna(subset=["tpt", "lowongan_per_100rb_ak"]).reset_index(drop=True)
hasil = []
for nama, fs in KANDIDAT.items():
    X = f2[fs].astype(float).fillna(f2[fs].astype(float).median())
    X["lowongan_per_100rb_ak"] = np.log1p(X["lowongan_per_100rb_ak"])
    Z = StandardScaler().fit_transform(X)
    for k in (3, 4, 5):
        lb = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(Z)
        hasil.append({"fitur": nama, "k": k, "silhouette": silhouette_score(Z, lb), "klaster_terkecil": np.bincount(lb).min(), "label": lb})
hasil = pd.DataFrame(hasil)
hasil["layak"] = hasil.klaster_terkecil >= int(0.05 * len(f2))
terpilih = hasil[hasil.layak].sort_values("silhouette", ascending=False).iloc[0]
f2["klaster_k"] = terpilih.label
print(f"Terpilih: {terpilih.fitur}, k={terpilih.k}, silhouette {terpilih.silhouette:.3f}")
hasil.drop(columns="label").sort_values("silhouette", ascending=False)
""")

code(r"""
prof = f2.groupby("klaster_k").agg(n=("kabkota_code", "size"), tpt=("tpt", "mean"), lowongan_100rb=("lowongan_per_100rb_ak", "median"),
                                   pct_kota=("is_kota", "mean"), contoh=("kabkota_name", lambda s: ", ".join(s.head(3))))
prof["pct_kota"] *= 100
med_low, med_tpt = f2.lowongan_per_100rb_ak.median(), f2.tpt.median()
def nama_klaster(r):
    jenis = "Kota" if r.pct_kota >= 60 else ("Kabupaten" if r.pct_kota <= 40 else "Campuran")
    low = "lowongan rapat" if r.lowongan_100rb >= med_low * 1.3 else ("lowongan jarang" if r.lowongan_100rb <= med_low * 0.7 else "lowongan sedang")
    tp = "TPT tinggi" if r.tpt >= med_tpt + 0.5 else ("TPT rendah" if r.tpt <= med_tpt - 0.5 else "TPT sedang")
    return f"{jenis}, {low}, {tp}"
prof["nama"] = [nama_klaster(r) for r in prof.itertuples()]
f2["tipe"] = f2.klaster_k.map(prof.nama)

warna = [C["terakota"], C["oker"], C["teal"], C["navy"], C["muted"]]
fig, ax = plt.subplots(figsize=(10, 5))
for i, (kk, g) in enumerate(f2.groupby("klaster_k")):
    ax.scatter(g.lowongan_per_100rb_ak + 0.1, g.tpt, s=16, alpha=0.8, color=warna[i % 5], label=f"{prof.nama[kk]} ({len(g)})")
ax.set_xscale("log"); ax.axhline(4.85, ls="--", color=C["muted"]); ax.legend(frameon=False, fontsize=8)
ax.set_xlabel("lowongan per 100 ribu angkatan kerja (log)"); ax.set_ylabel("TPT (%)")
judul(ax, "Tipe kab/kota hasil M2", f"silhouette {terpilih.silhouette:.2f}")
plt.tight_layout(); plt.show()
prof
""")

md(r"""
## 5. M3: kab/kota dengan TPT di atas nasional

Label: TPT kab/kota > 4,85% (TPT nasional Agustus 2025). Fitur **tidak** memuat TPT atau penganggur (agar tidak bocor):
kepadatan lowongan, porsi lowongan SMA/SMK dan diploma/sarjana, status kota, IPM dan pekerja informal provinsi.
Evaluasi memakai prediksi out-of-fold (stratified 5-fold) dan dibandingkan dengan baseline aturan sederhana "kota lebih berisiko".
""")

code(r"""
FITUR_M3 = ["lowongan_per_100rb_ak", "pct_lowongan_menengah", "pct_lowongan_tinggi", "ipm", "pct_informal", "is_kota"]
f3 = fit.dropna(subset=["tpt"]).reset_index(drop=True)
y3 = (f3.tpt > 4.85).astype(int).values
X3 = f3[FITUR_M3].astype(float)
X3 = X3[[c for c in X3 if X3[c].notna().any() and X3[c].nunique() > 1]].fillna(X3.median())
Z3 = (X3 - X3.mean()) / X3.std(ddof=0)
m3 = LogisticRegression(max_iter=2000)
oof = cross_val_predict(m3, Z3, y3, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
auc_m3, auc_base = roc_auc_score(y3, oof), roc_auc_score(y3, X3.is_kota)
m3.fit(Z3, y3)
koef = pd.Series(m3.coef_[0], index=X3.columns).sort_values()
LABEL_M3 = {"lowongan_per_100rb_ak": "kepadatan lowongan", "pct_lowongan_menengah": "porsi lowongan SMA/SMK",
            "pct_lowongan_tinggi": "porsi lowongan diploma/sarjana", "ipm": "IPM provinsi", "pct_informal": "pekerja informal provinsi",
            "is_kota": "status kota"}
print(f"Kab/kota: {len(f3)} | TPT > nasional: {y3.sum()} ({y3.mean():.0%}) | ROC-AUC out-of-fold {auc_m3:.3f} | baseline status kota {auc_base:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for s, lab_, col in ((oof, f"M3 (AUC {auc_m3:.2f})", C["terakota"]), (X3.is_kota, f"baseline status kota (AUC {auc_base:.2f})", C["muted"])):
    fpr, tpr, _ = roc_curve(y3, s); axes[0].plot(fpr, tpr, color=col, lw=2, label=lab_)
axes[0].plot([0, 1], [0, 1], ls=":", color=C["line"]); axes[0].legend(frameon=False); axes[0].set_xlabel("false positive rate"); axes[0].set_ylabel("true positive rate")
judul(axes[0], "Kurva ROC (out-of-fold)")
axes[1].barh([LABEL_M3[k] for k in koef.index], koef.values, color=[C["terakota"] if v > 0 else C["navy"] for v in koef.values]); axes[1].axvline(0, color=C["ink"], lw=0.8)
judul(axes[1], "Koefisien terstandardisasi", "positif = menaikkan peluang TPT di atas nasional")
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. M4: keterampilan yang diminta bersama (FP-Growth)

Transaksi = satu lowongan berisi keterampilan yang diminta dan bidang kerjanya, dipisah untuk pendidikan menengah (SMA/SMK)
dan tinggi (diploma/sarjana). Lowongan yang diunggah berulang (judul dan keterampilan sama) dihitung sekali agar satu
pemberi kerja tidak membentuk aturan. Ambang: support ≥ 2%, confidence ≥ 0,3, lift ≥ 1,5; aturan redundan dibuang.
""")

code(r"""
aturan_all = []
for grp in ("Menengah", "Tinggi"):
    sub = d[(d.kelompok_final == grp) & (d.skill_list.map(len) > 0)].copy()
    sub["items"] = [frozenset(s) | ({f"Bidang: {b}"} if b else set()) for s, b in zip(sub.skill_list, sub.job_function.str.strip())]
    n0 = len(sub)
    sub = sub.assign(j=sub.title.str.lower().str.strip()).drop_duplicates(["j", "items"])
    trans = [sorted(t) for t in sub["items"] if len(t) >= 2]
    te = TransactionEncoder()
    oh = pd.DataFrame(te.fit(trans).transform(trans), columns=te.columns_)
    fi = fpgrowth(oh, min_support=max(0.02, 15 / len(trans)), use_colnames=True, max_len=3)
    r = association_rules(fi, metric="lift", min_threshold=1.5)
    r = r[(r.confidence >= 0.3) & (r.consequents.map(len) == 1)].copy()
    r["n_ante"] = r.antecedents.map(len)
    r = r.sort_values(["n_ante", "confidence"], ascending=[True, False])
    simpan = []
    for row in r.itertuples():
        if not any(k.consequents == row.consequents and k.antecedents < row.antecedents and k.confidence >= row.confidence - 0.02 for k in simpan):
            simpan.append(row)
    simpan = sorted(simpan, key=lambda x: x.lift * x.support, reverse=True)[:15]
    print(f"{grp}: {len(trans)} transaksi unik dari {n0} lowongan berketerampilan, {len(simpan)} aturan dipakai")
    aturan_all += [{"kelompok": grp, "jika": ", ".join(sorted(a.antecedents)), "maka": ", ".join(a.consequents),
                    "support": a.support, "confidence": a.confidence, "lift": a.lift} for a in simpan]
aturan = pd.DataFrame(aturan_all)
aturan.round(3)
""")

code(r"""
ringkas = pd.DataFrame([
    ("M1 klasifikasi jenjang", "macro-F1", f1_m1, 0.75, f"baseline {base_m1:.2f}"),
    ("M2 tipe kab/kota", "silhouette", terpilih.silhouette, 0.35, f"k={terpilih.k}, {terpilih.fitur}"),
    ("M3 risiko TPT tinggi", "ROC-AUC", auc_m3, 0.75, f"baseline {auc_base:.2f}"),
    ("M4 keterampilan", "lift terendah", aturan.lift.min(), 1.5, f"{len(aturan)} aturan"),
], columns=["model", "metrik", "nilai", "target", "catatan"])
ringkas["lulus"] = ringkas.nilai >= ringkas.target
ringkas.round(3)
""")

md(r"""
**Perbandingan dengan pipeline produksi.** `models/train.py` melatih model yang sama langsung dari data warehouse.
Angkanya bisa berbeda tipis dari notebook karena teks M1 diambil dari tabel fakta, dan fitur M3 memakai porsi jenjang
setelah isian M1. Keputusan lulus atau tidak tetap sama.
""")

code(r"""
pipa = EXPORT / "model_ringkasan.csv"
if pipa.exists():
    pr = pd.read_csv(pipa).set_index("model")
    cmp_ = pd.DataFrame({"notebook": ringkas.nilai.values, "pipeline": pr.nilai.reindex(["M1", "M2", "M3", "M4"]).values,
                         "target": ringkas.target.values}, index=["M1", "M2", "M3", "M4"])
    cmp_["keduanya lulus"] = (cmp_.notebook >= cmp_.target) & (cmp_.pipeline >= cmp_.target)
    display(cmp_.round(3))
""")

# =====================================================================
md(r"""
## 7. Explanatory analysis: jawaban BQ1 (final) dan BQ3 s.d. BQ5
""")

code(r"""
# Jawaban memakai jenjang final (portal + isian M1), sama dengan data warehouse dan dashboard
jf = d[d.jenjang_final != "Tidak disebut"].groupby("jenjang_final").kuota.sum().reindex(JENJANG_URUT)
b = pd.DataFrame({"penganggur": sd.penganggur, "kuota": jf})
b["porsi_penganggur"] = 100 * b.penganggur / b.penganggur.sum()
b["porsi_lowongan"] = 100 * b.kuota / b.kuota.sum()
b["selisih_poin"] = b.porsi_penganggur - b.porsi_lowongan
b["penganggur_per_lowongan"] = b.penganggur / b.kuota
NAMA_FITUR = {"lowongan_per_100rb_ak": "kepadatan lowongan", "pct_lowongan_menengah": "porsi lowongan SMA/SMK",
              "pct_lowongan_tinggi": "porsi lowongan diploma/sarjana", "ipm": "IPM provinsi", "pct_informal": "pekerja informal provinsi",
              "is_kota": "status kota"}
P = lambda v, n=1: id_angka(v, n)
lebih, kurang = b.selisih_poin.idxmax(), b.selisih_poin.idxmin()
print(f"BQ1. Lulusan {LABEL[lebih]} menyumbang {P(b.loc[lebih, 'porsi_penganggur'])}% penganggur tetapi hanya {P(b.loc[lebih, 'porsi_lowongan'])}% kuota lowongan "
      f"({P(b.loc[lebih, 'penganggur_per_lowongan'], 0)} penganggur per lowongan). Sebaliknya lowongan untuk lulusan {LABEL[kurang]} mencapai "
      f"{P(b.loc[kurang, 'porsi_lowongan'])}% padahal porsi penganggurnya {P(b.loc[kurang, 'porsi_penganggur'])}% "
      f"({P(b.loc[kurang, 'penganggur_per_lowongan'], 0)} penganggur per lowongan).")
ph = prof.loc[prof.tpt.idxmax()]
pl_ = prof.loc[prof.tpt.idxmin()]
print(f"BQ3. M2 membentuk {len(prof)} tipe. TPT tertinggi: \"{ph.nama}\" ({ph.n} kab/kota, TPT rata-rata {P(ph.tpt, 2)}%); "
      f"terendah: \"{pl_.nama}\" ({pl_.n} kab/kota, {P(pl_.tpt, 2)}%).")
naik = [NAMA_FITUR[k] for k in koef[koef > 0].sort_values(ascending=False).index]; turun = [NAMA_FITUR[k] for k in koef[koef < 0].sort_values().index]
print(f"BQ4. M3 (ROC-AUC {P(auc_m3, 2)}): yang menaikkan peluang TPT di atas nasional, dari terkuat: {', '.join(naik)}; yang menurunkan: {', '.join(turun)}.")
for grp in ("Menengah", "Tinggi"):
    a = aturan[aturan.kelompok == grp].sort_values("confidence", ascending=False).head(3)
    print(f"BQ5. Pendidikan {grp.lower()}: " + "; ".join(f"{r.jika} → {r.maka} (confidence {P(100 * r.confidence, 0)}%, lift {P(r.lift)})" for r in a.itertuples()))
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4))
bb = b.sort_values("penganggur_per_lowongan")
ax.barh([LABEL[j] for j in bb.index], bb.penganggur_per_lowongan, color=[C["terakota"] if j == lebih else C["navy"] for j in bb.index])
judul(ax, "BQ1 (final, setelah isian M1): penganggur per satu kuota lowongan", "makin panjang = makin sulit tertampung")
plt.tight_layout(); plt.show()
""")

# =====================================================================
md(r"""
## 8. Kesimpulan, rekomendasi, dan keterbatasan (keseluruhan proyek)

Angka-angka pada bagian ini ditulis dari hasil sel di atas (jalankan ulang notebook bila data diperbarui).

**Kesimpulan**

1. **Ketidaksesuaian terbesar ada di kedua ujung jenjang.** Lulusan ≤ SD menyumbang 16,1% penganggur tetapi hanya sekitar
   3% kuota lowongan Karirhub (775 penganggur per lowongan), begitu pula SMP. Sebaliknya lowongan untuk lulusan Diploma
   (sekitar 12%) jauh melebihi porsi penganggurnya (2,0%), hanya 26 penganggur per lowongan. SMA dan SMK relatif seimbang. (BQ1)
2. **Tekanan wilayah terbesar ada di Jawa Barat**: 463 penganggur per lowongan dengan TPT 6,77%, disusul Banten dan Lampung.
   Di tingkat kab/kota, Kab. Bandung, Kota Jakarta Timur, dan Kab. Cirebon paling tertekan. Bali paling longgar (8 penganggur
   per lowongan), sebagian karena bias pengguna portal. (BQ2)
3. **M2 membentuk empat tipe kab/kota** (silhouette 0,39): kabupaten dengan TPT tinggi (108 kab/kota, rata-rata 6,0%),
   kota dengan lowongan rapat tetapi TPT juga tinggi (98), kabupaten dengan lowongan rapat dan TPT rendah (174), serta
   kabupaten dengan lowongan jarang dan TPT rendah (134). Lowongan yang rapat tidak otomatis menurunkan TPT di kota. (BQ3)
4. **M3 (ROC-AUC 0,76, di atas baseline 0,67)** menunjukkan status kota adalah faktor terkuat yang menaikkan peluang TPT
   di atas nasional, sedangkan kepadatan lowongan dan porsi pekerja informal menurunkannya: wilayah dengan banyak lowongan
   atau sektor informal yang besar menyerap pencari kerja lebih baik. (BQ4)
5. **M4 menemukan paket keterampilan yang konsisten**: untuk lulusan menengah, rangkaian Microsoft Office (Word, Excel)
   serta manajemen logistik, gudang, dan rantai pasokan; untuk pendidikan tinggi, akuntansi dan perpajakan, content
   marketing dan strategi konten, serta pengajaran. (BQ5)
6. **M1 (macro-F1 0,77)** mampu mengenali jenjang dari teks lowongan dan mengisi 661 dari 1.114 lowongan yang tidak
   mencantumkan jenjang, sehingga analisis pasokan vs permintaan memakai data yang lebih lengkap.

**Rekomendasi**

1. Program pelatihan vokasi dan pemagangan untuk lulusan ≤ SD dan SMP diarahkan ke bidang dengan porsi lowongan
   pendidikan dasar terbesar (lihat komposisi jenjang per kelompok bidang), karena hampir tidak ada lowongan portal yang menyasar mereka.
2. Paket pelatihan keterampilan disusun dari aturan M4 (misalnya rangkaian Microsoft Office, logistik dan gudang,
   akuntansi dan perpajakan) agar langsung tersambung ke lowongan yang ada.
3. Pemerintah daerah di tipe wilayah dengan TPT tinggi (M2) dan peluang risiko tinggi (M3) menjadi prioritas
   pengembangan lapangan kerja; simulator what-if di dashboard dipakai untuk menguji skenario.
4. Karirhub perlu mendorong pemberi kerja mencantumkan jenjang, gaji, dan keterampilan, karena kelengkapan itu
   menentukan kualitas pencocokan.

**Keterbatasan**

* Lowongan Karirhub hanya sebagian dari seluruh lowongan di Indonesia dan dipengaruhi siapa yang memakai portal (contoh: Bali).
* Lowongan yang kedaluwarsa kemungkinan tidak tampil lagi, sehingga Oktober tercatat lebih sedikit.
* Penganggur per jenjang hanya resmi di tingkat nasional; angka per provinsi adalah estimasi.
* Angkatan kerja sebagian kab/kota adalah estimasi berbobot penduduk 2025; TPT kab/kota tetap angka resmi BPS.
* Data BPS kab/kota (Agustus 2025) dan lowongan (Okt s.d. Des 2026) berbeda periode; analisis membandingkan pola, bukan sebab-akibat.
""")


meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
for nama, isi in BUKU.items():
    nb = nbf.v4.new_notebook(cells=isi, metadata=meta)
    out = Path(__file__).with_name(f"{nama}.ipynb")
    nbf.write(nb, out)
    print("Ditulis:", out, len(isi), "sel")
