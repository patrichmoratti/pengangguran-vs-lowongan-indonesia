"""Assessing dan cleaning data sebelum masuk data warehouse.

Langkah:
  1. ASSESS  lowongan Karirhub dan tiga file BPS: jumlah baris, duplikat, nilai kosong,
             tanggal tidak valid atau di luar periode, sumber Kalibrr, lokasi nasional,
             label pendidikan tak dikenal, nama kab/kota yang tak cocok referensi, outlier kuota,
             konsistensi BPS (penganggur <= angkatan kerja, TPT = penganggur / AK).
  2. CLEAN   buang duplikat (versi terakhir menang), buang Kalibrr dan lowongan di luar periode,
             bakukan teks dan keterampilan, tandai kuota ekstrem, isi jenjang baku.
  3. LAPOR   data/clean/laporan_kualitas.md, ringkasan sebelum/sesudah (CSV), dan file bersih
             data/clean/karirhub_clean.csv yang dipakai ETL.

  python analysis/assess_clean.py --data data/raw --start 2026-10-01 --end 2026-12-31
"""
from __future__ import annotations

import argparse
import csv
import re
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JENJANG = {"tidak sekolah": "<=SD", "sd": "<=SD", "sd atau sederajat": "<=SD", "<=sd": "<=SD", "smp": "SMP", "smp atau sederajat": "SMP",
           "sma": "SMA", "sma atau sederajat": "SMA", "smk": "SMK", "diploma": "Diploma", "d1": "Diploma", "d2": "Diploma", "d3": "Diploma",
           "sarjana": "Universitas", "d4": "Universitas", "s1": "Universitas", "magister": "Universitas", "s2": "Universitas",
           "doktor": "Universitas", "s3": "Universitas", "universitas": "Universitas",
           "profesi": "Universitas", "doktoral": "Universitas", "tidak tamat sd/tidak sekolah": "<=SD"}
SKILL_SINONIM = {"ms excel": "Microsoft Excel", "excel": "Microsoft Excel", "ms word": "Microsoft Word", "komunikasi": "Kemampuan Berkomunikasi",
                 "kemampuan komunikasi": "Kemampuan Berkomunikasi", "communication": "Kemampuan Berkomunikasi", "sim c": "SIM C", "sim a": "SIM A",
                 "english": "Bahasa Inggris", "bahasa inggris": "Bahasa Inggris"}


def norm_wil(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\bkota\s+adm(\.|inistrasi)?", "kota", s)
    s = re.sub(r"\bkabupaten\b|\bkab\.", "kab", s)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def latest(folder: Path, pattern: str) -> Path | None:
    files = sorted(folder.glob(pattern))
    return files[-1] if files else None


def assess_clean_lowongan(path: Path, start: str, end: str, wil: pd.DataFrame, out: Path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    n0 = len(df)
    rep, steps = [], []
    rep.append(f"File: `{path.name}`, {n0:,} baris, {df.shape[1]} kolom.".replace(",", "."))
    # --- assess ---
    miss = {c: int((df[c].str.strip() == "").sum()) for c in ["title", "published_at", "min_education", "region_name", "qualification", "skills", "job_function"] if c in df}
    rep.append("\n**Nilai kosong per kolom**\n\n| Kolom | Kosong | Persen |\n|---|---|---|")
    rep += [f"| {c} | {v} | {pct(v, n0)} |" for c, v in miss.items()]
    dup = int(df.duplicated("vacancy_id").sum())
    tgl = pd.to_datetime(df.published_at.where(df.published_at != "", df.get("id_date", "")), errors="coerce")
    bad_date = int(tgl.isna().sum())
    out_window = int(((tgl < start) | (tgl > end)).sum())
    kal = df.is_kalibrr.str.lower().isin(["true", "1", "t"])
    nasional = df.region_type.ne("city") | df.kabkota_name.eq("")
    edu_unknown = sorted(set(df.min_education.str.strip().str.lower()) - set(JENJANG) - {""})
    q = pd.to_numeric(df.quota, errors="coerce").fillna(1)
    q_hi = q.quantile(0.75) + 3 * (q.quantile(0.75) - q.quantile(0.25))
    q_out = int((q > max(q_hi, 50)).sum())
    ref_names = set(wil.kabkota_name.map(norm_wil))
    kab = df.kabkota_name.where(df.kabkota_name != "", df.region_name.str.split(",").str[0])
    unmatched = sorted(set(kab[~nasional].map(norm_wil)) - ref_names)
    rep.append("\n**Temuan assessing**\n")
    rep += [f"* Duplikat `vacancy_id`: {dup} baris ({pct(dup, n0)}).",
            f"* Tanggal tayang tidak terbaca: {bad_date}; di luar periode {start} s.d. {end}: {out_window}.",
            f"* Sumber Kalibrr (dikecualikan): {int(kal.sum())} ({pct(kal.sum(), n0)}).",
            f"* Lokasi nasional tanpa kab/kota: {int(nasional.sum())} ({pct(nasional.sum(), n0)}); dihitung di tingkat nasional saja.",
            f"* Label pendidikan tak dikenal: {', '.join(edu_unknown) if edu_unknown else 'tidak ada'}.",
            f"* Kuota ekstrem (> {max(q_hi, 50):.0f}, aturan 3×IQR): {q_out} lowongan; kuota dibatasi agar tidak mendominasi agregat.",
            f"* Nama kab/kota tidak cocok referensi: {len(unmatched)} nama" + (f" (contoh: {', '.join(unmatched[:8])})" if unmatched else "") + "."]
    # --- clean ---
    def step(name, before, after):
        steps.append({"langkah": name, "sebelum": before, "sesudah": after, "terbuang": before - after})
    d = df.copy()
    d["_tgl"] = tgl
    d["_order"] = range(len(d))
    b = len(d); d = d.sort_values("_order").drop_duplicates("vacancy_id", keep="last"); step("Hapus duplikat vacancy_id", b, len(d))
    b = len(d); d = d[~d.is_kalibrr.str.lower().isin(["true", "1", "t"])]; step("Buang sumber Kalibrr", b, len(d))
    b = len(d); d = d[d._tgl.notna()]; step("Buang tanggal tidak terbaca", b, len(d))
    b = len(d); d = d[(d._tgl >= start) & (d._tgl <= end)]; step(f"Batasi periode {start} s.d. {end}", b, len(d))
    b = len(d); d = d[d.title.str.strip() != ""]; step("Buang judul kosong", b, len(d))
    d["title"] = d.title.str.strip().str.replace(r"\s+", " ", regex=True)
    d["qualification"] = d.qualification.str.replace(r"[ \t]+", " ", regex=True).str.strip()
    d["min_education"] = d.min_education.str.strip()
    d["jenjang_baku"] = d.min_education.str.lower().map(JENJANG).fillna("Tidak disebut")
    qq = pd.to_numeric(d.quota, errors="coerce").fillna(1).clip(lower=1)
    d["kuota_ekstrem"] = qq > max(q_hi, 50)
    d["quota"] = qq.clip(upper=max(q_hi, 50)).astype(int).astype(str)

    def skills(s):
        out_s = []
        for x in s.split("|"):
            x = re.sub(r"\s+", " ", x).strip()
            if not x:
                continue
            x = SKILL_SINONIM.get(x.lower(), x[:1].upper() + x[1:])
            if x not in out_s:
                out_s.append(x)
        return "|".join(out_s)
    d["skills"] = d.skills.map(skills)
    d = d.drop(columns=["_tgl", "_order"])
    d.to_csv(out / "karirhub_clean.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    rep.append("\n**Distribusi jenjang setelah pembersihan**\n\n| Jenjang | Lowongan | Persen |\n|---|---|---|")
    vc = d.jenjang_baku.value_counts()
    rep += [f"| {k} | {v} | {pct(v, len(d))} |" for k, v in vc.items()]
    return rep, steps, len(d)


def assess_bps(folder: Path, wil: pd.DataFrame):
    rep = []
    f = latest(folder, "bps_tpt_kabkota*.csv")
    if f:
        b = pd.read_csv(f, dtype={"kabkota_code": str})
        b["kabkota_code"] = b.kabkota_code.str.zfill(4)
        for th, g in b.groupby("tahun"):
            miss = sorted(set(wil.kabkota_code) - set(g.kabkota_code))
            rep.append(f"* `{f.name}` tahun {th}: {len(g)} kab/kota, {len(miss)} kab/kota referensi tidak ada" + (f" (contoh {', '.join(miss[:5])})" if miss else "") + ".")
        bad = b[b.penganggur > b.angkatan_kerja]
        calc = (100 * b.penganggur / b.angkatan_kerja).round(2)
        selisih = int(((calc - b.tpt).abs() > 0.2).sum())
        rep.append(f"* Penganggur > angkatan kerja: {len(bad)} baris. TPT tercatat berbeda > 0,2 poin dari hitungan ulang: {selisih} baris.")
        if "ak_sumber" in b.columns:
            th = b.tahun.max()
            src = b[b.tahun == th].ak_sumber.value_counts().to_dict()
            rep.append(f"* Sumber angkatan kerja kab/kota {th}: " + ", ".join(f"{k} {v}" for k, v in src.items()) + ".")
    else:
        rep.append("* `bps_tpt_kabkota.csv` belum ada.")
    f = latest(folder, "bps_prov_pendidikan*.csv")
    if f:
        p = pd.read_csv(f)
        unk = sorted(set(p.pendidikan.str.strip().str.lower()) - set(JENJANG))
        provs = sorted(set(p.prov_name.str.lower()) - set(wil.prov_name.str.lower()))
        rep.append(f"* `{f.name}`: {p.prov_name.nunique()} provinsi, label pendidikan tak dikenal: {', '.join(unk) or 'tidak ada'}, "
                   f"nama provinsi tak cocok: {', '.join(provs) or 'tidak ada'}.")
        if "sumber" in p.columns:
            ps = p.drop_duplicates("prov_name").sumber.str.split(":").str[0].value_counts().to_dict()
            rep.append("* Sumber porsi jenjang penganggur per provinsi: " + ", ".join(f"{k} {v} provinsi" for k, v in ps.items()) + ".")
    else:
        rep.append("* `bps_prov_pendidikan.csv` belum ada.")
    f = latest(folder, "bps_konteks_kabkota*.csv")
    rep.append(f"* `{f.name}`: {len(pd.read_csv(f))} baris." if f else "* `bps_konteks_kabkota.csv` belum ada (opsional).")
    cat = folder / "catatan_bps.md"
    if cat.exists():
        rep += ["", "**Sumber dan estimasi (dari tools/bps_to_csv.py)**", "", *cat.read_text(encoding="utf-8").splitlines()[2:]]
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "clean")
    ap.add_argument("--bps", type=Path, default=ROOT / "data" / "bps", help="folder hasil tools/bps_to_csv.py")
    ap.add_argument("--start", default="2026-10-01")
    ap.add_argument("--end", default="2026-12-31")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    wil = pd.read_csv(ROOT / "reference" / "wilayah.csv", dtype=str)
    src = a.data / "karirhub_latest.csv" if (a.data / "karirhub_latest.csv").exists() else latest(a.data, "karirhub_*.csv")
    if not src:
        raise SystemExit(f"Tidak ada file karirhub_*.csv di {a.data}")
    rep_low, steps, n = assess_clean_lowongan(src, a.start, a.end, wil, a.out)
    rep_bps = assess_bps(a.bps if (a.bps / "bps_tpt_kabkota.csv").exists() else a.data, wil)
    pd.DataFrame(steps).to_csv(a.out / "ringkasan_pembersihan.csv", index=False)
    md = [f"# Laporan kualitas data ({date.today().isoformat()})", "", "## 1. Lowongan Karirhub", *rep_low,
          "", "**Langkah pembersihan (sebelum → sesudah)**", "", "| Langkah | Sebelum | Sesudah | Terbuang |", "|---|---|---|---|",
          *[f"| {s['langkah']} | {s['sebelum']} | {s['sesudah']} | {s['terbuang']} |" for s in steps],
          "", "## 2. Data BPS", *rep_bps]
    (a.out / "laporan_kualitas.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nFile bersih: {a.out / 'karirhub_clean.csv'} ({n} lowongan)")


if __name__ == "__main__":
    main()
