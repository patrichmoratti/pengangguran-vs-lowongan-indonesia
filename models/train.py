"""Melatih empat model data mining dan menulis hasilnya ke skema mart.

  M1  Klasifikasi teks: jenjang pendidikan minimal dari judul + kualifikasi lowongan.
      Split latih/uji SEBELUM TF-IDF (di dalam Pipeline) agar tidak bocor. Target macro-F1 >= 0,75.
      Model dipakai mengisi lowongan yang jenjangnya "Tidak disebut".
  M2  K-Means kab/kota (fitur terstandardisasi). Target silhouette >= 0,35.
  M3  Klasifikasi kab/kota dengan TPT di atas nasional. Fitur TIDAK memuat TPT atau penganggur.
      Regresi logistik, stratified 5-fold, dibandingkan baseline aturan. Target ROC-AUC >= 0,75.
      Koefisien disimpan untuk simulator what-if di Streamlit.
  M4  FP-Growth keterampilan (dan bidang kerja) per kelompok jenjang. Aturan lift >= 1,5.

Kriteria lulus dikunci di KRITERIA sebelum melihat hasil uji.

  set PG_DSN=postgresql://postgres:password@localhost:5432/fp_pasar_kerja
  python models/train.py
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

KRITERIA = {"M1": ("macro_f1", 0.75), "M2": ("silhouette", 0.35), "M3": ("roc_auc", 0.75), "M4": ("lift_min", 1.5)}
SEED = 42
warnings.filterwarnings("ignore", message=".*pandas only supports SQLAlchemy.*")
ROOT = Path(__file__).resolve().parents[1]


def dsn() -> str:
    """Koneksi PostgreSQL: variabel lingkungan PG_DSN, lalu config/pg_password.txt (lokal, tidak di-commit)."""
    if os.environ.get("PG_DSN"):
        return os.environ["PG_DSN"]
    f = ROOT / "config" / "pg_password.txt"
    if not f.exists():
        raise SystemExit("Atur PG_DSN, atau buat config/pg_password.txt berisi password PostgreSQL.")
    pw = f.read_text(encoding="utf-8").strip().replace("\\", "\\\\").replace("'", "\\'")
    return f"host=localhost port=5432 user=postgres dbname=fp_pasar_kerja password='{pw}'"


def usable(x: pd.DataFrame) -> list[str]:
    """Fitur yang punya nilai dan bervariasi (contoh: PDRB kab/kota tidak tersedia, maka dibuang)."""
    return [c for c in x.columns if x[c].notna().any() and x[c].nunique(dropna=True) > 1]


def q(con, sql):
    return pd.read_sql_query(sql, con)


def write(cur, table, df):
    cur.execute(f"TRUNCATE {table}")
    if df.empty:
        return
    cols = ",".join(df.columns)
    ph = ",".join(["%s"] * len(df.columns))
    rows = [tuple(None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v) for v in r) for r in df.itertuples(index=False)]
    cur.executemany(f"INSERT INTO {table} ({cols}) VALUES ({ph})", rows)


def ringkas(cur, model, nilai, catatan):
    metrik, target = KRITERIA[model]
    cur.execute("""INSERT INTO mart.model_ringkasan (model, metrik, nilai, target, lulus, catatan, run_at) VALUES (%s,%s,%s,%s,%s,%s,now())
                   ON CONFLICT (model) DO UPDATE SET metrik=EXCLUDED.metrik, nilai=EXCLUDED.nilai, target=EXCLUDED.target,
                   lulus=EXCLUDED.lulus, catatan=EXCLUDED.catatan, run_at=now()""",
                (model, metrik, round(float(nilai), 4), target, bool(nilai >= target), catatan))
    print(f"{model}: {metrik}={nilai:.3f} (target {target}) {'LULUS' if nilai >= target else 'BELUM LULUS'}. {catatan}")


GROUP = {"<=SD": "SD/SMP", "SMP": "SD/SMP", "SMA": "SMA", "SMK": "SMK", "Diploma": "Diploma", "Universitas": "Universitas"}


def m1(con, cur):
    # Kembalikan isian model dari run sebelumnya, agar model hanya belajar dari label asli portal (tanpa self-training)
    cur.execute("""UPDATE dwh.fact_lowongan SET pendidikan_sumber = 'portal',
                   pendidikan_key = (SELECT pendidikan_key FROM dwh.dim_pendidikan WHERE jenjang = 'Tidak disebut')
                   WHERE pendidikan_sumber = 'model_m1'""")
    df = q(con, """SELECT f.vacancy_id, coalesce(f.judul,'') || ' . ' || coalesce(f.kualifikasi,'') AS teks, d.jenjang
                   FROM dwh.fact_lowongan f JOIN dwh.dim_pendidikan d USING (pendidikan_key)""")
    lab = df[df.jenjang != "Tidak disebut"].copy()
    lab["y"] = lab.jenjang.map(GROUP)
    xtr, xte, ytr, yte = train_test_split(lab.teks, lab.y, test_size=0.2, stratify=lab.y, random_state=SEED)
    pipe = Pipeline([
        ("tfidf", FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True))])),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)),
    ])
    pipe.fit(xtr, ytr)
    pred = pipe.predict(xte)
    f1 = f1_score(yte, pred, average="macro")
    base = f1_score(yte, [ytr.mode()[0]] * len(yte), average="macro")
    rep = classification_report(yte, pred, output_dict=True, zero_division=0)
    write(cur, "mart.m1_metrik", pd.DataFrame([{"jenjang": k, "precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"], "support": int(v["support"])}
                                               for k, v in rep.items() if k in set(lab.y)]))
    # Isi jenjang yang tidak disebut portal bila model cukup yakin (>= 0,6).
    unk = df[df.jenjang == "Tidak disebut"]
    filled = 0
    if not unk.empty:
        pipe.fit(lab.teks, lab.y)  # latih ulang di seluruh data berlabel untuk inferensi
        proba = pipe.predict_proba(unk.teks)
        best = proba.argmax(1)
        back = {"SD/SMP": "SMP", "SMA": "SMA", "SMK": "SMK", "Diploma": "Diploma", "Universitas": "Universitas"}
        for vid, k, p in zip(unk.vacancy_id, best, proba.max(1)):
            if p >= 0.6:
                cur.execute("""UPDATE dwh.fact_lowongan SET pendidikan_sumber='model_m1',
                               pendidikan_key=(SELECT pendidikan_key FROM dwh.dim_pendidikan WHERE jenjang=%s) WHERE vacancy_id=%s""",
                            (back[pipe.classes_[k]], vid))
                filled += 1
    ringkas(cur, "M1", f1, f"baseline kelas terbanyak {base:.2f}; uji {len(yte)} lowongan; {filled} dari {len(unk)} lowongan tanpa jenjang diisi model".replace("0.", "0,"))


M2_KANDIDAT = {  # set fitur yang masuk akal secara substansi; dipilih yang silhouette-nya tertinggi
    "kepadatan lowongan, TPT, status kota": ["lowongan_per_100rb_ak", "tpt", "is_kota"],
    "kepadatan lowongan, TPT": ["lowongan_per_100rb_ak", "tpt"],
    "kepadatan lowongan, TPT, status kota, informal, IPM": ["lowongan_per_100rb_ak", "tpt", "is_kota", "pct_informal", "ipm"],
}


def m2(con, cur):
    df = q(con, "SELECT * FROM mart.v_fitur_kabkota").dropna(subset=["tpt", "lowongan_per_100rb_ak"]).reset_index(drop=True)
    df["pct_perkotaan"] = df["pct_perkotaan"].fillna(df["is_kota"] * 100)
    hasil = []
    for nama, feats in M2_KANDIDAT.items():
        feats = usable(df[feats].astype(float))
        x = df[feats].astype(float).fillna(df[feats].astype(float).median())
        x["lowongan_per_100rb_ak"] = np.log1p(x["lowongan_per_100rb_ak"])  # sebaran sangat menceng
        z = StandardScaler().fit_transform(x)
        for k in (3, 4, 5):
            km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(z)
            hasil.append((silhouette_score(z, km.labels_), k, nama, feats, km.labels_))
    # aturan pilih: silhouette tertinggi di antara solusi yang tiap klasternya minimal 5% kab/kota (agar bisa ditafsirkan)
    min_n = int(0.05 * len(df))
    layak = [h for h in hasil if np.bincount(h[4]).min() >= min_n] or hasil
    sil, k, nama, feats, labels = max(layak, key=lambda h: h[0])
    df["k"] = labels
    prof = df.groupby("k").agg(n=("kabkota_code", "size"), tpt=("tpt", "mean"), low=("lowongan_per_100rb_ak", "median"),
                               urban=("is_kota", "mean")).reset_index()
    prof["urban"] = prof.urban * 100
    prof = prof.sort_values("low", ascending=False).reset_index(drop=True)
    med_low, med_tpt = df.lowongan_per_100rb_ak.median(), df.tpt.median()

    def nama_klaster(r):
        jenis = "Kota" if r.urban >= 60 else ("Kabupaten" if r.urban <= 40 else "Campuran")
        low = "lowongan rapat" if r.low >= med_low * 1.3 else ("lowongan jarang" if r.low <= med_low * 0.7 else "lowongan sedang")
        tpt = "TPT tinggi" if r.tpt >= med_tpt + 0.5 else ("TPT rendah" if r.tpt <= med_tpt - 0.5 else "TPT sedang")
        return f"{jenis}, {low}, {tpt}"

    prof["klaster"] = range(1, len(prof) + 1)
    prof["nama"] = [nama_klaster(r) for r in prof.itertuples()]
    mp = dict(zip(prof.k, prof.klaster))
    nm = dict(zip(prof.klaster, prof.nama))
    out = pd.DataFrame({"kabkota_code": df.kabkota_code, "klaster": df.k.map(mp)})
    out["nama_klaster"] = out.klaster.map(nm)
    out["silhouette"] = round(sil, 4)
    write(cur, "mart.m2_klaster", out)
    write(cur, "mart.m2_profil", pd.DataFrame({"klaster": prof.klaster, "nama_klaster": prof.nama, "n_kabkota": prof.n,
                                               "tpt_rata": prof.tpt.round(2), "lowongan_per_100rb_ak": prof.low.round(2), "pct_perkotaan": prof.urban.round(1)}))
    kand = "; ".join(f"{n} k={kk}: {s_:.3f}" + ("" if np.bincount(lb).min() >= min_n else " (ada klaster < 5%)")
                     for s_, kk, n, _, lb in sorted(hasil, key=lambda h: -h[0])[:4]).replace(".", ",")
    ringkas(cur, "M2", sil, f"terpilih k={k}, fitur: {nama}; {len(df)} kab/kota; aturan: silhouette tertinggi dengan tiap klaster minimal 5% kab/kota. "
                            f"Kandidat teratas: {kand}")


M3_FEATS = ["lowongan_per_100rb_ak", "pct_lowongan_menengah", "pct_lowongan_tinggi", "pct_perkotaan", "pdrb_per_kapita_juta", "ipm", "pct_informal", "is_kota"]


def m3(con, cur):
    df = q(con, "SELECT * FROM mart.v_fitur_kabkota").dropna(subset=["tpt"])
    nat = q(con, "SELECT tpt FROM mart.v_tpt_rollup WHERE level='nasional'").tpt.iloc[0]
    df["is_kota"] = (df.jenis == "Kota").astype(int)
    y = (df.tpt > nat).astype(int).values
    feats = [f for f in usable(df[M3_FEATS].astype(float)) if f != "pct_perkotaan"]  # pct_perkotaan = proksi status kota
    x = df[feats].astype(float)
    x = x.fillna(x.median())
    mu, sd = x.mean(), x.std(ddof=0).replace(0, 1)
    z = (x - mu) / sd
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    oof = cross_val_predict(clf, z, y, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, oof)
    base = roc_auc_score(y, x["is_kota"])  # aturan sederhana: kota lebih berisiko
    clf.fit(z, y)
    coef = pd.Series(clf.coef_[0], index=feats)
    label = {"lowongan_per_100rb_ak": "lowongan per 100 ribu AK", "pct_lowongan_menengah": "porsi lowongan SMA/SMK", "pct_lowongan_tinggi": "porsi lowongan pendidikan tinggi",
             "pct_perkotaan": "penduduk perkotaan", "pdrb_per_kapita_juta": "PDRB per kapita", "ipm": "IPM provinsi", "pct_informal": "pekerja informal provinsi", "is_kota": "status kota"}
    alasan = []
    for i in range(len(df)):
        contrib = (z.iloc[i] * coef).sort_values(key=abs, ascending=False).head(2)
        lab_i = dict(label, is_kota="status kota" if df.is_kota.iloc[i] == 1 else "status kabupaten")
        alasan.append("; ".join(f"{lab_i[k]} {'menaikkan' if v > 0 else 'menurunkan'} peluang" for k, v in contrib.items()))
    logit = clf.intercept_[0] + z.values @ coef.values
    write(cur, "mart.m3_risiko", pd.DataFrame({"kabkota_code": df.kabkota_code, "peluang": oof.round(4), "label_aktual": y, "alasan": alasan,
                                               "logit": np.round(logit, 5)}))
    write(cur, "mart.m3_model", pd.DataFrame({"fitur": ["_intercept"] + feats, "koefisien": [clf.intercept_[0]] + list(coef.values),
                                              "rata": [0] + list(mu.values), "simpangan": [1] + list(sd.values)}))
    ringkas(cur, "M3", auc, f"baseline aturan (status kota) ROC-AUC {base:.2f}; label: TPT > nasional {nat}%; tanpa fitur turunan TPT".replace(".", ","))


def m4(con, cur):
    df = q(con, """SELECT f.vacancy_id, f.judul, d.kelompok, fk.nama AS fungsi, s.nama AS skill
                   FROM dwh.fact_lowongan f JOIN dwh.dim_pendidikan d USING (pendidikan_key)
                   LEFT JOIN dwh.dim_fungsi_kerja fk USING (fungsi_key)
                   JOIN dwh.bridge_lowongan_skill b USING (vacancy_id) JOIN dwh.dim_skill s USING (skill_key)
                   WHERE d.kelompok IN ('Menengah', 'Tinggi')""")
    out, lifts, info = [], [], []
    for grp, sub in df.groupby("kelompok"):
        tr = sub.groupby("vacancy_id").agg(judul=("judul", "first"), fungsi=("fungsi", "first"), items=("skill", lambda x: frozenset(x)))
        tr["items"] = [it | {f"Bidang: {f}"} if isinstance(f, str) and f else it for it, f in zip(tr["items"], tr["fungsi"])]
        n0 = len(tr)
        # lowongan yang diunggah berulang (judul dan keterampilan sama) dihitung sekali, agar satu pemberi kerja tidak membentuk aturan
        tr = tr.assign(judul=tr.judul.str.lower().str.strip()).drop_duplicates(["judul", "items"])
        trans = [sorted(t) for t in tr["items"] if len(t) >= 2]
        info.append(f"{grp}: {len(trans)} transaksi unik dari {n0} lowongan berketerampilan")
        if len(trans) < 30:
            continue
        te = TransactionEncoder()
        onehot = pd.DataFrame(te.fit(trans).transform(trans), columns=te.columns_)
        min_sup = max(0.02, 15 / len(trans))
        fi = fpgrowth(onehot, min_support=min_sup, use_colnames=True, max_len=3)
        if fi.empty:
            continue
        rules = association_rules(fi, metric="lift", min_threshold=KRITERIA["M4"][1])
        rules = rules[(rules.confidence >= 0.3) & (rules.consequents.apply(len) == 1)].copy()
        rules["n_ante"] = rules.antecedents.apply(len)
        rules = rules.sort_values(["n_ante", "confidence"], ascending=[True, False])
        keep = []
        for r in rules.itertuples():  # buang aturan redundan: antecedent lebih panjang tanpa confidence lebih baik
            if any(k.consequents == r.consequents and k.antecedents < r.antecedents and k.confidence >= r.confidence - 0.02 for k in keep):
                continue
            keep.append(r)
        keep = sorted(keep, key=lambda r: (r.lift * r.support), reverse=True)[:15]
        for r in keep:
            out.append({"kelompok": grp, "antecedent": ", ".join(sorted(r.antecedents)), "consequent": ", ".join(r.consequents),
                        "support": round(r.support, 4), "confidence": round(r.confidence, 4), "lift": round(r.lift, 3)})
            lifts.append(r.lift)
    write(cur, "mart.m4_aturan", pd.DataFrame(out, columns=["kelompok", "antecedent", "consequent", "support", "confidence", "lift"]))
    ringkas(cur, "M4", min(lifts) if lifts else 0, f"{len(out)} aturan (support >= 2%, confidence >= 0,3, tanpa aturan redundan); " + "; ".join(info))


def main():
    con = psycopg2.connect(dsn())
    cur = con.cursor()
    for fn in (m1, m2, m3, m4):
        fn(con, cur)
        con.commit()
    con.close()


if __name__ == "__main__":
    main()
