"""Dashboard data mining FP Pasar Kerja Indonesia (Streamlit), gaya editorial 1a Terakota & Navy.

Sumber data: mart PostgreSQL (env/secret PG_DSN atau config/pg_password.txt) atau, bila tidak terhubung, CSV hasil
tools/export_mart.py di data/export/. Jalankan:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "data" / "export"

# ---------- Token desain 1a ----------
C = dict(bg="#F8F3EA", ink="#1E2832", muted="#5A6470", line="#DCD3C4", track="#EEE6D8", grid="#EAE1D2",
         terakota="#B04A2E", navy="#1F3B5C", teal="#2B7A78", oker="#C9952B", input="#FDFAF4")
KLASTER = {1: C["terakota"], 2: C["oker"], 3: C["teal"], 4: C["navy"], 5: C["muted"]}
JENJANG_URUT = ["<=SD", "SMP", "SMA", "SMK", "Diploma", "Universitas"]
BODY_FONT = "Century Gothic, CenturyGothic, URW Gothic, AppleGothic, sans-serif"   # teks; judul memakai Newsreader
BODY_FONT_CSS = "'Century Gothic', CenturyGothic, 'URW Gothic', AppleGothic, sans-serif"
JENJANG_LABEL = {"<=SD": "≤ SD", "SMP": "SMP", "SMA": "SMA", "SMK": "SMK", "Diploma": "Diploma", "Universitas": "Universitas"}

st.set_page_config(page_title="Pasar Kerja Indonesia · Data Mining", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');
html, body, [class*="css"], .stApp {{ background: {C['bg']}; color: {C['ink']}; font-family: {BODY_FONT_CSS}; }}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp textarea, .stApp [data-baseweb="select"] div,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"], .stApp [data-baseweb="tab"] {{ font-family: {BODY_FONT_CSS}; }}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family: 'Material Symbols Rounded' !important; }}
.block-container {{ max-width: 1320px; padding-top: 1.6rem; }}
h1, h2, h3 {{ font-family: 'Newsreader', Georgia, serif !important; color: {C['ink']} !important; font-weight: 600 !important; }}
.kicker {{ font-size: 13px; font-weight: 700; color: {C['terakota']}; margin-bottom: 2px; }}
.dek {{ font-size: 13.5px; color: {C['muted']}; margin: 0 0 8px; }}
.catatan {{ font-size: 14px; line-height: 1.55; color: {C['ink']}; margin-top: 4px; }}
.catatan b {{ color: {C['terakota']}; }}
.kpi {{ border-right: 1px solid {C['line']}; padding: 10px 18px 10px 0; }}
.kpi .v {{ font-family: 'Newsreader', serif; font-size: 40px; color: {C['terakota']}; line-height: 1; }}
.kpi .l {{ font-size: 14px; font-weight: 600; margin-top: 6px; }}
.kpi .s {{ font-size: 13px; color: {C['muted']}; }}
.rule {{ border-top: 1px solid {C['ink']}; margin: 22px 0 18px; }}
.mast {{ border-bottom: 4px solid {C['ink']}; padding-bottom: 18px; margin-bottom: 6px; }}
.note {{ font-size: 12px; color: {C['muted']}; }}
div[data-baseweb="tab-list"] button p {{ font-weight: 600; }}
</style>
""", unsafe_allow_html=True)


# ---------- Data ----------
@st.cache_data(ttl=3600)
def load(name: str) -> pd.DataFrame:
    dsn = os.environ.get("PG_DSN")
    if not dsn:
        try:
            dsn = st.secrets.get("PG_DSN")
        except Exception:  # tidak ada secrets.toml: pakai CSV
            dsn = None
    if not dsn:  # laptop: koneksi lokal dari config/pg_password.txt (password tidak pernah dicetak)
        f = ROOT / "config" / "pg_password.txt"
        if f.exists():
            pw = f.read_text(encoding="utf-8").strip().replace("\\", "\\\\").replace("'", "\\'")
            dsn = f"host=localhost port=5432 user=postgres dbname=fp_pasar_kerja password='{pw}' connect_timeout=3"
    if dsn:
        try:
            import psycopg2
            with psycopg2.connect(dsn) as con:
                return pd.read_sql_query(f"SELECT * FROM mart.{name}", con)
        except Exception:  # database tidak aktif: pakai CSV ekspor mart
            pass
    return pd.read_csv(EXPORT / f"{name}.csv", dtype={"kabkota_code": str})


def fmt(x, d=1):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def wrap(teks, lebar=30):
    """Pecah label panjang menjadi beberapa baris (<br>) agar tidak terpotong di sumbu."""
    out, baris = [], ""
    for kata in str(teks).split(" "):
        if baris and len(baris) + 1 + len(kata) > lebar:
            out.append(baris)
            baris = kata
        else:
            baris = f"{baris} {kata}".strip()
    return "<br>".join(out + [baris])


def _ruang_teks(fig):
    """Rentang sumbu dengan ruang kosong untuk label angka di luar batang (horizontal dan vertikal)."""
    for orient, ax in (("h", "x"), ("v", "y")):
        vals, maxlen = [], 0
        for t in fig.data:
            if t.type == "bar" and (t.orientation or "v") == orient and t.textposition == "outside":
                v = list(t.x if orient == "h" else t.y)
                vals += [float(a) for a in v if a is not None and not pd.isna(a)]
                maxlen = max([maxlen] + [len(str(x)) for x in (t.text or [])])
        if not vals:
            continue
        axis = fig.layout.xaxis if ax == "x" else fig.layout.yaxis
        if axis.range is not None or axis.type == "log":
            continue
        lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
        span = (hi - lo) or 1.0
        pad = span * (0.08 + 0.022 * maxlen)       # makin panjang labelnya, makin lebar ruangnya
        rng = [lo - pad if lo < 0 else lo, hi + pad if hi > 0 else hi]
        fig.update_layout(**{f"{ax}axis_range": rng})


def layout(fig, h, **kw):
    fig.update_layout(height=h, margin=dict(l=8, r=24, t=16, b=8), paper_bgcolor=C["bg"], plot_bgcolor=C["bg"],
                      font=dict(family=BODY_FONT, color=C["ink"], size=13), showlegend=False, separators=",.",
                      hoverlabel=dict(font_family=BODY_FONT), **kw)
    fig.update_xaxes(gridcolor=C["grid"], zerolinecolor=C["line"], linecolor=C["line"], automargin=True, title_standoff=8)
    fig.update_yaxes(gridcolor=C["grid"], zerolinecolor=C["line"], linecolor=C["line"], automargin=True, title_standoff=8)
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    fig.update_traces(cliponaxis=False, selector=dict(type="scatter"))
    _ruang_teks(fig)
    return fig


def judul(no, title, dek):
    st.markdown(f'<div class="kicker">Grafik {no}</div>', unsafe_allow_html=True)
    st.markdown(f"### {title}")
    st.markdown(f'<p class="dek">{dek}</p>', unsafe_allow_html=True)


def catatan(text):
    st.markdown(f'<p class="catatan"><b>Catatan</b> {text}</p>', unsafe_allow_html=True)


nas = load("v_pasokan_permintaan_nasional")
ring = load("model_ringkasan").set_index("model")
fitur = load("v_tableau_kabkota")
bulanan = load("v_lowongan_bulanan")
mis_prov = load("v_ketidaksesuaian_prov")
mis_kab = load("v_ketidaksesuaian_kabkota")
m1 = load("m1_metrik")
m2p = load("m2_profil")
m3c = load("m3_model").set_index("fitur")
m4 = load("m4_aturan")
rollup = load("v_tpt_rollup")
prov_cukup = set(load("v_provinsi").query("data_lowongan_cukup == True").prov_name)
tpt_nas = float(rollup.loc[rollup.level == "nasional", "tpt"].iloc[0])

# ---------- Masthead ----------
st.markdown('<div class="mast">', unsafe_allow_html=True)
a, b = st.columns([1.5, 1])
low_total = int(bulanan.lowongan_unik.sum())
# Angka resmi nasional BPS dan kuota lowongan yang jenjangnya diketahui (dasar yang sama dengan Grafik 1)
peng_total = nas.penganggur.sum()
kuota_total = nas.lowongan.sum()
rasio = peng_total / kuota_total if kuota_total else float("nan")
with a:
    st.markdown('<div class="kicker">Dashboard data mining · lowongan Okt s.d. Des 2026</div>', unsafe_allow_html=True)
    dd = nas.assign(selisih=nas.porsi_penganggur - nas.porsi_lowongan)
    lebih = JENJANG_LABEL[dd.loc[dd.selisih.idxmax(), "jenjang"]]
    kurang = JENJANG_LABEL[dd.loc[dd.selisih.idxmin(), "jenjang"]]
    st.markdown(f"# Lulusan {lebih} paling jarang dicari lowongan, lulusan {kurang} paling diburu")
with b:
    st.markdown(f'<p class="dek" style="font-size:16px;margin-top:38px">Empat model membaca {fmt(low_total, 0)} lowongan Karirhub dan data BPS: jenjang yang diminta, '
                'tipe wilayah, risiko pengangguran tinggi, dan keterampilan yang diminta bersama.</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

k = st.columns(4)
kpi = [(fmt(low_total, 0), "Lowongan unik", "Karirhub, tanpa sumber Kalibrr"),
       (fmt(rasio, 0), "Penganggur per lowongan Karirhub", "penganggur BPS dibagi kuota lowongan yang jenjangnya diketahui"),
       (fmt(ring.loc["M1", "nilai"], 2), "Klasifikasi teks M1", f"macro-F1, target {fmt(ring.loc['M1', 'target'], 2)}"),
       (fmt(ring.loc["M3", "nilai"], 2), "Risiko wilayah M3", f"ROC-AUC 5-fold, target {fmt(ring.loc['M3', 'target'], 2)}")]
for col, (v, l, s) in zip(k, kpi):
    col.markdown(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div><div class="s">{s}</div></div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Pasokan vs permintaan", "Wilayah", "Keterampilan", "Simulator risiko", "Kualitas data"])

# ---------- Grafik 1 & 2 ----------
with tab1:
    c1, c2 = st.columns([7, 5], gap="large")
    with c1:
        d = nas.set_index("jenjang").reindex(JENJANG_URUT).reset_index()
        d["selisih"] = d.porsi_penganggur - d.porsi_lowongan
        lbl = lambda js: " dan ".join(", ".join(js).rsplit(", ", 1)) if js else "tidak ada"  # noqa: E731
        over = [JENJANG_LABEL[j] for j in d.sort_values("selisih", ascending=False).query("selisih > 1").jenjang]
        under = [JENJANG_LABEL[j] for j in d.sort_values("selisih").query("selisih < -1").jenjang]
        judul(1, f"Lulusan {lbl(over[:2])} berlebih, lowongan {lbl(under[:2])} kurang pelamar",
              "Selisih poin persen antara porsi penganggur (BPS, Agustus 2025) dan porsi lowongan (Karirhub, Okt s.d. Des 2026) per jenjang")
        fig = go.Figure(go.Bar(y=[JENJANG_LABEL[j] for j in d.jenjang], x=d.selisih, orientation="h",
                               marker_color=[C["terakota"] if v > 0 else C["navy"] for v in d.selisih],
                               text=[("+" if v > 0 else "−") + fmt(abs(v)) for v in d.selisih], textposition="outside",
                               customdata=d[["porsi_penganggur", "porsi_lowongan"]],
                               hovertemplate="%{y}: %{customdata[0]:.1f}% penganggur, %{customdata[1]:.1f}% lowongan<extra></extra>"))
        lim = max(abs(d.selisih.min()), abs(d.selisih.max())) * 1.35
        layout(fig, 330, xaxis_title="selisih (poin persen)", xaxis_range=[-lim, lim])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        top, bot = d.loc[d.selisih.idxmax()], d.loc[d.selisih.idxmin()]
        catatan(f"Lulusan {JENJANG_LABEL[top.jenjang]} menyumbang {fmt(top.porsi_penganggur, 0)}% penganggur, tetapi hanya {fmt(top.porsi_lowongan, 0)}% lowongan meminta mereka "
                f"({fmt(top.penganggur_per_lowongan, 0)} penganggur per lowongan). Sebaliknya lowongan untuk lulusan {JENJANG_LABEL[bot.jenjang]} "
                f"({fmt(bot.porsi_lowongan, 0)}%) melebihi porsi penganggurnya ({fmt(bot.porsi_penganggur, 0)}%). Lowongan portal hanya sebagian dari lowongan nyata, "
                "jadi bandingkan porsinya, bukan jumlah mutlaknya.")
    with c2:
        judul(2, "Model M1 mengenali jenjang dari teks lowongan", f"Macro-F1 per kelas; garis putus = target {fmt(ring.loc['M1', 'target'], 2)}")
        m = m1.sort_values("f1")
        fig = go.Figure(go.Scatter(x=m.f1, y=m.jenjang, mode="markers+text", text=[fmt(v, 2) for v in m.f1], textposition="middle right",
                                   marker=dict(size=13, color=[C["teal"] if v >= ring.loc["M1", "target"] else C["terakota"] for v in m.f1])))
        fig.add_vline(x=ring.loc["M1", "target"], line_dash="dash", line_color=C["terakota"])
        layout(fig, 280, xaxis=dict(range=[max(0.0, min(0.5, m.f1.min() - 0.08)), 1.1], title="F1"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        lemah = m.iloc[0]
        catatan(f"{(m.f1 >= ring.loc['M1', 'target']).sum()} dari {len(m)} kelas melewati target. Kelas terlemah: {lemah.jenjang} (F1 {fmt(lemah.f1, 2)}). {ring.loc['M1', 'catatan']}.")

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    judul(3, "Di mana kelebihan lulusan paling terasa", "Pilih jenjang dan provinsi, lalu lihat kab/kota di dalamnya. Nilai = porsi penganggur jenjang itu dikurangi porsi lowongan untuknya (poin persen); positif berarti lulusan berlebih.")
    opsi = [j for j in JENJANG_URUT if j in set(mis_prov.jenjang)]
    awal = d.loc[d.selisih.idxmax(), "jenjang"] if d.loc[d.selisih.idxmax(), "jenjang"] in opsi else opsi[0]
    jj = st.radio("Jenjang", opsi, index=opsi.index(awal), horizontal=True, format_func=lambda j: JENJANG_LABEL[j], label_visibility="collapsed")
    # provinsi dengan minimal 100 lowongan unik; bila nilainya sama, provinsi dengan lowongan lebih banyak didahulukan
    pv = mis_prov[(mis_prov.jenjang == jj) & mis_prov.prov_name.isin(prov_cukup)].sort_values(
        ["selisih_poin", "lowongan_total_prov"], ascending=[False, False]).head(10)
    l, r = st.columns([1, 1.2], gap="large")
    with l:
        fig = go.Figure(go.Bar(y=pv.prov_name, x=pv.selisih_poin, orientation="h", marker_color=[C["terakota"] if v > 0 else C["navy"] for v in pv.selisih_poin],
                               text=[("+" if v > 0 else "−") + fmt(abs(v), 1) for v in pv.selisih_poin], textposition="outside",
                               customdata=pv[["porsi_penganggur", "porsi_lowongan"]],
                               hovertemplate="%{y}: %{customdata[0]:.1f}% penganggur, %{customdata[1]:.1f}% lowongan<extra></extra>"))
        fig.add_vline(x=0, line_color=C["muted"])
        layout(fig, max(150, 80 + 30 * len(pv)), xaxis_title="selisih (poin persen)")
        fig.update_yaxes(autorange="reversed")
        ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="prov_sel", config={"displayModeBar": False})
    pilihan = pv.prov_name.tolist()
    klik = ev.selection.points[0]["y"] if ev and ev.selection and ev.selection.points else None
    with r:
        ada_kab = [p_ for p_ in pilihan if ((mis_kab.prov_name == p_) & (mis_kab.jenjang == jj)).any()]
        awal_prov = pilihan.index(ada_kab[0]) if ada_kab else 0       # default: provinsi teratas yang punya data kab/kota
        prov = st.selectbox("Provinsi", pilihan, index=pilihan.index(klik) if klik in pilihan else awal_prov)
        st.markdown(f'<p class="dek">Indonesia › <b>{prov}</b> › Kab/kota · klik batang di kiri atau pilih di sini</p>', unsafe_allow_html=True)
        kb = mis_kab[(mis_kab.prov_name == prov) & (mis_kab.jenjang == jj)].copy()
        kb["porsi_lowongan"] = kb.porsi_lowongan.fillna(0)
        kb["selisih"] = kb.porsi_penganggur_prov - kb.porsi_lowongan
        kb = kb.sort_values("selisih", ascending=False).head(8)
        if kb.empty:
            st.info("Belum ada kab/kota dengan minimal 50 lowongan di provinsi ini.")
        else:
            fig = go.Figure(go.Bar(y=kb.kabkota_name, x=kb.selisih, orientation="h",
                                   marker_color=[C["terakota"] if v > 0 else C["navy"] for v in kb.selisih],
                                   text=[("+" if v > 0 else "−") + fmt(abs(v), 1) for v in kb.selisih], textposition="outside",
                                   customdata=kb[["lowongan_total"]], hovertemplate="%{y}: %{x:.1f} poin, dari %{customdata[0]:,} lowongan<extra></extra>"))
            fig.add_vline(x=0, line_color=C["muted"])
            layout(fig, max(150, 80 + 34 * len(kb)), xaxis_title="poin persen (estimasi)")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if not pv.empty:
        top = pv.iloc[0]
        teks = (f"Untuk lulusan {JENJANG_LABEL[jj]}, kesenjangan terbesar ada di {top.prov_name}: {fmt(top.porsi_penganggur, 0)}% penganggur, "
                f"tetapi hanya {fmt(top.porsi_lowongan, 1)}% lowongan ({fmt(top.selisih_poin, 1)} poin).")
        if "sumber" in pv.columns and str(top.get("sumber", "")).startswith("estimasi"):
            teks += " Variasi antarprovinsi di sini berasal dari sebaran lowongan, karena porsi jenjang penganggur provinsi diestimasi dari porsi nasional."
        if not kb.empty:
            teks += f" Di {prov}, {kb.iloc[0].kabkota_name} paling timpang ({fmt(kb.iloc[0].selisih, 1)} poin)."
        catatan(teks + " Porsi jenjang penganggur memakai angka provinsi (atau estimasi nasional) karena BPS tidak merilisnya per kab/kota; "
                "provinsi dengan kurang dari 100 lowongan dan kab/kota dengan kurang dari 50 lowongan tidak ditampilkan.")

# ---------- Grafik 4: klaster ----------
with tab2:
    c1, c2 = st.columns([7, 5], gap="large")
    with c1:
        judul(4, f"{ {3: 'Tiga', 4: 'Empat', 5: 'Lima'}.get(len(m2p), len(m2p))} tipe kab/kota menurut model M2",
              f"Lowongan per 100 ribu angkatan kerja terhadap TPT; silhouette {fmt(ring.loc['M2', 'nilai'], 2)}")
        f = fitur.dropna(subset=["klaster"])
        fig = go.Figure()
        for kk, g in f.groupby("klaster"):
            fig.add_trace(go.Scatter(x=g.lowongan_per_100rb_ak, y=g.tpt, mode="markers", name=g.nama_klaster.iloc[0],
                                     marker=dict(size=8, color=KLASTER[int(kk)], opacity=0.8), text=g.kabkota_name,
                                     hovertemplate="%{text}<br>%{x:.1f} lowongan per 100 ribu AK<br>TPT %{y:.1f}%<extra></extra>"))
        fig.add_hline(y=tpt_nas, line_dash="dash", line_color=C["terakota"], annotation_text=f"TPT nasional {fmt(tpt_nas, 2)}%", annotation_position="top left")
        layout(fig, 420, xaxis_title="lowongan per 100 ribu angkatan kerja", yaxis_title="TPT (%)")
        fig.update_xaxes(type="log")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        hi, lo = m2p.loc[m2p.tpt_rata.idxmax()], m2p.loc[m2p.tpt_rata.idxmin()]
        catatan(f"TPT tertinggi ada di tipe \"{hi.nama_klaster}\" ({fmt(hi.tpt_rata)}%, median {fmt(hi.lowongan_per_100rb_ak)} lowongan per 100 ribu AK, {hi.n_kabkota} kab/kota); "
                f"terendah di \"{lo.nama_klaster}\" ({fmt(lo.tpt_rata)}%, {lo.n_kabkota} kab/kota). "
                + ("Lowongan yang rapat tidak otomatis berarti TPT rendah: pencari kerja ikut berkumpul di wilayah yang ramai lowongan."
                   if hi.lowongan_per_100rb_ak >= lo.lowongan_per_100rb_ak else "Wilayah dengan lowongan lebih rapat cenderung punya TPT lebih rendah."))
    with c2:
        st.markdown('<div class="kicker">Profil klaster</div>', unsafe_allow_html=True)
        for row in m2p.sort_values("klaster").itertuples():
            st.markdown(f'<div style="display:grid;grid-template-columns:14px 1fr auto;gap:10px;align-items:baseline;margin:10px 0">'
                        f'<span style="width:12px;height:12px;background:{KLASTER[int(row.klaster)]};display:inline-block"></span>'
                        f'<span><b>{row.nama_klaster}</b><br><span class="note">{row.n_kabkota} kab/kota · median {fmt(row.lowongan_per_100rb_ak)} lowongan per 100 ribu AK · '
                        f'{fmt(row.pct_perkotaan, 0)}% berstatus kota</span></span><b>{fmt(row.tpt_rata)}%</b></div>', unsafe_allow_html=True)

# ---------- Keterampilan ----------
with tab3:
    judul(5, "Keterampilan yang diminta bersama (M4)", "Aturan FP-Growth; angka kanan = lift. Hanya aturan dengan confidence ≥ 30%.")
    grp = st.radio("Kelompok", ["Menengah", "Tinggi"], horizontal=True, format_func=lambda x: "SMA/SMK" if x == "Menengah" else "Perguruan tinggi", label_visibility="collapsed")
    rr = m4[m4.kelompok == grp].head(10)
    if rr.empty:
        st.info("Belum ada aturan untuk kelompok ini.")
    else:
        lab = [wrap(f"{a} → {c}", 38) for a, c in zip(rr.antecedent, rr.consequent)]
        fig = go.Figure(go.Bar(y=lab, x=rr.lift, orientation="h", marker_color=C["teal"], text=[fmt(v, 1) for v in rr.lift], textposition="outside",
                               customdata=rr[["confidence", "support"]], hovertemplate="%{y}<br>lift %{x:.2f}, confidence %{customdata[0]:.0%}, support %{customdata[1]:.1%}<extra></extra>"))
        layout(fig, 70 + sum(22 + 17 * l.count("<br>") for l in lab) + 12 * len(lab), xaxis_title="lift")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        t = rr.iloc[0]
        catatan(f"Lowongan yang meminta {t.antecedent} {fmt(t.lift, 1)} kali lebih mungkin juga meminta {t.consequent} (confidence {fmt(100 * t.confidence, 0)}%). "
                "Pasangan seperti ini bisa menjadi paket pelatihan yang langsung menyambung ke lowongan.")

# ---------- Simulator M3 ----------
with tab4:
    judul(6, "Simulator M3: kapan sebuah kab/kota keluar dari risiko tinggi?", "Geser faktor; peluang dihitung ulang dari koefisien model. Simulasi, bukan prediksi.")
    f = fitur.dropna(subset=["peluang_tpt_tinggi"]).sort_values("kabkota_name")
    names = f.kabkota_name + ", " + f.prov_name
    default = int(names.str.startswith("Kab. Bogor").idxmax()) if names.str.startswith("Kab. Bogor").any() else f.index[0]
    pilih = st.selectbox("Kab/kota", names.tolist(), index=names.tolist().index(names.loc[default]))
    row = f.loc[names[names == pilih].index[0]]
    base = {k: float(row[k]) if not pd.isna(row.get(k)) else float(m3c.loc[k, "rata"]) for k in m3c.index if k not in ("_intercept", "is_kota")}
    base["is_kota"] = 1.0 if row["jenis"] == "Kota" else 0.0

    def prob(v):
        z = m3c.loc["_intercept", "koefisien"] + sum(m3c.loc[k, "koefisien"] * (v[k] - m3c.loc[k, "rata"]) / m3c.loc[k, "simpangan"] for k in v)
        return 1 / (1 + math.exp(-z))

    s1, s2, s3 = st.columns([1, 0.7, 1.1], gap="large")
    with s1:
        v = dict(base)
        v["lowongan_per_100rb_ak"] = st.slider("Lowongan per 100 ribu angkatan kerja", 0.0, float(max(50.0, round(base["lowongan_per_100rb_ak"] * 3))), float(round(base["lowongan_per_100rb_ak"], 1)), 0.5, format="%.1f")
        v["pct_lowongan_menengah"] = st.slider("Porsi lowongan SMA/SMK (%)", 0.0, 100.0, float(round(base["pct_lowongan_menengah"], 0)), 1.0, format="%.0f%%")
        if "pct_lowongan_tinggi" in base:
            v["pct_lowongan_tinggi"] = st.slider("Porsi lowongan diploma/sarjana (%)", 0.0, 100.0, float(round(base["pct_lowongan_tinggi"], 0)), 1.0, format="%.0f%%")
    p0, p1 = prob(base), prob(v)
    with s2:
        st.markdown(f'<div class="note">Peluang TPT di atas nasional</div><div style="font-family:Newsreader,serif;font-size:64px;line-height:1">{fmt(100 * p1, 0)}%</div>'
                    f'<div style="font-weight:700;color:{C["terakota"] if p1 >= 0.5 else C["navy"]}">{"Risiko tinggi" if p1 >= 0.5 else "Risiko rendah"}</div>'
                    f'<div class="note">aktual {fmt(100 * p0, 0)}%, berubah {fmt(100 * (p1 - p0), 0)} poin</div>', unsafe_allow_html=True)
    with s3:
        parts = {}
        for kname, lab in [("lowongan_per_100rb_ak", "Lowongan per 100 ribu AK"), ("pct_lowongan_menengah", "Porsi lowongan SMA/SMK"), ("pct_lowongan_tinggi", "Porsi lowongan diploma/sarjana")]:
            if kname not in v:
                continue
            tmp = dict(base)
            tmp[kname] = v[kname]
            parts[lab] = 100 * (prob(tmp) - p0)
        st.markdown('<div class="note">Penyumbang perubahan peluang (poin persen)</div>', unsafe_allow_html=True)
        nilai = [("+" if x > 0.05 else "−" if x < -0.05 else "") + fmt(abs(x), 1) for x in parts.values()]
        fig = go.Figure(go.Bar(y=[f"{wrap(k, 16)}<br><b>{n}</b>" for k, n in zip(parts, nilai)], x=list(parts.values()), orientation="h",
                               marker_color=[C["terakota"] if x > 0 else C["navy"] for x in parts.values()],
                               hovertemplate="%{x:.1f} poin<extra></extra>"))
        lim = max([1.0] + [abs(x) for x in parts.values()]) * 1.15
        layout(fig, 230, xaxis_title="poin persen", xaxis_range=[-lim, lim], xaxis_nticks=5, xaxis_tickformat=",.1f")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    catatan(f"{pilih}: {row['alasan']}. Model belajar dari pola antar-kab/kota (ROC-AUC {fmt(ring.loc['M3', 'nilai'], 2)}); hasil simulasi menunjukkan arah, bukan janji angka.")

# ---------- Kualitas data ----------
with tab5:
    st.markdown('<div class="kicker">Assessing dan cleaning</div>', unsafe_allow_html=True)
    st.markdown("### Dari data mentah ke data siap analisis")
    rk = EXPORT / "ringkasan_pembersihan.csv"
    if rk.exists():
        r = pd.read_csv(rk)
        fig = go.Figure(go.Bar(y=r.langkah, x=r.terbuang, orientation="h", marker_color=C["navy"], text=[fmt(v, 0) for v in r.terbuang], textposition="outside"))
        layout(fig, 60 + 44 * len(r), xaxis_title="baris terbuang")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        catatan(f"Dari {fmt(r.sebelum.iloc[0], 0)} baris hasil crawling, {fmt(r.sesudah.iloc[-1], 0)} lowongan lolos ke data warehouse "
                f"({fmt(100 * r.sesudah.iloc[-1] / r.sebelum.iloc[0], 0)}%). Langkah terbesar: {r.loc[r.terbuang.idxmax(), 'langkah'].lower()}.")
        lp = EXPORT / "laporan_kualitas.md"
        if lp.exists():
            with st.expander("Laporan kualitas data lengkap"):
                st.markdown(lp.read_text(encoding="utf-8"))
    else:
        st.info("Jalankan analysis/assess_clean.py lalu tools/export_mart.py untuk menampilkan laporan ini.")

st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
st.markdown('<p class="note">Sumber: BPS (Sakernas Agustus 2025, WebAPI) dan lowongan Karirhub Kemnaker (diambil 29 Des 2026), diolah di data warehouse PostgreSQL. '
            'Lowongan dari Kalibrr dikecualikan.</p>', unsafe_allow_html=True)
