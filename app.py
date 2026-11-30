"""
app.py - HotelGuard: Analisis Faktor Pembatalan Reservasi Hotel (Streamlit)
Jalankan :  streamlit run app.py
Prasyarat:  python run_experiment.py --tune   (membuat folder artifacts/)

Semua input ada di sidebar. Setiap perubahan langsung menghitung ulang probabilitas
batal, gauge, pendorong risiko, kurva sensitivitas, dan peta risiko.
"""
import io
import datetime as dt
import json
import math
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import hotel_pipeline as hp

ART = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="HotelGuard - Prediksi Pembatalan", page_icon="🏨", layout="wide")

BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#6b7280"
GREEN, AMBER, RED = "#16a34a", "#d97706", "#dc2626"
try:
    DARK = st.context.theme.type == "dark"
except Exception:
    DARK = False
TXT = "#e5e7eb" if DARK else "#1f2937"
GRID = "#ffffff22" if DARK else "#00000014"

# ------------------------------------------------------------------ gaya (CSS)
st.markdown("""<style>
@property --n{syntax:'<integer>';inherits:false;initial-value:0}
.block-container{padding-top:1.6rem;max-width:1280px}
.hero{background:linear-gradient(120deg,#0f766e 0%,#0ea5a4 45%,#2563eb 100%);color:#fff;border-radius:24px;padding:22px 28px;margin-bottom:18px;box-shadow:0 14px 36px rgba(15,118,110,.28)}
.ttl{font-size:1.9rem;font-weight:800;letter-spacing:-.5px;line-height:1.2}
.hero p{margin:4px 0 0;opacity:.9;font-size:.92rem}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;margin-top:16px}
.kpi{background:rgba(255,255,255,.15);border-radius:14px;padding:10px 14px}
.kpi b{display:block;font-size:1.35rem}.kpi span{font-size:.75rem;opacity:.9}
.card{border:1px solid rgba(128,128,128,.22);background:rgba(128,128,128,.07);border-radius:20px;padding:16px 20px;margin-bottom:14px}
.card h4{margin:0 0 10px;font-size:.95rem}
.stat{text-align:center}.stat b{display:block;font-size:1.5rem}.stat span{font-size:.78rem;opacity:.7}
.gauge{text-align:center}.gauge svg{width:100%;max-width:340px}
.arc{animation:fill 1.1s cubic-bezier(.2,.8,.2,1)}
@keyframes fill{from{stroke-dashoffset:251.3}}
.pct{font-size:3.4rem;font-weight:800;letter-spacing:-2px;margin-top:-52px;margin-bottom:6px;counter-reset:n var(--n);animation:cnt 1.1s ease-out}
.pct::after{content:counter(n) "%"}
@keyframes cnt{from{--n:0}}
.tag{display:inline-block;color:#fff;font-weight:800;font-size:.8rem;padding:5px 16px;border-radius:99px;letter-spacing:.5px}
.rec{border-left:5px solid;border-radius:12px;padding:12px 16px;font-size:.9rem;background:rgba(128,128,128,.08);margin-bottom:14px}
.mrow{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:14px}
.mc{border:1px solid rgba(128,128,128,.22);border-radius:18px;padding:14px 16px;background:rgba(128,128,128,.07)}
.mc small{opacity:.7}.mc b{display:block;font-size:1.9rem;letter-spacing:-1px}
.mbar{height:8px;border-radius:9px;background:rgba(128,128,128,.22);overflow:hidden;margin:6px 0}
.mbar i{display:block;height:100%;border-radius:9px;animation:grow 1s ease-out}
@keyframes grow{from{width:0!important}}
.drv{display:grid;grid-template-columns:minmax(120px,1.2fr) 1.6fr 58px;gap:10px;align-items:center;margin:8px 0;font-size:.85rem}
.drv small{opacity:.6}.dt{height:11px;border-radius:9px;background:rgba(128,128,128,.2);overflow:hidden}
.dt i{display:block;height:100%;border-radius:9px;animation:grow .9s ease-out}
.drv b{text-align:right}
section[data-testid="stSidebar"]{border-right:1px solid rgba(128,128,128,.2)}
button[data-baseweb="tab"]{font-weight:700}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ muat artefak
@st.cache_resource
def load_models():
    models = {}
    candidates = {
        "Random Forest": ["model_rf.joblib", "rf.joblib", "rf_pipeline.joblib"],
        "XGBoost": ["model_xgb.joblib", "xgb.joblib", "xgb_pipeline.joblib"],
    }
    for label, names in candidates.items():
        for name in names:
            p = ART / name
            if p.exists():
                models[label] = joblib.load(p)
                break
    return models


@st.cache_data
def load_artifacts():
    metrics = json.loads((ART / "metrics.json").read_text())
    report = json.loads((ART / "cleaning_report.json").read_text())
    roc = json.loads((ART / "roc_curves.json").read_text())
    fi = pd.read_csv(ART / "feature_importance.csv", index_col=0)
    return metrics, report, roc, fi


@st.cache_data
def load_clean():
    return pd.read_csv(ART / "clean_data.csv.gz")


if not (ART / "metrics.json").exists():
    st.error("Folder `artifacts/` belum ada. Jalankan `python run_experiment.py --tune` terlebih dahulu.")
    st.stop()

models = load_models()
if not models:
    st.error("File model (.joblib) tidak ditemukan di folder `artifacts/`.")
    st.stop()
metrics, report, roc, fi = load_artifacts()
data = load_clean()


# ------------------------------------------------------------------ helper tampilan
def fmt(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def level(p, thr):
    if p >= thr:
        return "BERISIKO BATAL", RED, "Pertimbangkan meminta deposit, kirim konfirmasi ulang 7 hari sebelum kedatangan, atau masukkan ke perhitungan kuota overbooking."
    if p >= thr * 0.6:
        return "WASPADA", AMBER, "Pantau reservasi ini dan kirim pengingat ringan kepada tamu menjelang kedatangan."
    return "RISIKO RENDAH", GREEN, "Reservasi tergolong aman, tidak perlu tindakan khusus."


def gauge(p, thr, color, label):
    a = math.pi * (1 - thr)
    x1, y1 = 100 + 66 * math.cos(a), 100 - 66 * math.sin(a)
    x2, y2 = 100 + 94 * math.cos(a), 100 - 94 * math.sin(a)
    return (
        '<div class="card gauge"><svg viewBox="0 0 200 112">'
        '<path d="M20 100A80 80 0 0 1 180 100" fill="none" stroke="rgba(128,128,128,.25)" stroke-width="16" stroke-linecap="round"/>'
        f'<path class="arc" d="M20 100A80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="16" '
        f'stroke-linecap="round" stroke-dasharray="251.3" style="stroke-dashoffset:{251.3 * (1 - p):.1f}"/>'
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="currentColor" stroke-width="2.5"/></svg>'
        f'<div class="pct" style="--n:{round(p * 100)};color:{color}"></div>'
        f'<span class="tag" style="background:{color}">{label}</span>'
        f'<div style="font-size:.72rem;opacity:.6;margin-top:8px">Garis = ambang klasifikasi ({fmt(thr * 100, 0)}%)</div></div>')


def stat_cards(items):
    cols = st.columns(len(items))
    for c, (lab, val) in zip(cols, items):
        c.markdown(f'<div class="card stat"><b>{val}</b><span>{lab}</span></div>', unsafe_allow_html=True)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TXT, labelsize=8)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)
    ax.set_facecolor("none")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)


def newfig(w, h, **kw):
    fig, ax = plt.subplots(figsize=(w, h), **kw)
    fig.patch.set_alpha(0)
    return fig, ax


def show(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, bbox_inches="tight", dpi=150)
    buf.seek(0)
    st.image(buf)
    plt.close(fig)


# ------------------------------------------------------------------ state & sidebar (input)
D = dict(hotel="City Hotel", arrival_date=dt.date(2026, 7, 15), lead_time=90,
         stays_in_weekend_nights=1, stays_in_week_nights=2, adr=100.0, adults=2, children=0, babies=0,
         meal="BB", country="PRT", reserved_room_type="A", market_segment="Online TA",
         distribution_channel="TA/TO", deposit_type="No Deposit", customer_type="Transient",
         is_repeated_guest=False, has_agent=True, previous_cancellations=0,
         previous_bookings_not_canceled=0, booking_changes=0, days_in_waiting_list=0,
         required_car_parking_spaces=0, total_of_special_requests=0)
for k, v in D.items():
    st.session_state.setdefault(k, v)

PRESETS = {
    "✅ Tamu loyal": dict(lead_time=7, market_segment="Direct", distribution_channel="Direct", has_agent=False,
                          total_of_special_requests=3, required_car_parking_spaces=1, is_repeated_guest=True,
                          previous_bookings_not_canceled=3, booking_changes=1, adr=85.0),
    "⚠️ OTA lead time panjang": dict(lead_time=280, market_segment="Online TA", total_of_special_requests=0, adr=130.0),
    "💳 Non Refund": dict(deposit_type="Non Refund", lead_time=150, previous_cancellations=1),
    "↩️ Reset": {},
}


def apply_preset(d):
    st.session_state.update({**D, **d})


sb = st.sidebar
sb.markdown("## 🎛️ Simulator Reservasi")
sb.caption("Ubah nilai apa pun, hasil di halaman utama langsung bergerak.")
pc = sb.columns(2)
for i, (name, d) in enumerate(PRESETS.items()):
    pc[i % 2].button(name, on_click=apply_preset, args=(d,), use_container_width=True, key=f"pre{i}")

with sb.expander("🛏️ Menginap", expanded=True):
    st.selectbox("Jenis hotel", ["City Hotel", "Resort Hotel"], key="hotel")
    st.date_input("Tanggal kedatangan", key="arrival_date")
    st.slider("Lead time (hari)", 0, 700, key="lead_time")
    st.number_input("Malam akhir pekan", 0, 20, key="stays_in_weekend_nights")
    st.number_input("Malam hari kerja", 0, 40, key="stays_in_week_nights")
    st.number_input("ADR / tarif per malam (EUR)", 0.0, 1000.0, step=5.0, key="adr")
with sb.expander("👨‍👩‍👧 Tamu"):
    st.number_input("Dewasa", 0, 10, key="adults")
    st.number_input("Anak", 0, 10, key="children")
    st.number_input("Bayi", 0, 10, key="babies")
    st.text_input("Kode negara (ISO-3, mis. PRT, GBR, IDN)", key="country")
    st.checkbox("Tamu berulang", key="is_repeated_guest")
with sb.expander("📦 Pemesanan"):
    st.selectbox("Segmen pasar", ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate",
                                  "Complementary", "Aviation"], key="market_segment")
    st.selectbox("Kanal distribusi", ["TA/TO", "Direct", "Corporate", "GDS"], key="distribution_channel")
    st.selectbox("Tipe deposit", ["No Deposit", "Non Refund", "Refundable"], key="deposit_type")
    st.selectbox("Tipe pelanggan", ["Transient", "Transient-Party", "Contract", "Group"], key="customer_type")
    st.selectbox("Paket makan", ["BB", "HB", "FB", "SC", "Undefined"], key="meal")
    st.selectbox("Tipe kamar dipesan", list("ABCDEFGHLP"), key="reserved_room_type")
    st.checkbox("Dipesan melalui agen", key="has_agent")
with sb.expander("📝 Riwayat & permintaan"):
    st.number_input("Riwayat pembatalan", 0, 30, key="previous_cancellations")
    st.number_input("Riwayat booking tidak batal", 0, 80, key="previous_bookings_not_canceled")
    st.number_input("Perubahan booking", 0, 20, key="booking_changes")
    st.number_input("Hari daftar tunggu", 0, 400, key="days_in_waiting_list")
    st.number_input("Permintaan parkir", 0, 8, key="required_car_parking_spaces")
    st.slider("Jumlah permintaan khusus", 0, 5, key="total_of_special_requests")

sb.divider()
names = list(models)
opts = names + (["Rata-rata kedua model"] if len(names) > 1 else [])
choice = sb.radio("Model utama", opts)
thr = sb.slider("Ambang klasifikasi 'batal'", 0.10, 0.90, 0.50, 0.05)

P = {k: st.session_state[k] for k in D}


# ------------------------------------------------------------------ mesin prediksi
def raw_row(p):
    d = dict(p)
    arr = pd.Timestamp(d.pop("arrival_date"))
    d["arrival_date_month"] = hp.MONTHS[arr.month - 1]
    d["arrival_date_week_number"] = int(arr.isocalendar().week)
    d["country"] = (str(d["country"]).strip().upper() or "Unknown")
    d["is_repeated_guest"] = int(d["is_repeated_guest"])
    d["has_agent"] = int(d["has_agent"])
    return d


def predict_all(rows):
    X = hp.add_features(pd.DataFrame(rows))[hp.FEATURES]
    return {n: m.predict_proba(X)[:, 1] for n, m in models.items()}


def combine(pr):
    return np.mean([pr[n] for n in names], axis=0) if choice.startswith("Rata") else pr[choice]


cur = predict_all([raw_row(P)])
p = float(combine(cur)[0])
lab, col, rec = level(p, thr)

# pendorong risiko: bandingkan dengan nilai tipikal dataset (median / modus)
FACTORS = [f for f in ["lead_time", "market_segment", "deposit_type", "country", "previous_cancellations",
                       "total_of_special_requests", "required_car_parking_spaces", "booking_changes", "adr",
                       "customer_type", "hotel", "is_repeated_guest", "distribution_channel",
                       "days_in_waiting_list"] if f in data.columns]


@st.cache_data
def references():
    out = {}
    for f in FACTORS:
        s = data[f]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            out[f] = float(s.median())
        else:
            modes = s.mode()
            out[f] = modes.iloc[0] if not modes.empty else ""
    return out


REF = references()
var_rows = []
for f in FACTORS:
    q = dict(P)
    q[f] = REF[f]
    var_rows.append(raw_row(q))
pv = combine(predict_all(var_rows))
drivers = []
for f, v in zip(FACTORS, pv):
    if P[f] == REF[f]:
        continue
    d = p - float(v)
    if abs(d) >= 0.003:
        shown = fmt(P[f], 0) if isinstance(P[f], float) and f != "adr" else str(P[f])
        drivers.append((hp.LABELS_ID.get(f, f), shown, d))
drivers = sorted(drivers, key=lambda x: -abs(x[2]))[:8]

# ------------------------------------------------------------------ header
st.markdown(
    '<div class="hero"><div class="ttl">🏨 HotelGuard</div>'
    '<p>Analisis faktor pembatalan reservasi hotel dengan Random Forest &amp; XGBoost, Hotel Booking Demand Dataset.</p>'
    f'<div class="kpis"><div class="kpi"><b>{report["rows_clean"]:,}</b><span>reservasi bersih</span></div>'
    f'<div class="kpi"><b>{report["cancel_rate_pct"]}%</b><span>tingkat pembatalan</span></div>'
    + "".join(f'<div class="kpi"><b>{fmt(m["roc_auc"], 4)}</b><span>ROC-AUC {n}</span></div>'
              for n, m in metrics["test"].items())
    + '</div></div>', unsafe_allow_html=True)

tab_pred, tab_data, tab_eval = st.tabs(["🔮 Prediksi", "📊 Data", "📈 Evaluasi"])

# ------------------------------------------------------------------ tab prediksi
with tab_pred:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown(gauge(p, thr, col, lab), unsafe_allow_html=True)
        st.markdown(f'<div class="rec" style="border-color:{col}"><b>Rekomendasi:</b> {rec}</div>',
                    unsafe_allow_html=True)
    with right:
        cards = ""
        for n in names:
            pn = float(cur[n][0])
            cn = level(pn, thr)[1]
            cards += (f'<div class="mc"><small>{n}</small><b style="color:{cn}">{fmt(pn * 100)}%</b>'
                      f'<div class="mbar"><i style="width:{pn * 100:.0f}%;background:{cn}"></i></div>'
                      f'<small>{"⚠️ berisiko batal" if pn >= thr else "✅ cenderung dipertahankan"}</small></div>')
        st.markdown(f'<div class="mrow">{cards}</div>', unsafe_allow_html=True)

        if drivers:
            mx = max(abs(d) for _, _, d in drivers)
            rows_html = "".join(
                f'<div class="drv"><span>{l}<small> · {v}</small></span>'
                f'<div class="dt"><i style="width:{abs(d) / mx * 100:.0f}%;background:{RED if d > 0 else GREEN}"></i></div>'
                f'<b style="color:{RED if d > 0 else GREEN}">{"+" if d > 0 else "−"}{fmt(abs(d) * 100)}</b></div>'
                for l, v, d in drivers)
            st.markdown('<div class="card"><h4>🔎 Pendorong risiko</h4>'
                        '<div style="font-size:.75rem;opacity:.65;margin-bottom:6px">Selisih poin persen dibanding bila faktor '
                        'itu bernilai tipikal. Merah menaikkan, hijau menurunkan peluang batal.</div>'
                        f'{rows_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="card">Reservasi ini mendekati profil tipikal, tidak ada faktor yang menonjol.</div>',
                        unsafe_allow_html=True)

    if (P["adults"] + P["children"] + P["babies"]) == 0:
        st.warning("Jumlah tamu 0, data seperti ini dibuang pada tahap pembersihan.")

    st.markdown("#### Bagaimana risiko berubah?")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        sweeps = {"lead_time": np.arange(0, 701, 20), "adr": np.arange(0, 401, 10),
                  "total_of_special_requests": np.arange(0, 6), "booking_changes": np.arange(0, 11)}
        var = st.selectbox("Kurva sensitivitas untuk", list(sweeps), format_func=lambda x: hp.LABELS_ID.get(x, x))
        xs = sweeps[var]
        rows = []
        for v in xs:
            q = dict(P)
            q[var] = float(v) if var == "adr" else int(v)
            rows.append(raw_row(q))
        pr = predict_all(rows)
        fig, ax = newfig(5.6, 3.5)
        for n, c, ls in zip(names, [BLUE, ORANGE], ["-", "--"]):
            ax.plot(xs, pr[n] * 100, color=c, ls=ls, lw=2, label=n, marker="o" if len(xs) < 12 else None, ms=4)
        ax.axhline(thr * 100, color=GRAY, ls=":", lw=1)
        ax.axvline(P[var], color=col, lw=1.5, alpha=.8)
        ax.scatter([P[var]], [p * 100], color=col, s=70, zorder=5, edgecolor="white")
        ax.set_xlabel(hp.LABELS_ID.get(var, var))
        ax.set_ylabel("Probabilitas batal (%)")
        ax.set_ylim(0, 100)
        ax.legend(frameon=False, labelcolor=TXT, fontsize=8)
        style(ax)
        show(fig)
    with c2:
        st.markdown("**Peta risiko: lead time × ADR**")
        lg, ag = np.linspace(0, 600, 16), np.linspace(30, 250, 12)
        rows = []
        for a in ag:
            for l in lg:
                q = dict(P)
                q["lead_time"], q["adr"] = int(l), float(a)
                rows.append(raw_row(q))
        Z = combine(predict_all(rows)).reshape(len(ag), len(lg)) * 100
        fig, ax = newfig(5.6, 3.5)
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=100,
                       extent=[0, 600, 30, 250])
        ax.scatter([min(P["lead_time"], 600)], [min(max(P["adr"], 30), 250)], color="white", edgecolor="black",
                   s=110, zorder=5)
        ax.set_xlabel("Lead time (hari)")
        ax.set_ylabel("ADR (EUR)")
        cb = fig.colorbar(im, ax=ax)
        cb.ax.tick_params(colors=TXT, labelsize=8)
        style(ax)
        ax.grid(False)
        show(fig)
    st.caption("Catatan: tipe deposit 'Non Refund' pada dataset ini berasosiasi sangat kuat dengan pembatalan "
               "(lihat tab Data); interpretasikan sebagai pola data, bukan sebab-akibat. Seluruh hasil adalah asosiasi, "
               "bukan jaminan.")

# ------------------------------------------------------------------ tab data
with tab_data:
    st.subheader("Laporan pembersihan data")
    stat_cards([("Data mentah", f"{report['rows_raw']:,}"), ("Data bersih", f"{report['rows_clean']:,}"),
                ("Duplikat dihapus", f"{report['duplicates_removed']:,}"),
                ("Tingkat pembatalan", f"{report['cancel_rate_pct']}%")])
    st.write(
        f"- Kolom bocor dibuang: `{', '.join(hp.LEAKAGE_COLUMNS)}`; kolom pasca-pemesanan: "
        f"`{', '.join(hp.POST_BOOKING_COLUMNS)}`\n"
        f"- `company` kosong {report['company_missing_pct']}% → dibuang; `agent` → fitur biner `has_agent`\n"
        f"- Tamu 0 orang dihapus: {report['zero_guest_removed']}; ADR tidak valid dihapus: {report['invalid_adr_removed']}\n"
        f"- Pembagian data: latih {report['n_train']:,} / uji {report['n_test']:,} (stratified 80:20)")
    st.dataframe(data.head(200), width='stretch', height=240)

    st.subheader("Tingkat pembatalan per faktor")
    feat = st.selectbox("Pilih faktor", [f for f in hp.CATEGORICAL if f != "country"] +
                        ["lead_time", "previous_cancellations", "total_of_special_requests",
                         "booking_changes", "adr"], format_func=lambda x: hp.LABELS_ID.get(x, x))
    d2 = data.copy()
    if d2[feat].dtype != object and d2[feat].nunique() > 12:
        d2[feat] = pd.qcut(d2[feat], 8, duplicates="drop").astype(str)
    g = d2.groupby(feat)[hp.TARGET].agg(["mean", "size"]).reset_index()
    g["mean"] *= 100
    fig, ax = newfig(8, 3.4)
    ax.bar(g[feat].astype(str), g["mean"], width=0.62,
           color=[ORANGE if v > report["cancel_rate_pct"] else BLUE for v in g["mean"]])
    ax.axhline(report["cancel_rate_pct"], color=GRAY, ls="--", lw=1, label="Rata-rata keseluruhan")
    ax.set_ylabel("Tingkat batal (%)")
    ax.legend(frameon=False, labelcolor=TXT)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    style(ax)
    show(fig)
    st.dataframe(g.rename(columns={"mean": "Tingkat batal (%)", "size": "Jumlah"}).round(2), width='stretch')

# ------------------------------------------------------------------ tab evaluasi
with tab_eval:
    st.subheader("Kinerja model pada data uji")
    rows = [{"Model": n, "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
             "F1": m["f1"], "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"]} for n, m in metrics["test"].items()]
    st.dataframe(pd.DataFrame(rows).set_index("Model").round(4), width='stretch')
    st.write("**Cross-validation (data latih):**")
    st.dataframe(pd.DataFrame({m: {k: f"{v['mean']:.4f} ± {v['std']:.4f}" for k, v in d.items()}
                               for m, d in metrics["cv"].items()}).T, width='stretch')
    mc = metrics["mcnemar"]
    st.caption(f"Uji McNemar RF vs XGBoost: p = {mc['p_value']:.4g} "
               f"(hanya RF benar: {mc['a_only_correct']}, hanya XGB benar: {mc['b_only_correct']}). "
               f"Hyperparameter: {metrics['best_params'] or 'default'}")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = newfig(4.8, 4)
        for (n, c), ls in zip([("Random Forest", BLUE), ("XGBoost", ORANGE)], ["-", "--"]):
            ax.plot(roc[n]["fpr"], roc[n]["tpr"], color=c, ls=ls, lw=2,
                    label=f"{n} (AUC {metrics['test'][n]['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls=":")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(frameon=False, loc="lower right", labelcolor=TXT)
        style(ax)
        show(fig)
    with c2:
        sel = st.radio("Confusion matrix", ["Random Forest", "XGBoost"], horizontal=True)
        m = metrics["test"][sel]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig, ax = newfig(4.4, 3.5)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Tidak batal", "Batal"])
        ax.set_yticks([0, 1], ["Tidak batal", "Batal"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        style(ax)
        ax.grid(False)
        show(fig)

    st.subheader("Faktor yang paling memengaruhi pembatalan")
    kind = st.radio("Metode", ["Permutation importance (penurunan ROC-AUC)", "Importance bawaan model"],
                    horizontal=True)
    topn = st.slider("Tampilkan N teratas", 5, 20, 10)
    pref = "perm" if kind.startswith("Perm") else "builtin"
    fig, axes = newfig(10, 0.38 * topn + 1, nrows=1, ncols=2)
    for ax, key, name, c in zip(axes, ["rf", "xgb"], ["Random Forest", "XGBoost"], [BLUE, ORANGE]):
        s = fi[f"{pref}_{key}"].sort_values(ascending=False).head(topn)[::-1]
        ax.barh([hp.LABELS_ID.get(i, i) for i in s.index], s.values, color=c, height=0.6)
        ax.set_title(name, fontsize=10)
        style(ax)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.grid(axis="y", visible=False)
    plt.tight_layout()
    show(fig)