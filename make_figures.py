"""make_figures.py - membuat Gambar 1-4 untuk jurnal dari folder artifacts/ (300 dpi)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import hotel_pipeline as hp

ART, OUT = Path("artifacts"), Path("figures")
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK = "#0072B2", "#D55E00", "#8a8f98", "#1f2937"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
rep = json.loads((ART / "cleaning_report.json").read_text())
met = json.loads((ART / "metrics.json").read_text())
roc = json.loads((ART / "roc_curves.json").read_text())
fi = pd.read_csv(ART / "feature_importance.csv", index_col=0)
data = pd.read_csv(ART / "clean_data.csv.gz")


def idn(n):
    return f"{n:,}".replace(",", ".")


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------- Gambar 1: alur penelitian ----------------
steps = [
    ("1. Akuisisi data", f"Hotel Booking Demand\n{idn(rep['rows_raw'])} baris, {rep['cols_raw']} atribut"),
    ("2. Pembersihan data", f"Hapus duplikat & kolom bocor,\nimputasi, validasi → {idn(rep['rows_clean'])} baris"),
    ("3. Rekayasa fitur", f"{len(hp.FEATURES)} fitur (one-hot + turunan)"),
    ("4. Pembagian data", f"Stratified 80:20\nlatih {idn(rep['n_train'])} / uji {idn(rep['n_test'])}"),
    ("5. Pemodelan", "Random Forest & XGBoost\nRandomizedSearchCV + 5-fold CV"),
    ("6. Evaluasi & analisis faktor", "Accuracy, F1, ROC-AUC, McNemar,\npermutation importance"),
    ("7. Implementasi web", "Aplikasi Streamlit\n(Prediksi, Data, Evaluasi)"),
]
fig, ax = plt.subplots(figsize=(2.92, 3.4))
ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) * 10); ax.axis("off")
for i, (t, s) in enumerate(steps):
    y = (len(steps) - 1 - i) * 10 + 1
    ax.add_patch(FancyBboxPatch((0.4, y), 9.2, 6.6, boxstyle="round,pad=0.02,rounding_size=0.6",
                                fc="#eaf3fa", ec=BLUE, lw=0.8))
    ax.text(5, y + 5.4, t, ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
    ax.text(5, y + 2.2, s, ha="center", va="center", fontsize=5.4, color=INK, linespacing=1.15)
    if i < len(steps) - 1:
        ax.add_patch(FancyArrowPatch((5, y - 0.1), (5, y - 2.9), arrowstyle="-|>", mutation_scale=6,
                                     color=GRAY, lw=0.8))
save(fig, "gambar1_alur.png")

# ---------------- Gambar 2: tingkat batal per faktor ----------------
d = data.copy()
d["lead_bin"] = pd.cut(d["lead_time"], [-1, 7, 30, 90, 180, 800],
                       labels=["0–7", "8–30", "31–90", "91–180", ">180"])
d["prev"] = np.where(d["previous_cancellations"] > 0, "≥1", "0")
panels = [("deposit_type", "Tipe deposit"), ("market_segment", "Segmen pasar"),
          ("lead_bin", "Lead time (hari)"), ("prev", "Riwayat pembatalan")]
fig, axes = plt.subplots(2, 2, figsize=(2.92, 3.3))
for ax, (col, ttl) in zip(axes.ravel(), panels):
    g = d.groupby(col, observed=True)[hp.TARGET].mean().mul(100)
    if col == "market_segment":
        top5 = d["market_segment"].value_counts().head(5).index
        g = g.loc[top5].sort_values(ascending=False)
    ax.bar(range(len(g)), g.values, color=BLUE, width=0.62)
    ax.axhline(rep["cancel_rate_pct"], color=ORANGE, lw=0.8, ls="--")
    ax.set_xticks(range(len(g)), [str(i).replace("Non Refund", "Non-\nrefund").replace("No Deposit", "No\ndeposit")
                                  .replace("Refundable", "Refund-\nable").replace("Offline TA/TO", "Offline")
                                  .replace("Complementary", "Compl.").replace("Corporate", "Corp.")
                                  .replace("Online TA", "Online") for i in g.index],
                  fontsize=5.2, rotation=0 if len(g) <= 3 else 35, ha="center" if len(g) <= 3 else "right")
    ax.set_title(ttl, fontsize=6.5, fontweight="bold", loc="left")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="y", labelsize=5.5)
    for i, v in enumerate(g.values):
        ax.text(i, v + 2, f"{v:.0f}", ha="center", fontsize=5.2)
axes[0, 0].set_ylabel("Tingkat batal (%)")
axes[1, 0].set_ylabel("Tingkat batal (%)")
fig.text(0.5, -0.01, f"Garis putus-putus oranye = rata-rata keseluruhan ({rep['cancel_rate_pct']}%)",
         ha="center", fontsize=5.5, color=INK)
fig.tight_layout()
save(fig, "gambar2_eda.png")

# ---------------- Gambar 3: kurva ROC ----------------
fig, ax = plt.subplots(figsize=(2.92, 2.5))
for n, c, ls in [("Random Forest", BLUE, "-"), ("XGBoost", ORANGE, "--")]:
    ax.plot(roc[n]["fpr"], roc[n]["tpr"], color=c, ls=ls, lw=1.3,
            label=f"{n} (AUC = {met['test'][n]['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls=":", label="Acak (AUC = 0,500)")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.legend(frameon=False, loc="lower right", fontsize=5.6)
ax.set_aspect("equal")
save(fig, "gambar3_roc.png")

# ---------------- Gambar 4: permutation importance ----------------
imp = fi[["perm_rf", "perm_xgb"]].copy()
imp["mean"] = imp.mean(axis=1)
top = imp.sort_values("mean", ascending=False).head(8)[::-1]
fig, ax = plt.subplots(figsize=(2.92, 2.9))
y = np.arange(len(top))
ax.barh(y + 0.19, top["perm_rf"], height=0.36, color=BLUE, label="Random Forest")
ax.barh(y - 0.19, top["perm_xgb"], height=0.36, color=ORANGE, hatch="////", edgecolor="white",
        lw=0, label="XGBoost")
ax.set_yticks(y, [hp.LABELS_ID.get(i, i) for i in top.index], fontsize=5.8)
ax.set_xlabel("Penurunan ROC-AUC setelah permutasi")
ax.legend(frameon=False, fontsize=5.8, loc="lower right")
save(fig, "gambar4_importance.png")
print("OK ->", sorted(p.name for p in OUT.iterdir()))
