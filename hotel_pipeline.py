"""
hotel_pipeline.py
=================
Modul inti penelitian: pembersihan data, rekayasa fitur, model, dan evaluasi.

Modul ini DIPAKAI BERSAMA oleh notebook/Colab, skrip CLI (run_experiment.py),
pengujian otomatis (tests/) dan aplikasi Streamlit (app.py), sehingga seluruh
transformasi data identik di semua tempat.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

RANDOM_STATE = 42
TARGET = "is_canceled"

# Kolom yang BOCOR (leakage): baru diketahui setelah status akhir reservasi.
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date"]
# Kolom yang ditetapkan setelah pemesanan (dapat dipengaruhi pembatalan).
POST_BOOKING_COLUMNS = ["assigned_room_type"]
# Kolom dibuang karena kardinalitas tinggi / terlalu banyak kosong / tidak relevan.
DROPPED_COLUMNS = ["agent", "company", "arrival_date_year", "arrival_date_day_of_month"]

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

CATEGORICAL = ["hotel", "arrival_date_month", "meal", "country", "market_segment",
               "distribution_channel", "reserved_room_type", "deposit_type",
               "customer_type"]
NUMERIC = ["lead_time", "arrival_date_week_number", "stays_in_weekend_nights",
           "stays_in_week_nights", "adults", "children", "babies",
           "is_repeated_guest", "previous_cancellations",
           "previous_bookings_not_canceled", "booking_changes",
           "days_in_waiting_list", "adr", "required_car_parking_spaces",
           "total_of_special_requests",
           # fitur turunan
           "total_nights", "total_guests", "is_family", "has_agent"]
FEATURES = CATEGORICAL + NUMERIC

# Nama tampilan (Indonesia) untuk laporan & grafik
LABELS_ID = {
    "hotel": "Jenis hotel", "arrival_date_month": "Bulan kedatangan",
    "meal": "Paket makan", "country": "Negara asal tamu",
    "market_segment": "Segmen pasar", "distribution_channel": "Kanal distribusi",
    "reserved_room_type": "Tipe kamar dipesan", "deposit_type": "Tipe deposit",
    "customer_type": "Tipe pelanggan", "lead_time": "Lead time (hari)",
    "arrival_date_week_number": "Minggu kedatangan",
    "stays_in_weekend_nights": "Malam akhir pekan",
    "stays_in_week_nights": "Malam hari kerja", "adults": "Jumlah dewasa",
    "children": "Jumlah anak", "babies": "Jumlah bayi",
    "is_repeated_guest": "Tamu berulang",
    "previous_cancellations": "Riwayat pembatalan",
    "previous_bookings_not_canceled": "Riwayat booking tidak batal",
    "booking_changes": "Perubahan booking", "days_in_waiting_list": "Hari daftar tunggu",
    "adr": "ADR (tarif harian rata-rata)",
    "required_car_parking_spaces": "Permintaan parkir",
    "total_of_special_requests": "Permintaan khusus",
    "total_nights": "Total malam menginap", "total_guests": "Total tamu",
    "is_family": "Tamu keluarga", "has_agent": "Melalui agen",
}


# --------------------------------------------------------------------------
# 1. Pembersihan data
# --------------------------------------------------------------------------
def clean_data(df: pd.DataFrame, drop_duplicates: bool = True):
    """Bersihkan data mentah. Mengembalikan (df_bersih, laporan_dict)."""
    rep: dict = {"rows_raw": int(len(df)), "cols_raw": int(df.shape[1])}
    df = df.copy()
    rep["missing_before"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}

    # (1) duplikat dihapus pada data mentah (sebelum kolom dibuang)
    if drop_duplicates:
        n = len(df)
        df = df.drop_duplicates()
        rep["duplicates_removed"] = int(n - len(df))
    else:
        rep["duplicates_removed"] = 0

    # (2) buang kolom bocor & kolom pasca-pemesanan
    df = df.drop(columns=[c for c in LEAKAGE_COLUMNS + POST_BOOKING_COLUMNS if c in df.columns])

    # (3) nilai hilang
    rep["company_missing_pct"] = round(float(df["company"].isna().mean() * 100), 2) if "company" in df else 0.0
    rep["agent_missing_pct"] = round(float(df["agent"].isna().mean() * 100), 2) if "agent" in df else 0.0
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("Unknown")
    df["has_agent"] = df["agent"].notna().astype(int) if "agent" in df else 0
    df = df.drop(columns=[c for c in DROPPED_COLUMNS if c in df.columns])

    # (4) validasi logika bisnis
    n = len(df)
    df = df[(df["adults"] + df["children"] + df["babies"]) > 0]
    rep["zero_guest_removed"] = int(n - len(df))
    n = len(df)
    df = df[(df["adr"] >= 0) & (df["adr"] < 5000)]   # ADR negatif / 5400 = salah input
    rep["invalid_adr_removed"] = int(n - len(df))

    df = df.reset_index(drop=True)
    rep["rows_clean"] = int(len(df))
    rep["cancel_rate_pct"] = round(float(df[TARGET].mean() * 100), 2)
    rep["n_canceled"] = int(df[TARGET].sum())
    rep["n_not_canceled"] = int((1 - df[TARGET]).sum())
    return df, rep


# --------------------------------------------------------------------------
# 2. Rekayasa fitur (hanya memakai informasi yang diketahui saat pemesanan)
# --------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)
    if "has_agent" not in df:
        df["has_agent"] = 0
    return df


def make_xy(df: pd.DataFrame):
    d = add_features(df)
    return d[FEATURES], d[TARGET].astype(int)


# --------------------------------------------------------------------------
# 3. Model
# --------------------------------------------------------------------------
def make_preprocessor() -> ColumnTransformer:
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                               min_frequency=0.01, sparse_output=False), CATEGORICAL)],
        remainder="passthrough", verbose_feature_names_out=False,
    )
    prep.set_output(transform="pandas")
    return prep


def make_model(name: str, params: dict | None = None):
    params = params or {}
    if name == "rf":
        base = dict(n_estimators=200, max_depth=25, min_samples_leaf=2,
                    max_features="sqrt", n_jobs=2, random_state=RANDOM_STATE)
        return RandomForestClassifier(**{**base, **params})
    if name == "xgb":
        base = dict(n_estimators=300, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
                    eval_metric="logloss", tree_method="hist", n_jobs=2,
                    random_state=RANDOM_STATE)
        return XGBClassifier(**{**base, **params})
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(name)


def make_pipeline(name: str, params: dict | None = None) -> Pipeline:
    return Pipeline([("prep", make_preprocessor()), ("model", make_model(name, params))])


# Ruang pencarian hyperparameter (RandomizedSearchCV)
SEARCH_SPACE = {
    "rf": {"model__n_estimators": [200, 300, 400], "model__max_depth": [15, 25, 35],
           "model__min_samples_leaf": [1, 2, 4], "model__max_features": ["sqrt", 0.3, 0.5]},
    "xgb": {"model__n_estimators": [200, 300, 500], "model__max_depth": [4, 6, 8, 10],
            "model__learning_rate": [0.03, 0.05, 0.1, 0.2], "model__subsample": [0.7, 0.8, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0], "model__min_child_weight": [1, 3, 5]},
}


# --------------------------------------------------------------------------
# 4. Evaluasi
# --------------------------------------------------------------------------
def evaluate(y_true, proba, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(set(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Uji McNemar (eksak) untuk membandingkan dua klasifier pada data uji yang sama."""
    y_true, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = a == y_true, b == y_true
    n01 = int(np.sum(a_ok & ~b_ok))   # A benar, B salah
    n10 = int(np.sum(~a_ok & b_ok))   # A salah, B benar
    n = n01 + n10
    p = 1.0 if n == 0 else float(binomtest(n01, n, 0.5).pvalue)
    return {"a_only_correct": n01, "b_only_correct": n10, "p_value": p}


def aggregate_importance(pipe: Pipeline) -> pd.Series:
    """Importance bawaan model, dijumlahkan kembali ke fitur asli (one-hot -> 1 fitur)."""
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    out: dict[str, float] = {}
    for n, v in imp.items():
        key = next((c for c in CATEGORICAL if n.startswith(c + "_")), n)
        out[key] = out.get(key, 0.0) + float(v)
    return pd.Series(out).sort_values(ascending=False)
