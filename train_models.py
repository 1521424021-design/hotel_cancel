import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

import hotel_pipeline as hp

BASE_DIR = Path(__file__).parent
ART_DIR = BASE_DIR / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

DATA_CANDIDATES = [
    BASE_DIR / "data" / "hotel_bookings.csv",
    BASE_DIR / "hotel_bookings.csv",
]

data_path = next((p for p in DATA_CANDIDATES if p.exists()), None)
if data_path is None:
    raise FileNotFoundError("File hotel_bookings.csv tidak ditemukan di folder data/ maupun folder utama.")

print(f"Memuat data dari: {data_path}")
raw = pd.read_csv(data_path)
df, _ = hp.clean_data(raw)
X, y = hp.make_xy(df)

X_tr, _, y_tr, _ = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=hp.RANDOM_STATE,
)

metrics_path = ART_DIR / "metrics.json"
best_params = {}
if metrics_path.exists():
    best_params = json.loads(metrics_path.read_text(encoding="utf-8")).get("best_params", {})

rf_params = best_params.get("rf") or {
    "n_estimators": 300,
    "max_depth": 35,
    "min_samples_leaf": 4,
    "max_features": 0.3,
}
xgb_params = best_params.get("xgb") or {
    "n_estimators": 500,
    "max_depth": 10,
    "learning_rate": 0.03,
    "subsample": 0.7,
    "colsample_bytree": 0.6,
}

print("Melatih Random Forest...")
rf_pipe = hp.make_pipeline("rf", rf_params).fit(X_tr, y_tr)
joblib.dump(rf_pipe, ART_DIR / "model_rf.joblib", compress=3)

print("Melatih XGBoost...")
xgb_pipe = hp.make_pipeline("xgb", xgb_params).fit(X_tr, y_tr)
joblib.dump(xgb_pipe, ART_DIR / "model_xgb.joblib", compress=3)

print("Selesai! Tersimpan di artifacts/model_rf.joblib dan artifacts/model_xgb.joblib")