"""
run_experiment.py - Menjalankan seluruh eksperimen dan menyimpan artefak.

Contoh (lokal / Colab):
    python run_experiment.py --data data/hotel_bookings.csv --tune
    python run_experiment.py --data data/hotel_bookings.csv --sample 20000   # uji cepat

Keluaran di folder artifacts/ : model_rf.joblib, model_xgb.joblib, metrics.json,
cleaning_report.json, feature_importance.csv, roc_curves.json,
test_predictions.csv, clean_data.csv.gz
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)

import hotel_pipeline as hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hotel_bookings.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--tune", action="store_true", help="aktifkan RandomizedSearchCV")
    ap.add_argument("--search-iter", type=int, default=8)
    ap.add_argument("--search-sample", type=int, default=25000)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--perm-sample", type=int, default=8000)
    ap.add_argument("--sample", type=int, default=0, help="subsampel data (uji cepat)")
    ap.add_argument("--keep-duplicates", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    t0 = time.time()

    # ---- 1. Muat & bersihkan --------------------------------------------
    raw = pd.read_csv(a.data)
    df, rep = hp.clean_data(raw, drop_duplicates=not a.keep_duplicates)
    if a.sample:
        df = df.sample(a.sample, random_state=hp.RANDOM_STATE).reset_index(drop=True)
    print(f"[data] mentah={rep['rows_raw']:,} bersih={rep['rows_clean']:,} "
          f"batal={rep['cancel_rate_pct']}%")

    # ---- 2. Split stratified 80:20 ---------------------------------------
    X, y = hp.make_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=hp.RANDOM_STATE)
    rep.update(n_train=int(len(X_tr)), n_test=int(len(X_te)),
               cancel_rate_train=round(float(y_tr.mean() * 100), 2),
               cancel_rate_test=round(float(y_te.mean() * 100), 2))

    results, probas, fitted, best_params, cv_res = {}, {}, {}, {}, {}

    # ---- 3. Baseline mayoritas -------------------------------------------
    base = hp.make_pipeline("dummy").fit(X_tr, y_tr)
    results["Baseline (mayoritas)"] = hp.evaluate(y_te, base.predict_proba(X_te)[:, 1])

    # ---- 4. RF & XGBoost --------------------------------------------------
    names = {"rf": "Random Forest", "xgb": "XGBoost"}
    skf = StratifiedKFold(a.cv_folds, shuffle=True, random_state=hp.RANDOM_STATE)
    for key, label in names.items():
        pipe = hp.make_pipeline(key)
        if a.tune:
            n_s = min(a.search_sample, len(X_tr))
            idx = X_tr.sample(n_s, random_state=hp.RANDOM_STATE).index
            search = RandomizedSearchCV(
                pipe, hp.SEARCH_SPACE[key], n_iter=a.search_iter, scoring="roc_auc",
                cv=3, random_state=hp.RANDOM_STATE, n_jobs=1, refit=False, verbose=1)
            t = time.time()
            search.fit(X_tr.loc[idx], y_tr.loc[idx])
            best_params[key] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            best_params[key] = {k: (v.item() if hasattr(v, "item") else v)
                                for k, v in best_params[key].items()}
            print(f"[{label}] best={best_params[key]} cv_auc={search.best_score_:.4f} "
                  f"({time.time()-t:.0f}s)")
            pipe = hp.make_pipeline(key, best_params[key])
        t = time.time()
        pipe.fit(X_tr, y_tr)
        print(f"[{label}] fit {time.time()-t:.0f}s")
        proba = pipe.predict_proba(X_te)[:, 1]
        results[label] = hp.evaluate(y_te, proba)
        probas[label], fitted[key] = proba, pipe
        cv = cross_validate(clone(pipe), X_tr, y_tr, cv=skf, n_jobs=1,
                            scoring=["accuracy", "f1", "roc_auc"])
        cv_res[label] = {m: {"mean": float(cv[f"test_{m}"].mean()),
                             "std": float(cv[f"test_{m}"].std())}
                         for m in ["accuracy", "f1", "roc_auc"]}
        print(f"[{label}] test={ {k: round(v, 4) for k, v in results[label].items() if k in ('accuracy','f1','roc_auc')} }")

    # ---- 5. Uji McNemar RF vs XGB ----------------------------------------
    pr = (probas["Random Forest"] >= .5).astype(int)
    px = (probas["XGBoost"] >= .5).astype(int)
    mc = hp.mcnemar_exact(y_te, pr, px)

    # ---- 6. Feature importance -------------------------------------------
    sub = X_te.sample(min(a.perm_sample, len(X_te)), random_state=hp.RANDOM_STATE)
    fi = pd.DataFrame(index=hp.FEATURES)
    for key, label in names.items():
        pi = permutation_importance(fitted[key], sub, y_te.loc[sub.index], scoring="roc_auc",
                                    n_repeats=5, random_state=hp.RANDOM_STATE, n_jobs=1)
        fi[f"perm_{key}"] = pi.importances_mean
        fi[f"perm_{key}_std"] = pi.importances_std
        fi[f"builtin_{key}"] = hp.aggregate_importance(fitted[key]).reindex(fi.index).fillna(0)
    fi.index.name = "feature"
    fi.to_csv(out / "feature_importance.csv")

    # ---- 7. Simpan artefak -----------------------------------------------
    grid = np.linspace(0, 1, 201)
    roc = {}
    for label, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        roc[label] = {"fpr": grid.tolist(), "tpr": np.interp(grid, fpr, tpr).tolist()}
    (out / "roc_curves.json").write_text(json.dumps(roc))
    pd.DataFrame({"y_true": y_te.values, "proba_rf": probas["Random Forest"],
                  "proba_xgb": probas["XGBoost"]}).to_csv(out / "test_predictions.csv", index=False)
    for key, pipe in fitted.items():
        joblib.dump(pipe, out / f"model_{key}.joblib", compress=3)
    df.to_csv(out / "clean_data.csv.gz", index=False)
    (out / "cleaning_report.json").write_text(json.dumps(rep, indent=2))
    (out / "metrics.json").write_text(json.dumps(
        {"test": results, "cv": cv_res, "mcnemar": mc, "best_params": best_params,
         "tuned": bool(a.tune), "cv_folds": a.cv_folds, "features": hp.FEATURES}, indent=2))
    print(f"Selesai dalam {(time.time()-t0)/60:.1f} menit -> {out}/")


if __name__ == "__main__":
    main()
