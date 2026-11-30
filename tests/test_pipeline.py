"""Pengujian otomatis:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hotel_pipeline as hp  # noqa: E402


def synthetic(n=600, seed=0):
    r = np.random.default_rng(seed)
    lead = r.integers(0, 400, n)
    cancel = (r.random(n) < 0.15 + lead / 800).astype(int)
    df = pd.DataFrame({
        "hotel": r.choice(["City Hotel", "Resort Hotel"], n), "is_canceled": cancel,
        "lead_time": lead, "arrival_date_year": 2016,
        "arrival_date_month": r.choice(hp.MONTHS, n), "arrival_date_week_number": r.integers(1, 53, n),
        "arrival_date_day_of_month": r.integers(1, 28, n),
        "stays_in_weekend_nights": r.integers(0, 3, n), "stays_in_week_nights": r.integers(0, 6, n),
        "adults": r.integers(1, 3, n), "children": r.choice([0, 1, np.nan], n), "babies": 0,
        "meal": r.choice(["BB", "HB"], n), "country": r.choice(["PRT", "GBR", None], n),
        "market_segment": r.choice(["Online TA", "Direct"], n),
        "distribution_channel": r.choice(["TA/TO", "Direct"], n), "is_repeated_guest": 0,
        "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
        "reserved_room_type": r.choice(["A", "D"], n), "assigned_room_type": "A",
        "booking_changes": r.integers(0, 3, n), "deposit_type": r.choice(["No Deposit", "Non Refund"], n),
        "agent": r.choice([1.0, np.nan], n), "company": np.nan, "days_in_waiting_list": 0,
        "customer_type": "Transient", "adr": r.uniform(40, 200, n),
        "required_car_parking_spaces": 0, "total_of_special_requests": r.integers(0, 3, n),
        "reservation_status": np.where(cancel == 1, "Canceled", "Check-Out"),
        "reservation_status_date": "2016-05-01",
    })
    return df


class TestCleaning(unittest.TestCase):
    def setUp(self):
        raw = synthetic()
        raw.loc[0, ["adults", "children", "babies"]] = 0          # tamu 0
        raw.loc[1, "adr"] = 5400                                   # ADR salah input
        raw.loc[2, "adr"] = -6                                     # ADR negatif
        raw = pd.concat([raw, raw.iloc[[10]]])                     # duplikat
        self.clean, self.rep = hp.clean_data(raw)

    def test_no_leakage_columns(self):
        for c in hp.LEAKAGE_COLUMNS + hp.POST_BOOKING_COLUMNS:
            self.assertNotIn(c, self.clean.columns)

    def test_no_missing_in_features(self):
        X, _ = hp.make_xy(self.clean)
        self.assertFalse(X.isna().any().any())

    def test_invalid_rows_removed(self):
        self.assertEqual(self.rep["duplicates_removed"], 1)
        self.assertGreaterEqual(self.rep["zero_guest_removed"], 1)
        self.assertEqual(self.rep["invalid_adr_removed"], 2)
        self.assertTrue(((self.clean.adr >= 0) & (self.clean.adr < 5000)).all())

    def test_features_exclude_target(self):
        self.assertNotIn(hp.TARGET, hp.FEATURES)


class TestModels(unittest.TestCase):
    def test_fit_predict_and_metrics(self):
        clean, _ = hp.clean_data(synthetic(800))
        X, y = hp.make_xy(clean)
        for key in ("rf", "xgb"):
            pipe = hp.make_pipeline(key, {"n_estimators": 20})
            pipe.fit(X, y)
            p = pipe.predict_proba(X)[:, 1]
            self.assertEqual(p.shape[0], len(X))
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            m = hp.evaluate(y, p)
            self.assertGreater(m["roc_auc"], 0.6)
            self.assertEqual(m["tn"] + m["fp"] + m["fn"] + m["tp"], len(y))
            imp = hp.aggregate_importance(pipe)
            self.assertAlmostEqual(imp.sum(), 1.0, places=4)

    def test_unseen_category_handled(self):
        clean, _ = hp.clean_data(synthetic(500))
        X, y = hp.make_xy(clean)
        pipe = hp.make_pipeline("rf", {"n_estimators": 10}).fit(X, y)
        row = X.iloc[[0]].copy()
        row["country"] = "ZZZ"
        self.assertEqual(pipe.predict_proba(row).shape, (1, 2))

    def test_mcnemar(self):
        y = np.array([1, 1, 0, 0, 1, 0, 1, 0])
        r = hp.mcnemar_exact(y, y, 1 - y)
        self.assertLess(r["p_value"], 0.05)
        self.assertEqual(hp.mcnemar_exact(y, y, y)["p_value"], 1.0)


@unittest.skipUnless((Path(__file__).resolve().parent.parent / "artifacts" / "metrics.json").exists(),
                     "artifacts/ belum dibuat")
class TestApp(unittest.TestCase):
    def test_app_runs_without_exception(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=120).run()
        self.assertFalse(at.exception, at.exception)


if __name__ == "__main__":
    unittest.main()
