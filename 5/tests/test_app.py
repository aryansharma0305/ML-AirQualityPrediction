"""UI tests - run from the repository root:  python 5/tests/test_app.py

1. backend: class probabilities are valid, categories follow CPCB breakpoints, alerts follow the 2019 thresholds,
   what-if keeps linked inputs consistent, SHAP adds up to the classifier output
2. integration: the UI's classifiers reproduce the stage-3 test metrics (export verification) and the
   replay rows come from the held-out period only
3. the Streamlit app renders every tab without an exception, for a known and a new station
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import backend as be  # noqa: E402


class Backend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = be.load_models()
        cls.rows = be.station_rows("DL001")
        cls.row = cls.rows[cls.rows.datetime == pd.Timestamp("2019-11-04 09:00")]

    def test_categories(self):
        self.assertEqual(be.category(30)["name"], "Good")
        self.assertEqual(be.category(30.5)["name"], "Satisfactory")
        self.assertEqual(be.category(90)["name"], "Moderate")
        self.assertEqual(be.category(91)["name"], "Poor")
        self.assertEqual(be.category(251)["name"], "Severe")

    def test_category_index_matches_category(self):
        v = np.array([0, 30, 30.5, 60, 90, 90.5, 120, 121, 250, 251, 900])
        self.assertEqual(list(be.category_index(v)), [be.NAMES.index(be.category(x)["name"]) for x in v])

    def test_predict_table(self):
        f = be.predict_table(self.models, self.row)
        self.assertEqual(len(f), len(be.ORDER) + 2)                       # 7 models + ensemble + persistence
        np.testing.assert_allclose(f[be.PROB_COLS].sum(1), 1, atol=1e-6)  # six class probabilities sum to one
        self.assertTrue(set(f.category) <= set(be.NAMES))
        p = f.p_poor.dropna()
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        per = f[f.model == "Persistence"].iloc[0]
        self.assertEqual(per.category, be.category(float(self.row.pm25_t0.iloc[0]))["name"])
        m = f[f.model != "Persistence"]
        np.testing.assert_array_equal(m.alert, m.p_poor >= m.threshold)
        self.assertNotIn("forecast", f.columns)                          # classification only: no PM2.5 value is predicted

    def test_no_target_leak_into_inputs(self):
        """Changing the observed target must not change any prediction."""
        a = be.predict_table(self.models, self.row)
        r = self.row.copy()
        r["target_pm25_t24"] = 9999.0
        b = be.predict_table(self.models, r)
        np.testing.assert_allclose(a[[*be.PROB_COLS, "p_poor"]].fillna(-1), b[[*be.PROB_COLS, "p_poor"]].fillna(-1))

    def test_what_if(self):
        same = be.what_if(self.models, self.row, {})
        np.testing.assert_allclose(same.p_poor_now.fillna(-1), same.p_poor_what_if.fillna(-1))
        w = be.what_if(self.models, self.row, {"pm25_t0": 5.0, "met_ws": 8.0})
        self.assertEqual(len(w), len(be.ORDER) + 2)
        self.assertLess(w.p_poor_what_if.dropna().mean(), w.p_poor_now.dropna().mean())   # clean air + wind -> lower risk

    def test_explain_adds_up(self):
        for name in ("LightGBM", "RandomForest"):
            est = self.models[name]["cls"]
            ex = be.make_explainer(est)
            e, unit = be.explain(ex, est, self.row, top=200)
            p = float(est.predict_proba(self.row[be.features()])[0, 1])
            out = be.base_value(ex) + e.contribution.sum()
            if unit == "log-odds":
                out = 1 / (1 + np.exp(-out))
            self.assertAlmostEqual(out, p, delta=0.01, msg=name)


class Integration(unittest.TestCase):
    def test_parity_with_stage3(self):
        v = json.loads((be.ART / "verification.json").read_text())
        self.assertTrue(v["parity_ok"], v)

    def test_held_out_only(self):
        t = pd.read_parquet(be.ART / "replay.parquet", columns=["target_datetime"])
        self.assertGreaterEqual(t.target_datetime.min(), pd.Timestamp("2019-01-01"))


class Live(unittest.TestCase):
    """Needs internet (Open-Meteo); skipped offline."""

    def test_live_build(self):
        import live
        try:
            out = live.build("DL001")
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"live APIs unavailable: {exc}")
        f = out["features"]
        self.assertEqual(len(f), 24)                                      # last 24 issue hours -> next 24 target hours
        self.assertFalse(f[be.features()].isna().any().any())
        self.assertLessEqual(f.datetime.max(), live.now_ist())           # nothing from the future
        fc = be.predict_table(be.load_models(), f)
        self.assertTrue(set(fc.category) <= set(be.NAMES) and fc.p_poor.dropna().between(0, 1).all())


class UI(unittest.TestCase):
    def run_app(self, city=None, station=None, model=None):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(HERE / "app.py"), default_timeout=300)
        at.run()
        if city:
            at.sidebar.selectbox[0].set_value(city).run()
        if station:
            at.sidebar.selectbox[1].set_value(station).run()
        if model:
            at.sidebar.selectbox[2].set_value(model).run()
        self.assertFalse(at.exception, [e.message for e in at.exception])
        return at

    def test_default_station(self):
        at = self.run_app()
        self.assertGreaterEqual(len(at.tabs), 8)
        self.assertTrue(any(n in m.value for m in at.markdown for n in be.NAMES))   # a category chip is shown

    def test_new_station_and_adaboost(self):
        st = be.stations()
        new = st[~st.in_train]
        sid = new.index[0]
        self.run_app(city=new.loc[sid, "City"], station=sid, model="AdaBoost")


if __name__ == "__main__":
    unittest.main(verbosity=2)
