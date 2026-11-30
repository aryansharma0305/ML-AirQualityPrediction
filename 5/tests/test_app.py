"""UI tests - run from the repository root:  python 5/tests/test_app.py

1. backend: forecasts are finite, categories follow CPCB breakpoints, what-if keeps linked inputs consistent
2. integration: the UI's models reproduce the stage-3 test predictions (export verification) and the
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

    def test_forecast_table(self):
        f = be.forecast_table(self.models, self.row)
        self.assertEqual(len(f), len(be.ORDER) + 2)                       # 7 models + ensemble + persistence
        self.assertTrue(np.isfinite(f.forecast).all() and (f.forecast >= 0).all())
        p = f.p_poor.dropna()
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertAlmostEqual(f[f.model == "Persistence"].forecast.iloc[0], float(self.row.pm25_t0.iloc[0]), places=4)

    def test_no_target_leak_into_inputs(self):
        """Changing the observed target must not change any forecast."""
        a = be.forecast_table(self.models, self.row)
        r = self.row.copy()
        r["target_pm25_t24"] = 9999.0
        b = be.forecast_table(self.models, r)
        np.testing.assert_allclose(a.forecast, b.forecast)

    def test_what_if(self):
        same = be.what_if(self.models, self.row, {})
        np.testing.assert_allclose(same.forecast_now, same.forecast_what_if)
        w = be.what_if(self.models, self.row, {"met_ws": 6.0})
        self.assertEqual(len(w), len(be.ORDER) + 2)
        self.assertFalse(np.allclose(w.forecast_now, w.forecast_what_if))

    def test_explain_adds_up(self):
        ex = be.make_explainer(self.models["LightGBM"]["reg"])
        e = be.explain(ex, self.row, top=200)
        f = be.forecast_table({"LightGBM": self.models["LightGBM"]}, self.row)
        raw = float(self.models["LightGBM"]["reg"].predict(self.row[be.features()])[0])
        self.assertAlmostEqual(be.base_value(ex) + e.contribution.sum(), raw, delta=0.5)
        self.assertGreaterEqual(f.forecast.iloc[0], 0)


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
        fc = be.forecast_table(be.load_models(), f)
        self.assertTrue(np.isfinite(fc.forecast).all())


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
        self.assertTrue(any("µg/m³" in m.value for m in at.markdown))

    def test_new_station_and_adaboost(self):
        st = be.stations()
        new = st[~st.in_train]
        sid = new.index[0]
        self.run_app(city=new.loc[sid, "City"], station=sid, model="AdaBoost")


if __name__ == "__main__":
    unittest.main(verbosity=2)
