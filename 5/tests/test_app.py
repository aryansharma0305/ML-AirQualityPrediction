"""Run with the project Python: python 5/tests/test_app.py."""
from pathlib import Path
import sys, unittest, json
from unittest.mock import patch, Mock
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(HERE))
from backend import load_assets, predict_snapshot, transform_snapshot, fetch_weather
from streamlit.testing.v1 import AppTest


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.schema,cls.stations=load_assets()
        cls.row=pd.read_csv(HERE/'artifacts/historical_example_snapshot.csv').iloc[0].to_dict()

    def test_prediction_and_no_target_dependency(self):
        result=predict_snapshot(self.row,self.model,self.schema,self.stations)
        changed=dict(self.row,target_pm25_t24=999999,AQI=999999)
        self.assertEqual(result,predict_snapshot(changed,self.model,self.schema,self.stations))
        self.assertTrue(np.isfinite(result['predicted_pm25_ug_m3']))
        self.assertEqual(pd.Timestamp(result['target_datetime'])-pd.Timestamp(result['issue_datetime']),pd.Timedelta(hours=24))

    def test_invalid_snapshots(self):
        cases=[dict(self.row,StationId='unknown'),dict(self.row,pm25_t0=-1),
               dict(self.row,pm25_t0=np.nan),dict(self.row,observed_through='2030-01-01 00:00:00'),
               dict(self.row,issue_datetime='2030-01-01 00:00:00',observed_through='2030-01-01 00:00:00')]
        for row in cases:
            with self.subTest(row=row):
                with self.assertRaises(ValueError): transform_snapshot(row,self.schema,self.stations)

    def test_weather_response(self):
        target=pd.Timestamp.now(tz='Asia/Kolkata').tz_localize(None).normalize()+pd.Timedelta(hours=12)
        response=Mock(); response.json.return_value={'hourly':{'time':[str(target)],'temperature_2m':[25.0],
                    'relative_humidity_2m':[60.0],'precipitation':[0.0],'wind_speed_10m':[2.0]}}
        with patch('backend.requests.get',return_value=response) as call:
            frame,stamp=fetch_weather(28.6,77.2,target)
            self.assertEqual(len(frame),1); self.assertTrue(stamp)
            self.assertEqual(call.call_args.kwargs['params']['timezone'],'Asia/Kolkata')

    def test_streamlit_prediction_flow(self):
        app=AppTest.from_file(str(HERE/'app.py'),default_timeout=60).run()
        self.assertFalse(app.exception)
        app.button(key='predict').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('Predicted PM2.5'==metric.label for metric in app.metric))
        app.radio(key='mode').set_value('New observation snapshot').run()
        self.assertFalse(app.exception)
        app.radio(key='mode').set_value('Forecast weather').run()
        self.assertFalse(app.exception)

if __name__=='__main__': unittest.main(verbosity=2)
