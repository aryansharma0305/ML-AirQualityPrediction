"""Strict 70-feature inference contract and optional forecast-weather lookup."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import requests
from xgboost import Booster, DMatrix

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / 'artifacts'


def load_assets():
    schema = json.loads((ARTIFACTS / 'schema.json').read_text())
    model = Booster()
    model.load_model(str(ARTIFACTS / 'xgboost_pm25.json'))
    stations = pd.read_csv(ARTIFACTS / 'stations.csv').set_index('StationId')
    return model, schema, stations


def parse_ist(value):
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError('A valid observation time is required.')
    if ts.tzinfo is not None:
        ts = ts.tz_convert('Asia/Kolkata').tz_localize(None)
    if ts.minute or ts.second or ts.microsecond:
        raise ValueError('Use a whole hour in Indian Standard Time.')
    return ts


def transform_snapshot(snapshot, schema, stations):
    """Raw physical units in; the frozen, ordered training feature vector out.

    Targets are never read. Location encodings and calendar cycles are recreated
    rather than trusting user-supplied category numbers or future target columns.
    """
    sid = str(snapshot.get('StationId', ''))
    if sid not in stations.index:
        raise ValueError('Choose a station supported by this model.')
    issue = parse_ist(snapshot.get('issue_datetime'))
    observed = parse_ist(snapshot.get('observed_through'))
    if observed > issue:
        raise ValueError('Observations after the forecast issue time are not allowed.')
    now = pd.Timestamp.now(tz='Asia/Kolkata').tz_localize(None)
    if issue > now:
        raise ValueError('The issue time cannot be in the future: pollution history is not yet observed.')
    target = issue + pd.Timedelta(hours=24)
    missing = [c for c in schema['required_raw_features'] if c not in snapshot or pd.isna(snapshot[c])]
    if missing:
        raise ValueError('Missing required feature values: ' + ', '.join(missing))
    raw = {}
    for name in schema['required_raw_features']:
        try:
            value = float(snapshot[name])
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be numeric.') from None
        if not np.isfinite(value):
            raise ValueError(f'{name} must be finite.')
        if name.startswith('is_missing_') and value not in (0, 1):
            raise ValueError(f'{name} must be 0 or 1.')
        if name.startswith(('pm25_', 'pm10_', 'fire_')) and value < 0:
            raise ValueError(f'{name} cannot be negative.')
        raw[name] = value
    if not -366 <= raw['days_from_diwali'] <= 366:
        raise ValueError('days_from_diwali must be within one calendar year.')
    station = stations.loc[sid]
    raw.update({k: float(station[k]) for k in ['latitude','longitude','stationid_code','city_code','state_code']})
    raw.update(month_sin=np.sin(2*np.pi*(target.month-1)/12),
               month_cos=np.cos(2*np.pi*(target.month-1)/12),
               doy_cos=np.cos(2*np.pi*target.dayofyear/365.25),
               diwali_window=int(abs(raw['days_from_diwali']) <= 3),
               season={1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:2,10:3,11:3,12:3}[target.month])
    values = []
    for name in schema['features']:
        if name in raw:
            value = raw[name]
        else:
            base, number = name.rsplit('_', 1)
            value = float(int(raw[base]) == int(number))
        if name in schema['mean']:
            value = (value-schema['mean'][name])/schema['scale'][name]
        values.append(value)
    vector = np.asarray(values, dtype='float32').reshape(1, -1)
    if vector.shape[1] != 70 or not np.isfinite(vector).all():
        raise ValueError('Feature transformation failed.')
    return vector, issue, target


def predict_snapshot(snapshot, model, schema, stations):
    vector, issue, target = transform_snapshot(snapshot, schema, stations)
    value = max(0.0, float(model.predict(DMatrix(vector))[0]))
    return {'StationId': str(snapshot['StationId']), 'issue_datetime': str(issue),
            'target_datetime': str(target), 'predicted_pm25_ug_m3': value,
            'above_90_threshold': value > 90, 'model': 'XGBoost without PCA',
            'status': 'research prototype; source-time limitations apply'}


def fetch_weather(latitude, longitude, target):
    """Weather context only; never inject target-time weather into the model."""
    target = parse_ist(target)
    today = pd.Timestamp.now(tz='Asia/Kolkata').tz_localize(None).normalize()
    if not today <= target < today + pd.Timedelta(days=7):
        raise ValueError('Weather lookup supports today and the next six days only.')
    response = requests.get('https://api.open-meteo.com/v1/forecast', params={
        'latitude': float(latitude), 'longitude': float(longitude),
        'hourly': 'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m',
        'timezone': 'Asia/Kolkata', 'forecast_days': 7, 'wind_speed_unit': 'ms'
    }, timeout=(5, 20))
    response.raise_for_status()
    payload = response.json()
    if payload.get('error') or 'hourly' not in payload:
        raise ValueError('The weather provider did not return hourly forecasts.')
    frame = pd.DataFrame(payload['hourly'])
    frame['time'] = pd.to_datetime(frame.time)
    if not frame.time.eq(target).any():
        raise ValueError('The selected forecast hour is not available.')
    return frame, datetime.now(timezone.utc).isoformat()
