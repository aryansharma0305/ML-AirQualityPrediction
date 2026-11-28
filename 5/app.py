"""Air-quality research demo: real model inference, historical replay and validated uploads."""
from pathlib import Path
import sys, json
import pandas as pd
import streamlit as st
import requests

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from backend import load_assets, predict_snapshot, fetch_weather, parse_ist

st.set_page_config(page_title='Air Quality | Station Forecast',page_icon='🌤️',layout='wide')
st.markdown('''<style>.block-container{max-width:1200px;padding-top:2rem}h1{color:#153c59}
[data-testid="stMetric"]{background:#edf4f8;border-radius:10px;padding:16px}</style>''',unsafe_allow_html=True)
st.title('Air quality, one day ahead')
st.caption('Station-level PM2.5 · 24-hour horizon · Indian Standard Time')

@st.cache_resource
def assets(): return load_assets()
@st.cache_data
def demo_data(): return pd.read_parquet(HERE/'artifacts/demo_rows.parquet')

if not (HERE/'artifacts/xgboost_pm25.json').exists():
    st.error('Model files are missing. Run python 5/scripts/export_model.py once.'); st.stop()
model,schema,stations=assets()
city=st.sidebar.selectbox('City',sorted(stations.City.unique()),key='city')
options=stations[stations.City.eq(city)].index.tolist()
sid=st.sidebar.selectbox('Monitoring station',options,format_func=lambda s:stations.loc[s,'StationName'],key='station')
location=stations.loc[sid]
st.sidebar.caption(f'{location.latitude:.3f}° N, {location.longitude:.3f}° E')
mode=st.sidebar.radio('Explore', ['Historical replay','New observation snapshot','Forecast weather'],key='mode')
st.sidebar.info('Research prototype. Models were trained on 2015–2018 data; archived-weather and sensor-QC limitations remain. Predictions are not official AQI or health alerts.')

def show_prediction(snapshot):
    result=predict_snapshot(snapshot,model,schema,stations)
    a,b,c=st.columns(3)
    a.metric('Predicted PM2.5',f"{result['predicted_pm25_ug_m3']:.1f} µg/m³")
    b.metric('Target time (IST)',pd.Timestamp(result['target_datetime']).strftime('%d %b %Y %H:%M'))
    c.metric('Above 90 µg/m³', 'Yes' if result['above_90_threshold'] else 'No')
    st.caption('This is a predicted hourly PM2.5 concentration. The 90 threshold is a project label, not an official multi-pollutant AQI category.')
    st.download_button('Download prediction',json.dumps(result,indent=2),'pm25_prediction.json','application/json')
    return result

if mode=='Historical replay':
    st.subheader('Choose an archived station and issue hour')
    st.write('The backend runs the exported XGBoost model on the selected feature snapshot. Observed outcomes are used only for comparison after prediction.')
    data=demo_data(); subset=data[data.StationId.eq(sid)].sort_values('datetime')
    if subset.empty: st.info('No 2020 evaluation samples are available for this station. Choose another station.'); st.stop()
    dates=sorted(subset.datetime.dt.date.unique())
    selected_date=st.selectbox('Issue date (available sample dates)',dates,index=len(dates)-1,key='date')
    day=subset[subset.datetime.dt.date.eq(selected_date)]
    hour=st.selectbox('Issue hour (IST)',day.datetime.dt.hour.tolist(),key='hour')
    row=day[day.datetime.dt.hour.eq(hour)].iloc[0]
    if st.button('Predict PM2.5',type='primary',key='predict'):
        result=show_prediction(row)
        left,right=st.columns(2)
        left.metric('Observed PM2.5 at target hour',f'{row.target_pm25_t24:.1f} µg/m³')
        right.metric('Absolute prediction error',f"{abs(result['predicted_pm25_ug_m3']-row.target_pm25_t24):.1f} µg/m³")
        history=subset[subset.datetime.between(row.datetime-pd.Timedelta(days=7),row.datetime)]
        st.line_chart(history.set_index('datetime')[['pm25_t0','pm10_t0']])
        st.caption('Available sampled observations before issue time; gaps are not filled for this chart.')
        with st.expander('Observation context'):
            st.dataframe(pd.DataFrame({'value':[row.met_t2m,row.met_blh,row.fire_count_300km_24h]},index=['Issue-time temperature (°C)','Boundary layer height (m)','Fires within 300 km, 24h']))
elif mode=='New observation snapshot':
    st.subheader('Predict from a complete observation snapshot')
    st.write('A current forecast needs measured pollution history and fire context in addition to place and time. Upload one row with the required engineered features in raw units; use the template and feature guide in this folder.')
    example=demo_data().loc[lambda d:d.StationId.eq(sid)].head(1)[['StationId','issue_datetime','observed_through',*schema['required_raw_features']]]
    blank=pd.read_csv(HERE/'artifacts/blank_snapshot_template.csv'); blank['StationId']=sid
    a,b=st.columns(2)
    a.download_button('Blank CSV template',blank.to_csv(index=False),'blank_snapshot_template.csv','text/csv')
    if not example.empty:
        b.download_button('Historical example (for testing)',example.to_csv(index=False),'historical_example_snapshot.csv','text/csv')
    st.download_button('Feature definitions',(HERE/'artifacts/feature_guide.csv').read_bytes(),'feature_guide.csv','text/csv')
    uploaded=st.file_uploader('Single-row feature snapshot',type=['csv'],key='snapshot')
    if uploaded is not None:
        try:
            if uploaded.size>1_000_000: raise ValueError('Upload must be smaller than 1 MB.')
            frame=pd.read_csv(uploaded)
            if len(frame)!=1 or not frame.columns.is_unique: raise ValueError('Upload exactly one row with unique column names.')
            row=frame.iloc[0]
            if str(row.get('StationId',''))!=sid: raise ValueError('Select the station matching the uploaded StationId in the sidebar.')
            issue=parse_ist(row.get('issue_datetime')); st.write(f'Issue: {issue} IST → target: {issue+pd.Timedelta(hours=24)} IST')
            st.caption('The file must contain observations available by the issue time. Upload checks cannot verify the provenance of measurements.')
            if not 2015<=issue.year<=2020: st.warning('This date is outside the evaluated 2015–2020 period. Treat the result as an unvalidated research forecast.')
            if st.button('Predict from uploaded snapshot',type='primary'):
                show_prediction(row)
        except (ValueError,KeyError,pd.errors.ParserError) as exc:
            st.error(str(exc))
else:
    st.subheader('Forecast weather at the selected station')
    st.write('Open-Meteo forecast context. These target-time weather values are not inputs to the trained pollution model, whose weather features describe conditions at the issue time.')
    today=pd.Timestamp.now(tz='Asia/Kolkata').date()
    date=st.date_input('Forecast date',value=today,min_value=today,max_value=today+pd.Timedelta(days=6))
    hour=st.selectbox('Forecast hour (IST)',list(range(24)),index=12)
    if st.button('Fetch weather forecast',type='primary'):
        try:
            target=pd.Timestamp(date)+pd.Timedelta(hours=hour)
            weather,fetched=fetch_weather(location.latitude,location.longitude,target)
            point=weather[weather.time.eq(target)].iloc[0]
            a,b,c=st.columns(3)
            a.metric('Temperature',f'{point.temperature_2m:.1f} °C')
            b.metric('Wind speed',f'{point.wind_speed_10m:.1f} m/s')
            c.metric('Precipitation',f'{point.precipitation:.1f} mm')
            st.line_chart(weather[weather.time.dt.date.eq(date)].set_index('time')[['temperature_2m']])
            st.dataframe(weather[weather.time.dt.date.eq(date)],hide_index=True)
            st.caption(f'Weather data: Open-Meteo. Retrieved {fetched}. Forecasts can change.')
        except (ValueError,requests.RequestException,KeyError) as exc:
            st.error(f'Weather lookup unavailable: {exc}. Historical predictions still work offline.')

with st.expander('About the model and results'):
    st.write('XGBoost, 70 selected features, trained on 109,889 rows from 2015–2018. Retrospective 2020 test MAE: 22.04 µg/m³; persistence: 24.01. The test MAE is an aggregate error, not an uncertainty interval for this prediction.')
    st.write('The report documents delayed ERA5 availability, one-hour QC look-ahead, training-profile leakage and limited tuning. No operational forecast accuracy has been established.')
