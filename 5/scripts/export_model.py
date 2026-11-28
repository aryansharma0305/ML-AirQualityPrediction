"""Refit and serialize the evaluated XGBoost; verify saved prediction parity."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

HERE=Path(__file__).resolve().parents[1]; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
from backend import transform_snapshot


def main():
    out=HERE/'artifacts'; out.mkdir(exist_ok=True)
    source=ROOT/'2_FeatureEngineering/data/provisional_70_feature_matrix.parquet'
    df=pd.read_parquet(source)
    features=json.loads((ROOT/'2_FeatureEngineering/results/selection_manifest.json').read_text())['selected_features']
    tuning=pd.read_csv(ROOT/'3_ModelAnalysis/results/tuning_results.csv')
    params=json.loads(tuning.loc[(tuning.model=='XGBoost')&(tuning.PCA=='without_PCA'),'best_params'].iloc[0])
    train=df[df.split.eq('train')].sort_values('target_datetime')
    model=XGBRegressor(n_estimators=80,n_jobs=2,tree_method='hist',objective='reg:squarederror',random_state=42,**params)
    model.fit(train[features].to_numpy('float32'),train.target_pm25_t24.to_numpy('float32'))
    model.get_booster().save_model(str(out/'xgboost_pm25.json'))
    raw=pd.read_parquet(ROOT/'1_preprocesssinng and EDA/data/retained_106_features.parquet')
    stations=raw[['StationId','City','State','latitude','longitude','stationid_code','city_code','state_code']].drop_duplicates('StationId')
    station_names=pd.read_csv(ROOT/'dataset/metadata/stations_with_coords.csv')[['StationId','StationName']]
    stations=stations.merge(station_names,on='StationId',validate='one_to_one')
    stations.to_csv(out/'stations.csv',index=False)
    pre=json.loads((ROOT/'1_preprocesssinng and EDA/results/preprocessing_manifest.json').read_text())
    automatic={'latitude','longitude','month_sin','month_cos','doy_cos','diwali_window'}
    required=[f for f in features if f in raw.columns and f not in automatic]
    schema={'features':features,'required_raw_features':required,
            'mean':pre['scaler_train_mean'],'scale':pre['scaler_train_scale'],
            'horizon_hours':24,'timezone':'Asia/Kolkata','training_period':'2015-2018',
            'required_units':'raw physical units, never standardized', 'params':params}
    (out/'schema.json').write_text(json.dumps(schema,indent=2))
    dictionary=pd.read_csv(ROOT/'dataset/processed/feature_dictionary_hourly.csv')
    dictionary[dictionary.feature.isin(required)][['feature','group','description']].to_csv(out/'feature_guide.csv',index=False)
    demo=raw[raw.split.eq('test')].copy()
    demo['issue_datetime']=demo.datetime.astype(str); demo['observed_through']=demo.issue_datetime
    demo.to_parquet(out/'demo_rows.parquet',index=False)
    sample=demo.head(1)[['StationId','issue_datetime','observed_through',*required]]
    sample.to_csv(out/'historical_example_snapshot.csv',index=False)
    blank=sample.copy(); blank.loc[:,required]=np.nan
    blank['issue_datetime']='YYYY-MM-DD HH:00:00'; blank['observed_through']='YYYY-MM-DD HH:00:00'
    blank.to_csv(out/'blank_snapshot_template.csv',index=False)
    # Check the reconstructed raw-input transformation against stage 2, by keys.
    selected=demo.sample(200,random_state=42)
    expected=df.set_index(['StationId','datetime'])
    st=stations.set_index('StationId'); vectors=[]
    for _,row in selected.iterrows():
        v,_,_=transform_snapshot(row,schema,st)
        reference=expected.loc[(row.StationId,row.datetime),features].to_numpy('float32')
        np.testing.assert_allclose(v[0],reference,atol=2e-5,rtol=2e-5)
        vectors.append(v[0])
    saved=pd.read_parquet(ROOT/'3_ModelAnalysis/data/predictions_XGBoost_without_PCA.parquet')
    check=df[df.split.eq('test')].merge(saved,on=['StationId','target_datetime'],validate='one_to_one')
    pred=np.maximum(model.predict(check[features].to_numpy('float32')),0)
    max_error=float(np.max(np.abs(pred-check.predicted)))
    np.testing.assert_allclose(pred,check.predicted,atol=1e-4,rtol=1e-5)
    verification={'training_rows':len(train),'test_rows_checked':len(check),'raw_transform_rows_checked':len(selected),
                  'max_prediction_difference':max_error,'test_MAE':float(np.mean(np.abs(pred-check.actual))),
                  'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                  'model_sha256':hashlib.sha256((out/'xgboost_pm25.json').read_bytes()).hexdigest()}
    (out/'verification.json').write_text(json.dumps(verification,indent=2))
    print(json.dumps(verification,indent=2))

if __name__=='__main__': main()
