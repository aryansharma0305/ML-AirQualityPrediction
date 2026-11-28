"""Audit saved predictions, create analyses A/B/E and a readable HTML report."""
from pathlib import Path
import json, shutil, html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import nbformat as nb

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parents[1]
SUP=HERE/'support'; FIG=SUP/'figures'; TAB=SUP/'tables'
for p in (FIG,TAB): p.mkdir(parents=True,exist_ok=True)
S1=ROOT/'1_preprocesssinng and EDA'; S2=ROOT/'2_FeatureEngineering'; S3=ROOT/'3_ModelAnalysis'
r=pd.read_csv(S3/'results/benchmark_metrics.csv'); test=r[r.split.eq('test')].copy()
baseline=float(test.loc[test.model.eq('Persistence'),'MAE'].iloc[0])
test['MAE_reduction_vs_persistence']=baseline-test.MAE
test['improvement_pct']=100*(baseline-test.MAE)/baseline
test.to_csv(TAB/'model_improvements.csv',index=False)
tuning=pd.read_csv(S3/'results/tuning_results.csv')
paired=test[~test.model.isin(['Persistence','SeasonalMedian'])].pivot(index='model',columns='PCA',values='MAE')
paired['PCA_change_pct']=100*(paired.with_PCA-paired.without_PCA)/paired.without_PCA
paired.to_csv(TAB/'pca_ablation.csv')
def save(name):
    plt.tight_layout(); plt.savefig(FIG/name,dpi=150,bbox_inches='tight'); plt.close()
paired[['without_PCA','with_PCA']].plot.bar(figsize=(10,5)); plt.ylabel('Test MAE (µg/m³)'); plt.title('A: PCA ablation, identical test rows'); save('pca.png')
raw=pd.read_parquet(S1/'data/retained_106_features.parquet')
meta=raw[raw.split.eq('test')][['StationId','City','target_datetime','target_pm25_t24','latitude','longitude']]
allp=[]; grouped=[]
for path in sorted((S3/'data').glob('predictions_*.parquet')):
    name=path.stem.removeprefix('predictions_')
    d=pd.read_parquet(path).merge(meta,on=['StationId','target_datetime'],validate='one_to_one')
    assert len(d)==51578 and np.allclose(d.actual,d.target_pm25_t24)
    d['branch']=name; d['error']=d.predicted-d.actual; d['abs_error']=d.error.abs()
    d['month']=d.target_datetime.dt.month; d['hour']=d.target_datetime.dt.hour
    d['level']=pd.cut(d.actual,[-np.inf,30,60,90,120,250,np.inf],labels=['≤30','30–60','60–90','90–120','120–250','>250'])
    for dim in ['month','hour','City','StationId','level']:
        g=d.groupby(dim,observed=True).agg(n=('actual','size'),MAE=('abs_error','mean'),bias=('error','mean')).reset_index()
        g['dimension']=dim; g['branch']=name; g=g.rename(columns={dim:'group'}); grouped.append(g)
    allp.append(d)
errors=pd.concat(grouped,ignore_index=True); errors.to_csv(TAB/'error_slices.csv',index=False)
fig,axes=plt.subplots(4,4,figsize=(14,13));
for ax,d in zip(axes.flat,allp):
    s=d.sample(1800,random_state=42); ax.scatter(s.actual,s.predicted,s=2,alpha=.2); ax.plot([0,700],[0,700],'r--',lw=1)
    ax.set(xlim=(0,700),ylim=(0,700),title=d.branch.iloc[0],xlabel='Actual',ylabel='Predicted')
for ax in axes.flat[len(allp):]: ax.axis('off')
fig.suptitle('B: Actual versus predicted PM2.5 — all branches'); save('predictions.png')
fig,axes=plt.subplots(2,1,figsize=(12,8))
for dim,ax in zip(['month','hour'],axes):
    actual=allp[0].groupby(dim).actual.mean(); ax.plot(actual.index,actual.values,'k--',lw=3,label='Actual')
    for d in allp:
        m=d.groupby(dim).predicted.mean(); ax.plot(m.index,m.values,alpha=.7,label=d.branch.iloc[0])
    ax.set(xlabel=dim,ylabel='Mean PM2.5',title=f'B: Test {dim} pattern (January–June 2020 only)')
axes[0].legend(fontsize=6,ncol=3); save('patterns.png')
heat=errors[errors.dimension.eq('level')].pivot(index='branch',columns='group',values='MAE').reindex(columns=['≤30','30–60','60–90','90–120','120–250','>250'])
plt.figure(figsize=(11,7)); sns.heatmap(heat,annot=True,fmt='.1f',cmap='YlOrRd'); plt.title('E: MAE by actual pollution band'); save('extremes.png')
city=errors[errors.dimension.eq('City')].pivot(index='branch',columns='group',values='MAE')
plt.figure(figsize=(15,7)); sns.heatmap(city,cmap='YlOrRd'); plt.title('E: City-level MAE; see CSV for sample counts'); save('cities.png')
# One event window selected from actual values, identically for every model.
reference=allp[0]; peak=reference.loc[reference.actual.idxmax()]; sid=peak.StationId; center=peak.target_datetime
plt.figure(figsize=(13,5))
for d in allp:
    s=d[(d.StationId==sid)&((d.target_datetime-center).abs()<=pd.Timedelta(days=3))].sort_values('target_datetime')
    plt.plot(s.target_datetime,s.predicted,alpha=.6,label=d.branch.iloc[0])
s=reference[(reference.StationId==sid)&((reference.target_datetime-center).abs()<=pd.Timedelta(days=3))].sort_values('target_datetime')
plt.plot(s.target_datetime,s.actual,'ko--',label='Actual',lw=2); plt.legend(fontsize=6,ncol=3); plt.ylabel('PM2.5'); plt.title(f'B/E: Largest observed test episode at {sid}; sampled timestamps, not a complete hourly series'); save('episode.png')
def table(d): return d.to_html(index=False,float_format=lambda x:f'{x:.3f}',border=0)
def pic(name,caption): return f'<figure><img src="support/figures/{name}"><figcaption>{caption}</figcaption></figure>'
issues=pd.DataFrame([
['Blocking','ERA5 is delayed reanalysis','Replace with observations or forecasts actually available by issue time; rebuild weather and wind-weighted fires.'],
['Blocking','QC R5 reads the next hour','Make sensor QC causal and rebuild affected lags and rolling values.'],
['Important','Profiles use all 2015–18 for earlier training rows','Use expanding historical imputation; evaluate realistic outage masks.'],
['Important','Selection precedes inner validation; encoding vocabulary sees all splits','Nest selection and all learned preprocessing inside validation; use training-only category vocabulary with unknown handling.'],
['Important','Two parameter draws, fixed tree counts','Expand and retain every trial; current files record only winners, so tuning gain versus defaults is unknown.'],
['Important','Class weights recorded but not consumed','Current task is regression with derived alerts. Tune a direct classifier separately only if that target is adopted.'],
['Important','Feature count and outlier treatment','70 includes one-hot columns; no evidence 70 is optimal. Outliers are flagged, not repaired; original QC carries assumptions about zeros and faults.'],
['Important','Policy/source latency','Confirm FIRMS publication latency and lockdown announcement timing. Festival dates alone are known in advance.'],
['Remaining PDF work','Mandatory integrated UI','No UI is delivered in these four stages. Efficiency, robustness and SHAP are not claimed as completed optional activities.'],
['Reporting','Poor label and PR-AUC terminology','>90 at one future hour is a PM2.5 threshold, not official multi-pollutant AQI. PR-AUC here is average precision using predicted concentration as ranking score.'],
],columns=['Priority','Finding','Required action'])
issues.to_csv(TAB/'pdf_validation.csv',index=False)
body='<h1>Air quality pipeline: decisions, results and remaining work</h1><p>Retrospective experiment · 250,004 station-hour rows · 70 selected predictors · 24-hour PM2.5 target</p>'
body+='<h2>What the results mean</h2><p>The data meets the scale requirement and supports a useful retrospective comparison. It does not yet support a real-time forecast claim: delayed weather and future-dependent cleaning must be corrected. XGBoost without PCA has the lowest observed test MAE. Model choice should be settled using validation before any fresh final test.</p>'
body+='<h2>How we built the pipeline, and why</h2><ol><li>CPCB measurements provide the target and pollution history. ERA5 adds dispersion/weather drivers; NASA FIRMS adds fire exposure; calendar and station metadata add known context. The original join uses station/hour, nearest weather cell and spatial fire radii. The three imputation variants are versions of this same joined data, not independent sources.</li><li>Sensor QC marks suspicious readings missing. Six-hour forward fill followed by a training seasonal profile preserves short-term persistence; profile-only and unfilled variants support comparison. Targets are never imputed. Existing masking results favor forward fill plus profile, but masks do not fully represent real outages.</li><li>All 106 source predictors are retained before selection. Standard scaling is fitted on 2015–18 rows. Categories gain one-hot columns; original arbitrary codes are excluded from selection. Train quantile fences add outlier flags while preserving severe events. Imbalance is measured rather than resampling evaluation rows.</li><li>Spearman association, mutual information and Extra Trees rank candidates on 20,000 training rows (10,000 for mutual information). Their equal percentile-rank consensus selects 70 of 212 eligible encoded features. This balances coverage and size but is not a validated optimal count.</li><li>All seven model families use identical splits: 109,889 training rows, 88,537 validation rows, and 51,578 test rows. Persistence uses unscaled current PM2.5; seasonal median uses training station/month/hour with city and global fallback.</li></ol>'
body+='<h2>Hyperparameter tuning: exactly what happened</h2><p>RandomizedSearchCV sampled two settings for each of seven families and each PCA branch: 14 searches and 56 fold fits. Searches use 8,000 evenly spaced training rows, rolling 2017 and 2018 validation years, a 24-clock-hour embargo, negative MAE, seed 42 and two parallel workers. Winners refit on all 2015–18 training rows. PCA/scaling are refitted inside each fold; the upstream feature screen and imputation are not, which limits inner-CV validity. Tree counts are fixed rather than optimized. This is a small first pass, not exhaustive optimization. No default-model control was saved, so we cannot quantify the improvement caused by tuning.</p>'+table(tuning[['model','PCA','best_cv_MAE','best_params']])
body+='<h2>Exact test results and improvements</h2><p>Positive improvement means lower MAE than persistence. Formula: 100 × (persistence MAE − model MAE) / persistence MAE. All numbers use the same 2020 test rows; they are point estimates without uncertainty intervals.</p>'+table(test.sort_values('MAE')[['model','PCA','MAE','RMSE','R2','F1_poor','PR_AUC_poor','MAE_reduction_vs_persistence','improvement_pct']])
body+='<h2>A — Feature analysis through PCA ablation</h2><p>32 components retain 95.12% of training variance. Every tested family has higher MAE with PCA. The paired experiment measures the PCA representation effect with independently selected hyperparameters; it does not isolate tuning from representation. Individual feature/group-removal ablations were not run.</p>'+table(paired.reset_index())+pic('pca.png','Same target, splits and source features; larger MAE is worse.')
body+='<h2>B — Data and prediction visualization</h2><p>All 14 branches are shown using the same rows and random seed. The test covers only January–June, so these curves cannot establish full-year seasonality. Underprediction away from the diagonal at high concentrations matters for warnings.</p>'+pic('predictions.png','Matched prediction comparisons across every family and PCA mode.')+pic('patterns.png','Mean predictions versus actual month/hour patterns.')+pic('episode.png','One shared extreme episode selected using observed targets, not favorable model performance.')
body+='<h2>E — Error analysis</h2><p>Error summaries cover month, hour, city, station and pollution band for every branch. Counts are retained in support/tables/error_slices.csv. Severe-band errors are much larger than aggregate MAE; city comparisons are descriptive because sample sizes and pollution levels differ. A low unseen-station MAE is not proof of successful new-city forecasting.</p>'+pic('extremes.png','MAE conditioned on actual pollution level, in µg/m³.')+pic('cities.png','Spatial error pattern; no causal attribution to location.')
body+='<h2>Question-paper validation and priorities</h2><p>PDF pages 1–4: scale, real sources, explicit horizon, missingness comparison and chronological evaluation are represented, with the leakage limitations below. Page 5: seven tree/boosting families, PCA comparison and baselines are present. The optional activities delivered here are A, B and E, systematically across all model branches. Page 6: the integrated UI remains outstanding. The PDF says “all prescribed boosting types” without enumerating them here; confirm the seven repository families against the course list.</p>'+table(issues)
body+='<h2>What to do next</h2><p>First rebuild causal source features and preprocessing. Then nest feature selection inside rolling validation, increase tuning coverage, choose the model using validation, and reserve a new untouched test period. Add confidence intervals with time/station blocks and an integrated UI. Preserve the current outputs as a documented retrospective baseline.</p><p>Source: ../Topic6_Air_Quality_Prediction.pdf; stage 1 review and manifests; stage 2 rankings; stage 3 metrics, tuning winners and saved predictions. No model was retrained for this report.</p>'
css='body{font:16px/1.6 system-ui;max-width:1200px;margin:40px auto;padding:0 24px;color:#203040}h1,h2{color:#153c59}table{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow:auto}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left}th{background:#eaf2f7}img{max-width:100%}figcaption{color:#536575}li{margin:12px 0}'
(HERE/'FINAL_REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>Air quality pipeline report</title><style>'+css+'</style>'+body,encoding='utf-8')
shutil.copy2(S1/'results/ydata_profile.html',S1/'EDA_PROFILE.html')
# Keep notebook changes idempotent; preserve original executed cells and add substantive analysis code.
def extend(path,cells):
    book=nb.read(path,as_version=4); book.cells=[c for c in book.cells if 'review_extension' not in c.metadata.get('tags',[])]
    for c in cells: c.metadata['tags']=['review_extension']
    book.cells.extend(cells); nb.write(book,path)
md=nb.v4.new_markdown_cell; code=nb.v4.new_code_cell
extend(S1/'01_EDA_and_Preprocessing.ipynb',[
md('## Review extension: missingness by pollutant and correlation\nThese charts use full-sample missingness and training-only correlation. Correlation indicates redundancy, not causation. The HTML report is available at `EDA_PROFILE.html`; its profiling sample is 3,000 rows and 14 columns, not all 106 predictors.'),
code("import seaborn as sns\nmissing=pd.read_csv(R/'missingness_comparison.csv').nlargest(15,'none_missing_pct')\nimport matplotlib.pyplot as plt\nmissing.set_index('feature').none_missing_pct.plot.barh(figsize=(9,5)); plt.xlabel('Missing % before filling'); plt.show()\nsource=pd.read_parquet(D/'retained_106_features.parquet'); pol=['pm25_t0','pm10_t0','no2_t0','co_t0','o3_t0','met_ws','met_blh','met_t2m']\nsns.heatmap(source.loc[source.split.eq('train'),pol].corr(method='spearman'),vmin=-1,vmax=1,cmap='coolwarm'); plt.title('Training Spearman correlation'); plt.show()")])
extend(S2/'02_Feature_Engineering.ipynb',[
md('## Review extension: agreement between selection methods\nDifferent rankings need not agree. Strong correlation alone is not independent predictive value. Mutual information currently treats one-hot variables as continuous; a future rebuild should mark discrete columns explicitly. Selection must also be repeated inside tuning folds.'),
code("score_cols=['abs_spearman_rank','mutual_information_rank','extra_trees_importance_rank']\nimport seaborn as sns\nsns.heatmap(rank.head(25).set_index('feature')[score_cols],cmap='viridis_r'); plt.title('Top 25: rank agreement (smaller is better)'); plt.show()")])
extend(S3/'03_Model_Analysis.ipynb',[
md('## Review extension: improvements and validation-to-test shift\nUse validation for model choice. A lower 2020 error can reflect lower pollution and lockdown changes; it is not itself evidence of temporal robustness. No saved default control permits a causal claim about gains from tuning.'),
code("base=float(r.loc[(r.model=='Persistence')&(r.split=='test'),'MAE'].iloc[0]); comparison=r[r.split=='test'].copy(); comparison['improvement_pct']=100*(base-comparison.MAE)/base; display(comparison[['model','PCA','MAE','improvement_pct']].sort_values('MAE'))\nshift=r.pivot(index=['model','PCA'],columns='split',values='MAE'); shift.plot.bar(figsize=(12,5)); plt.ylabel('MAE'); plt.title('Validation versus test distribution'); plt.tight_layout(); plt.show()")])
book=nb.v4.new_notebook(cells=[md('# 4. Additional analyses A, B and E\nThis notebook uses saved predictions across all seven models and both PCA modes. Read `FINAL_REPORT.html` for the complete decisions and limitations.'),code("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\nHERE=Path.cwd(); T=HERE/'support/tables'; F=HERE/'support/figures'"),md('## A: PCA ablation\nCompare independently tuned PCA and original-feature branches. This is the PCA part of option A; feature-group removal has not been measured.'),code("display(pd.read_csv(T/'pca_ablation.csv')); display(Image(filename=str(F/'pca.png')))"),md('## B: Predictions and pollution episodes\nAll models use matched rows. The shared event window is chosen from the highest actual test concentration. Samples have gaps, so connecting lines do not imply continuous observations.'),code("for name in ['predictions.png','patterns.png','episode.png']:\n    display(Image(filename=str(F/name)))"),md('## E: Error patterns\nUse both error and row counts to interpret slices. These analyses locate failures; they cannot prove their causes.'),code("e=pd.read_csv(T/'error_slices.csv'); display(e.head()); display(Image(filename=str(F/'extremes.png'))); display(Image(filename=str(F/'cities.png')))"),md('## PDF guardrails\nThese retrospective results still require causal source reconstruction, nested preprocessing and a stronger tuning budget. The mandatory UI is not part of the four analysis stages.'),code("display(pd.read_csv(T/'pdf_validation.csv'))")],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
nb.write(book,HERE/'04_Additional_Analysis.ipynb')
(HERE/'README.md').write_text('# Additional analyses\n\nOpen **FINAL_REPORT.html** for the readable end-to-end report. Open **04_Additional_Analysis.ipynb** for analyses A (PCA ablation), B (predictions), and E (errors). Supporting tables and figures are under `support/`; generation code is under `scripts/`.\n\nRun `python "4_AdditionalAnalysis/scripts/build_report.py"` from the repository root. This refreshes the report and notebook extensions without retraining. Execute notebooks afterward to refresh their outputs. The existing stage-3 notebook builder recreates the base notebooks; rerun this report builder after it to restore the review extensions.\n',encoding='utf-8')
print('Report, 6 figures, comparison tables and four updated notebooks created.')
