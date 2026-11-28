"""Create the three explanatory, executable project notebooks."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]

def md(s): return nbf.v4.new_markdown_cell(s)
def code(s): return nbf.v4.new_code_cell(s)
def save(folder, name, cells):
    path = ROOT / folder / name
    book = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name":"Python 3", "language":"python", "name":"python3"}})
    nbf.write(book, path)
    print(path)

save("1_preprocesssinng and EDA", "01_EDA_and_Preprocessing.ipynb", [
md("# 1. Source review, EDA and preprocessing\n\n**Question paper:** forecast PM2.5 24 hours ahead using a real monitoring network, at least 100,000 rows and 50 features. This notebook reads the immutable CPCB, ERA5 and FIRMS source summaries and the three aligned imputation variants. All outputs are exploratory until the availability issues in `REVIEW.md` are fixed."),
code("from pathlib import Path\nimport json, pandas as pd\nfrom IPython.display import display, Image\nHERE=Path.cwd(); R=HERE/'results'; D=HERE/'data'\nprint('Folder:', HERE)"),
md("## Three independent sources and their join\nCPCB supplies measured station-hour pollutants, ERA5 supplies cell-level weather and FIRMS supplies fire detections. The existing scripts align CPCB in IST, weather by the latest ERA5 hour, and FIRMS at the first complete hour after detection. The original join is in `../scripts/data/06_build_hourly_features.py`; this stage reads it without changing source files."),
code("display(pd.DataFrame(json.loads((R/'source_summary.json').read_text())).T)"),
md("## Structural audit and target\nA row is one station at issue hour `t`; the target is measured PM2.5 at `t+24`. The poor label is target PM2.5 above 90 µg/m³. The three versions have the same keys and labels, so imputation can be compared fairly."),
code("audit=json.loads((R/'audit_results.json').read_text()); display(pd.Series({k:v for k,v in audit.items() if k not in ('missing_pct_none','class_rate_by_split')}, name='audit')); display(pd.DataFrame(audit['class_rate_by_split']).T)"),
md("## Missingness\nThis heatmap shows unfilled pollutant percentages by year. Station, season and pollutant missingness are also saved as CSVs. Missingness is not random; a zero or a long outage should not be silently interpreted as clean air."),
code("display(Image(filename=str(R/'missingness.png'))); display(pd.read_csv(R/'missing_by_station.csv').head())"),
md("## Seasonal pattern\nThe median target rises strongly in October–January and falls during the monsoon. This motivates calendar features and reporting errors separately by season; it is descriptive, not evidence of causal effects."),
code("display(Image(filename=str(R/'seasonality.png')))"),
md("## Hour of day and class balance\nThe hourly curve checks the diurnal signal. Poor episodes become less common from training to 2020 test, so accuracy alone would be misleading. Later model evaluation uses precision, recall, F1, PR-AUC and high-percentile PM2.5 error."),
code("display(Image(filename=str(R/'diurnal.png'))); display(Image(filename=str(R/'class_balance.png'))); display(pd.read_csv(R/'split_summary.csv'))"),
md("## Automated reports\nYData Profiling summarizes a bounded 3,000-row random sample; AutoViz creates seven plots from a smaller subset. These complement, but do not replace, the full-sample tables and plots above. Open the HTML report separately for its interactive detail."),
code("print(json.loads((R/'automated_eda_status.json').read_text())); print('Profile:', R/'ydata_profile.html'); print('AutoViz plots:', len(list((R/'autoviz').rglob('*.png'))))"),
md("## Cleaning, scaling, encoding and outliers\nThe source QC marks suspect sensor readings missing. We use its six-hour forward fill then training-period seasonal profile variant. The original 106 columns are preserved in `data/retained_106_features.parquet`. One-hot columns supplement the station, city, state, season and COVID codes. Continuous scaling is fit on the training period only. Outliers are flagged using train-only 0.1%/99.9% fences and genuine extreme targets remain intact. A training-only positive class weight is recorded; validation and test are never resampled."),
code("m=json.loads((R/'preprocessing_manifest.json').read_text()); display(pd.Series({k:m[k] for k in ['source_features_retained','matrix_features','train_class_weight_positive']})); display(pd.read_csv(R/'missingness_comparison.csv').sort_values('none_missing_pct', ascending=False).head(12)); print('Outlier fences:', len(json.loads((R/'outlier_fences.json').read_text())))"),
md("## Leakage decision\nThe PDF says every input must be available at forecast issue time. ERA5 here is delayed reanalysis, QC rule R5 checks the following hour, and historical profile filling can use later training years. `abl_tgt_*` is excluded entirely. **Therefore the prepared matrix is for retrospective analysis only.** See `REVIEW.md` for the feature-group guardrail and required rebuild."),
code("x=pd.read_parquet(D/'exploratory_scaled_matrix.parquet'); print('Prepared rows/columns:', x.shape, 'missing cells:', int(x.isna().sum().sum())); display(x.groupby('split').target_poor_t24.agg(['size','mean']))"),
md("## Reproduction\nRun `scripts/source_audit.py`, `scripts/audit.py`, `scripts/eda.py`, and `scripts/preprocess.py` from the repository root. They read existing sources and write only into this folder. The scripts are the reproducible implementation; this notebook explains their decisions and results.")
])

save("2_FeatureEngineering", "02_Feature_Engineering.ipynb", [
md("# 2. Feature engineering and selection\n\nThe preprocessing stage retains all 106 original forecast features. This stage adds valid one-hot representations of categorical codes and selects a **provisional 70** for the fixed 24-hour PM2.5 target. Selection is fitted on training years only."),
code("from pathlib import Path\nimport json, pandas as pd, matplotlib.pyplot as plt\nfrom IPython.display import display\nHERE=Path.cwd(); R=HERE/'results'; D=HERE/'data'\nrank=pd.read_csv(R/'feature_ranking.csv'); manifest=json.loads((R/'selection_manifest.json').read_text())"),
md("## Why 70?\nThe question paper requires more than 50 model features. Seventy keeps pollutant persistence, weather, fire, calendar, spatial and missingness signals while reducing the encoded candidate space. It is a working cutoff, not an optimally validated count. After correcting source-time leakage, compare several cutoffs by chronological validation."),
code("print('Selected:', manifest['selected_count'], 'of', len(rank), 'eligible encoded candidates'); display(rank.head(20)[['feature','abs_spearman','mutual_information','extra_trees_importance','consensus_score','reason']])"),
md("## Selection methods\nAbsolute Spearman correlation captures monotonic association; mutual information can capture nonlinear dependence; Extra Trees measures predictive split relevance. Their percentile ranks are averaged equally. These scores can share information and favor correlated PM2.5 lags, so they are screening evidence rather than an unbiased measure of unique causal contribution. The arbitrary integer category codes are excluded; one-hot categories remain eligible."),
code("fig,ax=plt.subplots(figsize=(9,7)); top=rank.head(20).iloc[::-1]; ax.barh(top.feature,top.consensus_score); ax.set(xlabel='Consensus score',title='Top 20 training-only candidates'); plt.tight_layout(); plt.show()"),
md("## Selected feature families\nThe mix helps check whether the ranking has collapsed entirely onto persistence. Presence in the top 70 does not prove a source is safe at issue time; current ERA5-based columns remain provisional."),
code("s=rank.loc[rank.selected_70,'feature']; family=s.map(lambda c: 'PM2.5' if c.startswith('pm25') else 'PM10' if c.startswith('pm10') else 'Weather' if c.startswith('met_') else 'Fires' if c.startswith('fire_') else 'Encoded location/time' if '_code_' in c or c.startswith('season_') else 'Other'); display(family.value_counts().rename_axis('family').to_frame('selected'))"),
md("## Output validation and next decision\nThe selected matrix keeps all 250,004 rows and target/split metadata. It has 70 numeric predictors and no missing values. The model stage should compare PCA and non-PCA branches on identical chronological splits, and revisit selection after the source rebuild."),
code("d=pd.read_parquet(D/'provisional_70_feature_matrix.parquet'); print('Shape:', d.shape, 'nulls:', int(d.isna().sum().sum())); display(d.groupby('split').target_poor_t24.agg(['size','mean']))"),
md("## Reproduction\nRun `scripts/select_features.py` from the repository root. Its fixed seed, 20,000 training-row ranking sample, 10,000-row mutual information subsample, and scores are documented in `results/selection_manifest.json` and `results/feature_ranking.csv`.")
])

save("3_ModelAnalysis", "03_Model_Analysis.ipynb", [
md("# 3. Model benchmark: PCA versus original features\n\nThe PDF requires PCA fit on training data only, prescribed tree and boosting methods, a persistence baseline, regression and unhealthy-air metrics, and chronological evaluation. This notebook reads a reproducible randomized-search benchmark. **Scores remain retrospective because source-time leakage identified in stage 1 has not been repaired.**"),
code("from pathlib import Path\nimport json, pandas as pd, matplotlib.pyplot as plt, seaborn as sns\nfrom IPython.display import display\nHERE=Path.cwd(); R=HERE/'results'; D=HERE/'data'\nprint('Benchmark data:', D)"),
md("## Design\nUse the same selected 70 features and PM2.5-at-24-hours target for every model. Fit on 2015–18, inspect 2019 validation, and hold 2020 test separate from tuning. Hyperparameters use parallel `RandomizedSearchCV` with 2017/2018 rolling folds and a 24-clock-hour embargo on 8,000 evenly spaced training rows. The two draws per model/PCA branch are a bounded first pass, not an exhaustive optimum. PCA is inside the search pipeline so each CV fold learns its own scaling and components."),
code("m=json.loads((R/'run_manifest.json').read_text()); display(pd.Series(m)); p=json.loads((R/'pca_summary.json').read_text()); display(pd.Series({k:p[k] for k in ['n_source_features','n_components','explained_variance_sum','fit_rows']}))"),
md("## PCA explained variance\nThe component count is chosen to retain at least 95% of training variance. PCA can compress correlated pollutant lags, but it may obscure rare-event and spatial signals; performance comparison is therefore required, not assumed."),
code("v=pd.Series(p['explained_variance_ratio']).cumsum(); v.plot(figsize=(8,4)); plt.axhline(.95,color='red',ls='--'); plt.xlabel('Components'); plt.ylabel('Cumulative explained variance'); plt.title('Training-period PCA'); plt.show()"),
md("## Tuning record\nEach family is searched separately for both feature representations. The table exposes the selected parameters and time cost so the comparison can be repeated or expanded."),
code("t=pd.read_csv(R/'tuning_results.csv'); display(t[['model','PCA','best_cv_MAE','best_params','tune_seconds']])"),
md("## Benchmark against persistence and seasonal median\nMAE and RMSE measure typical error; R² shows variance explained; top-percentile MAE checks severe episodes. The 90 µg/m³ threshold converts regression predictions to Poor alerts. PR-AUC ranks those alerts using continuous predicted PM2.5, while precision, recall and F1 use the fixed threshold."),
code("r=pd.read_csv(R/'benchmark_metrics.csv'); test=r.loc[r.split.eq('test')].sort_values('MAE'); display(test[['model','PCA','MAE','RMSE','R2','MAE_top5pct','MAE_top1pct','precision_poor','recall_poor','F1_poor','PR_AUC_poor']])"),
md("## PCA comparison\nCompare each family on the same 2020 rows. Negative `PCA_minus_raw_MAE` means PCA helped. The result is specific to this sample and does not establish a forecast until the stage-1 availability issues are corrected."),
code("pivot=test.loc[~test.model.isin(['Persistence','SeasonalMedian'])].pivot(index='model',columns='PCA',values='MAE'); pivot['PCA_minus_raw_MAE']=pivot['with_PCA']-pivot['without_PCA']; display(pivot.sort_values('PCA_minus_raw_MAE')); pivot[['without_PCA','with_PCA']].plot.bar(figsize=(10,4)); plt.ylabel('Test MAE (µg/m³)'); plt.title('Same models and test rows, PCA comparison'); plt.tight_layout(); plt.show()"),
md("## Episode behavior\nInspect actual versus predicted PM2.5 for the lowest-MAE model. The diagonal is ideal; underprediction at high values is especially important for public warning decisions."),
code("best=test.loc[~test.model.isin(['Persistence','SeasonalMedian'])].iloc[0]; pred=pd.read_parquet(D/f\"predictions_{best.model}_{best.PCA}.parquet\"); view=pred.sample(min(5000,len(pred)),random_state=42); plt.figure(figsize=(5,5)); plt.scatter(view.actual,view.predicted,s=4,alpha=.2); plt.plot([0,1000],[0,1000],'r--'); plt.xlim(0,700);plt.ylim(0,700);plt.xlabel('Actual');plt.ylabel('Predicted');plt.title(f'{best.model}, {best.PCA}');plt.show()"),
md("## Known and unseen stations\nThe PDF asks us to distinguish temporal from spatial generalization. Thirty-three test stations have no training rows. Compare errors by this split, but a lower unseen-station error can reflect a different pollution distribution and city mix."),
code("sp=pd.read_csv(R/'spatial_generalization.csv'); display(sp.loc[sp.branch.eq('XGBoost_without_PCA'),['station_group','rows','stations','MAE','RMSE','poor_prevalence']]); display(sp.pivot(index='branch',columns='station_group',values='MAE').round(2))"),
md("## Interpretation and next step\nThe result tables support a retrospective comparison only. Before reporting real forecasting performance, replace delayed ERA5 data, make QC R5 causal, refit historical imputation without later observations, and repeat the complete stage-1 to stage-3 pipeline. Also split performance by known/new station and city and expand tuning if the preliminary ranking is promising."),
md("The 70-feature screen was fitted on all 2015–18 rows before the inner tuning folds. Therefore inner CV estimates can be optimistic even though the 2019 and 2020 evaluations were held out. A final experiment should repeat feature selection inside every tuning fold after the source rebuild."),
md("## Reproduction\nRun `scripts/run_benchmark.py` from the repository root after stages 1 and 2. The script writes all metrics, tuning choices, predictions and PCA variance in this folder. It does not alter earlier folders.")
])


