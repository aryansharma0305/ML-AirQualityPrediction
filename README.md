# Air Quality Prediction

Predict station PM2.5 concentration 24 hours ahead using pollutant history, weather, fire exposure, location and calendar features.

## Start here

- **[Complete report](Air_Quality_Project_Report.pdf)**: decisions, source review, exact model comparisons, tuning, visualizations and limitations. Editable source: [LaTeX](Air_Quality_Project_Report.tex).
- **[_70Features_final.parquet](_70Features_final.parquet)**: 250,004 rows and exactly 70 selected predictors in frozen model order. These are already encoded/scaled model inputs, not raw measurements.
- **[Prediction UI](5/README.md)**: launch from the repository root with `./5/run.ps1`.

## Final dataset

Targets and identifiers are deliberately separate from the 70 predictors: [matching metadata](2_FeatureEngineering/data/final_dataset_metadata.parquet) contains station, city, state, issue time, target time, chronological split and the two targets. Both files have identical positional row order. Combine them before filtering, sorting or splitting; never include targets or split labels in model inputs.

```python
import pandas as pd
X = pd.read_parquet('_70Features_final.parquet')
meta = pd.read_parquet('2_FeatureEngineering/data/final_dataset_metadata.parquet')
train = meta['split'].eq('train')
X_train = X.loc[train]
y_train = meta.loc[train, 'target_pm25_t24']
```

Feature names, provenance, row count and file checksum are recorded in [the export manifest](2_FeatureEngineering/results/final_dataset_manifest.json). Rebuild with the project environment using `python 5/scripts/export_final_dataset.py`. “Final” identifies the frozen dataset used in this project; it does not resolve the documented source-time and validation limitations.

## Project structure

| Folder | Purpose |
| --- | --- |
| `1_preprocesssinng and EDA/` | Source audit, preprocessing notebook, profiling HTML and EDA |
| `2_FeatureEngineering/` | Ranking notebook, 70-feature selection and metadata |
| `3_ModelAnalysis/` | Chronological tuning and PCA/no-PCA model comparisons |
| `4_AdditionalAnalysis/` | Three additional analyses and readable HTML report |
| `5/` | Streamlit UI, exported model, tests and report/export scripts |
| `dataset/`, `scripts/`, `src/`, `notebooks/`, `reports/` | Original source pipeline and supporting materials, preserved |

Within stages, notebooks and READMEs are the entry points; scripts, data, results and support files are grouped in their respective subfolders. Local environments, caches and compilation intermediates are excluded from version control. Large intermediate datasets can be regenerated with the stage scripts.

## Results and limits

XGBoost without PCA achieved test MAE **22.04 micrograms/m³**, versus **24.01** for persistence (8.20% lower). The test period is January–June 2020. Source availability, future-dependent QC and non-nested feature selection remain limitations; consult the report before interpreting this as operational forecasting performance.

The UI runs the exported model for historical replay or a complete uploaded observation snapshot. Live weather is displayed separately. Time, location and weather alone cannot supply the pollutant-history and fire inputs needed for a current prediction. The project threshold above 90 micrograms/m³ is not an official AQI calculation.
