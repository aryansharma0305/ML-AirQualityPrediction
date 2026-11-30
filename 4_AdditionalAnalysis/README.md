# Stage 4 — Additional analysis

Three of the PDF's six analyses (2 marks each), **each run across all seven model families**, plus one bonus. Open
**`04_Additional_Analysis.ipynb`** for the figures, tables and interpretation.

| Activity | Script | Key result |
|---|---|---|
| **A. Feature analysis & ablation** | `01_ablation.py` (77 refits), `05_ablation_figure.py` | Removing pollutant history costs +3.4 to +4.3 µg/m³ MAE (2019) for every model. Meteorology is the only other family that clearly matters. Using all 110 candidates is slightly worse than the selected 80, and top-40 is as good. PCA hurts every model. A perfect weather forecast would cut MAE by 3–6 %. |
| **E. Error analysis** | `02_errors.py` | Models gain most over persistence in winter (+14–17 %) and least post-monsoon. They over-forecast clean air and under-forecast severe air. When tomorrow is like today (40 % of hours) persistence wins; the 5 % of hours with changes above 100 µg/m³ carry 27 % of the error. Model errors correlate at 0.9+, so ensembling gains nothing. |
| **F. Interpretability & explainability** | `03_explain.py` | Joint-family permutation importance, SHAP (6 tree models) and partial dependence. The ranking is the same for every model (pollution history ≫ weather > calendar, location > fires). 87.5 % of the physics sign checks pass: wind, boundary layer, ventilation, rain and temperature all lower PM2.5, and fires raise it. Stagnation is the one counter-intuitive exception (explained). |
| C. Model efficiency (bonus) | `04_efficiency.py` | Pareto front: Decision Tree, LightGBM, Random Forest. LightGBM gives near-best accuracy with 8.5 s training, 1.6 ms per forecast and 1.6 MB, against Random Forest's 47 s, about 0.1 s and 84 MB. |

## Run

Requires stage-3 outputs (`3_ModelAnalysis/data/models/` and `predictions/`). From the repository root:

```bash
python 4_AdditionalAnalysis/scripts/run_all.py      # ~1.2 h, one analysis at a time
```

On a machine with less than 16 GB of RAM, run the steps one at a time. Running them in parallel was OOM-killed on a 13 GB laptop.
`01_ablation.py` uses 4 parallel workers (`n_jobs`); raise it with more memory.

## Outputs

* `results/*.csv|json`:
  * `ablation.csv`;
  * `errors_by_*.csv`, `bias_by_band.csv`, `error_correlation.csv`, `errors_extremes.csv`;
  * `permutation_importance*.csv`, `shap_importance.csv`, `partial_dependence.csv`, `physics_check.csv`;
  * `efficiency_table.csv`, `*_summary.json`.
* `results/figures/*.png`: every figure in the notebook. The dashboard's *Model performance* tab also shows several of them.
