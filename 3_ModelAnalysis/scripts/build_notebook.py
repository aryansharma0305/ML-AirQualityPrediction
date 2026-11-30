"""Write and execute 03_Model_Analysis.ipynb from the saved results."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 3 — Model benchmarking

All prescribed techniques — **PCA, Decision Tree, Random Forest and the boosting family (AdaBoost, Gradient Boosting, XGBoost, LightGBM,
CatBoost)** — are trained and compared on the **same rows, splits, 80 features and target**. The target is PM2.5 at t + 24 h; the alert label is
PM2.5 > 90 µg/m³ ("Poor or worse").

| PDF requirement (Model Benchmarking, 5 marks) | Where |
|---|---|
| Decision Tree, Random Forest, all boosting types on the same splits and target | §3–§5 |
| PCA fitted on the training period, explained variance, with vs without | §2, §5, §7 |
| MAE, RMSE, R² (regression); precision, recall, F1, PR-AUC (unhealthy-air classification) | §5–§6 |
| Persistence baseline (plus seasonal) and a clear comparison | §1, §5, §8 |
| "Both" framing: classification derived from the forecast **vs a direct classifier** | §6 |
| Extremes: error on the top 5 % / 1 %, recall of Very Poor and Severe hours | §5–§6 |
| Validation matching the spatial decision (known / new stations, new cities, walk-forward) | §8–§9 |

Data: `2_FeatureEngineering/data/final_dataset.parquet`. Train = targets in 2015–18 (131,806 rows), validation = 2019 (106,271), test = Jan–Jun 2020
(61,900). Run (~1 h, from the repository root): `python 3_ModelAnalysis/scripts/run_all.py`.

**Protocol — the test period is used once.** Hyper-parameters are chosen on validation MAE, and alert thresholds on validation F1. Everything
is then refitted on training data only and scored on 2020 without further changes.
""")
code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display
pd.set_option('display.max_columns', 40); pd.set_option('display.width', 220); pd.set_option('display.precision', 3)
R = Path('results'); FIG = R / 'figures'
def show(name, width=850): display(Image(filename=str(FIG / name), width=width))
def j(name): return json.loads((R / name).read_text())
ORDER = ['DecisionTree', 'RandomForest', 'AdaBoost', 'GradientBoosting', 'XGBoost', 'LightGBM', 'CatBoost']
bm = pd.read_csv(R / 'benchmark_metrics.csv'); bl = pd.read_csv(R / 'baseline_metrics.csv')
""")

md("""
## 1. Baselines

* **Persistence:** "tomorrow at this hour = now", i.e. PM2.5 at t + 24 h = PM2.5 at t. This is the PDF's minimum baseline.
* **Seasonal median:** the training-period median of the station × month × hour of the target (falling back to the city, then to month × hour).

Both are also turned into alerts (forecast ≥ a threshold chosen on 2019).
""")
code("bl[bl.subset == 'all'][['model', 'split', 'MAE', 'RMSE', 'R2', 'MAE_top5pct', 'precision', 'recall', 'F1', 'PR_AUC', 'threshold']]")
md("""
Persistence is strong: PM2.5 has a 24-hour autocorrelation of 0.71 (stage 1). The seasonal median is much weaker. Its R² on 2020 is close to zero
because the lockdown pushed concentrations far below their usual seasonal level. A useful model has to beat **persistence**.
""")

md("## 2. PCA (fitted on training rows only)")
code("""
p = j('pca_summary.json')
display(pd.Series({k: p[k] for k in ('fit_rows', 'n_features', 'components_for_variance', 'n_components_used', 'variance_used')}).to_frame('value'))
show('pca_variance.png'); show('pca_loadings.png', 950)
""")
md("""
The 80 standardised features need **42 components to keep 95 % of the variance**. The components can be read physically:
* PC1 is the pollution level (smoothed PM2.5 history);
* PC2 is humidity and boundary-layer height;
* PC3 is dispersion (minimum BLH, wind, stagnation);
* PC4 is fires;
* PC5 is season.

In each "with PCA" model the scaler and PCA sit inside a pipeline that is fitted on the training rows only.
""")

md("""
## 3. Models and hyper-parameter tuning

| Family | Fixed settings | Tuned on 2019 |
|---|---|---|
| Decision Tree | — | max depth, min samples per leaf |
| Random Forest | 300 trees, 50 % bootstrap | max features, min samples per leaf |
| AdaBoost | 60 trees, learning rate 0.1 | base tree depth |
| Gradient Boosting (sklearn) | 200 trees, lr 0.1, subsample 0.5 | max depth |
| XGBoost | 600 trees, lr 0.05, subsample/colsample 0.8 | max depth |
| LightGBM | 600 trees, lr 0.05, subsample/colsample 0.8 | number of leaves |
| CatBoost | 800 iterations, lr 0.08 | depth |

Each setting is fitted on 2015–18 and scored by MAE on 2019. The best regression setting is reused for that family's direct classifier and its
PCA branch, a simplification that keeps the budget equal across families. The grids are small and centred on the parameter that controls
complexity. Wider searches are possible, but the stage-2 selection curve showed that the gains are within about 1 %.
""")
code("""
t = pd.read_csv(R / 'tuning_results.csv')
display(t.sort_values(['model', 'val_MAE']).round(2))
pd.Series(j('best_params.json')).to_frame('chosen')
""")

md("## 4. Training protocol")
code("pd.Series(j('benchmark_manifest.json')).to_frame('value')")

md("## 5. Regression results (2020 test)")
code("""
t = pd.read_csv(R / 'summary_regression_test.csv')
t['MAE vs persistence'] = (1 - t.MAE / t.loc[t.model == 'Persistence', 'MAE'].iloc[0]).map('{:+.1%}'.format)
t
""")
code("show('model_comparison_mae.png')")
code("""
v = bm[(bm.subset == 'all') & (bm.approach == 'regression')].pivot_table(index='model', columns=['split', 'pca'], values='MAE').reindex(ORDER)
v.columns = [f'{s} MAE ' + ('with PCA' if p else 'without PCA') for s, p in v.columns]
v.round(2)
""")
md("""
**Reading the table.**
* **Six of the seven families beat persistence** on the 2020 test without PCA. Random Forest (21.55), Gradient Boosting (21.72) and LightGBM
  (21.93) form a leading group within 2 % of each other, followed by CatBoost, XGBoost and the Decision Tree. The best model is 8 % better than
  persistence (23.52) and has R² 0.62 against 0.49.
* **AdaBoost is the exception.** It beat persistence on 2019 (31.1 vs 32.2) but not on 2020 (24.6 vs 23.5). It over-forecasts everywhere (bias about
  +10 µg/m³). Its boosting re-weights the training rows towards its largest errors, which are high-pollution winter hours, and that pushes the whole
  forecast up. Its alerts are still better than persistence's (§6).
* The gap to persistence is larger on 2019 (about 12 %) than on 2020 (about 8 %). The 2020 test is dominated by clean, stable lockdown weeks in which
  "tomorrow = today" is already very good (§8).
* **The models pull forecasts towards the typical value.** On the test they over-forecast the cleanest half of hours by about +13 µg/m³ and
  under-forecast the worst 1 % by about −160 µg/m³, more than persistence does (−112). On the top 1 % no model beats persistence's MAE. This is the
  main weakness for an early-warning system and is the focus of the error analysis stage.
""")

md("""
## 6. Classification: alerts derived from the forecast vs a direct classifier

The PDF's third framing. For each family we compare:
* **derived:** the regressor's PM2.5 forecast, alert if it is at least *x* µg/m³;
* **direct:** a classifier of the same family trained on the label PM2.5 > 90, alert if P(Poor) is at least *p*.

Both thresholds maximise F1 on 2019 and are applied unchanged to 2020. PR-AUC does not depend on any threshold.
""")
code("""
c = pd.read_csv(R / 'summary_classification_test.csv')
c[c.model.isin(ORDER + ['Persistence'])].sort_values(['model', 'approach'])
""")
code("show('classification_derived_vs_direct.png', 950)")
code("show('pr_curves.png', 600)")
md("""
**Findings**
* **Every family beats persistence on alerts**, in both framings, including AdaBoost. F1 is 0.69–0.72 against 0.68 for persistence, and PR-AUC
  is 0.74–0.78 against 0.72.
* **The two framings are close.** F1 differs by at most 0.008. The direct classifier has a slightly higher PR-AUC for every family (+0.003 to +0.014)
  because it optimises the alert boundary itself. The derived alert comes free with the forecast and gives a PM2.5 number that can be explained to
  the public. Because the difference is this small, one regressor can serve both the forecast and the warning.
* The F1-optimal thresholds chosen on 2019 are 87.5–92.5 µg/m³ for derived alerts and 0.36–0.44 for probabilities. These are close to the
  natural cut-offs of 90 and 0.5; the probability threshold is lower because Poor hours are the minority class.
* **Very Poor (> 120) hours are caught 87–89 % of the time and Severe (> 250) hours 97 %,** against 82 % and 96 % for persistence. Missed alerts
  concentrate just above the 90 µg/m³ boundary.
""")

md("## 7. The effect of PCA")
code("""
d = bm[(bm.subset == 'all') & (bm.split == 'test')]
r = d[d.approach == 'regression'].pivot_table(index='model', columns='pca', values='MAE').reindex(ORDER)
k = d[d.approach == 'direct classifier'].pivot_table(index='model', columns='pca', values='PR_AUC').reindex(ORDER)
pd.DataFrame({'MAE no PCA': r[False], 'MAE PCA': r[True], 'MAE change': r[True] - r[False],
              'PR-AUC (direct) no PCA': k[False], 'PR-AUC (direct) PCA': k[True]}).round(3)
""")
md("""
PCA makes **every** tree model worse. That is expected:
* **Trees do not need decorrelated inputs.** They choose single features and thresholds, so PCA removes nothing that hurts them.
* **PCA blurs the key signals.** Projecting onto variance directions mixes the single most informative input (current PM2.5) with dozens of
  weaker ones, so each split becomes less clean.
* **Variance is not the same as relevance.** The 5 % of variance discarded is not necessarily the 5 % of signal that matters for the target.

PCA does cut the input size roughly in half and speeds up some models (see `efficiency.csv`). It would matter more for distance- or
linear-based models, which are not part of this benchmark.
""")

md("## 8. Known vs new stations, and the 2020 lockdown phases")
code("""
display(pd.read_csv(R / 'mae_by_subset_test.csv', index_col=0))
show('skill_by_subset.png')
""")
md("""
* **Known stations** carry the gain: the best models are 10 % better than persistence there (23.9 vs 26.5).
* **New stations** (33 stations with no training rows, mostly cleaner sites) show **no clear gain**. Only the Random Forest beats persistence on
  the 2020 new-station rows (15.7 vs 16.1); the boosted models are 1–12 % worse. On 2019 new stations the picture is mixed. The models transfer
  to unseen stations at roughly persistence level, not better. Their low absolute error at new stations reflects cleaner air, not better skill.
* **Lockdown (25 Mar – 31 May 2020)** is the hardest period in which to add value. Concentrations were low and steady, so persistence is near-optimal
  (16.1), and the models, trained on pre-COVID emissions, forecast too high (bias +4 to +9 µg/m³). Only the Random Forest edges persistence there.
* **Pre-lockdown winter** is where the models earn their keep: 10–11 % better than persistence for the best families (28.8–29.2 vs 32.4).
""")

md("## 9. Walk-forward years and unseen cities")
code("""
sc = pd.read_csv(R / 'scenario_metrics.csv')
display(sc.pivot_table(index='model', columns='fold', values='MAE').round(2))
display(sc[sc.model == 'Persistence'][['fold', 'eval_cities', 'fit_rows', 'eval_rows']])
show('scenario_skill.png', 950)
""")
md("""
* **Walk-forward:** every family beats persistence in both years. Fitted only on 2015–17, with far fewer stations, the models are 4–11 %
  better on 2018. On 2019, which includes the Oct–Dec burning season that the 2020 test lacks, the leading families are 11–12 % better. The skill
  is not an artefact of one test period.
* **Leave-city-out (new cities):**
  * **The Random Forest is the only family that beats persistence in all five folds** (+7 to +13 %).
  * Gradient Boosting and LightGBM beat it in four of five folds. All boosted families lose on fold 1 (Bengaluru, Brajrajnagar, Chandigarh,
    Gurugram, Visakhapatnam), a mixed group of clean southern and polluted northern sites.
  * CatBoost is 15 % worse than persistence on fold 3 (Lucknow, Patna, Jaipur, …).
  * **Delhi** alone is fold 0. Every family beats persistence there (+5 to +11 %), even though no Delhi station was in training.

So the models carry over to new cities, but not reliably for every family. Random Forest's averaging over many decorrelated trees makes it the
most robust family when transferred to new places.
""")

md("## 10. Efficiency (input to analysis C)")
code("""
e = pd.read_csv(R / 'efficiency.csv')
display(e.pivot_table(index='model', columns=['task', 'pca'], values=['fit_s', 'size_mb']).reindex(ORDER).round(2))
show('accuracy_vs_cost.png', 700)
""")

md("""
## 11. Conclusions

1. **Six of seven prescribed models beat persistence** on the untouched 2020 test (best: Random Forest MAE 21.55, Gradient Boosting 21.72,
   LightGBM 21.93, against 23.52). AdaBoost over-forecasts and does not. LightGBM reaches near-best accuracy at about a sixth of the Random
   Forest's training time.
2. **PCA keeps 95 % of the variance with 42 of 80 components but makes every model worse**, so the final models use the original features.
3. **Alerts derived from the forecast are almost as good as a dedicated classifier** (F1 within 0.008; PR-AUC 0.003–0.014 lower). Every
   family's alerts beat persistence, so one regressor can serve both the forecast and the early warning.
4. **The skill comes from known stations and from polluted seasons** (about 10 % better than persistence). It mostly disappears at new stations
   and during the clean lockdown months, where persistence is near-optimal. Walk-forward years (2018, 2019) confirm the skill for every family.
   Across unseen cities only the Random Forest beats persistence in all five folds, which makes it the most robust choice for deployment.
5. **The models pull forecasts towards the typical value:** they over-forecast clean hours and under-forecast the worst 1 %, by more than
   persistence does. This is the key weakness for early warning and the focus of the error analysis stage.

**Outputs for later stages:**
* `data/predictions/<Model>_<raw|pca>_<val|test>.parquet`: forecasts and probabilities.
* `data/models/<Model>.joblib`: regressor + classifier + thresholds, no PCA, used by the UI.
* `results/*.csv`: every metric shown here.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, HERE / "03_Model_Analysis.ipynb")
print("notebook written and executed")
