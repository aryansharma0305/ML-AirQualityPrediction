"""Write and execute 04_Additional_Analysis.ipynb from the saved results."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 4 — Additional analysis

The PDF asks for **any three of six** analyses, each "carried out systematically across the implemented models, with results, comparisons,
visualizations and interpretation". We do three graded analyses plus one bonus, and **every one covers all seven model families**:

| PDF activity | Here | What is measured |
|---|---|---|
| **A. Feature analysis & ablation** | §1 | remove each feature family; feature-selection alternatives; PCA; value of a perfect weather forecast |
| **E. Error analysis** | §2 | errors by season, hour, pollution band, size of change, city, extremes; error correlation between models; episode replay |
| **F. Interpretability & explainability** | §3 | joint and single-feature permutation importance, SHAP, partial dependence with a physics sign check |
| C. Model efficiency (bonus) | §4 | training time, prediction time, single-forecast latency and model size against accuracy |

All models are the stage-3 regressors (no PCA, tuned settings). Validation = 2019 and test = Jan–Jun 2020, as before.
Run: `cd 4_AdditionalAnalysis/scripts` then `python 01_ablation.py` (~45 min), `02_errors.py`, `03_explain.py`, `04_efficiency.py`,
`05_ablation_figure.py`, `build_notebook.py`. Run them one at a time on machines with less than 16 GB of RAM.
""")
code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display
pd.set_option('display.max_columns', 30); pd.set_option('display.width', 220); pd.set_option('display.precision', 2)
R = Path('results'); FIG = R / 'figures'
def show(name, width=950): display(Image(filename=str(FIG / name), width=width))
def j(name): return json.loads((R / name).read_text())
ORDER = ['DecisionTree', 'RandomForest', 'AdaBoost', 'GradientBoosting', 'XGBoost', 'LightGBM', 'CatBoost']
""")

md("""
## 1. Analysis A — Feature analysis and ablation

Each variant refits every family with the same tuned settings on the same training rows, and is scored on 2019 and 2020:

* **remove one feature family** (pollutant history, meteorology, calendar, fires, neighbour stations, missingness, location);
* **feature selection:** all 110 stage-2 candidates, or only the top 40, instead of the selected 80;
* **PCA:** 42 components, taken from stage 3;
* **+ target-hour weather:** adds the *true* weather at the target hour. This is a perfect weather forecast, so it is **not** a legitimate input.
  It shows how much a weather forecast could add.
""")
code("show('ablation.png', 1050)")
code("""
a = pd.read_csv(R / 'ablation.csv')
t = a.pivot_table(index='variant', columns='model', values='val_MAE_change')[ORDER]
t.insert(0, 'mean', t.mean(axis=1)); t.sort_values('mean', ascending=False).round(2)
""")
md("""
**Findings (consistent across all seven families):**
1. **Pollutant history is the forecast.** Removing it raises MAE by +3.4 to +4.3 µg/m³ on 2019 and by +6.9 to +9.2 on 2020, for every model. This
   matches the 0.71 autocorrelation of PM2.5 at 24 h (stage 1).
2. **Meteorology is the only other family with a clear effect.** On 2019 it is worth +0.1 to +0.9, largest for the boosted models (CatBoost,
   XGBoost, LightGBM), which make most use of weather (§3). On 2020 the effect is mixed: +1.4 for XGBoost and CatBoost, about 0 for the others.
3. **The remaining families each change MAE by less than about 0.35 µg/m³.** Their information overlaps with the pollution history: a fire plume
   or a festival already shows up in PM2.5 now. Their aggregate effect is small, though fires can still matter in a few weeks of the year (see the
   limits below).
4. **Feature selection:** using all 110 candidates is slightly *worse* (+0.1 to +0.4), so pruning redundant features helped. Keeping only the
   top 40 is about as good as 80, so the exact count is not critical, as the stage-2 selection curve already showed. We keep 80 to meet the
   team's 70+ requirement.
5. **PCA hurts every family** (+0.9 to +1.7 on 2019), confirming stage 3.
6. **A perfect weather forecast would cut MAE by 0.8–1.8 µg/m³ (about 3–6 %).** This is the most valuable possible upgrade. A real NWP forecast
   (e.g. GFS, or Open-Meteo as in the live UI) would capture part of it.

*Limits:* these are averages over all hours. A family that matters only in a few weeks, such as fires in the Oct–Nov burning season in the
north, can be important there and still show a small average effect.
""")

md("## 2. Analysis E — Error analysis: where and why the models fail")
code("""
show('errors_season_band.png', 1050)
display(pd.read_csv(R / 'errors_by_season_2019.csv', index_col=0))
""")
md("""
* **Season (2019):** the models add most in **winter** (+14–17 % over persistence for the leading families), when stable inversions make
  build-ups predictable from weather and history. They add least **post-monsoon** (+4–9 %), when stubble-burning and Diwali spikes arrive
  suddenly. AdaBoost is no better than persistence in the pre-monsoon and monsoon seasons.
* **Pollution band:** every model **over-forecasts clean air** (Good: about +14 µg/m³) and **under-forecasts severe air** (Severe: about −114 to
  −124 µg/m³, against −71 for persistence). The forecasts are pulled towards the typical value, a classic result of minimising squared or
  absolute error on a skewed target.
""")
code("""
show('errors_change_hour.png', 1050)
display(pd.read_csv(R / 'errors_by_change.csv', index_col=0))
""")
md("""
* **Change size explains most of the error.** When tomorrow is like today (a change under 10 µg/m³, 40 % of hours), persistence is nearly exact
  (MAE 4.6) and beats every model (about 10). Once the change exceeds about 25 µg/m³, every model beats persistence, by more and more as the
  change grows (for changes > 200 µg/m³: about 200 vs 312). The 5 % of hours with changes above 100 µg/m³ carry about **27 % of all error**:
  these are the onsets and ends of episodes.
* **Hour of day:** night and early-morning targets are hardest. The afternoon minimum is easiest, when mixing is deepest.
""")
code("""
c = pd.read_csv(R / 'errors_by_city_2019.csv', index_col=0)
c[['Persistence', 'RandomForest', 'LightGBM', 'GradientBoosting', 'best_model', 'best_skill_vs_persistence', 'rows']]
""")
md("""
* **City:** in every city at least one family beats persistence (by 3–21 %). Random Forest, LightGBM or Gradient Boosting is the best model in every city except Amritsar (CatBoost). The
  largest absolute errors are in the Indo-Gangetic plain (Delhi, Lucknow, Gurugram, Patna). The largest relative gains are in Chennai (21 %) and
  Lucknow (17 %).
""")
code("""
show('error_correlation.png', 650)
e = j('errors_summary.json'); print('Mean of RF + GB + LightGBM, MAE:', e['ensemble_top3_mae'])
""")
md("""
* **The models make the same mistakes.** Residuals of the tree models correlate at 0.9 or more, so averaging the three best families gives
  essentially nothing (test MAE 21.54 vs 21.55 for Random Forest alone). The remaining error is a limit of the *inputs* (no weather forecast, no
  emission information), not of model choice. This agrees with the ablation: a weather forecast would help most.
""")
code("""
show('episode_delhi_nov2019.png', 1050)
pd.read_csv(R / 'errors_extremes.csv')
""")
md("""
* **Episode replay** (Delhi DL001, 25 Oct – 25 Nov 2019, every hour): the models track the build-up of the post-Diwali smog. They
  **lag the onset and cap the peaks** at roughly 400–500 µg/m³ while the observations reach 900+. Persistence reaches the peaks, but 24 h late.
  Over the window the models beat persistence only slightly (MAE about 93–97 vs 99).
* **Extremes:** on the worst 1 % of hours every model under-forecasts on average (by more than persistence does). On 2020 the best
  models only match persistence's error there (XGBoost 162.0 vs 162.3); on 2019 every model is 40–55 µg/m³ *worse* (262–277 vs 224).

**Why the models fail, in summary:** (i) forecasts are pulled towards the typical value on a heavily skewed target; (ii) sudden changes (episode
onsets, rain, wind shifts) are not visible in data up to *t*; (iii) the weather in the inputs describes *now*, not tomorrow. Remedies, in order
of expected value: add a weather-forecast input (§1, up to −6 % MAE); correct the forecast distribution (quantile mapping, which in a check
improved category accuracy by 2–3 points); train on log PM2.5 or with a quantile loss for the upper tail.
""")

md("## 3. Analysis F — Interpretability and explainability")
code("""
show('importance_families.png', 900)
pd.read_csv(R / 'permutation_importance_family.csv').pivot_table(index='family', columns='model', values='importance')[ORDER].round(2)
""")
md("""
* Shuffling all features of a family **together** (so that correlated features cannot cover for each other) gives the same ranking for every
  family of model:

  | Family | MAE increase when shuffled (µg/m³) |
  |---|---|
  | Pollutant history | 34–39 |
  | Meteorology | 0.5–4.9 |
  | Calendar | 0.2–2.4 |
  | Station location | up to 2.3 |
  | Fires | up to 1.7 |
  | Neighbours | 0.1–0.6 |
  | Missingness | about 0 |

* **The boosted models (XGBoost, CatBoost, LightGBM, Gradient Boosting) use weather, calendar and location far more** than the Random Forest,
  Decision Tree and AdaBoost, which rely almost entirely on PM2.5 history.
""")
code("show('importance_features.png', 750)")
code("""
show('shap_lightgbm.png', 700)
pd.DataFrame(j('explain_summary.json')['shap_top5'])
""")
md("""
* **SHAP** (six tree models; TreeExplainer does not support AdaBoost) agrees with permutation importance. The top five are always current
  PM2.5, the 12-h smoothed PM2.5, the 7-day mean and the 1-h/24-h lags. CatBoost also ranks temperature in its top five. In the LightGBM summary,
  high current PM2.5 and a high 7-day mean push the forecast up; high boundary-layer height, wind and ventilation push it down.
""")
code("""
show('partial_dependence.png', 1050)
p = pd.read_csv(R / 'physics_check.csv')
p.pivot_table(index=['feature', 'expected'], columns='model', values='pdp_change_p5_to_p95')[ORDER].round(1)
""")
md("""
**Are the explanations physically sensible?** Partial dependence varies one driver from its 5th to its 95th percentile and holds everything
else at observed values. Expected sign against what the models learned:

| Driver | Physics | Models |
|---|---|---|
| Wind speed | − disperses pollution | ✅ all down (boosted models most) |
| Boundary-layer height | − deeper mixing dilutes | ✅ all down, sharply below ~300 m (night inversions) |
| Ventilation index | − | ✅ all down |
| Rain, last 24 h | − washout | ✅ all down, mostly within the first 2–5 mm |
| Temperature | − cold = shallow inversions | ✅ all down |
| Fires within 300 km | + smoke | ✅ all up (XGBoost +18, LightGBM +14 µg/m³ over the range) |
| PM2.5 now | + persistence | ✅ all up, strongly |
| Relative humidity | ? | flat until ~75 %, then a slight rise (hygroscopic growth) |
| **Stagnant hours, last 24 h** | + | ❌ **slightly down for all models** |

**87.5 % of the sign checks agree with physics.** The one exception, stagnation, is instructive rather than alarming:
* **Collinearity:** stagnation is computed from ventilation, which is itself an input. Varying stagnation while holding ventilation fixed
  creates combinations that never occur together.
* **Timing:** 24 hours of stagnation up to *t* has already built up the pollution that current PM2.5 shows. For a forecast of *t+24*, a long
  stagnant spell is more likely to end than to continue (mean reversion).

The ablation and permutation results show the feature carries almost no weight, so it does not distort the forecasts. AdaBoost and the Random
Forest show nearly flat weather curves, consistent with their reliance on pollution history alone. XGBoost has a few sharp jumps (e.g. BLH above
1,000 m), typical of boosted trees in sparse regions of the data.
""")

md("## 4. Bonus — Analysis C: model efficiency")
code("""
show('efficiency.png', 1050)
pd.read_csv(R / 'efficiency_table.csv', index_col=0)
""")
md("""
* **Pareto-optimal** (no other model is both faster to train and more accurate): the Decision Tree, **LightGBM** and the Random Forest.
* **LightGBM is the best trade-off.** It trains in 8.5 s, forecasts in about 1.6 ms, and is 1.6 MB on disk. Its MAE is 0.4 µg/m³ above the
  Random Forest, which needs 47 s to train, about 0.1 s per forecast (it varies between runs: multi-threaded start-up) and 84 MB on disk. That difference matters for an interactive UI and for
  frequent retraining.
* sklearn **Gradient Boosting and AdaBoost are 35–40× slower to train than LightGBM** (300+ s, single-threaded), and AdaBoost is also the least accurate.
* **PCA shortens training** for some models (Random Forest 47 → 37 s, LightGBM 8.5 → 6.1 s) but always raises the error, so it is not worth it
  here.

## 5. Conclusions across the three analyses

1. **What drives the forecast:** recent pollution (A, F), then weather (boundary layer, wind, temperature, rain), all with physically
   sensible directions (F).
2. **Why it fails:** the forecasts are pulled towards the typical value, and sudden changes cannot be seen in data up to *t* (E). The models share
   their errors (correlation 0.9 or more), so better *inputs*, not more models, are the way forward.
3. **What would help most:** a weather forecast for the target time (up to −6 % MAE, A), then correcting the forecast distribution for extremes (E).
4. **What to deploy:** Random Forest for accuracy and robustness to new cities (stage 3), or LightGBM for speed and size at almost the same
   accuracy (C). PCA is not used.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, HERE / "04_Additional_Analysis.ipynb")
print("notebook written and executed")
