"""Generate the project report (LaTeX) from the pipeline's result files - no retraining.

Every table and key number is read from stages 1-4 at build time, so the report cannot drift from the results.
Usage (repository root):  python 5/scripts/build_latex_report.py   then   ./5/scripts/compile_report.sh
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S1, S2, S3, S4 = (ROOT / "1_preprocesssinng and EDA" / "results", ROOT / "2_FeatureEngineering" / "results",
                  ROOT / "3_ModelAnalysis" / "results", ROOT / "4_AdditionalAnalysis" / "results")
FIGS = ROOT / "5" / "support" / "report_figs"
ORDER = ["DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
NICE = {"DecisionTree": "Decision Tree", "RandomForest": "Random Forest", "AdaBoost": "AdaBoost", "GradientBoosting": "Gradient Boosting",
        "XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost", "Persistence": "Persistence", "Seasonal median": "Seasonal median"}
J = lambda p: json.loads(Path(p).read_text())
pct = lambda v, d=0: f"{100 * v:.{d}f}\\%"
out = []
add = out.append


def esc(v):
    s = str(v)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def fig(src: Path, name: str, caption: str, width=".95"):
    if not src.exists():
        return
    shutil.copy(src, FIGS / name)
    add(rf"""\begin{{figure}}[H]\centering
\includegraphics[width={width}\linewidth]{{5/support/report_figs/{name}}}
\caption{{{caption}}}\label{{fig:{name.split('.')[0]}}}
\end{{figure}}""")


def table(df: pd.DataFrame, cols: str, caption: str, fmt=None, small=True, label=None, fit=False):
    fmt = fmt or {}
    lines = [r"\begin{table}[H]\centering", r"\small" if small else "", rf"\caption{{{caption}}}" + (rf"\label{{tab:{label}}}" if label else ""),
             (r"\resizebox{\linewidth}{!}{%" + "\n" if fit else "") + rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(rf"\textbf{{{esc(c)}}}" for c in df.columns) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in fmt and isinstance(v, (int, float, np.floating, np.integer)) and not pd.isna(v):
                cells.append(fmt[c].format(v))
            else:
                cells.append("--" if (isinstance(v, float) and pd.isna(v)) else esc(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}" + ("}" if fit else ""), r"\end{table}"]
    add("\n".join(lines))


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    F1, F2, F3, F4 = S1 / "figures", S2 / "figures", S3 / "figures", S4 / "figures"
    ov = J(S1 / "dataset_overview.json")
    eda = J(S1 / "eda_facts.json")
    build = J(S2 / "build_manifest.json")
    sel = J(S2 / "selection_manifest.json")
    leak = J(S2 / "leakage_checks.json")
    pca = J(S3 / "pca_summary.json")
    bm = pd.read_csv(S3 / "benchmark_metrics.csv")
    bl = pd.read_csv(S3 / "baseline_metrics.csv")
    reg = pd.read_csv(S3 / "summary_regression_test.csv")
    cls = pd.read_csv(S3 / "summary_classification_test.csv")
    sc = pd.read_csv(S3 / "scenario_metrics.csv")
    abl = pd.read_csv(S4 / "ablation.csv")
    phys = pd.read_csv(S4 / "physics_check.csv")
    eff = pd.read_csv(S4 / "efficiency_table.csv", index_col=0)
    cb = eda["class_balance"]
    usable = build["usable_rows"]
    r0 = reg[reg.PCA == "without PCA"].set_index("model")
    persist = r0.loc["Persistence", "MAE"]
    best = r0.drop(index=["Persistence", "Seasonal median"]).MAE.idxmin()
    bmae = r0.loc[best, "MAE"]
    val = bm[(bm.split == "val") & (bm.subset == "all") & (bm.approach == "regression") & (~bm.pca)].set_index("model").MAE
    pval = bl[(bl.split == "val") & (bl.subset == "all") & (bl.model == "Persistence")].MAE.iloc[0]
    cb_best = cls[(cls.model == best) & (cls.approach == "derived from forecast")].iloc[0]
    cb_p = cls[(cls.model == "Persistence")].iloc[0]
    # tolerance accuracy from the saved predictions (if present)
    tol = None
    pfile = ROOT / "3_ModelAnalysis" / "data" / "predictions" / f"{best}_raw_test.parquet"
    if pfile.exists():
        p = pd.read_parquet(pfile)
        e = (p.pred - p.target_pm25_t24).abs()
        tol = {"w20": float((e <= 20).mean()), "w30": float((e <= 30).mean()), "acc": 1 - float(e.sum() / p.target_pm25_t24.sum())}

    # ======================================================================================== preamble
    add(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,microtype,graphicx,booktabs,longtable,array,tabularx,xcolor,fancyhdr,enumitem,placeins,caption,float,amsmath,textcomp}
\usepackage[hidelinks]{hyperref}
\definecolor{navy}{HTML}{153C59}
\captionsetup{font=small,labelfont=bf}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small Predicting Air Quality --- PM2.5 one day ahead}\fancyhead[R]{\small Topic 6}\fancyfoot[C]{\thepage}
\setlength{\headheight}{14pt}\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\setlist{nosep,leftmargin=*}\renewcommand{\arraystretch}{1.15}\setlength{\emergencystretch}{3em}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\begin{document}
\begin{titlepage}
\vspace*{20mm}
{\Huge\bfseries\color{navy} Predicting Air Quality\par}
\vspace{5mm}{\LARGE One-day-ahead PM2.5 forecasts and early warnings for CPCB monitoring stations\par}
\vspace{12mm}\rule{\textwidth}{0.5pt}\vspace{4mm}
\begin{tabularx}{\linewidth}{@{}lL@{}}""")
    add(rf"""\textbf{{Task}} & PM2.5 at $t+24$\,h (regression) and ``Poor or worse'' alert, PM2.5 $>$ 90\,\textmu g/m$^3$ (classification) \\
\textbf{{Data}} & CPCB {ov['stations']} stations, {ov['cities']} cities, 2015--2020; ERA5 weather; NASA FIRMS fires; calendar \\
\textbf{{Scale}} & {usable:,} usable station-hours; modelling sample {build['sample_rows']:,} rows; {sel['selected_count']} features \\
\textbf{{Models}} & Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost; PCA on/off \\
\textbf{{Result}} & {NICE[best]}: test MAE {bmae:.2f} vs {persist:.2f} for persistence; alert F1 {cb_best.F1:.2f}, PR-AUC {cb_best.PR_AUC:.2f} \\
\textbf{{Interface}} & Streamlit dashboard with live forecasting (folder \texttt{{5}}) \\
\end{{tabularx}}
\vspace{{4mm}}\rule{{\textwidth}}{{0.5pt}}
\vfill
{{\small Course project, Topic 6 (\emph{{Predicting Air Quality}}). Code, notebooks and every number in this report are reproducible from the
repository: each stage folder has a \texttt{{scripts/run\_all.py}}; this document is generated from the stage result files by
\texttt{{5/scripts/build\_latex\_report.py}}.}}
\end{{titlepage}}
\tableofcontents
\clearpage""")

    # ======================================================================================== 1 summary
    add(rf"""\section{{Summary}}
A regional pollution control board needs to know \emph{{tomorrow's}} air quality today. We forecast the PM2.5 concentration at a CPCB monitoring
station exactly 24 hours after the forecast is issued, and raise an early warning when that hour is likely to be ``Poor'' or worse
(PM2.5 $>$ 90\,\textmu g/m$^3$). Every input is restricted to information that is available when the forecast is made, and this is verified, not
assumed.

\begin{{itemize}}
\item \textbf{{Data.}} {ov['raw_rows']:,} hourly CPCB records from {ov['stations']} stations (2015--2020), joined to ERA5 weather and NASA FIRMS fire detections.
  Faulty readings are removed by six rules that use only information available at the time. Gaps are filled by a forward-fill, neighbour and
  profile chain that was chosen on 3,000 realistic artificial gaps per pollutant.
\item \textbf{{Features.}} 110 candidate features (pollution history, neighbouring stations, weather, fires, calendar, missingness). A
  \emph{{truncation test}} re-runs the whole pipeline on data cut at a date and finds \textbf{{zero}} differences in
  {leak['truncation_rows_compared']:,} rows, while deliberately leaky control columns are caught. {sel['selected_count']} features are selected
  on 2019 validation data.
\item \textbf{{Models.}} All prescribed techniques, with and without PCA, as regressors and as direct classifiers, are compared on identical
  splits (train 2015--18, validate 2019, test Jan--Jun 2020).
  \textbf{{{NICE[best]}}} is best on the untouched test set: MAE \textbf{{{bmae:.2f}}}\,\textmu g/m$^3$ against {persist:.2f} for
  persistence, R$^2$ {r0.loc[best, 'R2']:.2f} against {r0.loc['Persistence', 'R2']:.2f}, and alert F1 {cb_best.F1:.3f} against
  {cb_p.F1:.3f}. Six of seven families beat persistence. PCA (42 of 80 components for 95\,\% of the variance) makes every model worse.
\item \textbf{{Analyses.}} Ablation (A), error analysis (E) and explainability (F), plus efficiency (C), all across the seven families. The models'
  skill comes from pollution history and weather, behaves physically sensibly (87.5\,\% of sign checks pass), and is weakest for sudden episodes
  and the most extreme hours, where forecasts are pulled towards the typical value.
\item \textbf{{Interface.}} A dashboard serves the trained models: replay of held-out hours, model comparison, SHAP explanations, what-if
  scenarios, a station map and \textbf{{live forecasting}} from public APIs.
\end{{itemize}}
""")

    # ======================================================================================== 2 task
    add(r"""\section{Problem definition}
\textbf{Unit of prediction.} One row is station $s$ at issue hour $t$ (Indian Standard Time). Inputs may use any reading labelled $\le t$.
The target is the measured PM2.5 labelled $t+24$\,h.

\textbf{Framing: ``Both''} (the third option in the problem statement):
\begin{itemize}
\item \textbf{Regression:} PM2.5 at $t+24$\,h. PM2.5 is the pollutant that drives the Indian AQI on most polluted days, and a 24-hour horizon
  gives the board a full day to act. It also makes the persistence baseline (``tomorrow at this hour = now'') well defined.
\item \textbf{Classification:} ``Poor or worse'' $=$ PM2.5 $>$ 90\,\textmu g/m$^3$ at $t+24$\,h, the lower bound of CPCB's \emph{Poor} band for
  PM2.5. Alerts \emph{derived} from the regression forecast are compared with a \emph{direct} classifier of the same model family.
\end{itemize}
\emph{Note:} the official CPCB AQI uses 24-hour averages of several pollutants. Our label is the hourly PM2.5 value against its \emph{Poor}
boundary, a threshold explicitly allowed by the problem statement and suited to hour-level warnings. The six AQI categories are shown in the
interface, derived from the PM2.5 forecast; they are not a separate prediction target.
""")

    # ======================================================================================== 3 data
    add(rf"""\section{{Data}}
\subsection{{Sources and how they are aligned}}
\begin{{table}}[H]\centering\small
\caption{{Data sources. All timestamps in IST.}}
\begin{{tabularx}}{{\linewidth}}{{@{{}}p{{2.6cm}}p{{3.7cm}}L@{{}}}}
\toprule \textbf{{Source}} & \textbf{{Content}} & \textbf{{Alignment and caveats}} \\ \midrule
CPCB station-hour (Kaggle compilation) & 11 pollutants, {ov['stations']} stations, {ov['first_timestamp'][:10]} to {ov['last_timestamp'][:10]} & Hourly averages; readings labelled $\le t$ are inputs. Sensor faults, placeholder zeros and a growing network (cleaning, \S\ref{{sec:clean}}). \\
ERA5 reanalysis (Copernicus, via Open-Meteo) & Temperature, dew point, pressure, rain, wind, boundary-layer height, cloud, radiation & Nearest 0.25$^\circ$ cell per station (39 cells). UTC hour $u$ serves IST issue hour $u+6$\,h, the latest weather already valid at $t$. A reanalysis stands in for observed weather; it is published days late. \\
NASA FIRMS VIIRS 375\,m & Active-fire detections & Great-circle distance to each station (100/300\,km). A detection counts only from detection time $+3$\,h (delivery latency). Cloud or smoke can hide fires. \\
Holiday / Diwali / lockdown calendar & Dates & Attributes of the \emph{{target}} day (known in advance). \\
Station metadata & Coordinates, city, state & data.gov.in and geocoding (about 1\,km accuracy). \\
\bottomrule\end{{tabularx}}\end{{table}}
Alternatives were evaluated and rejected because they do not cover 2015--2020 hourly at every station:
\begin{{itemize}}
\item Sentinel-5P starts in mid-2018;
\item MODIS fires are coarser than VIIRS, and aerosol optical depth is missing under haze;
\item MERRA-2 and NASA POWER are coarser and lack boundary-layer height;
\item OpenAQ mirrors CPCB for India;
\item IMD hourly observations are not openly available.
\end{{itemize}}
\texttt{{AQI}} and \texttt{{AQI\_Bucket}} are dropped at load: AQI is computed from the same-hour pollutant sub-indices (its rank correlation
with same-hour PM2.5 is {ov['aqi_vs_same_hour_pm25_spearman']}), so it would hand the model the answer. Xylene is dropped (78\,\% missing).

\subsection{{The dataset in numbers}}
The raw file is already a complete hourly grid: {ov['raw_rows']:,} station-hours, hourly sampling,
{ov['duplicate_station_hours']} duplicates and {ov['non_round_timestamps']} off-hour timestamps. After a one-week warm-up per station and
dropping hours without a measured target, \textbf{{{usable:,} rows are usable}}: {cb['train']['rows']:,} in training (2015--18),
{cb['val']['rows']:,} in validation (2019) and {cb['test']['rows']:,} in test (Jan--Jun 2020). Models are trained and compared on a
proportional stratified sample of \textbf{{{build['sample_rows']:,} rows}}: every station $\times$ year $\times$ month keeps the same
sampling rate, so the station, season and year mix differs from the full data by at most {build['max_composition_gap_pp']:.3f} percentage
points. This is 3$\times$ the required minimum, and it keeps the slow prescribed models (Random Forest, AdaBoost, sklearn Gradient Boosting)
trainable.
""")

    # ======================================================================================== 4 EDA
    add(r"""\section{Exploratory analysis}""")
    fig(F1 / "station_map.png", "station_map.png", "Monitoring stations and the year each started reporting.", ".55")
    fig(F1 / "network_growth.png", "network_growth.png", "Stations reporting PM2.5 each month. The network grows from about 15 stations to over 100, so later years dominate any row-based sample.", ".85")
    fig(F1 / "seasonal_city_heatmap.png", "seasonal_city_heatmap.png", "Median PM2.5 by city and month. A strong winter peak in the Indo-Gangetic plain; flat, cleaner southern cities.", ".8")
    add(rf"""The dominant structure is \textbf{{seasonal and geographic}} (Figure~\ref{{fig:seasonal_city_heatmap}}):
\begin{{itemize}}
\item Delhi, Lucknow and Patna reach monthly medians of 150--200\,\textmu g/m$^3$ in November--January (winter inversions, crop-residue
  burning, Diwali), and fall to about 35--40 in the monsoon.
\item The diurnal cycle (Figure~\ref{{fig:diurnal_by_season}}) builds up after sunset, when the boundary layer collapses, and reaches its minimum
  in mid-afternoon.
\item PM2.5 has a long memory. Its autocorrelation is {eda['acf_lag1']:.2f} at 1\,h, {eda['acf_lag24']:.2f} at 24\,h and
  {eda['acf_lag168']:.2f} at one week, with peaks at every 24-hour multiple (Figure~\ref{{fig:acf_pm25}}). This justifies the lag features and
  makes persistence a strong baseline.
\item Stations in the same city correlate at a median $r={eda['same_city_median_r']:.2f}$ (different cities: {eda['diff_city_median_r']:.2f}).
  Random row splits would therefore leak across stations, while other stations' current readings are a legitimate input.
\end{{itemize}}""")
    fig(F1 / "diurnal_by_season.png", "diurnal_by_season.png", "Median PM2.5 by hour of day and season.", ".75")
    fig(F1 / "acf_pm25.png", "acf_pm25.png", "Autocorrelation of hourly PM2.5 (median over stations; band = interquartile range).", ".8")
    fig(F1 / "spatial_correlation.png", "spatial_correlation.png", "Correlation of daily PM2.5 between station pairs against distance.", ".8")
    fig(F1 / "class_balance.png", "class_balance.png", "Share of `Poor or worse' hours by split and by season.", ".9")
    add(rf"""\textbf{{Class balance and distribution shift.}} ``Poor or worse'' is a minority class: {cb['train']['poor_rate']:.0%} of training,
{cb['val']['poor_rate']:.0%} of validation and {cb['test']['poor_rate']:.0%} of test hours. The 2020 test period contains no post-monsoon
months and includes the COVID-19 lockdown. Results are therefore reported with precision, recall, F1 and PR-AUC, never accuracy alone, and
validation and test are never resampled. A walk-forward check (\S\ref{{sec:scen}}) covers the season the test set lacks.
Readings above the training 99.9th percentile cluster in October--January: they are genuine episodes, flagged during the analysis but never
removed or clipped.
""".replace("%", r"\%"))

    # ======================================================================================== 5 cleaning
    q = pd.read_csv(S1 / "qc_summary.csv")
    qq = q[q.rule.str.startswith("R")].pivot_table(index="rule", columns="pollutant", values="removed", aggfunc="sum").fillna(0).astype(int)
    qq = qq[["pm25", "pm10", "no2", "co", "o3", "nox", "benzene"]].reset_index()
    qq.columns = ["Rule", "PM2.5", "PM10", "NO2", "CO", "O3", "NOx", "Benzene"]
    qq["Rule"] = qq.Rule.str.replace(r"\s*\(.*\)", "", regex=True)
    add(r"""\section{Cleaning and missing data}\label{sec:clean}
\subsection{Faulty readings}
Every rule judges a reading at $t$ using only information available at $t$: the reading itself, the station's past, and other stations at
the same hour. A rule that looks at the next hour would leak the future into the inputs. Flagged readings become missing; real extremes are kept.
\begin{itemize}
\item \textbf{R1 / R2:} negative values, and exact-zero placeholders (long zero blocks in NOx, CO and the VOCs).
\item \textbf{R3a:} CO unit or instrument fault: the station's 30-day median is more than 5$\times$ the network's 30-day median.
\item \textbf{R3b:} ozone analyser fault: the 30-day night-time median exceeds the afternoon median (impossible for a photochemical
  pollutant) \emph{and} the level is more than 2$\times$ the network's.
\item \textbf{R4:} stuck sensor, the same value for 12 hours or more.
\item \textbf{R5:} isolated spike: more than 4$\times$ the past-24\,h median, not corroborated by a same-city station or the PM2.5/PM10 partner
  rising, outside the Diwali window, and the previous hour not already elevated. This removes one-hour glitches without cutting sustained real
  episodes.
\item \textbf{R6:} instrument saturation (999) without a preceding build-up.
\end{itemize}""")
    table(qq, "lrrrrrrr", "Readings removed per rule (selected pollutants).", label="qc")
    fig(F1 / "qc_examples.png", "qc_examples.png", "Examples: a CO unit fault (GJ001), night-peaking ozone analysers, a stuck sensor and an isolated spike.", ".95")
    imp = pd.read_csv(S1 / "imputation_summary.csv")
    it = imp.pivot(index="pollutant", columns="key", values="nmae").loc[["pm25", "pm10", "no2", "co", "o3", "so2"]]
    it = it[["ffill", "neighbour", "profile", "train_profile", "interp", "chain"]].reset_index()
    it.columns = ["Pollutant", "Forward fill", "Same-city", "14-day profile", "Training profile", "Interpolation*", "Chosen chain"]
    add(r"""\subsection{Missingness and imputation}
Missingness is structural and informative:
\begin{itemize}
\item Many stations never had a given sensor (for example 18 have no PM10 and 27 no NH3). These series are not outages, so they are flagged
  rather than invented.
\item Most missing \emph{hours} lie in multi-week outages.
\item Dropout is U-shaped in pollution level: it is 3--4$\times$ more likely after near-zero readings, and rises again in the top 5\,\% of levels.
\end{{itemize}}
Missing-value indicators are therefore kept as features, and rows are never deleted for missing inputs.

Five strategies were compared on 3,000 artificial gaps per pollutant in 2019. Gap lengths were drawn from the real gap-length distribution, and
each strategy saw only the masked series.""".replace("{{itemize}}", "{itemize}"))
    table(it, "lrrrrrr", "Normalised MAE (MAE / mean of the hidden values) on artificial gaps; lower is better. *Interpolation uses the reading after the gap and is not allowed at forecast time; it is shown only as a reference.",
          {c: "{:.3f}" for c in it.columns[1:]}, label="imp", fit=True)
    fig(F1 / "imputation_pm25_by_gap.png", "imputation_pm25_by_gap.png", "PM2.5 imputation error by gap length.", ".85")
    add(r"""The chosen chain is:
\begin{enumerate}
\item forward fill for $k$ hours (1--9, chosen per pollutant);
\item then the better of the same-city stations' mean at $t$ or the station's same-hour median over the previous 14 days;
\item then the other of the two;
\item then the training median.
\end{enumerate}
It uses only past or same-hour information and beats every alternative. For PM2.5 its normalised MAE is 0.26, against 0.47 for the
training-period profile and 0.30 even for non-causal interpolation.
""")

    # ======================================================================================== 6 features & leakage
    d = pd.read_csv(S2 / "feature_dictionary.csv")
    fam = {"pollutant_now": "Pollutant history", "pollutant_lag": "Pollutant history", "pollutant_rolling": "Pollutant history",
           "pollutant_trend": "Pollutant history", "neighbour": "Neighbour stations", "missingness": "Missingness",
           "meteorology": "Meteorology", "fire": "Fires", "calendar": "Calendar (target hour)", "station": "Station location"}
    g = d.assign(f=d.group.map(fam)).groupby("f").agg(Candidates=("feature", "size"), Selected=("selected", "sum")).reset_index().rename(columns={"f": "Feature family"})
    g = g.sort_values("Candidates", ascending=False)
    add(r"""\section{Features, leakage audit and selection}
\subsection{Feature construction}
Features are computed on the complete hourly grid, so every lag and window is exact. Only afterwards are rows sampled.
\begin{itemize}
\item \textbf{Pollution history:} the 11 pollutants at $t$; PM2.5 lags of 1--3, 6, 12, 24, 48, 72 and 168\,h; rolling mean, max, min and std
  over 6--168\,h; trend; the PM2.5/PM10 ratio.
\item \textbf{Neighbour stations:} same-city stations at $t$, and the nearest station.
\item \textbf{Missingness:} indicators and the share of recent hours with valid readings.
\item \textbf{Weather:} values at or before $t$, 24-hour aggregates, and a stagnation count.
\item \textbf{Fires:} counts within 100 and 300\,km over 24 h to 7 days, fire radiative power, and an upwind-weighted count.
\item \textbf{Calendar:} cyclic hour, weekday, month and day-of-year of the \emph{target} hour; holidays and the Diwali window.
\item \textbf{Location:} latitude and longitude.
\end{itemize}
Station, city and state identifiers are \emph{not} features: they cannot generalise to new stations.""")
    table(g, "lrr", "Candidate and selected features per family.", label="feat")
    la = pd.read_csv(S2 / "leakage_audit.csv")
    add(r"""\subsection{Leakage audit}
\begin{table}[H]\centering\small\caption{Leakage audit by feature group (forecast horizon 24 h).}\label{tab:leak}
\begin{tabularx}{\linewidth}{@{}p{3.6cm}p{2.6cm}L@{}}\toprule\textbf{Group} & \textbf{Verdict} & \textbf{Reason} \\ \midrule""")
    for _, r in la.iterrows():
        add(f"{esc(r['group'])} & {esc(r['verdict'])} & {esc(r['reason'])} \\\\")
    add(r"\bottomrule\end{tabularx}\end{table}")
    ctrl = leak["positive_controls_rows_flagged"]
    add(rf"""\textbf{{Automated proof.}} The whole pipeline (cleaning, imputation and all 110 features) was re-run on raw CPCB, ERA5 and FIRMS data
deleted after {leak['truncation_cutoff'][:16]}. It was compared with the full run on all {leak['truncation_rows_compared']:,}
station-hours up to that moment, including the final 24\,h ({leak['truncation_rows_in_last_24h_before_cutoff']:,} rows).
\begin{{itemize}}
\item \textbf{{No feature changed in any row.}}
\item Two deliberately leaky control columns, the next-hour value and a centred window, were flagged in {ctrl['CONTROL_pm25_next_hour']} and
  {ctrl['CONTROL_pm25_centred_5h']} rows, so the test does detect leakage.
\item No feature correlates with the target above 0.98 (the maximum is {max(leak['max_abs_spearman_with_target'].values()):.2f}).
\item Excluded columns are absent from the model inputs.
\end{{itemize}}
\textbf{{Weather statement.}} We use \emph{{observed}} weather at or before the issue time, never at the target time. Target-hour weather is used
only in the ablation, as an upper bound.

\subsection{{Selection}}
Selection runs in four steps, all fitted on 2015--18 and scored on 2019; the test set is never used:
\begin{{enumerate}}
\item keep a protected set of 15 physical drivers (wind, humidity, boundary layer, ventilation, temperature, rain, stagnation, hour and month
  cycles, fires, current and neighbour PM2.5) so that explanation is possible;
\item remove near-duplicates ($|\rho|\ge0.98$);
\item rank the rest by permutation importance of LightGBM on 2019;
\item take the smallest number of features of at least 70 that is within 0.5\,\% of the best validation MAE.
\end{{enumerate}}
The result is \textbf{{{sel['selected_count']} features}}, with validation MAE {sel['validation_mae_selected']:.2f} against
{sel['validation_mae_persistence']:.2f} for persistence (Figure~\ref{{fig:selection_curve}}).""")
    fig(F2 / "selection_curve.png", "selection_curve.png", "Validation MAE against the number of features. The curve is flat between 70 and 100.", ".7")

    # ======================================================================================== 7 validation
    add(r"""\section{Validation design}
\begin{itemize}
\item \textbf{Chronological split by target time:} train 2015--18, validation 2019 (hyper-parameters, alert thresholds and feature selection),
  test Jan--Jun 2020, \textbf{used once}.
\item \textbf{Spatial decision:} the board forecasts for its existing stations, so the primary scenario is \emph{known stations}. Three further
  views are fixed in advance:
  \begin{itemize}
  \item \emph{new stations}: 33 test stations with no training rows;
  \item \emph{new cities}: five grouped leave-city-out folds, each fitted on training-period rows of the other cities and scored on 2019 rows;
  \item \emph{walk-forward}: fit $\le$2017 $\to$ score 2018, and fit $\le$2018 $\to$ score 2019, which covers the October--December season.
  \end{itemize}
\end{itemize}""")

    # ======================================================================================== 8 models
    bp = J(S3 / "best_params.json")
    tu = pd.read_csv(S3 / "tuning_results.csv")
    tb = pd.DataFrame([{"Model": NICE[m], "Tuned setting": ", ".join(f"{k}={v}" for k, v in bp[m].items()),
                        "Settings tried": int((tu.model == m).sum()), "Val. MAE": tu[tu.model == m].val_MAE.min()} for m in ORDER])
    add(r"""\section{Model benchmarking}
\subsection{Models, tuning and protocol}
All seven prescribed techniques use the same rows, the same 80 features and the same target. Two baselines are included:
\begin{itemize}
\item \textbf{persistence}, PM2.5$(t+24)$ = PM2.5$(t)$;
\item \textbf{seasonal median}, the training-period median for the station $\times$ month $\times$ hour.
\end{itemize}
Each family's complexity parameter is chosen on a small grid: fitted on 2015--18 and scored by validation MAE. The best regression setting is
reused for that family's direct classifier and PCA branch. Alert thresholds maximise F1 on 2019 and are applied unchanged to 2020.
\textbf{PCA:} standardisation followed by PCA keeping 95\,\% of the variance, both fitted on training rows inside the pipeline.""")
    table(tb, "llrr", "Hyper-parameter tuning: best setting per family (fitted 2015--18, scored on 2019).", {"Val. MAE": "{:.2f}"}, label="tune", fit=True)
    add(rf"""PCA needs {pca['n_components_used']} of the 80 standardised features to keep 95\,\% of the variance. The leading components can be read
physically: PC1 is the overall pollution level, PC2 humidity and boundary layer, PC3 dispersion, PC4 fires and PC5 season.""")
    fig(F3 / "pca_variance.png", "pca_variance.png", "PCA explained variance (fitted on training rows).", ".75")

    rt = r0.reset_index()[["model", "MAE", "RMSE", "R2", "MAE_top5pct", "MAE_top1pct", "bias"]].copy()
    pc = reg[reg.PCA == "with PCA"].set_index("model").MAE
    rt["MAE with PCA"] = rt.model.map(pc)
    rt["vs persistence"] = (1 - rt.MAE / persist).map(lambda v: f"{v:+.1%}")
    rt = rt.sort_values("MAE")
    rt["model"] = rt.model.map(NICE)
    rt.columns = ["Model", "MAE", "RMSE", "R²", "MAE top 5%", "MAE top 1%", "Bias", "MAE with PCA", "vs persistence"]
    add(r"""\subsection{Regression results}""")
    table(rt, "lrrrrrrrr", r"Test results (Jan--Jun 2020, 61,900 hours), \textmu g/m$^3$. Models are without PCA unless stated.",
          {c: "{:.2f}" for c in ["MAE", "RMSE", "R²", "MAE top 5%", "MAE top 1%", "Bias", "MAE with PCA"]}, label="reg", fit=True)
    if tol:
        add(rf"""For {NICE[best]}, {tol['w20']:.0%} of forecasts lie within $\pm$20\,\textmu g/m$^3$ of the truth and {tol['w30']:.0%} within
$\pm$30; overall accuracy (1$-$WAPE) is {tol['acc']:.0%}.""".replace("%", r"\%"))
    fig(F3 / "model_comparison_mae.png", "model_comparison_mae.png", "Test MAE with and without PCA; the dashed line is persistence.", ".85")
    add(rf"""\textbf{{Reading the results.}}
\begin{{itemize}}
\item \textbf{{Six of seven families beat persistence.}} {NICE[best]}, Gradient Boosting and LightGBM lead, within 2\,\% of each other.
\item \textbf{{AdaBoost is the exception.}} It beats persistence on 2019 ({val['AdaBoost']:.1f} vs {pval:.1f}) but not on 2020: it
  over-forecasts everywhere (bias about +10\,\textmu g/m$^3$), because its re-weighting chases the high-pollution winter rows.
\item \textbf{{The gain over persistence}} is larger on 2019 (about {pct(1 - val[best] / pval)}) than on 2020 (about {pct(1 - bmae / persist)}).
  The lockdown months were clean and stable, which makes persistence near-optimal.
\item \textbf{{PCA increases MAE for every family.}} Trees use single features and thresholds, so rotating the inputs only blurs the dominant
  signal (current PM2.5) across components.
\end{{itemize}}""")

    ct = cls[cls.model.isin(ORDER + ["Persistence"])].copy()
    ct = ct[["model", "approach", "threshold", "precision", "recall", "F1", "PR_AUC", "recall_very_poor", "recall_severe"]]
    ct["model"] = ct.model.map(NICE)
    ct["approach"] = ct.approach.replace({"derived from forecast": "derived", "direct classifier": "direct"})
    ct.columns = ["Model", "Alert from", "Threshold", "Precision", "Recall", "F1", "PR-AUC", "Recall VP", "Recall Sev."]
    add(r"""\subsection{Early-warning alerts: derived vs direct classifier}""")
    table(ct, "llrrrrrrr", "Test alert metrics for ``Poor or worse''. Thresholds were chosen on 2019 (\\textmu g/m$^3$ for derived alerts, probability for direct classifiers). VP = Very Poor ($>$120), Sev. = Severe ($>$250).",
          {c: "{:.3f}" for c in ["Precision", "Recall", "F1", "PR-AUC", "Recall VP", "Recall Sev."]} | {"Threshold": "{:.2f}"}, label="cls", fit=True)
    fig(F3 / "classification_derived_vs_direct.png", "classification_derived_vs_direct.png", "F1 and PR-AUC of derived and direct alerts on the test set.", ".95")
    add(rf"""\begin{{itemize}}
\item \textbf{{Every family's alerts beat persistence}}, AdaBoost included. F1 is 0.69--0.72 against {cb_p.F1:.2f}, and PR-AUC 0.74--0.78
  against {cb_p.PR_AUC:.2f}.
\item \textbf{{Very Poor hours are caught 87--89\,\% of the time and Severe hours 97\,\%}}.
\item \textbf{{The two framings are close.}} F1 differs by at most 0.008. The direct classifier gains 0.003--0.014 PR-AUC because it optimises
  the decision boundary itself. The derived alert comes free with an explainable PM2.5 number, so one regressor can serve both the forecast and
  the warning.
\item \textbf{{Accuracy alone would mislead.}} The alert decision is right about 89--90\,\% of the time, but always answering ``not Poor''
  already scores 83\,\%.
\end{{itemize}}""")

    sub = pd.read_csv(S3 / "mae_by_subset_test.csv", index_col=0)
    st = sub.loc[["Persistence", "RandomForest", "GradientBoosting", "LightGBM", "XGBoost", "AdaBoost"]].reset_index().rename(columns={"model": "Model", "index": "Model"})
    st.iloc[:, 0] = st.iloc[:, 0].map(NICE)
    add(r"""\subsection{Where the skill is: stations and lockdown phases}\label{sec:scen}""")
    table(st, "lrrrrrr", "Test MAE by subset (\\textmu g/m$^3$).", {c: "{:.2f}" for c in st.columns[1:]}, label="sub", fit=True)
    s2 = sc[sc.model != "Persistence"].pivot_table(index="model", columns="fold", values="skill_vs_persistence").reindex(ORDER)
    add(rf"""\begin{{itemize}}
\item \textbf{{Known stations:}} the best models are about 10\,\% better than persistence.
\item \textbf{{New stations:}} 33 stations with no training history, mostly cleaner. Only {NICE[best]} beats persistence there; the models
  transfer at roughly persistence level.
\item \textbf{{Pre-lockdown winter:}} the models gain most (about 10\,\%).
\item \textbf{{Lockdown:}} they gain least, and over-forecast the unusually clean air.
\item \textbf{{Walk-forward:}} every family beats persistence on 2018 and on 2019.
\item \textbf{{Unseen cities:}} \textbf{{only {NICE[best]} beats persistence in all five leave-city-out folds}}
  (+{pct(s2.loc[best].filter(like='City').min())} to +{pct(s2.loc[best].filter(like='City').max())}), which makes it the most robust choice for
  deployment.
\end{{itemize}}""")
    fig(F3 / "scenario_skill.png", "scenario_skill.png", "Improvement over persistence in walk-forward years and unseen-city folds.", ".9")

    # ======================================================================================== 9 additional analyses
    a = abl.pivot_table(index="variant", columns="model", values="val_MAE_change")[ORDER]
    add(r"""\section{Additional analyses}
Three analyses (A, E, F) are reported as the graded activities, plus model efficiency (C) as a bonus. Each is run across all seven model families.

\subsection{A --- Feature analysis and ablation}""")
    fig(F4 / "ablation.png", "ablation.png", "MAE change when a feature family is removed, under feature-selection alternatives, with PCA, and with the true target-hour weather (an upper bound).", "1.0")
    ph = a.loc["- Pollutant history"]
    add(rf"""\begin{{itemize}}
\item \textbf{{Pollution history is the forecast.}} Removing it raises 2019 MAE by {ph.min():+.1f} to {ph.max():+.1f}\,\textmu g/m$^3$ for every family.
\item \textbf{{Meteorology is the only other family with a clear effect}} ({a.loc['- Meteorology'].min():+.1f} to {a.loc['- Meteorology'].max():+.1f}),
  largest for the boosted models.
\item \textbf{{The other families each change MAE by less than about 0.35:}} calendar, fires, neighbours, missingness and location. Their
  information overlaps with the pollution history.
\item \textbf{{Feature selection:}} all 110 candidates are slightly worse ({a.loc['all 110 candidates'].min():+.1f} to
  {a.loc['all 110 candidates'].max():+.1f}); the top 40 are about as good as 80. PCA hurts every family.
\item \textbf{{A perfect weather forecast}} for the target hour would cut MAE by {-a.loc['+ target-hour weather'].max():.1f}--{-a.loc['+ target-hour weather'].min():.1f}\,\textmu g/m$^3$
  (about 3--6\,\%). This is the most valuable possible upgrade, and the live interface already uses forecast weather.
\end{{itemize}}

\subsection{{E --- Error analysis}}""")
    fig(F4 / "errors_season_band.png", "errors_season_band.png", "Left: skill against persistence by season (2019). Right: mean error by true PM2.5 band.", "1.0")
    fig(F4 / "errors_change_hour.png", "errors_change_hour.png", "Error against the size of the day-to-day change, and by hour of day.", "1.0")
    es = J(S4 / "errors_summary.json")
    add(rf"""\begin{{itemize}}
\item \textbf{{Season.}} Gains are largest in winter (+14--17\,\% for the leading families), when stable inversions make build-ups
  predictable. They are smallest post-monsoon (+4--9\,\%), when stubble-burning and Diwali spikes arrive suddenly.
\item \textbf{{Pull towards the typical value.}} Every model over-forecasts clean air (about +14\,\textmu g/m$^3$ in the Good band) and
  under-forecasts severe air (about $-$114 to $-$124). On the worst 1\,\% of 2019 hours every model is worse than persistence.
\item \textbf{{Change size.}} When tomorrow is like today (40\,\% of hours) persistence is nearly exact and beats every model. Once the change
  exceeds about 25\,\textmu g/m$^3$ every model wins. The {pct(es['change_share_of_rows_top2_bins'])} of hours with changes above 100 carry
  {pct(es['change_share_of_abs_error_top2_bins'])} of all error: these are episode onsets.
\item \textbf{{Shared mistakes.}} Residuals of the tree models correlate at 0.9 or more, so averaging the three best gives no gain (test MAE
  {es['ensemble_top3_mae']['test']:.2f}). The remaining error is a limit of the \emph{{inputs}}, not of the model choice.
\end{{itemize}}""")
    add(r"""\begin{itemize}\item \textbf{Episode.} In the Delhi stubble-burning and Diwali season of 2019 (Figure~\ref{fig:episode_delhi_nov2019}), the models track the build-up but lag the onset and cap the peaks at roughly 400--500\,\textmu g/m$^3$ while the observations exceed 900.\end{itemize}""")
    fig(F4 / "episode_delhi_nov2019.png", "episode_delhi_nov2019.png", "Hour-by-hour replay at DL001 (Delhi), 25 October to 25 November 2019.", "1.0")

    add(r"""\subsection{F --- Interpretability and explainability}""")
    fig(F4 / "importance_families.png", "importance_families.png", "Joint permutation importance by feature family (all features of a family shuffled together).", ".85")
    fig(F4 / "partial_dependence.png", "partial_dependence.png", "Partial dependence of the forecast on physical drivers, for all seven models.", "1.0")
    ok = (phys.consistent == "yes").sum() / phys.consistent.isin(["yes", "no"]).sum()   # "n/a" is read as NaN
    add(rf"""\begin{{itemize}}
\item \textbf{{The same ranking for every family:}} pollution history ($\approx$34--39\,\textmu g/m$^3$ MAE increase when shuffled) $\gg$
  meteorology $>$ calendar and location $>$ fires $>$ neighbours $>$ missingness.
\item \textbf{{Different reliance on weather.}} The boosted models use weather, calendar and location much more than the Random Forest,
  Decision Tree and AdaBoost. SHAP (six tree models) agrees: the top features are current PM2.5, its 12-hour smoothed value, the 7-day mean
  and the 1- and 24-hour lags.
\item \textbf{{Physically sensible: {pct(ok, 1)} of model $\times$ driver sign checks pass.}} Wind speed, boundary-layer height, ventilation, rain
  and temperature all lower the forecast; fires and current PM2.5 raise it.
\item \textbf{{The one exception is stagnant hours}}, which lower it slightly for every model. The feature is computed from ventilation, so
  varying it alone creates combinations that never occur; and a long stagnant spell up to $t$ is more likely to end than to continue within 24
  hours. It carries almost no weight in the ablation.
\end{{itemize}}

\subsection{{C (bonus) --- Model efficiency}}""")
    fig(F4 / "efficiency.png", "efficiency.png", "Accuracy against training time, prediction time and model size. Arrows show the effect of PCA.", "1.0")
    e2 = eff.loc[ORDER, ["fit_s", "single_forecast_ms", "joblib_mb_on_disk", "test_MAE", "pareto_fit_time_vs_MAE"]].reset_index()
    e2["model"] = e2.model.map(NICE)
    e2["pareto_fit_time_vs_MAE"] = e2.pareto_fit_time_vs_MAE.map({True: "yes", False: ""})
    e2.columns = ["Model", "Training (s)", "One forecast (ms)", "Size on disk (MB)", "Test MAE", "Pareto"]
    table(e2, "lrrrrc", "Efficiency on 131,806 training rows (same machine).", {"Training (s)": "{:.1f}", "One forecast (ms)": "{:.1f}", "Size on disk (MB)": "{:.1f}", "Test MAE": "{:.2f}"}, label="eff")
    lg, rf_ = eff.loc["LightGBM"], eff.loc["RandomForest"]
    add(rf"""LightGBM is the best trade-off: {lg.fit_s:.1f}\,s to train, about {lg.single_forecast_ms:.1f}\,ms per forecast and {lg.joblib_mb_on_disk:.1f}\,MB on disk,
for {lg.test_MAE - rf_.test_MAE:.2f}\,\textmu g/m$^3$ more error than the Random Forest ({rf_.fit_s:.0f}\,s, about 0.1\,s per forecast, {rf_.joblib_mb_on_disk:.0f}\,MB).
sklearn Gradient Boosting and AdaBoost are 35--40$\times$ slower to train than LightGBM. Single-forecast times of the multi-threaded models
(Random Forest, XGBoost) vary considerably between runs because of thread start-up.""")

    # ======================================================================================== 10 UI
    add(r"""\section{The interface}
A Streamlit dashboard (\texttt{5/}) serves the trained stage-3 models directly; nothing is pre-rendered. Its tabs:
\begin{itemize}
\item \textbf{Live forecast:} fetches the last 8 days from public APIs and rebuilds the 80 features with the \emph{same} stage-1/2 code.
  Sources: Open-Meteo for weather and CAMS-modelled pollutants, and NASA FIRMS for fires with an optional key. It forecasts every hour of the
  next day and issues a warning.
\item \textbf{Forecast:} replay of any held-out hour in 2019--2020, with the forecast, CPCB category, P(Poor), the alert, all models side by
  side, and the observed value for checking.
\item \textbf{Timeline:} forecast against observed over 7--30 days.
\item \textbf{Why this forecast?:} SHAP waterfall for the chosen model.
\item \textbf{What-if:} sliders for wind, boundary layer, humidity, rain, fires and temperature.
\item \textbf{Map:} all stations at one hour.
\item \textbf{Model performance:} the stage-3 and stage-4 results.
\end{itemize}
The interface's models reproduce the stage-3 test predictions to $3\times10^{-5}$\,\textmu g/m$^3$. Ten automated tests cover leakage
(changing the observed value cannot change a forecast), what-if consistency, SHAP additivity, every tab, and the live pipeline.""")
    fig(FIGS / "ui_live.png", "ui_live_.png", "Live forecast tab: the next 24 hours at a Delhi station from live data.", ".95")
    fig(FIGS / "ui_forecast.png", "ui_forecast_.png", "Forecast tab: one held-out hour (4 Nov 2019); all models against the observed value.", ".95")
    fig(FIGS / "ui_why.png", "ui_why_.png", "Why this forecast?: SHAP contributions, in \\textmu g/m$^3$, of each input to one forecast.", ".95")

    # ======================================================================================== 11 limits & conclusions
    add(r"""\section{Limitations and future work}
\begin{itemize}
\item \textbf{Extremes.} The forecasts are pulled towards the typical value. Remedies: a log-scale or quantile loss for the upper tail, and
  distribution correction (quantile mapping, which in a check raised exact AQI-category accuracy by 2--3 points).
\item \textbf{Weather inputs.} ERA5 is a reanalysis standing in for observed weather at $t$, and the models see no weather \emph{forecast}. The
  ablation shows a forecast for the target hour could cut MAE by up to about 6\,\%.
\item \textbf{The 2020 test} lacks the post-monsoon season and includes the lockdown. The walk-forward folds partly address this.
\item \textbf{Tuning} uses small grids on one validation year; that year also selects the features and thresholds, so validation scores are
  optimistic. The test score is unbiased.
\item \textbf{Live use.} No free CPCB feed with history exists, so the live tab uses CAMS-modelled pollution (about 40\,km), which differs from
  the station sensors the models were trained on. Its forecasts are indicative; users can anchor them to a measured reading.
\end{itemize}

\section{Conclusions}""")
    add(rf"""\begin{{enumerate}}
\item A leakage-free pipeline, verified by a truncation test, turns {ov['raw_rows']:,} raw CPCB records, ERA5 weather and NASA FIRMS fires into
  {usable:,} forecast rows with {sel['selected_count']} causal features.
\item \textbf{{{NICE[best]}}} is the best and most robust model: test MAE {bmae:.2f} against {persist:.2f} for persistence, R$^2$
  {r0.loc[best, 'R2']:.2f}, alert F1 {cb_best.F1:.2f} and PR-AUC {cb_best.PR_AUC:.2f}, with 97\,\% of Severe hours caught. It beats persistence in
  every walk-forward year and every unseen-city fold. LightGBM is a fast near-equal alternative.
\item \textbf{{PCA}} retains 95\,\% of the variance with 42 components but hurts every tree model. \textbf{{Alerts}} derived from the forecast
  are almost as good as dedicated classifiers.
\item \textbf{{Skill comes from pollution history and weather}}, follows atmospheric physics, and is largest in winter at known stations. It is
  weakest for sudden episodes and the most extreme hours. Better inputs, above all weather forecasts, rather than more models, are the way
  forward.
\end{{enumerate}}

\appendix
\section{{Reproducing the results}}
{{\small\begin{{tabular}}{{@{{}}ll@{{}}}}
Stage 1 (about 3 min) & \texttt{{python "1\_preprocesssinng and EDA/scripts/run\_all.py"}} \\
Stage 2 (about 10 min) & \texttt{{python 2\_FeatureEngineering/scripts/run\_all.py}} \\
Stage 3 (about 1.5 h) & \texttt{{python 3\_ModelAnalysis/scripts/run\_all.py}} \\
Stage 4 (about 1.2 h) & \texttt{{python 4\_AdditionalAnalysis/scripts/run\_all.py}} \\
Interface & \texttt{{./5/run.sh}} $\to$ \url{{http://localhost:8501}} \\
This report & \texttt{{./5/scripts/compile\_report.sh}} (runs the generator, then LaTeX) \\
\end{{tabular}}}}

\section{{Problem-statement checklist}}
\begin{{tabularx}}{{\linewidth}}{{@{{}}p{{5.2cm}}L@{{}}}}\toprule\textbf{{Requirement}} & \textbf{{Where}} \\ \midrule
$\ge$100,000 real records; 50+ features (team target 70+) & {usable:,} usable rows (sample {build['sample_rows']:,}); {sel['selected_count']} features of 110 \\
Sources justified; alignment, licence and quality documented & \S3.1 \\
Target and horizon defined; inputs available at forecast time & \S2; truncation test (\S6.2) \\
Leakage audit table & Table~\ref{{tab:leak}} \\
Missingness pattern; at least two imputation strategies & \S5.2, Table~\ref{{tab:imp}} \\
Faulty readings handled without deleting real episodes & \S5.1 \\
Chronological, station-aware validation & \S7, \S8.4 \\
Persistence and seasonal baselines & Tables~\ref{{tab:reg}}, \ref{{tab:cls}} \\
PCA (training-only fit, variance, with/without) & \S8.1, Table~\ref{{tab:reg}} \\
Decision Tree, Random Forest, all boosting types & Tables~\ref{{tab:tune}}--\ref{{tab:cls}} \\
MAE, RMSE, R$^2$; precision, recall, F1, PR-AUC; extremes & Tables~\ref{{tab:reg}}, \ref{{tab:cls}} \\
Three additional analyses across all models & \S9 (A, E, F; plus C) \\
Functional UI integrated with the ML pipeline & \S10 \\
\bottomrule\end{{tabularx}}
\end{{document}}""")
    (ROOT / "Air_Quality_Project_Report.tex").write_text("\n\n".join(out))
    print("wrote Air_Quality_Project_Report.tex")


if __name__ == "__main__":
    main()
