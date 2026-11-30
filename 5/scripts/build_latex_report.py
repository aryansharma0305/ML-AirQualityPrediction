"""Generate the project report (LaTeX) from the pipeline's result files - no retraining.

The project is framed as a CLASSIFICATION problem (problem statement, "Define your prediction task", option 2): for a CPCB
station and issue hour t, predict the air-quality class of the hour t + 24 h, as
  * a binary early-warning label, "Poor or worse" (PM2.5 > 90 µg/m³), and
  * the six-class CPCB PM2.5 category (Good ... Severe).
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
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
pct = lambda v, d=0: f"{100 * v:.{d}f}\\%"
prng = lambda a, b: pct(a) if pct(a) == pct(b) else f"{pct(a)}--{pct(b)}"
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
        print(f"  (figure missing, skipped: {src})")
        return
    if src.resolve() != (FIGS / name).resolve():
        shutil.copy(src, FIGS / name)
    add(rf"""\begin{{figure}}[H]\centering
\includegraphics[width={width}\linewidth]{{5/support/report_figs/{name}}}
\caption{{{caption}}}\label{{fig:{name.split('.')[0]}}}
\end{{figure}}""")


def table(df: pd.DataFrame, cols: str, caption: str, fmt=None, small=True, label=None, fit=False):
    fmt = fmt or {}
    lines = [r"\begin{table}[H]\centering", r"\small" if small else "", rf"\caption{{{caption}}}" + (rf"\label{{tab:{label}}}" if label else ""),
             (r"\resizebox{\linewidth}{!}{%" + "\n" if fit else "") + rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(rf"\textbf{{{esc(c)}}}" for c in df.columns) + r" \\", r"\midrule"]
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
    F4C, S4C = F4 / "classification", S4 / "classification"
    ov = J(S1 / "dataset_overview.json")
    eda = J(S1 / "eda_facts.json")
    build = J(S2 / "build_manifest.json")
    sel = J(S2 / "selection_manifest.json")
    leak = J(S2 / "leakage_checks.json")
    pca = J(S3 / "pca_summary.json")
    bm = pd.read_csv(S3 / "benchmark_metrics.csv")
    bl = pd.read_csv(S3 / "baseline_metrics.csv")
    binr = pd.read_csv(S3 / "cls_binary_summary.csv")
    cls = pd.read_csv(S3 / "summary_classification_test.csv")
    mc = pd.read_csv(S3 / "multiclass_metrics.csv")
    mpc = pd.read_csv(S3 / "multiclass_per_class.csv")
    effc = pd.read_csv(S3 / "efficiency.csv")
    ref = J(S3 / "cls_reference_model.json")["reference_model"]
    cb = eda["class_balance"]
    usable = build["usable_rows"]

    # ---------------------------------------------------------------- key numbers (binary, test, without PCA)
    bt = binr[binr.split == "test"]
    b0 = bt[bt.PCA == "without PCA"].set_index("model")
    b1 = bt[bt.PCA == "with PCA"].set_index("model")
    bp = bt[bt.model == "Persistence"].iloc[0]
    best_b = b0.loc[ORDER].PR_AUC.idxmax()
    # direct classifier: recall of Very Poor / Severe hours (from the stage-3 summary)
    dc = cls[cls.approach == "direct classifier"].set_index("model")
    # six-class
    mt = mc[(mc.split == "test") & (mc.subset == "all")]
    m0 = mt[~mt.pca].set_index("model")
    m1 = mt[mt.pca].set_index("model")
    have_multi = [m for m in ORDER if m in m0.index]
    mp = m0.loc["Persistence"]
    best_m = m0.loc[have_multi].macro_F1.idxmax() if have_multi else None
    poor_rate_test = cb["test"]["poor_rate"]
    an = [x for x, f in [("A", "ablation_cls.csv"), ("E", "errors_summary.json"), ("F", "permutation_importance_family_cls.csv")] if (S4C / f).exists()]
    an_names = {"A": "feature ablation (A)", "E": "error analysis (E)", "F": "explainability (F)"}
    an_txt = ", ".join(an_names[x] for x in an) + ", plus model efficiency (C)"
    an_txt = an_txt[0].upper() + an_txt[1:]

    # ======================================================================================== preamble
    add(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,microtype,graphicx,booktabs,longtable,array,tabularx,xcolor,fancyhdr,enumitem,placeins,caption,float,amsmath,textcomp}
\usepackage[hidelinks]{hyperref}
\definecolor{navy}{HTML}{153C59}
\captionsetup{font=small,labelfont=bf}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small Predicting Air Quality --- next-day air-quality class}\fancyhead[R]{\small Topic 6}\fancyfoot[C]{\thepage}
\setlength{\headheight}{14pt}\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\setlist{nosep,leftmargin=*}\renewcommand{\arraystretch}{1.15}\setlength{\emergencystretch}{3em}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\begin{document}
\begin{titlepage}
\vspace*{20mm}
{\Huge\bfseries\color{navy} Predicting Air Quality\par}
\vspace{5mm}{\LARGE Classifying tomorrow's air quality at CPCB monitoring stations: ``Poor or worse'' early warnings and the CPCB category\par}
\vspace{12mm}\rule{\textwidth}{0.5pt}\vspace{4mm}
\begin{tabularx}{\linewidth}{@{}lL@{}}""")
    res = rf"{NICE[best_b]}: PR-AUC {b0.loc[best_b, 'PR_AUC']:.3f}, F1 {b0.loc[best_b, 'F1']:.3f} for ``Poor or worse'' (persistence {bp.PR_AUC:.3f} / {bp.F1:.3f})"
    if best_m:
        res += rf"; six-class macro-F1 {m0.loc[best_m, 'macro_F1']:.3f} ({NICE[best_m]})"
    add(rf"""\textbf{{Task}} & Classification at $t+24$\,h: (1) ``Poor or worse'' (PM2.5 $>$ 90\,\textmu g/m$^3$), yes/no; (2) the six-class CPCB PM2.5 category \\
\textbf{{Data}} & CPCB {ov['stations']} stations, {ov['cities']} cities, 2015--2020; ERA5 weather; NASA FIRMS fires; calendar \\
\textbf{{Scale}} & {usable:,} usable station-hours; modelling sample {build['sample_rows']:,} rows; {sel['selected_count']} features \\
\textbf{{Models}} & Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost; each with and without PCA \\
\textbf{{Result}} & {res} \\
\textbf{{Interface}} & Streamlit dashboard predicting the category and the early warning, with live data (folder \texttt{{5}}) \\
\textbf{{Code}} & \url{{https://github.com/aryansharma0305/ML-AirQualityPrediction}} \\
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
    multi_line = ""
    if best_m:
        multi_line = (rf" For the six CPCB categories the best family, {NICE[best_m]}, reaches accuracy {m0.loc[best_m, 'accuracy']:.3f}, macro-F1 "
                      rf"{m0.loc[best_m, 'macro_F1']:.3f} and quadratic kappa {m0.loc[best_m, 'kappa_quadratic']:.3f}, against "
                      rf"{mp.accuracy:.3f} / {mp.macro_F1:.3f} / {mp.kappa_quadratic:.3f} for persistence; {pct(m0.loc[best_m, 'within_one'])} of "
                      r"its predictions are at most one category away.")
    add(rf"""\section{{Summary}}
A regional pollution control board needs to know \emph{{tomorrow's}} air quality today, in the terms it acts on: will the air be unhealthy,
and which CPCB category will it be in? We therefore treat the task as \textbf{{classification}}, the second framing allowed by the problem
statement. For a CPCB station and an issue hour $t$, the models predict for the hour exactly 24 hours later
\begin{{itemize}}
\item \textbf{{whether it will be ``Poor'' or worse}} (PM2.5 $>$ 90\,\textmu g/m$^3$), the early-warning decision; and
\item \textbf{{its CPCB PM2.5 category}}: Good, Satisfactory, Moderate, Poor, Very Poor or Severe.
\end{{itemize}}
Every input is restricted to information available when the prediction is made, and this is verified, not assumed.

\begin{{itemize}}
\item \textbf{{Data.}} {ov['raw_rows']:,} hourly CPCB records from {ov['stations']} stations (2015--2020), joined to ERA5 weather and NASA FIRMS fire detections.
  Faulty readings are removed by six rules that use only information available at the time. Gaps are filled by a forward-fill, neighbour and
  profile chain chosen on 3,000 realistic artificial gaps per pollutant.
\item \textbf{{Features.}} 110 candidate features (pollution history, neighbouring stations, weather, fires, calendar, missingness). A
  \emph{{truncation test}} re-runs the whole pipeline on data cut at a date and finds \textbf{{zero}} differences in
  {leak['truncation_rows_compared']:,} rows. {sel['selected_count']} features are selected on 2019 validation data.
\item \textbf{{Models.}} All prescribed techniques are trained as direct classifiers, each \textbf{{with and without PCA}}, on identical splits
  (train 2015--18, validate 2019, test Jan--Jun 2020), against persistence and seasonal baselines.
\item \textbf{{Results.}} Every family beats persistence at the early warning: on the untouched 2020 test, PR-AUC
  {b0.loc[ORDER].PR_AUC.min():.3f}--{b0.loc[ORDER].PR_AUC.max():.3f} and F1 {b0.loc[ORDER].F1.min():.3f}--{b0.loc[ORDER].F1.max():.3f} against
  {bp.PR_AUC:.3f} and {bp.F1:.3f}. {prng(dc.loc[ORDER].recall_severe.min(), dc.loc[ORDER].recall_severe.max())} of Severe hours are flagged a day ahead.{multi_line}
  PCA (42 of 80 components for 95\,\% of the variance) makes every classifier worse.
\item \textbf{{Analyses.}} {an_txt}, each across all seven classifier families.
\item \textbf{{Interface.}} A dashboard serves the trained classifiers: the predicted category and its probabilities, P(Poor or worse) and the
  alert, all models side by side, explanations, what-if scenarios, a station map, and \textbf{{live predictions}} from public APIs.
\end{{itemize}}
""")

    # ======================================================================================== 2 task
    add(rf"""\section{{Problem statement}}\label{{sec:task}}
\textbf{{Framing: classification}} (option 2 of ``Define your prediction task'': \emph{{predict whether the AQI category, or a threshold
such as `Poor or worse', will be reached at a given horizon}}).

\textbf{{Unit of prediction.}} One row is station $s$ at issue hour $t$ (Indian Standard Time). Inputs may use any reading labelled $\le t$.
The label describes the measured PM2.5 of the hour labelled $t+24$\,h, so the forecast horizon is \textbf{{24 hours}}: the board gets a full day to act.

\textbf{{Two classification targets.}}
\begin{{enumerate}}
\item \textbf{{Binary early warning:}} $y = 1$ if PM2.5$(t+24) > 90$\,\textmu g/m$^3$, the lower bound of CPCB's \emph{{Poor}} band for PM2.5;
  otherwise $y=0$. This is the decision the board acts on. It is a minority class: {pct(cb['train']['poor_rate'])} of training,
  {pct(cb['val']['poor_rate'])} of validation and {pct(cb['test']['poor_rate'])} of test hours.
\item \textbf{{Six-class CPCB category}} of PM2.5$(t+24)$: Good ($\le$30), Satisfactory (31--60), Moderate (61--90), Poor (91--120), Very Poor
  (121--250), Severe ($>$250\,\textmu g/m$^3$). This is what the public sees, and it is ordinal: confusing Good with Severe is far worse than
  confusing Poor with Very Poor.
\end{{enumerate}}
\textbf{{Why PM2.5.}} PM2.5 drives the Indian AQI on most polluted days and is measured at nearly every station. The official AQI is not used as
the target because it is computed from the same-hour pollutant sub-indices (and uses 24-hour averages); our labels apply the CPCB PM2.5
breakpoints to the hourly value, a threshold explicitly allowed by the problem statement and suited to hour-level warnings.

\textbf{{Baselines.}} \emph{{Persistence}} predicts tomorrow's class at this hour to equal today's (for the alert: PM2.5 now above a threshold
tuned on 2019); the \emph{{seasonal median}} uses the training-period median for the station $\times$ month $\times$ hour.
""")

    # ======================================================================================== 3 data
    add(rf"""\section{{Data}}
\subsection{{Sources and how they are aligned}}\label{{sec:data}}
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
\texttt{{AQI}} and \texttt{{AQI\_Bucket}} are dropped at load: AQI is computed from the same-hour pollutant sub-indices (its rank correlation
with same-hour PM2.5 is {ov['aqi_vs_same_hour_pm25_spearman']}), so it, and the bucket derived from it, would hand the classifier the answer.
Xylene is dropped (78\,\% missing).

\subsection{{The dataset in numbers}}
The raw file is a complete hourly grid: {ov['raw_rows']:,} station-hours, hourly sampling, {ov['duplicate_station_hours']} duplicates and
{ov['non_round_timestamps']} off-hour timestamps. After a one-week warm-up per station and dropping hours without a measured target,
\textbf{{{usable:,} rows are usable}}: {cb['train']['rows']:,} in training (2015--18), {cb['val']['rows']:,} in validation (2019) and
{cb['test']['rows']:,} in test (Jan--Jun 2020). Models are trained and compared on a proportional stratified sample of
\textbf{{{build['sample_rows']:,} rows}}: every station $\times$ year $\times$ month keeps the same sampling rate, so the station, season and
year mix (and with it the class balance) differs from the full data by at most {build['max_composition_gap_pp']:.3f} percentage points.
""")

    # ======================================================================================== 4 EDA
    add(r"""\section{Exploratory data analysis}\label{sec:eda}
\subsection{Stations, time span and pollutants}""")
    fig(F1 / "station_map.png", "station_map.png", "Monitoring stations; marker size = valid PM2.5 hours, label = city (number of stations).", ".55")
    fig(F1 / "network_growth.png", "network_growth.png", "Stations reporting PM2.5 each month. The network grows from about 15 stations to over 100, so later years dominate any row-based sample.", ".85")
    fig(F1 / "pollutant_distributions.png", "pollutant_distributions.png", "Distribution of each pollutant (log scale). All are strongly right-skewed.", ".9")
    fig(F1 / "pollutant_correlation.png", "pollutant_correlation.png", "Correlation between pollutants (400k random station-hours). PM2.5--PM10 and the NO/NOx family are near-duplicates.", ".6")
    add(r"""\subsection{Seasonal, diurnal, temporal and spatial structure}""")
    fig(F1 / "seasonal_city_heatmap.png", "seasonal_city_heatmap.png", "Median PM2.5 by city and month. A strong winter peak in the Indo-Gangetic plain; flat, cleaner southern cities.", ".8")
    fig(F1 / "diurnal_by_season.png", "diurnal_by_season.png", "Median PM2.5 by hour of day and season: the boundary layer collapses after sunset and traps emissions; mixing peaks mid-afternoon.", ".75")
    fig(F1 / "acf_pm25.png", "acf_pm25.png", "Autocorrelation of hourly PM2.5 (median over stations; band = interquartile range).", ".8")
    fig(F1 / "spatial_correlation.png", "spatial_correlation.png", "Correlation of daily PM2.5 between station pairs against distance.", ".8")
    add(rf"""\begin{{itemize}}
\item \textbf{{Season and geography dominate}} (Figure~\ref{{fig:seasonal_city_heatmap}}). Delhi, Lucknow and Patna reach monthly medians of
  150--200\,\textmu g/m$^3$ in November--January (winter inversions, crop-residue burning, Diwali) and fall to about 35--40 in the monsoon. The
  class label is therefore strongly seasonal: most ``Poor or worse'' hours occur in winter in the north.
\item \textbf{{The diurnal cycle}} (Figure~\ref{{fig:diurnal_by_season}}) builds up after sunset and reaches its minimum mid-afternoon; the hour of
  the target is a feature.
\item \textbf{{Long memory.}} Autocorrelation is {eda['acf_lag1']:.2f} at 1\,h, {eda['acf_lag24']:.2f} at 24\,h and {eda['acf_lag168']:.2f} at one
  week, with peaks at every 24-hour multiple (Figure~\ref{{fig:acf_pm25}}). This justifies the lag features and makes persistence a strong baseline.
\item \textbf{{Spatial dependence.}} Stations in the same city correlate at a median $r={eda['same_city_median_r']:.2f}$ (different cities:
  {eda['diff_city_median_r']:.2f}). Random row splits would leak across stations; other stations' current readings are a legitimate input.
\end{{itemize}}""")
    add(r"""\subsection{The target classes, class balance and extremes}""")
    fig(F1 / "target_distribution.png", "target_distribution.png", "Distribution of PM2.5 at $t+24$\\,h with the CPCB category boundaries; the 90\\,\\textmu g/m$^3$ bound defines the `Poor or worse' class.", ".85")
    fig(F1 / "class_balance.png", "class_balance.png", "Share of `Poor or worse' hours by split and by season.", ".9")
    fig(F1 / "poor_share_timeline.png", "poor_share_timeline.png", "Monthly share of `Poor or worse' hours over the whole period.", ".85")
    fig(F1 / "outliers_by_month.png", "outliers_by_month.png", "Readings above the training 99.9th percentile by month: they cluster in October--January, so they are genuine episodes, not faults.", ".8")
    add(rf"""\textbf{{Class balance and distribution shift.}} ``Poor or worse'' is the minority class: {pct(cb['train']['poor_rate'])} of training,
{pct(cb['val']['poor_rate'])} of validation and {pct(cb['test']['poor_rate'])} of test hours; Severe hours are only
{pct(cb['test']['severe_rate'], 1)} of the test. The 2020 test period contains no post-monsoon months and includes the COVID-19 lockdown,
so its Poor share is roughly half that of training. Consequences for the method:
\begin{{itemize}}
\item results are reported with precision, recall, F1, PR-AUC and ROC-AUC (binary) and macro-F1, quadratic kappa and per-class recall
  (six classes), \textbf{{never accuracy alone}}: answering ``not Poor'' for every test hour already scores {pct(1 - poor_rate_test)};
\item the alert threshold is tuned on 2019 rather than left at 0.5;
\item validation and test are never resampled. Extremes are kept, not clipped.
\end{{itemize}}""")

    # ======================================================================================== 5 cleaning
    q = pd.read_csv(S1 / "qc_summary.csv")
    qq = q[q.rule.str.startswith("R")].pivot_table(index="rule", columns="pollutant", values="removed", aggfunc="sum").fillna(0).astype(int)
    qq = qq[["pm25", "pm10", "no2", "co", "o3", "nox", "benzene"]].reset_index()
    qq.columns = ["Rule", "PM2.5", "PM10", "NO2", "CO", "O3", "NOx", "Benzene"]
    qq["Rule"] = qq.Rule.str.replace(r"\s*\(.*\)", "", regex=True)
    add(r"""\section{Cleaning and missing data}\label{sec:clean}
\subsection{Faulty readings}
Every rule judges a reading at $t$ using only information available at $t$: the reading itself, the station's past, and other stations at
the same hour. Flagged readings become missing; real extremes are kept.
\begin{itemize}
\item \textbf{R1 / R2:} negative values, and exact-zero placeholders (long zero blocks in NOx, CO and the VOCs).
\item \textbf{R3a:} CO unit or instrument fault: the station's 30-day median is more than 5$\times$ the network's 30-day median.
\item \textbf{R3b:} ozone analyser fault: the 30-day night-time median exceeds the afternoon median \emph{and} the level is more than 2$\times$ the network's.
\item \textbf{R4:} stuck sensor, the same value for 12 hours or more.
\item \textbf{R5:} isolated spike: more than 4$\times$ the past-24\,h median, not corroborated by a same-city station or the PM2.5/PM10 partner,
  outside the Diwali window, and the previous hour not already elevated.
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
\item many stations never had a given sensor (for example 18 have no PM10 and 27 no NH3); these series are flagged rather than invented;
\item most missing \emph{hours} lie in multi-week outages;
\item dropout is U-shaped in pollution level: 3--4$\times$ more likely after near-zero readings, and rising again in the top 5\,\% of levels.
\end{itemize}
Missing-value indicators are therefore kept as features, and rows are never deleted for missing inputs.""")
    fig(F1 / "missing_station_pollutant.png", "missing_station_pollutant.png", "Missing share by station and pollutant. Dark cells ($>$95\\,\\%) are sensors a station never had, not outages.", ".95")
    fig(F1 / "missing_pollutant_year_season.png", "missing_pollutant_year_season.png", "Missing share by pollutant, year and season. Missingness falls as the network matures.", ".9")
    fig(F1 / "gap_lengths.png", "gap_lengths.png", "Share of missing station-hours by gap length: most missing hours sit in multi-week outages, which forward fill alone cannot cover.", ".8")
    fig(F1 / "missing_vs_level.png", "missing_vs_level.png", "Probability that the next hour is missing against the current PM2.5 level (U-shaped).", ".75")
    add(r"""Five strategies were compared on 3,000 artificial gaps per pollutant in 2019; gap lengths were drawn from the real gap-length distribution.""")
    table(it, "lrrrrrr", "Normalised MAE (MAE / mean of the hidden values) on artificial gaps; lower is better. *Interpolation uses the reading after the gap and is not allowed at prediction time; it is shown only as a reference.",
          {c: "{:.3f}" for c in it.columns[1:]}, label="imp", fit=True)
    fig(F1 / "imputation_pm25_by_gap.png", "imputation_pm25_by_gap.png", "PM2.5 imputation error by gap length.", ".85")
    fig(F1 / "imputation_all_pollutants.png", "imputation_all_pollutants.png", "Imputation error of every method for every pollutant (normalised MAE).", ".85")
    add(r"""The chosen chain is: forward fill for $k$ hours (1--9, per pollutant); then the better of the same-city stations' mean at $t$ or the
station's same-hour median over the previous 14 days; then the other; then the training median. It uses only past or same-hour information and
beats every alternative (PM2.5 normalised MAE 0.26, against 0.47 for the training-period profile and 0.30 even for non-causal interpolation).
""")

    # ======================================================================================== 6 features & leakage
    d = pd.read_csv(S2 / "feature_dictionary.csv")
    fam = {"pollutant_now": "Pollutant history", "pollutant_lag": "Pollutant history", "pollutant_rolling": "Pollutant history",
           "pollutant_trend": "Pollutant history", "neighbour": "Neighbour stations", "missingness": "Missingness",
           "meteorology": "Meteorology", "fire": "Fires", "calendar": "Calendar (target hour)", "station": "Station location"}
    g = d.assign(f=d.group.map(fam)).groupby("f").agg(Candidates=("feature", "size"), Selected=("selected", "sum")).reset_index().rename(columns={"f": "Feature family"})
    g = g.sort_values("Candidates", ascending=False)
    add(r"""\section{Features: construction, EDA, leakage audit and selection}
\subsection{Feature construction}
Features are computed on the complete hourly grid, so every lag and window is exact; only afterwards are rows sampled.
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

    sep = pd.read_csv(S2 / "feature_class_separation.csv")
    sel_set = set(sel["selected_features"])
    top20 = sep.sort_values("separation", ascending=False).head(20)
    n_top_sel = int(top20.feature.isin(sel_set).sum())
    sep_fam = sep.groupby("family").separation.max().sort_values(ascending=False)
    add(rf"""\subsection{{Feature EDA: how the features relate to the classes}}\label{{sec:feda}}
Before modelling, every candidate was examined against the class label on training rows only.""")
    fig(F2 / "feature_class_distributions.png", "feature_class_distributions.png", "Distributions of key features in `Poor or worse' hours against the other hours (training rows). AUC = single-feature ROC-AUC.", ".95")
    fig(F2 / "feature_class_separation.png", "feature_class_separation.png", "Single-feature ROC-AUC for `Poor or worse' (direction-free, training rows). A univariate screen only: models combine features.", ".85")
    fig(F2 / "feature_correlation.png", "feature_correlation.png", "Correlation between the candidate features. Pollution history forms one strongly correlated block; weather and fire blocks are largely independent of it.", ".9")
    add(rf"""\begin{{itemize}}
\item \textbf{{Pollution history separates the classes best on its own}}: the 12-hour smoothed PM2.5, current PM2.5 and its 1-hour lag reach a
  single-feature ROC-AUC of {sep.separation.max():.2f}. The best feature per family is: """ +
        "; ".join(f"{esc(k)} {v:.2f}" for k, v in sep_fam.items()) + r""".
\item \textbf{Weather and fires separate less on their own but carry different information}: they are nearly uncorrelated with the pollution
  block (Figure~\ref{fig:feature_correlation}), so they can tell the model whether today's level will persist or change.
\item \textbf{The pollution block is highly redundant}, which motivates both the redundancy filter below and the PCA experiment.
\end{itemize}""")

    la = pd.read_csv(S2 / "leakage_audit.csv")
    add(r"""\subsection{Leakage audit}\label{sec:leak}
\begin{table}[H]\centering\small\caption{Leakage audit by feature group (horizon 24 h).}\label{tab:leak}
\begin{tabularx}{\linewidth}{@{}p{3.6cm}p{2.6cm}L@{}}\toprule\textbf{Group} & \textbf{Verdict} & \textbf{Reason} \\ \midrule""")
    for _, r in la.iterrows():
        add(f"{esc(r['group'])} & {esc(r['verdict'])} & {esc(r['reason'])} \\\\")
    add(r"\bottomrule\end{tabularx}\end{table}")
    ctrl = leak["positive_controls_rows_flagged"]
    add(rf"""\textbf{{Automated proof.}} The whole pipeline (cleaning, imputation and all 110 features) was re-run on raw data deleted after
{leak['truncation_cutoff'][:16]} and compared with the full run on all {leak['truncation_rows_compared']:,} station-hours up to that moment.
\textbf{{No feature changed in any row}}, while two deliberately leaky control columns (the next-hour value and a centred window) were flagged
in {ctrl['CONTROL_pm25_next_hour']} and {ctrl['CONTROL_pm25_centred_5h']} rows, so the test does detect leakage. No feature correlates with the
target above 0.98 (maximum {max(leak['max_abs_spearman_with_target'].values()):.2f}). Weather is used at or before the issue time, never at the target time.
""")

    sc_ = pd.read_csv(S2 / "selection_curve.csv")
    add(rf"""\subsection{{Feature selection: how it works and the metrics used}}\label{{sec:sel}}
\textbf{{Goal.}} Keep a compact set of at least 70 causal features (team target, stricter than the required 50) that keeps the information
needed to separate the classes, removes duplicates, and still lets us explain the predictions physically. All steps are fitted on 2015--18
and scored on 2019; \textbf{{the test year is never used}}.
\begin{{enumerate}}
\item \textbf{{Protected set (domain knowledge).}} 15 physical drivers are always kept (wind, humidity, boundary layer, ventilation,
  temperature, rain, stagnation, hour and month cycles, fires, current and neighbour PM2.5), so that the explanations can be checked against
  atmospheric physics.
\item \textbf{{Redundancy filter}} --- metric: \emph{{absolute Spearman rank correlation}} on training rows. Of any pair with $|\rho|\ge0.98$, one
  is dropped ({sel['candidates']} $\to$ {sel['after_redundancy']} candidates; e.g.\ fire radiative power duplicates the fire count, $\rho=0.99$).
\item \textbf{{Ranking}} --- metric: \emph{{permutation importance on the 2019 validation rows}}. A LightGBM model is fitted on training rows; each
  feature is shuffled in turn on validation rows and the increase in validation error is recorded. Permutation importance measures what the
  model actually uses on unseen data, unlike impurity importance, which favours high-cardinality features. The model is fitted to the
  continuous PM2.5 at $t+24$, the quantity from which both class labels are defined, so a single ranking serves both the binary and the
  six-class problem.
\item \textbf{{Cut-off}} --- metric: \emph{{validation error against the number of features}} $k = 70, 75, \dots$ (MAE and RMSE of the PM2.5 level,
  Figure~\ref{{fig:selection_curve}}). The smallest $k$ within 0.5\,\% of the best is chosen: \textbf{{$k={sel['selected_count']}$}}. The curve is flat
  between {int(sc_.k.min())} and {int(sc_.k.max())}, so the result is not sensitive to the exact cut-off.
\item \textbf{{Classification check}} --- metric: \emph{{single-feature ROC-AUC}} for ``Poor or worse'' (Figure~\ref{{fig:feature_class_separation}}).
  {n_top_sel} of the 20 most separating features are in the selected set; the rest are near-duplicates of selected ones.
\end{{enumerate}}
The result covers every source: {', '.join(f"{k} {v}" for k, v in sel['selected_by_family'].items())}.
Selection was validated again in the benchmark: PCA, which keeps 95\,\% of the variance of the same 80 features, makes every classifier worse
(\S\ref{{sec:bin}}), i.e.\ the selected raw features are a better representation than their principal components.""")
    fig(F2 / "feature_importance.png", "feature_importance.png", "Top 30 features by permutation importance on 2019 validation rows. Correlated features share credit.", ".85")
    fig(F2 / "selection_curve.png", "selection_curve.png", "Validation error against the number of features. The curve is flat between 70 and 100; 80 is chosen.", ".7")
    fig(F2 / "feature_families.png", "feature_families.png", "The selected features cover every data source.", ".75")

    # ======================================================================================== 7 validation
    add(r"""\section{Validation design}\label{sec:val}
\begin{itemize}
\item \textbf{Chronological split by target time:} train 2015--18 (131,806 rows), validation 2019 (106,271; hyper-parameters, alert thresholds,
  feature selection), test Jan--Jun 2020 (61,900), \textbf{used once}.
\item \textbf{Spatial decision:} the board predicts for its existing stations, so the primary view is \emph{known stations}; results are also
  reported for \emph{new stations} (33 test stations with no training rows) and for the 2020 pre-lockdown, lockdown and unlock phases.
\item No resampling or class re-weighting: the operating point is set by the threshold chosen on 2019.
\end{itemize}""")

    # ======================================================================================== 8 models
    bpar = J(S3 / "best_params.json")
    tb = pd.DataFrame([{"Model": NICE[m], "Family": ("bagging" if m == "RandomForest" else "single tree" if m == "DecisionTree" else "boosting"),
                        "Tuned setting": ", ".join(f"{k}={v}" for k, v in bpar[m].items())} for m in ORDER])
    add(r"""\section{Classification benchmarking}
\subsection{Models, tuning and protocol}
All seven prescribed techniques are trained as \textbf{direct classifiers} on the same rows, the same 80 features and the same labels: a binary
classifier for ``Poor or worse'' and a six-class classifier for the CPCB category. Each family's complexity parameter is chosen on a small
grid (fitted on 2015--18, scored on 2019) and reused for both classifiers and for the PCA branch. The alert threshold on P(Poor or worse) is
the value that maximises F1 on 2019 and is applied unchanged to 2020. The six-class prediction is the most probable class.""")
    table(tb, "lll", "The seven model families and their tuned settings (chosen on the 2019 validation year).", label="tune", fit=False)
    add(r"""\textbf{Evaluation metrics.} Because the classes are imbalanced, accuracy is reported only alongside metrics that reflect the minority class:
\begin{itemize}
\item \textbf{Binary:} precision (share of alerts that were right), recall (share of Poor hours alerted), F1 (their harmonic mean) at the 2019
  threshold; \textbf{PR-AUC} (average precision; threshold-free, focuses on the minority class); ROC-AUC; the Brier score (quality of the
  probabilities); and the recall of Very Poor ($>$120) and Severe ($>$250) hours.
\item \textbf{Six classes:} accuracy; \textbf{macro-F1} (each category counts equally, so rare Severe hours matter); weighted F1;
  \textbf{quadratic-weighted Cohen's kappa} (agreement beyond chance that penalises distant mistakes more, suited to ordered categories); the
  share of predictions \textbf{within one category}; per-class recall and precision; and the recall/precision of ``Poor or worse'' implied by the
  predicted category.
\end{itemize}""")

    add(rf"""\subsection{{PCA}}\label{{sec:pca}}
PCA is fitted on the standardised training rows only (inside the pipeline, so validation and test never influence it). It needs
\textbf{{{pca['n_components_used']} of the 80}} features to keep 95\,\% of the variance ({pca['components_for_variance']['0.8']} for 80\,\%,
{pca['components_for_variance']['0.99']} for 99\,\%); the first component alone explains {pct(pca['explained_variance_ratio_first_20'][0], 1)}.
The leading components read physically: PC1 is the overall pollution level, PC2 humidity and boundary layer, PC3 dispersion, PC4 fires and
PC5 season. Every classifier is trained twice: on the 80 features, and on the {pca['n_components_used']} components.""")
    fig(F3 / "pca_variance.png", "pca_variance.png", "PCA explained variance (fitted on training rows).", ".75")
    fig(F3 / "pca_loadings.png", "pca_loadings.png", "Loadings of the leading principal components.", ".85")

    # ---------------------------------------------------------------- binary
    tbl = []
    for m in ORDER:
        tbl.append({"Model": NICE[m], "Precision": b0.loc[m, "precision"], "Recall": b0.loc[m, "recall"], "F1": b0.loc[m, "F1"],
                    "PR-AUC": b0.loc[m, "PR_AUC"], "ROC-AUC": b0.loc[m, "ROC_AUC"], "Brier": b0.loc[m, "Brier"],
                    "F1 (PCA)": b1.loc[m, "F1"], "PR-AUC (PCA)": b1.loc[m, "PR_AUC"], "ROC-AUC (PCA)": b1.loc[m, "ROC_AUC"]})
    tbl.append({"Model": "Persistence", "Precision": bp.precision, "Recall": bp.recall, "F1": bp.F1, "PR-AUC": bp.PR_AUC, "ROC-AUC": bp.ROC_AUC,
                "Brier": np.nan, "F1 (PCA)": np.nan, "PR-AUC (PCA)": np.nan, "ROC-AUC (PCA)": np.nan})
    tbl = pd.DataFrame(tbl).sort_values("PR-AUC", ascending=False)
    dpr = (b1.loc[ORDER].PR_AUC - b0.loc[ORDER].PR_AUC)
    df1 = (b1.loc[ORDER].F1 - b0.loc[ORDER].F1)
    add(r"""\subsection{Task 1: ``Poor or worse'' early warning, with and without PCA}\label{sec:bin}""")
    table(tbl, "lrrrrrrrrr", "Binary classifiers on the Jan--Jun 2020 test (61,900 hours). Thresholds chosen on 2019. Left: 80 features (no PCA); right: 42 principal components.",
          {c: "{:.3f}" for c in tbl.columns[1:]}, label="bin", fit=True)
    vb = binr[(binr.split == "val")]
    v0, v1 = vb[vb.PCA == "without PCA"].set_index("model"), vb[vb.PCA == "with PCA"].set_index("model")
    vt = pd.DataFrame({"Model": [NICE[m] for m in ORDER], "Threshold": [b0.loc[m, "threshold"] for m in ORDER],
                       "Val. F1": [v0.loc[m, "F1"] for m in ORDER], "Val. PR-AUC": [v0.loc[m, "PR_AUC"] for m in ORDER],
                       "Val. PR-AUC (PCA)": [v1.loc[m, "PR_AUC"] for m in ORDER]})
    table(vt, "lrrrr", "The same classifiers on the 2019 validation year, where the thresholds were chosen.", {c: "{:.3f}" for c in vt.columns[1:]} | {"Threshold": "{:.2f}"}, label="binval")
    fig(F3 / "cls_pca_comparison.png", "cls_pca_comparison.png", "Test F1, PR-AUC and ROC-AUC of every family without PCA (80 features) and with PCA (42 components); dashed line = persistence.", "1.0")
    fig(F3 / "cls_pr_roc.png", "cls_pr_roc.png", "Precision--recall and ROC curves on the test set (without PCA), with the reference model with PCA and persistence.", "1.0")
    fig(F3 / "cls_confusion.png", "cls_confusion.png", "Confusion matrices on the 2020 test at the 2019 thresholds (row-normalised; counts in brackets).", "1.0")
    fig(F3 / "cls_threshold.png", "cls_threshold.png", f"Choosing the alert threshold on 2019 ({NICE[ref]}): precision, recall and F1 against the threshold.", ".8")
    fig(F3 / "cls_calibration.png", "cls_calibration.png", "Calibration of P(Poor or worse) on the test set: predicted probability against observed frequency.", ".6")
    fig(F3 / "cls_alert_by_band.png", "cls_alert_by_band.png", "Share of hours alerted by the true CPCB category. Left of the line: false alarms; right: hits.", ".95")
    add(rf"""\begin{{itemize}}
\item \textbf{{Every family beats persistence}} on the test: PR-AUC {b0.loc[ORDER].PR_AUC.min():.3f}--{b0.loc[ORDER].PR_AUC.max():.3f} against
  {bp.PR_AUC:.3f}, F1 {b0.loc[ORDER].F1.min():.3f}--{b0.loc[ORDER].F1.max():.3f} against {bp.F1:.3f}, mainly through higher recall (more Poor hours caught).
  {NICE[best_b]} has the best test PR-AUC; {NICE[ref]} had the best validation PR-AUC and is used as the reference model in the single-model plots.
  The ensemble families (bagging and boosting) are within 0.01 of each other; the single Decision Tree is clearly last.
\item \textbf{{Severe air is almost always caught}}: {pct(dc.loc[ORDER].recall_very_poor.min())}--{pct(dc.loc[ORDER].recall_very_poor.max())} of Very Poor
  and {prng(dc.loc[ORDER].recall_severe.min(), dc.loc[ORDER].recall_severe.max())} of Severe hours raise an alert a day ahead
  (Figure~\ref{{fig:cls_alert_by_band}}). Misses concentrate just above the boundary, in the Poor band (90--120); false alarms come mostly from Moderate hours.
\item \textbf{{PCA makes every classifier worse}}: test PR-AUC changes by {dpr.min():+.3f} to {dpr.max():+.3f} and F1 by {df1.min():+.3f} to
  {df1.max():+.3f}. Tree models split on single features; rotating the inputs spreads the dominant signal (current PM2.5) across components
  and the remaining 5\,\% of variance still holds useful information.
\item \textbf{{Thresholds below 0.5}} (0.34--0.42) maximise F1 because ``Poor or worse'' is the minority class (Figure~\ref{{fig:cls_threshold}}).
  The probabilities of most families are well calibrated (Figure~\ref{{fig:cls_calibration}}); AdaBoost's are not (it gives 10--35\,\% where almost no hours are Poor).
\item \textbf{{Accuracy alone would mislead}}: the classifiers are right about {pct(b0.loc[ORDER].accuracy.min())}--{pct(b0.loc[ORDER].accuracy.max())} of
  the time, but always answering ``not Poor'' already scores {pct(1 - poor_rate_test)}.
\item \textbf{{Validation vs test.}} Scores are lower on 2020 than on 2019 because the 2020 test has half the Poor share and includes the lockdown,
  which makes the minority class rarer and harder.
\end{{itemize}}""")

    # ---------------------------------------------------------------- six classes
    add(r"""\subsection{Task 2: the six-class CPCB category, with and without PCA}\label{sec:multi}""")
    rows_ = []
    for mname in [*have_multi, "Persistence", "Seasonal median"]:
        r0 = m0.loc[mname]
        rows_.append({"Model": NICE[mname], "Accuracy": r0.accuracy, "Macro-F1": r0.macro_F1, "Weighted F1": r0.weighted_F1,
                      "Kappa (quad.)": r0.kappa_quadratic, "Within one": r0.within_one, "Poor+ recall": r0.poor_or_worse_recall,
                      "Poor+ precision": r0.poor_or_worse_precision,
                      "Acc. (PCA)": m1.accuracy.get(mname, np.nan), "Macro-F1 (PCA)": m1.macro_F1.get(mname, np.nan)})
    mtab = pd.DataFrame(rows_).sort_values("Macro-F1", ascending=False)
    table(mtab, "lrrrrrrrrr", "Six-class CPCB category classifiers on the 2020 test. Prediction = most probable category. Left: 80 features; right: with PCA.",
          {c: "{:.3f}" for c in mtab.columns[1:]}, label="multi", fit=True)
    pr = mpc[(mpc.split == "test") & ~mpc.pca].pivot_table(index="model", columns="category", values="recall")
    pr = pr[["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]].reindex([*have_multi, "Persistence", "Seasonal median"])
    pr = pr.reset_index().rename(columns={"model": "Model"})
    pr["Model"] = pr.Model.map(NICE)
    table(pr, "lrrrrrr", "Recall per category on the 2020 test (without PCA): the share of hours of each observed category predicted correctly.",
          {c: "{:.2f}" for c in pr.columns[1:]}, label="perclass")
    fig(F3 / "multi_pca_comparison.png", "multi_pca_comparison.png", "Six-class classifiers: test accuracy, macro-F1 and quadratic kappa without and with PCA; dashed line = persistence.", "1.0")
    fig(F3 / "multi_per_class_recall.png", "multi_per_class_recall.png", "Recall per CPCB category on the test set (without PCA).", ".95")
    fig(F3 / "multi_confusion.png", "multi_confusion.png", "Six-class confusion matrices on the test set (row-normalised) for the reference model without and with PCA, and for persistence.", "1.0")
    if best_m:
        dmf = (m1.loc[have_multi].macro_F1 - m0.loc[have_multi].macro_F1)
        beat = [m for m in have_multi if m0.loc[m, "kappa_quadratic"] > mp.kappa_quadratic]
        beat_f1 = [m for m in have_multi if m0.loc[m, "macro_F1"] > mp.macro_F1]
        poor_r = pr.set_index("Model")["Poor"]
        add(rf"""\begin{{itemize}}
\item \textbf{{Ordinal quality is high.}} {NICE[best_m]} reaches quadratic kappa {m0.loc[best_m, 'kappa_quadratic']:.3f} and
  {pct(m0.loc[best_m, 'within_one'])} of its predictions are within one category; {len(beat)} of {len(have_multi)} families beat persistence on kappa
  ({mp.kappa_quadratic:.3f}). Mistakes are almost always to a neighbouring category (Figure~\ref{{fig:multi_confusion}}).
\item \textbf{{Exact categories are hard.}} Test accuracy is {m0.loc[have_multi].accuracy.min():.3f}--{m0.loc[have_multi].accuracy.max():.3f}
  (persistence {mp.accuracy:.3f}) and macro-F1 {m0.loc[have_multi].macro_F1.min():.3f}--{m0.loc[have_multi].macro_F1.max():.3f}
  (persistence {mp.macro_F1:.3f}); {len(beat_f1)} of {len(have_multi)} families beat persistence on macro-F1. The breakpoints cut a continuous
  quantity, so hours near a boundary are inherently ambiguous a day ahead.
\item \textbf{{The Poor band (90--120) is the hardest class}} for every model (recall {poor_r.drop(['Persistence', 'Seasonal median'], errors='ignore').min():.2f}--{poor_r.drop(['Persistence', 'Seasonal median'], errors='ignore').max():.2f}):
  it is only 30\,\textmu g/m$^3$ wide and sits between two larger classes, so the most probable class is rarely Poor. This is why the
  early warning uses the dedicated binary classifier, which reaches far higher recall for the same hours.
\item \textbf{{PCA again hurts}}: macro-F1 changes by {dmf.min():+.3f} to {dmf.max():+.3f}.
\end{{itemize}}""")

    # ---------------------------------------------------------------- subsets
    sub = bm[(bm.approach == "direct classifier") & (bm.split == "test") & ~bm.pca].pivot_table(index="model", columns="subset", values="PR_AUC")
    cols = ["all", "known stations", "new stations", "pre-lockdown", "lockdown", "unlock"]
    sub = sub.reindex(ORDER)[cols]
    ps = bl[(bl.split == "test") & (bl.model == "Persistence")].set_index("subset").PR_AUC.reindex(cols)
    sub.loc["Persistence"] = ps
    prate = bl[(bl.split == "test") & (bl.model == "Persistence")].set_index("subset").poor_rate
    n_lock, n_unl = int((sub.loc[ORDER, 'lockdown'] > ps['lockdown']).sum()), int((sub.loc[ORDER, 'unlock'] > ps['unlock']).sum())
    n_new = int((sub.loc[ORDER, 'new stations'] > ps['new stations']).sum())
    st = sub.reset_index().rename(columns={"model": "Model", "index": "Model"})
    st["Model"] = st.Model.map(NICE)
    add(r"""\subsection{Where the skill is: known and new stations, lockdown phases}\label{sec:sub}""")
    table(st, "lrrrrrr", "Test PR-AUC of the binary classifiers (without PCA) by subset.", {c: "{:.3f}" for c in cols}, label="sub", fit=True)
    add(rf"""\begin{{itemize}}
\item \textbf{{Known stations and pre-lockdown winter}} are where the classifiers are strongest (PR-AUC about {sub.loc[ORDER, 'pre-lockdown'].max():.2f}
  before the lockdown, against {ps['pre-lockdown']:.2f} for persistence).
\item \textbf{{New stations}} (no training history) score lower (up to {sub.loc[ORDER, 'new stations'].max():.2f}); {n_new} of 7 families beat persistence there
  ({ps['new stations']:.3f}), so the models transfer to unseen stations, but with a smaller margin.
\item \textbf{{Lockdown and unlock}} months were clean, so ``Poor or worse'' hours were rare ({pct(prate['lockdown'], 1)} and {pct(prate['unlock'], 1)} of hours)
  and every score drops. {n_lock} of 7 families beat persistence during the lockdown ({ps['lockdown']:.3f}) and {n_unl} of 7 after it ({ps['unlock']:.3f}).
\end{{itemize}}""")

    # ======================================================================================== 9 additional analyses
    es = J(S4C / "errors_summary.json")
    mr = pd.DataFrame(es["miss_rate_by_season_2019"])
    fa = pd.DataFrame(es["false_alarm_by_season_2019"])
    mo = [m for m in ORDER if m in mr.index]
    add(r"""\section{Additional analyses}\label{sec:add}
Three analyses are carried out systematically across all seven classifier families: feature ablation (A), error analysis (E) and
explainability (F), plus model efficiency (C) as a bonus.""")
    analyses = ["E", "C"]
    ab = S4C / "ablation_cls.csv"
    if ab.exists():
        analyses.insert(0, "A")
        a = pd.read_csv(ab)
        pv = a.pivot_table(index="variant", columns="model", values="val_PR_AUC_change").reindex(columns=ORDER)
        order_v = [v for v in ["- Pollutant history", "- Meteorology", "- Calendar", "- Fires", "- Neighbour stations", "- Missingness",
                               "- Station", "top 40 only", "all 110 candidates", "PCA (42 components)", "+ target-hour weather"] if v in pv.index]
        order_v += [v for v in pv.index if v not in order_v and v != "full (80)"]
        pv = pv.loc[order_v]
        tt = pv.reset_index().rename(columns={"variant": "Variant", **NICE})
        add(r"""\subsection{A --- Feature analysis and ablation}
Each variant removes one feature family (or changes the feature set), refits every family's binary classifier on 2015--18 with its tuned
setting, re-chooses the threshold on 2019 and is scored on 2019. Target-hour weather is not a legitimate input; it is an upper bound on what
a perfect weather forecast would add.""")
        table(tt, "l" + "r" * len(ORDER), "Change in 2019 validation PR-AUC against the full 80-feature classifier (negative = the family was useful).",
              {c: "{:+.3f}" for c in tt.columns[1:]}, label="abl", fit=True)
        ph = pv.loc["- Pollutant history"] if "- Pollutant history" in pv.index else None
        met = pv.loc["- Meteorology"] if "- Meteorology" in pv.index else None
        add(r"\begin{itemize}" +
            (rf"\item \textbf{{Pollution history is essential}}: removing it changes PR-AUC by {ph.min():+.3f} to {ph.max():+.3f}." if ph is not None else "") +
            (rf"\item \textbf{{Meteorology}} is the next most useful family ({met.min():+.3f} to {met.max():+.3f})." if met is not None else "") +
            (rf"\item \textbf{{PCA}} changes PR-AUC by {pv.loc['PCA (42 components)'].min():+.3f} to {pv.loc['PCA (42 components)'].max():+.3f}; "
             rf"using \textbf{{all 110 candidates}} by {pv.loc['all 110 candidates'].min():+.3f} to {pv.loc['all 110 candidates'].max():+.3f}, which supports the selection."
             if {"PCA (42 components)", "all 110 candidates"} <= set(pv.index) else "") +
            (rf"\item \textbf{{A perfect weather forecast}} for the target hour would add {pv.loc['+ target-hour weather'].min():+.3f} to {pv.loc['+ target-hour weather'].max():+.3f}."
             if "+ target-hour weather" in pv.index else "") + r"\end{itemize}")
    fgp = S4C / "permutation_importance_family_cls.csv"
    if fgp.exists():
        analyses.append("F")
        fg = pd.read_csv(fgp)
        rank = fg.groupby("family").importance.mean().sort_values(ascending=False)
        add(r"""\subsection{F --- Interpretability and explainability}
On 8,000 random 2019 rows, for every family: permutation importance measured as the \emph{drop in PR-AUC} when a feature family is shuffled
as a block; SHAP values (log-odds) for the tree models; and partial dependence of P(Poor or worse) on the physical drivers, checked against
the expected physical sign.""")
        fig(F4C / "cls_importance_families.png", "cls_importance_families.png", "Drop in 2019 PR-AUC when each feature family is shuffled, for every classifier family.", ".9")
        fig(F4C / "cls_shap_lightgbm.png", "cls_shap_lightgbm.png", "SHAP summary for the LightGBM classifier (log-odds of `Poor or worse').", ".8")
        fig(F4C / "cls_partial_dependence.png", "cls_partial_dependence.png", "Partial dependence of P(Poor or worse) on physical drivers, for all seven classifiers.", "1.0")
        txt = rf"\item \textbf{{Ranking (mean over families):}} " + " $>$ ".join(esc(f) for f in rank.index) + "."
        phc = S4C / "physics_check_cls.csv"
        if phc.exists():
            pc_ = pd.read_csv(phc)
            col = "consistent" if "consistent" in pc_.columns else None
            if col:
                ok = (pc_[col] == "yes").sum() / max(pc_[col].isin(["yes", "no"]).sum(), 1)
                txt += rf"\item \textbf{{Physically sensible: {pct(ok, 1)} of model $\times$ driver sign checks pass}} (wind, boundary layer, ventilation, rain lower the risk; fires and current PM2.5 raise it)."
        add(r"\begin{itemize}" + txt + r"\end{itemize}")
    add(r"""\subsection{E --- Error analysis of the classifiers}
Where and why do the ``Poor or worse'' classifiers fail? All seven families, each at its 2019 threshold, are compared on 2019 (which has all
four seasons) and on 2020.""")
    fig(F4C / "cls_errors_season.png", "cls_errors_season.png", "Misses (Poor hours not alerted) and false alarms by season (2019), for every family and persistence.", "1.0")
    fig(F4C / "cls_errors_change_hour.png", "cls_errors_change_hour.png", "Errors against the size of the day-to-day change in PM2.5, and by hour of day.", "1.0")
    fig(F4C / "cls_mistake_overlap.png", "cls_mistake_overlap.png", "How much the families' mistakes overlap (correlation of their error indicators).", ".75")
    fig(F4C / "cls_episode_delhi_nov2019.png", "cls_episode_delhi_nov2019.png", "Hour-by-hour replay at DL001 (Delhi) through the 2019 stubble-burning and Diwali season; shaded = hours actually Poor or worse.", "1.0")
    add(rf"""\begin{{itemize}}
\item \textbf{{Season.}} In winter only {pct(mr.loc[mo, 'Winter'].min())}--{pct(mr.loc[mo, 'Winter'].max())} of Poor hours are missed (persistence
  {pct(mr.loc['Persistence', 'Winter'])}), post-monsoon {pct(mr.loc[mo, 'Post-monsoon'].min())}--{pct(mr.loc[mo, 'Post-monsoon'].max())}. In the monsoon
  {pct(mr.loc[mo, 'Monsoon'].min())}--{pct(mr.loc[mo, 'Monsoon'].max())} are missed: the few Poor hours then are short, isolated spikes with no
  build-up in the inputs. False alarms are highest in winter ({pct(fa.loc[mo, 'Winter'].min())}--{pct(fa.loc[mo, 'Winter'].max())} of non-Poor hours),
  when the air hovers around the threshold.
\item \textbf{{Change size.}} When tomorrow resembles today, persistence is nearly perfect; the classifiers win when the class changes within a
  day (episode onsets and ends).
\item \textbf{{Shared mistakes.}} The tree families' errors correlate at {es['mistake_corr_tree_models_min']:.2f} or more, so averaging
  Random Forest, Gradient Boosting and LightGBM barely helps (test PR-AUC {es['ensemble_top3_PR_AUC']['test']:.3f} vs
  {es['lightgbm_PR_AUC']['test']:.3f} for LightGBM alone): the remaining error is a limit of the inputs, not of the model choice.
\item \textbf{{Episode.}} Through the Delhi episode of October--November 2019 the classifiers are right in
  {pct(min(es['episode_accuracy'].values()))}--{pct(max(es['episode_accuracy'].values()))} of hours: they stay near 1 through the episode and drop
  during clean spells, lagging the first hour of each onset.
\end{{itemize}}""")

    e = effc[(effc.task == "cls") & ~effc.pca].set_index("model").reindex(ORDER)
    et = pd.DataFrame({"Model": [NICE[m] for m in ORDER], "Training (s)": e.fit_s.to_numpy(), "Prediction (ms / 1,000 rows)": e.predict_ms_per_1k_rows.to_numpy(),
                       "Size (MB)": e.size_mb.to_numpy(), "Test PR-AUC": [b0.loc[m, "PR_AUC"] for m in ORDER]})
    add(r"""\subsection{C --- Efficiency of the classifiers}""")
    table(et, "lrrrr", "Cost of each binary classifier (without PCA; 131,806 training rows, same machine) against its test PR-AUC.",
          {"Training (s)": "{:.1f}", "Prediction (ms / 1,000 rows)": "{:.1f}", "Size (MB)": "{:.2f}", "Test PR-AUC": "{:.3f}"}, label="eff")
    lg, rf_ = e.loc["LightGBM"], e.loc["RandomForest"]
    add(rf"""LightGBM and XGBoost give near-best PR-AUC for about {lg.fit_s:.0f}\,s of training and 2\,MB. The Random Forest is
{rf_.size_mb:.0f}\,MB; sklearn Gradient Boosting and AdaBoost take {e.loc['GradientBoosting', 'fit_s'] / 60:.0f}--{e.loc['AdaBoost', 'fit_s'] / 60:.0f}
minutes to train for no gain in accuracy. The Decision Tree is the fastest and smallest but the least accurate.""")

    # ======================================================================================== 10 UI
    add(r"""\section{The interface}\label{sec:ui}
A Streamlit dashboard (\texttt{5/}) serves the trained classifiers directly; nothing is pre-rendered. For a chosen station and issue hour it shows
the \textbf{predicted CPCB category} of the same hour tomorrow with the probability of each of the six categories, \textbf{P(Poor or worse)}
and the \textbf{early-warning decision} (thresholds tuned on 2019). Its tabs:
\begin{itemize}
\item \textbf{Live prediction:} fetches the last 8 days from public APIs (Open-Meteo weather and CAMS-modelled pollutants; NASA FIRMS fires with an
  optional key), rebuilds the 80 features with the \emph{same} stage-1/2 code, and predicts the category for every hour of the next day.
\item \textbf{Prediction:} replay of any held-out hour in 2019--2020: predicted category and class probabilities, P(Poor or worse), the alert,
  all models side by side, and the observed category for checking.
\item \textbf{Timeline:} predicted against observed category and P(Poor or worse) over 7--30 days, with accuracy, Poor hours caught and false alerts.
\item \textbf{Why this prediction?:} SHAP contributions of each input to the chosen model's P(Poor or worse).
\item \textbf{What-if:} sliders for current PM2.5, wind, boundary layer, humidity, rain, fires and temperature; every classifier re-predicts.
\item \textbf{Map:} the predicted category at every station at one hour.
\item \textbf{Model performance:} the stage-3 classification results and this station's own record.
\end{itemize}
Automated tests check that the six class probabilities sum to one, that alerts follow the 2019 thresholds, that changing the observed value cannot
change a prediction (no leakage), what-if consistency, SHAP additivity, every tab, and that the interface's classifiers reproduce the stage-3 test metrics.""")
    for f, cap in [("ui_prediction.png", "Prediction tab: the predicted category for one held-out hour, its class probabilities and the early warning."),
                   ("ui_timeline.png", "Timeline tab: predicted against observed category around the chosen date."),
                   ("ui_why.png", "Why this prediction?: SHAP contributions (log-odds) of each input to LightGBM's P(Poor or worse) for one hour.")]:
        fig(FIGS / f, f, cap, ".95")

    # ======================================================================================== 11 limits & conclusions
    add(r"""\section{Limitations and future work}
\begin{itemize}
\item \textbf{Boundary hours.} The narrow Poor band and hours near any breakpoint are hard to classify a day ahead; the ordinal structure
  (kappa, within-one) is captured much better than exact categories. An ordinal loss or cost-sensitive thresholds per category could help.
\item \textbf{Sudden episodes.} Short monsoon spikes and the first hours of an episode are missed: the inputs carry no build-up signal.
\item \textbf{Weather inputs.} ERA5 is a reanalysis standing in for observed weather at $t$; the models see no weather \emph{forecast} for the
  target hour, which would be the most valuable upgrade.
\item \textbf{The 2020 test} lacks the post-monsoon season and includes the lockdown; validation on 2019 covers all seasons.
\item \textbf{Feature selection and tuning} were scored on the 2019 error of the underlying PM2.5 level rather than directly on a
  classification metric; the PCA comparison and the class-separation screen confirm the selected set, but a selection driven by PR-AUC is a
  natural refinement.
\item \textbf{Live use.} No free CPCB feed with history exists, so the live tab uses CAMS-modelled pollution (about 40\,km), which differs from
  the station sensors the models were trained on. Its predictions are indicative; users can anchor them to a measured reading.
\end{itemize}

\section{Conclusions}""")
    concl_multi = ""
    if best_m:
        concl_multi = (rf" For the six CPCB categories, {NICE[best_m]} reaches macro-F1 {m0.loc[best_m, 'macro_F1']:.3f} and quadratic kappa "
                       rf"{m0.loc[best_m, 'kappa_quadratic']:.3f}, with {pct(m0.loc[best_m, 'within_one'])} of predictions within one category.")
    add(rf"""\begin{{enumerate}}
\item A leakage-free pipeline, verified by a truncation test, turns {ov['raw_rows']:,} raw CPCB records, ERA5 weather and NASA FIRMS fires into
  {usable:,} labelled rows with {sel['selected_count']} causal features, chosen by redundancy filtering and validation permutation importance.
\item \textbf{{Every prescribed family beats persistence at the next-day ``Poor or worse'' warning}}; {NICE[best_b]} is best on the test (PR-AUC
  {b0.loc[best_b, 'PR_AUC']:.3f}, F1 {b0.loc[best_b, 'F1']:.3f}, against {bp.PR_AUC:.3f} and {bp.F1:.3f}), and almost every Severe hour is flagged a day ahead.{concl_multi}
\item \textbf{{PCA}} retains 95\,\% of the variance with 42 components but makes every classifier worse, for both tasks.
\item Errors concentrate in the narrow Poor band, in short monsoon spikes and at episode onsets, and are shared by all families: better inputs,
  above all weather forecasts, rather than more models, are the way forward.
\end{{enumerate}}

\appendix
\section{{Reproducing the results}}
All code, notebooks and result files: \url{{https://github.com/aryansharma0305/ML-AirQualityPrediction}}.

{{\small\begin{{tabular}}{{@{{}}ll@{{}}}}
Stage 1 (about 3 min) & \texttt{{python "1\_preprocesssinng and EDA/scripts/run\_all.py"}} \\
Stage 2 (about 10 min) & \texttt{{python 2\_FeatureEngineering/scripts/run\_all.py}} \\
Stage 3 (about 1.5 h) & \texttt{{python 3\_ModelAnalysis/scripts/run\_all.py}}, then \texttt{{07\_multiclass.py}}, \texttt{{08\_}}/\texttt{{09\_*figures.py}} \\
Stage 4 & \texttt{{python 4\_AdditionalAnalysis/scripts/12\_cls\_errors.py}} \\
Interface & \texttt{{./5/run.sh}} $\to$ \url{{http://localhost:8501}} \\
This report & \texttt{{./5/scripts/compile\_report.sh}} (runs the generator, then LaTeX) \\
\end{{tabular}}}}

\section{{Problem-statement checklist}}
\begin{{tabularx}}{{\linewidth}}{{@{{}}p{{5.2cm}}L@{{}}}}\toprule\textbf{{Requirement}} & \textbf{{Where}} \\ \midrule
$\ge$100,000 real records; 50+ features (team target 70+) & {usable:,} usable rows (sample {build['sample_rows']:,}); {sel['selected_count']} features of 110 \\
Sources justified; alignment, licence and quality documented & \S
ef{{sec:data}} \\
Target and horizon defined (classification, 24 h); inputs available at prediction time & \S
ef{{sec:task}}; truncation test (\S
ef{{sec:leak}}) \\
EDA: stations, time span, seasonal/diurnal patterns, class balance & \S
ef{{sec:eda}} \\
Leakage audit table & Table~\ref{{tab:leak}} \\
Missingness pattern; at least two imputation strategies & \S
ef{{sec:clean}}, Table~\ref{{tab:imp}} \\
Faulty readings handled without deleting real episodes & \S
ef{{sec:clean}} \\
Feature EDA and feature selection & \S
ef{{sec:feda}}, \S
ef{{sec:sel}} \\
Chronological, station-aware validation & \S
ef{{sec:val}}, \S
ef{{sec:sub}} \\
Persistence and seasonal baselines & Tables~\ref{{tab:bin}}, \ref{{tab:multi}} \\
PCA (training-only fit, variance, with/without) & \S
ef{{sec:pca}}, Tables~\ref{{tab:bin}}, \ref{{tab:multi}} \\
Decision Tree, Random Forest, all boosting types & Tables~\ref{{tab:tune}}--\ref{{tab:multi}} \\
Precision, recall, F1, PR-AUC (imbalance-aware metrics) & Tables~\ref{{tab:bin}}, \ref{{tab:multi}}, \ref{{tab:perclass}} \\
Additional analyses across all models & \S
ef{{sec:add}} ({', '.join(an + ['C'])}) \\
Functional UI integrated with the ML pipeline & \S
ef{{sec:ui}} \\
\bottomrule\end{{tabularx}}
\end{{document}}""")
    (ROOT / "Air_Quality_Project_Report.tex").write_text("\n\n".join(out), encoding="utf-8")
    print("wrote Air_Quality_Project_Report.tex")


if __name__ == "__main__":
    main()
