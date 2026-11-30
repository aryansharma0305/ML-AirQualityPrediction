"""Short presentation report (~15 pages): methodology with the reasoning behind each design choice, ablation study,
visualisations and the final results. Reads the same stage result files as the full report (build_latex_report.py),
which it does not touch.
Usage (repository root):  python 5/scripts/build_presentation_report.py   then compile Air_Quality_Presentation_Report.tex
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
S1, S2, S3, S4 = (ROOT / "1_preprocesssinng and EDA" / "results", ROOT / "2_FeatureEngineering" / "results",
                  ROOT / "3_ModelAnalysis" / "results", ROOT / "4_AdditionalAnalysis" / "results")
F1, F2, F3, F4C = S1 / "figures", S2 / "figures", S3 / "figures", S4 / "figures" / "classification"
S4C = S4 / "classification"
FIGS = ROOT / "5" / "support" / "report_figs"
ORDER = ["DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
NICE = {"DecisionTree": "Decision Tree", "RandomForest": "Random Forest", "AdaBoost": "AdaBoost", "GradientBoosting": "Gradient Boosting",
        "XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost", "Persistence": "Persistence"}
TEAM = [("Vedant", "BT2024268"), ("Aryan", "BT2024212"), ("Shreyas", "IMT2024045"), ("Heer", "IMT2024031")]
REPO = "https://github.com/aryansharma0305/ML-AirQualityPrediction"
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
out = []
add = out.append


def esc(v):
    s = str(v)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_")]:
        s = s.replace(a, b)
    return s


def fig(src: Path, name: str, caption: str, width=".9"):
    if not src.exists():
        print(f"  (figure missing, skipped: {src})")
        return
    if src.resolve() != (FIGS / name).resolve():
        shutil.copy(src, FIGS / name)
    add(rf"""\begin{{figure}}[H]\centering
\includegraphics[width={width}\linewidth]{{5/support/report_figs/{name}}}
\caption{{{caption}}}\label{{fig:{name.split('.')[0]}}}
\end{{figure}}""")


def table(df, cols, caption, fmt, label):
    lines = [r"\begin{table}[H]\centering\small", rf"\caption{{{caption}}}\label{{tab:{label}}}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(rf"\textbf{{{esc(c)}}}" for c in df.columns) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join("--" if isinstance(r[c], float) and pd.isna(r[c]) else (fmt[c].format(r[c]) if c in fmt else esc(r[c]))
                                for c in df.columns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    add("\n".join(lines))


def why(text):
    """A highlighted 'why this choice' box."""
    add(r"\begin{whybox}" + text + r"\end{whybox}")


def ablation_figure(a: pd.DataFrame) -> Path:
    pv = a.pivot_table(index="variant", columns="model", values="val_PR_AUC_change").reindex(columns=ORDER)
    rows = [v for v in ["- Pollutant history", "- Meteorology", "- Calendar", "- Fires", "- Neighbour stations", "- Missingness", "- Station location",
                        "top 40 only", "all 110 candidates", "PCA (42 components)", "+ target-hour weather"] if v in pv.index]
    pv = pv.loc[rows]
    lim = float(np.nanmax(np.abs(pv.to_numpy())))
    fig_, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1.4))
    im = ax.imshow(pv.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(ORDER)), [NICE[m] for m in ORDER], rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(rows)), rows, fontsize=9)
    for i in range(len(rows)):
        for j in range(len(ORDER)):
            v = pv.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.6 * lim else "#222")
    ax.set_title("Change in 2019 validation PR-AUC vs the full 80-feature classifier (red = worse)", fontsize=10.5, loc="left")
    fig_.colorbar(im, ax=ax, fraction=0.025)
    fig_.tight_layout()
    p = FIGS / "pres_ablation.png"
    fig_.savefig(p, dpi=170)
    plt.close(fig_)
    return p


def pca_figure(binr, mc) -> Path:
    t = binr[binr.split == "test"]
    b = t[t.model.isin(ORDER)].pivot_table(index="model", columns="PCA", values="PR_AUC").reindex(ORDER)
    m = mc[(mc.split == "test") & (mc.subset == "all") & mc.model.isin(ORDER)].pivot_table(index="model", columns="pca", values="macro_F1").reindex(ORDER)
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    y = np.arange(len(ORDER))
    for ax, (d, a0, a1, title) in zip(axes, [(b, "without PCA", "with PCA", "'Poor or worse': test PR-AUC"),
                                             (m, False, True, "Six-class category: test macro-F1")]):
        ax.barh(y - 0.2, d[a0], height=0.38, color="#257de0", label="80 selected features")
        ax.barh(y + 0.2, d[a1], height=0.38, color="#f47230", label="42 PCA components")
        lo = float(np.nanmin(d.to_numpy()))
        ax.set_xlim(lo - 0.03, float(np.nanmax(d.to_numpy())) + 0.015)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y, [NICE[x] for x in ORDER])
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, loc="lower right")
    fig_.tight_layout()
    p = FIGS / "pres_pca_ablation.png"
    fig_.savefig(p, dpi=170)
    plt.close(fig_)
    return p


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    ov, eda = J(S1 / "dataset_overview.json"), J(S1 / "eda_facts.json")
    build, sel, leak, pca = J(S2 / "build_manifest.json"), J(S2 / "selection_manifest.json"), J(S2 / "leakage_checks.json"), J(S3 / "pca_summary.json")
    binr = pd.read_csv(S3 / "cls_binary_summary.csv")
    mc = pd.read_csv(S3 / "multiclass_metrics.csv")
    cb = eda["class_balance"]
    bt = binr[binr.split == "test"]
    b0 = bt[bt.PCA == "without PCA"].set_index("model")
    bp = bt[bt.model == "Persistence"].iloc[0]
    m0 = mc[(mc.split == "test") & (mc.subset == "all") & ~mc.pca].set_index("model")
    best_b = b0.loc[ORDER].PR_AUC.idxmax()
    best_m = m0.loc[ORDER].macro_F1.idxmax()

    # ------------------------------------------------------------------ preamble + title
    add(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=20mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,microtype,graphicx,booktabs,array,tabularx,xcolor,fancyhdr,enumitem,caption,float,amsmath,textcomp,tcolorbox}
\usepackage[hidelinks]{hyperref}
\definecolor{navy}{HTML}{153C59}\definecolor{whybg}{HTML}{EEF5FE}\definecolor{whyfr}{HTML}{257DE0}
\newtcolorbox{whybox}{colback=whybg,colframe=whyfr,boxrule=0pt,leftrule=2.5pt,arc=0pt,left=6pt,right=6pt,top=3pt,bottom=3pt,fontupper=\small,before upper={\textbf{Why:}\ }}
\captionsetup{font=small,labelfont=bf}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small Predicting Air Quality --- Team RSI}\fancyhead[R]{\small Topic 6}\fancyfoot[C]{\thepage}
\setlength{\headheight}{14pt}\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\setlist{nosep,leftmargin=*}\renewcommand{\arraystretch}{1.15}
\begin{document}
\begin{titlepage}
\vspace*{18mm}
{\Huge\bfseries\color{navy} Predicting Air Quality\par}
\vspace{4mm}{\Large Classifying tomorrow's air quality at CPCB monitoring stations\par}
\vspace{3mm}{\large ``Poor or worse'' early warnings and the CPCB category, 24 hours ahead\par}
\vspace{14mm}
{\Large\bfseries Team RSI\par}\vspace{4mm}
\begin{tabular}{ll}\toprule\textbf{Name} & \textbf{Roll number} \\\midrule""")
    for n, r in TEAM:
        add(rf"{n} & {r} \\")
    add(rf"""\bottomrule\end{{tabular}}
\vspace{{14mm}}

\begin{{tabularx}}{{\linewidth}}{{@{{}}lX@{{}}}}
\textbf{{Course}} & Machine Learning project, Topic 6 (\emph{{Predicting Air Quality}}) \\
\textbf{{Code}} & \url{{{REPO}}} \\
\end{{tabularx}}
\vfill
{{\small A full technical report with every table and figure accompanies this summary (\texttt{{Air\_Quality\_Project\_Report.pdf}}).}}
\end{{titlepage}}
\tableofcontents
\clearpage""")

    # ------------------------------------------------------------------ 1 problem
    add(rf"""\section{{Problem and approach at a glance}}
A pollution control board needs to know \emph{{tomorrow's}} air quality today, in the terms it acts on. We frame the task as
\textbf{{classification}} (option 2 of the problem statement): for a CPCB station and an issue hour $t$, predict for the hour $t+24$\,h
\begin{{enumerate}}
\item \textbf{{the early warning}}: will PM2.5 exceed 90\,\textmu g/m$^3$ (CPCB ``Poor'' or worse)?
\item \textbf{{the CPCB category}}: Good, Satisfactory, Moderate, Poor, Very Poor or Severe.
\end{{enumerate}}""")
    why(r"""a warning is a yes/no decision and the public reads categories, not concentrations. Classification optimises exactly what
the board acts on, and the class metrics (recall of unhealthy hours, false alarms) map directly to its costs. A 24-hour horizon gives a full
day to act and makes ``tomorrow = today'' (persistence) a well-defined baseline.""")
    add(r"""\textbf{Pipeline.} Raw CPCB data $\rightarrow$ causal cleaning and gap filling $\rightarrow$ 110 candidate features from four sources
$\rightarrow$ leakage audit and selection of 80 $\rightarrow$ seven model families, each with and without PCA $\rightarrow$ ablation, error
analysis and explanations $\rightarrow$ an interactive dashboard with live data.""")

    # ------------------------------------------------------------------ 2 methodology
    add(r"""\section{Methodology}
\subsection{Data sources}
\begin{itemize}
\item \textbf{CPCB} station-hour pollutants, 2015--2020 (Kaggle compilation of the official network): the target and pollution history.
\item \textbf{ERA5} reanalysis weather (wind, boundary-layer height, humidity, rain, temperature), nearest grid cell to each station.
\item \textbf{NASA FIRMS} satellite fire detections (crop-residue burning), counted within 100 and 300\,km.
\item \textbf{Calendar}: holidays and the Diwali window.
\end{itemize}""")
    why(r"""PM2.5 is driven by emissions (captured by pollution history and fires) and by how the atmosphere disperses them (wind, mixing height,
rain). Raw monitoring data alone cannot see the weather or the fires, and festivals cause predictable spikes. These sources are public,
cover every station for all six years, and are aligned by nearest grid cell and great-circle distance.""")
    fig(F1 / "station_map.png", "station_map.png", "The monitoring network: stations and cities used.", ".5")

    add(r"""\subsection{Cleaning and missing data}
\begin{itemize}
\item Six fault rules (negative values, placeholder zeros, unit faults, stuck sensors, isolated spikes, saturation), each using only data
  available at the time. Genuine extreme episodes are kept.
\item Gaps are filled by a chain: short forward fill, then same-city stations or the station's recent daily profile, then the training median.
  Missing-value indicators are kept as features.
\end{itemize}""")
    why(r"""a rule that looks at the next hour would leak the future into the inputs, so every rule is causal. Extremes are exactly the hours the
warning must catch, so they are never clipped. The fill chain was chosen by hiding 3,000 real-length gaps per pollutant and comparing five
strategies; it beat all of them. Missingness is informative (sensors fail during extreme episodes), so it is flagged rather than hidden.""")

    add(r"""\subsection{Features and leakage control}
110 candidates in seven families: pollution history (lags, rolling statistics, trends), neighbouring stations, weather at or before $t$, fires,
calendar of the target hour, missingness, and location. \texttt{AQI} and \texttt{AQI\_Bucket} are dropped.""")
    why(r"""AQI is computed from the same-hour pollutants, so it would hand the classifier the answer. Station IDs are excluded because they
cannot generalise to new stations. A truncation test re-runs the whole pipeline on data cut at a date and finds zero changed values, while
deliberately leaky control columns are caught: leakage is verified, not assumed.""")

    add(rf"""\subsection{{Feature selection}}
From 110 candidates to \textbf{{{sel['selected_count']}}}, in four steps fitted on 2015--18 and scored on 2019 (the test year is never used):
\begin{{enumerate}}
\item keep 15 protected physical drivers (wind, mixing height, humidity, rain, fires, current PM2.5, \dots);
\item drop near-duplicates (Spearman $|\rho|\ge 0.98$);
\item rank the rest by permutation importance on the validation year;
\item keep the smallest set ($\ge$70) within 0.5\,\% of the best validation score.
\end{{enumerate}}""")
    why(r"""protected drivers keep the model explainable in physical terms; removing duplicates stops correlated features from splitting
credit; permutation importance on unseen data measures what the model actually uses (impurity importance is biased); and the flat
validation curve between 70 and 100 features shows the choice is not sensitive to the exact cut-off. PCA and the ablation (\S3) re-check this choice.""")
    fig(F2 / "feature_class_separation.png", "feature_class_separation.png", "How well each feature separates `Poor or worse' hours on its own (training rows).", ".72")

    add(r"""\subsection{Validation design and baselines}
\begin{itemize}
\item \textbf{Chronological split by target time}: train 2015--18, validate 2019, test January--June 2020, used once.
\item Results also reported for \textbf{new stations} (no training history) and for the 2020 lockdown.
\item Baselines: \textbf{persistence} (tomorrow's class = today's) and a seasonal median.
\end{itemize}""")
    why(r"""random row splits leak the future and leak across stations in the same city (they correlate strongly). Tuning, thresholds and
feature selection all use 2019, so the 2020 score is an honest estimate. Persistence is the bar a useful model must clear: air quality has a
long memory.""")

    add(rf"""\subsection{{Models, PCA and metrics}}
All seven prescribed families --- Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM and CatBoost --- are trained as
direct classifiers on identical rows and features, each \textbf{{with and without PCA}} (PCA keeps 95\,\% of the variance with
{pca['n_components_used']} components, fitted on training rows only). The alert threshold is chosen on 2019 to maximise F1.""")
    why(r"""tree ensembles handle mixed scales, missing indicators and non-linear interactions (wind $\times$ mixing height) without manual
transformations. The classes are imbalanced (unhealthy hours are a minority), so we report precision, recall, F1 and PR-AUC for the warning and
macro-F1 and quadratic-weighted kappa for the ordered categories, never accuracy alone. A threshold below 0.5 is chosen because missing an
unhealthy hour costs more than a false alarm.""")
    fig(F3 / "cls_threshold.png", "cls_threshold.png", "Choosing the alert threshold on 2019: precision, recall and F1 against the threshold.", ".7")

    # ------------------------------------------------------------------ 3 ablation
    add(r"""\section{Ablation study}
We switch parts of the design off one at a time and measure what is lost, for all seven families.
\subsection{Does PCA help?}""")
    fig(pca_figure(binr, mc), "pres_pca_ablation.png", "Test scores with the 80 selected features (blue) and with 42 PCA components (orange).", "1.0")
    add(r"""PCA lowers both the warning and the category scores for \textbf{every} family. Trees split on single features; rotating the inputs
spreads the dominant signal (current PM2.5) over many components, and the discarded 5\,\% of variance still carries useful information. The
selected raw features are therefore the better representation.""")
    ab = S4C / "ablation_cls.csv"
    add(r"""\subsection{Which feature families matter?}""")
    if ab.exists():
        a = pd.read_csv(ab)
        fig(ablation_figure(a), "pres_ablation.png", "Feature-family ablation: each row removes a family (or changes the feature set) and refits every classifier.", "1.0")
        pv = a.pivot_table(index="variant", columns="model", values="val_PR_AUC_change")
        worst = pv.mean(axis=1).drop([v for v in ["+ target-hour weather"] if v in pv.index]).idxmin()
        add(rf"""\begin{{itemize}}
\item Removing \textbf{{{esc(worst)[2:] if worst.startswith('- ') else esc(worst)}}} hurts the most, for every family.
\item The other families each matter less on their own because their information overlaps with the pollution history.
\item Using all 110 candidates or only the top 40 changes little: the selection is near the sweet spot.
\item A perfect weather forecast for the target hour (an upper bound, not a legitimate input) shows how much better weather inputs could add.
\end{{itemize}}""")
    else:
        add(r"""\emph{The feature-family ablation (refitting all seven classifiers without each family) is still running; the joint-shuffle importance
below gives the same ranking without refitting.}""")
        fig(F4C / "cls_importance_families.png", "cls_importance_families.png", "Drop in validation PR-AUC when each feature family is shuffled as a block.", ".85")

    # ------------------------------------------------------------------ 4 visualisations
    add(r"""\section{Visualisations}
\subsection{What the data shows}""")
    fig(F1 / "seasonal_city_heatmap.png", "seasonal_city_heatmap.png", "Median PM2.5 by city and month: a strong winter peak in the north.", ".8")
    fig(F1 / "diurnal_by_season.png", "diurnal_by_season.png", "Median PM2.5 by hour of day and season.", ".68")
    fig(F1 / "acf_pm25.png", "acf_pm25.png", "Autocorrelation of PM2.5: a long memory with daily peaks, which justifies lag features and makes persistence a strong baseline.", ".7")
    fig(F1 / "class_balance.png", "class_balance.png", "Share of `Poor or worse' hours by split and season: a minority class, and rarer in the 2020 test.", ".85")
    add(r"""Pollution is seasonal (winter inversions, crop burning, Diwali), follows a daily cycle, and has a long memory --- which is why
pollution history, weather and calendar features were built, and why the test year's lower share of unhealthy hours calls for
imbalance-aware metrics.""")
    add(r"""\subsection{How the classifiers behave}""")
    fig(F3 / "cls_pr_roc.png", "cls_pr_roc.png", "Precision--recall and ROC curves of the warning classifiers on the 2020 test.", "1.0")
    fig(F3 / "cls_alert_by_band.png", "cls_alert_by_band.png", "Share of hours alerted by the true category: false alarms (left) and hits (right).", ".9")
    fig(F3 / "multi_confusion.png", "multi_confusion.png", "Six-class confusion matrices: mistakes are almost always to a neighbouring category.", "1.0")
    fig(F4C / "cls_episode_delhi_nov2019.png", "cls_episode_delhi_nov2019.png", "Replay of the November 2019 Delhi episode: P(Poor or worse) against the hours that were actually unhealthy.", "1.0")
    fig(F4C / "cls_partial_dependence.png", "cls_partial_dependence.png", "Partial dependence of P(Poor or worse) on physical drivers: wind, mixing height and rain lower the risk; fires and current PM2.5 raise it.", "1.0")
    add(r"""\subsection{The interface}
A Streamlit dashboard serves the trained classifiers: the predicted category and its probabilities, P(Poor or worse) and the alert, all models
side by side, explanations, what-if scenarios, a station map, and live predictions from public APIs.""")
    fig(FIGS / "ui_prediction.png", "ui_prediction.png", "Dashboard: the predicted category for one held-out hour, its probabilities and the early warning.", ".85")

    # ------------------------------------------------------------------ 5 results
    rb = pd.DataFrame([{"Model": NICE[m], "PR-AUC": b0.loc[m, "PR_AUC"], "F1": b0.loc[m, "F1"], "Recall": b0.loc[m, "recall"]} for m in ORDER] +
                      [{"Model": "Persistence", "PR-AUC": bp.PR_AUC, "F1": bp.F1, "Recall": bp.recall}]).sort_values("PR-AUC", ascending=False)
    rm = pd.DataFrame([{"Model": NICE[m], "Macro-F1": m0.loc[m, "macro_F1"], "Kappa": m0.loc[m, "kappa_quadratic"], "Within one": m0.loc[m, "within_one"]}
                       for m in [*ORDER, "Persistence"]]).sort_values("Macro-F1", ascending=False)
    add(r"""\section{Final results}
All numbers are on the untouched January--June 2020 test, without PCA.""")
    table(rb, "lrrr", "Early warning (``Poor or worse''). Threshold chosen on 2019.", {c: "{:.3f}" for c in ["PR-AUC", "F1", "Recall"]}, "res_bin")
    table(rm, "lrrr", "CPCB category (six classes). Kappa = quadratic-weighted; within one = share of predictions at most one category away (0--1).",
          {"Macro-F1": "{:.3f}", "Kappa": "{:.3f}", "Within one": "{:.2f}"}, "res_multi")
    add(rf"""\begin{{itemize}}
\item \textbf{{Every family beats persistence at the early warning}}; {NICE[best_b]} is best. Nearly all Severe hours are flagged a day ahead.
\item \textbf{{For the six categories}}, {NICE[best_m]} is best, and most predictions are within one category of the truth. The narrow Poor band
  (90--120) is the hardest class, which is why the warning uses its own binary classifier.
\item \textbf{{PCA hurts every model}}; the boosted ensembles and the Random Forest are within a whisker of each other, the single tree is last.
\end{{itemize}}""")

    add(rf"""\section{{Conclusions}}
\begin{{itemize}}
\item A leakage-free pipeline turns raw CPCB, weather and fire data into a next-day early warning that beats persistence for every model family.
\item Pollution history and weather carry the signal; the explanations follow atmospheric physics.
\item Remaining errors --- short monsoon spikes, episode onsets, hours near a category boundary --- are shared by all models: better inputs,
  above all weather \emph{{forecasts}}, are the way forward rather than more complex models.
\end{{itemize}}
\vspace{{4mm}}\textbf{{Code and full report:}} \url{{{REPO}}}
\end{{document}}""")
    (ROOT / "Air_Quality_Presentation_Report.tex").write_text("\n\n".join(out), encoding="utf-8")
    print("wrote Air_Quality_Presentation_Report.tex")


if __name__ == "__main__":
    main()
