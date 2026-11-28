"""Generate the root LaTeX report from verified project artifacts (no model retraining)."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
S3=ROOT/'3_ModelAnalysis/results'
metrics=pd.read_csv(S3/'benchmark_metrics.csv')
test=metrics[metrics.split.eq('test')].sort_values('MAE')
base=float(test.loc[test.model.eq('Persistence'),'MAE'].iloc[0])
tuning=pd.read_csv(S3/'tuning_results.csv')
pca=json.loads((S3/'pca_summary.json').read_text())
selected=json.loads((ROOT/'2_FeatureEngineering/results/selection_manifest.json').read_text())['selected_features']
verified=json.loads((ROOT/'5/artifacts/verification.json').read_text())
parts=[]

def esc(value):
    text=str(value)
    return ''.join({'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,c) for c in text)
def add(text): parts.append(text)
def figure(file,caption,width='.95'):
    add(r'\begin{figure}[htbp]\centering'+'\n'+r'\includegraphics[width='+width+r'\textwidth]{'+file+'}\n'+r'\caption{'+caption+r'}\end{figure}')
def table(headers,rows,layout):
    add(r'\begin{longtable}{'+layout+'}\n'+r'\toprule '+ ' & '.join(headers)+r' \\ \midrule\endhead'+'\n')
    for row in rows: add(' & '.join(row)+r' \\'+'\n')
    add(r'\bottomrule\end{longtable}')

add(r'''\documentclass[11pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,microtype,graphicx,booktabs,longtable,array,tabularx,xcolor}
\usepackage{hyperref,fancyhdr,enumitem,placeins}
\definecolor{navy}{HTML}{153C59}
\hypersetup{colorlinks=true,linkcolor=navy,urlcolor=navy,pdftitle={Air Quality Prediction: Complete Project Report}}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small Air Quality Prediction}\fancyhead[R]{\small Project Report}\fancyfoot[C]{\thepage}
\setlength{\headheight}{14pt}\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}
\setlist{nosep,leftmargin=*}\renewcommand{\arraystretch}{1.18}
\setlength{\emergencystretch}{3em}
\begin{document}
\begin{titlepage}
\vspace*{22mm}
{\Huge\bfseries\color{navy} Air Quality Prediction\par}
\vspace{8mm}{\Large Complete Project Report\par}
\vspace{6mm}{\large Data review, preprocessing, feature selection, model comparison, additional analyses and prediction interface\par}
\vspace{15mm}\rule{\textwidth}{0.5pt}
\vspace{6mm}
\begin{tabular}{ll}
Target & Station-level PM2.5, 24 hours ahead \\
Data & India, 2015--2020; 250,004 sampled station-hour rows \\
Predictors & 106 original forecast features; 70 selected inputs \\
Models & Seven tree and boosting families; PCA on and off \\
Interface & Local Streamlit application in folder 5 \\
Report date & 28 November 2026
\end{tabular}
\vfill
\textbf{How to read this report.} The results describe a retrospective research experiment. The interface runs a real exported model. Source-time availability issues remain, so neither the results nor the interface establish an operational air-quality warning service.
\end{titlepage}
\tableofcontents\clearpage
\section{Executive summary}
The project combines CPCB pollutant measurements, ERA5 weather, NASA FIRMS fire detections, station metadata and calendar information to predict PM2.5 at a monitoring station 24 hours after the issue time. The stored hourly sample contains 250,004 rows from 107 stations in 26 cities. It meets the question paper's minimum scale of 100,000 records and more than 50 model features.

The pipeline preserves 106 original forecast features before selection. It uses an existing forward-fill and seasonal-profile imputation variant, adds categorical encodings, scales continuous values on the training period, flags outliers, and selects 70 encoded features. Seven regression models are compared with and without PCA on identical chronological splits. Poor-air alerts are derived from predicted PM2.5 exceeding 90 micrograms per cubic metre; this is a project threshold, not official multi-pollutant AQI.
''')
best=test.iloc[0]
add(f"The lowest observed 2020 test MAE is {best.MAE:.2f} $\\mu$g/m$^3$, achieved by XGBoost without PCA. Persistence has MAE {base:.2f}; the absolute reduction is {base-best.MAE:.2f} and the relative reduction is {100*(base-best.MAE)/base:.2f}\\%. This describes a measured test comparison, not a validated deployment choice.\n")
add(r'''PCA retains 32 components and 95.12\% of training feature variance, but increases MAE for every tested model family. Additional analyses compare the PCA branches, visualize predictions and episodes, and locate errors by time, location and pollution level.

The Streamlit UI supports historical station/date predictions, new prepared feature snapshots and a weather-forecast lookup. The exported model reproduces the saved test predictions. Weather forecasts are shown separately because the trained model's weather inputs refer to the issue time, not the target time.

The most important remaining work is to rebuild causal source features, nest feature selection inside validation, expand tuning and validate on a fresh test period. Archived ERA5 availability, future-dependent sensor QC and within-training profile filling prevent a strict real-time forecasting claim.
\section{Problem definition and acceptance criteria}
The question paper asks an analytics team to forecast pollution early enough to support warnings and interventions. This implementation defines one row as a station at issue hour $t$ in Indian Standard Time (IST). The regression target is measured PM2.5 at $t+24$ hours. The derived binary target is whether that concentration exceeds 90 $\mu$g/m$^3$.

All predictors should be available by $t$. Pollutant readings at $t$ are valid in principle because they precede the target by 24 hours. Labels, official AQI buckets, target-hour observed weather and other target-derived fields must not be predictors. Rolling features should use only observations available by the issue time.

The PDF requires genuine large-scale data, source alignment documentation, chronological evaluation, missingness and sensor-fault analysis, PCA comparison, tree and boosting benchmarks, sensible baselines, three additional analyses and an integrated UI. This report assesses the delivered implementation rather than assuming those requirements are satisfied merely because outputs exist.
\section{Data sources, alignment and dataset construction}
''')
table(['Source','Content and purpose','Observed size'],[
['CPCB station-hour','Pollution measurements and target history','2,589,083 rows; 110 raw stations'],
['ERA5 via Open-Meteo','Meteorology and dispersion context','39 weather-grid files'],
['NASA FIRMS VIIRS','Nearby fires, power and upwind exposure','3,449,698 raw detections'],
['Calendar and locations','Festivals, time cycles, coordinates, city/state','Metadata joined to station/hour'],
],r'p{.20\textwidth}p{.45\textwidth}p{.27\textwidth}')
add(r'''The original source scripts create a complete hourly grid for each station. CPCB hours are treated as IST. ERA5 UTC times are aligned to the latest weather hour preceding an IST issue hour; a six-hour shift identifies the CPCB hour served. Stations use a nearest 0.25-degree weather cell. FIRMS detections are converted from UTC to IST, rounded up to the next full hour, spatially counted within 100 and 300 km, and aggregated over trailing 24- and 72-hour windows. Wind direction weights the upwind-fire feature.

The original builder excludes station warm-up rows, rows without a measured PM2.5 target at $t+24$, and target times after June 2020. It samples within station, year and month to retain geographic and seasonal coverage. The three \texttt{none}, \texttt{profile} and \texttt{ffill} tables have identical row keys and targets; they are imputation variants of one merged dataset, not three independent sources.

The review found 250,004 rows, 122 total columns and 106 forecast features. Identifiers, targets and six \texttt{abl\_tgt\_*} weather-ablation columns account for the other fields. No duplicate station-hours, target-offset errors or binary-label inconsistencies were found. The ablation-only future-weather columns are excluded from the model matrices.
\section{Preprocessing decisions and their reasons}
\subsection{Sensor faults and missing values}
The original QC code replaces suspect readings with missing values. It checks negative concentrations, zero placeholders, two station/pollutant faults, long constant runs, isolated spikes and instrument saturation without a preceding build-up. Xylene was already excluded from the forecast feature set because of extensive missingness.

The main existing imputation variant carries the last observation forward for at most six hours, then falls back to training-period medians by station, month and hour, with broader geographic fallback. This preserves short-term persistence while filling long outages. Profile-only and unfilled variants support comparison. The original masked-gap experiment favors forward fill plus profile among the two causal candidates tested, but observed-run masks do not fully represent real sensor outages. Targets are never imputed.

Sensor and missingness flags are preserved. Importantly, the new stage-1 code audits and uses the existing imputed table; it does not rebuild the original raw source join or eliminate its timing problems. QC rule R5 consults the next hour. The profile used for an early training row can include later training years. Those issues remain documented rather than silently treated as fixed.
\subsection{Scaling, categories, outliers and imbalance}
All 106 source forecast columns are retained in a separate unscaled table. Standard scaling of continuous predictors is fitted only on the 2015--2018 training rows. One-hot station, city, state, season and COVID phase columns supplement the original codes; arbitrary integer codes are excluded from feature selection. However, the one-hot vocabulary was created from all splits, and a final pipeline should learn it on training data only with explicit unknown-category handling.

Train-only 0.1\% and 99.9\% quantiles define unusual-input flags. Values are not automatically winsorized or deleted: genuine severe pollution is precisely what the application should detect. The output includes outlier-count and any-outlier indicators.

The Poor-target share falls from 33.04\% in training to 26.51\% in validation and 17.39\% in test. The stage records a positive class weight, but regression training does not consume that weight. The implemented benchmark is regression with derived alerts, not a separately tuned balanced classifier. Evaluation distributions remain unchanged.
''')
figure('1_preprocesssinng and EDA/results/missingness.png','Unfilled pollutant missingness by year; percentages vary by pollutant and period.')
figure('1_preprocesssinng and EDA/results/seasonality.png','Median PM2.5 by month over the available sample. This is descriptive and mixes stations and years.')
add(r'''\FloatBarrier
\section{Feature selection and PCA}
The stage-2 screen ranks 212 eligible encoded predictors after removing constants and excluding labels, identifiers and arbitrary categorical codes. Three signals are combined by equal percentile rank: absolute Spearman correlation, mutual information and Extra Trees importance. Ranking uses 20,000 training rows; mutual information uses a 10,000-row subset.

The top 70 retain pollutant persistence, rolling variability, weather, fires, location, calendar and missingness signals. Seventy exceeds the PDF requirement, but is a working cutoff rather than a demonstrated optimum. Some entries are one-hot columns, so 70 predictors do not mean 70 independent physical measurements. Correlated lags may dominate; ranking scores do not establish unique or causal contributions. The mutual-information implementation treats the matrix as continuous; discrete one-hot columns should be marked explicitly in a refined analysis.

PCA is compared with the selected-feature representation. Scaling and PCA are fitted inside each tuning fold, and a separate full-training fit reports explained variance. Thirty-two components retain 95.12\% of variance. The upstream feature screen was fitted on all 2015--2018 data before the inner folds, so inner-CV results can be optimistic. A final nested pipeline must repeat all learned preprocessing and selection inside each fold.
\section{Chronological splits and tuning}
''')
table(['Split','Target period','Rows','Purpose'],[
['Training','2015--2018','109,889','Model fitting and feature screen'],
['Validation','2019','88,537','Independent comparison'],
['Test','January--June 2020','51,578','Retrospective final comparison'],
],r'lp{.25\textwidth}rp{.35\textwidth}')
add(r'''All families share the same target, rows and feature list. Persistence predicts the current unscaled PM2.5 at $t+24$. The seasonal median uses training station/month/hour medians, then city and global fallback. During verification a standardized-input persistence calculation was identified and corrected; the reported baseline uses physical units.

RandomizedSearchCV evaluates two sampled parameter settings for every model and PCA branch. Seven families and two branches produce 14 searches and 56 fold fits, excluding refits. The tuning sample contains 8,000 evenly spaced training rows. Two rolling folds evaluate 2017 and 2018, with training labels ending at least 24 clock hours before the validation target boundary. This is a clock-hour embargo, not a 24-row gap across a multistation table.

The objective is negative MAE, with seed 42 and two parallel workers. Selected settings refit on all 109,889 training rows. PCA and non-PCA branches are tuned separately. Tree/iteration counts are fixed: Random Forest 40, AdaBoost 40, Gradient Boosting 60, and XGBoost/LightGBM/CatBoost 80. Two settings per branch constitute a small first pass, not exhaustive optimization. Only winning settings are retained; there is no saved untuned control, so the improvement caused specifically by tuning cannot be quantified.
\subsection{Selected hyperparameters}
\small
''')
rows=[]
for row in tuning.itertuples():
    params=json.loads(row.best_params)
    description=', '.join(k.replace('model__','').replace('_',' ')+' = '+(f'{v:.5g}' if isinstance(v,float) else str(v)) for k,v in params.items())
    rows.append([esc(row.model),'Yes' if row.PCA=='with_PCA' else 'No',f'{row.best_cv_MAE:.2f}',esc(description)])
table(['Model','PCA','CV MAE','Selected settings'],rows,r'p{.18\textwidth}lp{.09\textwidth}p{.57\textwidth}')
add(r'''\normalsize
\section{Exact model results}
MAE describes average absolute concentration error; RMSE gives larger errors greater weight; $R^2$ summarizes explained variation in the evaluation data. Alert precision, recall and F1 use the fixed 90 threshold. The reported PR-AUC is average precision using continuous predicted PM2.5 as the ranking score, not a calibrated probability and not trapezoidal PR integration.

For each row, improvement over persistence is
\[100\times\frac{\mathrm{MAE}_{\mathrm{persistence}}-\mathrm{MAE}_{\mathrm{model}}}{\mathrm{MAE}_{\mathrm{persistence}}}.\]
A positive percentage means lower error. These are point estimates without confidence intervals. The model with the lowest observed test MAE is not automatically a valid deployment selection; a fresh untouched evaluation should follow validation-based model choice.
\small
''')
table(['Model','PCA','MAE','RMSE','$R^2$',r'Gain (\%)'],[
    [esc(row.model),'Yes' if row.PCA=='with_PCA' else ('No' if row.PCA=='without_PCA' else '--'),f'{row.MAE:.3f}',f'{row.RMSE:.3f}',f'{row.R2:.3f}',f'{100*(base-row.MAE)/base:.2f}'] for row in test.itertuples()
],r'l l r r r r')
add(r'\normalsize\subsection{Alerts and severe episodes}\small')
table(['Model','PCA','Precision','Recall','F1','AP',r'Top 5\% MAE'],[
    [esc(row.model),'Yes' if row.PCA=='with_PCA' else ('No' if row.PCA=='without_PCA' else '--'),f'{row.precision_poor:.3f}',f'{row.recall_poor:.3f}',f'{row.F1_poor:.3f}',f'{row.PR_AUC_poor:.3f}',f'{row.MAE_top5pct:.1f}'] for row in test.itertuples()
],r'l l r r r r r')
add(r'''\normalsize
The high-concentration tail is substantially harder than the average row. Lower overall MAE does not guarantee adequate recall of severe events. In addition, 2020 contains lower pollution and lockdown conditions; lower test error than 2019 validation error is not itself evidence of temporal robustness.
\section{Three additional analyses from the PDF}
\subsection{A: Feature analysis through PCA ablation}
The paired comparison evaluates all seven families with and without PCA using identical test rows. All tested families have higher MAE with PCA. Compressing high overall variance can obscure localized or rare-event signals. Since each branch is tuned separately, the contrast reflects the full representation-and-tuning branch; it does not isolate representation from hyperparameter choice. Individual feature-group removals were not run and are not claimed.
''')
figure('4_AdditionalAnalysis/support/figures/pca.png','PCA ablation across the seven model families. Lower MAE is better.')
add(r'''\FloatBarrier\subsection{B: Data and prediction visualization}
Prediction scatter plots use matched samples for all 14 branches. Month/hour curves compare aggregate predicted and observed concentrations. The test covers January--June 2020 only, so these test curves cannot demonstrate a full annual seasonal cycle. An extreme-episode window is selected from the highest actual test concentration and shown for every branch; it is not selected to flatter a particular model.
''')
figure('4_AdditionalAnalysis/support/figures/predictions.png','Actual versus predicted PM2.5 across all branches. The diagonal indicates a perfect prediction.','.93')
figure('4_AdditionalAnalysis/support/figures/episode.png','Shared severe episode. The data is sampled; connecting lines do not imply complete hourly observations.')
add(r'''\FloatBarrier\subsection{E: Error analysis}
Saved predictions are joined to station and time metadata with one-to-one key validation. Every branch is summarized by month, hour, city, station and actual pollution band. Both sample counts and signed bias are retained alongside MAE. Severe-band errors expose failures that the pooled average hides.

There are 14,731 test rows from 33 stations unseen during training, compared with 36,847 rows from 72 known stations. Known/unseen-station comparisons are available in stage 3. Their target distributions and city mixes differ, so a lower unseen-station MAE does not prove stronger generalization. New-city validation remains a separate experiment.
''')
figure('4_AdditionalAnalysis/support/figures/extremes.png','Error conditioned on actual pollution band for every model branch.')
add(r'''\FloatBarrier
\section{Integrated prediction interface}
The local Streamlit application is in folder \texttt{5}. It loads a serialized XGBoost Booster and the frozen 70-feature schema. The exported model uses the evaluated non-PCA settings and 2015--2018 training data. It is a real inference path, not a lookup of stored predictions.

\begin{enumerate}
\item \textbf{Historical replay.} Select a city, monitoring station and available 2020 issue date/hour. The app transforms the corresponding raw feature snapshot and predicts PM2.5 at $t+24$. It then displays the observed outcome and absolute error for comparison. The labels are never inputs to inference.
\item \textbf{New observation snapshot.} Upload one CSV row containing the required engineered measurements in raw units. The app validates the station, hour, finite values, missing fields, basic physical ranges and observation cutoff. It derives location encodings and known calendar cycles, applies the frozen scaler, and calls the model. A blank template and a clearly historical example are included.
\item \textbf{Forecast weather.} Request temperature, humidity, precipitation and wind at the station from Open-Meteo for today or the next six days. The response is time-aligned to IST and labeled with retrieval time. This requires Internet access; historical prediction works offline.
\end{enumerate}

\textbf{Why weather is separate.} The selected model requires pollutant history, fire context and issue-time weather. Time, place and a target-time weather forecast do not provide those 70 features. Injecting the latter would change the trained meaning of the inputs. The app therefore displays forecast weather as context and never uses it to silently synthesize missing pollution history. New automatic forecasts require a current observation feed and a causal feature-builder, which are not implemented here.

The horizon is fixed at 24 hours. The app supports existing stations, not arbitrary locations. It reports concentration and the project's 90 threshold, not official AQI or medical advice. A post-2020 upload is unvalidated extrapolation, and data validation cannot authenticate the truth of uploaded measurements.
\subsection{Inference verification}
''')
add(f"The export was checked against all {verified['test_rows_checked']:,} saved test predictions; the maximum numerical difference was {verified['max_prediction_difference']:.1f}. Raw-input transformation was separately checked against the stage-2 matrix on {verified['raw_transform_rows_checked']} sampled rows. Tests verify that supplied target values cannot affect inference, invalid inputs are rejected, weather responses are parsed correctly, and the UI can perform a historical prediction and switch modes.\n")
add(r'''\section{Validation against the question paper}
''')
table(['Requirement','Delivered evidence / remaining issue'],[
['Large, genuine dataset','250,004 sampled station-hour records; CPCB, ERA5 and FIRMS lineage; 106 retained and 70 selected predictors.'],
['Source alignment and leakage','Spatial/time joins documented. Delayed reanalysis, R5 next-hour QC and historical-profile look-ahead remain blocking for a strict forecast claim.'],
['Missingness and sensor faults','Three variants, masking comparison, station/month/year summaries and QC review. Real outage masking and zero/fault assumptions require further validation.'],
['Chronological evaluation','Fixed 2015--18 / 2019 / 2020 splits; rolling tuning with clock-hour embargo. Upstream selection and imputation must be nested within folds.'],
['PCA and models','Seven tree/boosting families, paired PCA evaluation, persistence and seasonal baselines. Confirm course-specific boosting list because the PDF does not enumerate it.'],
['Three additional activities','A: PCA ablation; B: prediction/data plots; E: error analysis, each across all model branches. Efficiency, perturbation robustness and SHAP are not claimed.'],
['Functional integrated UI','Streamlit station/date replay and snapshot inference use the exported model; weather context is separate. Automatic live sensor ingestion is not implemented.'],
['Presentation and viva','Report, explanatory executed notebooks, code, saved results and reproducible scripts are provided. Team members must understand the limitations and decisions.'],
],r'p{.28\textwidth}p{.65\textwidth}')
add(r'''\subsection{Priority corrections before an operational claim}
\begin{enumerate}
\item Replace delayed ERA5 inputs with observations or forecasts whose publication times are available at issue time; audit FIRMS delivery latency and policy announcement timing.
\item Make sensor QC causal and rebuild all affected pollutant histories. Use expanding historical imputation for training rows.
\item Put imputation, encoding, scaling, feature screening and PCA inside each rolling validation fold. Handle unknown station/category values explicitly.
\item Expand the tuning budget, record every trial and include default-model controls. Validate the feature count rather than treating 70 as optimal.
\item Select the model on validation, then test once on a new period. Add uncertainty estimates using station/time blocks, new-city evaluation and stronger severe-event checks.
\item Integrate measured current pollutant and fire streams before offering automatic future predictions from time and place. Monitor drift from the 2015--2020 training context.
\end{enumerate}
\section{Project structure and reproduction}
''')
table(['Location','Purpose'],[
['Stage 1','Source review, EDA, raw-feature retention, preprocessing manifests and profiling HTML.'],
['Stage 2','Training-period feature ranking and selected 70-feature matrix.'],
['Stage 3','Tuning winners, baseline/model metrics, PCA results and held-out predictions.'],
['Stage 4','Readable HTML synthesis and systematic analyses A, B and E.'],
['Folder 5','Streamlit app, model/schema artifacts, input templates, export/report scripts and tests.'],
['Repository root','This compiled report and its editable LaTeX source.'],
],r'p{.23\textwidth}p{.70\textwidth}')
add(r'''Run the UI with the PowerShell launcher \texttt{5/run.ps1}, or with Streamlit pointing to \texttt{5/app.py} in the prepared Python 3.13 environment. The README in folder 5 lists dependencies and export/test commands. Supporting model, report-build and QA files remain in folder 5; the finished report is at repository root.

The main reproducibility evidence is the stage-1 audit and preprocessing manifest; stage-2 feature ranking and selection manifest; stage-3 benchmark, tuning and PCA files; stage-4 analysis tables; and folder 5's model verification record. The model export includes data and model SHA-256 hashes. Larger generated data files may be Git-ignored but are present locally and can be reproduced from the documented scripts.
\section{Conclusion}
The completed work provides a documented retrospective ML pipeline, paired model/PCA results, three systematic analyses and a functioning model-backed demonstration interface. XGBoost without PCA performs best on the observed test MAE, improving on persistence by 8.20\%. The primary next step is methodological repair of source-time availability and nested validation, rather than treating this numerical result as proof of live warning accuracy.
\begin{thebibliography}{9}
\bibitem{brief} Project question paper, \emph{Predicting Air Quality}, six pages, repository file \texttt{Topic6\_Air\_Quality\_Prediction.pdf}.
\bibitem{lineage} Repository, \emph{How the Dataset Was Built}, \texttt{DATASET\_CREATION.md}; dataset README and source scripts under \texttt{scripts/data/}.
\bibitem{results} Generated stage 1--4 manifests, feature rankings, benchmark metrics, tuning winners and saved predictions; folder 5 export verification.
\bibitem{weather} Open-Meteo, Weather Forecast API documentation, \url{https://open-meteo.com/en/docs}. Forecast context only; accessed for this implementation.
\bibitem{streamlit} Streamlit, AppTest and widget documentation, \url{https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest}.
\end{thebibliography}
\appendix\section{The 70 selected predictor columns}
The following list is the frozen feature order used by the exported model. These names identify input columns, not 70 independent scientific variables. The schema records raw-unit scaling and encoding details.
\small
''')
table(['No.','Feature','No.','Feature'],[
    [str(i+1),r'\texttt{'+esc(selected[i])+'}',str(i+36),r'\texttt{'+esc(selected[i+35])+'}'] for i in range(35)
],r'r p{.40\textwidth} r p{.40\textwidth}')
add(r'\normalsize\end{document}')
(ROOT/'Air_Quality_Project_Report.tex').write_text('\n'.join(parts),encoding='utf-8')
print('Created Air_Quality_Project_Report.tex')
