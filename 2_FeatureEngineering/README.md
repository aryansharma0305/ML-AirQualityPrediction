# Stage 2: provisional feature selection

Open `02_Feature_Engineering.ipynb` for the explained ranking, visualization, feature-group counts and decisions. The reproducible code is in `scripts/`, the generated selected matrix in `data/`, and scores and manifest in `results/`.

`scripts/select_features.py` ranks encoded predictors against **PM2.5 at `t+24`** using only a 20,000-row random subset of 2015–18 training rows. It removes zero-variance columns and excludes identifiers, labels, split metadata and the original arbitrary integer category codes. The remaining candidates include one-hot categories, retaining station and spatial information without implying that code 2 lies numerically between codes 1 and 3.

Three signals are combined by equal rank: absolute Spearman association, mutual information on 10,000 training rows, and Extra Trees importance on 20,000 training rows. The top **70** of 212 eligible candidates are written to `results/feature_ranking.csv` and `data/provisional_70_feature_matrix.parquet`. The matrix has the same 250,004 rows, eight identifiers/targets and no missing values. Every ranked feature gets its individual scores and a short reason.

Seventy exceeds the PDF's 50-feature minimum, keeps a broad set of pollutant history, weather, fire, location, calendar and missingness signals, and reduces the 273-column exploratory preprocessing matrix. It is a **working size**, not a proven optimal number. A later chronological validation experiment should compare 50/60/70/80/90 features and the full safe set after the source data is rebuilt. Selection on the current data cannot establish forecasting validity because of the ERA5 publication delay, R5 look-ahead and training-profile issue documented in `../1_preprocesssinng and EDA/REVIEW.md`.

From the repository root, run `python '2_FeatureEngineering/scripts/select_features.py'`. The notebook reads the results from within this folder.
