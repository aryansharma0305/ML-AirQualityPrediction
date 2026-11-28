# Stage 1: source audit, EDA and preprocessing

Open `01_EDA_and_Preprocessing.ipynb` for the annotated walkthrough, plots and decisions. `REVIEW.md` is the detailed PDF guardrail and go/no-go decision.

| Location | Contents |
|---|---|
| `scripts/` | Read-only source/data audits, full-sample EDA, and preprocessing code. |
| `data/` | 250,004-row table retaining all 106 original forecast features, plus a scaled/one-hot exploratory matrix. Generated Parquet files are Git-ignored because of their size. |
| `results/` | Audits, missingness/outlier tables, summaries, four overview plots, YData Profiling HTML and seven AutoViz plots. Large HTML/PNG files are Git-ignored. |

Three independent raw sources are CPCB station-hour pollutants, ERA5 weather and NASA FIRMS fires. The original `scripts/data/` directory performed their join. This stage audits that lineage and compares `none`, `profile`, and `ffill` variants of the same merged sample. The latter uses six-hour forward fill then a seasonal profile. The sample has 250,004 rows, 107 stations, 26 cities, 106 forecast features and no target-offset or label errors. The scaled matrix keeps all original forecast columns plus one-hot categories and outlier flags; training rows alone determine scaling and outlier fences. Severe pollution targets are preserved.

**Status:** exploratory. Archived ERA5 availability, one-hour QC look-ahead and training-period profile look-ahead block a deployable forecast claim. The PDF requirement table and fixes are in `REVIEW.md`.

From the repository root, using Python 3.13 with the dependencies:

```powershell
python '1_preprocesssinng and EDA/scripts/source_audit.py'
python '1_preprocesssinng and EDA/scripts/audit.py'
python '1_preprocesssinng and EDA/scripts/eda.py'
python '1_preprocesssinng and EDA/scripts/preprocess.py'
```

Run the notebook from this folder to inspect the saved results and explanations.
