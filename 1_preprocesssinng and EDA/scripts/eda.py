"""Generate human-readable and automated EDA from the three aligned variants."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1]
REPORTS = HERE / "results"
SRC = ROOT / "dataset" / "processed"


def main():
    REPORTS.mkdir(exist_ok=True)
    none = pd.read_parquet(SRC / "station_hour_features_none_sample.parquet")
    ffill = pd.read_parquet(SRC / "station_hour_features_ffill_sample.parquet")
    profile = pd.read_parquet(SRC / "station_hour_features_profile_sample.parquet")
    assert none[["StationId", "datetime"]].equals(ffill[["StationId", "datetime"]])
    assert none[["StationId", "datetime"]].equals(profile[["StationId", "datetime"]])
    pol = ["pm25_t0", "pm10_t0", "no2_t0", "o3_t0", "co_t0", "so2_t0", "nh3_t0"]
    miss = none.groupby([none.datetime.dt.year.rename("year")])[pol].apply(lambda d: d.isna().mean().mul(100))
    miss.to_csv(REPORTS / "missing_by_year.csv")
    none.assign(month=none.datetime.dt.month).groupby("month")[pol].apply(lambda d: d.isna().mean().mul(100)).to_csv(REPORTS / "missing_by_month.csv")
    none.groupby("StationId")[pol].apply(lambda d: d.isna().mean().mul(100)).to_csv(REPORTS / "missing_by_station.csv")
    ffill.groupby("City").agg(rows=("StationId", "size"), poor_rate=("target_poor_t24", "mean"),
                              pm25_median=("target_pm25_t24", "median")).to_csv(REPORTS / "city_summary.csv")
    ffill.groupby("split").agg(rows=("StationId", "size"), poor_rate=("target_poor_t24", "mean"),
                               pm25_median=("target_pm25_t24", "median"),
                               pm25_p95=("target_pm25_t24", lambda s:s.quantile(.95))).to_csv(REPORTS / "split_summary.csv")
    # Charts are descriptive; no future data enters preparation or model fitting.
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(miss.T, cmap="mako_r", annot=True, fmt=".1f", ax=ax)
    ax.set(title="Missing pollutant readings by year (%)", xlabel="Issue year", ylabel="Pollutant")
    fig.tight_layout(); fig.savefig(REPORTS / "missingness.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    by_month = ffill.groupby(ffill.target_datetime.dt.month).target_pm25_t24.median()
    by_month.plot(marker="o", ax=ax)
    ax.set(title="Median target PM2.5 by month", xlabel="Month", ylabel="PM2.5 (µg/m³)")
    fig.tight_layout(); fig.savefig(REPORTS / "seasonality.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    ffill.groupby(ffill.target_datetime.dt.hour).target_pm25_t24.median().plot(marker="o", ax=ax)
    ax.set(title="Median target PM2.5 by hour (IST)", xlabel="Hour", ylabel="PM2.5 (µg/m³)")
    fig.tight_layout(); fig.savefig(REPORTS / "diurnal.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=ffill, x="split", y="target_poor_t24", estimator="mean", errorbar=None,
                order=["train", "val", "test"], ax=ax)
    ax.set(title="Poor class share by chronological split", ylabel="Share", xlabel="Split")
    fig.tight_layout(); fig.savefig(REPORTS / "class_balance.png", dpi=160); plt.close(fig)

    status = {}
    auto_cols = ["StationId", "City", "datetime", "split", "target_pm25_t24", "target_poor_t24",
                 "pm25_t0", "pm10_t0", "no2_t0", "met_t2m", "met_ws", "met_blh",
                 "fire_count_300km_24h", "is_missing_pm25_t0"]
    sample = ffill[auto_cols].sample(n=min(3000, len(ffill)), random_state=42).copy()
    try:
        from ydata_profiling import ProfileReport
        ProfileReport(sample, title="Air quality automated profile (3,000 row random sample)",
                      minimal=True, explorative=False).to_file(REPORTS / "ydata_profile.html")
        status["ydata_profiling"] = "generated"
    except Exception as exc:
        status["ydata_profiling"] = f"failed: {type(exc).__name__}: {exc}"
    try:
        from autoviz.AutoViz_Class import AutoViz_Class
        small = sample.drop(columns=["datetime", "StationId", "City", "split"]).head(1000)
        AutoViz_Class().AutoViz(filename="", dfte=small, depVar="target_pm25_t24",
                                verbose=2, chart_format="png", save_plot_dir=str(REPORTS / "autoviz"))
        plots = list((REPORTS / "autoviz").rglob("*.png"))
        status["autoviz"] = f"generated {len(plots)} plots" if plots else "failed: no plot files saved"
    except Exception as exc:
        status["autoviz"] = f"failed: {type(exc).__name__}: {exc}"
    (REPORTS / "automated_eda_status.json").write_text(json.dumps(status, indent=2))
    print(status)

if __name__ == "__main__":
    main()
