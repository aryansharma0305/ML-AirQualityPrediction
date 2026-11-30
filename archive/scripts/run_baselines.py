"""Baselines on every fold -> reports/baselines.csv (the scores every model must beat).

  persistence  PM2.5(t+24) = PM2.5(t);   classifier: persistence forecast > 90
  seasonal     train-period mean for station x month x hour (fallback city, then all stations)
  climatology  classifier = seasonal forecast > 90 (same numbers as the seasonal row)

Usage (repo root): .venv/bin/python scripts/run_baselines.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from archive.src.common import BASELINES, FOLDS, ROOT, evaluate, load, make_split  # noqa: E402

OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)


def main():
    df = load("ffill", sample=True)
    tables = []
    for fold in ("val", "test", "roll2018"):
        train, ev = make_split(df, fold)
        print(f"[{fold}] {FOLDS[fold].purpose}: train {len(train):,} rows / eval {len(ev):,} rows "
              f"(new-station eval rows: {(~ev.station_seen).sum():,}, {ev.loc[~ev.station_seen, 'StationId'].nunique()} stations)")
        for name, cls in BASELINES.items():
            pred = cls().fit(train).predict(ev)
            t = evaluate(ev, pred=pred).reset_index()
            t.insert(0, "baseline", "climatology" if name == "seasonal" else name)
            t.insert(0, "fold", fold)
            tables.append(t)
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(OUT / "baselines.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["fold", "baseline", "subset", "n", "MAE", "RMSE", "R2", "MAE_top5pct", "MAE_top1pct",
            "precision", "recall", "F1", "PR_AUC", "recall_very_poor", "recall_severe"]
    print(res[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
