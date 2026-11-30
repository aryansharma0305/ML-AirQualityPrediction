"""Step 1: baselines every model must beat (PDF: persistence + seasonal).

Persistence   PM2.5 at t+24 = PM2.5 at t (same hour today; the feature pm25_t0).
Seasonal      median target of the station x month x hour over the TRAINING years
              (fallback: city x month x hour, then month x hour, then the training median).
Both are also used as alert scores (alert when the baseline forecast >= a threshold tuned on 2019).
"""
import numpy as np
import pandas as pd

import bench as B


def seasonal(tr: pd.DataFrame, ev: pd.DataFrame) -> np.ndarray:
    t = tr.assign(m=tr.target_datetime.dt.month, h=tr.target_datetime.dt.hour)
    e = ev.assign(m=ev.target_datetime.dt.month, h=ev.target_datetime.dt.hour)
    out = pd.Series(np.nan, index=e.index)
    for keys in (["StationId", "m", "h"], ["City", "m", "h"], ["m", "h"]):
        prof = t.groupby(keys)[B.TARGET].median().rename("v").reset_index()
        out = out.fillna(e[keys].merge(prof, on=keys, how="left").v.set_axis(e.index))
    return out.fillna(t[B.TARGET].median()).to_numpy()


def main():
    B.RESULTS.mkdir(parents=True, exist_ok=True)
    B.PRED.mkdir(parents=True, exist_ok=True)
    tr, va, te = B.splits(B.load())
    rows = []
    for name, fn in [("Persistence", lambda ev: ev.pm25_t0.to_numpy()), ("Seasonal median", lambda ev: seasonal(tr, ev))]:
        pv, pt = fn(va), fn(te)
        thr = B.best_threshold(va[B.TARGET], pv, B.REG_GRID)
        for split, ev, p in (("val", va, pv), ("test", te, pt)):
            rows += B.evaluate(ev, {"model": name, "pca": False, "split": split, "n_inputs": 1 if name == "Persistence" else 3}, pred=p, thr_reg=thr)
            ev[["StationId", "target_datetime", B.TARGET]].assign(pred=p).to_parquet(B.PRED / f"{name.replace(' ', '_')}_{split}.parquet", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(B.RESULTS / "baseline_metrics.csv", index=False)
    print(out[out.subset == "all"][["model", "split", "MAE", "RMSE", "R2", "F1", "PR_AUC", "threshold"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
