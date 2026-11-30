"""Compare imputation strategies by masking real readings (artificial gaps).

For each pollutant and gap length L, sample gaps in 2019-01 .. 2020-06 (outside the 2015-2018
period the seasonal profile is fitted on) where the L hours, the hour before and the hour after
are all observed. Hide the L hours and fill them with:
  ffill_6h+profile  last value before the gap for the first 6 h, then the seasonal profile (as in 06)
  profile           station x month x hour median of 2015-2018 (fallback city, then all stations)
  interp_LEAKY      linear interpolation between the hours before and after the gap. Reference only:
                    it uses the reading AFTER the gap, which is the future at forecast time.
Metric: MAE over all hidden hours, and MAE relative to the pollutant's mean (for cross-pollutant comparison).

Output: reports/imputation_eval.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from archive.scripts.data.qc import load_clean_grid

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "dataset" / "metadata"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

PCOLS = ["pm25", "pm10", "no", "no2", "nox", "nh3", "co", "so2", "o3", "benzene", "toluene"]
GAPS = (1, 3, 6, 12, 24, 72)
N_GAPS = 3000
FFILL_LIMIT = 6
TRAIN_END = pd.Timestamp("2018-12-31 23:00")
EVAL_START, EVAL_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2020-06-30 23:00")
rng = np.random.default_rng(0)


def profile_values(h: pd.DataFrame, city: pd.Series) -> pd.DataFrame:
    keys = pd.DataFrame({"StationId": h.StationId.astype(str).to_numpy(), "City": city.to_numpy(),
                         "month": h.Datetime.dt.month.to_numpy(), "hour": h.Datetime.dt.hour.to_numpy()})
    train = (h.Datetime <= TRAIN_END).to_numpy()
    tr = pd.concat([keys[train].reset_index(drop=True), h.loc[train, PCOLS].reset_index(drop=True)], axis=1)
    out = pd.DataFrame(np.nan, index=h.index, columns=PCOLS, dtype="float32")
    for level in (["StationId", "month", "hour"], ["City", "month", "hour"], ["month", "hour"]):
        prof = tr.groupby(level)[PCOLS].median().reset_index()
        out = out.fillna(keys[level].merge(prof, on=level, how="left")[PCOLS])
    return out


def main():
    h = load_clean_grid()
    st = pd.read_csv(META / "stations_with_coords.csv").set_index("StationId")
    city = h.StationId.astype(str).map(st.City)
    prof = profile_values(h, city)
    sid = h.StationId.cat.codes.to_numpy()
    in_eval = ((h.Datetime >= EVAL_START) & (h.Datetime <= EVAL_END)).to_numpy()

    rows = []
    for p in PCOLS:
        x = h[p].to_numpy("float64")
        obs = ~np.isnan(x)
        pv = prof[p].to_numpy("float64")
        mean_p = np.nanmean(x[in_eval])
        csum = np.concatenate([[0], np.cumsum(obs)])
        for L in GAPS:
            # gap = [s, s+L); need s-1 .. s+L observed, same station, inside the eval period
            s = np.arange(1, len(x) - L)
            ok = (csum[s + L + 1] - csum[s - 1] == L + 2) & (sid[s - 1] == sid[s + L]) & in_eval[s]
            cand = s[ok]
            if len(cand) == 0:
                continue
            pick = rng.choice(cand, size=min(N_GAPS, len(cand)), replace=False)
            idx = pick[:, None] + np.arange(L)[None, :]                    # hidden hours
            truth = x[idx]
            before, after = x[pick - 1][:, None], x[pick + L][:, None]
            k = np.arange(1, L + 1)[None, :]
            preds = {
                "ffill_6h+profile": np.where(k <= FFILL_LIMIT, before, pv[idx]),
                "profile": pv[idx],
                "interp_LEAKY": before + (after - before) * k / (L + 1),
            }
            for m, pred in preds.items():
                mae = np.mean(np.abs(pred - truth))
                rows.append({"pollutant": p, "gap_hours": L, "method": m, "n_gaps": len(pick),
                             "MAE": round(mae, 2), "rel_MAE": round(mae / mean_p, 3)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "imputation_eval.csv", index=False)

    print("PM2.5 MAE (ug/m3) by gap length:")
    print(res[res.pollutant == "pm25"].pivot(index="gap_hours", columns="method", values="MAE").to_string())
    print("\nMean relative MAE across all 11 pollutants:")
    print(res.pivot_table(index="gap_hours", columns="method", values="rel_MAE", aggfunc="mean").round(3).to_string())
    best = res[res.method != "interp_LEAKY"].loc[lambda d: d.groupby(["pollutant", "gap_hours"]).MAE.idxmin()]
    print("\nBest leak-free method per gap length (count of pollutants):")
    print(best.groupby(["gap_hours", "method"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
