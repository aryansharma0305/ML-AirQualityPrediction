"""Step 4 (stage 2): fix the validation design and attach it to the model-ready datasets.

Decision (PDF 'Spatial dependence'): the board forecasts for its EXISTING stations, so the primary
scenario is known stations, chronological split. Because the network keeps growing (33 test stations
have no training history) and same-city stations correlate at r ~ 0.92, two further scenarios are
reported: new stations (test rows with station_in_train == False) and new cities (grouped
leave-city-out folds). A walk-forward check covers the Oct-Dec season the 2020 test lacks.

Adds   target_year, fold_city (0-4) to data/final_dataset*.parquet (never model inputs)
Writes results/validation_design.json, results/city_folds.csv
"""
import json

import numpy as np
import pandas as pd

import features as FE

N_CITY_FOLDS = 5


def city_folds(d: pd.DataFrame) -> dict:
    """Greedy balance: biggest city first into the fold with the fewest rows. Delhi (38 stations) ends up alone."""
    sizes = d.groupby("City").size().sort_values(ascending=False)
    load, fold = np.zeros(N_CITY_FOLDS), {}
    for city, n in sizes.items():
        k = int(load.argmin())
        fold[city] = k
        load[k] += n
    return fold


def main():
    paths = [FE.DATA / "final_dataset.parquet", FE.DATA / "final_dataset_scaled.parquet"]
    base = pd.read_parquet(paths[0], columns=["City", "StationId", "split", "target_datetime", "target_poor_t24", "station_in_train"])
    fold = city_folds(base)
    for p in paths:
        d = pd.read_parquet(p).drop(columns=["target_year", "fold_city"], errors="ignore")
        d.insert(d.columns.get_loc("split") + 1, "target_year", d.target_datetime.dt.year.astype("int16"))
        d.insert(d.columns.get_loc("station_in_train") + 1, "fold_city", d.City.map(fold).astype("int8"))
        d.to_parquet(p, index=False, compression="zstd")

    base["fold_city"] = base.City.map(fold)
    tab = base.groupby("fold_city").agg(cities=("City", lambda s: ", ".join(sorted(s.unique()))), stations=("StationId", "nunique"),
                                        rows=("City", "size"), poor_rate=("target_poor_t24", "mean"))
    tab.round(3).to_csv(FE.RESULTS / "city_folds.csv")
    yr = base.target_datetime.dt.year
    test = base[base.split == "test"]
    design = {
        "primary_scenario": "known stations, chronological: fit on train (targets 2015-2018), tune on val (2019), report once on test (Jan-Jun 2020)",
        "why": ["the board forecasts for stations it already operates",
                "PM2.5 autocorrelation is 0.71 at 24 h, so random row splits leak; splits are by target time",
                "same-city stations correlate at r ~ 0.92, so any spatial generalisation claim needs held-out stations/cities"],
        "secondary_scenarios": {
            "new_stations": {"rows": "test rows with station_in_train == False",
                             "n_rows": int((~test.station_in_train).sum()), "n_stations": int(test.loc[~test.station_in_train, "StationId"].nunique()),
                             "report": "same metrics, separately for known vs new stations"},
            "new_cities": {"column": "fold_city", "folds": N_CITY_FOLDS,
                           "protocol": "for fold k: fit on TRAIN-period rows of the other folds, evaluate on VAL-period (2019) rows of fold k "
                                       "- out of sample in both space and time; the test period stays untouched"},
            "walk_forward": {"column": "target_year",
                             "folds": [{"name": "WF-2018", "fit": "target_year <= 2017", "evaluate": "target_year == 2018"},
                                       {"name": "WF-2019", "fit": "target_year <= 2018", "evaluate": "target_year == 2019"}],
                             "why": "2019 covers Oct-Dec (stubble burning, Diwali), which the Jan-Jun 2020 test lacks"},
        },
        "rows_by_target_year": {int(k): int(v) for k, v in yr.value_counts().sort_index().items()},
        "do_not_use_as_inputs": sorted(FE.NON_FEATURES),
    }
    (FE.RESULTS / "validation_design.json").write_text(json.dumps(design, indent=2))
    print(tab)
    print(json.dumps(design["secondary_scenarios"]["new_stations"], indent=2))


if __name__ == "__main__":
    main()
