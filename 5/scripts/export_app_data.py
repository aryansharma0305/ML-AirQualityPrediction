"""Build the UI's data from the pipeline outputs (no retraining) and verify model parity.

artifacts/replay.parquet   every usable station-hour of the held-out period (targets 2019-01-01 ... 2020-06-30):
                           ids, target, the 80 model features. Out-of-sample for every model (training ended 2018).
artifacts/stations.csv     station metadata, whether the station had training data, available period
artifacts/verification.json  the saved stage-3 models reproduce the stage-3 test predictions on these rows
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "3_ModelAnalysis" / "scripts"))
import bench as B  # noqa: E402
import common as C1  # noqa: E402  (stage 1, on the path via bench)

ART = HERE / "artifacts"


def main():
    ART.mkdir(exist_ok=True)
    X = B.features()
    cols = ["StationId", "City", "datetime", "target_datetime", "split", "station_in_train", B.TARGET, B.LABEL, *X]
    import pyarrow.dataset as ds
    # stream the 1.9 M-row file batch by batch (memory-safe); keep only the held-out period
    tab = ds.dataset(B.STAGE2 / "data" / "features_full.parquet").to_table(
        columns=cols, filter=ds.field("target_datetime") >= pd.Timestamp("2019-01-01"))
    d = tab.to_pandas()
    del tab
    d = d.sort_values(["StationId", "datetime"], kind="stable").reset_index(drop=True)
    d.to_parquet(ART / "replay.parquet", index=False, compression="zstd", row_group_size=20_000)

    st = C1.load_stations()
    span = d.groupby("StationId").agg(first_issue=("datetime", "min"), last_issue=("datetime", "max"), hours=("datetime", "size"),
                                      in_train=("station_in_train", "first"))
    st = st.merge(span, left_on="StationId", right_index=True, how="inner")
    st.to_csv(ART / "stations.csv", index=False)

    # parity: saved models on replay rows == stage-3 saved test predictions
    report = {"replay_rows": len(d), "stations": int(d.StationId.nunique()),
              "period": [str(d.datetime.min()), str(d.datetime.max())], "max_abs_difference": {}}
    for m in B.ORDER:
        ref = pd.read_parquet(B.PRED / f"{m}_raw_test.parquet")
        sub = ref.merge(d, on=["StationId", "datetime"], how="left", validate="one_to_one")
        assert sub[X].notna().all().all()
        est = joblib.load(B.MODELS / f"{m}.joblib")
        diff = np.abs(np.maximum(est["reg"].predict(sub[X]), 0) - sub.pred.to_numpy())
        report["max_abs_difference"][m] = float(diff.max())
    report["parity_ok"] = all(v < 1e-3 for v in report["max_abs_difference"].values())
    (ART / "verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
