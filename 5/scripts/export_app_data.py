"""Build the UI's data from the pipeline outputs (no retraining) and verify model parity.

artifacts/replay.parquet   every usable station-hour of the held-out period (targets 2019-01-01 ... 2020-06-30):
                           ids, target, the 80 model features. Out-of-sample for every model (training ended 2018).
artifacts/stations.csv     station metadata, whether the station had training data, available period
artifacts/verification.json  the saved classifiers reproduce the stage-3 test metrics (PR-AUC, category accuracy)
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

    # parity: the saved classifiers, run on the replay rows of the stage-3 test sample, reproduce the committed stage-3 test metrics
    from sklearn.metrics import accuracy_score, average_precision_score
    report = {"replay_rows": len(d), "stations": int(d.StationId.nunique()),
              "period": [str(d.datetime.min()), str(d.datetime.max())], "max_abs_difference": {}}
    te = pd.read_parquet(B.STAGE2 / "data" / "final_dataset.parquet", columns=["StationId", "datetime", "split"])
    sub = te[te.split == "test"].merge(d, on=["StationId", "datetime"], how="left", validate="one_to_one")
    assert sub[X].notna().all().all()
    ref_b = pd.read_csv(B.RESULTS / "cls_binary_summary.csv")
    ref_b = ref_b[(ref_b.split == "test") & (ref_b.PCA == "without PCA")].set_index("model").PR_AUC
    ref_m = pd.read_csv(B.RESULTS / "multiclass_metrics.csv")
    ref_m = ref_m[(ref_m.split == "test") & (ref_m.subset == "all") & ~ref_m.pca].set_index("model").accuracy
    y = sub[B.TARGET].to_numpy()
    for m in B.ORDER:
        cls = joblib.load(B.MODELS / f"{m}.joblib")["cls"]
        cat = joblib.load(B.MODELS / f"{m}_cat.joblib")["cat"]
        pr = average_precision_score(y > B.POOR, cls.predict_proba(sub[X])[:, 1])
        pc = np.asarray(cat.classes_).astype(int)[cat.predict_proba(sub[X]).argmax(1)]
        acc = accuracy_score(B.category_of(y), pc)
        report["max_abs_difference"][m] = {"PR_AUC": round(abs(pr - ref_b[m]), 5), "category_accuracy": round(abs(acc - ref_m[m]), 5)}
    # committed metrics are rounded to 4 decimals; allow a little for library-version noise
    report["parity_ok"] = all(max(v.values()) < 2e-3 for v in report["max_abs_difference"].values())
    (ART / "verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
