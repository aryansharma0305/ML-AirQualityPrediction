"""Step 3: hyper-parameter tuning - fit each grid setting on TRAIN (2015-18), score MAE on VAL (2019).

The regression setting with the lowest validation MAE is used for the regressor and, as a documented
simplification, for the direct classifier and both PCA branches of that family. The test period is never used.
Usage: python 03_tune.py [ModelName ...]   (default: all seven)
"""
import json
import sys

import numpy as np
import pandas as pd

import bench as B


def main(names):
    B.RESULTS.mkdir(parents=True, exist_ok=True)
    X = B.features()
    tr, va, _ = B.splits(B.load())
    path, best_path = B.RESULTS / "tuning_results.csv", B.RESULTS / "best_params.json"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    best = json.loads(best_path.read_text()) if best_path.exists() else {}
    rows = []
    for name in names:
        for i, p in enumerate(B.GRIDS[name], 1):
            est = B.make(name, "reg", p)
            _, fit_s = B.timed(lambda: est.fit(tr[X], tr[B.TARGET]))
            pred = np.maximum(est.predict(va[X]), 0)
            m = B.reg_metrics(va[B.TARGET], pred)
            rows.append({"model": name, "config": i, "params": json.dumps(p), "val_MAE": m["MAE"], "val_RMSE": m["RMSE"], "val_R2": m["R2"],
                         "val_F1_at_90": B.cls_metrics(va[B.TARGET], pred, B.POOR)["F1"], "fit_s": round(fit_s, 1)})
            print(f"{name:17s} {p} -> val MAE {m['MAE']:.2f} ({fit_s:.0f}s)", flush=True)
        r = [x for x in rows if x["model"] == name]
        best[name] = json.loads(min(r, key=lambda x: x["val_MAE"])["params"])
        best_path.write_text(json.dumps(best, indent=2))
    if len(old):
        old = old[~old.model.isin(names)]
    pd.concat([old, pd.DataFrame(rows)]).to_csv(path, index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or B.ORDER)
