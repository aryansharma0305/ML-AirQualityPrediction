"""Step 4: compare imputation strategies on realistic artificial gaps, pick a causal chain, apply it,
and attach targets + splits.

Experiment: in 2019 (validation year, never the test period) real observed stretches are hidden in
gaps whose lengths are drawn from the empirical 2015-18 gap-length distribution. Each strategy fills
them exactly as it would in production (strategies only see the masked series), and is scored
against the hidden truth.

Writes  data/hourly_prepared.parquet   clean + filled pollutants, fill source, targets, split
        results/imputation_eval.csv, imputation_summary.csv, imputation_params.json,
        imputation_sources.csv, figures/imputation_*.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common as C
import viz as V
from viz import CAT, TEXT, TEXT2

F = C.FIG
RNG = np.random.default_rng(42)
N_GAPS = 3000
MAX_GAP = 336
EVAL_START, EVAL_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31 23:00")
BUCKETS = [(1, 1, "1 h"), (2, 3, "2-3 h"), (4, 6, "4-6 h"), (7, 12, "7-12 h"), (13, 24, "13-24 h"), (25, 72, "1-3 days"), (73, 336, "3-14 days")]
K_GRID = [0, 1, 2, 3, 4, 6, 9, 12, 24]
METHODS = {"ffill": "Forward fill (last value)", "neighbour": "Same-city stations at t", "profile": "Station 14-day same-hour median",
           "train_profile": "Training station×month×hour median (old pipeline)", "interp": "Linear interpolation (uses the future)",
           "chain": "Chosen causal chain"}


def gap_lengths_train(x, sid, train):
    miss = np.isnan(x) & train
    start = miss & ~np.r_[False, miss[:-1] & (sid[1:] == sid[:-1])]
    g = np.bincount(np.cumsum(start)[miss])[1:]
    return g[(g >= 1) & (g <= MAX_GAP)]


def observed_run_remaining(x, sid):
    """rem[i] = consecutive observed values starting at i (same station)."""
    obs = ~np.isnan(x)
    rem = np.zeros(len(x), dtype=np.int64)
    run = 0
    for i in range(len(x) - 1, -1, -1):
        if obs[i] and (i == len(x) - 1 or sid[i + 1] == sid[i]):
            run = run + 1 if obs[i] else 0
        elif obs[i]:
            run = 1
        else:
            run = 0
        rem[i] = run
    return rem


def sample_gaps(x, sid, in_eval, lengths):
    rem = observed_run_remaining(x, sid)
    used = np.zeros(len(x), dtype=bool)
    cand = np.flatnonzero(in_eval)
    gaps = []
    tries = 0
    while len(gaps) < N_GAPS and tries < N_GAPS * 200:
        tries += 1
        L = int(RNG.choice(lengths))
        i = int(RNG.choice(cand))
        # need x[i-1] observed, x[i..i+L-1] observed (to hide), x[i+L] observed (for interpolation)
        if i == 0 or sid[i - 1] != sid[i] or rem[i - 1] < L + 2 or not in_eval[min(i + L, len(x) - 1)]:
            continue
        lo, hi = max(0, i - 24 * 15), i + L + 24
        if used[lo:hi].any():
            continue
        used[i: i + L] = True
        gaps.append((i, L))
    return gaps


def evaluate(h, st, p, city, pos, sid_codes, month, hour):
    x = h[p].to_numpy().astype("float32")
    sid = h.StationId.to_numpy()
    train = (h.Datetime <= C.TRAIN_END).to_numpy()
    in_eval = ((h.Datetime >= EVAL_START) & (h.Datetime <= EVAL_END)).to_numpy()
    gaps = sample_gaps(x, sid, in_eval, gap_lengths_train(x, sid, train))
    idx = np.concatenate([np.arange(i, i + L) for i, L in gaps])
    gap_len = np.concatenate([np.full(L, L) for _, L in gaps])
    offset = np.concatenate([np.arange(1, L + 1) for _, L in gaps])
    truth = x[idx]
    xm = x.copy()
    xm[idx] = np.nan
    hm = h[["StationId", "Datetime"]].assign(**{p: xm})
    last, age = C.last_observed(xm, pos, sid_codes)
    pred = {"ffill": last[idx], "neighbour": C.city_other_mean(hm, p, city)[0][idx],
            "profile": C.same_hour_median(xm, pos)[idx]}
    tp = pd.DataFrame({"s": sid[train], "m": month[train], "h": hour[train], "x": x[train]}).groupby(["s", "m", "h"]).x.median()
    pred["train_profile"] = pd.Series(list(zip(sid[idx], month[idx], hour[idx]))).map(tp).to_numpy("float32")
    interp = np.empty(len(idx), dtype="float32")
    k = 0
    for i, L in gaps:
        a, b = x[i - 1], x[i + L]
        interp[k:k + L] = a + (b - a) * np.arange(1, L + 1) / (L + 1)
        k += L
    pred["interp"] = interp
    return pd.DataFrame({"pollutant": p, "gap_len": gap_len, "offset": offset, "truth": truth, **pred}), len(gaps)


def choose_chain(ev, train_median):
    """Pick k (forward-fill horizon) and the neighbour/profile order that minimise MAE."""
    both = ev.neighbour.notna() & ev.profile.notna()
    first = ev[both]
    order = ["neighbour", "profile"] if (first.neighbour - first.truth).abs().mean() <= (first.profile - first.truth).abs().mean() \
        else ["profile", "neighbour"]
    best = None
    for k in K_GRID:
        val = np.where(ev["offset"].to_numpy() <= k, ev["ffill"].to_numpy(), np.nan)
        for m in order:
            val = np.where(np.isnan(val), ev[m].to_numpy(), val)
        val = np.where(np.isnan(val), train_median, val)
        mae = float(np.abs(val - ev.truth).mean())
        if best is None or mae < best[1] - 1e-9:
            best = (k, mae, val)
    return best[0], order, best[2]


def main():
    st = C.load_stations()
    h = pd.read_parquet(C.DATA / "hourly_clean.parquet")
    pos = h.pos.to_numpy()
    sid_codes = h.StationId.astype("category").cat.codes.to_numpy()
    city = h.StationId.map(st.set_index("StationId").City).to_numpy()
    month, hour = h.Datetime.dt.month.to_numpy(), h.Datetime.dt.hour.to_numpy()
    train = h.Datetime <= C.TRAIN_END
    params = {"ffill_hours": {}, "order": {}, "train_median": {}, "n_gaps": {}, "eval_period": "2019 (validation year)"}
    evs = []
    for p in C.P:
        ev, n = evaluate(h, st, p, city, pos, sid_codes, month, hour)
        med = float(h.loc[train, p].median())
        k, order, chain = choose_chain(ev, med)
        ev["chain"] = chain
        params["ffill_hours"][p], params["order"][p], params["train_median"][p], params["n_gaps"][p] = k, order, med, n
        evs.append(ev)
        print(f"{p}: {n} gaps, {len(ev)} hidden hours, k={k}, order={order}")
    ev = pd.concat(evs, ignore_index=True)
    ev["bucket"] = pd.cut(ev.gap_len, [b[0] - 0.5 for b in BUCKETS] + [BUCKETS[-1][1] + 0.5], labels=[b[2] for b in BUCKETS])

    rows = []
    for (p, b), g in ev.groupby(["pollutant", "bucket"], observed=True):
        for m in METHODS:
            ok = g[m].notna()
            rows.append({"pollutant": p, "bucket": b, "method": m, "hidden_hours": len(g), "coverage": ok.mean(),
                         "mae": (g.loc[ok, m] - g.loc[ok, "truth"]).abs().mean()})
    pd.DataFrame(rows).round(4).to_csv(C.RESULTS / "imputation_eval.csv", index=False)
    summ = []
    for p, g in ev.groupby("pollutant"):
        scale = g.truth.abs().mean()
        for m in METHODS:
            ok = g[m].notna()
            mae = (g.loc[ok, m] - g.loc[ok, "truth"]).abs().mean()
            summ.append({"pollutant": p, "method": METHODS[m], "key": m, "coverage": ok.mean(), "mae": mae, "nmae": mae / scale})
    summ = pd.DataFrame(summ)
    summ.round(4).to_csv(C.RESULTS / "imputation_summary.csv", index=False)
    C.save_json(params, C.RESULTS / "imputation_params.json")

    # figure 1: PM2.5 error by gap length
    e = pd.DataFrame(rows)
    e = e[e.pollutant == "pm25"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    labels = [b[2] for b in BUCKETS]
    for i, m in enumerate(["ffill", "neighbour", "profile", "train_profile", "interp", "chain"]):
        s = e[e.method == m].set_index("bucket").reindex(labels)
        ax.plot(range(len(labels)), s.mae, marker="o", color=CAT[i] if m != "chain" else TEXT,
                linestyle="--" if m == "interp" else "-", linewidth=3 if m == "chain" else 1.8, label=METHODS[m])
    ax.set_xticks(range(len(labels)), labels)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set(xlabel="Length of the hidden gap", ylabel="MAE (µg/m³)", ylim=(0, None),
           title="PM2.5 imputation error on 3,000 realistic gaps (2019)")
    V.finish(fig, F / "imputation_pm25_by_gap.png",
             f"Chain = forward fill for {params['ffill_hours']['pm25']} h, then {' -> '.join(params['order']['pm25'])}, then training median. "
             "Linear interpolation is shown only as a reference: it needs the reading after the gap, which does not exist at forecast time.")

    # figure 2: all pollutants, normalised MAE
    s = summ[summ.key.isin(["ffill", "train_profile", "chain"])].pivot(index="pollutant", columns="key", values="nmae").loc[C.P]
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(C.P))
    for i, (m, col) in enumerate([("ffill", CAT[0]), ("train_profile", CAT[3]), ("chain", TEXT)]):
        ax.bar(x + (i - 1) * 0.27, s[m], width=0.25, color=col, label=METHODS[m])
    ax.set_xticks(x, [C.LABEL[p] for p in C.P])
    ax.set(ylabel="MAE / mean of hidden values", title="Chosen chain vs forward fill vs the old training-profile fill")
    ax.legend(loc="upper left")
    V.finish(fig, F / "imputation_all_pollutants.png", "Normalised MAE so pollutants on different scales are comparable. Every method is scored on the same hidden hours.")

    # apply to the full grid, add targets
    filled = C.impute(h, st, params)
    out = pd.concat([h, filled], axis=1)
    out = C.add_targets(out)
    out.to_parquet(C.DATA / "hourly_prepared.parquet", index=False)
    u = out[out.usable]
    src = pd.DataFrame({p: u[f"src_{p}"].map(C.SRC_CODES).value_counts(normalize=True) for p in C.P}).T.fillna(0)
    src = src[[c for c in C.SRC_CODES.values() if c in src.columns]]
    src.round(4).to_csv(C.RESULTS / "imputation_sources.csv")
    print(summ.pivot(index="pollutant", columns="key", values="nmae").round(3).loc[C.P])
    print(src.round(3))
    print(f"prepared grid {len(out):,} rows, usable {int(out.usable.sum()):,}")


if __name__ == "__main__":
    main()
