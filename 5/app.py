"""Air-quality category dashboard - CPCB PM2.5 category one day ahead, with a 'Poor or worse' early warning.

Run:  streamlit run 5/app.py      (from the repository root, project venv)
The task is classification. For the chosen station and issue hour t, the trained stage-3 classifiers predict the CPCB
category of the hour t + 24 h (six classes) and the probability that it is 'Poor or worse' (PM2.5 > 90 µg/m³).
Every number on screen is computed live from the stage-2 features of that station-hour. Data are held-out hours
(2019 - Jun 2020) that no model was trained on.
"""
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backend as be  # noqa: E402
import live  # noqa: E402

st.set_page_config(page_title="Air-quality category", page_icon="🌫️", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1280px}
.cat{display:inline-block;padding:.25rem .7rem;border-radius:999px;font-weight:600;font-size:.95rem;border:1px solid rgba(0,0,0,.15)}
.catbig{display:inline-block;padding:.35rem 1rem;border-radius:12px;font-weight:700;font-size:2.1rem;line-height:1.2;border:1px solid rgba(0,0,0,.15)}
.muted{color:#6b7280;font-size:.88rem}
</style>""", unsafe_allow_html=True)
ALL_MODELS = be.ORDER + [be.ENSEMBLE_NAME, "Persistence"]


# ------------------------------------------------------------------------------------- cached data
@st.cache_resource(show_spinner="Loading the trained classifiers…")
def models():
    return be.load_models()


@st.cache_resource(show_spinner="Preparing the explainer…")
def explainer(name):
    return be.make_explainer(models()[name]["cls"])


@st.cache_data(show_spinner=False)
def stations():
    return be.stations()


@st.cache_data(show_spinner="Loading station history…", max_entries=12)
def station_rows(sid):
    return be.station_rows(sid)


@st.cache_data(ttl=1800, show_spinner="Fetching live air-quality, weather and fire data…", max_entries=16)
def live_build(sid, map_key, measured):
    return live.build(sid, map_key or None, measured if measured and measured > 0 else None)


@st.cache_data(show_spinner="Classifying every station…", max_entries=24)
def map_rows(issue):
    return be.rows_at(issue)


@st.cache_data(show_spinner="Scoring this station's history…", max_entries=12)
def station_record(sid):
    r = station_rows(sid)
    P = be.predict_table(models(), r)
    return scorecard(P, r.target_pm25_t24.to_numpy()[P.row])


def scorecard(P, truth_pm):
    """Classification metrics per model for a set of predictions with the observed PM2.5 at the target hour."""
    t = be.category_index(truth_pm)
    poor = truth_pm > be.POOR

    def one(d, t, poor):
        return pd.Series({"Category accuracy": np.mean(d.cat_index.to_numpy() == t),
                          "Within one category": np.mean(np.abs(d.cat_index.to_numpy() - t) <= 1),
                          "Poor hours caught": d.alert.to_numpy()[poor].mean() if poor.any() else np.nan,
                          "False alerts": d.alert.to_numpy()[~poor].mean() if (~poor).any() else np.nan})
    # truth_pm is aligned with P (one value per prediction row)
    rows = {m: one(d, t[P.index.get_indexer(d.index)], poor[P.index.get_indexer(d.index)]) for m, d in P.groupby("model", sort=False)}
    out = pd.DataFrame(rows).T
    out.index = out.index.map(label)
    return out


def chip(name, big=False):
    dark = name in ("Moderate", "Satisfactory")
    return f'<span class="{"catbig" if big else "cat"}" style="background:{be.COLOR[name]};color:{"#111" if dark else "#fff"}">{name}</span>'


def label(m):
    return {be.ENSEMBLE_NAME: "Ensemble"}.get(m, m)


def prob_bar(p: pd.Series, title: str):
    """Horizontal stacked bar of the six class probabilities."""
    fig = go.Figure()
    for n in be.NAMES:
        v = float(p[f"p_{n}"])
        fig.add_bar(x=[v], y=[""], orientation="h", name=n, marker_color=be.COLOR[n],
                    text=[f"{v:.0%}" if v >= 0.06 else ""], textposition="inside", insidetextanchor="middle",
                    hovertemplate=f"{n}: %{{x:.1%}}<extra></extra>")
    fig.update_layout(barmode="stack", height=150, margin=dict(l=10, r=10, t=30, b=10), title=dict(text=title, font=dict(size=13)),
                      xaxis=dict(range=[0, 1], tickformat=".0%"), legend=dict(orientation="h", y=-0.9, traceorder="normal"), showlegend=True)
    return fig


def category_axis(fig, title="CPCB category"):
    for i, n in enumerate(be.NAMES):
        fig.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor=be.COLOR[n], opacity=0.10, line_width=0, layer="below")
    fig.update_yaxes(tickvals=list(range(be.K)), ticktext=be.NAMES, range=[-0.5, be.K - 0.5], title=title)
    return fig


# ------------------------------------------------------------------------------------------ sidebar
try:
    M = models()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
ST = stations()
st.sidebar.title("🌫️ Air-quality category")
st.sidebar.caption("CPCB category 24 hours ahead · CPCB stations · IST")
cities = sorted(ST.City.unique())
city = st.sidebar.selectbox("City", cities, index=cities.index("Delhi") if "Delhi" in cities else 0)
opts = ST[ST.City == city].sort_values("StationName").index.tolist()
sid = st.sidebar.selectbox("Monitoring station", opts, format_func=lambda s: f"{ST.loc[s, 'StationName']} ({s})")
info = ST.loc[sid]
rows = station_rows(sid)
days = sorted(rows.datetime.dt.date.unique())
default_day = pd.Timestamp("2019-11-04").date()
day = st.sidebar.date_input("Prediction issued on", value=default_day if default_day in days else days[-1], min_value=days[0], max_value=days[-1])
hours = sorted(rows.loc[rows.datetime.dt.date == day, "datetime"].dt.hour.unique())
if not hours:
    st.sidebar.warning("No data for this station on that day (sensor outage). Pick another date.")
    st.stop()
hour = st.sidebar.select_slider("Issue hour", options=hours, value=9 if 9 in hours else hours[0], format_func=lambda h: f"{h:02d}:00")
main_model = st.sidebar.selectbox("Model for details", be.ORDER + [be.ENSEMBLE_NAME], index=be.ORDER.index("LightGBM"),
                                  help="LightGBM had the highest 2019 validation PR-AUC for 'Poor or worse', the criterion used to pick "
                                       "the reference classifier (never the test set).")
st.sidebar.divider()
st.sidebar.markdown(f"**{info.StationName}**  \n{info.City}, {info.State}  \n{info.latitude:.3f}° N, {info.longitude:.3f}° E")
if not info.in_train:
    st.sidebar.warning("New station: no training data from this station. Its predictions test generalisation.")
st.sidebar.caption("Hours are from 2019 – Jun 2020, after the training period (2015–18). The observed category is shown only after the "
                   "prediction, for checking.")

issue = pd.Timestamp(day) + pd.Timedelta(hours=int(hour))
row = rows[rows.datetime == issue]
target = issue + be.HORIZON
truth_pm = float(row.target_pm25_t24.iloc[0])
truth = be.category(truth_pm)
P = be.predict_table(M, row)
main = P[P.model == main_model].iloc[0]

st.title(f"{info.StationName}")
st.caption(f"{info.City}, {info.State} · archive tabs: prediction issued {issue:%a %d %b %Y, %H:%M} IST for **{target:%a %d %b %Y, %H:%M} IST**")

tab_live, tab_fc, tab_tl, tab_why, tab_wi, tab_map, tab_perf, tab_about = st.tabs(
    ["🔴 Live prediction", "Prediction", "Timeline", "Why this prediction?", "What-if", "Map", "Model performance", "About"])

# --------------------------------------------------------------------------------------------- live
with tab_live:
    st.subheader(f"Live: the category for each of the next 24 hours at {info.StationName}")
    st.caption("Fetches the last 8 days from public APIs right now, rebuilds the 80 inputs with the same stage-1/2 code used for "
               "training, and runs the trained classifiers. The date and hour in the sidebar apply to the archive tabs, not to this one.")
    c1, c2, c3 = st.columns([1.2, 1, 1])
    map_key = c1.text_input("NASA FIRMS MAP_KEY (optional, for fire features)", value=os.environ.get("FIRMS_MAP_KEY", ""), type="password",
                            help="Free key from firms.modaps.eosdis.nasa.gov/api/map_key. Without it the fire inputs are 0, "
                                 "which under-predicts during the Oct-Nov crop-burning season.")
    measured = c2.number_input("Measured PM2.5 now (optional, µg/m³)", min_value=0.0, max_value=2000.0, value=0.0, step=1.0,
                               help="The station's latest CPCB reading (e.g. from the CPCB/SAMEER portal). Anchors the modelled "
                                    "pollution history to the real sensor level. 0 = do not anchor.")
    live_models = c3.multiselect("Models to show", ALL_MODELS, default=["LightGBM", be.ENSEMBLE_NAME, "Persistence"], key="live_models")
    if st.button("Fetch live data and predict", type="primary"):
        st.session_state["live_req"] = (sid, map_key, float(measured))
    req = st.session_state.get("live_req")
    if not req or req[0] != sid:
        st.info("Press the button to fetch live data for this station (needs internet; about 5 seconds).")
    else:
        try:
            L = live_build(*req)
        except Exception as exc:  # network / API problems must not break the rest of the app
            st.error(f"Live data unavailable: {exc}. The archive tabs work offline.")
            L = None
        if L is not None:
            Pl = be.predict_table(M, L["features"])
            Pl["target"] = L["features"].target_datetime.to_numpy()[Pl.row]
            nxt = Pl[Pl.model == main_model].sort_values("target")
            last = nxt.iloc[-1]
            worst = nxt.loc[nxt.cat_index.idxmax()]
            a, b, c = st.columns([1.3, 1, 1])
            with a:
                st.markdown(f'<div class="muted">{label(main_model)} · category at {last.target:%a %d %b %H:%M} IST (same hour tomorrow)</div>'
                            f'{chip(last.category, big=True)}<div class="muted" style="margin-top:.4rem">{be.HEALTH[last.category]} '
                            f'({last.confidence:.0%} probability)</div>', unsafe_allow_html=True)
            with b:
                st.markdown(f'<div class="muted">Worst category in the next 24 h</div>{chip(worst.category)}'
                            f'<div class="muted">at {worst.target:%a %d %b, %H:%M} IST</div>', unsafe_allow_html=True)
            with c:
                st.metric("Hours flagged 'Poor or worse'", f"{int(nxt.alert.sum())} of {len(nxt)}")
                st.markdown("🚨 **Issue early warning**" if bool(nxt.alert.any()) else "✅ No alert in the next 24 h")
            fig = go.Figure()
            for m in live_models:
                d = Pl[Pl.model == m].sort_values("target")
                fig.add_scatter(x=d.target, y=d.cat_index, name=label(m), mode="lines+markers", line_shape="hv", marker=dict(size=5),
                                line=dict(color=be.MODEL_COLOR.get(m, "#888"), width=2, dash="dot" if m == "Persistence" else "solid"),
                                customdata=d.category, hovertemplate="%{x|%a %H:%M}: %{customdata}<extra>" + label(m) + "</extra>")
            category_axis(fig).update_layout(height=380, xaxis_title="Target hour (IST)", margin=dict(l=10, r=10, t=20, b=10),
                                             legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, use_container_width=True)
            fig = go.Figure()
            for m in [m for m in live_models if m != "Persistence"]:
                d = Pl[Pl.model == m].sort_values("target")
                fig.add_scatter(x=d.target, y=d.p_poor, name=label(m), mode="lines+markers", marker=dict(size=4),
                                line=dict(color=be.MODEL_COLOR.get(m, "#888"), width=2))
            thr = float(nxt.threshold.iloc[0])
            fig.add_hline(y=thr, line_dash="dash", line_color="#c00000", annotation_text=f"{label(main_model)} alert threshold {thr:.2f}")
            fig.update_layout(height=260, yaxis=dict(range=[0, 1], tickformat=".0%", title="P(Poor or worse)"), xaxis_title="Target hour (IST)",
                              margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, use_container_width=True)
            tab = Pl[Pl.model.isin(live_models)].pivot_table(index="target", columns="model", values="category", aggfunc="first")
            tab.columns = [label(c) for c in tab.columns]
            tab.insert(0, f"P(Poor or worse), {label(main_model)}", nxt.set_index("target").p_poor.map(lambda v: f"{v:.0%}"))
            tab.index = tab.index.strftime("%a %d %b %H:%M")
            with st.expander("Hour-by-hour category table", expanded=False):
                st.dataframe(tab, use_container_width=True)
            st.download_button("Download the 24-hour prediction (CSV)",
                               Pl.drop(columns=["row", "cat_index"]).to_csv(index=False), f"live_category_{sid}_{L['issue']:%Y%m%d%H}.csv", "text/csv")
            with st.expander("Data sources and how much to trust this", expanded=True):
                st.markdown(f"""
* **Issued {L['issue']:%a %d %b %Y, %H:%M} IST.** Each prediction uses only data up to its own issue hour; API values after "now" are discarded.
* **Pollution inputs:** Open-Meteo air-quality API (Copernicus **CAMS** model, ~40 km grid). This is a *model estimate*, not this station's
  sensor. The classifiers were trained on CPCB sensor readings, so treat live predictions as **indicative**. For better results, enter the
  station's current measured PM2.5 above (anchoring).
* **Weather:** Open-Meteo forecast API (same variables and units as the ERA5 training data).
* **Fires:** NASA FIRMS VIIRS near-real-time ({L['fires_used']:,} detections used). Without a MAP_KEY, fire inputs are 0.
* **Not available live:** NO, NOx, NH3, benzene and toluene. They are treated as missing, exactly like stations without those sensors in training.
* {' · '.join(L['notes'])}
""")

# --------------------------------------------------------------------------------------- prediction
with tab_fc:
    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        st.markdown(f'<div class="muted">{label(main_model)}: predicted CPCB category at the target hour</div>'
                    f'{chip(main.category, big=True)}', unsafe_allow_html=True)
        st.markdown(f'<div class="muted" style="margin-top:.5rem">{be.HEALTH[main.category]}</div>', unsafe_allow_html=True)
    with c2:
        st.metric("Probability of 'Poor or worse'", f"{main.p_poor:.0%}")
        st.markdown(("🚨 **Early warning: issue alert**" if bool(main.alert) else "✅ No alert") +
                    f'<div class="muted">Alert when the probability reaches {main.threshold:.2f}, the threshold chosen on 2019 (max F1).</div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="muted">Observed category (for checking)</div>' + chip(truth["name"]), unsafe_allow_html=True)
        ok = main.category == truth["name"]
        st.markdown(("✅ correct" if ok else f"❌ off by {abs(main.cat_index - truth['index'])} categor"
                     + ("y" if abs(main.cat_index - truth["index"]) == 1 else "ies")), unsafe_allow_html=True)
    st.plotly_chart(prob_bar(main, f"{label(main_model)}: probability of each category"), use_container_width=True)
    st.subheader("All models for this hour")
    fig = go.Figure()
    for n in be.NAMES:
        t = P[P.model != "Persistence"]
        fig.add_bar(y=t.model.map(label), x=t[f"p_{n}"], orientation="h", name=n, marker_color=be.COLOR[n],
                    hovertemplate=f"{n}: %{{x:.1%}}<extra></extra>")
    fig.update_layout(barmode="stack", height=360, xaxis=dict(range=[0, 1], tickformat=".0%", title="Probability of each category"),
                      yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08, traceorder="normal"))
    st.plotly_chart(fig, use_container_width=True)
    t = P.copy()
    t["model"] = t.model.map(label)
    t["Correct?"] = np.where(t.category == truth["name"], "yes", "no")
    t["alert"] = t.alert.map({True: "yes", False: "no"})
    show = t[["model", "category", "confidence", "p_poor", "alert", "Correct?"]].rename(columns={
        "model": "Model", "category": "Predicted category", "confidence": "Probability of that category", "p_poor": "P(Poor or worse)",
        "alert": "Alert"})
    st.dataframe(show.style.format({"Probability of that category": "{:.0%}", "P(Poor or worse)": "{:.0%}"}, na_rep="—"),
                 hide_index=True, use_container_width=True)
    st.caption("Persistence = 'tomorrow's category at this hour equals today's', the baseline every model must beat. "
               "Ensemble = mean probabilities of the three best families.")

# ----------------------------------------------------------------------------------------- timeline
with tab_tl:
    st.subheader("Predicted vs observed category around this date")
    c1, c2 = st.columns([1, 2])
    span = c1.radio("Window", ["7 days", "14 days", "30 days"], index=1, horizontal=True)
    chosen = c2.multiselect("Models", ALL_MODELS, default=[main_model, "Persistence"])
    n = int(span.split()[0])
    w = rows[(rows.datetime >= issue - pd.Timedelta(days=n // 2)) & (rows.datetime < issue + pd.Timedelta(days=n - n // 2))].reset_index(drop=True)
    PT = be.predict_table(M, w)
    PT["target"] = w.target_datetime.to_numpy()[PT.row]
    fig = go.Figure()
    fig.add_scatter(x=w.target_datetime, y=be.category_index(w.target_pm25_t24), name="Observed", line_shape="hv", line=dict(color="#111", width=2.2))
    for m in chosen:
        d = PT[PT.model == m]
        fig.add_scatter(x=d.target, y=d.cat_index, name=label(m), line_shape="hv",
                        line=dict(color=be.MODEL_COLOR.get(m, "#888"), width=1.5, dash="dot" if m == "Persistence" else "solid"))
    fig.add_vline(x=target, line_color="#888", line_dash="dash")
    category_axis(fig).update_layout(height=400, xaxis_title="Target time (IST)", margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    fig = go.Figure()
    poor = w.target_pm25_t24.to_numpy() > be.POOR
    fig.add_bar(x=w.target_datetime, y=poor.astype(float), marker_color="rgba(255,0,0,.15)", name="Observed Poor or worse", width=3_600_000)
    for m in [m for m in chosen if m != "Persistence"]:
        d = PT[PT.model == m]
        fig.add_scatter(x=d.target, y=d.p_poor, name=f"{label(m)} P(Poor)", line=dict(color=be.MODEL_COLOR.get(m, "#888"), width=1.5))
    fig.update_layout(height=250, yaxis=dict(range=[0, 1], tickformat=".0%", title="P(Poor or worse)"), bargap=0,
                      margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig, use_container_width=True)
    sc = scorecard(PT, w.target_pm25_t24.to_numpy()[PT.row])
    st.dataframe(sc.sort_values("Category accuracy", ascending=False).style.format("{:.0%}", na_rep="—"), use_container_width=True)
    st.caption(f"{len(w)} hourly predictions in the window; gaps are hours without a measured target. Shaded bars = hours that were actually "
               "Poor or worse. 'Poor hours caught' and 'False alerts' use each model's 2019 alert threshold.")

# ------------------------------------------------------------------------------------------ explain
with tab_why:
    name = main_model if main_model in be.ORDER and main_model != "AdaBoost" else "LightGBM"
    if name != main_model:
        st.info(f"SHAP explanations are not available for {label(main_model)}; showing {name}.")
    est = M[name]["cls"]
    E, unit = be.explain(explainer(name), est, row)
    base = be.base_value(explainer(name))
    total = base + E.contribution.sum()
    p_name = float(P[P.model == name].p_poor.iloc[0])
    st.subheader(f"What pushed {name}'s probability of 'Poor or worse' to {p_name:.0%}")
    st.caption(f"SHAP contributions in **{unit}** units for the binary classifier. Start from the model's average output ({base:.2f}); each "
               f"bar adds or removes {unit}. The bars sum to the model's output ({total:.2f}"
               + (f", i.e. probability {p_name:.0%})." if unit == "log-odds" else ")."))
    E["text"] = [f"{c:+.2f}" for c in E.contribution]
    E["name"] = [f if g == "other" else f"{f} = {v:,.1f}" for f, v, g in zip(E.feature, E.value, E.group)]
    fig = go.Figure(go.Waterfall(orientation="h", y=["average output", *E.name, "this prediction"], x=[base, *E.contribution, 0],
                                 measure=["absolute", *["relative"] * len(E), "total"], text=[f"{base:.2f}", *E.text, f"{total:.2f}"],
                                 increasing=dict(marker_color="#ec4647"), decreasing=dict(marker_color="#257de0"), totals=dict(marker_color="#444")))
    fig.update_layout(height=520, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title=f"{unit} of 'Poor or worse' (red pushes towards an alert)")
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("What these inputs mean"):
        st.dataframe(E[["feature", "value", "contribution", "description"]].rename(columns={"contribution": unit}),
                     hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------------------- what-if
with tab_wi:
    st.subheader("What if the conditions were different?")
    st.caption("Change a driver and every classifier re-predicts. Linked inputs stay consistent (ventilation = BLH × wind; fire counts scale together).")
    r0 = row.iloc[0]
    changes = {}
    cols = st.columns(3)
    for i, (f, (lab, unit_)) in enumerate(be.WHAT_IF.items()):
        v = float(r0[f])
        lo, hi = (0.0, max(50.0, v * 3)) if f not in ("met_t2m", "met_rh") else ((0.0, 100.0) if f == "met_rh" else (0.0, 45.0))
        step = 1.0 if hi > 20 else 0.1
        new = cols[i % 3].slider(f"{lab} ({unit_})", float(lo), float(hi), float(np.clip(v, lo, hi)), step=step, key=f"wi_{f}")
        if abs(new - v) > 1e-9:
            changes[f] = new
    W = be.what_if(M, row, changes)
    W["model"] = W.model.map(label)
    Wm = W[W.model != "Persistence"]
    fig = go.Figure()
    fig.add_bar(y=Wm.model, x=Wm.p_poor_now, orientation="h", name="as observed", marker_color="#c9c9c9")
    fig.add_bar(y=Wm.model, x=Wm.p_poor_what_if, orientation="h", name="what-if", marker_color="#257de0")
    fig.update_layout(barmode="group", height=400, yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 1], tickformat=".0%", title="P(Poor or worse)"),
                      margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.06))
    st.plotly_chart(fig, use_container_width=True)
    yn = {True: "yes", False: "no"}
    st.dataframe(W.assign(alert_now=W.alert_now.map(yn), alert_what_if=W.alert_what_if.map(yn)).rename(columns={
        "model": "Model", "category_now": "Category now", "category_what_if": "What-if category", "p_poor_now": "P(Poor) now",
        "p_poor_what_if": "What-if P(Poor)", "alert_now": "Alert now", "alert_what_if": "What-if alert"})
        .style.format({"P(Poor) now": "{:.0%}", "What-if P(Poor)": "{:.0%}"}, na_rep="—"), hide_index=True, use_container_width=True)
    if not changes:
        st.caption("Move a slider to see the effect.")

# ------------------------------------------------------------------------------------------------ map
with tab_map:
    st.subheader(f"All stations: predicted category for {target:%d %b %Y %H:%M}")
    R = map_rows(issue)
    if R.empty:
        st.info("No stations reported at this hour.")
    else:
        mm = main_model if main_model in be.ORDER else "LightGBM"
        PR = be.predict_table({mm: M[mm]}, R)
        PR = PR[PR.model == mm].sort_values("row")
        R = R.assign(category=PR.category.to_numpy(), p_poor=PR.p_poor.to_numpy(),
                     observed=[be.category(v)["name"] for v in R.target_pm25_t24])
        R = R.join(ST[["StationName"]], on="StationId")
        fig = px.scatter_geo(R, lat="latitude", lon="longitude", color="category", category_orders={"category": be.NAMES},
                             color_discrete_map=be.COLOR, size=np.clip(R.p_poor, 0.05, 1) * 20,
                             hover_name="StationName", hover_data={"p_poor": ":.0%", "observed": True, "City": True,
                                                                   "latitude": False, "longitude": False},
                             labels={"p_poor": "P(Poor or worse)", "observed": "observed category", "category": "Predicted category"})
        fig.update_geos(scope="asia", lataxis_range=[6, 36], lonaxis_range=[67, 98], showcountries=True, countrycolor="#bbb",
                        showland=True, landcolor="#f6f6f4", showocean=True, oceancolor="#eaf2fb")
        fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)
        acc = np.mean(R.category == R.observed)
        st.caption(f"{len(R)} stations reporting · model: {mm} · colour = predicted category, marker size = P(Poor or worse) · "
                   f"{acc:.0%} of stations predicted in the right category at this hour. Works offline (no map tiles).")

# --------------------------------------------------------------------------------------- performance
with tab_perf:
    T = be.benchmark_tables()
    st.subheader("How good are the classifiers? (held-out Jan–Jun 2020 test)")
    if "binary" in T:
        st.markdown("**'Poor or worse' early warning (binary), with and without PCA**")
        b = T["binary"]
        b = b[b.split == "test"].drop(columns=["split"]).sort_values(["PCA", "PR_AUC"], ascending=[False, False])
        st.dataframe(b.style.format({k: "{:.3f}" for k in ["threshold", "precision", "recall", "F1", "PR_AUC", "ROC_AUC", "Brier", "accuracy",
                                                           "alert_rate"]}, na_rep="—"), hide_index=True, use_container_width=True)
        st.caption("Threshold chosen on 2019 (max F1) and applied unchanged to 2020. PR-AUC and ROC-AUC are threshold-free. "
                   "Accuracy alone misleads: always answering 'not Poor' already scores about 83 %.")
    if "multiclass" in T:
        st.markdown("**Six-class CPCB category, with and without PCA**")
        m = T["multiclass"]
        m = m[(m.split == "test") & (m.subset == "all")].drop(columns=["split", "subset", "n"])
        m["pca"] = m.pca.map({True: "with PCA", False: "without PCA"})
        m.loc[m.model.isin(["Persistence", "Seasonal median"]), "pca"] = "--"
        st.dataframe(m.sort_values("macro_F1", ascending=False).style.format(
            {k: "{:.3f}" for k in ["accuracy", "macro_F1", "weighted_F1", "kappa_quadratic", "within_one", "poor_or_worse_recall",
                                   "poor_or_worse_precision"]}), hide_index=True, use_container_width=True)
    figs = [("3_ModelAnalysis", "cls_pca_comparison.png"), ("3_ModelAnalysis", "cls_pr_roc.png"), ("3_ModelAnalysis", "cls_confusion.png"),
            ("3_ModelAnalysis", "cls_threshold.png"), ("3_ModelAnalysis", "cls_calibration.png"), ("3_ModelAnalysis", "cls_alert_by_band.png"),
            ("4_AdditionalAnalysis", "classification/cls_errors_season.png"), ("4_AdditionalAnalysis", "classification/cls_errors_change_hour.png")]
    for folder, f in figs:
        path = be.ROOT / folder / "results" / "figures" / f
        if path.exists():
            st.image(str(path), use_container_width=True)
    st.markdown(f"**This station's record (all held-out hours)**")
    rec = station_record(sid)
    st.dataframe(rec.sort_values("Category accuracy", ascending=False).style.format("{:.0%}", na_rep="—"), use_container_width=True)
    st.caption(f"Over {len(rows):,} held-out hours at this station.")

# ---------------------------------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
### What this is
A one-day-ahead **classification** of air quality at CPCB monitoring stations: for the hour 24 hours after the prediction is issued, the
classifiers predict the **CPCB PM2.5 category** (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) and the probability that the hour is
**"Poor" or worse (PM2.5 > 90 µg/m³)**, which drives the early warning. It is the front end of the project pipeline:

1. **Stage 1:** cleaning of raw CPCB data and causal gap filling.
2. **Stage 2:** 80 features from CPCB, ERA5 weather, NASA FIRMS fires and the calendar, all available at prediction time.
3. **Stage 3:** seven classifier families trained on 2015–18, tuned on 2019 and tested on 2020, with and without PCA.
4. **Stage 4:** error analysis of the classifiers.

### Reading the screen
* **Predicted category:** the most probable of the six classes from the direct six-class classifier. The bar shows all six probabilities.
* **P(Poor or worse) and the alert:** from a separate binary classifier; the alert threshold was chosen on 2019 to maximise F1.
* **Observed category:** shown only after the prediction, to check it. These hours come from 2019–2020, which no model was trained on.
* **Why this prediction?:** SHAP contributions to the binary classifier's output.

### Limits
* The categories use the CPCB PM2.5 breakpoints applied to the hourly value (the official AQI uses 24-hour averages of several pollutants).
* ERA5 weather is used as a stand-in for real-time weather observations.
* "Poor" (90–120 µg/m³) is a narrow band and is the hardest class: hours there are often predicted as Moderate or Very Poor.
* The classifiers add little over persistence at stations they have never seen and during the 2020 lockdown.
""")
    st.caption("Category colours and health statements: CPCB National Air Quality Index.")
