"""PM2.5 early-warning dashboard - one day ahead, for CPCB stations.

Run:  streamlit run 5/app.py      (from the repository root, project venv)
Every number on screen is computed live by the trained stage-3 models from the stage-2 features of the
chosen station-hour. Data are held-out hours (2019 - Jun 2020) that no model was trained on.
"""
from pathlib import Path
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

st.set_page_config(page_title="PM2.5 Forecast", page_icon="🌫️", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1280px}
.cat{display:inline-block;padding:.25rem .7rem;border-radius:999px;font-weight:600;font-size:.95rem;border:1px solid rgba(0,0,0,.15)}
.big{font-size:2.6rem;font-weight:700;line-height:1.1}
.muted{color:#6b7280;font-size:.88rem}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------- cached data
@st.cache_resource(show_spinner="Loading the seven trained models…")
def models():
    return be.load_models()


@st.cache_resource(show_spinner="Preparing the explainer…")
def explainer(name):
    return be.make_explainer(models()[name]["reg"])


@st.cache_data(show_spinner=False)
def stations():
    return be.stations()


@st.cache_data(show_spinner="Loading station history…", max_entries=12)
def station_rows(sid):
    return be.station_rows(sid)


@st.cache_data(ttl=1800, show_spinner="Fetching live air-quality, weather and fire data…", max_entries=16)
def live_build(sid, map_key, measured):
    return live.build(sid, map_key or None, measured if measured and measured > 0 else None)


@st.cache_data(show_spinner="Forecasting every station…", max_entries=24)
def map_rows(issue):
    return be.rows_at(issue)


@st.cache_data(show_spinner="Scoring this station's history…", max_entries=12)
def station_record(sid):
    r = station_rows(sid)
    fa = be.forecast_table(models(), r)
    fa["truth"] = r.target_pm25_t24.to_numpy()[fa.row]
    rec = fa.groupby("model").apply(lambda d: np.mean(np.abs(d.forecast - d.truth)), include_groups=False).sort_values()
    rec.index = rec.index.map(label)
    return rec


def chip(name):
    c = next(x for x in be.CATEGORIES if x[1] == name)
    dark = name in ("Moderate", "Satisfactory")
    return f'<span class="cat" style="background:{c[2]};color:{"#111" if dark else "#fff"}">{name}</span>'


def label(m):
    return {"Ensemble (RF+GB+LGBM)": "Ensemble"}.get(m, m)


# ------------------------------------------------------------------------------------------ sidebar
try:
    M = models()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
ST = stations()
st.sidebar.title("🌫️ PM2.5 forecast")
st.sidebar.caption("24 hours ahead · CPCB stations · IST")
cities = sorted(ST.City.unique())
city = st.sidebar.selectbox("City", cities, index=cities.index("Delhi") if "Delhi" in cities else 0)
opts = ST[ST.City == city].sort_values("StationName").index.tolist()
sid = st.sidebar.selectbox("Monitoring station", opts, format_func=lambda s: f"{ST.loc[s, 'StationName']} ({s})")
info = ST.loc[sid]
rows = station_rows(sid)
days = sorted(rows.datetime.dt.date.unique())
default_day = pd.Timestamp("2019-11-04").date()
day = st.sidebar.date_input("Forecast issued on", value=default_day if default_day in days else days[-1], min_value=days[0], max_value=days[-1])
hours = sorted(rows.loc[rows.datetime.dt.date == day, "datetime"].dt.hour.unique())
if not hours:
    st.sidebar.warning("No data for this station on that day (sensor outage). Pick another date.")
    st.stop()
hour = st.sidebar.select_slider("Issue hour", options=hours, value=9 if 9 in hours else hours[0], format_func=lambda h: f"{h:02d}:00")
main_model = st.sidebar.selectbox("Model for details", be.ORDER + ["Ensemble (RF+GB+LGBM)"], index=be.ORDER.index("RandomForest"),
                                  help="Random Forest had the lowest 2020 test error and was the only family to beat persistence in every unseen-city fold.")
st.sidebar.divider()
st.sidebar.markdown(f"**{info.StationName}**  \n{info.City}, {info.State}  \n{info.latitude:.3f}° N, {info.longitude:.3f}° E")
if not info.in_train:
    st.sidebar.warning("New station: no training data from this station. Its forecasts test generalisation.")
st.sidebar.caption("Hours are from 2019 – Jun 2020, after the training period (2015–18). Observed values are shown only after the forecast, for checking.")

issue = pd.Timestamp(day) + pd.Timedelta(hours=int(hour))
row = rows[rows.datetime == issue]
target = issue + be.HORIZON
truth = float(row.target_pm25_t24.iloc[0])
F = be.forecast_table(M, row)
main = F[F.model == main_model].iloc[0]

st.title(f"{info.StationName}")
st.caption(f"{info.City}, {info.State} · archive tabs: forecast issued {issue:%a %d %b %Y, %H:%M} IST for **{target:%a %d %b %Y, %H:%M} IST**")

tab_live, tab_fc, tab_tl, tab_why, tab_wi, tab_map, tab_perf, tab_about = st.tabs(
    ["🔴 Live forecast", "Forecast", "Timeline", "Why this forecast?", "What-if", "Map", "Model performance", "About"])

# --------------------------------------------------------------------------------------------- live
with tab_live:
    st.subheader(f"Live: the next 24 hours at {info.StationName}")
    st.caption("Fetches the last 8 days from public APIs right now, rebuilds the 80 inputs with the same stage-1/2 code used for "
               "training, and runs the trained models. The date and hour in the sidebar apply to the archive tabs, not to this one.")
    c1, c2, c3 = st.columns([1.2, 1, 1])
    import os
    map_key = c1.text_input("NASA FIRMS MAP_KEY (optional, for fire features)", value=os.environ.get("FIRMS_MAP_KEY", ""), type="password",
                            help="Free key from firms.modaps.eosdis.nasa.gov/api/map_key. Without it the fire inputs are 0, "
                                 "which under-forecasts during the Oct-Nov crop-burning season.")
    measured = c2.number_input("Measured PM2.5 now (optional, µg/m³)", min_value=0.0, max_value=2000.0, value=0.0, step=1.0,
                               help="The station's latest CPCB reading (e.g. from the CPCB/SAMEER portal). Anchors the modelled "
                                    "pollution history to the real sensor level. 0 = do not anchor.")
    live_models = c3.multiselect("Models to show", be.ORDER + ["Ensemble (RF+GB+LGBM)", "Persistence"],
                                 default=["RandomForest", "Ensemble (RF+GB+LGBM)", "Persistence"], key="live_models")
    if st.button("Fetch live data and forecast", type="primary"):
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
            Fl = be.forecast_table(M, L["features"])
            Fl["target"] = L["features"].target_datetime.to_numpy()[Fl.row]
            nxt = Fl[Fl.model == (main_model if main_model in set(Fl.model) else "RandomForest")].sort_values("target")
            last = nxt.iloc[-1]
            peak = nxt.loc[nxt.forecast.idxmax()]
            cat_l = be.category(last.forecast)
            a, b, c = st.columns([1.3, 1, 1])
            with a:
                st.markdown(f'<div class="muted">{label(main_model)} · PM2.5 at {last.target:%a %d %b %H:%M} IST (same hour tomorrow)</div>'
                            f'<div class="big">{last.forecast:.0f} µg/m³</div>{chip(cat_l["name"])}'
                            f'<div class="muted" style="margin-top:.4rem">{cat_l["health"]}</div>', unsafe_allow_html=True)
            with b:
                st.metric("Peak in the next 24 h", f"{peak.forecast:.0f} µg/m³", help=f"at {peak.target:%a %H:%M}")
                st.caption(f"at {peak.target:%a %d %b, %H:%M} IST · {chip(be.category(peak.forecast)['name'])}", unsafe_allow_html=True)
            with c:
                n_poor = int((nxt.forecast > 90).sum())
                st.metric("Hours forecast 'Poor or worse'", f"{n_poor} of {len(nxt)}")
                st.markdown("🚨 **Issue early warning**" if bool(nxt.alert_from_forecast.any()) else "✅ No alert in the next 24 h")
            H = L["history"]
            fig = go.Figure()
            for lo, hi, name in [(0, 30, "Good"), (30, 60, "Satisfactory"), (60, 90, "Moderate"), (90, 120, "Poor"), (120, 250, "Very Poor"), (250, 2000, "Severe")]:
                fig.add_hrect(y0=lo, y1=hi, fillcolor=next(x[2] for x in be.CATEGORIES if x[1] == name), opacity=0.08, line_width=0, layer="below")
            fig.add_scatter(x=H.Datetime, y=H.pm25, name="PM2.5 so far (CAMS model" + (", anchored)" if req[2] > 0 else ")"),
                            line=dict(color="#111", width=1.6))
            for m in live_models:
                d = Fl[Fl.model == m].sort_values("target")
                fig.add_scatter(x=d.target, y=d.forecast, name=f"{label(m)} forecast", mode="lines+markers", marker=dict(size=4),
                                line=dict(color=be.MODEL_COLOR.get(m, "#888"), width=2, dash="dot" if m == "Persistence" else "solid"))
            fig.add_vline(x=L["issue"], line_dash="dash", line_color="#888")
            fig.add_annotation(x=L["issue"], y=1, yref="paper", text="now", showarrow=False, yshift=8, font=dict(color="#666"))
            ymax = max(H.pm25.max(), Fl[Fl.model.isin(live_models)].forecast.max()) * 1.1
            fig.update_layout(height=440, yaxis=dict(range=[0, ymax], title="PM2.5 (µg/m³)"), xaxis_title="Time (IST)",
                              margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, use_container_width=True)
            tab = Fl[Fl.model.isin(live_models)].pivot_table(index="target", columns="model", values="forecast").round(0)
            tab.columns = [label(c) for c in tab.columns]
            tab.insert(0, "Category", nxt.set_index("target").category)
            tab.insert(1, "P(Poor)", nxt.set_index("target").p_poor.map(lambda v: "—" if pd.isna(v) else f"{v:.0%}"))
            tab.index = tab.index.strftime("%a %d %b %H:%M")
            with st.expander("Hour-by-hour forecast table", expanded=False):
                st.dataframe(tab, use_container_width=True)
            st.download_button("Download the 24-hour forecast (CSV)", Fl.drop(columns="row").to_csv(index=False),
                               f"live_forecast_{sid}_{L['issue']:%Y%m%d%H}.csv", "text/csv")
            W = L["weather"]
            W = W[W.Datetime > L["issue"] - pd.Timedelta(days=2)]
            w1, w2 = st.columns(2)
            w1.plotly_chart(px.line(W, x="Datetime", y="ws", labels={"ws": "wind speed (m/s)", "Datetime": ""}, height=220)
                            .update_layout(margin=dict(l=10, r=10, t=10, b=10)), use_container_width=True)
            w2.plotly_chart(px.line(W, x="Datetime", y="blh", labels={"blh": "boundary-layer height (m)", "Datetime": ""}, height=220)
                            .update_layout(margin=dict(l=10, r=10, t=10, b=10)), use_container_width=True)
            with st.expander("Data sources and how much to trust this", expanded=True):
                st.markdown(f"""
* **Issued {L['issue']:%a %d %b %Y, %H:%M} IST.** Each forecast uses only data up to its own issue hour; API values after "now" are discarded.
* **Pollution:** Open-Meteo air-quality API (Copernicus **CAMS** model, ~40 km grid). This is a *model estimate*, not this station's sensor.
  The forecasting models were trained on CPCB sensor readings, so treat live forecasts as **indicative**. For better results, enter the
  station's current measured PM2.5 above (anchoring).
* **Weather:** Open-Meteo forecast API (same variables and units as the ERA5 training data).
* **Fires:** NASA FIRMS VIIRS near-real-time ({L['fires_used']:,} detections used). Without a MAP_KEY, fire inputs are 0.
* **Not available live:** NO, NOx, NH3, benzene and toluene. They are treated as missing, exactly like stations without those sensors in training.
* {' · '.join(L['notes'])}
""")

# ----------------------------------------------------------------------------------------- forecast
with tab_fc:
    cat = be.category(main.forecast)
    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        st.markdown(f'<div class="muted">{label(main_model)} forecast, PM2.5 at the target hour</div>'
                    f'<div class="big">{main.forecast:.0f} µg/m³</div>{chip(cat["name"])}', unsafe_allow_html=True)
        st.markdown(f'<div class="muted" style="margin-top:.5rem">{cat["health"]}</div>', unsafe_allow_html=True)
    with c2:
        alert = bool(main.alert_from_forecast) or (not pd.isna(main.alert_direct) and bool(main.alert_direct))
        p = main.p_poor
        st.metric("Probability of 'Poor or worse' (> 90)", "—" if pd.isna(p) else f"{p:.0%}")
        st.markdown(("🚨 **Early warning: issue alert**" if alert else "✅ No alert") +
                    '<div class="muted">Alert if the forecast or the classifier crosses its threshold (tuned on 2019).</div>', unsafe_allow_html=True)
    with c3:
        st.metric("Observed (for checking)", f"{truth:.0f} µg/m³", delta=f"{main.forecast - truth:+.0f} forecast error", delta_color="off")
        st.markdown(chip(be.category(truth)["name"]), unsafe_allow_html=True)
    st.subheader("All models for this hour")
    t = F.copy()
    t["error"] = t.forecast - truth
    t["model"] = t.model.map(label)
    fig = go.Figure()
    for hi, name, color, _ in be.CATEGORIES:
        lo = [0, 30, 60, 90, 120, 250][[c[1] for c in be.CATEGORIES].index(name)]
        fig.add_vrect(x0=lo, x1=min(hi, max(600, t.forecast.max() * 1.2, truth * 1.2)), fillcolor=color, opacity=0.15, line_width=0, layer="below")
    fig.add_bar(x=t.forecast, y=t.model, orientation="h",
                marker_color=[be.MODEL_COLOR.get(m, "#666") for m in F.model], text=[f"{v:.0f}" for v in t.forecast], textposition="outside")
    fig.add_vline(x=truth, line_dash="dash", line_color="#111", annotation_text=f"observed {truth:.0f}", annotation_position="top")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Forecast PM2.5 at t+24 (µg/m³); background = CPCB category",
                      yaxis=dict(autorange="reversed"), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    yn = lambda v: "—" if pd.isna(v) else ("yes" if bool(v) else "no")
    t["alert_from_forecast"] = t.alert_from_forecast.map(yn)
    t["alert_direct"] = t.alert_direct.map(yn)
    show = t[["model", "forecast", "category", "p_poor", "alert_from_forecast", "alert_direct", "error"]].rename(columns={
        "forecast": "Forecast µg/m³", "category": "Category", "p_poor": "P(Poor)", "alert_from_forecast": "Alert (forecast)",
        "alert_direct": "Alert (classifier)", "error": "Error vs observed"})
    st.dataframe(show.style.format({"Forecast µg/m³": "{:.1f}", "P(Poor)": "{:.0%}", "Error vs observed": "{:+.1f}"}, na_rep="—"),
                 hide_index=True, use_container_width=True)
    st.caption("Persistence = 'tomorrow at this hour equals now', the baseline every model must beat. Ensemble = mean of the three best families.")

# ----------------------------------------------------------------------------------------- timeline
with tab_tl:
    st.subheader("Forecast vs observed around this date")
    c1, c2 = st.columns([1, 2])
    span = c1.radio("Window", ["7 days", "14 days", "30 days"], index=1, horizontal=True)
    chosen = c2.multiselect("Models", be.ORDER + ["Ensemble (RF+GB+LGBM)", "Persistence"], default=[main_model, "Persistence"])
    n = int(span.split()[0])
    w = rows[(rows.datetime >= issue - pd.Timedelta(days=n // 2)) & (rows.datetime < issue + pd.Timedelta(days=n - n // 2))].reset_index(drop=True)
    FT = be.forecast_table(M, w)
    FT["target"] = w.target_datetime.to_numpy()[FT.row]
    fig = go.Figure()
    for lo, hi, name in [(0, 30, "Good"), (30, 60, "Satisfactory"), (60, 90, "Moderate"), (90, 120, "Poor"), (120, 250, "Very Poor"), (250, 2000, "Severe")]:
        color = next(c[2] for c in be.CATEGORIES if c[1] == name)
        fig.add_hrect(y0=lo, y1=hi, fillcolor=color, opacity=0.08, line_width=0, layer="below")
    fig.add_scatter(x=w.target_datetime, y=w.target_pm25_t24, name="Observed", line=dict(color="#111", width=2))
    for m in chosen:
        d = FT[FT.model == m]
        fig.add_scatter(x=d.target, y=d.forecast, name=label(m), line=dict(color=be.MODEL_COLOR.get(m, "#888"), width=1.6,
                                                                          dash="dot" if m == "Persistence" else "solid"))
    fig.add_vline(x=target, line_color="#888", line_dash="dash")
    ymax = max(w.target_pm25_t24.max(), FT.forecast.max()) * 1.08
    fig.update_layout(height=430, yaxis=dict(range=[0, ymax], title="PM2.5 (µg/m³)"), xaxis_title="Target time (IST)",
                      margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)
    acc = FT.assign(truth=w.target_pm25_t24.to_numpy()[FT.row]).groupby("model").apply(
        lambda d: pd.Series({"MAE µg/m³": np.mean(np.abs(d.forecast - d.truth)),
                             "Poor hours caught": np.mean(d.alert_from_forecast[d.truth > 90]) if (d.truth > 90).any() else np.nan,
                             "False alerts": np.mean(d.alert_from_forecast[d.truth <= 90]) if (d.truth <= 90).any() else np.nan}), include_groups=False)
    acc.index = acc.index.map(label)
    st.dataframe(acc.sort_values("MAE µg/m³").style.format({"MAE µg/m³": "{:.1f}", "Poor hours caught": "{:.0%}", "False alerts": "{:.0%}"}, na_rep="—"),
                 use_container_width=True)
    st.caption(f"{len(w)} hourly forecasts in the window; gaps are hours without a measured target. Alerts use the forecast threshold.")

# ------------------------------------------------------------------------------------------ explain
with tab_why:
    name = main_model if main_model in be.ORDER and main_model != "AdaBoost" else "LightGBM"
    if name != main_model:
        st.info(f"SHAP explanations are not available for {label(main_model)}; showing {name}.")
    E = be.explain(explainer(name), row)
    base = be.base_value(explainer(name))
    fc = float(F[F.model == name].forecast.iloc[0])
    st.subheader(f"What pushed the {name} forecast to {fc:.0f} µg/m³")
    st.caption(f"Start from the model's average forecast ({base:.0f} µg/m³); each bar adds or removes µg/m³. Contributions sum to the forecast (SHAP).")
    E["text"] = [f"{c:+.0f}" for c in E.contribution]
    E["name"] = [f if g == "other" else f"{f} = {v:,.1f}" for f, v, g in zip(E.feature, E.value, E.group)]
    fig = go.Figure(go.Waterfall(orientation="h", y=["average forecast", *E.name, "forecast"], x=[base, *E.contribution, 0],
                                 measure=["absolute", *["relative"] * len(E), "total"], text=[f"{base:.0f}", *E.text, f"{fc:.0f}"],
                                 increasing=dict(marker_color="#ec4647"), decreasing=dict(marker_color="#257de0"), totals=dict(marker_color="#444")))
    fig.update_layout(height=520, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=10, b=10), xaxis_title="µg/m³")
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("What these inputs mean"):
        st.dataframe(E[["feature", "value", "contribution", "description"]].rename(columns={"contribution": "µg/m³"}),
                     hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------------------- what-if
with tab_wi:
    st.subheader("What if the conditions were different?")
    st.caption("Change a driver and every model re-forecasts. Linked inputs stay consistent (ventilation = BLH × wind; fire counts scale together).")
    r0 = row.iloc[0]
    changes = {}
    cols = st.columns(3)
    for i, (f, (lab, unit)) in enumerate(be.WHAT_IF.items()):
        v = float(r0[f])
        lo, hi = (0.0, max(50.0, v * 3)) if f not in ("met_t2m", "met_rh") else ((0.0, 100.0) if f == "met_rh" else (0.0, 45.0))
        step = 1.0 if hi > 20 else 0.1
        new = cols[i % 3].slider(f"{lab} ({unit})", float(lo), float(hi), float(np.clip(v, lo, hi)), step=step, key=f"wi_{f}")
        if abs(new - v) > 1e-9:
            changes[f] = new
    W = be.what_if(M, row, changes)
    W["change"] = W.forecast_what_if - W.forecast_now
    W["model"] = W.model.map(label)
    fig = go.Figure()
    fig.add_bar(y=W.model, x=W.forecast_now, orientation="h", name="as observed", marker_color="#c9c9c9")
    fig.add_bar(y=W.model, x=W.forecast_what_if, orientation="h", name="what-if", marker_color="#257de0")
    fig.update_layout(barmode="group", height=420, yaxis=dict(autorange="reversed"), xaxis_title="Forecast PM2.5 (µg/m³)",
                      margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.06))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(W.rename(columns={"forecast_now": "Now", "forecast_what_if": "What-if", "category": "What-if category", "change": "Change"})
                 .style.format({"Now": "{:.1f}", "What-if": "{:.1f}", "Change": "{:+.1f}"}), hide_index=True, use_container_width=True)
    if not changes:
        st.caption("Move a slider to see the effect.")

# ------------------------------------------------------------------------------------------------ map
with tab_map:
    st.subheader(f"All stations: forecast for {target:%d %b %Y %H:%M}")
    R = map_rows(issue)
    if R.empty:
        st.info("No stations reported at this hour.")
    else:
        mm = main_model if main_model in be.ORDER else "RandomForest"
        X = R[be.features()]
        R = R.assign(forecast=np.maximum(M[mm]["reg"].predict(X), 0))
        R["category"] = R.forecast.map(lambda v: be.category(v)["name"])
        R = R.join(ST[["StationName"]], on="StationId")
        order = [c[1] for c in be.CATEGORIES]
        fig = px.scatter_geo(R, lat="latitude", lon="longitude", color="category", category_orders={"category": order},
                             color_discrete_map={c[1]: c[2] for c in be.CATEGORIES}, size=np.clip(R.forecast, 20, 400),
                             hover_name="StationName", hover_data={"forecast": ":.0f", "target_pm25_t24": ":.0f", "City": True,
                                                                   "latitude": False, "longitude": False},
                             labels={"forecast": "forecast µg/m³", "target_pm25_t24": "observed µg/m³", "category": "Forecast category"})
        fig.update_geos(scope="asia", lataxis_range=[6, 36], lonaxis_range=[67, 98], showcountries=True, countrycolor="#bbb",
                        showland=True, landcolor="#f6f6f4", showocean=True, oceancolor="#eaf2fb")
        fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"{len(R)} stations reporting · model: {mm} · marker size grows with the forecast. Works offline (no map tiles).")

# --------------------------------------------------------------------------------------- performance
with tab_perf:
    T = be.benchmark_tables()
    st.subheader("How good are the models? (held-out Jan–Jun 2020 test)")
    if "regression" in T:
        r = T["regression"]
        r = r[r.PCA == "without PCA"].drop(columns=["PCA", "n_inputs"]).sort_values("MAE")
        p = r.loc[r.model == "Persistence", "MAE"].iloc[0]
        r["vs persistence"] = (1 - r.MAE / p).map("{:+.1%}".format)
        r = r.rename(columns={"MAE_top5pct": "MAE worst 5 %", "MAE_top1pct": "MAE worst 1 %", "bias": "Bias", "R2": "R²"})
        st.dataframe(r.style.format({c: "{:.2f}" for c in ["MAE", "RMSE", "R²", "MAE worst 5 %", "MAE worst 1 %", "Bias"]}),
                     hide_index=True, use_container_width=True)
        st.caption("µg/m³. 'vs persistence' = MAE improvement over 'tomorrow = today'. Without PCA (PCA made every model worse).")
    if "classification" in T:
        st.markdown("**Early-warning alerts ('Poor or worse')**")
        c = T["classification"]
        st.dataframe(c.style.format({k: "{:.3f}" for k in ["precision", "recall", "F1", "F1_default_threshold", "PR_AUC",
                                                            "recall_very_poor", "recall_severe", "alert_rate", "threshold"]}),
                     hide_index=True, use_container_width=True)
    figs = [("3_ModelAnalysis", "model_comparison_mae.png"), ("3_ModelAnalysis", "classification_derived_vs_direct.png"),
            ("3_ModelAnalysis", "scenario_skill.png"), ("4_AdditionalAnalysis", "errors_season_band.png"),
            ("4_AdditionalAnalysis", "importance_families.png"), ("4_AdditionalAnalysis", "partial_dependence.png")]
    for folder, f in figs:
        path = be.ROOT / folder / "results" / "figures" / f
        if path.exists():
            st.image(str(path), use_container_width=True)
    # this station's own track record (from the replay hours)
    st.markdown(f"**This station's record ({label(main_model)}, all held-out hours)**")
    rec = station_record(sid)
    p_mae = rec.loc["Persistence"]
    st.bar_chart(rec.rename("MAE µg/m³"), horizontal=True)
    st.caption(f"Mean absolute error over {len(rows):,} held-out hours at this station; persistence: {p_mae:.1f} µg/m³.")

# ---------------------------------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
### What this is
A one-day-ahead PM2.5 forecast for CPCB monitoring stations, with an early warning when the hour is likely to be **"Poor" or worse
(PM2.5 > 90 µg/m³)**. It is the front end of the project pipeline:

1. **Stage 1:** cleaning of raw CPCB data and causal gap filling.
2. **Stage 2:** 80 features from CPCB, ERA5 weather, NASA FIRMS fires and the calendar, all available at forecast time.
3. **Stage 3:** seven model families trained on 2015–18, tuned on 2019 and tested on 2020.
4. **Stage 4:** ablation, error analysis and explainability.

### Reading the screen
* **Forecast:** PM2.5 for the same hour tomorrow. The CPCB category is for PM2.5 (24-hour breakpoints applied to the hourly value). Alerts use
  thresholds chosen on 2019.
* **Observed:** shown only after the forecast, to check it. These hours come from 2019–2020, which no model was trained on.
* **Why this forecast?:** SHAP contributions in µg/m³, starting from the model's average forecast.

### Limits
* This is a replay of held-out data, not a live feed. A live system would need the current CPCB, weather and fire feeds piped into the
  same stage-1 and stage-2 code.
* ERA5 weather is used as a stand-in for real-time weather observations.
* All models under-forecast the most extreme hours (the worst 1 %) and over-forecast very clean air.
* The models add little over persistence at stations they have never seen and during the 2020 lockdown.
""")
    st.caption("Category colours and health statements: CPCB National Air Quality Index.")
