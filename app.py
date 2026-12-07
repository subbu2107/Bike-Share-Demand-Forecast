"""Bike-share demand planner. Run:  streamlit run app.py
(first run:  python -m src.backtest  and  python -m src.validate)

Tabs
  1. Forecast and explanation  - the answer, what to do, and WHY in plain words (story + charts)
  2. Model comparison          - every approach tried
  3. What if the weather changes? - live what-if, scenario scoreboard, sensitivity map,
                                    hindsight check, and the technical trust checks
"""
import inspect
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import explain as E, features as F
from src.models import Baseline, interval

OUT, DATA = Path("outputs"), "data/hour.csv"
st.set_page_config(page_title="Bike-share demand planner", layout="wide")
st.markdown(
    "<style>html{font-size:17px} .block-container{padding-top:2rem}"
    ".story{border-left:6px solid #1f77b4;background:rgba(31,119,180,0.07);padding:10px 16px;border-radius:4px}"
    ".story p{margin:4px 0}"
    ".verdict{padding:12px 16px;border-radius:6px;margin:8px 0}"
    ".dayline{font-size:1.05rem;font-weight:700;color:#922B21;text-transform:uppercase;letter-spacing:.06em}"
    ".headline{font-size:1.9rem;font-weight:800;line-height:1.25;margin:4px 0 6px}"
    ".kcard{border-radius:14px;padding:16px 18px;color:#fff;min-height:150px;margin-bottom:10px}"
    ".kl{font-size:.95rem;font-weight:600;opacity:.92}"
    ".kv{font-size:2.2rem;font-weight:800;line-height:1.15;margin-top:6px}"
    ".ks{font-size:.95rem;opacity:.92;margin-top:4px}"
    ".banner{border-radius:12px;padding:14px 18px;background:#FFFFFF;color:#1d2733;border:1px solid #E5E7EB;border-left:6px solid #922B21;font-size:1.08rem;margin:4px 0 8px}.banner ul{margin:6px 0 0;padding-left:22px}"
    ".sec{font-size:1.55rem;font-weight:800;margin:34px 0 10px;padding-bottom:6px;border-bottom:2px solid #922B21}"
    ".act{display:flex;gap:14px;align-items:center;background:#F7F7F8;color:#1d2733;border-radius:12px;padding:12px 16px;margin:8px 0;font-size:1.05rem}"
    ".num{background:#922B21;color:#fff;border-radius:50%;min-width:34px;height:34px;display:flex;align-items:center;justify-content:center;font-weight:800}"
    ".reason{display:flex;gap:16px;align-items:center;background:#F7F7F8;color:#1d2733;border-radius:12px;padding:12px 16px;margin:8px 0}"
    ".pill{min-width:120px;text-align:center;color:#fff;font-weight:800;border-radius:10px;padding:10px 8px;font-size:1.25rem}"
    ".rt{font-weight:800;font-size:1.08rem}.rw{opacity:.9;margin-top:2px}"
    ".note{background:#F7F7F8;color:#1d2733;border-radius:10px;padding:12px 16px;margin:8px 0}"
    ".peak{border-radius:14px;overflow:hidden;border:1px solid #E5E7EB;background:#fff;color:#1d2733;height:100%}"
    ".phead{background:#FDEDEC;color:#78281F;display:flex;gap:12px;align-items:center;padding:12px 16px}"
    ".prank{font-size:1.8rem;font-weight:800}.ph{font-weight:800;font-size:1.1rem}.pb{opacity:.95}"
    ".pbody{padding:10px 16px;font-size:.97rem}.pbody ul{padding-left:18px;margin:6px 0}.pbody li{margin:6px 0}"
    ".trust{border:3px solid;border-radius:14px;overflow:hidden;background:#fff;color:#1d2733}"
    ".tl{color:#fff;font-weight:800;font-size:1.15rem;padding:10px 16px}.tb{padding:10px 18px}.tb ul{padding-left:22px;margin:6px 0}.tb li{margin:6px 0}"
    "</style>", unsafe_allow_html=True)

if not (OUT / "meta.json").exists():
    st.error("No results found yet. In a terminal run:  python -m src.backtest  then  python -m src.validate")
    st.stop()

# streamlit renamed the "fill the width" option; support both
_NEW_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig):
    if _NEW_WIDTH:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------- data
@st.cache_data
def load_all():
    meta = json.loads((OUT / "meta.json").read_text())
    df = F.load(DATA)
    ts = pd.Timestamp(meta["test_start"])
    X = F.build(df, F.compute_clim(df, ts))
    pred = pd.read_csv(OUT / "predictions_test.csv", index_col=0, parse_dates=True)
    comp = pd.read_csv(OUT / "comparison.csv")
    tune = pd.read_csv(OUT / "tuning.csv")
    val = json.loads((OUT / "validation_summary.json").read_text()) if (OUT / "validation_summary.json").exists() else None
    cp = OUT / "confidence_calibration.json"
    calib = json.loads(cp.read_text()) if cp.exists() else None
    cd = pd.read_csv(OUT / "validation_confidence.csv") if (OUT / "validation_confidence.csv").exists() else None
    return meta, df, X, pred, comp, tune, val, calib, cd


@st.cache_resource
def load_gbm(day_str):
    return joblib.load(OUT / "models" / f"gbm_{day_str}.joblib")


def predictor(key, day_str):
    return Baseline().predict if key == "baseline" else load_gbm(day_str).predict


@st.cache_data
def explain_cached(key, day_str):
    day = pd.Timestamp(day_str)
    idx = pd.date_range(day, periods=24, freq="h")
    return E.explain_day(predictor(key, day_str), X.loc[idx], E.make_context(df, X, day, calib))


meta, df, X, pred, comp, tune, val, calib, conf_days = load_all()
MODELS = {"gbm": "Selected model: LightGBM (tuned)", "baseline": "Baseline: same hour last week"}
HOURS = [f"{h % 12 or 12} {'am' if h < 12 else 'pm'}" for h in range(24)]

# everyday words for the four reasons (the model's own groups, explained simply)
PLAIN = {"daytype": ("📅", "The kind of day", "#8e6bbf"),
         "season": ("🍂", "The time of year", "#e08e2b"),
         "recent": ("📈", "How busy it has been lately", "#2b8fb3"),
         "weather": ("⛅", "The weather", "#3aa17e")}
GREEN, RED, BLUE = "#2e9e5b", "#d64545", "#1f77b4"
PERIODS = [("Night (12 to 5 am)", 0, 5), ("Morning (6 to 10 am)", 6, 10), ("Midday (11 am to 3 pm)", 11, 15),
           ("Evening (4 to 8 pm)", 16, 20), ("Late (9 to 11 pm)", 21, 23)]

# ---------------------------------------------------------------- weather what-if helpers
COND = {"As assumed": None, "Clear": 1, "Cloudy or misty": 2, "Light rain or snow": 3, "Heavy rain or snow": 4}
_RAIN = {1: 0.0, 2: 0.0, 3: 0.8, 4: 1.0}
_HUM = {1: (0.0, 0.5), 2: (0.4, 0.75), 3: (0.7, 1.0), 4: (0.8, 1.0)}


def weather_scenario(x, dtemp=0.0, cond=None, holiday=False):
    """Change the *expected* weather inputs. dtemp in °C; cond 1..4 sets the conditions outright
    (so 'Clear' really is clear, even if yesterday was wet)."""
    z = E.scenario(x, temp_c=dtemp) if dtemp else x.copy()
    if cond is not None:
        z = z.copy()
        z["wsit_p"] = float(cond)
        z["rain_y"] = _RAIN[cond]
        lo, hi = _HUM[cond]
        z["hum_p"] = z["hum_p"].clip(lo, hi)
    if holiday:
        z = E.scenario(z, holiday=True)
    return z


@st.cache_data(show_spinner=False)
def sensitivity(key, day_str, temps, conds):
    """% change of the day total for every (conditions, temperature change) pair."""
    r = explain_cached(key, day_str)
    pf, base = predictor(key, day_str), r["fc"].sum()
    return [[(float(np.sum(pf(weather_scenario(r["x"], t, c)))) / base - 1) * 100 for t in temps] for c in conds]


PRESETS = [("Colder (−8°C)", -8, "As assumed"), ("Hotter (+8°C)", 8, "As assumed"),
           ("Light rain", 0, "Light rain or snow"), ("Heavy rain", 0, "Heavy rain or snow"),
           ("Cold and wet", -8, "Heavy rain or snow"), ("Clear and mild", 3, "Clear")]


def set_preset(dt, cond):
    st.session_state["wx_dt"], st.session_state["wx_cond"] = dt, cond


def advice(pct, delta):
    """One plain sentence on what the operator should do."""
    if abs(pct) < 3:
        return "Demand would barely change, so the plan above still works."
    if pct <= -15:
        return (f"Expect a much quieter day (about {E.fmt(delta)} fewer bikes). You could keep fewer bikes at busy stations "
                "and use the quiet hours for maintenance.")
    if pct < 0:
        return f"Expect a somewhat quieter day (about {E.fmt(delta)} fewer bikes). Trim the safety buffer at busy stations."
    if pct >= 15:
        return (f"Expect a much busier day (about {E.fmt(delta)} more bikes). Add bikes at the busiest stations "
                "before the first rush and plan an extra rebalancing run.")
    return f"Expect a somewhat busier day (about {E.fmt(delta)} more bikes). Keep a little extra stock at busy stations."


def real_weather_inputs(x, day):
    """HINDSIGHT ONLY: replace the assumed weather by what really happened that day."""
    dd = df.loc[pd.date_range(day, periods=24, freq="h")]
    z = x.copy()
    z["temp_p"], z["hum_p"] = dd["temp"].to_numpy(), dd["hum"].to_numpy()
    z["wind_p"], z["wsit_p"] = dd["windspeed"].to_numpy(), dd["weathersit"].to_numpy()
    z["temp_ymean"], z["temp_last"] = float(dd["temp"].mean()), float(dd["temp"].iloc[-1])
    z["rain_y"] = float((dd["weathersit"] >= 3).mean())
    return z


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Bike-share planner")
t0, t1 = pd.Timestamp(meta["test_start"]).date(), pd.Timestamp(meta["test_end"]).date()
day_d = st.sidebar.date_input("Day to forecast", value=t0 + pd.Timedelta(days=14), min_value=t0, max_value=t1)
key = st.sidebar.radio("Model", list(MODELS), format_func=MODELS.get)
st.sidebar.caption("Forecasts are made at midnight for the next 24 hours, using only information "
                   "available then. Dates shown are the 28-day test period the model never trained on.")
show_actual = st.sidebar.checkbox("Show what really happened on the charts", value=True)
st.sidebar.markdown("**How to read this page**\n\n"
                    "1. The coloured cards give the answer: how many bikes, the busiest hour, how sure we are.\n"
                    "2. *What to do today* lists the actions.\n"
                    "3. *Why this forecast?* is a simple sum: a typical day, plus or minus each reason.\n"
                    "4. The *weather* tab shows what happens if the weather is not what we assumed.")
with st.sidebar.expander("Words used on this page"):
    st.markdown("- **Typical day**: the usual pattern for this weekday over the past year.\n"
                "- **Reason**: one group of facts (kind of day, season, recent demand, weather) and how many bikes it adds or removes.\n"
                "- **Confidence**: how much we trust the number on a day like this, based on past misses.\n"
                "- **Likely range**: the band that held for 8 out of 10 hours in the past.\n"
                "- **Miss (MAE)**: how many bikes per hour the forecast is off, on average.\n"
                "- **Miss as % of demand**: the same miss, compared with how many bikes were really rented.")
day = pd.Timestamp(day_d)
day_str = f"{day:%Y-%m-%d}"
idx = pd.date_range(day, periods=24, freq="h")

tab1, tab2, tab3 = st.tabs(["Forecast and explanation", "Model comparison", "What if the weather changes?"])


# ---------------------------------------------------------------- tab 1
NAVY, GREEN_S, RED_S, AMBER, GREY_S = "#2C3E50", "#2C3E50", "#C0392B", "#C0392B", "#7F8C8D"
RAMP = [("#FDEDEC", "#78281F"), ("#F5B7B1", "#641E16"), ("#E74C3C", "#FFFFFF"), ("#922B21", "#FFFFFF")]   # white -> red
LEVEL_COLOR = {"High": GREEN_S, "Medium": AMBER, "Low": RED_S}
LEVEL_ICON = {"High": "✔", "Medium": "!", "Low": "⚠"}


def kcard(label, value, sub, bg, fg="#FFFFFF"):
    return (f"<div class='kcard' style='background:{bg};color:{fg}'><div class='kl'>{label}</div>"
            f"<div class='kv'>{value}</div><div class='ks'>{sub}</div></div>")


def signed(v):
    return f"{'+' if v > 0 else '−'}{E.fmt(v)}"


def reason_row(pill, color, title, text):
    return (f"<div class='reason'><div class='pill' style='background:{color}'>{pill}</div>"
            f"<div><div class='rt'>{title}</div><div class='rw'>{text}</div></div></div>")


def busy_word(avg, mean_all):
    ratio = avg / mean_all if mean_all else 0
    return "Very busy" if ratio > 1.3 else "Busy" if ratio > 1.0 else "Moderate" if ratio > 0.6 else "Quiet"


with tab1:
    r = explain_cached(key, day_str)
    p = pd.Series(r["fc"], index=range(24))
    typ = pd.Series(r["typ"], index=range(24))
    a = pred.loc[idx, "actual"].to_numpy()
    wd = day.strftime("%A")
    typ_total = r["typ"].sum()
    diff = p.sum() - typ_total
    rel = diff / typ_total * 100 if typ_total else 0.0
    top = r["peaks"][0]
    lvl = r["level"]

    # 1. headline
    st.markdown(f"<div class='dayline'>{day:%A %d %B %Y}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='headline'>{r['day_text']}</div>", unsafe_allow_html=True)
    st.caption(f"Forecast made at midnight using only what was known then · {MODELS[key]}")

    # 2. the answer in four cards
    c = st.columns(4)
    boxes = [("Bikes expected today", f"{p.sum():,.0f}", f"A typical {wd}: {typ_total:,.0f}"),
             (f"Compared with a typical {wd}", f"{rel:+.0f}%", f"{abs(diff):,.0f} {'more' if diff > 0 else 'fewer'} bikes"),
             ("Busiest hour", E.hour_label(top["hour"]), f"about {top['expected']:,.0f} bikes in that hour"),
             ("How sure are we?", lvl, "confidence in this forecast")]
    for col, (lab, big, sub), (bg, fg) in zip(c, boxes, RAMP):
        col.markdown(kcard(lab, big, sub, bg, fg), unsafe_allow_html=True)
    extra = "" if lvl == "High" else "<ul>" + "".join(f"<li>{f}</li>" for f in r["flags"]) + "</ul>"
    st.markdown(f"<div class='banner'><b>{lvl} confidence.</b> {r['level_blurb']}{extra}</div>", unsafe_allow_html=True)

    # 3. what to do
    st.markdown("<div class='sec'>What to do today</div>", unsafe_allow_html=True)
    st.markdown("".join(f"<div class='act'><div class='num'>{i}</div><div>{line}</div></div>"
                        for i, line in enumerate(r["recommendation"], 1)), unsafe_allow_html=True)

    # 4. the chart: predicted vs actual
    st.markdown("<div class='sec'>Bikes rented, hour by hour</div>", unsafe_allow_html=True)
    band = meta.get("bands", {}).get(key)
    fig = go.Figure()
    blo = bhi = None
    if band:
        blo, bhi = interval(p.to_numpy(), band["lo"], band["hi"])
        fig.add_scatter(x=HOURS, y=bhi, line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=HOURS, y=blo, line=dict(width=0), fill="tonexty", fillcolor="rgba(30,58,95,0.13)",
                        name="Likely range", hoverinfo="skip")
    fig.add_scatter(x=HOURS, y=r["typ"], name=f"A typical {wd}", line=dict(dash="dot", color="#A0A7B0", width=2),
                    hovertemplate="%{y:.0f} bikes")
    pred_kw = dict(customdata=np.c_[blo, bhi], hovertemplate="<b>%{y:.0f} bikes</b> (likely %{customdata[0]:.0f} to %{customdata[1]:.0f})") \
        if band else dict(hovertemplate="<b>%{y:.0f} bikes</b>")
    fig.add_scatter(x=HOURS, y=p, name="Forecast", mode="lines", line=dict(color=NAVY, width=4), **pred_kw)
    if show_actual:
        fig.add_scatter(x=HOURS, y=a, name="What really happened", mode="lines+markers",
                        line=dict(color=AMBER, width=3), marker=dict(size=7), hovertemplate="%{y:.0f} bikes")
    pk = [q["hour"] for q in r["peaks"]]
    fig.add_scatter(x=[HOURS[h] for h in pk], y=p.loc[pk], mode="markers+text", name="3 busiest hours",
                    text=[f"{p[h]:.0f}" for h in pk], textposition="top center", textfont=dict(size=15, color="#2C3E50"),
                    marker=dict(size=16, color=RED_S, symbol="star"), hovertemplate="Busy: %{y:.0f} bikes")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      xaxis=dict(type="category", tickvals=HOURS[::2], title=None),
                      yaxis_title="Bikes per hour", legend=dict(orientation="h", y=1.1), font=dict(size=15))
    show(fig)
    cap = "Hover to see the bikes for each hour."
    if band:
        cap += f" The shaded band is the likely range: {band['test_coverage_pct']:.0f}% of test hours fell inside it."
    st.caption(cap)
    if show_actual and np.isfinite(a).any():
        miss = np.nanmean(np.abs(p.to_numpy() - a))
        st.markdown(f"<div class='note'>On this day the forecast was off by about <b>{miss:.0f} bikes per hour</b> "
                    f"(really rented: {np.nansum(a):,.0f} · forecast: {p.sum():,.0f}).</div>", unsafe_allow_html=True)

    # 5. top 3 busiest hours: table + why
    st.markdown("<div class='sec'>The 3 busiest hours</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{"Rank": i, "Hour": q["label"], "Expected bikes": int(round(q["expected"])),
                                f"Typical {wd}": int(round(q["typical"]))}
                               for i, q in enumerate(r["peaks"], 1)]), hide_index=True)
    cols = st.columns(3)
    for i, (col, q) in enumerate(zip(cols, r["peaks"]), 1):
        body = "".join(f"<li><b style='color:{GREEN_S if pr['bikes'] > 0 else RED_S}'>{signed(pr['bikes'])} bikes</b> "
                       f"· {pr['title']}: {pr['why']}</li>" for pr in q["reasons"]) \
            or "<li>Otherwise conditions look like a typical day at this hour.</li>"
        col.markdown(f"<div class='peak'><div class='phead'><div class='prank'>#{i}</div>"
                     f"<div><div class='ph'>{q['label']}</div><div class='pb'>about {q['expected']:,.0f} bikes</div></div></div>"
                     f"<div class='pbody'><p>{q['pattern']}</p><ul>{body}</ul></div></div>", unsafe_allow_html=True)

    # 6. why: one simple sum
    st.markdown("<div class='sec'>Why this forecast?</div>", unsafe_allow_html=True)
    st.markdown(f"Start from a typical {wd}, then each reason adds or removes bikes. "
                "The amounts come from asking the model itself.")
    thr = max(30, 0.02 * typ_total)
    rows = [reason_row(f"{E.fmt(typ_total)}", GREY_S, f"Start: a typical {wd}",
                       f"The usual number of bikes rented on a {wd} at this time of year.")]
    small = 0.0
    detail = {pr["key"]: pr for pr in r["day_reasons"]}
    for i in np.argsort(-np.abs(r["tot"])):
        g, v = r["names"][i], float(r["tot"][i])
        if abs(v) < thr:
            small += v
            continue
        ic, nm, _ = PLAIN[g]
        why = detail[g]["why"] if g in detail else ""
        rows.append(reason_row(f"{signed(v)}", GREEN_S if v > 0 else RED_S, f"{ic} {nm}", why))
    if abs(small) >= 10:
        rows.append(reason_row(f"{signed(small)}", GREEN_S if small > 0 else RED_S, "➕ Small things together",
                               "Several minor effects, each too small to mention on its own."))
    rows.append(reason_row(f"{E.fmt(p.sum())}", NAVY, "🎯 Today's forecast", "The result of the sum above."))
    st.markdown("".join(rows), unsafe_allow_html=True)
    st.caption("Numbers are rounded. Dark boxes add bikes, red boxes remove bikes.")
    if r["ignored_text"]:
        st.markdown(f"<div class='note'>{r['ignored_text']}</div>", unsafe_allow_html=True)

    st.markdown(f"<div class='note'>{r['weather_note']}</div>", unsafe_allow_html=True)

    # 8. accuracy over the test period (required)
    st.markdown("<div class='sec'>How accurate has this model been?</div>", unsafe_allow_html=True)
    ok = pred["actual"].notna()
    e = pred.loc[ok, key] - pred.loc[ok, "actual"]
    be = pred.loc[ok, "baseline"] - pred.loc[ok, "actual"]
    mae, rmse = e.abs().mean(), np.sqrt((e ** 2).mean())
    bmae, brmse = be.abs().mean(), np.sqrt((be ** 2).mean())
    wape = 100 * e.abs().sum() / pred.loc[ok, "actual"].sum()
    m = st.columns(3)
    m[0].markdown(kcard("Typical miss per hour (MAE)", f"{mae:.1f}",
                        "bikes" + (f" · {(mae / bmae - 1) * 100:+.0f}% vs baseline" if key != "baseline" else ""), *RAMP[0]),
                  unsafe_allow_html=True)
    m[1].markdown(kcard("Big misses count extra (RMSE)", f"{rmse:.1f}",
                        "bikes" + (f" · {(rmse / brmse - 1) * 100:+.0f}% vs baseline" if key != "baseline" else ""), *RAMP[0]),
                  unsafe_allow_html=True)
    m[2].markdown(kcard("Miss as % of demand", f"{wape:.0f}%", "lower is better", *RAMP[0]), unsafe_allow_html=True)
    st.caption("Measured over the 28 test days (4 to 31 December 2012), which the model never trained on.")

    # 9. extra detail, out of the way
    with st.expander("More detail: the day in parts, each reason by hour, and the whole test period"):
        rows5 = []
        for name, h0, h1 in PERIODS:
            f_, t_ = p.loc[h0:h1], typ.loc[h0:h1]
            rows5.append({"Part of the day": name, "How busy": busy_word(f_.mean(), p.mean()),
                          "Expected bikes": int(round(f_.sum())), f"Typical {wd}": int(round(t_.sum())),
                          "Change": f"{(f_.sum() / t_.sum() - 1) * 100:+.0f}%" if t_.sum() > 0 else "n/a"})
        st.dataframe(pd.DataFrame(rows5), hide_index=True)
        hb = go.Figure()
        for i, g in enumerate(r["names"]):
            hb.add_bar(x=HOURS, y=r["phi"][:, i], name=PLAIN[g][1], marker_color=PLAIN[g][2], hovertemplate="%{y:+.0f} bikes")
        hb.update_layout(barmode="relative", height=340, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                         xaxis=dict(type="category", tickvals=HOURS[::3]), yaxis_title="Bikes vs a typical day",
                         legend=dict(orientation="h", y=1.15), font=dict(size=13))
        show(hb)
        st.caption("How many bikes each reason adds (above zero) or removes (below zero), hour by hour.")
        daily = pred[key].groupby(pred.index.normalize()).sum()
        cal = go.Figure()
        cal.add_bar(x=daily.index, y=daily.values, name="Forecast",
                    marker_color=[("#C0392B" if d == day else "#D5D8DC") for d in daily.index],
                    hovertemplate="%{x|%a %d %b}: %{y:,.0f} bikes")
        if show_actual:
            act_d = pred["actual"].groupby(pred.index.normalize()).sum(min_count=1)
            cal.add_scatter(x=act_d.index, y=act_d.values, mode="markers", name="What really happened",
                            marker=dict(color=NAVY, size=8), hovertemplate="%{x|%a %d %b}: %{y:,.0f} bikes")
        cal.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Bikes per day",
                          legend=dict(orientation="h", y=1.15), font=dict(size=13))
        show(cal)
        st.caption("Every day of the test period. Red is the day you are looking at.")
    export = pd.DataFrame({"hour": HOURS, "forecast_bikes": p.round(0).astype(int), f"typical_{wd.lower()}": typ.round(0).astype(int)})
    if band:
        export["likely_low"], export["likely_high"] = np.round(blo).astype(int), np.round(bhi).astype(int)
    st.download_button("Download this day's forecast (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name=f"forecast_{day_str}.csv", mime="text/csv")


# ---------------------------------------------------------------- tab 2
with tab2:
    st.header("Every approach tried")
    st.caption("Error over the 28 test days (4 to 31 December 2012), which no model trained on. Lower is better.")
    base_row = comp.loc[comp.key == "baseline"].iloc[0]
    SHORT = {"baseline": "Baseline: same hour last week", "ets": "Holt-Winters (weekly pattern)",
             "gbm": "LightGBM (calendar + recent demand + weather)"}
    short = comp["key"].map(SHORT).fillna(comp["model"])
    pct = lambda v, b: f"{round((v / b - 1) * 100):+d}%".replace("+0%", "0%").replace("-0%", "0%")
    show_df = pd.DataFrame({
        "Model": short,
        "Test MAE": comp["test_mae"].round(2),
        "Test RMSE": comp["test_rmse"].round(2),
        "MAE vs baseline": [pct(v, base_row.test_mae) for v in comp["test_mae"]],
        "RMSE vs baseline": [pct(v, base_row.test_rmse) for v in comp["test_rmse"]],
        "Run time (s)": comp["seconds_28_days"],
        "Explainable": comp["explainable"],
        "Chosen": ["✅" if v else "" for v in comp["selected"]]})
    st.dataframe(show_df, hide_index=True)
    cmp_fig = go.Figure()
    for col, name, colr in (("test_mae", "MAE", "#1f77b4"), ("test_rmse", "RMSE", "#9ec5e8")):
        cmp_fig.add_bar(x=comp["key"].map({"baseline": "Baseline", "ets": "Holt-Winters", "gbm": "LightGBM"}), y=comp[col], name=name, marker_color=colr,
                        text=comp[col].round(1), textposition="outside", cliponaxis=False)
    cmp_fig.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=50, b=10),
                          yaxis_range=[0, comp["test_rmse"].max() * 1.2],
                          yaxis_title="Bikes per hour (test, lower is better)",
                          legend=dict(orientation="h", y=1.12), font=dict(size=14))
    show(cmp_fig)
    sel = comp.loc[comp.selected].iloc[0]
    st.markdown(f"**Chosen: LightGBM.** It misses by about **{sel.test_mae:.0f} bikes per hour** against "
                f"**{base_row.test_mae:.0f}** for the baseline, runs all 28 days in about {sel.seconds_28_days:.0f} seconds "
                f"(limit 600), and every forecast can be explained. Holt-Winters is no more accurate than the baseline "
                f"and cannot say why it predicts what it does.")
    with st.expander("How the model was chosen (validation days, before the test period)"):
        st.dataframe(pd.DataFrame({"Model": short, "Validation MAE": comp["val_mae"].round(2),
                                   "Chosen": ["✅" if v else "" for v in comp["selected"]]}), hide_index=True)
        st.caption("The model and its settings were picked on the 28 days before the test period, never on the test days.")
    st.subheader("Tuning results (validation MAE, lower is better)")
    st.dataframe(tune.rename(columns={"setting": "Setting", "value": "Value", "val_mae": "Validation MAE",
                                      "val_rmse": "Validation RMSE", "seconds": "Seconds", "chosen": "Chosen"}),
                 hide_index=True)
    st.caption(f"Final settings: {meta['best']}")

# ---------------------------------------------------------------- tab 3
with tab3:
    r = explain_cached(key, day_str)
    x, pf = r["x"], predictor(key, day_str)
    orig = np.asarray(r["fc"], dtype=float)
    wd = day.strftime("%A")
    t_assumed = float(x["temp_ymean"].iloc[0]) * E.TEMP_SCALE
    c_assumed = int(round(float(x["wsit_p"].median())))

    st.header(f"What if the weather is not what we assumed?  ({day:%A %d %B})")
    st.markdown("At midnight nobody knows tomorrow's weather, so the model **assumes it will be like yesterday**. "
                "Change the weather below and watch how the forecast reacts. The model is asked again with the new weather: nothing is guessed by hand.")
    if key == "baseline":
        st.info("The baseline only repeats last week's rentals, so it **ignores weather completely**. "
                "Switch to the LightGBM model in the sidebar to see a forecast that reacts.")

    a1 = st.columns(3)
    a1[0].metric("Temperature the forecast assumes", f"{t_assumed:.0f} °C")
    a1[1].metric("Conditions the forecast assumes", E.WSIT_TEXT.get(c_assumed, "n/a").capitalize())
    a1[2].metric("Weather is worth (vs a typical day)", f"{r['tot'][r['names'].index('weather')]:+,.0f} bikes")

    # --- quick picks + controls
    st.markdown("**Pick a situation** or set your own:")
    st.session_state.setdefault("wx_dt", 0)
    st.session_state.setdefault("wx_cond", "As assumed")
    st.session_state.setdefault("wx_hol", False)
    bc = st.columns(len(PRESETS))
    for i, (lab, dt_, cd_) in enumerate(PRESETS):
        bc[i].button(lab, key=f"preset_{i}", on_click=set_preset, args=(dt_, cd_))
    cc = st.columns(3)
    dt = cc[0].slider("Change the temperature (°C)", -12, 12, key="wx_dt")
    wx = cc[1].selectbox("Conditions", list(COND), key="wx_cond")
    hol = cc[2].checkbox("Also treat this day as a public holiday", key="wx_hol")

    z = weather_scenario(x, dt, COND[wx], hol)
    new = np.asarray(pf(z), dtype=float)
    d_tot = new.sum() - orig.sum()
    pct = d_tot / orig.sum() * 100 if orig.sum() else 0.0
    pk_o, pk_n = int(np.argmax(orig)), int(np.argmax(new))
    hr_d = new - orig
    big = int(np.argmax(np.abs(hr_d)))

    # --- result in words
    new_t = np.clip(t_assumed + dt, -8, 41)
    scen = f"{new_t:.0f} °C, {wx.lower() if wx != 'As assumed' else E.WSIT_TEXT.get(c_assumed, '')}" + (", public holiday" if hol else "")
    tone = "rgba(120,120,120,0.12)" if abs(pct) < 3 else ("rgba(214,69,69,0.12)" if pct < 0 else "rgba(46,158,91,0.12)")
    st.markdown(f"<div class='verdict' style='background:{tone}'><b>If the day is {scen}:</b> the forecast goes from "
                f"<b>{E.fmt(orig.sum())}</b> to <b>{E.fmt(new.sum())}</b> bikes ({pct:+.0f}%). {advice(pct, d_tot)}</div>",
                unsafe_allow_html=True)

    mm = st.columns(4)
    mm[0].metric("Bikes today (new)", f"{new.sum():,.0f}", delta=f"{d_tot:+,.0f} vs original")
    mm[1].metric("Change", f"{pct:+.1f}%")
    mm[2].metric("Busiest hour", HOURS[pk_n], delta="same as before" if pk_n == pk_o else f"was {HOURS[pk_o]}", delta_color="off")
    mm[3].metric("Peak bikes in one hour", f"{new.max():,.0f}", delta=f"{new.max() - orig.max():+,.0f} vs original")

    # --- chart: original vs new
    fill = "rgba(46,158,91,0.20)" if d_tot >= 0 else "rgba(214,69,69,0.20)"
    f2 = go.Figure()
    f2.add_scatter(x=HOURS, y=orig, name="Original forecast", line=dict(color=BLUE, width=3), hovertemplate="%{y:.0f} bikes")
    f2.add_scatter(x=HOURS, y=new, name="With your changes", line=dict(color="#ff7f0e", width=3, dash="dash"),
                   fill="tonexty", fillcolor=fill, hovertemplate="%{y:.0f} bikes")
    f2.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                     xaxis=dict(type="category", tickvals=HOURS[::2]), yaxis_title="Bikes per hour",
                     legend=dict(orientation="h", y=1.15), font=dict(size=14))
    show(f2)
    f3 = go.Figure(go.Bar(x=HOURS, y=hr_d, marker_color=[GREEN if v >= 0 else RED for v in hr_d], hovertemplate="%{y:+.0f} bikes"))
    f3.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(type="category", tickvals=HOURS[::2]),
                     yaxis_title="Change (bikes)", font=dict(size=13))
    show(f3)
    if abs(pct) >= 3:
        st.caption(f"The biggest change is at {HOURS[big]}: {hr_d[big]:+.0f} bikes. Shaded area = how much the new weather adds (green) or removes (red).")
    else:
        st.caption("The lines are almost on top of each other: this weather change hardly moves the forecast.")

    # --- scoreboard of named situations
    st.subheader("How much does each kind of weather matter?")
    sc = []
    for lab, dt_, cd_ in PRESETS:
        n_ = np.asarray(pf(weather_scenario(x, dt_, COND[cd_])), dtype=float)
        sc.append((lab, n_.sum() - orig.sum(), (n_.sum() / orig.sum() - 1) * 100))
    sc.sort(key=lambda t: t[2])
    sb = go.Figure(go.Bar(y=[s[0] for s in sc], x=[s[2] for s in sc], orientation="h",
                          marker_color=[GREEN if s[2] >= 0 else RED for s in sc],
                          text=[f"{s[2]:+.0f}%  ({s[1]:+,.0f} bikes)" for s in sc], textposition="outside",
                          hoverinfo="skip"))
    span = max(5.0, max(abs(s[2]) for s in sc) * 1.6)
    sb.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(range=[-span, span], title="Change in the day total (%)",
                                                                              zeroline=True), font=dict(size=14))
    show(sb)

    with st.expander("See every combination of temperature and conditions"):
        temps, conds = (-10, -5, 0, 5, 10), (1, 2, 3, 4)
        grid = np.array(sensitivity(key, day_str, temps, conds))
        cname = ["Clear", "Cloudy or misty", "Light rain or snow", "Heavy rain or snow"]
        hm = go.Figure(go.Heatmap(z=grid, x=[f"{t:+d} °C" for t in temps], y=cname, zmid=0, colorscale="RdYlGn",
                                  text=[[f"{v:+.0f}%" for v in row] for row in grid], texttemplate="%{text}",
                                  hoverinfo="skip", showscale=False))
        hm.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), font=dict(size=14),
                         xaxis_title="Change from the assumed temperature")
        show(hm)
        st.caption("Each cell is the change in the day total compared with the original forecast. Green = more bikes, red = fewer. "
                   + ("The baseline does not react to weather, so every cell stays at 0%." if key == "baseline" else
                      "Read across a row to see the effect of temperature, and down a column to see the effect of rain."))

    # --- hindsight check
    with st.expander("Look back: what if we had known the real weather?"):
        st.markdown("**Hindsight only.** This uses the weather that really happened on this day, which nobody knows at midnight, "
                    "so it must never be used for planning. It shows how much of the miss comes from not knowing the weather.")
        if key == "baseline":
            st.info("The baseline ignores weather, so knowing it would change nothing.")
        else:
            zr = real_weather_inputs(x, day)
            hind = np.asarray(pf(zr), dtype=float)
            dd = df.loc[idx]
            t_real = float(dd["temp"].mean()) * E.TEMP_SCALE
            w_real = int(dd["weathersit"].max())
            hc = st.columns(4)
            hc[0].metric("Temperature: assumed vs real", f"{t_real:.0f} °C", delta=f"assumed {t_assumed:.0f} °C", delta_color="off")
            hc[1].metric("Worst conditions that day", E.WSIT_TEXT[w_real].capitalize(),
                         delta=f"assumed {E.WSIT_TEXT.get(c_assumed, 'n/a')}", delta_color="off")
            hc[2].metric("Forecast made at midnight", f"{orig.sum():,.0f}")
            hc[3].metric("Forecast with the real weather", f"{hind.sum():,.0f}", delta=f"{hind.sum() - orig.sum():+,.0f}", delta_color="off")
            hf = go.Figure()
            hf.add_scatter(x=HOURS, y=orig, name="Midnight forecast", line=dict(color=BLUE, width=3))
            hf.add_scatter(x=HOURS, y=hind, name="With the real weather", line=dict(color="#ff7f0e", width=3, dash="dash"))
            if show_actual:
                hf.add_scatter(x=HOURS, y=pred.loc[idx, "actual"].to_numpy(), name="Actual", line=dict(color="#444444", width=3))
            hf.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                             xaxis=dict(type="category", tickvals=HOURS[::2]), yaxis_title="Bikes per hour",
                             legend=dict(orientation="h", y=1.15), font=dict(size=14))
            show(hf)
            st.caption("The model learned from the weather of the day before, so feeding it the same-day weather is only an approximation. "
                       "Tick 'Show actual rentals' in the sidebar to compare with what really happened. "
                       "For a measured version over all 28 days run  python -m src.weather_experiment.")

    st.caption("The reasons on the forecast tab and this what-if come from the same model. "
               "Real demand can react to weather more strongly than the model does, especially on days with unusual weather.")

    # --- technical trust checks (kept, but out of the way)
    with st.expander("Technical checks: are the explanations trustworthy?"):
        if val is None:
            st.warning("Run  python -m src.validate  to create the validation report.")
        else:
            st.markdown(f"- **No leakage:** inputs for every test day are identical when all later data is hidden "
                        f"({val['leakage_inputs_identical']}), and so is the explanation text "
                        f"({val['explanation_text_identical_without_future']}).")
            st.markdown(f"- **Adds up:** typical day plus the four reasons equals the forecast "
                        f"(largest error {max(val['additivity_max_error_rentals'].values()):.1e} rentals).")
            st.markdown(f"- **Plain language:** internal feature names found in the text: {val['feature_names_found_in_text']}.")
            if conf_days is not None:
                st.markdown("**Does the confidence level match the real error?**")
                cs = pd.DataFrame(val["confidence_by_level"]).rename(columns={"confidence": "Confidence", "days": "Test days",
                                                                              "mean_error_pct": "Average error, % of demand"})
                st.dataframe(cs, hide_index=True)
                st.caption("Levels come from how much worse the model was on similar days in the past year, not from a fixed calendar rule. "
                           "If the levels are meaningful, the error should rise from High to Low.")
                st.dataframe(conf_days.rename(columns={"date": "Day", "confidence": "Confidence", "unusual": "Unusual because",
                                                       "error_pct_of_demand": "Error, % of demand"}), hide_index=True)
            st.markdown("**When the text cites a reason, does the forecast move that way?**")
            st.dataframe(pd.DataFrame(val["cited_reasons"]).rename(columns={
                "model": "Model", "reason": "Reason", "times_cited": "Times cited",
                "direction_correct_pct": "Direction right (%)", "median_size_gap_pct": "Typical size gap (%)"}), hide_index=True)
            st.caption("Test: switch only that reason back to 'typical' and re-run the model.")
            st.markdown("**What-if scenarios across all test days**")
            st.dataframe(pd.DataFrame(val["what_if"]).rename(columns={
                "model": "Model", "scenario": "Scenario", "days": "Days", "share_moving_down_pct": "Days moving down (%)",
                "median_change": "Typical change (bikes/day)", "largest_abs_change": "Largest change (bikes/day)"}), hide_index=True)