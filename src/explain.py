"""
explain.py - plain-language explanations that come from the model itself.

IDEA (in simple words)
  1. For the chosen day, build a "typical comparable day": for every hour, the
     median of each input over the same weekday in the last 52 weeks.
     The model's forecast for that typical row = "a typical Tuesday at 5 pm".
  2. Put the inputs into 4 reasons: day type, time of year, recent demand,
     expected weather.
  3. Ask the SAME model what each reason is worth: switch each reason between
     "typical" and "today" in every possible combination (16 runs per hour)
     and average the change (exact Shapley values over the 4 reasons).
     Result: forecast = typical + day type + season + recent + weather.
  4. Turn those numbers into sentences. The wording is templated, but every
     number, sign and ranking comes from the model. Because step 3 calls the
     selected model, the explanation changes when the model changes
     (the baseline ignores weather, so it never cites weather).

Only information available at forecast time is used (see features.py).
"""
import itertools
import math

import numpy as np
import pandas as pd

from .features import ALL_FEATURES, LAG_COLS, WEATHER_COLS, DAYTYPE_COLS, TEMP_SCALE

GROUPS = {
    "daytype": DAYTYPE_COLS,
    "season": ["month", "temp_clim"],
    "recent": LAG_COLS,
    "weather": WEATHER_COLS,
}
GROUP_LABEL = {"daytype": "Day type (holiday / working day)", "season": "Time of year",
               "recent": "Recent demand", "weather": "Expected weather"}
IGNORED_TEXT = {"daytype": "whether the day is a holiday", "season": "the time of year",
                "recent": "recent demand", "weather": "the weather"}
WSIT_TEXT = {1: "clear or partly cloudy", 2: "misty or cloudy",
             3: "light rain or snow", 4: "heavy rain or snow"}


# ----------------------------------------------------------------- small helpers
def nice(v):
    a = abs(float(v))
    step = 5 if a < 100 else 10 if a < 1000 else 50
    return int(round(a / step) * step)


def fmt(v):
    return f"{nice(v):,}"


def more_fewer(v):
    return "more" if v > 0 else "fewer"


def hour_label(h):
    return f"{h % 12 or 12} {'am' if h % 24 < 12 else 'pm'}"


def hour_range(h):
    return f"{hour_label(h)} to {hour_label((h + 1) % 24)}"


def cite_threshold(fc):
    """A reason is only cited if it is worth at least this many rentals."""
    return np.maximum(8.0, 0.05 * np.asarray(fc, dtype=float))


# ----------------------------------------------------------------- the maths
def reference_rows(Xtr, day, weeks=52):
    """24 'typical comparable' rows for `day`, built only from data before it."""
    day = pd.Timestamp(day).normalize()
    h = Xtr[(Xtr.index >= day - pd.Timedelta(weeks=weeks)) & (Xtr.index < day)]
    same = h[h["dow"] == day.dayofweek]
    med = same.groupby("hr")[ALL_FEATURES].median().reindex(range(24))
    med = med.fillna(h[ALL_FEATURES].median())
    med["hr"] = np.arange(24)
    med["dow"] = day.dayofweek
    return med.reset_index(drop=True)


def group_shapley(predict, x, ref):
    """Exact Shapley values of the 4 reasons, for each of the 24 hours.
    Returns phi (24x4), typical forecast (24), actual forecast (24).
    typical + phi.sum(axis=1) == forecast, always."""
    names = list(GROUPS)
    n, H = len(names), len(x)
    masks = list(itertools.product([0, 1], repeat=n))
    blocks = []
    for m in masks:
        z = ref.copy()
        for gi, on in enumerate(m):
            if on:
                cols = GROUPS[names[gi]]
                z[cols] = x[cols].to_numpy()
        blocks.append(z)
    P = np.asarray(predict(pd.concat(blocks, ignore_index=True)), dtype=float).reshape(len(masks), H)
    val = {m: P[i] for i, m in enumerate(masks)}
    phi = np.zeros((H, n))
    for gi in range(n):
        for m in masks:
            if m[gi] == 0:
                s = sum(m)
                w = math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
                m2 = list(m); m2[gi] = 1
                phi[:, gi] += w * (val[tuple(m2)] - val[m])
    return phi, val[(0,) * n], val[(1,) * n]


def marginal_effects(predict, x, ref, fc):
    """'What if only this reason were typical?' -> forecast change, per hour & reason."""
    out = np.zeros((len(x), len(GROUPS)))
    for gi, g in enumerate(GROUPS):
        z = x.copy()
        z[GROUPS[g]] = ref[GROUPS[g]].to_numpy()
        out[:, gi] = fc - np.asarray(predict(z), dtype=float)
    return out


def scenario(x, temp_c=0.0, wsit=None, holiday=False):
    """Change the expected-weather / day-type inputs (used by what-if checks)."""
    z = x.copy()
    if temp_c:
        for c in ("temp_p", "temp_ymean", "temp_last"):
            z[c] = (z[c] + temp_c / TEMP_SCALE).clip(0, 1)
    if wsit is not None:
        z["wsit_p"] = np.maximum(z["wsit_p"], wsit)
        z["hum_p"] = np.maximum(z["hum_p"], 0.8)
        z["rain_y"] = np.maximum(z["rain_y"], 0.8)
    if holiday:
        z["holiday"] = 1
        z["workingday"] = 0
    return z


def probe_ignored(predict, x, fc):
    """A reason counts as 'ignored' only if making it very different does not move
    the model's forecast at all (tested on the model itself, not assumed)."""
    tests = {
        "daytype": x.assign(holiday=1 - x["holiday"], workingday=1 - x["workingday"]),
        "season": x.assign(month=(x["month"] + 5) % 12 + 1, temp_clim=(x["temp_clim"] - 0.2).clip(0, 1)),
        "recent": x.assign(**{c: x[c] * 0.5 for c in LAG_COLS}),
        "weather": scenario(x, temp_c=-8, wsit=3),
    }
    return {g: float(np.abs(np.asarray(predict(z), dtype=float) - fc).max()) < 0.5 for g, z in tests.items()}


# ----------------------------------------------------------------- the words
def _agg(rows):
    d = rows.mean(numeric_only=True).to_dict()
    lw = rows["lag_168"]
    d["lag_168"] = lw.mean() * len(rows) if lw.notna().sum() >= max(1, len(rows) // 2) else np.nan
    d["wsit_p"] = rows["wsit_p"].max()
    d["holiday"] = rows["holiday"].max()
    return d


def reason_parts(g, val, x, r, wd, month, scope):
    """One reason as plain language: a title, the size in bikes, and a one-sentence why.
    The size and direction come from the model; only the wording is a template."""
    per = "at this hour" if scope == "hour" else "over the day"
    effect = f"{fmt(val)} {more_fewer(val)} bikes {per}"
    if g == "daytype":
        title = "Type of day"
        if x["holiday"] >= 0.5:
            why = f"It is a public holiday, so people don't follow the usual {wd} routine."
        elif x["workingday"] < 0.5 <= r["workingday"]:
            why = "It is not a working day, so there is less commuting."
        elif x["year_end"] >= 0.5:
            why = "It is in the year-end holiday period, when many people are off work."
        elif x["day_before_hol"] >= 0.5 or x["day_after_hol"] >= 0.5:
            why = "It is right next to a public holiday, when routines change."
        else:
            why = f"This kind of day differs from a typical {wd}."
    elif g == "season":
        title = "Time of year"
        dt = (x["temp_clim"] - r["temp_clim"]) * TEMP_SCALE
        if abs(dt) >= 1:
            why = (f"{month} is usually {abs(dt):.0f}°C {'colder' if dt < 0 else 'warmer'} than the yearly average "
                   f"at this time of day, so {'fewer' if val < 0 else 'more'} people ride.")
        else:
            why = f"{month} is close to the yearly average, but riding is usually {'lower' if val < 0 else 'higher'} now."
    elif g == "recent":
        title = "Recent demand"
        what = "hour" if scope == "hour" else "day"
        why = f"Recent weeks have been {'busier' if val > 0 else 'quieter'} than usual for a {wd}"
        if np.isfinite(x["lag_168"]) and np.isfinite(r["lag_168"]):
            why += f" (the same {what} last week: about {fmt(x['lag_168'])} bikes, against about {fmt(r['lag_168'])} usually)"
        why += ", and the model carries that forward."
    else:
        title = "Expected weather"
        t, tr = x["temp_p"] * TEMP_SCALE, r["temp_p"] * TEMP_SCALE
        rel = "colder than" if t < tr - 1 else "warmer than" if t > tr + 1 else "about the same as"
        desc = WSIT_TEXT.get(int(round(x["wsit_p"])), "")
        why = (f"The model assumes weather like yesterday's (about {t:.0f}°C, {desc}), "
               f"which is {rel} what is typical ({tr:.0f}°C).")
    return dict(key=g, title=title, bikes=float(val), effect=effect, why=why)


def reason_text(g, val, x, r, wd, month, scope):
    p = reason_parts(g, val, x, r, wd, month, scope)
    return f"{p['title']}: {p['why']} That is about {p['effect']}."


def rush_text(h, working):
    if working:
        if 6 <= h <= 9: return "the morning commute"
        if 16 <= h <= 19: return "the evening commute"
        if 11 <= h <= 14: return "the lunchtime period"
    elif 10 <= h <= 17:
        return "midday and afternoon leisure riding"
    return ""


def make_context(df, X, day, calib=None):
    """Facts about the past that the confidence check needs (nothing from day or later)."""
    day = pd.Timestamp(day).normalize()
    Xtr = X[X.index < day]
    hol = df["holiday"].groupby(df.index.normalize()).max()
    dev = (Xtr["temp_p"] - Xtr["temp_clim"]).dropna()
    return dict(
        Xtr=Xtr, hol=hol, n_hol=int(hol[hol.index < day].sum()),
        temp_sd=float(dev.std()), wind_hi=float(Xtr["wind_p"].quantile(0.98)),
        wet_share=float((Xtr["wsit_p"] >= 3).mean()), calib=calib)


CLASS_NAME = {"holiday": "public holidays", "year_end": "year-end holiday days",
              "holiday_adjacent": "days next to a holiday", "bad_weather": "days after bad weather"}
# cautious defaults, used only when there are too few comparable days to measure (fewer than 3)
PRIOR = {"holiday": 2.0, "year_end": 1.6, "holiday_adjacent": 1.4, "bad_weather": 1.4}


def day_flags(day, x, ctx):
    """Things that make a day unusual. Returns a list of (class, plain-language text, severe?)."""
    flags, hol, wd = [], ctx["hol"], day.strftime("%A")
    if x["holiday"].max() >= 1:
        flags.append(("holiday", f"It is a public holiday. The model has only seen {ctx['n_hol']} holiday days "
                      f"in its history and people ride differently on them.", False))
    else:
        if x["year_end"].max() >= 1:
            flags.append(("year_end", "It falls in the year-end holiday period, when many people are off work and "
                          "routines change.", False))
        if x["day_before_hol"].max() >= 1 or x["day_after_hol"].max() >= 1:
            flags.append(("holiday_adjacent", "It is right next to a public holiday, when routines often change.", False))
    if hol.get(day - pd.Timedelta(days=7), 0) == 1:
        flags.append(("holiday_adjacent", f"The same {wd} last week was a public holiday, so 'last week' is a poor guide.", False))
    if x["wsit_p"].max() >= 4:
        flags.append(("bad_weather", f"Yesterday's weather was heavy rain or snow and the model assumes a similar day. "
                      f"Only about {ctx['wet_share'] * 100:.0f}% of hours in its history were wet.", True))
    elif x["wsit_p"].max() >= 3 and (x["wsit_p"] >= 3).sum() >= 3:
        flags.append(("bad_weather", f"Yesterday had rain or snow and the model assumes a similar day. "
                      f"Only about {ctx['wet_share'] * 100:.0f}% of hours in its history were wet.", False))
    dev = ((x["temp_p"] - x["temp_clim"]).mean()) * TEMP_SCALE
    sd = ctx["temp_sd"] * TEMP_SCALE
    if abs(dev) > 3 * sd:
        flags.append(("bad_weather", f"Yesterday was extremely {'cold' if dev < 0 else 'warm'} for this time of year "
                      f"({abs(dev):.0f}°C from normal), which the model rarely saw.", True))
    elif abs(dev) > 2 * sd:
        flags.append(("bad_weather", f"Yesterday was unusually {'cold' if dev < 0 else 'warm'} for this time of year "
                      f"({abs(dev):.0f}°C from normal).", False))
    if x["wind_p"].max() > ctx["wind_hi"]:
        flags.append(("bad_weather", "Yesterday was unusually windy, which the model has seen only rarely.", False))
    return flags


LEVEL_BLURB = {"High": "This looks like an ordinary day for the model, so you can rely on the forecast.",
               "Medium": "Something about this day is unusual, so use the forecast with some care.",
               "Low": "The model is less reliable on a day like this, so treat the forecast with caution."}
MIN_SEEN = 3          # a kind of day counts as "known" once the model has trained on this many of them
UNSEEN_PRIOR = 2.5    # cautious default when the model has (almost) never met this kind of day


def assess_confidence(day, x, ctx):
    """Confidence from EVIDENCE measured by calibrate.py on the past year:
      * if the model has already met this kind of day in training, use how much worse its error was
        on comparable days (compared with ordinary days around them);
      * if it has hardly met this kind of day, say so and be cautious.
    Returns (level, list of plain-language reasons)."""
    flags = day_flags(day, x, ctx)
    calib = ctx.get("calib") or {}
    hist = calib.get("_history", {})
    key = f"{day:%Y-%m-%d}"
    classes = sorted({c for c, _, _ in flags})
    mult, evidence = {}, []
    for c in classes:
        info = calib.get(c)
        before = sum(1 for d, cl in hist.items() if d < key and c in cl.split(",")) if hist else None
        if info is None or before is None:
            mult[c] = PRIOR[c]
            continue
        if before < MIN_SEEN:
            part = info["unseen"]
            mult[c] = part["multiplier"]
            evidence.append(f"Evidence: the model has trained on only {before} {CLASS_NAME[c]}, so this kind of day is "
                            f"close to new territory for it.")
        else:
            part = info["seen"]
            mult[c] = part["multiplier"]
            if part["n"] >= 3:
                how = "similar to" if part["measured"] <= 1.1 else f"about {part['measured']:.1f} times"
                evidence.append(f"Evidence: the model has trained on {before} {CLASS_NAME[c]}. On {part['n']} comparable "
                                f"days in the past year, its error was {how} its error on ordinary days around them.")
            else:
                evidence.append(f"Evidence: too few comparable {CLASS_NAME[c]} in the past year to measure "
                                f"({part['n']}), so a cautious default is used.")
    m = (max(mult.values()) + 0.25 * (len(mult) - 1)) if mult else 1.0
    if any(sv for _, _, sv in flags):
        m = max(m, 1.3)                                   # rarely-seen extremes are never rated High
    level = "High" if m < 1.3 else "Medium" if m < 2.0 else "Low"      # Low = error about doubles or worse
    return level, [t for _, t, _ in flags] + evidence


def recommend(fc, level, rel_total=0.0):
    s = pd.Series(np.asarray(fc, dtype=float), index=range(24))
    top = s.nlargest(3).index.tolist()
    lines = []
    for grp, name in ((sorted(h for h in top if h < 12), "morning"),
                      (sorted(h for h in top if h >= 12), "afternoon and evening")):
        if grp:
            first = grp[0]
            ready = hour_label(first - 1) if first > 0 else "midnight"
            lines.append(f"Have bikes in place at your busiest stations before {ready}, "
                         f"ahead of the {name} rush (about {fmt(s[first])} bikes rented in the hour from {hour_label(first)}).")
    win = s.loc[9:15].rolling(3).mean().dropna()
    if len(win):
        end = win.idxmin(); start = end - 2
        lines.append(f"Best time to move bikes between stations: {hour_label(start)} to {hour_label(end + 1)}, "
                     f"when demand is lowest (about {fmt(win.min())} bikes per hour).")
    if rel_total < -0.15:
        lines.append("This looks like a lighter-than-usual day, so it may suit maintenance or battery checks.")
    if level == "Low":
        lines.append("Confidence is low: keep a safety buffer (for example 15 to 20 percent extra bikes at key stations) "
                     "and check actual demand through the morning.")
    elif level == "Medium":
        lines.append("Confidence is medium: check actual demand around midday and adjust.")
    return lines


# ----------------------------------------------------------------- the main entry
def explain_day(predict, Xday, ctx):
    """Explain one day's 24-hour forecast made by `predict` (any model)."""
    day = Xday.index[0].normalize()
    wd, month = day.strftime("%A"), day.strftime("%B")
    x = Xday.reset_index(drop=True)
    ref = reference_rows(ctx["Xtr"], day)
    phi, typ, fc = group_shapley(predict, x, ref)
    names = list(GROUPS)
    tot = phi.sum(axis=0)
    typ_total, fc_total = typ.sum(), fc.sum()
    diff = fc_total - typ_total

    if abs(diff) < max(30, 0.02 * typ_total):
        day_text = f"A normal {wd}: about {fmt(fc_total)} bikes will be rented."
    else:
        day_text = (f"A {'busier' if diff > 0 else 'quieter'} than usual {wd}: about {fmt(fc_total)} bikes will be rented, "
                    f"{abs(diff) / typ_total * 100:.0f}% {more_fewer(diff)} than a typical {wd} (about {fmt(typ_total)}).")

    xa, ra = _agg(x), _agg(ref)
    day_thr = max(30, 0.02 * typ_total)
    day_reasons = [reason_parts(names[i], tot[i], xa, ra, wd, month, "day")
                   for i in np.argsort(-np.abs(tot)) if abs(tot[i]) >= day_thr]
    day_bullets = [f"{p['title']}: {p['why']} That is about {p['effect']}." for p in day_reasons]
    if not day_bullets:
        day_bullets = [f"No single factor stands out: the day looks like a typical {wd}."]

    ign = probe_ignored(predict, x, fc)
    ignored = [IGNORED_TEXT[g] for g in names if ign[g]]
    ignored_text = ("This model does not take into account: " + ", ".join(ignored) + ".") if ignored else ""

    working = ra["workingday"] >= 0.5
    peaks = []
    for h in np.argsort(-fc)[:3]:
        h = int(h)
        pat = typ[h] - typ.mean()
        why = rush_text(h, working)
        pattern = (f"Time of day: a typical {wd} at {hour_label(h)} is "
                   f"{'one of the busier times' if pat > 0 else 'a quieter time'}"
                   f"{' (' + why + ')' if why else ''}: about {fmt(typ[h])} bikes, "
                   f"{fmt(pat)} {'above' if pat > 0 else 'below'} the usual hourly level.")
        xh, rh = _agg(x.iloc[[h]]), _agg(ref.iloc[[h]])
        thr = float(cite_threshold(fc[h]))
        parts = [reason_parts(names[i], phi[h, i], xh, rh, wd, month, "hour")
                 for i in np.argsort(-np.abs(phi[h]))[:3] if abs(phi[h, i]) >= thr]
        b = [pattern] + [f"{p['title']}: {p['why']} That is about {p['effect']}." for p in parts]
        if not parts:
            b.append(f"Apart from that, conditions look like a typical {wd} at this hour.")
        peaks.append(dict(hour=h, label=hour_range(h), expected=float(fc[h]), typical=float(typ[h]),
                          pattern=pattern, reasons=parts, bullets=b))

    level, flags = assess_confidence(day, x, ctx)
    swing = float(np.sum(predict(scenario(x, temp_c=-8, wsit=3))) - fc_total)
    if abs(swing) >= max(30, 0.02 * fc_total):
        weather_note = (f"Weather is the biggest unknown: it is not known when you plan, so the model assumes "
                        f"conditions like yesterday's. If the day turned colder and wet instead, the model "
                        f"would expect about {fmt(swing)} {more_fewer(swing)} bikes rented over the day.")
    elif ign["weather"]:
        weather_note = ("Weather is not known when you plan, and this model ignores weather completely, so it "
                        "would not react to a cold or wet day even though real demand usually drops then.")
    else:
        weather_note = ("Weather is not known when you plan, so the model assumes conditions like yesterday's. "
                        "This model reacts only a little to weather, so a cold, wet day could reduce real demand "
                        "more than the forecast shows.")
    return dict(day=day, fc=fc, typ=typ, phi=phi, names=names, tot=tot,
                day_text=day_text, day_bullets=day_bullets, day_reasons=day_reasons,
                level_blurb=LEVEL_BLURB[level], ignored_text=ignored_text,
                peaks=peaks, level=level, flags=flags, weather_note=weather_note,
                recommendation=recommend(fc, level, diff / typ_total if typ_total else 0.0),
                ref=ref, x=x)