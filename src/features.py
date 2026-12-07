"""
features.py - load the dataset and build leakage-safe features.

THE ONE RULE: a forecast for day D is made at midnight (00:00 of D).
Every feature for an hour of day D may only use information that exists
before that moment:

  * calendar facts (hour, weekday, month, public holiday)  -> known in advance
  * past rentals, lagged by 24 hours or more               -> already happened
  * past weather (yesterday's), plus a "typical weather"   -> already happened
    table built from training data only

Never used: the real weather of day D, casual / registered (they add up to
the answer 'cnt'), and 'instant' (just a row number).
"""
import numpy as np
import pandas as pd

TEST_DAYS = 28
LAGS = [24, 48, 168, 336, 504, 672]          # all >= 24h, so never the future
TEMP_SCALE = 41.0                              # dataset stores temp/41 (deg C)

DAYTYPE_COLS = ["workingday", "holiday", "day_before_hol", "day_after_hol", "year_end"]
CAL = ["hr", "dow", "month"] + DAYTYPE_COLS
RECENT_EXTRA = ["same_hr_7d", "same_hr_7d_max", "d7_mean", "lastwk_day_mean", "lvl4wk"]
LAST_YEAR = ["ly", "ly_s", "ly_dayratio", "lyd", "lyd_s", "lyd_dayratio"]   # same day last year (364 / 366 days back)
LAG_COLS = ([f"lag_{l}" for l in LAGS] + ["same_hr_4wk", "yday_mean", "trend_7_28", "yday_vs_lastwk"]
            + RECENT_EXTRA + LAST_YEAR)
WEATHER_COLS = ["temp_p", "hum_p", "wind_p", "wsit_p",
                "temp_ymean", "temp_last", "rain_y"]     # all from yesterday or earlier
ALL_FEATURES = CAL + LAG_COLS + ["temp_clim"] + WEATHER_COLS

LAG_SETS = {
    "calendar only": [],
    "last week only": ["lag_168"],
    "short + weekly": ["lag_24", "lag_48", "lag_168", "same_hr_4wk", "yday_mean"],
    "full": LAG_COLS,
}


def features_for(lag_set="full", use_weather=True):
    cols = CAL + LAG_SETS[lag_set] + ["temp_clim"]
    return cols + (WEATHER_COLS if use_weather else [])


def load(path="data/hour.csv"):
    """Return an hourly table with no gaps in time. Missing hours have cnt = NaN."""
    raw = pd.read_csv(path, parse_dates=["dteday"])
    raw["ts"] = raw["dteday"] + pd.to_timedelta(raw["hr"], unit="h")
    raw = raw.drop_duplicates("ts").set_index("ts").sort_index()
    idx = pd.date_range(raw.index.min().normalize(),
                        raw.index.max().normalize() + pd.Timedelta(hours=23),
                        freq="h", name="ts")
    cols = ["holiday", "temp", "hum", "windspeed", "weathersit", "cnt"]
    df = raw[cols].reindex(idx)
    day = df.index.normalize()
    # holidays are public calendar facts: known long before the day
    df["holiday"] = df.groupby(day)["holiday"].transform("max").fillna(0).astype(int)
    df["workingday"] = ((df.index.dayofweek < 5) & (df["holiday"] == 0)).astype(int)
    # forward-fill only (never looks ahead) for the few missing weather rows
    wcols = ["temp", "hum", "windspeed", "weathersit"]
    df[wcols] = df[wcols].ffill().bfill()
    return df


def test_start_of(df):
    """First day of the 28-day test period."""
    return df.index.max().normalize() - pd.Timedelta(days=TEST_DAYS - 1)


def compute_clim(df, cutoff):
    """Typical temperature for each (month, hour), from data BEFORE `cutoff` only."""
    tr = df[df.index < cutoff]
    return tr.groupby([tr.index.month, tr.index.hour])["temp"].mean()


def build(df, clim):
    """Feature table (one row per hour, same index as df). Leakage-safe by design."""
    idx = df.index
    X = pd.DataFrame(index=idx)
    X["hr"] = idx.hour
    X["dow"] = idx.dayofweek
    X["month"] = idx.month
    X["workingday"] = df["workingday"].to_numpy()
    X["holiday"] = df["holiday"].to_numpy()
    day = idx.normalize()
    hol_day = df["holiday"].groupby(day).max()                 # holidays are calendar facts
    X["day_before_hol"] = hol_day.shift(-1).reindex(day).fillna(0).to_numpy()
    X["day_after_hol"] = hol_day.shift(1).reindex(day).fillna(0).to_numpy()
    X["year_end"] = (((idx.month == 12) & (idx.day >= 23)) | ((idx.month == 1) & (idx.day <= 2))).astype(int)
    for L in LAGS:
        X[f"lag_{L}"] = df["cnt"].shift(L)
    X["same_hr_4wk"] = X[["lag_168", "lag_336", "lag_504", "lag_672"]].mean(axis=1)
    daily = df["cnt"].groupby(idx.normalize()).mean()          # mean rentals per day
    X["yday_mean"] = daily.shift(1).reindex(idx.normalize()).to_numpy()  # yesterday
    dm = daily.shift(1)                                          # only days before today
    X["yday_vs_lastwk"] = (dm / daily.shift(8)).reindex(idx.normalize()).to_numpy()  # is demand above last week?
    X["trend_7_28"] = (dm.rolling(7, min_periods=4).mean()
                       / dm.rolling(28, min_periods=14).mean()).reindex(idx.normalize()).to_numpy()
    # --- extra recent-demand inputs (all from days before D)
    c = df["cnt"]
    past7 = pd.concat([c.shift(24 * k) for k in range(1, 8)], axis=1)
    X["same_hr_7d"] = past7.mean(axis=1)                       # same hour, average of the last 7 days
    X["same_hr_7d_max"] = past7.max(axis=1)
    X["d7_mean"] = daily.shift(1).rolling(7, min_periods=4).mean().reindex(day).to_numpy()
    X["lastwk_day_mean"] = daily.shift(7).reindex(day).to_numpy()
    wk = np.vstack([daily.shift(7 * k).reindex(day).to_numpy() for k in range(1, 5)])
    X["lvl4wk"] = pd.DataFrame(wk.T).mean(axis=1).to_numpy()     # average day level, last 4 weeks same weekday
    # --- same day last year: carries the year-end / holiday pattern the model met only once
    d7 = daily.shift(1).rolling(7, min_periods=4).mean()
    for nm, L in (("ly", 364), ("lyd", 366)):                 # 364 = same weekday, 366 = same date (2012 is leap)
        ly7 = daily.shift(L + 1).rolling(7, min_periods=4).mean()   # the week before that day, last year
        X[nm] = c.shift(24 * L)
        X[nm + "_s"] = X[nm] * (d7 / ly7).reindex(day).to_numpy()  # scaled by this year's growth
        X[nm + "_dayratio"] = (daily.shift(L) / ly7).reindex(day).to_numpy()  # how unusual that day was
    X["temp_clim"] = clim.reindex(pd.MultiIndex.from_arrays([idx.month, idx.hour])).to_numpy()
    # "expected weather" = what the operator can see at midnight: yesterday's
    X["temp_p"] = df["temp"].shift(24)
    X["hum_p"] = df["hum"].shift(24)
    X["wind_p"] = df["windspeed"].shift(24)
    X["wsit_p"] = df["weathersit"].shift(24)
    X["temp_ymean"] = df["temp"].groupby(day).mean().shift(1).reindex(day).to_numpy()   # yesterday's average
    t23 = df["temp"][idx.hour == 23]; t23.index = t23.index.normalize()
    X["temp_last"] = t23.shift(1).reindex(day).to_numpy()                                 # last reading before midnight
    wet = (df["weathersit"] >= 3).astype(float).groupby(day).mean()
    X["rain_y"] = wet.shift(1).reindex(day).to_numpy()                                    # share of yesterday that was wet
    return X[ALL_FEATURES]