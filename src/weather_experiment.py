"""
weather_experiment.py - HOW MUCH would knowing the weather help?   Run: python -m src.weather_experiment

Trains the tuned model twice over the last 28 days:
  1. LEGITIMATE : weather only from yesterday and earlier (what an operator knows at midnight)
  2. ORACLE     : also given the REAL weather of each forecast hour (NOT knowable at midnight)
The gap is the part of the error caused by not knowing tomorrow's weather. Report it in the write-up as
an upper bound. The ORACLE model must never be used in the app or the final results.
"""
import argparse, json
from pathlib import Path
import pandas as pd
from . import features as F
from .backtest import rolling_forecast, metrics, wape, GBM_KEYS
from .models import GBM

DAY = pd.Timedelta(days=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hour.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    meta = json.loads((Path(a.out) / "meta.json").read_text())
    best = meta["best"]
    df = F.load(a.data)
    y = df["cnt"]
    ts = F.test_start_of(df)
    days = pd.date_range(ts, periods=F.TEST_DAYS)
    X = F.build(df, F.compute_clim(df, ts))
    true_w = pd.DataFrame({"true_temp": df["temp"], "true_hum": df["hum"],
                           "true_wind": df["windspeed"], "true_wsit": df["weathersit"]})
    X2 = pd.concat([X, true_w], axis=1)
    feats = F.features_for(best["lag_set"], best["use_weather"])
    extra = {k: best[k] for k in GBM_KEYS if k in best}
    n_est = best.get("n_estimators", meta["n_estimators"])
    min_start = df.index[0] + 28 * DAY

    def run(features, XX):
        return rolling_forecast(lambda: GBM(features, num_leaves=best["num_leaves"], n_estimators=n_est, **extra),
                                XX, y, days, window_days=best["window_days"], refit_every=1, min_start=min_start)

    legit = run(feats, X)
    oracle = run(feats + list(true_w.columns), X2)
    act = y.loc[legit.index]
    ml, mo = metrics(legit, act), metrics(oracle, act)
    print(f"{'':32}{'MAE':>8}{'RMSE':>8}{'% of demand':>13}")
    print(f"{'Legitimate (yesterday weather)':32}{ml[0]:8.2f}{ml[1]:8.2f}{wape(legit, act):12.1f}%")
    print(f"{'ORACLE (real weather, not allowed)':32}{mo[0]:8.2f}{mo[1]:8.2f}{wape(oracle, act):12.1f}%")
    print(f"\nNot knowing the weather costs about {ml[0] - mo[0]:.1f} rentals per hour of MAE "
          f"({(1 - mo[0] / ml[0]) * 100:.0f}% of the error). Use this as an upper bound in your write-up only.")


if __name__ == "__main__":
    main()
