"""
diagnose.py - WHY is predicted different from actual?   Run: python -m src.diagnose

Reads the files made by backtest and prints: size of the error as % of demand, whether the model is
too high or too low overall (bias), error by hour, error by type of day, the worst days (with the
weather that really happened, for diagnosis only), and sanity checks that catch bugs.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from . import features as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hour.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model", default="gbm", choices=["gbm", "baseline", "ets"])
    a = ap.parse_args()
    out, m = Path(a.out), a.model
    p = pd.read_csv(out / "predictions_test.csv", index_col=0, parse_dates=True)
    df = F.load(a.data)
    ok = p["actual"].notna()
    q = p[ok].copy()
    q["err"] = q[m] - q["actual"]
    q["abs"] = q["err"].abs()
    q["day"] = q.index.normalize()
    day_info = df.groupby(df.index.normalize()).agg(holiday=("holiday", "max"), workingday=("workingday", "max"),
                                                    worst_weather=("weathersit", "max"))
    q = q.join(day_info, on="day")

    mean_d, mae = q["actual"].mean(), q["abs"].mean()
    print(f"=== {m} over the last 28 days ({len(q)} hours) ===")
    print(f"Average demand      : {mean_d:.1f} rentals per hour")
    print(f"MAE                 : {mae:.1f}   RMSE: {np.sqrt((q['err'] ** 2).mean()):.1f}")
    print(f"Error as % of demand: {100 * q['abs'].sum() / q['actual'].sum():.1f}%   (lower is better)")
    print(f"Bias (pred - actual): {q['err'].mean():+.1f}   ({'too HIGH overall' if q['err'].mean() > 0.2 * mae else 'too LOW overall' if q['err'].mean() < -0.2 * mae else 'no big overall tilt'})")
    print(f"Correlation         : {np.corrcoef(q[m], q['actual'])[0, 1]:.3f}")

    print("\n--- Error by hour of day (MAE | average demand) ---")
    h = q.groupby(q.index.hour).agg(MAE=("abs", "mean"), demand=("actual", "mean")).round(1)
    print(h.T.to_string())

    print("\n--- Error by type of day ---")
    q["type"] = np.where(q["holiday"] == 1, "holiday", np.where(q["workingday"] == 1, "working day", "weekend"))
    print(q.groupby("type").agg(hours=("abs", "size"), MAE=("abs", "mean"), pct_of_demand=("abs", lambda s: 0)).drop(columns="pct_of_demand").round(1).to_string())

    print("\n--- Worst 6 days (weather 1=clear ... 4=heavy rain/snow is what REALLY happened) ---")
    d = q.groupby("day").agg(MAE=("abs", "mean"), bias=("err", "mean"), holiday=("holiday", "max"),
                             worst_weather=("worst_weather", "max")).sort_values("MAE", ascending=False).head(6).round(1)
    print(d.to_string())

    print("\n--- Sanity checks ---")
    ratio = q[m].sum() / q["actual"].sum()
    flags = []
    if not 0.8 <= ratio <= 1.2: flags.append(f"total predicted / total actual = {ratio:.2f}: far from 1, check data or scaling")
    if q[m].std() < 1: flags.append("predictions are almost constant: model is not working")
    if (q[m] <= 0).mean() > 0.2: flags.append("many predictions are zero")
    if len(q) < 600: flags.append(f"only {len(q)} of 672 test hours exist: rows are missing in the data")
    print("\n".join("WARNING: " + f for f in flags) if flags else "No bug-like problems found.")

    print("\n--- Likely reasons ---")
    peak = h["MAE"].nlargest(3).index.tolist()
    print(f"* Largest errors are at hours {peak}: big demand there means big absolute misses (error % is the fairer measure).")
    hol = q[q["holiday"] == 1]
    if len(hol): print(f"* Holiday hours: MAE {hol['abs'].mean():.1f} vs {q[q['holiday'] == 0]['abs'].mean():.1f} on normal days (few holidays in training).")
    bad = q[q["worst_weather"] >= 3]
    if len(bad): print(f"* Days with real rain/snow: MAE {bad['abs'].mean():.1f} vs {q[q['worst_weather'] < 3]['abs'].mean():.1f} otherwise (weather is unknown at midnight).")
    if abs(q["err"].mean()) > 0.2 * mae: print("* Overall tilt: the level of demand is off (growth or season); level inputs and recent-weight settings matter.")
    print("\nTo measure how much weather is worth:  python -m src.weather_experiment")


if __name__ == "__main__":
    main()
