"""
calibrate.py - how reliable is the model on unusual days? (the evidence behind the confidence level)

Run automatically by  python -m src.backtest  or on its own:  python -m src.calibrate

For each of the ~52 weeks BEFORE the test period it makes out-of-sample forecasts (the model never saw the
days it predicts) and measures each day's error as a % of that day's demand. Days are grouped as:
    ordinary | holiday | holiday period (year-end or next to a holiday) | after bad weather

Two things keep the evidence fair:
  1. MATCHED COMPARISON. An unusual day is compared with ordinary days in the SAME 28-day block (same fitted model,
     same season), not with the whole year. Otherwise a weak early model or a hard season would look like a
     "holiday effect".
  2. SEEN vs NEW. A day only counts as evidence of "how the model does on this kind of day" if the model had already
     trained on at least 3 such days. Days of a kind the model had hardly met (for example its very first
     year-end) are kept separately, because the model is no longer that new when it forecasts the test period.

The result sets the confidence level in explain.assess_confidence. Test days are never used.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F, explain as E
from .backtest import rolling_forecast, gbm_factory, DAY

SHRINK_K = 3


def _classes(df, X, d):
    idx = pd.date_range(d, periods=24, freq="h")
    flags = E.day_flags(d, X.loc[idx].reset_index(drop=True), E.make_context(df, X, d))
    return sorted({c for c, _, _ in flags})


def _shrink(ratios, prior):
    """Measured ratio, pulled towards the cautious default when there are few days.
    With fewer than 3 comparable days nothing is measured: the cautious default is used."""
    n = len(ratios)
    measured = float(np.median(ratios)) if n else prior
    mult = prior if n < 3 else max(1.0, (n * measured + SHRINK_K * prior) / (n + SHRINK_K))
    return dict(n=int(n), measured=round(measured, 2), multiplier=round(mult, 2))


def calibrate(df, best, n_est, test_start, block=28):
    X = F.build(df, F.compute_clim(df, test_start))
    y = df["cnt"]
    min_start = df.index[0] + 28 * DAY
    # which kinds of day was each date, for the whole dataset (uses only what was known on that morning)
    all_days = pd.date_range(df.index[0].normalize(), df.index[-1].normalize())
    history = {f"{d:%Y-%m-%d}": ",".join(_classes(df, X, d)) for d in all_days}

    rows, d0 = [], max(test_start - 364 * DAY, df.index[0] + 180 * DAY)
    while d0 < test_start:
        d1 = min(d0 + block * DAY, test_start)
        days = pd.date_range(d0, d1 - DAY)
        p = rolling_forecast(gbm_factory(best, n_est), X, y, days, window_days=best["window_days"],
                             refit_every=block, min_start=min_start)
        for d in days:
            idx = pd.date_range(d, periods=24, freq="h")
            a = y.loc[idx]
            ok = a.notna()
            if ok.sum() < 18:
                continue
            err = float(100 * (p.loc[idx][ok] - a[ok]).abs().sum() / a[ok].sum())
            cl = history[f"{d:%Y-%m-%d}"]
            before = {c: sum(1 for k, v in history.items() if k < f"{d0:%Y-%m-%d}" and c in v.split(","))
                      for c in E.PRIOR}                                  # days of each kind the model trained on
            rows.append(dict(date=f"{d:%Y-%m-%d}", block=f"{d0:%Y-%m-%d}", error_pct=err, classes=cl,
                             **{f"seen_{c}": before[c] for c in E.PRIOR}))
        d0 = d1
    days_df = pd.DataFrame(rows)
    ordinary = days_df["classes"] == ""
    glob = float(days_df.loc[ordinary, "error_pct"].median())
    ctrl = days_df[ordinary].groupby("block")["error_pct"].agg(["median", "size"])
    days_df["control"] = days_df["block"].map(lambda b: ctrl.loc[b, "median"] if b in ctrl.index and ctrl.loc[b, "size"] >= 3 else glob)
    days_df["ratio"] = days_df["error_pct"] / days_df["control"]          # matched comparison
    calib = {"_normal": dict(n=int(ordinary.sum()), median_error_pct=round(glob, 2)), "_history": history}
    unseen_prior = {c: max(E.PRIOR[c], E.UNSEEN_PRIOR) for c in E.PRIOR}
    for c in E.PRIOR:
        has = days_df["classes"].apply(lambda v: c in v.split(","))
        seen = has & (days_df[f"seen_{c}"] >= E.MIN_SEEN)
        calib[c] = dict(seen=_shrink(days_df.loc[seen, "ratio"], E.PRIOR[c]),
                        unseen=_shrink(days_df.loc[has & ~seen, "ratio"], unseen_prior[c]))
    return calib, days_df


def save(calib, days_df, out):
    out = Path(out)
    (out / "confidence_calibration.json").write_text(json.dumps(calib, indent=1))
    days_df.round(3).to_csv(out / "confidence_calibration_days.csv", index=False)
    print("\nConfidence calibration (past year, out-of-sample, vs ordinary days in the same block):")
    print(f"  ordinary days: {calib['_normal']['n']}, median error {calib['_normal']['median_error_pct']}% of demand")
    for c in E.PRIOR:
        s, u = calib[c]["seen"], calib[c]["unseen"]
        print(f"  {E.CLASS_NAME[c]:>24}: model had met them before -> {s['n']:>3} days, x{s['measured']} (used x{s['multiplier']})"
              f" | new to the model -> {u['n']:>3} days, x{u['measured']} (used x{u['multiplier']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hour.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    meta = json.loads((Path(a.out) / "meta.json").read_text())
    df = F.load(a.data)
    calib, days_df = calibrate(df, meta["best"], meta["n_estimators"], F.test_start_of(df))
    save(calib, days_df, a.out)


if __name__ == "__main__":
    main()