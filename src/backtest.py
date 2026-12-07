"""
backtest.py - rolling 24-hour-ahead forecasts, tuning, comparison table.

Run:   python -m src.backtest            (full run)
       python -m src.backtest --fast     (smaller/faster, for a quick check)

What it does
  1. TUNING on a validation block = the 28 days BEFORE the test period.
     (The test period is never used to choose anything.)
  2. Runs baseline, Holt-Winters and tuned LightGBM on validation and test.
  3. For every test day D: trains only on data before D, predicts the 24 hours
     of D. Then moves to the next day (a true rolling forecast).
  4. Saves predictions, error tables, run times, tuning table and one saved
     LightGBM per test day (so the app can explain exactly that model).
"""
import argparse, json, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import features as F
from .models import Baseline, GBM, ETS, interval

DAY = pd.Timedelta(days=1)


def rolling_forecast(make_model, X, y, days, window_days=None, refit_every=1,
                     min_start=None, on_model=None):
    """For each day: fit on rows strictly before the day, predict its 24 hours."""
    out, model = [], None
    for i, day in enumerate(days):
        if model is None or i % refit_every == 0:
            lo = day - window_days * DAY if window_days else X.index[0]
            if min_start is not None:
                lo = max(lo, min_start)
            m = (X.index >= lo) & (X.index < day)        # strictly before the day
            model = make_model().fit(X.loc[m], y.loc[m])
            if on_model is not None:
                on_model(day, model)
        idx = pd.date_range(day, periods=24, freq="h")
        out.append(pd.Series(model.predict(X.loc[idx]), index=idx))
    return pd.concat(out)


def metrics(pred, actual):
    """MAE and RMSE over hours that really exist in the data."""
    ok = actual.notna()
    e = pred[ok] - actual[ok]
    return float(e.abs().mean()), float(np.sqrt((e ** 2).mean()))


GBM_KEYS = ["objective", "learning_rate", "min_child_samples", "reg_lambda",
            "recency_halflife", "downweight_storm", "blend_l1"]

# Best settings found on the two validation blocks before the test period (Oct 9 - Dec 3 2012):
# all history (keeps last year's Christmas), extra recent-demand + last-year inputs (in "full"),
# average of a Poisson and an L1 LightGBM.
BEST = dict(lag_set="full", use_weather=True, window_days=None, num_leaves=31, learning_rate=0.06,
            n_estimators=300, min_child_samples=20, reg_lambda=0.0, objective="poisson",
            recency_halflife=None, downweight_storm=True, blend_l1=True)


def wape(pred, actual):
    """Total absolute error as a % of total demand (easier to judge than raw rentals)."""
    ok = actual.notna()
    return float(100 * (pred[ok] - actual[ok]).abs().sum() / actual[ok].sum())


def error_band(pred, actual):
    """10th and 90th percentile of actual/predicted, from validation hours with pred >= 30."""
    ok = actual.notna() & (pred >= 30)
    r = actual[ok] / pred[ok]
    return float(r.quantile(0.10)), float(r.quantile(0.90))


def gbm_factory(cfg, n_est):
    feats = F.features_for(cfg["lag_set"], cfg["use_weather"])
    extra = {k: cfg[k] for k in GBM_KEYS if k in cfg}
    return lambda: GBM(feats, num_leaves=cfg["num_leaves"],
                       n_estimators=cfg.get("n_estimators", n_est), **extra)


def tune(df, test_start, fast):
    """One-setting-at-a-time tuning on the validation block (greedy)."""
    val_start = test_start - F.TEST_DAYS * DAY
    X = F.build(df, F.compute_clim(df, val_start))      # climate table: pre-validation data only
    y = df["cnt"]
    days = pd.date_range(val_start, periods=F.TEST_DAYS)
    min_start = df.index[0] + 28 * DAY
    n_est = 100 if fast else 300
    grid = {
        "lag_set": ["calendar only", "last week only", "short + weekly", "full"],
        "use_weather": [False, True],
        "window_days": [180, 365, None] if not fast else [180, None],
        "num_leaves": [7, 15, 31, 63, 127, 255] if not fast else [15, 31, 63],
    }
    current = {"lag_set": "full", "use_weather": True, "window_days": None, "num_leaves": 31,
               "downweight_storm": True, "blend_l1": True}
    cache, rows = {}, []
    for param, values in grid.items():
        scores = {}
        for v in values:
            cfg = dict(current, **{param: v})
            key = tuple(sorted(cfg.items(), key=lambda kv: kv[0]))
            if key not in cache:
                t = time.time()
                p = rolling_forecast(gbm_factory(cfg, n_est), X, y, days,
                                     window_days=cfg["window_days"], refit_every=7,
                                     min_start=min_start)
                mae, rmse = metrics(p, y.loc[p.index])
                cache[key] = (mae, rmse, time.time() - t)
            scores[v] = cache[key]
            print(f"  tuning {param}={v}: validation MAE {cache[key][0]:.2f}")
        best = min(scores, key=lambda v: scores[v][0])
        for v, (mae, rmse, sec) in scores.items():
            rows.append(dict(setting=param, value="all history" if v is None else str(v),
                             val_mae=round(mae, 2), val_rmse=round(rmse, 2),
                             seconds=round(sec, 1), chosen=(v == best)))
        current[param] = best
    return current, pd.DataFrame(rows)


def run_all(df, X, y, days, best, n_est, save_dir=None):
    """Run the three approaches over `days`. Returns predictions and run times."""
    min_start = df.index[0] + 28 * DAY
    preds, secs = {}, {}

    t = time.time()
    preds["baseline"] = rolling_forecast(Baseline, X, y, days)
    secs["baseline"] = time.time() - t

    t = time.time()
    preds["ets"] = rolling_forecast(ETS, X, y, days)       # refit every day (24 h ahead)
    secs["ets"] = time.time() - t

    def save(day, model):
        if save_dir is not None:
            joblib.dump(model, Path(save_dir) / f"gbm_{day:%Y-%m-%d}.joblib", compress=3)

    t = time.time()
    preds["gbm"] = rolling_forecast(gbm_factory(best, n_est), X, y, days,
                                    window_days=best["window_days"], refit_every=1,
                                    min_start=min_start, on_model=save)
    secs["gbm"] = time.time() - t
    return preds, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hour.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--fast", action="store_true", help="smaller models, fewer tuning options")
    ap.add_argument("--auto", action="store_true", help="automatic search that lowers the validation loss")
    ap.add_argument("--best", action="store_true",
                    help="skip tuning: use the settings saved by the last tuning run (outputs/best_settings.json), "
                         "or the built-in BEST settings if that file does not exist")
    ap.add_argument("--trials", type=int, default=30, help="number of settings to try with --auto")
    ap.add_argument("--minutes", type=float, default=None, help="time budget for --auto")
    a = ap.parse_args()
    out = Path(a.out); (out / "models").mkdir(parents=True, exist_ok=True)
    n_est = 100 if a.fast else 300

    df = F.load(a.data)
    y = df["cnt"]
    test_start = F.test_start_of(df)
    test_days = pd.date_range(test_start, periods=F.TEST_DAYS)
    val_start = test_start - F.TEST_DAYS * DAY
    val_days = pd.date_range(val_start, periods=F.TEST_DAYS)
    print(f"Test period: {test_days[0]:%Y-%m-%d} to {test_days[-1]:%Y-%m-%d} (held out)")

    print("Tuning on the days before the test period...")
    saved = out / "best_settings.json"
    if a.best:
        if saved.exists():
            best = json.loads(saved.read_text())
            print(f"Using the settings saved by the last tuning run ({saved}) - no search.")
        else:
            best = dict(BEST)
            print("No saved settings found - using the built-in BEST settings.")
        old = out / "tuning.csv"                     # keep the table from the run that found these settings
        tuning = pd.read_csv(old) if old.exists() else pd.DataFrame(
            [dict(setting="fixed", value=str(best), val_mae=None, val_rmse=None, seconds=None, chosen=True)])
    elif a.auto:
        from .autotune import search
        best, tuning = search(df, test_start, fast=a.fast, trials=a.trials, minutes=a.minutes)
    else:
        best, tuning = tune(df, test_start, a.fast)
    print("Chosen settings:", best)
    if not a.best:                                    # remember the winner for the next run with --best
        saved.write_text(json.dumps(best, indent=2))
        print(f"Saved to {saved}. Next time run:  python -m src.backtest --best")

    labels = {"baseline": "Same hour last week (baseline)",
              "ets": "Holt-Winters, weekly pattern (classical time series)",
              "gbm": "LightGBM, tuned (calendar + lag + expected weather)"}

    print("Validation run (used to pick the model)...")
    Xv = F.build(df, F.compute_clim(df, val_start))
    pv, _ = run_all(df, Xv, y, val_days, best, n_est)
    val_mae = {k: metrics(p, y.loc[p.index])[0] for k, p in pv.items()}

    print("Test run (rolling 24h-ahead, one fit per day)...")
    Xt = F.build(df, F.compute_clim(df, test_start))
    pt, secs = run_all(df, Xt, y, test_days, best, n_est, save_dir=out / "models")

    actual = y.loc[pt["gbm"].index]
    rows = []
    for k in ["baseline", "ets", "gbm"]:
        mae, rmse = metrics(pt[k], actual)
        rows.append(dict(key=k, model=labels[k], val_mae=round(val_mae[k], 2),
                         test_mae=round(mae, 2), test_rmse=round(rmse, 2),
                         seconds_28_days=round(secs[k], 1),
                         explainable="yes" if k != "ets" else "no"))
    for r_ in rows:
        r_["test_wape_pct"] = round(wape(pt[r_["key"]], actual), 1)
    comp = pd.DataFrame(rows)
    base = comp.loc[comp.key == "baseline", "test_mae"].iloc[0]
    comp["mae_vs_baseline_pct"] = ((comp.test_mae / base - 1) * 100).round(1)
    comp["selected"] = comp.val_mae == comp.val_mae.min()     # chosen on validation, not test
    comp.to_csv(out / "comparison.csv", index=False)
    tuning.to_csv(out / "tuning.csv", index=False)

    pred = pd.DataFrame({"actual": actual, **pt})
    pred.index.name = "ts"
    pred.to_csv(out / "predictions_test.csv")

    daily = []
    for k in ["baseline", "ets", "gbm"]:
        for d in test_days:
            idx = pd.date_range(d, periods=24, freq="h")
            mae, _ = metrics(pt[k].loc[idx], y.loc[idx])
            daily.append(dict(date=d.date(), model=k, mae=round(mae, 2),
                              holiday=int(df.loc[d, "holiday"]),
                              total_pred=round(pt[k].loc[idx].sum()),
                              total_actual=round(y.loc[idx].sum())))
    pd.DataFrame(daily).to_csv(out / "daily_metrics.csv", index=False)

    bands = {}
    for k in ["baseline", "ets", "gbm"]:
        lo, hi = error_band(pv[k], y.loc[pv[k].index])          # learned on validation only
        blo, bhi = interval(pt[k].to_numpy(), lo, hi)
        inside = float(((actual.to_numpy() >= blo) & (actual.to_numpy() <= bhi))[actual.notna().to_numpy()].mean() * 100)
        bands[k] = dict(lo=round(lo, 3), hi=round(hi, 3), test_coverage_pct=round(inside, 1))
    meta = dict(bands=bands, test_start=str(test_start.date()), test_end=str(test_days[-1].date()),
                val_start=str(val_start.date()), best=best, n_estimators=n_est,
                selected=str(comp.loc[comp.selected, "key"].iloc[0]),
                labels=labels)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    print("\nMeasuring how reliable the model is on unusual days (past year, out-of-sample)...")
    from .calibrate import calibrate, save as save_calib
    calib, days_df = calibrate(df, best, n_est, test_start)
    save_calib(calib, days_df, out)

    print("\n" + comp.drop(columns=["key"]).to_string(index=False))
    print(f"\nLightGBM forecasts for all 28 test days took {secs['gbm']:.0f} s "
          f"(limit: 600 s).")


if __name__ == "__main__":
    main()