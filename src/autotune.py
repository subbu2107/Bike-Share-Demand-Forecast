"""
autotune.py - let the data pick the settings that give the lowest error.

Used by:   python -m src.backtest --auto [--trials 30] [--minutes 8]

How it learns (in simple words)
  1. Start from the current default settings and measure the error (MAE) on two
     validation blocks = the 56 days BEFORE the test period (the test days are never touched).
  2. Try random settings (loss function, tree size, learning rate, history length, which inputs,
     how much recent days count ...). Keep the best.
  3. Then "hill-climb": change one or two settings of the best one and keep any change that lowers
     the error.
  4. Return the best settings. backtest.py then trains with them and forecasts the test days.
"""
import random
import time

import numpy as np
import pandas as pd

from . import features as F
from .backtest import rolling_forecast, metrics, gbm_factory, DAY

DEFAULT = dict(blend_l1=True, lag_set="full", use_weather=True, window_days=None, num_leaves=31, learning_rate=0.06,
               n_estimators=300, min_child_samples=20, reg_lambda=0.0, objective="poisson",
               recency_halflife=None, downweight_storm=True)


def space(fast):
    return {
        "lag_set": ["short + weekly", "full"],
        "use_weather": [True, False],
        "window_days": [180, 365, None],
        "num_leaves": [15, 31, 63, 127, 255, 511],
        "learning_rate": [0.03, 0.06, 0.1],
        "n_estimators": [100, 200] if fast else [200, 400, 700],
        "min_child_samples": [10, 20, 50],
        "reg_lambda": [0.0, 1.0, 10.0],
        "objective": ["poisson", "regression_l1", "tweedie"],
        "recency_halflife": [None, 90, 180],
        "downweight_storm": [False, True],
        "blend_l1": [True, False],
    }


def diff_text(cfg):
    d = {k: v for k, v in cfg.items() if DEFAULT.get(k) != v}
    return ", ".join(f"{k}={v}" for k, v in d.items()) or "defaults"


def search(df, test_start, fast=False, trials=30, minutes=None, folds=2, seed=0):
    rng, y = random.Random(seed), df["cnt"]
    sp = space(fast)
    min_start = df.index[0] + 28 * DAY
    fold_data = []
    for k in range(1, folds + 1):                         # blocks right before the test period
        start = test_start - F.TEST_DAYS * DAY * k
        fold_data.append((F.build(df, F.compute_clim(df, start)),
                          pd.date_range(start, periods=F.TEST_DAYS)))
    default = dict(DEFAULT, n_estimators=100 if fast else 300)
    cache, rows = {}, []

    def evaluate(cfg):
        key = repr(sorted(cfg.items(), key=lambda kv: kv[0]))
        if key not in cache:
            t, maes, rmses = time.time(), [], []
            for X, days in fold_data:
                p = rolling_forecast(gbm_factory(cfg, 300), X, y, days, window_days=cfg["window_days"],
                                     refit_every=7, min_start=min_start)
                mae, rmse = metrics(p, y.loc[p.index])
                maes.append(mae); rmses.append(rmse)
            cache[key] = (float(np.mean(maes)), float(np.mean(rmses)), time.time() - t)
        return cache[key]

    def record(cfg, label):
        mae, rmse, sec = evaluate(cfg)
        rows.append(dict(setting=label, value=diff_text(cfg), val_mae=round(mae, 2),
                         val_rmse=round(rmse, 2), seconds=round(sec, 1), chosen=False))
        print(f"  {label:>9}: validation MAE {mae:6.2f}  ({diff_text(cfg)})")
        return mae

    best_cfg, best_label = dict(default), "default"
    best_mae = record(best_cfg, "default")
    default_mae = best_mae
    n_random = max(6, trials // 2)
    t0 = time.time()
    for i in range(1, trials):
        if minutes and (time.time() - t0) / 60 > minutes:
            print("  time budget reached")
            break
        if i <= n_random:                                              # explore
            cfg = {k: rng.choice(v) for k, v in sp.items()}
        else:                                                           # improve the best one
            cfg = dict(best_cfg)
            for k in rng.sample(list(sp), rng.choice([1, 2])):
                cfg[k] = rng.choice(sp[k])
        mae = record(cfg, f"trial {i}")
        if mae < best_mae:
            best_mae, best_cfg, best_label = mae, cfg, f"trial {i}"
    # LEAF SWEEP: more leaves lowered the error, so keep doubling them while the VALIDATION error keeps
    # falling (stop after 2 doublings in a row with no gain). Test days are never used to decide.
    leaves, misses = best_cfg["num_leaves"], 0
    while leaves < 2048 and misses < 2:
        if minutes and (time.time() - t0) / 60 > minutes:
            break
        leaves *= 2
        cfg = dict(best_cfg, num_leaves=leaves)
        mae = record(cfg, f"leaves {leaves}")
        if mae < best_mae - 1e-9:
            best_mae, best_cfg, best_label, misses = mae, cfg, f"leaves {leaves}", 0
        else:
            misses += 1
    for r in rows:
        r["chosen"] = (r["setting"] == best_label)
    print(f"\n  Validation MAE: default {default_mae:.2f} -> tuned {best_mae:.2f} "
          f"({(best_mae / default_mae - 1) * 100:+.1f}%)")
    table = pd.DataFrame(rows).sort_values("val_mae").reset_index(drop=True)
    return best_cfg, table