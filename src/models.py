"""
models.py - the three forecasters. All share the same tiny interface:
    model.fit(X_train, y_train)      learn from the past
    model.predict(X_rows)            predict those rows
"""
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from statsmodels.tsa.holtwinters import ExponentialSmoothing


class Baseline:
    """Same hour last week. Falls back to the 4-week average, then yesterday."""
    name = "Same hour last week"
    features = ["lag_168", "same_hr_4wk", "lag_24"]

    def fit(self, X, y):
        return self

    def predict(self, X):
        p = X["lag_168"].fillna(X["same_hr_4wk"]).fillna(X["lag_24"]).fillna(0.0)
        return p.to_numpy(dtype=float)


class GBM:
    """Gradient boosting (LightGBM) on calendar, lag and expected-weather features.
    Settings that the auto-tuner can adjust: objective (loss), learning rate, tree size,
    regularisation, and how much more recent days count (recency_halflife, in days)."""
    name = "LightGBM"

    def __init__(self, features, num_leaves=31, n_estimators=300, learning_rate=0.06, seed=0,
                 objective="poisson", min_child_samples=20, reg_lambda=0.0,
                 colsample_bytree=0.9, recency_halflife=None, downweight_storm=False, blend_l1=False):
        self.features = list(features)
        self.num_leaves, self.n_estimators, self.learning_rate = num_leaves, n_estimators, learning_rate
        self.seed, self.objective = seed, objective
        self.min_child_samples, self.reg_lambda, self.colsample_bytree = min_child_samples, reg_lambda, colsample_bytree
        self.recency_halflife, self.downweight_storm = recency_halflife, downweight_storm
        self.blend_l1 = blend_l1                       # also fit an L1 (median) model and average the two

    def fit(self, X, y):
        ok = y.notna().to_numpy()
        idx = X.index[ok]
        w = np.ones(len(idx))
        if self.recency_halflife:                      # newer days count more
            age = ((X.index.max() - idx) / pd.Timedelta(days=1)).to_numpy()
            w *= 0.5 ** (age / self.recency_halflife)
        if self.downweight_storm:                      # Hurricane Sandy days are abnormal
            w[((idx >= "2012-10-29") & (idx < "2012-10-31"))] *= 0.1
        params = dict(objective=self.objective, n_estimators=self.n_estimators,
                      learning_rate=self.learning_rate, num_leaves=self.num_leaves,
                      min_child_samples=self.min_child_samples, reg_lambda=self.reg_lambda,
                      subsample=0.8, subsample_freq=1, colsample_bytree=self.colsample_bytree,
                      random_state=self.seed, verbose=-1)
        if self.objective == "tweedie":
            params["tweedie_variance_power"] = 1.3
        self.model = lgb.LGBMRegressor(**params)
        self.model.fit(X.loc[ok, self.features], y[ok], sample_weight=w)
        self.model_l1 = None
        if getattr(self, "blend_l1", False) and self.objective != "regression_l1":
            p1 = {k: v for k, v in params.items() if k != "tweedie_variance_power"}
            p1["objective"] = "regression_l1"
            self.model_l1 = lgb.LGBMRegressor(**p1).fit(X.loc[ok, self.features], y[ok], sample_weight=w)
        return self

    def predict(self, X):
        p = self.model.predict(X[self.features])
        if getattr(self, "model_l1", None) is not None:
            p = 0.5 * (p + self.model_l1.predict(X[self.features]))
        return np.clip(p, 0, None)


class ETS:
    """Classical time-series model: Holt-Winters with a weekly (168 h) pattern,
    fitted on the last few weeks of rentals only (no other inputs)."""
    name = "Holt-Winters (weekly pattern)"
    features = []

    def __init__(self, weeks=8):
        self.weeks = weeks

    def fit(self, X, y):
        s = y.iloc[-self.weeks * 168:].astype(float)
        s = s.interpolate(limit_direction="both").clip(lower=0)   # past data only
        self.last = s.index[-1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = ExponentialSmoothing(
                s.to_numpy(), trend=None, seasonal="add", seasonal_periods=168,
                initialization_method="heuristic").fit()
        return self

    def predict(self, X):
        h = int((X.index[-1] - self.last) / pd.Timedelta(hours=1))
        fc = np.asarray(self.res.forecast(h))[-len(X):]
        return np.clip(fc, 0, None)


def interval(pred, lo, hi):
    """Likely range around a forecast. lo/hi are the 10th/90th percentiles of
    (actual / predicted) measured on the validation block (before the test period)."""
    pred = np.asarray(pred, dtype=float)
    return np.clip(np.minimum(pred * lo, pred - 10), 0, None), np.maximum(pred * hi, pred + 10)