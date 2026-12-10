"""Forecasting models sharing one interface.

Every forecaster exposes
    fit(y_train: pd.Series) -> self
    forecast(y: pd.Series, origins: array[int], H: int) -> ndarray (n_origins, H)
where origin ``o`` is the integer position of the LAST OBSERVED week; the
forecaster may only use ``y.iloc[:o + 1]`` and must return predictions for
positions o+1, ..., o+H. Multi-step forecasts are produced recursively
(predictions are fed back as lags), i.e. without access to the observed
values of the intermediate weeks.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import features as F
from .config import SEED, SEASON


def _future_dates(y: pd.Series, o: int, H: int) -> pd.DatetimeIndex:
    start = y.index[0] + pd.Timedelta(weeks=o + 1)
    return pd.date_range(start, periods=H, freq="W-MON")


# --------------------------------------------------------------------------
# Simple benchmarks
# --------------------------------------------------------------------------
class Naive:
    name = "Naive (last value)"

    def fit(self, y):
        return self

    def forecast(self, y, origins, H):
        v = y.values.astype(float)
        return np.repeat(v[np.asarray(origins)][:, None], H, axis=1)


class SeasonalNaive:
    name = "Seasonal naive (52 wk)"

    def fit(self, y):
        return self

    def forecast(self, y, origins, H):
        v = y.values.astype(float)
        out = np.empty((len(origins), H))
        for i, o in enumerate(origins):
            for h in range(1, H + 1):
                out[i, h - 1] = v[o + h - SEASON]
        return out


class MovingAverage:
    name = "Moving average (8 wk)"

    def __init__(self, window=8):
        self.window = window

    def fit(self, y):
        return self

    def forecast(self, y, origins, H):
        v = y.values.astype(float)
        m = np.array([v[o - self.window + 1:o + 1].mean() for o in origins])
        return np.repeat(m[:, None], H, axis=1)


# --------------------------------------------------------------------------
# Classical statistical time-series models (statsmodels state space)
# --------------------------------------------------------------------------
class StateSpaceForecaster:
    """Base for ARIMA / ETS: parameters estimated once on the training data,
    then the Kalman filter is run on the data observed up to each origin."""

    def forecast(self, y, origins, H):
        out = np.empty((len(origins), H))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i, o in enumerate(origins):
                hist = y.iloc[:o + 1]
                exog_h, exog_f = self._exog(hist.index), self._exog(_future_dates(y, o, H))
                r = self.res_.apply(hist.values.astype(float), exog=exog_h)
                out[i] = np.asarray(r.forecast(H, exog=exog_f))
        return np.clip(out, 0, None)

    def _exog(self, dates):
        return None


class ARIMAFourier(StateSpaceForecaster):
    """ARIMA(p,d,q) with K Fourier harmonics for annual seasonality
    (dynamic harmonic regression). (p,d,q,K) chosen by AICc on training data."""

    name = "ARIMA + Fourier"

    def __init__(self, p_max=3, q_max=3, d_values=(0, 1), K_values=(0, 1, 2)):
        self.grid = [(p, d, q, K) for p in range(p_max + 1) for d in d_values
                     for q in range(q_max + 1) for K in K_values]

    def _exog(self, dates):
        return F.fourier(dates, self.K_) if self.K_ else None

    def fit(self, y):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        best = (np.inf, None, None)
        v = y.values.astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for p, d, q, K in self.grid:
                if p + q == 0 and K == 0:
                    continue
                exog = F.fourier(y.index, K) if K else None
                trend = "c" if d == 0 else "n"
                try:
                    r = SARIMAX(v, exog=exog, order=(p, d, q), trend=trend).fit(disp=False)
                except Exception:
                    continue
                if np.isfinite(r.aicc) and r.aicc < best[0]:
                    best = (r.aicc, (p, d, q, K), r)
        self.aicc_, (p, d, q, self.K_), self.res_ = best[0], best[1], best[2]
        self.order_ = (p, d, q)
        self.name = f"ARIMA({p},{d},{q}) + Fourier(K={self.K_})"
        return self


class ETS(StateSpaceForecaster):
    """Exponential smoothing (simple / damped-trend), selected by AIC."""

    name = "Exponential smoothing"

    def fit(self, y):
        from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
        v = y.values.astype(float)
        best = (np.inf, None, None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for trend, damped in [(False, False), (True, True)]:
                r = ExponentialSmoothing(v, trend=trend, damped_trend=damped).fit(disp=False)
                if r.aic < best[0]:
                    best = (r.aic, (trend, damped), r)
        self.res_ = best[2]
        self.name = "ETS (damped trend)" if best[1][0] else "ETS (simple)"
        return self


# --------------------------------------------------------------------------
# Feature-based regressors with recursive multi-step forecasting
# --------------------------------------------------------------------------
class RecursiveRegressor:
    """Wraps any regressor with ``fit(X, y)``/``predict(X)``."""

    def __init__(self, estimator, name, transform=None, clip=True):
        self.estimator, self.name = estimator, name
        self.transform = transform or (lambda X, dates: X)
        self.clip = clip

    def fit(self, y):
        X, t = F.build_matrix(y)
        self.estimator.fit(self.transform(X.values, X.index), t.values)
        return self

    def predict_step(self, hist, dates):
        """hist: (n, >= MAX_LAG) past values; dates: target dates (n,)."""
        X = np.column_stack([F.calendar(dates), F.autoregressive(hist)])
        p = np.asarray(self.estimator.predict(self.transform(X, dates)), dtype=float)
        return np.clip(p, 0, None) if self.clip else p

    def forecast(self, y, origins, H, noise=None):
        v = y.values.astype(float)
        origins = np.asarray(origins)
        hist = np.vstack([v[o - F.MAX_LAG + 1:o + 1] for o in origins])
        out = np.empty((len(origins), H))
        base = y.index[0]
        for h in range(H):
            dates = pd.DatetimeIndex(base + pd.to_timedelta((origins + 1 + h) * 7, unit="D"))
            p = self.predict_step(hist, dates)
            out[:, h] = p
            fed = p if noise is None else np.clip(p + noise(h, len(p)), 0, None)
            hist = np.column_stack([hist[:, 1:], fed])
        return out

    def simulate(self, y, H, residuals, n_sim, rng):
        """Monte Carlo recursive simulation from the end of ``y`` with
        bootstrapped one-step residuals (prediction uncertainty that
        accumulates over the horizon)."""
        v = y.values.astype(float)
        hist = np.repeat(v[-F.MAX_LAG:][None, :], n_sim, axis=0)
        paths = np.empty((n_sim, H))
        dates = pd.date_range(y.index[-1] + pd.Timedelta(weeks=1), periods=H, freq="W-MON")
        for h in range(H):
            p = self.predict_step(hist, pd.DatetimeIndex([dates[h]] * n_sim))
            draw = np.clip(p + rng.choice(residuals, size=n_sim, replace=True), 0, None)
            paths[:, h] = draw
            hist = np.column_stack([hist[:, 1:], draw])
        return dates, paths


def glm_transform(X, dates):
    """Design for the negative-binomial regression: log-lags, Fourier(K=2)
    seasonal terms and a linear time trend (calendar columns replaced)."""
    ar = X[:, 3:]
    trend = (X[:, 0] - 2018) + (X[:, 2] - 1) / 52.0
    return np.column_stack([np.ones(len(X)), trend, np.log1p(ar), F.fourier(dates, 2)])


class NegBinGLM:
    """Negative binomial (NB2) count regression — a conventional statistical
    model that, unlike the original claim, can be non-linear in the inputs and
    used for prediction."""

    def fit(self, X, y):
        import statsmodels.api as sm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res_ = sm.NegativeBinomial(y, X).fit(disp=False, maxiter=500)
        return self

    def predict(self, X):
        return self.res_.predict(X)


def xgb_model(**params):
    from xgboost import XGBRegressor
    base = dict(random_state=SEED, n_jobs=1, objective="reg:squarederror")
    base.update(params)
    return XGBRegressor(**base)


def lgbm_model(**params):
    from lightgbm import LGBMRegressor
    base = dict(random_state=SEED, n_jobs=1, verbose=-1)
    base.update(params)
    return LGBMRegressor(**base)


XGB_GRID = {
    "learning_rate": [0.05, 0.07, 0.1, 0.12],
    "max_depth": [3, 4, 5],
    "n_estimators": [250, 300, 350],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.8, 0.9, 1.0],
}

LGBM_GRID = {
    "learning_rate": [0.03, 0.05, 0.1],
    "n_estimators": [100, 200, 350],
    "num_leaves": [7, 15, 31],
    "min_child_samples": [5, 10, 20],
    "reg_alpha": [0.0, 0.1],
    "reg_lambda": [0.0, 1.0],
}
