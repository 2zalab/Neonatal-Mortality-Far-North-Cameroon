"""Strictly past-only feature construction.

For the target week t (deaths y_t) every predictor uses information available
at the end of week t-1:

    lag_k  = y_{t-k},                     k = 1, 2, 3
    rm4    = (y_{t-1} + ... + y_{t-4}) / 4
    rm8    = (y_{t-1} + ... + y_{t-8}) / 8
    year, month, iso_week of week t (deterministic calendar terms)

The SAME function is used to build the training matrix and to generate
recursive multi-step forecasts, which guarantees that no observed value of
the target (or of intermediate weeks, when forecasting h > 1 steps ahead)
enters the predictors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["year", "month", "iso_week", "lag1", "lag2", "lag3", "rm4", "rm8"]
MAX_LAG = 8


def calendar(dates: pd.DatetimeIndex) -> np.ndarray:
    dates = pd.DatetimeIndex(dates)
    return np.column_stack([
        dates.year.values,
        dates.month.values,
        dates.isocalendar().week.values.astype(int),
    ]).astype(float)


def autoregressive(history: np.ndarray) -> np.ndarray:
    """history: array (n_series, >= MAX_LAG) of PAST values (last col = t-1)."""
    h = np.atleast_2d(history)
    return np.column_stack([
        h[:, -1], h[:, -2], h[:, -3],
        h[:, -4:].mean(axis=1),
        h[:, -8:].mean(axis=1),
    ])


def build_matrix(y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Supervised design matrix for one-step-ahead learning."""
    v = y.values.astype(float)
    rows = [v[t - MAX_LAG:t] for t in range(MAX_LAG, len(v))]
    ar = autoregressive(np.vstack(rows))
    cal = calendar(y.index[MAX_LAG:])
    X = pd.DataFrame(np.column_stack([cal, ar]), index=y.index[MAX_LAG:], columns=FEATURES)
    return X, y.iloc[MAX_LAG:].astype(float)


def fourier(dates: pd.DatetimeIndex, K: int, period: float = 52.1775) -> np.ndarray:
    """Fourier seasonal terms based on ISO-week position within the year."""
    if K == 0:
        return np.empty((len(dates), 0))
    t = (pd.DatetimeIndex(dates).dayofyear.values - 1) / 7.0
    cols = []
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / period), np.cos(2 * np.pi * k * t / period)]
    return np.column_stack(cols)
