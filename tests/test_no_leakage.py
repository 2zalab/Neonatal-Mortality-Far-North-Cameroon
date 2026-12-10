"""Guards against the target leakage present in the first submission."""
import numpy as np
import pandas as pd

from nnm_forecast import features as F
from nnm_forecast import models as M


def toy(n=80, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=n, freq="W-MON")
    return pd.Series(rng.poisson(7, n).astype(float), index=idx)


def test_features_use_only_past_values():
    y = toy()
    X, t = F.build_matrix(y)
    # changing y_t must not change any predictor of week t
    y2 = y.copy()
    y2.iloc[40] += 100
    X2, _ = F.build_matrix(y2)
    row = y.index[40]
    assert np.allclose(X.loc[row].values, X2.loc[row].values)
    # ... but it must change the predictors of week t+1
    assert not np.allclose(X.loc[y.index[41]].values, X2.loc[y.index[41]].values)


def test_rolling_means_exact_definition():
    y = toy()
    X, _ = F.build_matrix(y)
    t = 30
    assert np.isclose(X.loc[y.index[t], "rm4"], y.iloc[t - 4:t].mean())
    assert np.isclose(X.loc[y.index[t], "rm8"], y.iloc[t - 8:t].mean())
    assert X.loc[y.index[t], "lag1"] == y.iloc[t - 1]


def test_recursive_forecast_ignores_future_and_intermediate_values():
    y = toy()
    m = M.RecursiveRegressor(M.xgb_model(n_estimators=20), "x").fit(y.iloc[:60])
    f1 = m.forecast(y, [59], 4)
    y2 = y.copy()
    y2.iloc[60:] = 999.0          # observed values after the origin
    f2 = m.forecast(y2, [59], 4)
    assert np.allclose(f1, f2)


def test_one_step_recursive_equals_direct_prediction():
    y = toy()
    m = M.RecursiveRegressor(M.lgbm_model(n_estimators=20), "l").fit(y.iloc[:60])
    X, _ = F.build_matrix(y)
    direct = m.estimator.predict(X.loc[[y.index[65]]].values)
    rec = m.forecast(y, [64], 1)[0, 0]
    assert np.isclose(max(direct[0], 0), rec)


def test_seasonal_naive_uses_last_year():
    y = toy(120)
    f = M.SeasonalNaive().forecast(y, [100], 3)
    assert np.allclose(f[0], y.values[101 - 52:104 - 52])
