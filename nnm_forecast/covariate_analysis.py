"""Does adding monthly malaria cases improve forecasts? Same protocol as the
main analysis (forward-chaining CV tuning on training data, recursive
forecasts, identical test weeks, Diebold-Mariano vs. benchmarks)."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from . import config as C, covariates as Cv, data as D, evaluation as E, features as F, models as M
from .pipeline import forecast_matrix

warnings.filterwarnings("ignore")


def run():
    y = D.regional_series(D.load_raw())
    T0 = len(y) - int(round(C.TEST_FRACTION * (len(y) - F.MAX_LAG)))
    test_pos = np.arange(T0, len(y))
    y_tr, y_te = y.iloc[:T0], y.iloc[T0:]
    thr = float(np.quantile(y_tr.values, C.ALERT_QUANTILE))
    X_tr, t_tr = F.build_matrix(y_tr)
    tscv = TimeSeriesSplit(C.N_CV_SPLITS)
    S = json.load(open(C.RESULTS / "summary.json"))
    xp, lp = S["tuning"]["xgb"]["params"], S["tuning"]["lgbm"]["params"]
    H = 4
    preds, cvs = {}, {}
    ref = {
        "Moving average (8 wk)": M.MovingAverage(8),
        "ARIMA": M.ARIMAFourier(),
        "XGBoost (no covariate)": M.RecursiveRegressor(M.xgb_model(**xp), "x"),
        "LightGBM (no covariate)": M.RecursiveRegressor(M.lgbm_model(**lp), "l"),
    }
    for n, m in ref.items():
        preds[n] = forecast_matrix(m.fit(y_tr), y, test_pos, H)
    def sets(lag):
        mal = Cv.MalariaFeatures(lag)
        cli = Cv.ClimateFeatures(lag)
        return {
            f"malaria (lag {lag} mo)": (mal, Cv.MalariaFeatures(lag, base=M.glm_transform)),
            f"climate (lag {lag} mo)": (cli, Cv.ClimateFeatures(lag, base=M.glm_transform)),
            f"malaria + climate (lag {lag} mo)": (Cv.ClimateFeatures(lag, base=mal),
                                                  Cv.ClimateFeatures(lag, base=Cv.MalariaFeatures(lag, base=M.glm_transform))),
        }

    for lag in (2, 1):
        for label, (tf, tf_glm) in sets(lag).items():
            Xc = tf(X_tr.values, X_tr.index)
            for n, est, grid in [("XGBoost", M.xgb_model(), M.XGB_GRID), ("LightGBM", M.lgbm_model(), M.LGBM_GRID)]:
                gs = GridSearchCV(est, grid, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xc, t_tr.values)
                key = f"{n} + {label}"
                cvs[key] = -gs.best_score_
                mk = M.xgb_model if n == "XGBoost" else M.lgbm_model
                m = M.RecursiveRegressor(mk(**gs.best_params_), key, transform=tf).fit(y_tr)
                preds[key] = forecast_matrix(m, y, test_pos, H)
            g = M.RecursiveRegressor(M.NegBinGLM(), "nb", transform=tf_glm).fit(y_tr)
            preds[f"Negative binomial GLM + {label}"] = forecast_matrix(g, y, test_pos, H)
    rows = []
    for n, pm in preds.items():
        for h in range(1, H + 1):
            r = E.point_metrics(y_te.values, pm[h])
            a = E.alert_metrics(y_te.values, pm[h], thr)
            st, pv = E.diebold_mariano(y_te.values, pm[h], preds["Moving average (8 wk)"][h], h)
            rows.append({"model": n, "h": h, "MAE": r["MAE"], "RMSE": r["RMSE"], "R2": r["R2"], "Bias": r["Bias"],
                         "cv_rmse": cvs.get(n, np.nan), "alert_TP": a["TP"], "alert_FP": a["FP (false alarms)"],
                         "DM_vs_MA8": st, "p_vs_MA8": pv})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(C.TABLES / "S9_Table_covariates_malaria_climate.csv", index=False)
    return out


if __name__ == "__main__":
    print(run().round(3).to_string())
