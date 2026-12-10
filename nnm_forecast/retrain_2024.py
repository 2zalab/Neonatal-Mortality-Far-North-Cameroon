"""Sensitivity analysis: annual re-training scenario.

Models are re-trained on 2018-2024 (hyperparameters re-tuned with the same
forward-chaining cross-validation, using only data up to the end of 2024) and
evaluated on 2025 (weeks starting in 2025), at horizons 1-4. Variants: all 2025
weeks; without the week of 27 October 2025; and the regional series excluding
Maroua 2 (reporting interruption May 2023-Dec 2024, resumption in 2025). The
frozen 2018-2023 models evaluated on the same 2025 weeks are reported for
reference. The alert threshold is the pre-specified training P90 (12.9).

    python -m nnm_forecast.retrain_2024
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from . import config as C, data as D, evaluation as E, features as F, models as M
from .district import GlobalLGBM
from .external_validation import OUTLIER_WEEK
from .pipeline import forecast_matrix

warnings.filterwarnings("ignore")
H = 4
GLOBAL_GRID = {"learning_rate": [0.03, 0.05], "n_estimators": [100, 200, 400], "num_leaves": [4, 7, 15],
               "min_child_samples": [10, 20, 40]}


def tune(y_tr):
    X, t = F.build_matrix(y_tr)
    cv = TimeSeriesSplit(C.N_CV_SPLITS)
    out = {}
    for n, est, grid in [("xgb", M.xgb_model(), M.XGB_GRID), ("lgbm", M.lgbm_model(), M.LGBM_GRID)]:
        gs = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X.values, t.values)
        out[n] = {"params": gs.best_params_, "cv_rmse": float(-gs.best_score_)}
    return out


def evaluate(y, T1, models, thr, label):
    targets = np.arange(T1, len(y))
    yv = y.iloc[T1:]
    keep = yv.index != pd.Timestamp(OUTLIER_WEEK)
    preds = {n: (m if isinstance(m, dict) else forecast_matrix(m, y, targets, H)) for n, m in models.items()}
    rows = []
    for n, pm in preds.items():
        for h in range(1, H + 1):
            r = E.point_metrics(yv.values, pm[h])
            ci = E.block_bootstrap_ci(yv.values, pm[h], C.N_BOOT, C.BOOT_BLOCK, C.SEED)
            ro = E.point_metrics(yv.values[keep], pm[h][keep])
            a = E.alert_metrics(yv.values, pm[h], thr)
            dm_ma = (np.nan, np.nan) if n.startswith("Moving") else \
                E.diebold_mariano(yv.values, pm[h], preds["Moving average (8 wk)"][h], h)
            dm_et = (np.nan, np.nan) if n == "ETS" else E.diebold_mariano(yv.values, pm[h], preds["ETS"][h], h)
            rows.append({"analysis": label, "model": n, "h": h, "MAE": r["MAE"], "MAE_lo": ci["MAE"][0],
                         "MAE_hi": ci["MAE"][1], "RMSE": r["RMSE"], "R2": r["R2"], "Bias": r["Bias"],
                         "MAE_excl_outlier_week": ro["MAE"], "R2_excl_outlier_week": ro["R2"],
                         "p_vs_MA8": dm_ma[1], "p_vs_ETS": dm_et[1], "alert_weeks": a["observed_alert_weeks"],
                         "alert_TP": a["TP"], "alert_FP": a["FP (false alarms)"]})
    return rows


def run():
    S = json.load(open(C.RESULTS / "summary.json"))
    DS = json.load(open(C.RESULTS / "district_summary.json"))
    thr = S["threshold_train_p90"]
    raw = D.load_extended()
    y_all = D.regional_series(raw)
    T0 = int((y_all.index <= pd.Timestamp(C.STUDY_END)).sum())          # end of 2023
    T1 = int((y_all.index < pd.Timestamp("2025-01-01")).sum())          # end of 2024
    summ = {"n_2025_weeks": int(len(y_all) - T1), "train_end": str(y_all.index[T1 - 1].date()),
            "n_alert_weeks_2025": int((y_all.iloc[T1:] >= thr).sum())}
    rows = []

    def frozen_and_retrained(y, label, with_bottom_up):
        nonlocal rows
        xp0, lp0 = S["tuning"]["xgb"]["params"], S["tuning"]["lgbm"]["params"]
        tuned = tune(y.iloc[:T1])
        summ[f"tuning_{label}"] = tuned
        base = lambda: {"Naive": M.Naive(), "Moving average (8 wk)": M.MovingAverage(8), "ETS": M.ETS(),
                        "ARIMA": M.ARIMAFourier(),
                        "Negative binomial GLM": M.RecursiveRegressor(M.NegBinGLM(), "nb", M.glm_transform)}
        frozen = {k: v.fit(y.iloc[:T0]) for k, v in base().items()}
        frozen["XGBoost"] = M.RecursiveRegressor(M.xgb_model(**xp0), "x").fit(y.iloc[:T0])
        frozen["LightGBM"] = M.RecursiveRegressor(M.lgbm_model(**lp0), "l").fit(y.iloc[:T0])
        retr = {k: v.fit(y.iloc[:T1]) for k, v in base().items()}
        retr["XGBoost"] = M.RecursiveRegressor(M.xgb_model(**tuned["xgb"]["params"]), "x").fit(y.iloc[:T1])
        retr["LightGBM"] = M.RecursiveRegressor(M.lgbm_model(**tuned["lgbm"]["params"]), "l").fit(y.iloc[:T1])
        if with_bottom_up:
            top = DS["hierarchical"]["top_districts"]
            full = raw.fillna(0)
            series = {n: full[n].astype(float) for n in top}
            series["Rest of region"] = (y - full[top].sum(axis=1)).astype(float)
            targets = np.arange(T1, len(y))
            for lab, end, params in [("frozen", T0, DS["hierarchical"]["global_params"]), ("retrained", T1, None)]:
                if params is None:
                    gm = GlobalLGBM(list(series))
                    Xs, ys = gm.stacked({n: s.iloc[:T1] for n, s in series.items()})
                    gs = GridSearchCV(M.lgbm_model(objective="poisson"), GLOBAL_GRID, cv=TimeSeriesSplit(C.N_CV_SPLITS),
                                      scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xs, ys)
                    params = gs.best_params_
                    summ[f"global_params_{label}"] = params
                gm = GlobalLGBM(list(series), params).fit({n: s.iloc[:end] for n, s in series.items()})
                bu = {h: sum(forecast_matrix(gm.members[n], s, targets, H)[h] for n, s in series.items())
                      for h in range(1, H + 1)}
                (frozen if lab == "frozen" else retr)["Bottom-up global LightGBM"] = bu
        rows += evaluate(y, T1, frozen, thr, f"{label}: frozen 2018–2023 models")
        rows += evaluate(y, T1, retr, thr, f"{label}: re-trained on 2018–2024")

    frozen_and_retrained(y_all, "Region", True)
    y_wo = (y_all - raw["Maroua 2"].fillna(0)).astype(float)
    frozen_and_retrained(y_wo, "Region excluding Maroua 2", False)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(C.TABLES / "S19_Table_retraining_2018_2024_validation_2025.csv", index=False)
    summ["results"] = out.round(4).to_dict("records")
    json.dump(summ, open(C.RESULTS / "retrain_2024_summary.json", "w"), indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return out, summ


if __name__ == "__main__":
    out, summ = run()
    print({k: v for k, v in summ.items() if k != "results"})
    print(out[out.h.isin([1, 4])][["analysis", "model", "h", "MAE", "MAE_lo", "MAE_hi", "R2", "Bias",
                                   "MAE_excl_outlier_week", "p_vs_MA8", "p_vs_ETS", "alert_TP", "alert_FP"]]
          .round(3).to_string())
