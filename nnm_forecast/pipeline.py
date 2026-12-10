"""End-to-end analysis for Revision 1. Run:  python run_pipeline.py"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from . import config as C
from . import data as D
from . import evaluation as E
from . import features as F
from . import models as M

warnings.filterwarnings("ignore")


def _dates(y, pos):
    return [str(y.index[p].date()) for p in pos]


def forecast_matrix(model, y, targets, H):
    """Return dict h -> predictions for the given target positions, each made
    from origin t-h using only data observed up to t-h."""
    targets = np.asarray(targets)
    origins = np.arange(targets.min() - H, targets.max())
    Fm = model.forecast(y, origins, H)
    out = {}
    for h in range(1, H + 1):
        rows = targets - h - origins[0]
        out[h] = Fm[rows, h - 1]
    return out


def make_models(xgb_params, lgb_params):
    return {
        "Naive": lambda: M.Naive(),
        "Seasonal naive": lambda: M.SeasonalNaive(),
        "Moving average (8 wk)": lambda: M.MovingAverage(8),
        "ETS": lambda: M.ETS(),
        "ARIMA": lambda: M.ARIMAFourier(),
        "Negative binomial GLM": lambda: M.RecursiveRegressor(M.NegBinGLM(), "Negative binomial GLM", M.glm_transform),
        "XGBoost (default)": lambda: M.RecursiveRegressor(M.xgb_model(n_estimators=100, learning_rate=0.1), "XGBoost (default)"),
        "LightGBM (default)": lambda: M.RecursiveRegressor(M.lgbm_model(n_estimators=100, learning_rate=0.1), "LightGBM (default)"),
        "XGBoost (tuned)": lambda: M.RecursiveRegressor(M.xgb_model(**xgb_params), "XGBoost (tuned)"),
        "LightGBM (tuned)": lambda: M.RecursiveRegressor(M.lgbm_model(**lgb_params), "LightGBM (tuned)"),
    }


def run(verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    for d in (C.RESULTS, C.FIGURES, C.TABLES):
        d.mkdir(parents=True, exist_ok=True)
    S = {}  # summary of every number quoted in the manuscript

    # ------------------------------------------------------------------ data
    raw = D.load_raw()
    y = D.regional_series(raw)
    qc = D.completeness_tables(raw)
    s1 = raw.copy()
    s1.insert(0, "region_total", y)
    s1.to_csv(C.TABLES / "S1_Data_weekly_neonatal_deaths_by_district.csv")
    qc["by_year"].round(2).to_csv(C.TABLES / "S1_Table_completeness_by_year.csv")
    qc["by_district"].round(2).to_csv(C.TABLES / "S1_Table_completeness_by_district.csv")
    qc["weekly"].to_csv(C.TABLES / "weekly_reporting_indicators.csv")
    out = D.outlier_flags(y)
    out[out.flag].to_csv(C.TABLES / "outlier_weeks.csv")
    S["n_weeks"] = int(len(y))
    S["period"] = [str(y.index[0].date()), str(y.index[-1].date())]
    S["n_districts"] = int(raw.shape[1])
    S["completeness_by_year"] = qc["by_year"].round(2).reset_index().to_dict("records")
    S["n_outlier_weeks"] = int(out.flag.sum())
    S["outlier_weeks"] = [str(d.date()) for d in out.index[out.flag]]
    desc = y.describe()
    S["descriptives"] = {
        "mean": y.mean(), "sd": y.std(), "min": y.min(), "q1": y.quantile(.25),
        "median": y.median(), "q3": y.quantile(.75), "p90": y.quantile(.9),
        "max": y.max(), "skewness": float(y.skew()), "date_max": str(y.idxmax().date()),
        "total": y.sum(),
    }
    S["annual"] = y.groupby(y.index.year).agg(["sum", "mean", "std", "max"]).round(2).reset_index().to_dict("records")
    log("Data:", S["n_weeks"], "weeks", S["period"])

    # --------------------------------------------------------- split
    n_rows = len(y) - F.MAX_LAG
    n_test = int(round(C.TEST_FRACTION * n_rows))
    T0 = len(y) - n_test                       # first test position
    test_pos = np.arange(T0, len(y))
    y_train = y.iloc[:T0]
    y_test = y.iloc[T0:]
    thr = float(np.quantile(y_train.values, C.ALERT_QUANTILE))
    S["split"] = {
        "n_model_rows": int(n_rows), "n_train_rows": int(n_rows - n_test), "n_test": int(n_test),
        "train_period": [str(y.index[F.MAX_LAG].date()), str(y.index[T0 - 1].date())],
        "test_period": [str(y.index[T0].date()), str(y.index[-1].date())],
        "test_mean": float(y_test.mean()), "test_sd": float(y_test.std()),
        "test_max": float(y_test.max()), "train_mean": float(y_train.mean()),
    }
    S["threshold_train_p90"] = thr
    S["threshold_full_p90"] = float(np.quantile(y.values, .9))
    S["threshold_train_p75"] = float(np.quantile(y_train.values, .75))
    log("Split:", S["split"], "threshold", thr)

    # ------------------------------------------------- tuning (forward CV)
    X_tr, t_tr = F.build_matrix(y_train)
    tscv = TimeSeriesSplit(n_splits=C.N_CV_SPLITS)
    folds = []
    for k, (a, b) in enumerate(tscv.split(X_tr), 1):
        folds.append({"fold": k, "train_start": str(X_tr.index[a[0]].date()), "train_end": str(X_tr.index[a[-1]].date()),
                      "n_train": len(a), "val_start": str(X_tr.index[b[0]].date()),
                      "val_end": str(X_tr.index[b[-1]].date()), "n_val": len(b)})
    pd.DataFrame(folds).to_csv(C.TABLES / "S2_Table_cv_folds.csv", index=False)
    S["cv_folds"] = folds

    tuned = {}
    for name, est, grid in [("xgb", M.xgb_model(), M.XGB_GRID), ("lgbm", M.lgbm_model(), M.LGBM_GRID)]:
        t = time.perf_counter()
        gs = GridSearchCV(est, grid, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        gs.fit(X_tr.values, t_tr.values)
        cvres = pd.DataFrame(gs.cv_results_)
        best = cvres.loc[gs.best_index_]
        tuned[name] = {"params": gs.best_params_, "cv_rmse": float(-gs.best_score_),
                       "cv_rmse_sd": float(best["std_test_score"]),
                       "fold_rmse": [float(-best[f"split{i}_test_score"]) for i in range(C.N_CV_SPLITS)],
                       "n_candidates": int(len(cvres)), "search_seconds": time.perf_counter() - t}
        log("Tuned", name, tuned[name]["params"], round(tuned[name]["cv_rmse"], 3))
    S["tuning"] = tuned
    bench_cv = {}
    for nm, col in [("Naive", "lag1"), ("Moving average (4 wk)", "rm4"), ("Moving average (8 wk)", "rm8")]:
        sc = [np.sqrt(np.mean((t_tr.values[b] - X_tr[col].values[b]) ** 2)) for a, b in tscv.split(X_tr)]
        bench_cv[nm] = float(np.mean(sc))
    S["benchmark_cv_rmse"] = bench_cv
    xgb_p, lgb_p = tuned["xgb"]["params"], tuned["lgbm"]["params"]
    factories = make_models(xgb_p, lgb_p)

    # ------------------------------------------- test-set evaluation (all h)
    H = C.MAX_HORIZON
    preds, fitted, fit_time = {}, {}, {}
    for name, fac in factories.items():
        t = time.perf_counter()
        m = fac().fit(y_train)
        fit_time[name] = time.perf_counter() - t
        fitted[name] = m
        preds[name] = forecast_matrix(m, y, test_pos, H)
        log("fitted", name, getattr(m, "name", name))
    S["arima_spec"] = fitted["ARIMA"].name
    S["ets_spec"] = fitted["ETS"].name

    naive_scale = np.mean(np.abs(np.diff(y_train.values[F.MAX_LAG:])))
    rows = []
    for name in factories:
        for h in range(1, H + 1):
            r = E.point_metrics(y_test.values, preds[name][h], naive_scale)
            rows.append({"model": name, "h": h, **r})
    perf = pd.DataFrame(rows)
    perf.round(3).to_csv(C.TABLES / "S3_Table_performance_by_horizon_all_models.csv", index=False)

    main_models = ["Naive", "Seasonal naive", "Moving average (8 wk)", "ETS", "ARIMA",
                   "Negative binomial GLM", "XGBoost (default)", "XGBoost (tuned)",
                   "LightGBM (default)", "LightGBM (tuned)"]
    ci_rows = []
    for name in main_models:
        for h in C.MAIN_HORIZONS:
            ci = E.block_bootstrap_ci(y_test.values, preds[name][h], C.N_BOOT, C.BOOT_BLOCK, C.SEED)
            r = perf[(perf.model == name) & (perf.h == h)].iloc[0]
            ci_rows.append({"model": name, "h": h, "MAE": r.MAE, "MAE_lo": ci["MAE"][0], "MAE_hi": ci["MAE"][1],
                            "RMSE": r.RMSE, "RMSE_lo": ci["RMSE"][0], "RMSE_hi": ci["RMSE"][1],
                            "R2": r.R2, "R2_lo": ci["R2"][0], "R2_hi": ci["R2"][1], "MASE": r.MASE,
                            "Bias": r.Bias, "MaxAE": r.MaxAE, "pct_abs_err_le2": r.pct_abs_err_le2})
    perf_ci = pd.DataFrame(ci_rows)
    perf_ci.round(3).to_csv(C.TABLES / "Table4_performance_with_CI.csv", index=False)
    S["performance"] = perf_ci.round(4).to_dict("records")

    # Diebold-Mariano tests
    dm_rows = []
    for a in ["XGBoost (tuned)", "LightGBM (tuned)"]:
        for b in main_models:
            if a == b:
                continue
            for h in C.MAIN_HORIZONS:
                st, pv = E.diebold_mariano(y_test.values, preds[a][h], preds[b][h], h=h)
                dm_rows.append({"model": a, "comparator": b, "h": h, "DM_stat": st, "p_value": pv})
    dm = pd.DataFrame(dm_rows)
    dm.round(4).to_csv(C.TABLES / "S4_Table_diebold_mariano.csv", index=False)
    S["dm"] = dm.round(4).to_dict("records")

    # ------------------------------ OOF residuals within training (intervals)
    interval_models = ["XGBoost (tuned)", "LightGBM (tuned)", "ARIMA", "Seasonal naive", "Negative binomial GLM"]
    oof = {n: {h: [] for h in range(1, H + 1)} for n in interval_models}
    for a, b in tscv.split(X_tr):
        end = F.MAX_LAG + a[-1]                       # last position in fold training
        vpos = F.MAX_LAG + b
        if vpos.min() - H < F.MAX_LAG or vpos.min() - H < C.SEASON:
            vpos = vpos[vpos - H >= max(F.MAX_LAG, C.SEASON)]
        if len(vpos) == 0:
            continue
        for n in interval_models:
            m = factories[n]().fit(y.iloc[:end + 1])
            # forecasts may only start from origins inside the fold window
            fm = forecast_matrix(m, y.iloc[:vpos.max() + 1], vpos, H)
            for h in range(1, H + 1):
                ok = (vpos - h) >= end          # origin not earlier than training end
                oof[n][h] += list(y.values[vpos][ok] - fm[h][ok])
    q = {n: E.interval_quantiles({h: np.array(v) for h, v in oof[n].items()}) for n in interval_models}
    cov_rows = []
    for n in interval_models:
        for h in range(1, H + 1):
            for lv in (0.80, 0.95):
                c, w = E.coverage(y_test.values, preds[n][h], q[n][h][lv])
                cov_rows.append({"model": n, "h": h, "level": lv, "n_oof_residuals": len(oof[n][h]),
                                 "empirical_coverage_pct": c, "mean_width": w})
    cov = pd.DataFrame(cov_rows)
    cov.round(2).to_csv(C.TABLES / "S5_Table_interval_coverage.csv", index=False)
    S["coverage"] = cov[cov.h.isin(C.MAIN_HORIZONS)].round(2).to_dict("records")

    # ------------------------------------------------------- alert evaluation
    al_rows = []
    for n in main_models:
        for h in C.MAIN_HORIZONS:
            r = E.alert_metrics(y_test.values, preds[n][h], thr)
            al_rows.append({"model": n, "rule": "point forecast >= threshold", "h": h, **r})
    for n in ["XGBoost (tuned)", "LightGBM (tuned)", "ARIMA"]:
        for h in C.MAIN_HORIZONS:
            upper = preds[n][h] + q[n][h][0.80][1]
            r = E.alert_metrics(y_test.values, upper, thr)
            al_rows.append({"model": n, "rule": "upper 80% PI >= threshold", "h": h, **r})
    thr75 = float(np.quantile(y_train.values, 0.75))
    for n in main_models:
        for h in C.MAIN_HORIZONS:
            r = E.alert_metrics(y_test.values, preds[n][h], thr75)
            al_rows.append({"model": n, "rule": "point forecast >= P75 (tier-1 alert)", "h": h, **r})
    alerts = pd.DataFrame(al_rows)
    alerts.round(3).to_csv(C.TABLES / "Table5_alert_performance.csv", index=False)
    S["alerts"] = alerts.round(3).to_dict("records")
    S["n_test_alert_weeks"] = int(np.sum(y_test.values >= thr))
    S["test_alert_weeks"] = [str(d.date()) for d in y_test.index[y_test.values >= thr]]
    # tiered system (P75 'alert') on test
    S["n_test_weeks_ge_p75"] = int(np.sum(y_test.values >= S["threshold_train_p75"]))

    # ------------------------------------------------------- computation time
    timing = {}
    for n in ["XGBoost (tuned)", "LightGBM (tuned)", "ARIMA", "Negative binomial GLM"]:
        ts = []
        for _ in range(5 if n != "ARIMA" else 1):
            t = time.perf_counter(); factories[n]().fit(y_train); ts.append(time.perf_counter() - t)
        t = time.perf_counter(); fitted[n].forecast(y, test_pos - 1, 1); pt = time.perf_counter() - t
        timing[n] = {"fit_seconds_mean": float(np.mean(ts)), "predict_test_seconds": pt}
    S["timing"] = timing
    S["timing_note"] = "ARIMA fit time includes AICc order search over the full grid."

    # ------------------------------------------------- permutation importance
    from sklearn.inspection import permutation_importance
    X_all, t_all = F.build_matrix(y)
    X_te, t_te = X_all.loc[y_test.index], t_all.loc[y_test.index]
    imp_rows = []
    for n in ["XGBoost (tuned)", "LightGBM (tuned)"]:
        est = fitted[n].estimator
        pi = permutation_importance(est, X_te.values, t_te.values, n_repeats=50, random_state=C.SEED,
                                    scoring="neg_mean_absolute_error")
        for f, mu, sd in zip(F.FEATURES, pi.importances_mean, pi.importances_std):
            imp_rows.append({"model": n, "feature": f, "MAE_increase": mu, "sd": sd})
        gain = est.feature_importances_
        for f, g in zip(F.FEATURES, gain / gain.sum()):
            imp_rows[-len(F.FEATURES) + F.FEATURES.index(f)]["split_or_gain_share"] = g
    imp = pd.DataFrame(imp_rows)
    imp.round(4).to_csv(C.TABLES / "S6_Table_feature_importance.csv", index=False)
    S["importance"] = imp.round(4).to_dict("records")

    # ----------------------------------------------------- sensitivity analyses
    sens = []

    def add_sens(label, model_factory, y_fit, y_eval=y):
        m = model_factory().fit(y_fit)
        pm = forecast_matrix(m, y_eval, test_pos, 4)
        for h in (1, 4):
            r = E.point_metrics(y_test.values, pm[h])
            al = E.alert_metrics(y_test.values, pm[h], thr)
            sens.append({"analysis": label, "model": m.name if hasattr(m, "name") else "", "h": h,
                         "MAE": r["MAE"], "RMSE": r["RMSE"], "R2": r["R2"], "Sensitivity": al["Sensitivity"],
                         "PPV": al["PPV"]})

    for n in ["XGBoost (tuned)", "LightGBM (tuned)"]:
        add_sens("Main analysis", factories[n], y_train)
        # (a) exclude 2018 (lowest completeness; system roll-out year)
        sub = y_train.loc["2019-01-01":]
        add_sens("Training from 2019 (exclude 2018)", factories[n], sub)
        # (b) training restricted to 2021+ (explicit zero reporting, >55% cells)
        add_sens("Training from 2021 (high-completeness period)", factories[n], y_train.loc["2021-01-01":])
    # (c) pre-specified feature ablations (hyper-parameters re-tuned by forward CV)
    class Sub(M.RecursiveRegressor):
        def __init__(self, est, name, cols):
            idx = [F.FEATURES.index(c) for c in cols]
            super().__init__(est, name, transform=lambda X, d: X[:, idx])
    for label, cols in [("Ablation: without year", [f for f in F.FEATURES if f != "year"]),
                        ("Ablation: autoregressive terms only", ["lag1", "lag2", "lag3", "rm4", "rm8"])]:
        idx = [F.FEATURES.index(c) for c in cols]
        for n, est, grid in [("XGBoost (tuned)", M.xgb_model(), M.XGB_GRID), ("LightGBM (tuned)", M.lgbm_model(), M.LGBM_GRID)]:
            gs = GridSearchCV(est, grid, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_tr.values[:, idx], t_tr.values)
            bp = gs.best_params_
            mk = (lambda bp=bp, n=n, cols=cols: Sub(M.xgb_model(**bp) if n.startswith("XGB") else M.lgbm_model(**bp), n, cols))
            add_sens(label, mk, y_train)
            sens[-1]["cv_rmse"] = sens[-2]["cv_rmse"] = -gs.best_score_
    # (d) Poisson objective
    add_sens("Poisson objective", lambda: M.RecursiveRegressor(M.xgb_model(**xgb_p, **{"objective": "count:poisson"}), "XGBoost (tuned)"), y_train)
    add_sens("Poisson objective", lambda: M.RecursiveRegressor(M.lgbm_model(**lgb_p, objective="poisson"), "LightGBM (tuned)"), y_train)

    # (e) expanding-window re-training every 13 weeks during the test period
    for n in ["XGBoost (tuned)", "LightGBM (tuned)"]:
        p1, p4 = np.empty(n_test), np.empty(n_test)
        for blk in range(0, n_test, 13):
            tp = test_pos[blk:blk + 13]
            m = factories[n]().fit(y.iloc[:tp[0]])
            pm = forecast_matrix(m, y, tp, 4)
            p1[blk:blk + 13], p4[blk:blk + 13] = pm[1], pm[4]
        for h, p in ((1, p1), (4, p4)):
            r = E.point_metrics(y_test.values, p); al = E.alert_metrics(y_test.values, p, thr)
            sens.append({"analysis": "Expanding-window re-training every 13 weeks", "model": n, "h": h,
                         "MAE": r["MAE"], "RMSE": r["RMSE"], "R2": r["R2"],
                         "Sensitivity": al["Sensitivity"], "PPV": al["PPV"]})

    # (f) ORIGINAL specification (rolling means include the current week) —
    #     reproduces the leakage present in the first submission
    def leaky_matrix(yy):
        d = pd.DataFrame({"y": yy})
        d["year"], d["month"], d["day"] = d.index.year, d.index.month, d.index.day
        d["iso_week"] = d.index.isocalendar().week.astype(int)
        for k in (1, 2, 3):
            d[f"lag{k}"] = d.y.shift(k)
        d["rm4"], d["rm8"] = d.y.rolling(4).mean(), d.y.rolling(8).mean()
        d = d.dropna()
        return d[["year", "month", "day", "iso_week", "lag1", "lag2", "lag3", "rm4", "rm8"]], d.y

    Xl, yl = leaky_matrix(y)
    tr = Xl.index < y.index[T0]
    for n, est in [("XGBoost (leaky features)", M.xgb_model(n_estimators=350, learning_rate=0.1, max_depth=3, subsample=0.8, colsample_bytree=0.9)),
                   ("LightGBM (leaky features)", M.lgbm_model(n_estimators=100, learning_rate=0.1))]:
        est.fit(Xl[tr].values, yl[tr].values)
        p = est.predict(Xl[~tr].values)
        r = E.point_metrics(yl[~tr].values, p)
        sens.append({"analysis": "Leaky feature definition (rolling means include week t)",
                     "model": n, "h": 1, "MAE": r["MAE"], "RMSE": r["RMSE"], "R2": r["R2"],
                     "Sensitivity": np.nan, "PPV": np.nan})
    sensdf = pd.DataFrame(sens)
    sensdf.round(3).to_csv(C.TABLES / "S7_Table_sensitivity_analyses.csv", index=False)
    S["sensitivity"] = sensdf.round(4).to_dict("records")

    # ----------------------------------------------- prospective simulation
    rng = np.random.default_rng(C.SEED)
    fut = {}
    for n in ["XGBoost (tuned)", "LightGBM (tuned)"]:
        m = factories[n]().fit(y)               # refit on all 2018-2023 data
        res1 = np.array(oof[n][1])
        res1 = res1 - res1.mean()   # centred: the simulation must not shift the model's mean
        dates, paths = m.simulate(y, C.LONG_FORECAST_WEEKS, res1, C.N_SIM, rng)
        df = pd.DataFrame({"week_start": dates,
                           "median": np.median(paths, 0), "mean": paths.mean(0),
                           "lo80": np.quantile(paths, .10, 0), "hi80": np.quantile(paths, .90, 0),
                           "lo95": np.quantile(paths, .025, 0), "hi95": np.quantile(paths, .975, 0),
                           "p_exceed_threshold": (paths >= thr).mean(0)})
        point = m.forecast(pd.concat([y, pd.Series(np.nan, index=dates)]), [len(y) - 1], C.LONG_FORECAST_WEEKS)[0]
        df["deterministic_recursive"] = point
        df.round(3).to_csv(C.TABLES / f"S8_Table_forecast_2024_2028_{n.split()[0]}.csv", index=False)
        ann = pd.DataFrame(paths.T, index=dates).groupby(dates.year).sum()
        annual = pd.DataFrame({"median": ann.median(1), "lo95": ann.quantile(.025, 1), "hi95": ann.quantile(.975, 1)})
        fut[n] = {"weekly": df, "annual": annual,
                  "summary_2024_2025": {
                      "median_weekly_mean": float(df["median"][:C.FORECAST_WEEKS].mean()),
                      "median_min": float(df["median"][:C.FORECAST_WEEKS].min()),
                      "median_max": float(df["median"][:C.FORECAST_WEEKS].max()),
                      "hi95_max": float(df["hi95"][:C.FORECAST_WEEKS].max()),
                      "hi80_mean": float(df["hi80"][:C.FORECAST_WEEKS].mean()),
                      "lo80_mean": float(df["lo80"][:C.FORECAST_WEEKS].mean()),
                      "weeks_p_exceed_gt_10pct": int((df["p_exceed_threshold"][:C.FORECAST_WEEKS] > .10).sum()),
                      "mean_p_exceed": float(df["p_exceed_threshold"][:C.FORECAST_WEEKS].mean()),
                      "det_min": float(point[:C.FORECAST_WEEKS].min()), "det_max": float(point[:C.FORECAST_WEEKS].max()),
                  },
                  "annual_totals": annual.round(1).reset_index().rename(columns={"index": "year"}).to_dict("records")}
    S["forecast"] = {n: {k: v for k, v in d.items() if k in ("summary_2024_2025", "annual_totals")} for n, d in fut.items()}

    # ------------------------------------------------------------- figures
    from . import plots as P
    P.make_all(y=y, raw=raw, qc=qc, T0=T0, thr=thr, preds=preds, perf=perf, q=q, fut=fut,
               imp=imp, test_index=y_test.index, oof=oof, tuned=tuned)

    with open(C.RESULTS / "summary.json", "w") as fh:
        json.dump(S, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log("Done. Results in", C.RESULTS)
    return S
