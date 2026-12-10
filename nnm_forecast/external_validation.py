"""External temporal validation on 2024-2025 (data never used for development).

All models are trained on 2018-2023 only, with the hyperparameters selected in
the main analysis, and then FROZEN: no refitting, no re-tuning. Forecasts for
2024-2025 are produced recursively at horizons 1-4 weeks from each origin, using
the observations available up to that origin (as in real-time use). Prediction
intervals are calibrated on out-of-fold errors from 2018-2023. The alert
threshold is the pre-specified training-period 90th percentile.

    python -m nnm_forecast.external_validation
"""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from . import config as C, data as D, evaluation as E, features as F, models as M
from .district import COMPLETE_FROM, DEPT, GlobalLGBM, monitoring
from .pipeline import forecast_matrix
from .plots import ALERT, BLUE, INK, INK2, ORANGE, AQUA, YELLOW, save

warnings.filterwarnings("ignore")
H = 4
OUTLIER_WEEK = "2025-10-27"   # 62 deaths, 36 in Koza (flagged in the DHIS2 export notes)


def _factories(S):
    xp, lp = S["tuning"]["xgb"]["params"], S["tuning"]["lgbm"]["params"]
    return {
        "Naive": lambda: M.Naive(),
        "Seasonal naive": lambda: M.SeasonalNaive(),
        "Moving average (8 wk)": lambda: M.MovingAverage(8),
        "ETS": lambda: M.ETS(),
        "ARIMA": lambda: M.ARIMAFourier(),
        "Negative binomial GLM": lambda: M.RecursiveRegressor(M.NegBinGLM(), "nb", M.glm_transform),
        "XGBoost (tuned)": lambda: M.RecursiveRegressor(M.xgb_model(**xp), "x"),
        "LightGBM (tuned)": lambda: M.RecursiveRegressor(M.lgbm_model(**lp), "l"),
    }


def oof_quantiles(fac, y_dev):
    """80% / 95% residual quantiles per horizon from forward-chaining CV on 2018-2023."""
    X, _ = F.build_matrix(y_dev)
    res = {h: [] for h in range(1, H + 1)}
    for a, b in TimeSeriesSplit(C.N_CV_SPLITS).split(X):
        end = F.MAX_LAG + a[-1]
        vpos = F.MAX_LAG + b
        vpos = vpos[vpos - H >= max(F.MAX_LAG, C.SEASON)]
        m = fac().fit(y_dev.iloc[:end + 1])
        fm = forecast_matrix(m, y_dev.iloc[:vpos.max() + 1], vpos, H)
        for h in range(1, H + 1):
            ok = (vpos - h) >= end
            res[h] += list(y_dev.values[vpos][ok] - fm[h][ok])
    return E.interval_quantiles({h: np.array(v) for h, v in res.items()})


def run():
    S = json.load(open(C.RESULTS / "summary.json"))
    DS = json.load(open(C.RESULTS / "district_summary.json"))
    raw = D.load_extended()
    y = D.regional_series(raw)
    T = int((y.index <= pd.Timestamp(C.STUDY_END)).sum())          # 313 development weeks
    y_dev, y_val = y.iloc[:T], y.iloc[T:]
    targets = np.arange(T, len(y))
    thr, thr75 = S["threshold_train_p90"], S["threshold_train_p75"]
    out = {"n_validation_weeks": int(len(y_val)), "period": [str(y_val.index[0].date()), str(y_val.index[-1].date())],
           "annual_observed": {int(k): float(v) for k, v in y_val.groupby(y_val.index.year).sum().items()},
           "validation_mean": float(y_val.mean()), "validation_sd": float(y_val.std()),
           "validation_max": float(y_val.max()), "validation_max_week": str(y_val.idxmax().date()),
           "n_alert_weeks": int((y_val >= thr).sum()),
           "alert_weeks": [str(d.date()) for d in y_val.index[y_val >= thr]],
           "n_weeks_ge_p75": int((y_val >= thr75).sum())}
    v = raw.loc["2024":]
    out["completeness_2024_2025_pct"] = {int(k): float(x) for k, x in
                                         (100 * v.notna().groupby(v.index.year).mean().mean(axis=1)).items()}
    out["maroua2_annual"] = {int(k): float(x) for k, x in raw["Maroua 2"].fillna(0).groupby(raw.index.year).sum().items()}
    out["koza_annual"] = {int(k): float(x) for k, x in raw["Koza"].fillna(0).groupby(raw.index.year).sum().items()}

    # ------------------------------------------------ frozen models
    facs = _factories(S)
    preds, fitted = {}, {}
    for n, f in facs.items():
        fitted[n] = f().fit(y_dev)
        preds[n] = forecast_matrix(fitted[n], y, targets, H)
    # bottom-up global LightGBM on the districts selected in the development analysis
    top = DS["hierarchical"]["top_districts"]
    full = raw.fillna(0)
    series = {n: full[n].astype(float) for n in top}
    series["Rest of region"] = (y - full[top].sum(axis=1)).astype(float)
    gm = GlobalLGBM(list(series), DS["hierarchical"]["global_params"]).fit({n: s.iloc[:T] for n, s in series.items()})
    bu = {h: sum(forecast_matrix(gm.members[n], s, targets, H)[h] for n, s in series.items()) for h in range(1, H + 1)}
    preds["Bottom-up global LightGBM"] = bu
    out["arima_spec"] = fitted["ARIMA"].name

    keep = y_val.index != pd.Timestamp(OUTLIER_WEEK)
    rows = []
    for n, pm in preds.items():
        for h in range(1, H + 1):
            r = E.point_metrics(y_val.values, pm[h])
            ci = E.block_bootstrap_ci(y_val.values, pm[h], C.N_BOOT, C.BOOT_BLOCK, C.SEED)
            st, pv = (np.nan, np.nan) if n.startswith("Moving") else \
                E.diebold_mariano(y_val.values, pm[h], preds["Moving average (8 wk)"][h], h)
            ro = E.point_metrics(y_val.values[keep], pm[h][keep])
            r24 = E.point_metrics(y_val.loc["2024"].values, pm[h][y_val.index.year == 2024])
            r25 = E.point_metrics(y_val.loc["2025"].values, pm[h][y_val.index.year == 2025])
            a = E.alert_metrics(y_val.values, pm[h], thr)
            a75 = E.alert_metrics(y_val.values, pm[h], thr75)
            rows.append({"model": n, "h": h, "MAE": r["MAE"], "MAE_lo": ci["MAE"][0], "MAE_hi": ci["MAE"][1],
                         "RMSE": r["RMSE"], "R2": r["R2"], "R2_lo": ci["R2"][0], "R2_hi": ci["R2"][1],
                         "Bias": r["Bias"], "MAE_2024": r24["MAE"], "MAE_2025": r25["MAE"],
                         "MAE_excl_outlier_week": ro["MAE"], "RMSE_excl_outlier_week": ro["RMSE"],
                         "R2_excl_outlier_week": ro["R2"], "DM_vs_MA8": st, "p_vs_MA8": pv,
                         "alert_TP": a["TP"], "alert_FP": a["FP (false alarms)"], "alert_FN": a["FN (missed)"],
                         "alert_sens": a["Sensitivity"], "alert_PPV": a["PPV"],
                         "p75_TP": a75["TP"], "p75_FP": a75["FP (false alarms)"], "p75_FN": a75["FN (missed)"]})
    perf = pd.DataFrame(rows)
    perf.round(4).to_csv(C.TABLES / "S14_Table_external_validation_2024_2025.csv", index=False)

    # ------------------------------------------------ prediction-interval coverage
    cov = []
    for n in ["XGBoost (tuned)", "LightGBM (tuned)", "ARIMA", "Moving average (8 wk)"]:
        q = oof_quantiles(facs[n], y_dev)
        for h in range(1, H + 1):
            for lv in (0.80, 0.95):
                c, w = E.coverage(y_val.values, preds[n][h], q[h][lv])
                cov.append({"model": n, "h": h, "level": lv, "coverage_pct": c, "mean_width": w})
    cov = pd.DataFrame(cov)
    cov.round(2).to_csv(C.TABLES / "S15_Table_external_interval_coverage.csv", index=False)

    # ------------------------------------------------ check of the published 2024-2025 simulations
    sim_rows = []
    for n, f in [("XGBoost (tuned)", "S8_Table_forecast_2024_2028_XGBoost.csv"),
                 ("LightGBM (tuned)", "S8_Table_forecast_2024_2028_LightGBM.csv")]:
        s8 = pd.read_csv(C.TABLES / f, parse_dates=["week_start"]).set_index("week_start")
        s8 = s8.reindex(y_val.index)
        inside80 = (y_val >= s8.lo80) & (y_val <= s8.hi80)
        inside95 = (y_val >= s8.lo95) & (y_val <= s8.hi95)
        ann = S["forecast"][n]["annual_totals"]
        for yr in (2024, 2025):
            a = [x for x in ann if int(x["year"]) == yr][0]
            sel = y_val.index.year == yr
            sim_rows.append({"model": n, "year": yr, "observed_total": float(y_val[sel].sum()),
                             "simulated_median_total": a["median"], "sim_lo95": a["lo95"], "sim_hi95": a["hi95"],
                             "weekly_coverage80_pct": 100 * float(inside80[sel].mean()),
                             "weekly_coverage95_pct": 100 * float(inside95[sel].mean()),
                             "MAE_median_path": float(np.mean(np.abs(y_val[sel] - s8["median"][sel])))})
    sims = pd.DataFrame(sim_rows)
    sims.round(2).to_csv(C.TABLES / "S16_Table_simulation_vs_observed_2024_2025.csv", index=False)

    # ------------------------------------------------ district monitoring 2024-2025
    sig, monthly, sm = monitoring(raw, end="2025-12-01")
    sig = sig[sig.month >= "2024-01"]
    sig.round(3).to_csv(C.TABLES / "S17_Table_district_monitoring_2024_2025.csv", index=False)
    out["monitoring_2024_2025"] = {"n_district_months": int(len(sig)), "n_high": int(sig.high_signal.sum()),
                                   "n_silence": int(sig.silence_signal.sum()),
                                   "high": sig[sig.high_signal][["district", "month", "observed", "expected"]]
                                   .round(2).to_dict("records"),
                                   "silence_by_district": sig[sig.silence_signal].district.value_counts().to_dict()}
    out["performance"] = perf.round(4).to_dict("records")
    out["coverage"] = cov.round(2).to_dict("records")
    out["simulations"] = sims.round(2).to_dict("records")
    json.dump(out, open(C.RESULTS / "external_validation_summary.json", "w"), indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    figure(y, T, preds, thr, S)
    return out, perf, cov, sims


def figure(y, T, preds, thr, S):
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, 6.2), gridspec_kw={"height_ratios": [1.15, 1]})
    v = y.iloc[T:]
    h0 = y.loc["2023-01-01":C.STUDY_END]
    a.axvspan(v.index[0], v.index[-1] + pd.Timedelta(days=6), color="#f1effc", lw=0)
    a.plot(h0.index, h0.values, color=INK2, lw=1, label="Observed 2023 (development data)")
    a.plot(v.index, v.values, color=INK, lw=1.1, marker="o", ms=2.4, label="Observed 2024–2025 (validation)")
    for n, c, lab in [("Moving average (8 wk)", AQUA, "Moving average"), ("LightGBM (tuned)", ORANGE, "LightGBM"),
                      ("XGBoost (tuned)", BLUE, "XGBoost")]:
        a.plot(v.index, preds[n][1], color=c, lw=1.4, label=f"{lab}, 1 week ahead")
    a.axhline(thr, color=ALERT, ls="--", lw=1, label="Alert threshold")
    a.set_ylim(0, 30)
    a.annotate(f"{v.max():.0f} deaths (week of {v.idxmax():%d %b %Y};\n36 in Koza), off scale", xy=(v.idxmax(), 29.6),
               xytext=(pd.Timestamp("2024-11-01"), 26.5), fontsize=6.5, color=INK2,
               arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    a.set_ylabel("Deaths per week")
    a.legend(fontsize=6.5, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    a.set_title("A   Frozen models: one-week-ahead forecasts on 2024–2025", loc="left", fontsize=9, pad=40)
    for n, c, lab in [("XGBoost (tuned)", BLUE, "XGBoost"), ("LightGBM (tuned)", ORANGE, "LightGBM")]:
        s8 = pd.read_csv(C.TABLES / f"S8_Table_forecast_2024_2028_{n.split()[0]}.csv",
                         parse_dates=["week_start"]).set_index("week_start").reindex(v.index)
        b.plot(v.index, s8["median"], color=c, lw=1.6, label=f"{lab}: simulated median")
        b.plot(v.index, s8.hi95, color=c, lw=0.9, ls=":", label=f"{lab}: upper 95% simulation bound")
    b.plot(v.index, v.values, color=INK, lw=1, marker="o", ms=2.4, label="Observed")
    b.axhline(thr, color=ALERT, ls="--", lw=1)
    b.set_ylim(0, 30); b.set_ylabel("Deaths per week")
    b.legend(fontsize=6.5, loc="upper left", ncol=2)
    b.set_title("B   Simulations made from the end of 2023 versus observed counts", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "Fig10_external_validation")


if __name__ == "__main__":
    out, perf, cov, sims = run()
    print(json.dumps({k: v for k, v in out.items() if k not in ("performance", "coverage", "simulations")},
                     indent=1, default=str)[:3500])
    print(perf[perf.h.isin([1, 4])][["model", "h", "MAE", "MAE_lo", "MAE_hi", "RMSE", "R2", "Bias", "MAE_2024",
                                      "MAE_2025", "MAE_excl_outlier_week", "R2_excl_outlier_week", "p_vs_MA8",
                                      "alert_TP", "alert_FP", "alert_FN", "p75_TP", "p75_FP"]].round(3).to_string())
    print(cov[cov.h.isin([1, 4])].to_string())
    print(sims.to_string())
