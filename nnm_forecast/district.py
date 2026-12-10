"""District-level analyses (32 health districts).

1. Descriptive: concentration of reported deaths, completeness, implausible zeros.
2. Hierarchical forecasting: the largest districts (chosen on TRAINING data only)
   plus a 'rest of region' series, forecast bottom-up and summed, compared
   with direct regional forecasts on the same test weeks.
3. District monitoring: monthly expected baselines (previous 12 months,
   negative-binomial upper bound) flagging unusually high months and
   unexpected reporting silences.

    python -m nnm_forecast.district
"""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from . import config as C, data as D, evaluation as E, features as F, models as M
from .pipeline import forecast_matrix
from .plots import INK, INK2, save

warnings.filterwarnings("ignore")

DEPT = {
    "Fotokol": "Logone-et-Chari", "Goulfey": "Logone-et-Chari", "Kousseri": "Logone-et-Chari", "Makary": "Logone-et-Chari",
    "Bogo": "Diamaré", "Gazawa": "Diamaré", "Maroua 1": "Diamaré", "Maroua 2": "Diamaré", "Maroua 3": "Diamaré",
    "Meri": "Diamaré", "Pette": "Diamaré",
    "Guere": "Mayo-Danay", "Kar Hay": "Mayo-Danay", "Maga": "Mayo-Danay", "Vele": "Mayo-Danay", "Yagoua": "Mayo-Danay",
    "Guidiguis": "Mayo-Kani", "Kaele": "Mayo-Kani", "Mindif": "Mayo-Kani", "Moulvoudaye": "Mayo-Kani", "Moutourwa": "Mayo-Kani",
    "Kolofata": "Mayo-Sava", "Mada": "Mayo-Sava", "Mora": "Mayo-Sava", "Tokombere": "Mayo-Sava",
    "Bourha": "Mayo-Tsanaga", "Hina": "Mayo-Tsanaga", "Koza": "Mayo-Tsanaga", "Mogode": "Mayo-Tsanaga",
    "Mokolo": "Mayo-Tsanaga", "Mozogo": "Mayo-Tsanaga", "Roua": "Mayo-Tsanaga",
}
DEPT_COL = {"Logone-et-Chari": "#eda100", "Diamaré": "#2a78d6", "Mayo-Danay": "#eb6834",
            "Mayo-Kani": "#6250d6", "Mayo-Sava": "#e87ba4", "Mayo-Tsanaga": "#1baf7a"}
COMPLETE_FROM = "2021-07-01"   # all 32 districts enter values (explicit zeros) from mid-2021
TOP_K = 4


# --------------------------------------------------------------------- (1)
def descriptive(raw):
    full = raw.fillna(0)
    rc = raw.loc[COMPLETE_FROM:]
    fc = rc.fillna(0)
    tab = pd.DataFrame({
        "department": [DEPT[c] for c in raw.columns],
        "deaths_2018_2023": full.sum().values,
        "deaths_complete_period": fc.sum().values,
        "mean_weekly_complete_period": fc.mean().values,
        "pct_zero_weeks_complete_period": 100 * (fc == 0).mean().values,
        "pct_weeks_with_value_complete_period": 100 * rc.notna().mean().values,
        "max_weekly": full.max().values,
    }, index=raw.columns)
    tab["share_of_region_pct"] = 100 * tab.deaths_complete_period / tab.deaths_complete_period.sum()
    tab = tab.sort_values("deaths_complete_period", ascending=False)
    tab["cumulative_share_pct"] = tab.share_of_region_pct.cumsum()
    tab["flag_very_low"] = tab.mean_weekly_complete_period < 0.05
    tab.index.name = "health_district"
    # concentration: Gini coefficient of district totals
    v = np.sort(tab.deaths_complete_period.values)
    n = len(v)
    gini = (2 * np.sum((np.arange(1, n + 1)) * v) / (n * v.sum())) - (n + 1) / n
    summ = {"n_weeks_complete": int(len(rc)), "complete_from": COMPLETE_FROM,
            "pct_zero_district_weeks": float(100 * (fc == 0).values.mean()),
            "top4": list(tab.index[:4]), "top4_share": float(tab.share_of_region_pct.iloc[:4].sum()),
            "top5_share": float(tab.share_of_region_pct.iloc[:5].sum()),
            "n_ge1_per_week": int((tab.mean_weekly_complete_period >= 1).sum()),
            "n_ge05_per_week": int((tab.mean_weekly_complete_period >= 0.5).sum()),
            "n_very_low": int(tab.flag_very_low.sum()), "very_low": list(tab.index[tab.flag_very_low]),
            "zero_total_complete": list(tab.index[tab.deaths_complete_period == 0]),
            "gini": float(gini)}
    return tab, summ


# --------------------------------------------------------------------- (2)
class GlobalLGBM:
    """One LightGBM (Poisson) model shared across series, with a series
    indicator; recursive forecasts per series. The year variable is dropped
    (trees cannot extrapolate it)."""

    def __init__(self, names, params=None):
        self.names = list(names)
        self.params = params or {}

    def _tf(self, k):
        def t(X, dates):
            oh = np.zeros((len(X), len(self.names))); oh[:, k] = 1
            return np.column_stack([X[:, 1:], oh])
        return t

    def stacked(self, series):
        Xs, ys, ds = [], [], []
        for k, n in enumerate(self.names):
            X, t = F.build_matrix(series[n])
            Xs.append(self._tf(k)(X.values, X.index)); ys.append(t.values); ds.append(X.index.values)
        X, y, d = np.vstack(Xs), np.concatenate(ys), np.concatenate(ds)
        o = np.argsort(d, kind="stable")
        return X[o], y[o]

    def fit(self, series):
        X, y = self.stacked(series)
        self.est = M.lgbm_model(objective="poisson", **self.params).fit(X, y)
        self.members = {n: M.RecursiveRegressor(self.est, n, transform=self._tf(k)) for k, n in enumerate(self.names)}
        return self


def hierarchical(raw, y):
    T0 = len(y) - int(round(C.TEST_FRACTION * (len(y) - F.MAX_LAG)))
    test_pos = np.arange(T0, len(y))
    y_te = y.iloc[T0:]
    train_end = y.index[T0 - 1]
    full = raw.fillna(0)
    # choose the largest districts on TRAINING data of the complete-reporting period only
    top = list(full.loc[COMPLETE_FROM:train_end].mean().sort_values(ascending=False).index[:TOP_K])
    series = {n: full[n].astype(float) for n in top}
    series["Rest of region"] = (y - full[top].sum(axis=1)).astype(float)
    names = list(series)
    H = 4
    # tune the global model with forward-chaining CV on the training period
    gm = GlobalLGBM(names)
    Xs, ys = gm.stacked({n: s.iloc[:T0] for n, s in series.items()})
    grid = {"learning_rate": [0.03, 0.05], "n_estimators": [100, 200, 400], "num_leaves": [4, 7, 15],
            "min_child_samples": [10, 20, 40]}
    gs = GridSearchCV(M.lgbm_model(objective="poisson"), grid, cv=TimeSeriesSplit(C.N_CV_SPLITS),
                      scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xs, ys)
    gm = GlobalLGBM(names, gs.best_params_).fit({n: s.iloc[:T0] for n, s in series.items()})
    bottom = {}
    for n, s in series.items():
        bottom[("Moving average (8 wk)", n)] = forecast_matrix(M.MovingAverage(8), s, test_pos, H)
        bottom[("Global LightGBM (Poisson)", n)] = forecast_matrix(gm.members[n], s, test_pos, H)
        bottom[("Naive", n)] = forecast_matrix(M.Naive(), s, test_pos, H)
    rows = []
    for meth in ["Moving average (8 wk)", "Global LightGBM (Poisson)", "Naive"]:
        for h in range(1, H + 1):
            tot = sum(bottom[(meth, n)][h] for n in names)
            r = E.point_metrics(y_te.values, tot)
            a = E.alert_metrics(y_te.values, tot, float(np.quantile(y.iloc[:T0], .9)))
            rows.append({"level": "Region (bottom-up sum)", "method": meth, "h": h, "MAE": r["MAE"], "RMSE": r["RMSE"],
                         "R2": r["R2"], "alert_TP": a["TP"], "alert_FP": a["FP (false alarms)"]})
            for n in names:
                rr = E.point_metrics(series[n].iloc[T0:].values, bottom[(meth, n)][h])
                rows.append({"level": n, "method": meth, "h": h, "MAE": rr["MAE"], "RMSE": rr["RMSE"], "R2": rr["R2"],
                             "alert_TP": np.nan, "alert_FP": np.nan})
    S = json.load(open(C.RESULTS / "summary.json"))
    direct = {r["model"]: r for r in S["performance"] if r["h"] in (1, 4)}
    for mo in ["Moving average (8 wk)", "ARIMA", "LightGBM (tuned)", "XGBoost (tuned)"]:
        for h in (1, 4):
            r = [x for x in S["performance"] if x["model"] == mo and x["h"] == h][0]
            rows.append({"level": "Region (direct)", "method": mo, "h": h, "MAE": r["MAE"], "RMSE": r["RMSE"],
                         "R2": r["R2"], "alert_TP": np.nan, "alert_FP": np.nan})
    out = pd.DataFrame(rows)
    # Diebold-Mariano: bottom-up global LightGBM vs direct regional moving average
    ma_dir = forecast_matrix(M.MovingAverage(8), y, test_pos, H)
    dm = {}
    for h in range(1, H + 1):
        tot = sum(bottom[("Global LightGBM (Poisson)", n)][h] for n in names)
        dm[h] = E.diebold_mariano(y_te.values, tot, ma_dir[h], h)
    summ = {"top_districts": top, "global_params": gs.best_params_, "dm_bottomup_lgbm_vs_direct_ma": dm}
    return out, summ


# --------------------------------------------------------------------- (3)
def monitoring(raw, baseline_months=12, alpha=0.025, min_count=3, end="2023-12-01"):
    m = raw.loc[COMPLETE_FROM:].fillna(0).resample("MS").sum()
    m = m.loc[:end]
    rows = []
    for d in m.columns:
        s = m[d]
        for i in range(baseline_months, len(s)):
            base = s.iloc[i - baseline_months:i]
            mu, var = base.mean(), base.var(ddof=1)
            phi = max(var / mu, 1.0) if mu > 0 else 1.0
            if mu > 0:
                # negative binomial with mean mu and variance phi*mu
                if phi > 1:
                    r_ = mu / (phi - 1); p_ = r_ / (r_ + mu)
                    upper = stats.nbinom.ppf(1 - alpha, r_, p_)
                else:
                    upper = stats.poisson.ppf(1 - alpha, mu)
            else:
                upper = 0
            obs = s.iloc[i]
            rows.append({"district": d, "department": DEPT[d], "month": s.index[i].strftime("%Y-%m"), "observed": obs,
                         "expected": mu, "upper_975": upper,
                         "high_signal": bool(obs > upper and obs >= min_count),
                         "silence_signal": bool(obs == 0 and mu >= 2)})
    out = pd.DataFrame(rows)
    summ = {"months_evaluated": sorted(out.month.unique())[0] + " to " + sorted(out.month.unique())[-1],
            "n_district_months": int(len(out)), "n_high": int(out.high_signal.sum()),
            "n_silence": int(out.silence_signal.sum()),
            "districts_with_high": out[out.high_signal].district.value_counts().to_dict(),
            "districts_with_silence": out[out.silence_signal].district.value_counts().to_dict()}
    return out, m, summ


# --------------------------------------------------------------------- figure
def figure(tab, monthly, sig):
    fig = plt.figure(figsize=(7.5, 7.4))
    a = fig.add_axes([0.16, 0.56, 0.80, 0.40])
    t = tab.sort_values("mean_weekly_complete_period")
    yy = np.arange(len(t))
    a.hlines(yy, 0, t.mean_weekly_complete_period, color="#d6d5d0", lw=1)
    a.scatter(t.mean_weekly_complete_period, yy, c=[DEPT_COL[d] for d in t.department], s=26, zorder=3,
              edgecolor="white", lw=0.6)
    a.set_yticks(yy); a.set_yticklabels(t.index, fontsize=6.2)
    a.set_xlabel(f"Mean reported neonatal deaths per week (July 2021–December 2023)", fontsize=8)
    for i, (n, r) in enumerate(t.iterrows()):
        if r.mean_weekly_complete_period >= 0.3:
            a.text(r.mean_weekly_complete_period + 0.04, i, f"{r.share_of_region_pct:.0f}% of region", fontsize=6,
                   va="center", color=INK2)
    hs = [plt.Line2D([], [], marker="o", ls="", color=c, label=d) for d, c in DEPT_COL.items()]
    a.legend(handles=hs, fontsize=6.5, loc="lower right", title="Department", title_fontsize=7)
    a.text(-0.17, 1.02, "A", transform=a.transAxes, fontweight="bold", fontsize=11)
    a.grid(axis="y", visible=False)

    b = fig.add_axes([0.16, 0.06, 0.70, 0.40])
    order = list(tab.index[:16])
    mm = monthly.loc["2022-07-01":, order]
    im = b.imshow(mm.T.values, aspect="auto", cmap="Blues", vmin=0, vmax=max(1, np.percentile(mm.values, 99)))
    b.set_yticks(range(len(order))); b.set_yticklabels(order, fontsize=6.2)
    b.set_xticks(range(0, len(mm), 3)); b.set_xticklabels([d.strftime("%b %Y") for d in mm.index[::3]], fontsize=6.2)
    s = sig.set_index(["district", "month"])
    for j, d in enumerate(order):
        for i, mo in enumerate(mm.index.strftime("%Y-%m")):
            if (d, mo) in s.index:
                r = s.loc[(d, mo)]
                if r.high_signal:
                    b.scatter(i, j, marker="^", s=28, color="#e34948", edgecolor="white", lw=0.5)
                if r.silence_signal:
                    b.scatter(i, j, marker="o", s=22, facecolor="white", edgecolor=INK, lw=0.9)
    b.grid(False)
    cb = fig.add_axes([0.88, 0.06, 0.02, 0.40]); fig.colorbar(im, cax=cb); cb.tick_params(labelsize=6)
    cb.set_ylabel("Reported deaths per month", fontsize=7)
    b.legend(handles=[plt.Line2D([], [], marker="^", ls="", color="#e34948", label="Unusually high month"),
                      plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Unexpected zero (silence)")],
             fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    b.text(-0.17, 1.02, "B", transform=b.transAxes, fontweight="bold", fontsize=11)
    save(fig, "Fig9_district_analysis")


def run():
    raw = D.load_raw()
    y = D.regional_series(raw)
    tab, s1 = descriptive(raw)
    tab.round(3).to_csv(C.TABLES / "S10_Table_district_descriptive.csv")
    hier, s2 = hierarchical(raw, y)
    hier.round(3).to_csv(C.TABLES / "S11_Table_hierarchical_forecasts.csv", index=False)
    sig, monthly, s3 = monitoring(raw)
    sig.round(3).to_csv(C.TABLES / "S12_Table_district_monitoring_signals.csv", index=False)
    figure(tab, monthly, sig)
    sens = sensitivity_without_reporting_gap(raw)
    m2 = raw["Maroua 2"].fillna(0).resample("MS").sum()
    s3["maroua2_monthly_2023"] = {k.strftime("%Y-%m"): float(v) for k, v in m2.loc["2023-01-01":].items()}
    s3["maroua2_mean_2022"] = float(m2.loc["2022"].mean())
    summ = {"descriptive": s1, "hierarchical": s2, "monitoring": s3,
            "sensitivity_excluding_maroua2": sens.round(4).to_dict("records")}
    json.dump(summ, open(C.RESULTS / "district_summary.json", "w"), indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return tab, hier, sig, summ


def sensitivity_without_reporting_gap(raw):
    """Re-run the regional comparison on the series EXCLUDING Maroua 2, whose
    reports fall to zero from May 2023 (probable reporting interruption).
    Hyperparameters of the main analysis are reused."""
    y = (D.regional_series(raw) - raw["Maroua 2"].fillna(0)).astype(float)
    T0 = len(y) - int(round(C.TEST_FRACTION * (len(y) - F.MAX_LAG)))
    test_pos = np.arange(T0, len(y)); y_te = y.iloc[T0:]
    S = json.load(open(C.RESULTS / "summary.json"))
    xp, lp = S["tuning"]["xgb"]["params"], S["tuning"]["lgbm"]["params"]
    mods = {"Moving average (8 wk)": M.MovingAverage(8), "ARIMA": M.ARIMAFourier(), "Naive": M.Naive(),
            "XGBoost (tuned)": M.RecursiveRegressor(M.xgb_model(**xp), "x"),
            "LightGBM (tuned)": M.RecursiveRegressor(M.lgbm_model(**lp), "l")}
    rows, P = [], {}
    for n, mo in mods.items():
        P[n] = forecast_matrix(mo.fit(y.iloc[:T0]), y, test_pos, 4)
    for n in mods:
        for h in (1, 4):
            r = E.point_metrics(y_te.values, P[n][h])
            st, pv = (np.nan, np.nan) if n.startswith("Moving") else E.diebold_mariano(y_te.values, P[n][h], P["Moving average (8 wk)"][h], h)
            rows.append({"series": "Region excluding Maroua 2", "model": n, "h": h, "MAE": r["MAE"], "RMSE": r["RMSE"],
                         "R2": r["R2"], "Bias": r["Bias"], "DM_vs_MA8": st, "p_vs_MA8": pv})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(C.TABLES / "S13_Table_sensitivity_excluding_Maroua2.csv", index=False)
    return out


if __name__ == "__main__":
    tab, hier, sig, summ = run()
    print(json.dumps(summ, indent=1, default=str)[:3000])
    print(hier[hier.level.str.startswith("Region")].round(3).to_string())
    print(hier[(~hier.level.str.startswith("Region")) & (hier.h == 1)].round(3).to_string())
