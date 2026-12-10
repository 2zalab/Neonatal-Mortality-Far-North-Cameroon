"""Publication figures (PLOS: TIFF, RGB, >=300 dpi, width <= 7.5 in)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .config import FIGURES, MAIN_HORIZONS

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
ALERT = "#e34948"
COL = {"XGBoost (tuned)": BLUE, "LightGBM (tuned)": ORANGE, "ARIMA": AQUA, "Seasonal naive": YELLOW,
       "Naive": INK2, "Negative binomial GLM": VIOLET, "ETS": MAGENTA, "Moving average (8 wk)": "#8c8b86"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
    "savefig.dpi": 300, "figure.dpi": 100,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{name}.tif", dpi=300, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def fig_pipeline():
    from .fig_pipeline import fig_pipeline as _f
    return _f()


def _fig_pipeline_v0():
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.set_axis_off(); ax.set_xlim(-1.5, 101); ax.set_ylim(0, 30)
    boxes = [
        ("DHIS-\nMinsante-CM\nextract\n32 districts\n2018–2023", 0),
        ("Data quality\nassessment\n+ regional\naggregation", 1),
        ("Past-only\nfeatures\n(lags, lagged\nmeans,\ncalendar)", 2),
        ("Chrono-\nlogical split\ntrain 80%\ntest 20%", 3),
        ("Tuning by\nforward-\nchaining CV\n(5 folds)", 4),
        ("Recursive\n1–13-week\nforecasts\n+ 6 bench-\nmarks", 5),
        ("Metrics,\nCIs, PIs,\nalert\nevaluation,\nsimulation", 6),
    ]
    w, gap = 12.6, 1.9
    for txt, i in boxes:
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 4), w, 22, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="#eef4fc" if i not in (3, 4) else "#fdf0ea", ec=BLUE if i not in (3, 4) else ORANGE, lw=1))
        ax.text(x + w / 2, 15, txt, ha="center", va="center", fontsize=7, color=INK)
        if i < 6:
            ax.annotate("", xy=(x + w + gap - .2, 15), xytext=(x + w + .3, 15),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ax.text(3 * (w + gap) + w, 1, "Test period never used for tuning, thresholds or interval calibration",
            ha="center", fontsize=7, color=ORANGE, style="italic")
    save(fig, "Fig2_pipeline")


def fig_series(y, qc, T0, thr):
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    a.axvspan(y.index[T0], y.index[-1] + pd.Timedelta(days=6), color="#fdf0ea", lw=0, label="Test period")
    a.plot(y.index, y.values, color=INK, lw=1.1, label="Reported neonatal deaths (regional total)")
    a.plot(y.index, y.rolling(13, center=True, min_periods=4).mean(), color=BLUE, lw=2, label="13-week centred mean")
    a.axhline(thr, color=ALERT, ls="--", lw=1.2, label=f"Alert threshold ({thr:.0f}/week, P90 of training data)")
    a.set_ylabel("Deaths per week")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=7, ncol=2)
    a.set_ylim(0, 32)
    a.text(-0.08, 1.02, "A", transform=a.transAxes, fontweight="bold", fontsize=11)
    w = qc["weekly"]
    b.fill_between(w.index, 0, w["districts_with_value"], color="#c8dcf4", step="mid", lw=0, label="Districts with a value entered")
    b.plot(w.index, w["districts_with_nonzero"], color=BLUE, lw=1, drawstyle="steps-mid", label="Districts reporting ≥1 death")
    b.set_ylim(0, 33); b.set_ylabel("Districts (of 32)")
    b.legend(loc="upper left", fontsize=7, ncol=2)
    b.set_title("B", loc="left", fontweight="bold")
    save(fig, "Fig3_time_series_completeness")


def fig_distribution(y):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 2.9), gridspec_kw={"width_ratios": [1.6, 1]})
    a.hist(y.values, bins=np.arange(-0.5, y.max() + 1.5, 1), color=BLUE, edgecolor="white", lw=.6)
    a.axvline(y.quantile(.9), color=ALERT, ls="--", lw=1.2, label="P90 (full series)")
    a.set_xlabel("Reported neonatal deaths per week"); a.set_ylabel("Number of weeks"); a.legend(fontsize=7)
    a.set_title("A", loc="left", fontweight="bold")
    years = sorted(set(y.index.year))
    b.boxplot([y[y.index.year == yr].values for yr in years], tick_labels=[str(v) for v in years],
              medianprops=dict(color=ORANGE, lw=1.6), flierprops=dict(marker="o", ms=3, mfc=INK2, mec="none"),
              boxprops=dict(color=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    b.set_ylabel("Deaths per week"); b.tick_params(axis="x", labelsize=7)
    b.set_title("B", loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "Fig4_distribution")


def fig_residuals(y, preds, test_index):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)
    for ax, n, lab in zip(axes, ["XGBoost (tuned)", "LightGBM (tuned)"], "AB"):
        e = y.loc[test_index].values - preds[n][1]
        ax.hist(e, bins=np.arange(np.floor(e.min()) - .5, np.ceil(e.max()) + 1, 1), color=COL[n], edgecolor="white")
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(f"{lab}   {n.split()[0]}: mean error {e.mean():+.2f}", loc="left", fontsize=9)
        ax.set_xlabel("Observed − predicted (deaths/week), h = 1")
    axes[0].set_ylabel("Number of test weeks")
    fig.tight_layout()
    save(fig, "Fig5_residuals")


def fig_test(y, preds, q, test_index, thr):
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.0), sharex=True)
    obs = y.loc[test_index]
    for ax, h, lab in zip(axes, (1, 4), "AB"):
        for n in ["XGBoost (tuned)", "LightGBM (tuned)"]:
            p = preds[n][h]
            lo, hi = q[n][h][0.80]
            if n.startswith("XGB"):
                ax.fill_between(test_index, np.clip(p + lo, 0, None), p + hi, color=BLUE, alpha=.13, lw=0,
                                label="XGBoost 80% prediction interval")
            ax.plot(test_index, p, color=COL[n], lw=1.6, label=n.replace(" (tuned)", ""))
        ax.plot(test_index, preds["Seasonal naive"][h], color=YELLOW, lw=1.1, ls="-", alpha=.9, label="Seasonal naive")
        ax.plot(test_index, obs.values, color=INK, lw=1.2, marker="o", ms=3, label="Observed")
        ax.axhline(thr, color=ALERT, ls="--", lw=1, label="Alert threshold")
        ax.set_ylabel("Deaths per week")
        ax.set_title(f"{lab}   {h}-week-ahead forecasts (recursive, no intermediate observations)", loc="left", fontsize=9)
    axes[0].legend(fontsize=7, ncol=3, loc="upper right")
    fig.tight_layout()
    save(fig, "Fig6_test_period_forecasts")


def fig_horizon(perf):
    show = ["Naive", "Seasonal naive", "Moving average (8 wk)", "ETS", "ARIMA", "Negative binomial GLM", "XGBoost (tuned)", "LightGBM (tuned)"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for n in show:
        d = perf[perf.model == n]
        kw = dict(color=COL.get(n, INK2), lw=2.2 if "tuned" in n else 1.2, marker="o", ms=3.5)
        a.plot(d.h, d.MAE, label=n.replace(" (tuned)", ""), **kw)
        b.plot(d.h, d.RMSE, **kw)
    a.set_xlabel("Forecast horizon (weeks)"); a.set_ylabel("MAE (deaths/week)")
    b.set_xlabel("Forecast horizon (weeks)"); b.set_ylabel("RMSE (deaths/week)")
    a.set_title("A", loc="left", fontweight="bold"); b.set_title("B", loc="left", fontweight="bold")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(.5, -.08))
    fig.tight_layout(rect=(0, .08, 1, 1))
    save(fig, "Fig7_performance_by_horizon")


def fig_forecast(y, fut, thr, weeks=104, name="Fig8_prospective_forecasts"):
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.0), sharex=True, sharey=True)
    hist = y.loc["2021-01-01":]
    for ax, n, lab in zip(axes, ["XGBoost (tuned)", "LightGBM (tuned)"], "AB"):
        d = fut[n]["weekly"].iloc[:weeks]
        ax.plot(hist.index, hist.values, color=INK, lw=1, label="Observed 2021–2023")
        ax.fill_between(d.week_start, d.lo95, d.hi95, color=COL[n], alpha=.12, lw=0, label="95% simulation interval")
        ax.fill_between(d.week_start, d.lo80, d.hi80, color=COL[n], alpha=.25, lw=0, label="80% simulation interval")
        ax.plot(d.week_start, d["median"], color=COL[n], lw=1.8, label="Median simulated path")
        ax.axhline(thr, color=ALERT, ls="--", lw=1, label="Alert threshold")
        ax.set_ylabel("Deaths per week")
        ax.set_title(f"{lab}   {n.replace(' (tuned)', '')}", loc="left", fontsize=9)
    axes[0].legend(fontsize=7, ncol=3, loc="upper left")
    fig.tight_layout()
    save(fig, name)


def fig_importance(imp):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)
    for ax, n, lab in zip(axes, ["XGBoost (tuned)", "LightGBM (tuned)"], "AB"):
        d = imp[imp.model == n].sort_values("MAE_increase")
        ax.barh(d.feature, d.MAE_increase, xerr=d.sd, color=COL[n], height=.6, error_kw=dict(ecolor=INK2, lw=.8))
        ax.set_xlabel("Increase in test MAE when permuted")
        ax.set_title(f"{lab}   {n.split()[0]}", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "S1_Fig_permutation_importance")


def make_all(y, raw, qc, T0, thr, preds, perf, q, fut, imp, test_index, oof, tuned):
    fig_pipeline()
    fig_series(y, qc, T0, thr)
    fig_distribution(y)
    fig_residuals(y, preds, test_index)
    fig_test(y, preds, q, test_index, thr)
    fig_horizon(perf)
    fig_forecast(y, fut, thr, 104)
    fig_forecast(y, fut, thr, 260, "S2_Fig_prospective_forecasts_2024_2028")
    fig_importance(imp)
