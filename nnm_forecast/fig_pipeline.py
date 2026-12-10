"""Figure 2: analysis and validation pipeline (Revision 1)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from .config import RESULTS
from .plots import save

INK, INK2 = "#0b0b0b", "#52514e"
STAGE = {  # fill, edge
    "data": ("#eef4fc", "#2a78d6"),
    "valid": ("#fdf0ea", "#eb6834"),
    "model": ("#eaf7f1", "#1baf7a"),
    "eval": ("#f1effc", "#6250d6"),
}


def box(ax, x, y, w, h, title, body, kind):
    fc, ec = STAGE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", fc=fc, ec=ec, lw=1.1))
    ax.text(x + 0.9, y + h - 0.9, title, fontsize=7.3, fontweight="bold", color=INK, va="top")
    ax.text(x + 0.9, y + h - 3.6, body, fontsize=6.3, color=INK2, va="top", linespacing=1.32)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=0.9,
                                 shrinkA=0, shrinkB=0))


def fig_pipeline():
    S = json.load(open(RESULTS / "summary.json"))
    fig = plt.figure(figsize=(7.5, 5.0))
    ax = fig.add_axes([0, 0.27, 1, 0.73]); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 47)
    heads = [(1, "1  Data"), (26, "2  Series & predictors"), (51, "3  Validation design"), (76, "4  Models & evaluation")]
    for x, t in heads:
        ax.text(x, 46.5, t, fontsize=8.2, fontweight="bold", color=INK, va="top")
    W, H = 22.5, 12.2
    R1, R2, R3 = 30.5, 16.0, 1.5
    box(ax, 1, R1, W, H, "DHIS-Minsante-CM extract",
        "Weekly reported neonatal deaths\n32 health districts, 313 weeks\n1 Jan 2018 – 25 Dec 2023", "data")
    box(ax, 1, R2, W, H, "Data quality assessment",
        "Completeness by year/district\nExplicit zeros, silent weeks\nOutlier screening (mod. z-score)", "data")
    box(ax, 1, R3, W, H, "Exogenous covariates",
        "Malaria cases (DHIS2, monthly)\nCHIRPS v3 rainfall, ERA5-Land\nUsed at month(t) − 2", "data")
    box(ax, 26, R1, W, H, "Outcome series",
        "Regional weekly total (32 districts)\nHierarchical: 4 largest districts\n+ rest of region", "data")
    box(ax, 26, R3, W, R2 + H - R3, "Past-only predictors",
        "Lag1–Lag3: y(t−1), y(t−2), y(t−3)\nRM4 = mean of y(t−1 … t−4)\nRM8 = mean of y(t−1 … t−8)\n"
        "Year, month, ISO week of t\n(+ lagged covariates)\n\nUnit tests: changing y(t) leaves\n"
        "all predictors of week t unchanged", "data")
    box(ax, 51, R1, W, H, "Chronological split",
        f"Training: {S['split']['n_train_rows']} weeks (26 Feb 2018 –\n24 Oct 2022)\n"
        f"Test: {S['split']['n_test']} weeks (31 Oct 2022 –\n25 Dec 2023)", "valid")
    box(ax, 51, R2, W, H, "Forward-chaining CV",
        "TimeSeriesSplit, 5 folds (below)\nGrid search, 324 configs/model\nOut-of-fold errors → intervals", "valid")
    box(ax, 51, R3, W, H, "Training-only quantities",
        "Alert threshold: P90 (≥ 13/week)\nHyperparameters, intervals,\ndistrict selection", "valid")
    box(ax, 76, R1, W, H, "Models",
        "XGBoost, LightGBM (tuned)\n6 benchmarks: naive, seasonal\nnaive, moving average, ETS,\nARIMA, negative binomial GLM", "model")
    box(ax, 76, R2, W, H, "Recursive forecasts",
        "Horizons 1–13 weeks, no\nintermediate observations\nMAE, RMSE, R², MASE, CIs, DM", "eval")
    box(ax, 76, R3, W, H, "Public health outputs",
        "Alerts: TP / FP / FN, PPV\nDistrict monitoring signals\n2024–2025 simulations", "eval")
    ym1, ym2, ym3 = R1 + H / 2, R2 + H / 2, R3 + H / 2
    for x in (23.9, 48.9, 73.9):
        arrow(ax, x, ym1, x + 1.8, ym1)
    arrow(ax, 48.9, ym2, 50.7, ym2)
    arrow(ax, 73.9, ym2, 75.7, ym2)
    arrow(ax, 23.9, ym3, 25.7, ym3)
    for x in (12.2, 62.2, 87.2):
        arrow(ax, x, R1 - 0.4, x, R2 + H + 0.4)
        arrow(ax, x, R2 - 0.4, x, R3 + H + 0.4)
    arrow(ax, 37.2, R1 - 0.4, 37.2, R2 + H + 0.4)

    # timeline of folds
    tl = fig.add_axes([0.11, 0.05, 0.86, 0.17])
    t0, t1 = pd.Timestamp("2018-01-01"), pd.Timestamp("2024-01-01")
    for k, f in enumerate(S["cv_folds"]):
        yk = 5 - k
        tl.add_patch(Rectangle((pd.Timestamp(f["train_start"]), yk - 0.35), pd.Timestamp(f["train_end"]) - pd.Timestamp(f["train_start"]),
                               0.7, fc="#9cc3ee", ec="none"))
        tl.add_patch(Rectangle((pd.Timestamp(f["val_start"]), yk - 0.35), pd.Timestamp(f["val_end"]) - pd.Timestamp(f["val_start"]),
                               0.7, fc="#eb6834", ec="none"))
        tl.text(t0 - pd.Timedelta(days=20), yk, f"CV fold {k + 1}", fontsize=6, ha="right", va="center", color=INK2)
    tr0, tr1 = pd.Timestamp(S["split"]["train_period"][0]), pd.Timestamp(S["split"]["train_period"][1])
    te0, te1 = pd.Timestamp(S["split"]["test_period"][0]), pd.Timestamp(S["split"]["test_period"][1])
    tl.add_patch(Rectangle((tr0, -0.35), tr1 - tr0, 0.7, fc="#2a78d6", ec="none"))
    tl.add_patch(Rectangle((te0, -0.35), te1 - te0 + pd.Timedelta(days=6), 0.7, fc="#6250d6", ec="none"))
    tl.text(t0 - pd.Timedelta(days=20), 0, "Final model", fontsize=6, ha="right", va="center", color=INK)
    tl.text(te0 + (te1 - te0) / 2, 0, "Test", fontsize=6, ha="center", va="center", color="white", fontweight="bold")
    tl.text(tr0 + (tr1 - tr0) / 2, 0, "Training", fontsize=6, ha="center", va="center", color="white", fontweight="bold")
    tl.set_xlim(t0, t1); tl.set_ylim(-0.8, 5.8); tl.set_yticks([])
    import matplotlib.dates as mdates
    tl.xaxis.set_major_locator(mdates.YearLocator()); tl.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    tl.tick_params(axis="x", labelsize=6.5)
    for sp in ("left", "right", "top"):
        tl.spines[sp].set_visible(False)
    tl.grid(axis="y", visible=False)
    tl.set_title("Time frame of cross-validation folds (light blue: fold training, orange: fold validation) and of the final split",
                 fontsize=6.8, loc="left", color=INK)
    save(fig, "Fig2_pipeline")


if __name__ == "__main__":
    fig_pipeline()
