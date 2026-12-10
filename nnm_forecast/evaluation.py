"""Metrics, uncertainty quantification and alert evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def point_metrics(y, p, scale=None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    mse = np.mean(e ** 2)
    out = {
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(mse),
        "MSE": mse,
        "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
        "Bias": np.mean(p - y),
        "MaxAE": np.max(np.abs(e)),
        "pct_abs_err_le2": 100 * np.mean(np.abs(e) <= 2),
    }
    if scale:
        out["MASE"] = out["MAE"] / scale
    return out


def block_bootstrap_ci(y, p, n_boot=2000, block=4, seed=42, alpha=0.05):
    """Moving-block bootstrap CIs for MAE, RMSE and R2 (preserves short-range
    autocorrelation of the errors)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    n = len(y)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    res = {"MAE": [], "RMSE": [], "R2": []}
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        yy, pp = y[idx], p[idx]
        e = yy - pp
        res["MAE"].append(np.mean(np.abs(e)))
        res["RMSE"].append(np.sqrt(np.mean(e ** 2)))
        ss = np.sum((yy - yy.mean()) ** 2)
        res["R2"].append(1 - np.sum(e ** 2) / ss if ss > 0 else np.nan)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {k: tuple(np.nanpercentile(v, q)) for k, v in res.items()}


def diebold_mariano(y, p1, p2, h=1, power=2):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample
    correction. Negative statistic => model 1 more accurate."""
    y = np.asarray(y, float)
    d = np.abs(y - p1) ** power - np.abs(y - p2) ** power
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * k
    pval = 2 * stats.t.sf(np.abs(stat), df=n - 1)
    return stat, pval


def interval_quantiles(residuals_by_h: dict[int, np.ndarray], levels=(0.80, 0.95)):
    """Empirical (split-conformal-style) residual quantiles per horizon,
    estimated on out-of-fold forecast errors from the TRAINING period."""
    out = {}
    for h, r in residuals_by_h.items():
        out[h] = {}
        for lv in levels:
            lo, hi = np.quantile(r, [(1 - lv) / 2, 1 - (1 - lv) / 2])
            out[h][lv] = (lo, hi)
    return out


def coverage(y, p, lohi):
    lo, hi = lohi
    y, p = np.asarray(y), np.asarray(p)
    lower, upper = np.clip(p + lo, 0, None), p + hi
    return 100 * np.mean((y >= lower) & (y <= upper)), np.mean(upper - lower)


def alert_metrics(y, signal, thr) -> dict:
    """Confusion-matrix based evaluation of a binary alert
    (observed high-mortality week: y >= thr)."""
    obs = np.asarray(y) >= thr
    sig = np.asarray(signal) >= thr
    tp, fp = int(np.sum(sig & obs)), int(np.sum(sig & ~obs))
    fn, tn = int(np.sum(~sig & obs)), int(np.sum(~sig & ~obs))

    def ratio(a, b):
        return a / b if b else np.nan

    return {
        "observed_alert_weeks": tp + fn, "alerts_issued": tp + fp,
        "TP": tp, "FP (false alarms)": fp, "FN (missed)": fn, "TN": tn,
        "Sensitivity": ratio(tp, tp + fn), "Specificity": ratio(tn, tn + fp),
        "PPV": ratio(tp, tp + fp), "NPV": ratio(tn, tn + fn),
        "F1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def wilson_ci(k, n, alpha=0.05):
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    phat = k / n
    den = 1 + z ** 2 / n
    c = (phat + z ** 2 / (2 * n)) / den
    hw = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / den
    return (c - hw, c + hw)


def fmt_ci(x, ci, d=2):
    return f"{x:.{d}f} ({ci[0]:.{d}f}–{ci[1]:.{d}f})"
