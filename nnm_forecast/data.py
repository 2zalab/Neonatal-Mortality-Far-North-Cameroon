"""Loading of the DHIS-Minsante-CM extract and data-quality assessment."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RAW_DATA, RAW_DATA_EXT, STUDY_END

PREFIX = "MAPE16_H_26.Deces Néonatal District "


def load_raw(path=RAW_DATA, end=STUDY_END) -> pd.DataFrame:
    """Return a DataFrame indexed by week start (Monday) with one column per
    health district. Empty cells are kept as NaN (not reported / not stored)."""
    df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip())
    df = df.set_index("Date").sort_index()
    df.columns = [c.replace(PREFIX, "").strip() for c in df.columns]
    # model development uses the complete calendar years 2018-2023
    df = df.loc["2018-01-01":end]
    full = pd.date_range(df.index.min(), df.index.max(), freq="W-MON")
    if len(full) != len(df):
        df = df.reindex(full)  # make missing weeks explicit
    df.index.name = "week_start"
    return df


def load_extended() -> pd.DataFrame:
    """2018-2025 extract used for the external temporal validation (2024-2025)."""
    return load_raw(RAW_DATA_EXT, end="2025-12-31")


def regional_series(raw: pd.DataFrame) -> pd.Series:
    """Weekly regional total of reported neonatal deaths (sum over districts).
    A week with no value for any district contributes 0, as in DHIS2 pivot
    exports; this is examined in the sensitivity analyses."""
    s = raw.sum(axis=1, min_count=0).astype(float)
    s.name = "deaths"
    return s


def completeness_tables(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Data-quality indicators by year and by district."""
    year = raw.index.year
    vals = raw.notna()
    by_year = pd.DataFrame({
        "weeks": raw.groupby(year).size(),
        "district_weeks_expected": raw.groupby(year).size() * raw.shape[1],
        "cells_with_value": vals.groupby(year).sum().sum(axis=1),
        "explicit_zeros": (raw == 0).groupby(year).sum().sum(axis=1),
        "weeks_no_district_value": (vals.sum(axis=1) == 0).groupby(year).sum(),
        "districts_ever_reporting": vals.groupby(year).any().sum(axis=1),
        "mean_districts_with_value_per_week": vals.sum(axis=1).groupby(year).mean(),
        "total_reported_deaths": raw.sum(axis=1).groupby(year).sum(),
    })
    by_year["pct_cells_with_value"] = 100 * by_year["cells_with_value"] / by_year["district_weeks_expected"]
    by_year["pct_values_explicit_zero"] = 100 * by_year["explicit_zeros"] / by_year["cells_with_value"].replace(0, np.nan)
    by_year.index.name = "year"

    by_district = pd.DataFrame({
        "pct_weeks_with_value_2018_2020": 100 * vals.loc[:"2020"].mean(),
        "pct_weeks_with_value_2021_2023": 100 * vals.loc["2021":].mean(),
        "total_deaths_2018_2023": raw.sum(),
        "mean_weekly_deaths_2021_2023": raw.loc["2021":].mean(),
        "max_weekly_deaths": raw.max(),
    }).sort_values("total_deaths_2018_2023", ascending=False)
    by_district.index.name = "district"

    weekly = pd.DataFrame({
        "deaths": regional_series(raw),
        "districts_with_value": vals.sum(axis=1),
        "districts_with_nonzero": (raw > 0).sum(axis=1),
    })
    return {"by_year": by_year, "by_district": by_district, "weekly": weekly}


def outlier_flags(s: pd.Series, k: float = 3.5) -> pd.DataFrame:
    """Robust outlier screening (modified z-score on 13-week rolling median)."""
    med = s.rolling(13, center=True, min_periods=5).median()
    mad = (s - med).abs().rolling(13, center=True, min_periods=5).median()
    z = 0.6745 * (s - med) / mad.replace(0, np.nan)
    out = pd.DataFrame({"deaths": s, "rolling_median": med, "mod_z": z})
    out["flag"] = out["mod_z"].abs() > k
    return out
