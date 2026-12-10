"""Exogenous covariates: monthly malaria cases (DHIS-Minsante-CM, MAPE16_H_13).

Monthly totals are only known once a month is complete and reported. To keep
predictors strictly available at the forecast origin, the covariate for target
week t uses the malaria total of month(t) - LAG months. With LAG = 2 the value is
complete at every origin for horizons up to 4 weeks (main analysis); LAG = 1 is
an optimistic sensitivity analysis (assumes immediate reporting).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ROOT

MALARIA_FILE = ROOT / "data and code" / "covariates" / "malaria_cases_monthly_by_district_2018_2024.xls"
MONTHS_FR = {"Janvier": 1, "Février": 2, "Mars": 3, "Avril": 4, "Mai": 5, "Juin": 6, "Juillet": 7,
             "Août": 8, "Septembre": 9, "Octobre": 10, "Novembre": 11, "Décembre": 12}


def load_malaria(path=MALARIA_FILE) -> pd.DataFrame:
    df = pd.read_excel(path, header=1)
    df = df.rename(columns={df.columns[0]: "period"})
    mon = df["period"].str.split().str[0].map(MONTHS_FR)
    yr = df["period"].str.split().str[1].astype(int)
    df.index = pd.PeriodIndex.from_fields(year=yr, month=mon, freq="M")
    df = df.drop(columns="period").apply(pd.to_numeric, errors="coerce")
    df.columns = [c.replace("MAPE16_H_13.Paludisme District ", "").strip() for c in df.columns]
    return df


def regional_malaria(path=MALARIA_FILE) -> pd.Series:
    m = load_malaria(path)
    s = m.sum(axis=1, min_count=1)
    s.name = "malaria_cases"
    return s


class MalariaFeatures:
    """Callable transform for RecursiveRegressor: appends log malaria cases of
    months (t-LAG) and (t-LAG-1) and their difference to the design matrix."""

    def __init__(self, lag: int = 2, series: pd.Series | None = None, base=None):
        self.lag = lag
        self.s = np.log1p(series if series is not None else regional_malaria())
        self.base = base

    def values(self, dates):
        per = pd.DatetimeIndex(dates).to_period("M")
        # months before Jan 2018 are unavailable: carry the first observed month backwards
        a = self.s.reindex(per - self.lag).fillna(self.s.iloc[0]).values
        b = self.s.reindex(per - self.lag - 1).fillna(self.s.iloc[0]).values
        return np.column_stack([a, a - b])

    def __call__(self, X, dates):
        X = self.base(X, dates) if self.base else X
        return np.column_stack([X, self.values(dates)])


CLIMATE_FILE = ROOT / "data and code" / "covariates" / "climate_monthly_far_north_2007_2026.csv"
CLIMATE_VARS = ["rain_mm", "t2m_c", "rh_pct", "soil_water_m3m3"]


def regional_climate(path=CLIMATE_FILE) -> pd.DataFrame:
    """Monthly Far North means (CHIRPS v3 rainfall, ERA5-Land; see tools/extract_climate.py)."""
    c = pd.read_csv(path)
    c.index = pd.PeriodIndex.from_fields(year=c.year, month=c.month, freq="M")
    c["rain_mm"] = np.log1p(c["rain_mm"])
    return c[CLIMATE_VARS]


class ClimateFeatures:
    """Appends climate of month(t) - LAG (rain on log scale, temperature,
    relative humidity, soil water); same availability rule as malaria."""

    def __init__(self, lag: int = 2, base=None, vars=CLIMATE_VARS):
        self.lag, self.base = lag, base
        self.c = regional_climate()[list(vars)]

    def values(self, dates):
        per = pd.DatetimeIndex(dates).to_period("M")
        return self.c.reindex(per - self.lag).values

    def __call__(self, X, dates):
        X = self.base(X, dates) if self.base else X
        return np.column_stack([X, self.values(dates)])
