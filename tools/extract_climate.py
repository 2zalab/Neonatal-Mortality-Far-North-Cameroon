"""Regional (Far North polygon, GADM 4.1) monthly climate series from raw
CHIRPS v3 and ERA5-Land files.

    python tools/extract_climate.py /path/to/data/raw/climate

Raw files (3.1 GB) come from github.com/2zalab/Game-Theoretic-Machine-Learning
(data/raw/climate); only the derived regional CSV is stored in this repository.
Rainfall: CHIRPS v3 monthly fields are available for May-October every year and
for all months from April 2023; missing dry-season months (Nov-Apr before 2023,
typically < 5 mm) are filled with the regional calendar-month climatology of the
available months (flag rain_source = 'climatology').
ERA5-Land: 2 m temperature, 2 m dewpoint (-> relative humidity), volumetric soil
water layer 1 (grid points with ~0 soil water, i.e. Lake Chad, excluded) and
surface solar radiation; area-weighted (cos latitude) mean of grid points
inside the polygon.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
import xarray as xr
from shapely.geometry import Point, shape
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/gtml/data/raw/climate")
POLY = json.load(open(ROOT / "data and code" / "covariates" / "boundaries" / "gadm41_CMR_1_ExtremeNord.json"))
geom = [f["geometry"] for f in POLY["features"]]
poly = prep(shape(geom[0]))

# --- CHIRPS
rows = []
for f in sorted(glob.glob(str(RAW / "chirps_v3" / "chirps-v3.0.*.*.tif"))):
    m = re.search(r"(\d{4})\.(\d{2})\.tif$", f)
    if not m:
        continue
    with rasterio.open(f) as r:
        arr, tr = rasterio.mask.mask(r, geom, crop=True, nodata=np.nan, filled=True)
    a = arr[0].astype(float)
    a[a < 0] = np.nan
    lat = tr.f + tr.e * (np.arange(a.shape[0]) + 0.5)
    w = np.cos(np.deg2rad(lat))[:, None] * np.isfinite(a)
    rows.append({"year": int(m.group(1)), "month": int(m.group(2)),
                 "rain_mm": float(np.nansum(np.nan_to_num(a) * w) / w.sum())})
ch = pd.DataFrame(rows)

# --- ERA5-Land
ds = xr.open_dataset(RAW / "era5_land" / "data_stream-moda.nc")
la, lo = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
inside = np.vectorize(lambda y, x: poly.contains(Point(x, y)))(la, lo)
t2m = ds.t2m.values - 273.15
d2m = ds.d2m.values - 273.15
rh = 100 * np.exp(17.625 * d2m / (243.04 + d2m)) / np.exp(17.625 * t2m / (243.04 + t2m))
sw = ds.swvl1.values
soil_ok = np.nanmean(sw, axis=0) > 0.02
wlat = np.cos(np.deg2rad(la))


def wmean(v, mask):
    ww = wlat * mask
    return np.array([np.nansum(np.nan_to_num(x) * ww) / np.sum(ww * np.isfinite(x)) for x in v])


tt = pd.DatetimeIndex(ds.valid_time.values)
era = pd.DataFrame({"year": tt.year, "month": tt.month,
                    "t2m_c": wmean(t2m, inside), "rh_pct": wmean(rh, inside),
                    "soil_water_m3m3": wmean(sw, inside & soil_ok),
                    "solar_rad_mj": wmean(ds.ssrd.values / 1e6, inside)})

out = era.merge(ch, on=["year", "month"], how="left")
out["rain_source"] = np.where(out.rain_mm.notna(), "chirps_v3", "climatology")
clim = ch.groupby("month").rain_mm.mean()
out.loc[out.rain_mm.isna(), "rain_mm"] = out.loc[out.rain_mm.isna(), "month"].map(clim).fillna(0.0)
out = out.sort_values(["year", "month"])
dst = ROOT / "data and code" / "covariates" / "climate_monthly_far_north_2007_2026.csv"
out.round(4).to_csv(dst, index=False)
print(out[(out.year >= 2018) & (out.year <= 2019)].round(2).to_string())
print("written", dst, len(out), "months; ERA5 points inside polygon:", int(inside.sum()))
