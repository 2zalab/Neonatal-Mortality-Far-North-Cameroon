# Forecasting weekly reported neonatal deaths from routine HMIS data — Far North Cameroon

Code, data and manuscript files for *“Machine learning forecasting of weekly reported neonatal deaths from
routine HMIS data in Far North Cameroon: a temporally validated comparison of XGBoost, LightGBM and
conventional time-series benchmarks”* (PLOS Global Public Health, PGPH-D-26-02192, Revision 1).

Authors: Isaac Touza (ORCID 0009-0003-6288-9458, corresponding), Faraï Lossou Raihana (0009-0000-2599-9584),
Guidedi Kaladzavi (0000-0002-8414-214X).

## Reproduce everything

```bash
pip install -r requirements.txt
```

```bash
python run_pipeline.py        # ~4 min; writes results/tables, results/figures, results/summary.json
```

```bash
python -m pytest -q tests     # leakage guards
```

```bash
python tools/build_revision.py && python tools/build_letters.py && python tools/build_supporting.py
```

## Repository layout

| Path | Content |
|---|---|
| `data and code/5ans.xls` | Raw DHIS-Minsante-CM extract: weekly reported neonatal deaths, 32 districts, 2018-W01 to 2023-W52 |
| `data and code/xgboost.ipynb` | Original (first-submission) notebook, kept unchanged for transparency |
| `nnm_forecast/` | Python package: data quality, past-only features, models, evaluation, plots, pipeline |
| `run_pipeline.py` | One-command reproduction of all results |
| `notebooks/analysis_revision1.ipynb` | Executed walk-through of the revised analysis |
| `tests/` | Unit tests verifying that no predictor of week *t* uses *y<sub>t</sub>* or later values |
| `results/` | Generated tables (CSV), figures (PNG/TIFF) and `summary.json` |
| `tools/` | Tracked-changes engine and scripts that build the revised manuscript and letters |
| `paper/revision1/` | `Paper_Revision1_marked.docx` (track changes), `Paper_Revision1.docx` (clean), response letter, cover letter, figures Fig1–Fig10 (TIFF) and Supporting Information (S1 Data 2018–2025, S1–S18 Tables, S1–S2 Figs, TRIPOD+AI checklist) |

## What changed in Revision 1 (summary)

* **Leakage fixed.** The original 4/8-week rolling means included the predicted week
  (`y.rolling(4).mean()` without shift), so `y_t = 4·RM4_t − y_{t−1} − y_{t−2} − y_{t−3}` exactly. All
  predictors are now computed from weeks `t−1 … t−k`; re-running the original definition reproduces the
  previously reported R² ≈ 0.79 (S7 Table).
* **Temporal validation.** Chronological 80/20 split (test: 2022-10-31 → 2023-12-25, 61 weeks);
  hyperparameters tuned with `TimeSeriesSplit` (forward-chaining) instead of K-fold.
* **Benchmarks.** Naive, seasonal naive, 8-week moving average, exponential smoothing, ARIMA (AICc) and
  negative binomial regression.
* **Multi-horizon recursive forecasts** (1–13 weeks, no intermediate observations), block-bootstrap CIs,
  Diebold–Mariano tests, split-conformal prediction intervals with coverage, quantitative alert evaluation,
  Monte Carlo prospective simulations, sensitivity analyses and data-completeness assessment.

**Main result:** with leakage-free features, neither XGBoost nor LightGBM outperforms simple statistical
benchmarks, and no model anticipates the weeks above the 90th-percentile alert threshold.

## Data

`results/tables/S1_Data_weekly_neonatal_deaths_by_district.csv` (also `paper/revision1/Supporting_Information/S1_Data.csv`)
contains aggregated, non-identifiable weekly counts by district. Source: DHIS-Minsante-CM, Cameroon Ministry of
Public Health; access facilitated by the Regional Health Delegation of Maroua.

To validate against 2024–2025 observations, replace the extract with one covering those years and adapt the
date filter in `nnm_forecast/data.py::load_raw`.

## Covariates (exploratory, `python -m nnm_forecast.covariate_analysis`)

* `data and code/covariates/malaria_cases_monthly_by_district_2018_2024.xls` — monthly malaria cases (DHIS2, MAPE16_H_13).
* `data and code/covariates/climate_monthly_far_north_2007_2026.csv` — Far North means of CHIRPS v3 rainfall and
  ERA5-Land temperature, humidity, soil water, radiation, derived with `tools/extract_climate.py` from the raw files of
  github.com/2zalab/Game-Theoretic-Machine-Learning (`data/raw/climate`, 3.1 GB, not copied) over the GADM 4.1
  Extrême-Nord polygon.
* Covariates enter as values of month(t) − 2 (available at the forecast origin for horizons ≤ 4 weeks); month(t) − 1
  is an optimistic sensitivity analysis. Results: `results/tables/S9_Table_covariates_malaria_climate.csv`.

## District-level analyses and Figure 1

```bash
python -m nnm_forecast.district   # S10–S13 Tables, Fig 9: concentration, hierarchical forecasts, monitoring, Maroua 2 sensitivity
```

```bash
python -m nnm_forecast.maps       # Fig 1 from OCHA COD-AB (CC BY-IGO 3.0) and Natural Earth boundaries
```

Boundary files are in `data and code/covariates/boundaries/`. Health-district polygons are not openly available; a
DHIS2 GeoJSON export of the organisation units would allow drawing them.

## External temporal validation 2024–2025

```bash
python -m nnm_forecast.external_validation   # S14–S17 Tables, Fig 10 (models trained on 2018–2023, then frozen)
```

Data: `data and code/Deces_neonatals_hebdo_districts_2018-2025.xlsx` (DHIS2 extract of 9 Nov 2026; 2018–2023 identical to
`5ans.xls`; from 2024, early + late neonatal deaths are summed).

## Sensitivity analysis: annual re-training (2018–2024 → 2025)

```bash
python -m nnm_forecast.retrain_2024   # S19 Table: re-trained and re-tuned on 2018–2024, evaluated on 2025
```
