# Forecasting weekly reported neonatal deaths from routine HMIS data — Far North Cameroon

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25584942.svg)](https://doi.org/10.5281/zenodo.25584942)

Data and complete code for the article *“Machine learning forecasting of weekly reported neonatal deaths from
routine HMIS data in Far North Cameroon: a temporally validated comparison of XGBoost, LightGBM and conventional
time-series benchmarks”* (PLOS Global Public Health, manuscript PGPH-D-26-02192).

Authors: Isaac Touza (ORCID 0009-0003-6288-9458, corresponding author, isaac_touza@outlook.fr),
Faraï Lossou Raihana (0009-0000-2599-9584), Guidedi Kaladzavi (0000-0002-8414-214X) — University of Maroua, Cameroon.

All author-generated code is released under the MIT licence (see `LICENSE`). A versioned, citable archive of this
repository is deposited on Zenodo: https://doi.org/10.5281/zenodo.25584942.

## Requirements

Python ≥ 3.10.

```bash
pip install -r requirements.txt
```

## Reproduce all results

```bash
python run_pipeline.py --all
```

This runs, in order: the main analysis (2018–2023), the covariate sensitivity analysis, the district-level analyses,
the external temporal validation on 2024–2025, the annual re-training sensitivity analysis, and Figures 1–2
(about 15–20 minutes on a laptop). Every table, figure and number of the article is written to `results/`
(`tables/` as CSV, `figures/` as PNG and 300-dpi TIFF, and JSON summaries). The analyses are deterministic
(random seed 42).

`python run_pipeline.py` alone runs only the main analysis (about 4 minutes).

```bash
python -m pytest -q tests     # guards against target leakage (no predictor of week t uses y_t or later values)
```

| Step | Command | Outputs in the article |
|---|---|---|
| Main analysis | `python run_pipeline.py` | Tables 3–5, Figs 3–8, S1–S8 and S18 Tables, S1–S2 Figs |
| Covariates (malaria, climate) | `python -m nnm_forecast.covariate_analysis` | S9 Table |
| District-level analyses | `python -m nnm_forecast.district` | Table 6, Fig 9, S10–S13 Tables |
| External validation 2024–2025 | `python -m nnm_forecast.external_validation` | Table 7, Fig 10, S14–S17 Tables |
| Annual re-training (2018–2024 → 2025) | `python -m nnm_forecast.retrain_2024` | S19 Table |
| Study-area map | `python -m nnm_forecast.maps` | Fig 1 |
| Pipeline diagram | `python -m nnm_forecast.fig_pipeline` | Fig 2 |

## Repository layout

| Path | Content |
|---|---|
| `data and code/5ans.xls` | DHIS-Minsante-CM extract used for development: weekly reported neonatal deaths, 32 districts, 2018–2023 |
| `data and code/Deces_neonatals_hebdo_districts_2018-2025.xlsx` | Extract of 9 November 2026, 2018–2025 (2018–2023 identical to `5ans.xls`; from 2024, early + late neonatal deaths summed); 2024–2025 used only for external validation |
| `data and code/covariates/` | Monthly malaria cases (DHIS2), regional climate series (CHIRPS v3, ERA5-Land) and boundary files |
| `data and code/xgboost.ipynb` | Notebook of the first submission, kept unchanged for transparency (its rolling means included the predicted week) |
| `nnm_forecast/` | Python package: data loading and quality checks, past-only features, models and benchmarks, evaluation, plots, all analyses |
| `run_pipeline.py` | Entry point reproducing all results |
| `tests/` | Unit tests for leakage-free features and forecasts |
| `notebooks/analysis_revision1.ipynb` | Executed walk-through of the main analysis |
| `results/` | Generated tables, figures and summaries, as reported in the article |
| `tools/extract_climate.py` | Derives the regional climate series from raw CHIRPS v3 / ERA5-Land files (needs `rasterio`, `xarray`; raw files not included) |

## Data

* **Outcome data** — aggregated, non-identifiable weekly counts of reported neonatal deaths by health district,
  Far North Region of Cameroon, 2018–2025. Source: DHIS-Minsante-CM (https://dhis-minsante-cm.org), Cameroon
  Ministry of Public Health; access facilitated by the Regional Health Delegation of Maroua. The same data are
  provided with the article as S1 Data.
* **Covariates** — monthly malaria cases (DHIS-Minsante-CM, data element MAPE16_H_13); CHIRPS v3 rainfall
  (Funk et al., 2015) and ERA5-Land (Muñoz-Sabater et al., 2021) averaged over the GADM 4.1 Extrême-Nord polygon.
* **Boundaries** — OCHA Common Operational Datasets (INC/OCHA, CC BY-IGO 3.0), GADM 4.1 and Natural Earth.

## Citation

Please cite the article and this repository (see `CITATION.cff`).
