"""Central configuration (paths, seeds, constants)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data and code" / "5ans.xls"
# 2018-2025 extract (DHIS2, 9 Nov 2026); 2018-2023 identical to RAW_DATA; 2024-2025 = early + late neonatal deaths
RAW_DATA_EXT = ROOT / "data and code" / "Deces_neonatals_hebdo_districts_2018-2025.xlsx"
STUDY_END = "2023-12-31"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

SEED = 42
TEST_FRACTION = 0.20          # chronological hold-out
N_CV_SPLITS = 5               # forward-chaining CV folds (TimeSeriesSplit)
MAX_HORIZON = 13              # weeks ahead evaluated (1 quarter)
MAIN_HORIZONS = (1, 2, 3, 4)  # horizons reported in the main text
ALERT_QUANTILE = 0.90         # alert threshold = P90 of TRAINING observations
SEASON = 52                   # weeks per seasonal cycle (approx.)
N_BOOT = 2000                 # block-bootstrap replicates for metric CIs
BOOT_BLOCK = 4                # block length (weeks)
N_SIM = 1000                  # Monte Carlo paths for prospective forecasts
FORECAST_WEEKS = 104          # prospective horizon in main text (2024-2025)
LONG_FORECAST_WEEKS = 260     # supplementary horizon (2024-2028)
