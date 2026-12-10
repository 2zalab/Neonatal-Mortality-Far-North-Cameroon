"""Assemble Supporting Information files, PLOS figure files and the TRIPOD+AI checklist."""
import shutil
import zipfile
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
FG = ROOT / "results" / "figures"
OUT = ROOT / "paper" / "revision1"
SI = OUT / "Supporting_Information"
FIGS = OUT / "Figures"
for d in (SI, FIGS):
    d.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(ROOT))
from nnm_forecast import data as _D
_raw = _D.load_extended()
_s1 = _raw.copy()
_s1.insert(0, "region_total", _D.regional_series(_raw))
_s1.insert(0, "period", ["development" if d.year <= 2023 else "external_validation" for d in _s1.index])
_s1.to_csv(SI / "S1_Data.csv")
book = {
    "S1_Table": [("by_year", "S1_Table_completeness_by_year.csv"), ("by_district", "S1_Table_completeness_by_district.csv")],
    "S2_Table": [("cv_folds", "S2_Table_cv_folds.csv")],
    "S3_Table": [("performance_by_horizon", "S3_Table_performance_by_horizon_all_models.csv")],
    "S4_Table": [("diebold_mariano", "S4_Table_diebold_mariano.csv")],
    "S5_Table": [("interval_coverage", "S5_Table_interval_coverage.csv")],
    "S6_Table": [("feature_importance", "S6_Table_feature_importance.csv")],
    "S7_Table": [("sensitivity", "S7_Table_sensitivity_analyses.csv")],
    "S9_Table": [("covariates", "S9_Table_covariates_malaria_climate.csv")],
    "S10_Table": [("districts", "S10_Table_district_descriptive.csv")],
    "S11_Table": [("hierarchical", "S11_Table_hierarchical_forecasts.csv")],
    "S12_Table": [("monitoring", "S12_Table_district_monitoring_signals.csv")],
    "S13_Table": [("excluding_Maroua2", "S13_Table_sensitivity_excluding_Maroua2.csv")],
    "S14_Table": [("external_validation", "S14_Table_external_validation_2024_2025.csv")],
    "S15_Table": [("interval_coverage", "S15_Table_external_interval_coverage.csv")],
    "S16_Table": [("simulation_vs_observed", "S16_Table_simulation_vs_observed_2024_2025.csv")],
    "S17_Table": [("district_monitoring", "S17_Table_district_monitoring_2024_2025.csv")],
    "S18_Table": [("alert_evaluation", "Table5_alert_performance.csv")],
    "S19_Table": [("retraining_2024_eval_2025", "S19_Table_retraining_2018_2024_validation_2025.csv")],
    "S8_Table": [("XGBoost", "S8_Table_forecast_2024_2028_XGBoost.csv"), ("LightGBM", "S8_Table_forecast_2024_2028_LightGBM.csv")],
}
for name, sheets in book.items():
    with pd.ExcelWriter(SI / f"{name}.xlsx") as xw:
        for sh, f in sheets:
            pd.read_csv(T / f).to_excel(xw, sheet_name=sh, index=False)
def tif(src, dst):
    """PLOS: RGB TIFF, 300 dpi, LZW."""
    Image.open(src).convert("RGB").save(dst, dpi=(300, 300), compression="tiff_lzw")


tif(FG / "S1_Fig_permutation_importance.tif", SI / "S1_Fig.tif")
tif(FG / "S2_Fig_prospective_forecasts_2024_2028.tif", SI / "S2_Fig.tif")

# figures
tif(FG / "Fig1_study_area.tif", FIGS / "Fig1.tif")
for k, n in {2: "Fig2_pipeline", 3: "Fig3_time_series_completeness", 4: "Fig4_distribution", 5: "Fig5_residuals",
             6: "Fig6_test_period_forecasts", 7: "Fig7_performance_by_horizon", 8: "Fig8_prospective_forecasts", 9: "Fig9_district_analysis", 10: "Fig10_external_validation"}.items():
    tif(FG / f"{n}.tif", FIGS / f"Fig{k}.tif")

# TRIPOD+AI checklist (items paraphrased; see Collins et al., BMJ 2024;385:e078378)
items = [
    ("1", "Title", "Identify the study as developing/evaluating a prediction (forecasting) model, the target population and outcome", "Title"),
    ("2", "Abstract", "Structured summary (see TRIPOD+AI for Abstracts)", "Abstract"),
    ("3a", "Introduction – background", "Healthcare context and rationale for the model", "Section 1, paragraphs 1–7"),
    ("3b", "Introduction – background", "Target population and intended use; existing models", "Sections 1–2, Table 1"),
    ("3c", "Introduction – background", "Known health inequalities", "Section 1 (regional disparities); Section 5.4"),
    ("4", "Objectives", "Study objectives, development and/or evaluation", "Section 1, last paragraph"),
    ("5a", "Methods – data", "Sources of data and rationale", "Section 3.2"),
    ("5b", "Methods – data", "Dates of data collection, start/end of accrual, follow-up", "Sections 3.2, 3.4, 3.6, 3.12"),
    ("6a", "Methods – setting", "Setting (study area, health system)", "Section 3.1"),
    ("6b", "Methods – participants", "Eligibility criteria (all 32 districts, all weeks 2018–2023)", "Section 3.2"),
    ("6c", "Methods – participants", "Treatments received (not applicable: aggregated surveillance counts)", "–"),
    ("7", "Data preparation", "Data pre-processing and quality checking", "Sections 3.3–3.4, 4.1; S1 Table"),
    ("8a", "Outcome", "Outcome definition and time horizon", "Sections 3.2, 3.10"),
    ("8b", "Outcome", "Outcome assessment consistency (reporting changes, 2024 data-element change)", "Sections 3.3, 3.4, 4.1, 4.8"),
    ("8c", "Outcome", "Blinding (not applicable)", "–"),
    ("9a", "Predictors", "Choice of predictors", "Section 3.5, Table 2"),
    ("9b", "Predictors", "Definition and timing of predictors (strictly past-only)", "Section 3.5, Table 2"),
    ("9c", "Predictors", "Blinding (not applicable)", "–"),
    ("10", "Sample size", "Justification of sample size", "Sections 3.6, 5.4"),
    ("11", "Missing data", "Handling of missing data", "Sections 3.3–3.4; sensitivity analyses S7 Table"),
    ("12a", "Analytical methods", "Use of data (development, test, external validation)", "Sections 3.6, 3.12; Fig 2"),
    ("12b", "Analytical methods", "Predictor handling", "Sections 3.5–3.6"),
    ("12c", "Analytical methods", "Model type, rationale, building steps, hyperparameter tuning", "Sections 3.7–3.9"),
    ("12d", "Analytical methods", "Heterogeneity across clusters (districts)", "Sections 3.11, 4.8, 5.4"),
    ("12e", "Analytical methods", "Performance measures and uncertainty", "Section 3.10"),
    ("12f", "Analytical methods", "Model updating / recalibration", "Section 3.10 (expanding-window retraining), S7 Table"),
    ("12g", "Analytical methods", "How predictions were calculated (recursive forecasts)", "Section 3.10"),
    ("13", "Class imbalance", "Methods for imbalance (rare alert weeks)", "Sections 3.10, 4.6, 4.9; S18 Table"),
    ("14", "Fairness", "Approaches to address model fairness (not applicable at regional level)", "Section 5.4"),
    ("15", "Model output", "Output (counts, intervals, alerts)", "Sections 3.10, 4.6"),
    ("16", "Training vs evaluation", "Differences between development and evaluation data", "Table 3; Sections 4.2, 4.4, 4.9"),
    ("17", "Ethical approval", "Ethics statement", "Declarations"),
    ("18a", "Open science – funding", "Funding", "Declarations"),
    ("18b", "Open science – conflicts", "Conflicts of interest", "Declarations"),
    ("18c", "Open science – protocol", "Protocol (none registered)", "–"),
    ("18d", "Open science – registration", "Registration (not applicable)", "–"),
    ("18e", "Open science – data sharing", "Data availability", "Data Availability; S1 Data"),
    ("18f", "Open science – code sharing", "Code availability", "Data Availability (public repository)"),
    ("19", "Patient and public involvement", "Not applicable (aggregated administrative data)", "–"),
    ("20a", "Results – participants", "Flow of data, number of observations", "Sections 3.6, 3.12, 4.1–4.2, 4.9; Table 3"),
    ("20b", "Results – participants", "Characteristics, completeness", "Section 4.1; Table 3; S1 Table"),
    ("20c", "Results – participants", "Comparison of development and evaluation data", "Table 3"),
    ("21", "Model development", "Number of observations and events in each analysis", "Tables 3–7"),
    ("22", "Model specification", "Full model details / code", "Section 3.9; public repository"),
    ("23a", "Model performance", "Performance estimates with CIs", "Tables 4, 6, 7; S3–S5, S14–S15 Tables"),
    ("23b", "Model performance", "Performance in key subgroups (horizons, thresholds, districts)", "Tables 5–7; Fig 7; S11, S18 Tables"),
    ("24", "Model updating", "Results of updating", "S7 Table"),
    ("25", "Interpretation", "Overall interpretation", "Section 5.1"),
    ("26", "Limitations", "Limitations", "Section 5.4"),
    ("27a", "Usability", "Handling of poor-quality input data in practice", "Sections 5.3–5.5"),
    ("27b", "Usability", "User interaction and expertise required", "Section 5.3"),
    ("27c", "Implications", "Future research, generalisability", "Sections 5.5, Conclusion"),
]
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
doc.add_heading("S1 Checklist. TRIPOD+AI checklist", level=1)
doc.add_paragraph("Items paraphrased from the TRIPOD+AI statement (Collins et al., BMJ 2024;385:e078378). The study "
                  "evaluates time-series forecasting models of aggregated counts; items designed for individual "
                  "patients are marked as not applicable. Locations refer to the revised manuscript.")
t = doc.add_table(rows=1, cols=4); t.style = "Table Grid"
for c, h in zip(t.rows[0].cells, ["Item", "Section", "Checklist item (paraphrased)", "Location in manuscript"]):
    c.text = h; c.paragraphs[0].runs[0].bold = True
for it in items:
    row = t.add_row().cells
    for c, v in zip(row, it):
        c.text = v
for row in t.rows:
    for c, wd in zip(row.cells, (1.2, 3.5, 7.5, 5.0)):
        c.width = Cm(wd)
doc.save(SI / "S1_Checklist_TRIPOD_AI.docx")
print("supporting files written")
