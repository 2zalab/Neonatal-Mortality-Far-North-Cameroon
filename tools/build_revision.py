"""Build Paper_Revision1_marked.docx (tracked changes) and Paper_Revision1.docx
(clean) from the original manuscript, the reviewers' requests and the
re-analysis results in results/summary.json.

    python tools/build_revision.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from lxml import etree
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from redline import Doc, accept_all, q  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT / "paper" / "manuscrit.docx"
OUT = ROOT / "paper" / "revision1"
WORK = Path("/tmp/claude-0/work/build")
FIG = ROOT / "results" / "figures"
S = json.load(open(ROOT / "results" / "summary.json"))

# ------------------------------------------------------------------ numbers
P = {(r["model"], r["h"]): r for r in S["performance"]}
AL = {(r["model"], r["rule"], r["h"]): r for r in S["alerts"]}
CV = {(r["model"], r["h"], r["level"]): r for r in S["coverage"]}
SE = S["sensitivity"]
D = S["descriptives"]
SP = S["split"]
thr = S["threshold_train_p90"]
thr75 = S["threshold_train_p75"]
cy = {r["year"]: r for r in S["completeness_by_year"]}
ann = {r["week_start"]: r for r in S["annual"]}
XG, LG = "XGBoost (tuned)", "LightGBM (tuned)"
import pandas as _pd
_c = _pd.read_csv(ROOT / "results" / "tables" / "S9_Table_covariates_malaria_climate.csv")
CO = {(r.model, r.h): r for r in _c.itertuples()}
cov_models = [k for k in _c.model.unique() if "+" in k]
cov_best1 = min(cov_models, key=lambda k: CO[(k, 1)].MAE)
cov_ml = [k for k in cov_models if k.startswith(("XGBoost", "LightGBM"))]
cov_tp = int(_c[_c.model.isin(cov_models) & _c.h.isin([1, 2, 3, 4])].alert_TP.max())
DS = json.load(open(ROOT / "results" / "district_summary.json"))
DD, DH, DM_ = DS["descriptive"], DS["hierarchical"], DS["monitoring"]
_h = _pd.read_csv(ROOT / "results" / "tables" / "S11_Table_hierarchical_forecasts.csv")
HI = {(r.level, r.method, r.h): r for r in _h.itertuples()}
BU = "Region (bottom-up sum)"
GL = "Global LightGBM (Poisson)"
_s13 = {(r["model"], r["h"]): r for r in DS["sensitivity_excluding_maroua2"]}
EV = json.load(open(ROOT / "results" / "external_validation_summary.json"))
PE = {(r["model"], r["h"]): r for r in EV["performance"]}
CE = {(r["model"], r["h"], r["level"]): r for r in EV["coverage"]}
SE7 = {(r["model"], r["year"]): r for r in EV["simulations"]}
EVM = ["ETS", "ARIMA", "Moving average (8 wk)", "Negative binomial GLM", "XGBoost (tuned)", "LightGBM (tuned)",
       "Bottom-up global LightGBM"]
ev_mae1 = [PE[(k, 1)]["MAE"] for k in EVM]
ev_r2max = max(PE[(k, h)]["R2"] for k in EVM for h in (1, 2, 3, 4))
RT = json.load(open(ROOT / "results" / "retrain_2024_summary.json"))
RR = {(r["analysis"], r["model"], r["h"]): r for r in RT["results"]}
RF, RN = "Region: frozen 2018–2023 models", "Region: re-trained on 2018–2024"
WF, WN = "Region excluding Maroua 2: frozen 2018–2023 models", "Region excluding Maroua 2: re-trained on 2018–2024"
ev_ml_tp = max(PE[(k, h)]["alert_TP"] for k in ("XGBoost (tuned)", "LightGBM (tuned)", "Bottom-up global LightGBM") for h in (1, 2, 3, 4))
FX, FL = S["forecast"][XG]["summary_2024_2025"], S["forecast"][LG]["summary_2024_2025"]
TX, TL = S["timing"][XG], S["timing"][LG]


def f2(x):
    return f"{x:.2f}".replace("-", "−")


def m(model, h, k):
    return P[(model, h)][k]


def ci(model, h, k="MAE"):
    r = P[(model, h)]
    return f"{f2(r[k])} (95% CI {f2(r[k + '_lo'])}–{f2(r[k + '_hi'])})"


def sens(analysis, model, h):
    return [r for r in SE if r["analysis"] == analysis and r["model"] == model and r["h"] == h][0]


def dates(s):
    import datetime as dt
    d = dt.date.fromisoformat(s)
    return f"{d.day} {d.strftime('%B')} {d.year}"


TEST0, TEST1 = dates(SP["test_period"][0]), dates(SP["test_period"][1])
TR0, TR1 = dates(SP["train_period"][0]), dates(SP["train_period"][1])
leak_x = sens("Leaky feature definition (rolling means include week t)", "XGBoost (leaky features)", 1)
leak_l = sens("Leaky feature definition (rolling means include week t)", "LightGBM (leaky features)", 1)
MA = "Moving average (8 wk)"
ALR = "point forecast >= threshold"
ALU = "upper 80% PI >= threshold"
AL75 = "point forecast >= P75 (tier-1 alert)"
order = ["Naive", "Seasonal naive", MA, "ETS", "ARIMA", "Negative binomial GLM",
         "XGBoost (default)", XG, "LightGBM (default)", LG]

# ------------------------------------------------------------- unpack docx
if WORK.exists():
    shutil.rmtree(WORK)
(WORK / "x").mkdir(parents=True)
with zipfile.ZipFile(ORIG) as z:
    z.extractall(WORK / "x")
SK = Path("/root/.claude/skills/synced/d777c437-dc30-48f6-a157-1c42b5af6586_33dbbaa5-dd85-4b23-ba2b-1e15d5f36349/docx/scripts")
subprocess.run([sys.executable, str(SK / "merge_runs.py"), str(WORK / "x")], check=True, capture_output=True)
DOCXML = WORK / "x" / "word" / "document.xml"
d = Doc(str(DOCXML))
B = list(d.body)  # original element order (indices refer to the listing in the build notes)

# ------------------------------------------------------------- media / rels
rels_path = WORK / "x" / "word" / "_rels" / "document.xml.rels"
rels = etree.parse(str(rels_path))
RNS = "http://schemas.openxmlformats.org/package/2006/relationships"
_rid = [200]
_docpr = [500]


def add_image(png, width_in=6.5):
    _rid[0] += 1
    rid = f"rId{_rid[0]}"
    name = f"rev1_{png.stem}.png"
    shutil.copy(png, WORK / "x" / "word" / "media" / name)
    el = etree.SubElement(rels.getroot(), "{%s}Relationship" % RNS)
    el.set("Id", rid)
    el.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
    el.set("Target", f"media/{name}")
    w, h = Image.open(png).size
    cx = int(width_in * 914400)
    _docpr[0] += 1
    return rid, cx, int(cx * h / w), _docpr[0]


def heading(ref, text, template=None):
    p = d.new_para(template if template is not None else B[77], f"<b>{text}</b>")
    return d.insert_after(ref, p)


def body(ref, text, template=None):
    p = d.new_para(template if template is not None else B[79], text)
    return d.insert_after(ref, p)


def caption(ref, label, text):
    p = d.new_para(B[105], f"<b>{label}</b> {text}")
    return d.insert_after(ref, p)


def bullet(ref, text):
    p = d.new_para(B[158], text)
    return d.insert_after(ref, p)


# ======================================================================
# TITLE PAGE
# ======================================================================
d.replace(B[0], "<b>Machine learning forecasting of weekly reported neonatal deaths from routine "
          "HMIS data in Far North Cameroon: a temporally validated comparison of XGBoost, "
          "LightGBM and conventional time-series benchmarks</b>")
d.edit(B[1], "Isaac Touza<sup>1,2*</sup>, Faraï Lossou Raihana<sup>1,2</sup>, Guidedi Kaladzavi<sup>2,3</sup>")
d.edit(B[5], "* Corresponding author: isaac_touza@outlook.fr (IT)")
r = body(B[5], "<b>ORCID iDs:</b> Isaac Touza 0009-0003-6288-9458; Faraï Lossou Raihana "
         "0009-0000-2599-9584; Guidedi Kaladzavi 0000-0002-8414-214X", template=B[5])
r = body(r, "<b>E-mail addresses:</b> isaac_touza@outlook.fr (IT); farailossouraihana@gmail.com (FLR); "
         "kaladzavi@ymail.com (GK)", template=B[5])

# ======================================================================
# ABSTRACT
# ======================================================================
abstract = (
    "In many sub-Saharan African health systems, the only timely information on neonatal deaths is the weekly "
    "count reported through the routine health management information system (HMIS); whether such counts can be "
    "forecast is rarely tested. We extracted weekly reported neonatal deaths for the 32 health districts of the Far "
    "North Region of Cameroon from DHIS-Minsante-CM (DHIS2) and assessed reporting completeness. Using 2018–2023 "
    f"({S['n_weeks']} weeks), XGBoost and LightGBM with eight strictly past-only predictors were tuned by "
    "forward-chaining cross-validation and compared with six conventional benchmarks (naive, seasonal naive, 8-week "
    "moving average, exponential smoothing, ARIMA, negative binomial regression) on a held-out period "
    f"({SP['n_test']} weeks) at horizons of 1–13 weeks; district series were also analysed. Frozen models were then "
    f"validated externally on 2024–2025 ({EV['n_validation_weeks']} weeks). The share of district-weeks with a value "
    f"entered rose from {cy[2018]['pct_cells_with_value']:.0f}% in 2018 to {cy[2022]['pct_cells_with_value']:.0f}% in "
    f"2022. On the held-out period, one-week-ahead mean absolute errors were {f2(m(LG,1,'MAE'))} (LightGBM) and "
    f"{f2(m(XG,1,'MAE'))} (XGBoost) deaths/week versus {f2(m(MA,1,'MAE'))} for the moving average; gradient boosting "
    "did not outperform simple benchmarks at any horizon, including with malaria and climate covariates. In "
    f"2024–2025, models performed similarly (one-week mean absolute errors {min(ev_mae1):.1f}–{max(ev_mae1):.1f}; "
    f"R² ≤ {ev_r2max:.2f}) and no machine-learning model anticipated any of the {EV['n_alert_weeks']} weeks with ≥13 "
    "deaths. Rolling means that included the predicted week inflated test R² to about 0.80. Four districts accounted "
    "for 63% of reported deaths, and the largest reported almost none from May 2023 to December 2024. With "
    "aggregated weekly counts alone, gradient boosting added no predictive value over simple baselines. Routine HMIS "
    "counts remain valuable for monitoring against transparent baselines; better completeness, live-birth "
    "denominators and contextual covariates are prerequisites for useful forecasting."
)
d.replace(B[6], abstract)
B[6].addprevious(d.new_para(B[178], "<b>Abstract</b>"))
d.edit(B[8], "Keywords: neonatal mortality; reported neonatal deaths; forecasting; machine learning; "
       "XGBoost; LightGBM; time series; temporal validation; HMIS; DHIS2; surveillance; Cameroon; "
       "sub-Saharan Africa.")

# ======================================================================
# INTRODUCTION
# ======================================================================
d.edit(B[12], "Neonatal mortality, defined as the death of a live-born infant within the first 28 days of "
       "life, remains one of the most critical indicators of maternal and child health and one of the most "
       "intractable challenges in global public health. According to the most recent estimates from "
       "UNICEF [1], the global neonatal mortality rate stood at 17.2 deaths per 1,000 live births in 2024, "
       "corresponding to approximately 2.3 million deaths annually, roughly 6,200 deaths every single "
       "day, most of them preventable. While this represents a 53% decline from the 1990 level, the "
       "average annual rate of reduction (2.2%) has been insufficient to meet the Sustainable Development "
       "Goal (SDG) 3.2 target of ≤ 12 neonatal deaths per 1,000 live births by 2030 for a substantial "
       "proportion of countries. The WHO Regional Office for Africa [2] warns that sub-Saharan Africa, with "
       "a projected neonatal mortality rate nearly twice the SDG target by 2030, remains the most critical "
       "region of concern, currently accounting for 46% of global neonatal deaths while generating only "
       "30% of global live births.")
d.edit(B[14], " \tIn Cameroon, the World Bank [4] estimated the national neonatal mortality rate at 27 per "
       "1,000 live births in 2018, masking severe sub-national disparities. The Far North region, a "
       "semi-arid zone bordering Nigeria and Chad and characterised by a "
       "Sahelo-Sudanian climate, high poverty rates, low skilled-birth-attendance coverage, and security "
       "challenges near the Lake Chad basin, recorded a rate of 28 per 1,000 live births in the same year. "
       "Since the progressive roll-out of the DHIS-Minsante-CM platform, built on DHIS2 and supported by a "
       "national digital health strategy [20], health facilities of the region's 32 health districts report "
       "neonatal deaths every week. These routinely collected counts are reviewed retrospectively, but "
       "they have not been examined as a basis for forward-looking surveillance.")
d.replace(B[15], "Conventional statistical approaches to neonatal mortality, such as logistic regression, Cox "
          "proportional hazards models [22], clinical risk scores (APGAR [21], CRIB, SNAP-II) and indirect "
          "demographic estimation methods, are mostly applied to individual-level records with patient "
          "covariates. These models are not restricted to linear relationships, since they can include "
          "non-linear terms, transformations and interactions, and they are routinely used for prediction "
          "[23]. The relevant distinction for the present study is therefore not linear versus non-linear "
          "modelling but the unit of analysis: in the Far North, the information that is available every week "
          "is an aggregated count of reported deaths, not individual records with covariates. For such "
          "aggregated count series, the natural comparators are classical time-series methods, including "
          "naive and seasonal naive forecasts, exponential smoothing, ARIMA and count regression models [25].")
d.replace(B[16], "Machine learning (ML) methods, in particular gradient boosting, have been widely applied to "
          "individual-level neonatal mortality prediction, including XGBoost and LightGBM models developed "
          "in Brazil, Ethiopia, Kenya, Rwanda and Zambia [9,11,12,14–16]; these studies are reviewed in "
          "Section 2. Their aim is to classify which newborns are at high risk of death, and they require "
          "clinical, survey or registry data that are rarely available in routine aggregated reporting.")
d.replace(B[17], "Population-level forecasting addresses a different and complementary public health need. "
          "District and regional health managers must plan the staffing of maternity and neonatal units, "
          "the supply of essential newborn commodities and supervision visits, yet they typically react to "
          "monthly or quarterly reviews of past data. Maternal and perinatal death surveillance and response "
          "(MPDSR) [30] relies on the review of individual deaths, which is essential for understanding "
          "avoidable causes but is retrospective by design. A transparent forecast of the expected number of "
          "reported neonatal deaths in the coming weeks, with its uncertainty, could (i) provide an expected "
          "baseline against which unusually high weeks can be flagged, as in prospective outbreak detection "
          "systems [31]; (ii) support the anticipatory allocation of staff and commodities; and (iii) reveal "
          "reporting anomalies that warrant data verification. In settings where individual-level clinical "
          "information is unavailable, the relevant question therefore shifts from \"will this newborn die?\" "
          "to \"how many deaths should the region expect in the coming weeks, and is the current week "
          "unusual?\". Whether routine aggregated HMIS counts, whose completeness may be uneven [32], contain "
          "enough signal to answer this question better than simple methods is unknown; this is the "
          "surveillance gap addressed by the present study.")
d.replace(B[18], "Time-series ML has shown promise for population-level forecasting in African settings, for "
          "example XGBoost-based hierarchical forecasting of COVID-19 cases [17], and AI-based early warning "
          "systems are increasingly discussed for public health surveillance [19]. However, large forecasting "
          "comparisons have shown that ML methods do not systematically outperform simple statistical "
          "benchmarks, particularly for short, noisy series [33], and that performance estimates are easily "
          "inflated when validation does not respect temporal order or when predictors inadvertently contain "
          "information about the outcome (data leakage) [34,35]. Rigorous temporal validation against simple "
          "benchmarks is therefore a prerequisite before forecasts can be considered for surveillance.")
d.replace(B[19], "The objective of this study was to evaluate whether gradient boosting models (XGBoost and "
          "LightGBM) trained on routinely reported weekly neonatal death counts can forecast the regional "
          "count 1–13 weeks ahead more accurately than conventional time-series benchmarks in the Far North "
          "Region of Cameroon, using six years (2018–2023) of DHIS-Minsante-CM data for development and 2024–2025 "
          "for an external temporal validation. Secondary objectives "
          "were (1) to describe the completeness and quality of the underlying HMIS data, including at district "
          "level, (2) to quantify forecast uncertainty, and (3) to evaluate quantitatively how well a simple statistical alert "
          "threshold, the 90th percentile of past weekly counts, would have been anticipated by the models. "
          "This study is a retrospective methodological evaluation; it does not assess operational deployment "
          "or the impact of forecasts on decision-making, which would require prospective studies.")

# ======================================================================
# RELATED WORK
# ======================================================================
d.edit(B[23], "Neonatal mortality prediction has evolved through three broad methodological generations. The "
       "classical generation (pre-2015) relied primarily on logistic regression, Cox proportional hazards "
       "models [22], and clinical risk scores such as APGAR [21], CRIB, and SNAP-II, tools designed for "
       "individual clinical risk stratification, not population-level forecasting. A systematic review by "
       "del Río et al. [27] summarised the performance of these scores in preterm neonates and the growing "
       "interest in ML methods.")
d.replace(B[26], "The existing literature has rarely addressed the intersection of these developments, namely "
          "ML-based time-series forecasting of population-level neonatal deaths from aggregated HMIS data in "
          "sub-Saharan Africa. Gradient boosting itself is not new in this field: XGBoost and LightGBM have "
          "already been applied to neonatal mortality in Ethiopia, Kenya and Zambia [11,14–16]. The "
          "contribution of the present work lies specifically in the use of aggregated weekly HMIS counts for "
          "population-level forecasting, evaluated with temporal validation against conventional benchmarks. "
          "The data available in most low-resource HMIS environments (weekly district or regional aggregates "
          "extractable from DHIS2) differ fundamentally from the individual-level DHS or birth-registry data "
          "used in existing neonatal ML studies, so the two approaches are complementary rather than "
          "competing. Table 1 summarises the positioning of the present work relative to the most relevant "
          "recent studies.")
tbl1 = B[28]
hdr_cells = tbl1.findall(q("w:tr"))[0].findall(q("w:tc"))
d.edit(hdr_cells[-1].find(q("w:p")), "Main difference from the present study")

# ======================================================================
# METHODS
# ======================================================================
_t34 = d.text(B[34])
d.edit(B[34], _t34.replace("located between 10° and 13° North latitude and 13° and 15° East longitude",
                           "located between approximately 10° and 13° North latitude and 13.4° and 15.7° East longitude")
       .replace("and currently organised into", "and is currently organised into"))
d.replace(B[43], "Data were extracted from DHIS-Minsante-CM (https://dhis-minsante-cm.org), the national health "
          "management information system (HMIS) administered by the Health Information Unit of the Cameroon "
          "Ministry of Public Health. DHIS-Minsante-CM, built on the DHIS2 platform [29], the same framework "
          "evaluated by Nsai et al. [20] in their national digital health landscape assessment, centralises "
          "weekly morbidity and mortality data from health facilities, aggregated at district and regional "
          "levels. Weekly counts of the data element \"neonatal deaths\" (MAPE16_H_26) were extracted for each of "
          "the 32 health districts of the Far North region, from ISO week 1 of 2018 (week starting 1 January "
          "2018) to the week starting 25 December 2023, i.e., six complete calendar years "
          f"({S['n_weeks']} consecutive weeks). Data were obtained in collaboration with the Regional Health "
          "Delegation of Maroua and exported in XLS format. The outcome analysed is the weekly number of "
          "neonatal deaths reported by health facilities, summed across the 32 districts. Because the number "
          "of live births per week was not available in the extract, a neonatal mortality rate could not be "
          "computed; throughout this article we therefore refer to reported neonatal death counts, which "
          "reflect both true mortality and reporting completeness, and which do not capture deaths occurring "
          "at home without contact with a health facility.")
r = heading(B[44], "3.3 Data Quality Assessment")
r = body(r, "Because the models rely entirely on routine data, data quality was assessed before modelling "
         "(S1 Table). We checked (i) the continuity of the weekly series (missing or duplicated weeks); "
         "(ii) for each year and each district, the proportion of district-weeks with a value entered, the "
         "number of explicitly recorded zeros, the number of weeks without any district value and the number "
         "of districts that reported at least once; (iii) implausible values (negative counts, non-integer "
         "values); and (iv) outlying weeks, using a modified z-score (> 3.5) computed against a 13-week "
         "rolling median. In DHIS2, a zero is stored only when it is explicitly entered, so an empty "
         "district-week can represent either no death or a missing report; these two situations cannot be "
         "distinguished in the aggregated extract. Timeliness metadata (dates of data entry) were not "
         "available, so delayed reporting could not be quantified; the extract reflects data as stored at "
         "the time of extraction. Outlying weeks were retained because no evidence of data-entry error was "
         "available, and the influence of the early, low-completeness period was examined in sensitivity "
         "analyses.")
d.edit(B[45], "3.4 Data Preprocessing")
d.replace(B[46], "Model development used the complete 2018–2023 panel; records from early 2024 present in the "
          "initial export were set aside. A second extract (9 November 2026) provided the 2024–2025 weeks used only "
          "for external temporal validation (Section 3.12); its 2018–2023 values were identical to those of the "
          "first extract. From 2024, DHIS-Minsante-CM records neonatal deaths as two data elements, early neonatal "
          "deaths (MAPE16_H_31) and late neonatal deaths (MAPE16_H_26), which were summed (together with one death "
          "still recorded under the former element in 2024). The periodname column, "
          "formatted as \"Week N: YYYY-MM-DD to YYYY-MM-DD\", was parsed to retain the Monday start date of each "
          "ISO week, yielding a datetime index (leading and trailing whitespace was removed before "
          "conversion). District-level counts (32 columns) were summed into a single regional variable "
          "representing the total number of reported neonatal deaths per week; empty district-weeks "
          "contributed zero to the regional total, as in DHIS2 pivot tables. The resulting regional series "
          "was used for all modelling.")
d.edit(B[48], "3.5 Feature Engineering")
d.replace(B[50], "Feature engineering extracted temporal signals from the regional series while ensuring that "
          "every predictor of the count in week t (y<sub>t</sub>) used only information available at the end "
          "of week t − 1. Three categories of features were created (Table 2): (1) calendar variables of "
          "week t (year, month and ISO week number) to capture long-term level changes and seasonality; "
          "(2) lag variables Lag1, Lag2 and Lag3, equal to y<sub>t−1</sub>, y<sub>t−2</sub> and "
          "y<sub>t−3</sub>; and (3) lagged rolling means RM4<sub>t</sub> = (y<sub>t−1</sub> + y<sub>t−2</sub> "
          "+ y<sub>t−3</sub> + y<sub>t−4</sub>)/4 and RM8<sub>t</sub> = (1/8) Σ<sub>k=1…8</sub> "
          "y<sub>t−k</sub>, which smooth short-term noise. The observed value of the predicted week is "
          "therefore never included in any predictor. The first eight weeks of 2018 were used only to "
          "initialise these features, leaving 305 weeks for modelling. The final model has eight input "
          "variables; the regional weekly count is the target, not an input.")
r = body(B[50], "Rolling means computed over windows ending at week t, as produced by default rolling-window "
         "functions applied without a one-week shift, include the value being predicted; together with Lag1–Lag3, "
         "such an RM4 determines y<sub>t</sub> exactly, a form of target leakage [34]. To quantify its impact, the "
         "models were also fitted with this leaky definition in a sensitivity analysis (S7 Table): test R² then "
         f"reached {leak_x['R2']:.2f} for XGBoost and {leak_l['R2']:.2f} for LightGBM, an apparent accuracy that "
         "disappears with past-only features. All other results use the past-only features. The day of the month, "
         "which carries no information for Monday-indexed weekly data, was not used.")
d.edit(B[51], "Table 2. Predictors used for model training (all computed from information available before "
       "week t).")
d.delete_table(B[52])
t2 = d.new_table(B[107], [
    ["Variable", "Definition for target week t", "Rationale"],
    ["Year", "Calendar year of week t", "Long-term level changes"],
    ["Month", "Calendar month (1–12) of week t", "Seasonality (Sahelo-Sudanian climate)"],
    ["Week (ISO)", "ISO week number (1–53) of week t", "Within-year seasonality"],
    ["Lag1", "y<sub>t−1</sub>", "Immediate autocorrelation"],
    ["Lag2", "y<sub>t−2</sub>", "Two-week dependency"],
    ["Lag3", "y<sub>t−3</sub>", "Three-week dependency"],
    ["RM4 (lagged)", "(y<sub>t−1</sub> + … + y<sub>t−4</sub>)/4", "Short-term level (monthly smoothing)"],
    ["RM8 (lagged)", "(y<sub>t−1</sub> + … + y<sub>t−8</sub>)/8", "Medium-term level"],
], [1700, 3300, 3600])
B[52].addnext(t2)
r = body(t2, "y<sub>t</sub> denotes the regional number of reported neonatal deaths in week t (target variable, "
         "not an input).", template=B[105])

d.edit(B[54], "3.6 Modelling Pipeline and Validation Design")
d.replace(B[56], "The modelling process is summarised in Figure 2. After data quality assessment and "
          "aggregation, the 305 modelling weeks were split chronologically: the first 80% (244 weeks, target "
          f"weeks {TR0} to {TR1}) formed the training set and the last 20% ({SP['n_test']} weeks, {TEST0} to "
          f"{TEST1}) formed the test set. A chronological hold-out reproduces the real-time situation in which "
          "a model trained on past data is used to forecast future weeks, and the test period was never used "
          "for tuning, for defining the alert threshold or for calibrating prediction intervals. Within the "
          "training set, hyperparameters were tuned by forward-chaining cross-validation (Section 3.9). No "
          "feature standardisation was applied: tree-based models are invariant to monotone transformations "
          "of their inputs. All models, including the benchmarks, were evaluated on "
          "the same test weeks at forecast horizons of 1 to 13 weeks.")
rid, cx, cyy, did = add_image(FIG / "Fig2_pipeline.png", 6.8)
d.replace_image(B[57], rid, cx, cyy, did)
d.edit(B[58], "Figure 2. Analysis and validation pipeline. (Top) Data, outcome series and past-only predictors "
       "(blue), validation design protecting the test period from information leakage (orange), models (green) and "
       "evaluation outputs (purple). (Bottom) Time frames of the five forward-chaining cross-validation folds within "
       "the training period and of the final chronological training/test split.")
d.edit(B[60], "3.7 Algorithms")
r = heading(B[76], "3.8 Benchmark Models")
r = body(r, "To determine whether gradient boosting adds value over simpler approaches, six conventional "
         "benchmarks were fitted on the same training data: (1) a naive forecast (last observed value); (2) a "
         "seasonal naive forecast (value observed 52 weeks earlier); (3) an 8-week moving average; (4) "
         "exponential smoothing (simple or damped-trend, selected by AIC; the simple form was selected); "
         "(5) an ARIMA(p,d,q) model with optional Fourier terms for annual seasonality (p, q ≤ 3, d ∈ {0,1}, "
         f"0–2 harmonics, selected by AICc; the selected model was {S['arima_spec'].replace('+ Fourier(K=0)', 'without Fourier terms')}) [25]; "
         "and (6) a negative binomial (NB2) count regression using log-transformed lags and lagged means, "
         "two Fourier harmonics and a linear time trend, a conventional statistical model that "
         "accommodates over-dispersed counts and non-linear inputs. ARIMA and exponential smoothing "
         "parameters were estimated once on the training data and the Kalman filter was then updated with the "
         "observations available at each forecast origin.")
d.edit(B[77], "3.9 Hyperparameter Optimisation")
xp, lp = S["tuning"]["xgb"]["params"], S["tuning"]["lgbm"]["params"]
d.replace(B[79], "XGBoost and LightGBM were tuned with GridSearchCV using a forward-chaining splitter "
          "(scikit-learn TimeSeriesSplit, five folds) on the training set only, with the root mean squared "
          "error (RMSE) of one-week-ahead predictions as the selection criterion. In each fold the model is "
          "trained on all weeks up to a cut-off and validated on the following 40 weeks, so that validation "
          "weeks are always later than training weeks (fold 1: training 26 February–24 December 2018, "
          "validation 31 December 2018–30 September 2019; fold 5: training 26 February 2018–17 January 2022, "
          "validation 24 January–24 October 2022; all folds in S2 Table). Unlike standard K-fold "
          "cross-validation, this scheme never uses later weeks to predict earlier ones [35]. The XGBoost grid "
          "comprised learning rate {0.05, 0.07, 0.10, 0.12}, maximum depth {3, 4, 5}, number of trees "
          "{250, 300, 350}, subsample {0.7, 0.8, 0.9} and column subsample {0.8, 0.9, 1.0} (324 candidates); "
          f"the selected configuration was learning rate {xp['learning_rate']}, maximum depth {xp['max_depth']}, "
          f"{xp['n_estimators']} trees, subsample {xp['subsample']} and column subsample {xp['colsample_bytree']}. "
          "The LightGBM grid comprised learning rate {0.03, 0.05, 0.10}, number of trees {100, 200, 350}, "
          "number of leaves {7, 15, 31}, minimum samples per leaf {5, 10, 20}, reg_alpha {0, 0.1} and "
          f"reg_lambda {{0, 1}} (324 candidates); the selected configuration was learning rate {lp['learning_rate']}, "
          f"{lp['n_estimators']} trees, {lp['num_leaves']} leaves, minimum {lp['min_child_samples']} samples per "
          f"leaf, reg_alpha {lp['reg_alpha']} and reg_lambda {lp['reg_lambda']}. Default configurations "
          "(100 trees, learning rate 0.1) were also reported. The random seed was fixed at 42.")
d.edit(B[81], "3.10 Evaluation, Uncertainty and Alert Assessment")
d.replace(B[83], "All performance metrics were calculated exclusively on the held-out test weeks: mean absolute "
          "error (MAE), RMSE, the coefficient of determination (R²), the mean error (bias), the proportion of "
          "weeks with an absolute error of at most two deaths, and the mean absolute scaled error (MASE), i.e., "
          "the MAE divided by the in-sample MAE of the naive forecast [36]. R² is reported relative to the test "
          "mean and becomes negative when a model performs worse than that constant. Confidence intervals "
          "(95%) for MAE, RMSE and R² were obtained with a moving-block bootstrap (blocks of four weeks, 2,000 "
          "replicates), which preserves short-range autocorrelation [37]. Differences in squared errors "
          "between models were tested with the Diebold–Mariano test with the Harvey–Leybourne–Newbold "
          "small-sample correction [38,39].")
d.replace(B[84], "Forecasts at horizons h = 1, …, 13 weeks were produced recursively from each forecast origin: "
          "predictions were fed back as lagged inputs and the observed values of the intermediate weeks were "
          "never used, so that a 4-week-ahead forecast uses only data available four weeks before the target "
          "week. Each horizon was evaluated on the same test weeks. Prediction intervals (80% and 95%) were "
          "derived, for each horizon, from the empirical quantiles of out-of-fold forecast errors obtained in "
          "the five cross-validation folds of the training period (a split-conformal approach [40]), and their "
          "empirical coverage was checked on the test period. The alert threshold was defined as the 90th "
          f"percentile of the weekly counts in the training period ({thr:.1f}, i.e., ≥ 13 deaths/week), "
          "independently of any model prediction; a lower tier, the 75th percentile "
          f"({thr75:.0f} deaths/week), was also examined. For each model and horizon, a forecast alert was "
          "issued when the point forecast (or, alternatively, the upper bound of the 80% prediction interval) "
          "reached the threshold, and we computed the numbers of correctly anticipated, missed and false "
          "alerts, sensitivity, specificity, and positive and negative predictive values. Finally, the tuned "
          "models were refitted on all 2018–2023 data and used to simulate 1,000 recursive trajectories for "
          "2024–2025 by adding bootstrapped (centred) one-step forecast errors at each step, which propagates "
          "uncertainty across the horizon; 2024–2028 simulations are shown in S2 Fig only. Pre-specified "
          "sensitivity analyses examined training from 2019 or from 2021 (higher completeness), a Poisson "
          "objective, removal of the year variable or of all calendar variables, and expanding-window "
          "retraining every 13 weeks. Analyses used Python 3 with scikit-learn [26], XGBoost, LightGBM and "
          "statsmodels; the complete reproducible code is publicly available (see Data Availability), and "
          "reporting follows the TRIPOD+AI recommendations where applicable [41] (S1 Checklist).")
r = body(B[84], "In an additional sensitivity analysis, we examined whether exogenous covariates improve the "
         "forecasts: (i) monthly malaria cases reported in DHIS-Minsante-CM (data element MAPE16_H_13, summed over "
         "the 32 districts, January 2018–June 2024); and (ii) monthly regional climate variables averaged over the "
         "Far North polygon (GADM 4.1): CHIRPS v3 rainfall [42] and ERA5-Land 2 m temperature, relative humidity "
         "(derived from the 2 m dewpoint) and surface soil water [43]. CHIRPS v3 monthly fields were available for "
         "May–October of each year and for all months from April 2023; the few missing dry-season months (< 12 mm) "
         "were filled with the calendar-month climatology. Because monthly totals are known only once a month is "
         "complete, the covariates for target week t were taken from month(t) − 2, a value available at every "
         "forecast origin for horizons up to four weeks (month(t) − 1 was examined as an optimistic variant). "
         "Malaria cases (log scale and month-to-month change), climate variables and their combination were added "
         "to XGBoost, LightGBM (hyperparameters re-tuned by forward-chaining cross-validation) and to the negative "
         "binomial regression, and the models were evaluated on the same test weeks at horizons of 1–4 weeks.")
r = heading(r, "3.11 District-Level Analyses")
r = body(r, "Three analyses used the 32 district series, restricted for descriptive and monitoring purposes to July "
         "2021–December 2023, when all districts entered values including explicit zeros. (1) Descriptive: for each "
         "district, the number and share of reported deaths, the mean weekly count, the proportion of weeks with zero "
         "deaths and the proportion of weeks with a value entered; concentration was summarised by the Gini "
         "coefficient. (2) Hierarchical forecasting: the four districts with the highest mean counts in the training "
         "period (July 2021–October 2022, i.e., without using test data) were modelled separately, together with a "
         "'rest of region' series; forecasts were produced bottom-up with the 8-week moving average, the naive "
         "forecast and a global LightGBM model shared across the five series (Poisson objective, series indicator, "
         "past-only features without the year variable, hyperparameters tuned by forward-chaining cross-validation), "
         "summed to the regional level and compared with the direct regional forecasts on the same test weeks at "
         "horizons of 1–4 weeks. (3) District monitoring: for each district and month from July 2022, an expected "
         "count was estimated as the mean of the previous 12 months, and an upper bound as the 97.5th percentile of a "
         "negative binomial distribution with the observed over-dispersion (a simplified version of outbreak "
         "detection algorithms [31]); a month was flagged as unusually high when the observed count exceeded the "
         "bound and was at least three, and as an unexpected silence when no death was reported although at least "
         "two were expected. Because a reporting interruption was identified in the largest district (Section 4.8), "
         "the regional comparison was repeated on the series excluding that district.")
r = heading(r, "3.12 External Temporal Validation, 2024–2025")
r = body(r, f"The {EV['n_validation_weeks']} weeks from 1 January 2024 to 22 December 2025 were not used at any stage "
         "of model development. All models (benchmarks, XGBoost, LightGBM and the bottom-up global LightGBM) were "
         "refitted once on 2018–2023 with the hyperparameters selected in the main analysis and then frozen: no "
         "re-tuning or refitting was performed. As in real-time use, forecasts for horizons of 1–4 weeks were produced "
         "recursively from each origin, using the observations available up to that origin. Prediction intervals were "
         "calibrated on out-of-fold errors from 2018–2023, alerts used the pre-specified training threshold (≥ 13 "
         "deaths/week) and the 75th-percentile tier, and the 2024–2025 trajectories simulated from the end of 2023 "
         "(Section 3.10) were compared with the observed weekly counts and annual totals. Because the week of 27 "
         "October 2025 recorded 62 deaths, 36 of them in Koza, flagged for verification in the export, accuracy was "
         "also computed without that week. The district monitoring rule (Section 3.11) was applied to 2024–2025. In a "
         "sensitivity analysis reproducing annual re-training, all models were re-fitted on 2018–2024, with XGBoost, "
         "LightGBM and the global LightGBM re-tuned by the same forward-chaining cross-validation using only data up "
         "to the end of 2024, and evaluated on the 51 weeks starting in 2025, with and without the week of 27 October "
         "2025, and on the regional series excluding Maroua 2, whose reporting resumed in 2025 (S19 Table).")

# ======================================================================
# RESULTS
# ======================================================================
r = heading(B[87], "4.1 Data Completeness and Quality")
r = body(r, f"The extract contained {S['n_weeks']} consecutive weeks with no missing or duplicated weeks, no "
         "negative and no non-integer values. Completeness changed markedly over time (Figure 3B; S1 Table): "
         f"the proportion of district-weeks with a value entered was {cy[2018]['pct_cells_with_value']:.1f}% in "
         f"2018, {cy[2019]['pct_cells_with_value']:.1f}% in 2019, {cy[2020]['pct_cells_with_value']:.1f}% in 2020, "
         f"{cy[2021]['pct_cells_with_value']:.1f}% in 2021, {cy[2022]['pct_cells_with_value']:.1f}% in 2022 and "
         f"{cy[2023]['pct_cells_with_value']:.1f}% in 2023. Explicit zeros were almost absent before 2021 "
         f"({cy[2018]['explicit_zeros']:.0f}, {cy[2019]['explicit_zeros']:.0f} and {cy[2020]['explicit_zeros']:.0f} in 2018–2020) "
         f"and became the norm from mid-2021 ({cy[2022]['explicit_zeros']:,.0f} in 2022), indicating a change in "
         "reporting practice rather than in mortality. Only "
         f"{cy[2018]['districts_ever_reporting']:.0f} of the 32 districts reported at least one value in 2018, "
         f"and {cy[2018]['weeks_no_district_value']:.0f} weeks of 2018 had no district value at all; all 32 "
         "districts reported from 2021 onwards. Because empty district-weeks before 2021 cannot be separated "
         "into true zeros and missing reports, the low counts of 2018 and the increase observed up to 2020 "
         "are likely to reflect, at least partly, the expansion of reporting. The modified z-score screen "
         f"flagged {S['n_outlier_weeks']} weeks as outlying (including the maxima of 18 November 2019 and "
         "March 2020); these weeks were retained. At district level, the largest contributor (Maroua 2, 23% of "
         "deaths reported in July 2021–December 2023) reported no neonatal death in any month from May to December "
         f"2023 except one death in November, after a mean of {DM_['maroua2_mean_2022']:.0f} deaths per month in 2022, "
         "while explicitly entering zero for every week; this pattern indicates a probable interruption or "
         "re-routing of reporting rather than a true fall in deaths (Section 4.8). The 2024–2025 extract confirmed "
         f"this interpretation: Maroua 2 reported {EV['maroua2_annual']['2024']:.0f} deaths in 2024 and "
         f"{EV['maroua2_annual']['2025']:.0f} in 2025 (Section 4.9).")
d.edit(B[88], "4.2 Descriptive Statistics")
d.replace(B[90], f"Table 3 presents descriptive statistics for the {S['n_weeks']} weekly observations "
          f"(2018–2023), {D['total']:,.0f} reported deaths in total. The mean weekly count was {D['mean']:.2f} "
          f"(SD = {D['sd']:.2f}), ranging from 0 to {D['max']:.0f}. The distribution was right-skewed "
          f"(skewness = {D['skewness']:.2f}); half of the weeks recorded between 4 and 10 deaths, while a small "
          f"number of weeks recorded more than 20. Annual totals were {ann[2018]['sum']:.0f} (2018), "
          f"{ann[2019]['sum']:.0f} (2019), {ann[2020]['sum']:.0f} (2020), {ann[2021]['sum']:.0f} (2021), "
          f"{ann[2022]['sum']:.0f} (2022) and {ann[2023]['sum']:.0f} (2023). The 90th percentile of the "
          f"training-period counts ({thr:.1f}) defined the alert threshold (≥ 13 deaths/week); the 90th "
          f"percentile of the full series was {S['threshold_full_p90']:.0f}. The test period had a lower mean "
          f"({SP['test_mean']:.2f}) than the training period ({SP['train_mean']:.2f}).")
d.edit(B[91], "Table 3. Descriptive statistics of weekly reported neonatal deaths, Far North Cameroon "
       "(2018–2023), overall and by modelling period.")
d.delete_table(B[93])


def desc_rows():
    import pandas as pd
    y = pd.read_csv(ROOT / "results" / "tables" / "S1_Data_weekly_neonatal_deaths_by_district.csv",
                    index_col=0, parse_dates=True)["region_total"]
    tr = y.loc[:"2022-10-24"].iloc[8:]
    te = y.loc["2022-10-31":]
    out = [["Statistic", "Full series 2018–2023", "Training targets", "Test period"]]
    def row(lbl, fn, fmt="{:.0f}"):
        out.append([lbl] + [fmt.format(fn(s)) for s in (y, tr, te)])
    out.append(["Period", "1 January 2018–25 December 2023", f"{TR0}–{TR1}", f"{TEST0}–{TEST1}"])
    row("Weeks (n)", len)
    row("Total reported deaths", lambda s: s.sum())
    row("Mean (SD)", lambda s: 0, "{}")
    out[-1][1:] = [f"{s.mean():.2f} ({s.std():.2f})" for s in (y, tr, te)]
    row("Median (IQR)", lambda s: 0, "{}")
    out[-1][1:] = [f"{s.median():.0f} ({s.quantile(.25):.0f}–{s.quantile(.75):.0f})" for s in (y, tr, te)]
    row("Minimum–maximum", lambda s: 0, "{}")
    out[-1][1:] = [f"{s.min():.0f}–{s.max():.0f}" for s in (y, tr, te)]
    row("90th percentile", lambda s: s.quantile(.9), "{:.1f}")
    row(f"Weeks ≥ 13 deaths (alert)", lambda s: (s >= thr).sum())
    return out


t3 = d.new_table(B[107], desc_rows(), [2300, 2200, 2300, 2200])
B[93].addnext(t3)
r = body(t3, "The training column describes the 244 target weeks (the first eight weeks of 2018 were used only "
         "to initialise lagged features). The alert threshold (12.9) is the 90th percentile of all training-period "
         "weeks.", template=B[105])

d.replace(B[94], "Figure 3A shows the weekly series. Counts rose from 2018 to 2020, when the highest weekly "
          "values were recorded (30 deaths in the week of 18 November 2019 and 28 in March 2020), remained "
          "high and variable in 2021–2022 and decreased in 2023, largely because of a reporting interruption in "
          "the largest district (Section 4.8). As shown in Figure 3B, the rise up to 2020 "
          "coincided with a progressive increase in the number of districts entering data, so it cannot be "
          "interpreted as a true increase in neonatal mortality; likewise, without a live-birth denominator, the "
          "2023 decrease cannot be attributed to a change in risk. Seasonal oscillations are visible but "
          "irregular. Figure 4 shows the right-skewed distribution of weekly counts and its variation between "
          "years.")
rid, cx, cyy, did = add_image(FIG / "Fig3_time_series_completeness.png", 6.5)
d.replace_image(B[95], rid, cx, cyy, did)
d.replace(B[96], "<b>Figure 3.</b> Weekly reported neonatal deaths in the Far North region of Cameroon "
          "(2018–2023). (A) Regional total across the 32 health districts (black), 13-week centred mean (blue), "
          "test period (shaded) and alert threshold (dashed, 90th percentile of training data). (B) Number of "
          "districts with a value entered in DHIS-Minsante-CM and number reporting at least one death each week.")
rid, cx, cyy, did = add_image(FIG / "Fig4_distribution.png", 6.5)
d.replace_image(B[97], rid, cx, cyy, did)
d.replace(B[98], "<b>Figure 4.</b> Distribution of weekly reported neonatal deaths (2018–2023). (A) Frequency "
          "distribution with the 90th percentile of the full series (dashed). (B) Boxplots by year (orange line, "
          "median).")
d.delete_para(B[99])
d.delete_para(B[100])

d.edit(B[102], "4.3 Forecast Accuracy on the Test Period")
d.replace(B[104], "Table 4 presents test-period performance for all models at horizons of one and four weeks "
          "(all horizons in S3 Table). With leakage-free predictors, neither gradient boosting model "
          "outperformed the simple benchmarks. At one week ahead, LightGBM (tuned) obtained an MAE of "
          f"{ci(LG,1)} deaths/week and R² = {f2(m(LG,1,'R2'))}, and XGBoost (tuned) an MAE of {ci(XG,1)} and "
          f"R² = {f2(m(XG,1,'R2'))}, whereas the 8-week moving average obtained an MAE of {ci(MA,1)} "
          f"(R² = {f2(m(MA,1,'R2'))}), exponential smoothing {f2(m('ETS',1,'MAE'))} and ARIMA "
          f"{f2(m('ARIMA',1,'MAE'))}. The best model explained at most about one fifth of the week-to-week "
          "variance, and MASE values ranged from "
          f"{min(P[(o,1)]['MASE'] for o in order):.2f} to {max(P[(o,1)]['MASE'] for o in order):.2f}. XGBoost had significantly larger squared errors than the moving average and ARIMA "
          "at horizons 1–3 (Diebold–Mariano p ≤ 0.016) and than LightGBM at horizons 1–3; LightGBM did not "
          "differ significantly from the moving average, ARIMA or the naive forecast (p ≥ 0.05; S4 Table). "
          "Both gradient boosting models were significantly better than the seasonal naive forecast, the "
          "least accurate benchmark, at most horizons. Hyperparameter tuning reduced the one-week MAE of LightGBM from "
          f"{f2(m('LightGBM (default)',1,'MAE'))} to {f2(m(LG,1,'MAE'))}, but did not improve XGBoost "
          f"({f2(m('XGBoost (default)',1,'MAE'))} vs. {f2(m(XG,1,'MAE'))}), consistent with cross-validation "
          f"RMSEs (XGBoost {S['tuning']['xgb']['cv_rmse']:.2f}, LightGBM {S['tuning']['lgbm']['cv_rmse']:.2f}) "
          f"that were higher than that of the 8-week moving average ({S['benchmark_cv_rmse'][MA]:.2f}). An RMSE "
          "is a quadratic average and does not bound individual errors: for LightGBM, "
          f"{m(LG,1,'pct_abs_err_le2'):.0f}% of test weeks had an absolute error of two deaths or less, and the "
          f"largest error was {m(LG,1,'MaxAE'):.0f} deaths. For comparison, the leaky specification (rolling "
          f"means including the predicted week) yields R² = {leak_x['R2']:.2f} for XGBoost on the same test weeks "
          "(S7 Table), only because the rolling means contain the outcome.")
d.edit(B[105], "Table 4. Test-period accuracy of gradient boosting models and conventional benchmarks at "
       f"one- and four-week horizons ({SP['n_test']} weeks, {TEST0}–{TEST1}).")
d.delete_table(B[107])
lab = {"Naive": "Naive", "Seasonal naive": "Seasonal naive (52 weeks)", MA: "Moving average (8 weeks)",
       "ETS": "Exponential smoothing", "ARIMA": "ARIMA(3,1,1)", "Negative binomial GLM": "Negative binomial regression",
       "XGBoost (default)": "XGBoost (default)", XG: "XGBoost (tuned)", "LightGBM (default)": "LightGBM (default)",
       LG: "LightGBM (tuned)"}
rows = [["Model", "MAE h=1 (95% CI)", "RMSE h=1", "R² h=1 (95% CI)", "MASE h=1", "MAE h=4", "RMSE h=4"]]
for mo in order:
    a, b4 = P[(mo, 1)], P[(mo, 4)]
    rows.append([lab[mo], f"{f2(a['MAE'])} ({f2(a['MAE_lo'])}–{f2(a['MAE_hi'])})", f2(a["RMSE"]),
                 f"{f2(a['R2'])} ({f2(a['R2_lo'])} to {f2(a['R2_hi'])})", f2(a["MASE"]), f2(b4["MAE"]), f2(b4["RMSE"])])
t4 = d.new_table(B[135], rows, [2050, 1450, 850, 1650, 850, 850, 850],
                 align=["left"] + ["center"] * 6)
B[107].addnext(t4)
r = body(t4, "h, forecast horizon in weeks (recursive forecasts, no intermediate observations). MAE and RMSE in "
         "deaths/week. MASE, MAE scaled by the in-sample MAE of the naive forecast. 95% CI from a moving-block "
         "bootstrap. The lowest MAE at h = 1 was obtained by the 8-week moving average.",
         template=B[105])

d.edit(B[109], "4.4 Residual Analysis")
d.replace(B[111], "Figure 5 shows the distribution of one-week-ahead errors on the test period. Errors were not "
          f"centred on zero: both models over-predicted on average (mean error {f2(m(XG,1,'Bias'))} deaths/week "
          f"for XGBoost and {f2(m(LG,1,'Bias'))} for LightGBM), mainly during the second half of 2023 when "
          "observed counts fell below the levels seen during training. Tree-based models cannot extrapolate the "
          "year variable beyond the training range and therefore carried the high 2022 level into 2023; removing "
          f"the year variable reduced the bias and the one-week MAE (XGBoost {f2(sens('Ablation: without year', XG, 1)['MAE'])}, "
          f"LightGBM {f2(sens('Ablation: without year', LG, 1)['MAE'])}; S7 Table), although cross-validation "
          "within the training period did not favour this simpler specification. The largest under-predictions "
          "occurred in the few weeks with exceptionally high counts, which are not preceded by any signal in "
          "the lagged counts.")
rid, cx, cyy, did = add_image(FIG / "Fig5_residuals.png", 6.5)
d.replace_image(B[112], rid, cx, cyy, did)
d.replace(B[113], "<b>Figure 5.</b> Distribution of one-week-ahead forecast errors (observed − predicted) on the "
          "test period for (A) XGBoost and (B) LightGBM (tuned models). Positive mean predicted values relative "
          "to observations (over-prediction) appear as negative errors.")
d.edit(B[115], "4.5 Observed and Forecast Counts by Horizon")
d.replace(B[116], "Figure 6 compares observed counts with one- and four-week-ahead forecasts on the test period, "
          "with dates on the horizontal axis. Both models tracked the general level of the series but not its "
          "week-to-week fluctuations. Consistent with Table 4, XGBoost (blue) produced more variable forecasts "
          "that reacted more strongly to recent fluctuations, whereas LightGBM (orange) produced smoother, more "
          "stable forecasts closer to the recent mean. Neither model anticipated the peaks of November 2022 (17 "
          "deaths in two consecutive weeks), April 2023 (20 deaths) or May 2023 (13 deaths). Figure 7 shows "
          "accuracy as a function of the forecast horizon: errors increased only slightly with the horizon for "
          f"all models (LightGBM MAE {f2(m(LG,1,'MAE'))}, {f2(m(LG,2,'MAE'))}, {f2(m(LG,3,'MAE'))} and "
          f"{f2(m(LG,4,'MAE'))} at 1, 2, 3 and 4 weeks), because forecasts converged rapidly towards a recent "
          "average level. The 8-week moving average was the most accurate model at 11 of the 13 horizons, and "
          "exponential smoothing and ARIMA were more accurate than both gradient boosting models at every "
          "horizon.")
rid, cx, cyy, did = add_image(FIG / "Fig6_test_period_forecasts.png", 6.5)
d.replace_image(B[117], rid, cx, cyy, did)
d.replace(B[118], "<b>Figure 6.</b> Observed weekly reported neonatal deaths (black) and (A) one-week-ahead and "
          "(B) four-week-ahead recursive forecasts of XGBoost (blue, with 80% prediction interval), LightGBM "
          f"(orange) and the seasonal naive benchmark (yellow) on the test period ({TEST0}–{TEST1}). The dashed "
          "line is the alert threshold.")
rid, cx, cyy, did = add_image(FIG / "Fig7_performance_by_horizon.png", 6.5)
pimg = d.new_image_para(B[38], rid, cx, cyy, did)
d.insert_after(B[118], pimg)
r = caption(pimg, "Figure 7.", "Test-period mean absolute error (A) and root mean squared error (B) of each "
            "model as a function of the forecast horizon (1–13 weeks, recursive forecasts).")

d.edit(B[120], "4.6 Prediction Intervals, Alert Evaluation and Prospective Simulation")
c1x, c1l, c1a = CV[(XG, 1, 0.8)], CV[(LG, 1, 0.8)], CV[("ARIMA", 1, 0.8)]
c4l = CV[(LG, 4, 0.8)]
a75 = AL[(MA, AL75, 1)]
d.replace(B[121], "Prediction intervals calibrated on cross-validation errors were wide (mean width of the 80% "
          f"interval {c1l['mean_width']:.1f} deaths for LightGBM at h = 1) and under-covered for the gradient "
          f"boosting models: the empirical coverage of the nominal 80% interval was {c1x['empirical_coverage_pct']:.0f}% "
          f"for XGBoost and {c1l['empirical_coverage_pct']:.0f}% for LightGBM at one week, and fell to "
          f"{c4l['empirical_coverage_pct']:.0f}% for LightGBM at four weeks, against {c1a['empirical_coverage_pct']:.0f}% "
          f"for ARIMA (S5 Table). Only {S['n_test_alert_weeks']} test weeks reached the alert threshold of 13 deaths "
          "(7 and 14 November 2022, 3 April and 22 May 2023). As shown in Table 5, no model issued a correct "
          "point-forecast alert for any of these weeks at horizons of 1–4 weeks (sensitivity 0%), and the few "
          "alerts that were issued were false alarms. Using the upper bound of the 80% prediction interval "
          "instead detected the high weeks but at the cost of alerts in almost every week (e.g., "
          f"{AL[(LG, ALU, 1)]['alerts_issued']} alerts for LightGBM and {AL[(XG, ALU, 1)]['alerts_issued']} for "
          f"XGBoost over {SP['n_test']} weeks; positive predictive value ≤ {max(AL[(LG, ALU, 1)]['PPV'], AL[(XG, ALU, 1)]['PPV'])*100:.0f}%). "
          f"At the lower 75th-percentile tier ({thr75:.0f} deaths, {S['n_test_weeks_ge_p75']} test weeks), the "
          f"moving average anticipated {a75['TP']} of {a75['observed_alert_weeks']} weeks one week ahead "
          f"(PPV {a75['PPV']*100:.0f}%), while tuned XGBoost and LightGBM anticipated "
          f"{AL[(XG, AL75, 1)]['TP']} and {AL[(LG, AL75, 1)]['TP']}. Given the small number of events, these "
          "estimates are imprecise, but they do not support the use of these models as an early-warning "
          "system. Figure 8 shows simulated trajectories for 2024–2025 from models refitted on all 2018–2023 data. The "
          f"median simulated path remained close to the recent average (mean of weekly medians {FX['median_weekly_mean']:.1f} "
          f"for XGBoost and {FL['median_weekly_mean']:.1f} for LightGBM), with no structured seasonal "
          "pattern, while the 95% simulation intervals ranged from 0 to about "
          f"{max(FX['hi95_max'], FL['hi95_max']):.0f} deaths/week. These projections essentially restate the "
          "recent level with wide uncertainty and should not be interpreted as predictions of specific future "
          "peaks or trends; their comparison with the observed 2024–2025 counts is reported in Section 4.9.")
rid, cx, cyy, did = add_image(FIG / "Fig8_prospective_forecasts.png", 6.5)
d.replace_image(B[122], rid, cx, cyy, did)
d.replace(B[123], "<b>Figure 8.</b> Simulated weekly reported neonatal deaths for 2024–2025 from (A) XGBoost and "
          "(B) LightGBM refitted on 2018–2023 data (1,000 recursive Monte Carlo trajectories with bootstrapped "
          "one-step errors): median path, 80% and 95% simulation intervals, observed 2021–2023 counts and the "
          "alert threshold (dashed).")
d.delete_para(B[125])
d.delete_para(B[126])
d.delete_para(B[127])
d.delete_para(B[124])
# Table 5: alert performance (inserted after Figure 8 caption)
r = caption(B[123], "Table 5.", "Quantitative evaluation of forecast alerts for weeks with ≥ 13 reported deaths "
            f"(90th percentile of training data) on the test period ({S['n_test_alert_weeks']} alert weeks among "
            f"{SP['n_test']}).")
rows = [["Model and alert rule", "h", "Alerts issued", "TP", "FP", "FN", "Sensitivity", "Specificity", "PPV"]]


def pct(x):
    return "–" if x != x else f"{x*100:.0f}%"


for mo, rule, lbl in [(MA, ALR, "Moving average, point forecast"), ("ARIMA", ALR, "ARIMA, point forecast"),
                      (XG, ALR, "XGBoost, point forecast"), (LG, ALR, "LightGBM, point forecast"),
                      ("ARIMA", ALU, "ARIMA, upper 80% PI"), (XG, ALU, "XGBoost, upper 80% PI"),
                      (LG, ALU, "LightGBM, upper 80% PI")]:
    for h in (1, 4):
        a = AL[(mo, rule, h)]
        rows.append([lbl if h == 1 else "", str(h), str(a["alerts_issued"]), str(a["TP"]), str(a["FP (false alarms)"]),
                     str(a["FN (missed)"]), pct(a["Sensitivity"]), pct(a["Specificity"]), pct(a["PPV"])])
t5 = d.new_table(B[135], rows, [2600, 400, 800, 850, 850, 800, 1150, 1150, 750],
                 align=["left"] + ["center"] * 8)
r.addnext(t5)
body(t5, "h, forecast horizon (weeks); PI, prediction interval; TP, correctly anticipated alert weeks; FP, false "
     "alarms; FN, missed alert weeks; PPV, positive predictive value. "
     "“–”, not defined (no alert issued). Results for all models, horizons and the 75th-percentile tier are "
     "given in S18 Table; all results can be reproduced from the weekly counts in S1 Data.", template=B[105])

d.edit(B[129], "4.7 Comparative Characteristics of XGBoost and LightGBM")
d.replace(B[130], "Compared with each other, LightGBM was more accurate than XGBoost at horizons of one to three "
          f"weeks (Diebold–Mariano p ≤ 0.005), produced smoother forecasts and trained faster ({TL['fit_seconds_mean']:.3f} s "
          f"vs. {TX['fit_seconds_mean']:.3f} s per fit on the training set; prediction of the whole test period "
          "took less than 0.01 s for both). XGBoost was more reactive to short-term fluctuations, but this did "
          "not translate into better detection of high-count weeks. Computation time is negligible for "
          "both models at this data scale and is not a meaningful criterion for choosing between them; ARIMA "
          "order selection took about 14 s. Sensitivity analyses (S7 Table) confirmed the main findings: "
          "excluding 2018, restricting training to the high-completeness period (2021 onwards), using a Poisson "
          "objective, removing the year variable or all calendar variables, or retraining every 13 weeks did not "
          "make either gradient boosting model better than the moving average (best one-week MAE "
          f"{min(r['MAE'] for r in SE if r['model'] in (XG, LG) and r['h']==1):.2f}, LightGBM with autoregressive "
          "terms only). "
          "Permutation importance (S1 Fig) indicated that the lagged means and the most recent lag carried "
          "most of the predictive information, whereas calendar variables contributed little; these are "
          "statistical associations with past counts, not determinants of mortality.")
r = body(B[130], "Adding exogenous covariates did not change these conclusions (S9 Table). Monthly correlations "
         "between reported neonatal deaths and lagged malaria cases or climate variables were weak (|r| ≤ 0.24). "
         f"The most accurate covariate-augmented model at one week was {cov_best1.replace(' (lag 2 mo)', '').replace(' (lag 1 mo)', '')} "
         f"(month − {'2' if 'lag 2' in cov_best1 else '1'}; MAE {f2(CO[(cov_best1, 1)].MAE)}, R² = {f2(CO[(cov_best1, 1)].R2)}), "
         f"slightly better than LightGBM without covariates ({f2(m(LG,1,'MAE'))}) but still less accurate than the 8-week "
         f"moving average ({f2(m(MA,1,'MAE'))}; Diebold–Mariano p = {CO[(cov_best1, 1)].p_vs_MA8:.2f}), and the "
         f"remained less accurate than the moving average at four weeks (MAE {f2(CO[(cov_best1, 4)].MAE)} vs. "
         f"{f2(m(MA,4,'MAE'))}). Across all "
         f"{len(cov_ml)} covariate-augmented gradient boosting models, one-week MAE ranged from "
         f"{f2(min(CO[(k,1)].MAE for k in cov_ml))} to {f2(max(CO[(k,1)].MAE for k in cov_ml))}; XGBoost remained "
         "significantly less accurate than the moving average with every covariate set (p ≤ 0.001). Covariate "
         f"models anticipated at most {cov_tp} of the {S['n_test_alert_weeks']} alert weeks.")
r = heading(r, "4.8 District-Level Analyses")
r = body(r, f"Reported deaths were highly concentrated (Figure 9A; S10 Table). Between July 2021 and December 2023, "
         f"{DD['pct_zero_district_weeks']:.0f}% of district-weeks recorded no death; only {DD['n_ge1_per_week']} districts "
         f"averaged at least one reported death per week, the four largest (Maroua 2, Mokolo, Yagoua and Kousséri) "
         f"accounted for {DD['top4_share']:.0f}% of the regional total (Gini coefficient {DD['gini']:.2f}), and "
         f"{DD['n_very_low']} districts averaged fewer than 0.05 deaths per week, two of them (Goulfey and Maroua 3) "
         "reporting none at all over 30 months. The districts with most reported deaths include the regional capital "
         "(Maroua) and towns with district hospitals, which suggests that the regional series largely reflects deaths "
         "notified by referral facilities rather than the distribution of neonatal deaths in the population.")
r = body(r, "Hierarchical forecasting brought LightGBM close to, but not beyond, the best benchmark (Table 6; S11 "
         f"Table). Summed bottom-up forecasts of the global LightGBM model had a one-week MAE of "
         f"{f2(HI[(BU, GL, 1)].MAE)} and RMSE of {f2(HI[(BU, GL, 1)].RMSE)} (R² = {f2(HI[(BU, GL, 1)].R2)}), compared "
         f"with {f2(m(LG,1,'MAE'))} for the direct regional LightGBM and {f2(m(MA,1,'MAE'))} (RMSE {f2(m(MA,1,'RMSE'))}) "
         "for the moving average; the difference with the moving average was not significant at any horizon "
         f"(Diebold–Mariano p ≥ {min(v[1] for v in DH['dm_bottomup_lgbm_vs_direct_ma'].values()):.2f}), and at four "
         f"weeks the moving average remained more accurate (MAE {f2(m(MA,4,'MAE'))} vs. {f2(HI[(BU, GL, 4)].MAE)}). "
         "None of the bottom-up forecasts anticipated an alert week.")
r = body(r, f"The district monitoring rule flagged {DM_['n_high']} unusually high district-months and "
         f"{DM_['n_silence']} unexpected silences among {DM_['n_district_months']} district-months "
         "(July 2022–December 2023; Figure 9B; S12 Table). High months were isolated events "
         "in small districts (e.g., 9 deaths in Mada in July 2022 and 10 in Maroua 1 in August 2022, against "
         "expected values below 0.3), which would warrant verification and, if confirmed, death reviews. Silences "
         f"concentrated in Maroua 2 ({DM_['districts_with_silence'].get('Maroua 2', 0)} months) and Makary "
         f"({DM_['districts_with_silence'].get('Makary', 0)} months). The Maroua 2 interruption explains a large "
         "part of the lower regional counts in 2023 and of the over-prediction observed in the test period "
         "(Maroua 2 reported 173 deaths in 2022 and 36 in 2023, for a regional decrease from 489 to 310). "
         "Excluding Maroua 2 did not change the comparison (S13 Table): the moving average remained the most "
         f"accurate model (one-week MAE {f2(_s13[('Moving average (8 wk)', 1)]['MAE'])}), ahead of ARIMA "
         f"({f2(_s13[('ARIMA', 1)]['MAE'])}), LightGBM ({f2(_s13[('LightGBM (tuned)', 1)]['MAE'])}) and XGBoost "
         f"({f2(_s13[('XGBoost (tuned)', 1)]['MAE'])}).")
rid, cx, cyy, did = add_image(FIG / "Fig9_district_analysis.png", 6.2)
p9 = d.new_image_para(B[38], rid, cx, cyy, did)
d.insert_after(r, p9)
r = caption(p9, "Figure 9.", "District-level reporting of neonatal deaths. (A) Mean weekly reported deaths per "
            "health district, July 2021–December 2023, coloured by department, with the share of the regional "
            "total for the main districts. (B) Monthly reported deaths (July 2022–December 2023) for the 16 districts "
            "with most deaths, with months flagged as unusually high (triangles) or as unexpected silences "
            "(circles) by the district monitoring rule.")
r = caption(r, "Table 6.", "Direct regional versus hierarchical (bottom-up) forecasts on the test period.")
rows6 = [["Approach", "Method", "MAE h=1", "RMSE h=1", "R² h=1", "MAE h=4", "RMSE h=4"]]
for lvl, meth, lab_ in [("Region (direct)", "Moving average (8 wk)", "Moving average (8 weeks)"),
                        ("Region (direct)", "ARIMA", "ARIMA(3,1,1)"),
                        ("Region (direct)", "LightGBM (tuned)", "LightGBM (tuned)"),
                        ("Region (direct)", "XGBoost (tuned)", "XGBoost (tuned)"),
                        (BU, "Naive", "Naive"), (BU, GL, "Global LightGBM (Poisson)")]:
    a1, a4 = HI[(lvl, meth, 1)], HI[(lvl, meth, 4)]
    rows6.append(["Direct (regional series)" if lvl.endswith("(direct)") else "Bottom-up (4 districts + rest)", lab_,
                  f2(a1.MAE), f2(a1.RMSE), f2(a1.R2), f2(a4.MAE), f2(a4.RMSE)])
t6 = d.new_table(B[135], rows6, [2600, 2400, 900, 950, 850, 900, 950], align=["left", "left"] + ["center"] * 5)
r.addnext(t6)
r = body(t6, "Bottom-up forecasts of the moving average are identical to the direct ones (linear method) and are not "
     "repeated. The four districts were selected on training-period data. MAE and RMSE in deaths/week.",
     template=B[105])
r = heading(r, "4.9 External Temporal Validation, 2024–2025")
ma1, et1, lg1, xg1, bu1 = (PE[(k, 1)] for k in ("Moving average (8 wk)", "ETS", "LightGBM (tuned)", "XGBoost (tuned)",
                                                 "Bottom-up global LightGBM"))
r = body(r, f"In 2024–2025, {EV['annual_observed']['2024']:.0f} and {EV['annual_observed']['2025']:.0f} neonatal deaths "
         f"were reported (weekly mean {EV['validation_mean']:.1f}, SD {EV['validation_sd']:.1f}; "
         f"{EV['completeness_2024_2025_pct']['2024']:.0f}% of district-weeks with a value entered in both years), and {EV['n_alert_weeks']} weeks reached the alert threshold (Figure 10A). The frozen "
         f"models performed similarly to each other (Table 7; S14 Table): one-week-ahead MAE was {f2(et1['MAE'])} for "
         f"exponential smoothing, {f2(bu1['MAE'])} for the bottom-up global LightGBM, "
         f"{f2(PE[('ARIMA',1)]['MAE'])} for ARIMA, {f2(lg1['MAE'])} for LightGBM, {f2(ma1['MAE'])} for the moving average and {f2(xg1['MAE'])} for "
         f"XGBoost, with overlapping confidence intervals, and R² did not exceed {ev_r2max:.2f} for any model or "
         "horizon. Exponential smoothing and the bottom-up LightGBM were slightly more accurate than the moving average "
         f"at one week (Diebold–Mariano p = {et1['p_vs_MA8']:.3f} and {bu1['p_vs_MA8']:.3f}), but not at four weeks, "
         "and the gradient boosting models did not differ significantly from exponential smoothing or ARIMA at any "
         "horizon, except XGBoost, which was less accurate than exponential smoothing at three weeks (p = 0.015). "
         "Excluding the "
         f"week of 27 October 2025 lowered all errors (one-week MAE {min(PE[(k,1)]['MAE_excl_outlier_week'] for k in EVM):.1f}–"
         f"{max(PE[(k,1)]['MAE_excl_outlier_week'] for k in EVM):.1f}) without changing these conclusions.")
r = body(r, f"No machine-learning model anticipated any of the {EV['n_alert_weeks']} alert weeks at horizons of 1–4 "
         f"weeks with its point forecast; the moving average anticipated {ma1['alert_TP']} with "
         f"{ma1['alert_FP']} false alarms at one week and exponential smoothing {et1['alert_TP']} with "
         f"{et1['alert_FP']}. Prediction intervals were well calibrated: the 80% intervals covered "
         f"{CE[('LightGBM (tuned)',1,0.8)]['coverage_pct']:.0f}% (LightGBM), {CE[('XGBoost (tuned)',1,0.8)]['coverage_pct']:.0f}% "
         f"(XGBoost) and {CE[('ARIMA',1,0.8)]['coverage_pct']:.0f}% (ARIMA) of weeks at one week, and the 95% intervals "
         f"{CE[('LightGBM (tuned)',1,0.95)]['coverage_pct']:.0f}%, {CE[('XGBoost (tuned)',1,0.95)]['coverage_pct']:.0f}% "
         f"and {CE[('ARIMA',1,0.95)]['coverage_pct']:.0f}% (S15 Table). The trajectories simulated from the end of 2023 "
         f"contained the observed annual totals (2024: {EV['annual_observed']['2024']:.0f} observed vs. simulated medians "
         f"{SE7[('XGBoost (tuned)',2024)]['simulated_median_total']:.0f} and {SE7[('LightGBM (tuned)',2024)]['simulated_median_total']:.0f}; "
         f"2025: {EV['annual_observed']['2025']:.0f} vs. {SE7[('XGBoost (tuned)',2025)]['simulated_median_total']:.0f} and "
         f"{SE7[('LightGBM (tuned)',2025)]['simulated_median_total']:.0f}) and "
         f"{min(SE7[(k,y_)]['weekly_coverage95_pct'] for k in ('XGBoost (tuned)','LightGBM (tuned)') for y_ in (2024,2025)):.0f}–100% "
         "of weekly counts within their 95% bounds (Figure 10B; S16 Table), but these intervals were too wide to "
         "be informative for planning.")
mo = EV["monitoring_2024_2025"]
r = body(r, f"The district monitoring rule flagged {mo['n_high']} unusually high district-months and {mo['n_silence']} "
         "unexpected silences in 2024–2025 (S17 Table). The largest signals were Koza in August (18 deaths) and October "
         "2025 (36 deaths) and Bourha in January 2024 (15 deaths), against expected values below two; silences were most "
         f"frequent in Kousséri ({mo['silence_by_district'].get('Kousseri', 0)} months) and Yagoua "
         f"({mo['silence_by_district'].get('Yagoua', 0)} months). Maroua 2, which reported "
         f"{EV['maroua2_annual']['2024']:.0f} deaths in 2024 and {EV['maroua2_annual']['2025']:.0f} in 2025, triggered a "
         "high-count signal in March 2025 (17 deaths), shortly after its reporting of deaths resumed in January 2025.")
_g = lambda a, mo, k="MAE": RR[(a, mo, 1)][k]
r = body(r, "Re-training on 2018–2024 did not improve the machine-learning models on 2025 (S19 Table). One-week-ahead "
         f"MAE changed from {f2(_g(RF,'LightGBM'))} to {f2(_g(RN,'LightGBM'))} for LightGBM, from "
         f"{f2(_g(RF,'XGBoost'))} to {f2(_g(RN,'XGBoost'))} for XGBoost and from {f2(_g(RF,'Bottom-up global LightGBM'))} "
         f"to {f2(_g(RN,'Bottom-up global LightGBM'))} for the bottom-up global LightGBM, against {f2(_g(RN,'ETS'))} for "
         f"re-trained exponential smoothing and {f2(_g(RN,'Moving average (8 wk)'))} for the moving average. The bottom-up "
         "LightGBM was more accurate than the moving average at one week (Diebold–Mariano p = "
         f"{_g(RN,'Bottom-up global LightGBM','p_vs_MA8'):.3f}) but not than exponential smoothing (p = "
         f"{_g(RN,'Bottom-up global LightGBM','p_vs_ETS'):.2f}), whereas re-trained XGBoost was less accurate than "
         f"exponential smoothing (p = {_g(RN,'XGBoost','p_vs_ETS'):.3f}); R² remained close to zero for all models, and "
         f"no machine-learning model anticipated any of the {RT['n_alert_weeks_2025']} alert weeks of 2025. Excluding the "
         "week of 27 October 2025 lowered all errors without changing this ranking. On the series excluding Maroua 2, "
         f"exponential smoothing was again the most accurate model after re-training ({f2(_g(WN,'ETS'))}), ahead of "
         f"ARIMA ({f2(_g(WN,'ARIMA'))}), LightGBM ({f2(_g(WN,'LightGBM'))}) and XGBoost ({f2(_g(WN,'XGBoost'))}).")
r = caption(r, "Table 7.", f"External temporal validation of frozen models on 2024–2025 ({EV['n_validation_weeks']} weeks).")
rows7 = [["Model", "MAE h=1 (95% CI)", "R² h=1", "MAE h=4", "MAE h=1 without 27 Oct 2025", "Alerts TP/FP h=1"]]
for k, lab_ in [("Moving average (8 wk)", "Moving average (8 weeks)"), ("ETS", "Exponential smoothing"),
                ("ARIMA", "ARIMA(3,1,1)"), ("Negative binomial GLM", "Negative binomial regression"),
                ("XGBoost (tuned)", "XGBoost (tuned)"), ("LightGBM (tuned)", "LightGBM (tuned)"),
                ("Bottom-up global LightGBM", "Bottom-up global LightGBM")]:
    a1, a4 = PE[(k, 1)], PE[(k, 4)]
    rows7.append([lab_, f"{f2(a1['MAE'])} ({f2(a1['MAE_lo'])}–{f2(a1['MAE_hi'])})", f2(a1["R2"]), f2(a4["MAE"]),
                  f2(a1["MAE_excl_outlier_week"]), f"{a1['alert_TP']}/{a1['alert_FP']}"])
t7 = d.new_table(B[135], rows7, [2700, 1800, 900, 900, 1700, 1300], align=["left"] + ["center"] * 5)
r.addnext(t7)
r = body(t7, f"Models trained on 2018–2023 and frozen. TP/FP, correctly anticipated alert weeks / false alarms "
         f"({EV['n_alert_weeks']} alert weeks, threshold ≥ 13 deaths). MAE in deaths/week.", template=B[105])
rid, cx, cyy, did = add_image(FIG / "Fig10_external_validation.png", 6.2)
p10 = d.new_image_para(B[38], rid, cx, cyy, did)
d.insert_after(r, p10)
caption(p10, "Figure 10.", "External temporal validation, 2024–2025. (A) Observed weekly reported neonatal deaths "
        "and one-week-ahead forecasts of the frozen moving average, LightGBM and XGBoost models (validation period "
        "shaded); the week of 27 October 2025 (62 deaths) is off scale. (B) Trajectories simulated from the end of "
        "2023 (median and upper 95% bound) compared with the observed counts. Dashed line: alert threshold.")
d.delete_para(B[131])
d.delete_para(B[132])
d.delete_para(B[133])
d.delete_table(B[135])

# ======================================================================
# DISCUSSION
# ======================================================================
d.edit(B[139], "5.1 Principal Findings")
d.replace(B[141], "In this temporally validated comparison, gradient boosting models trained on past weekly "
          "counts did not forecast regional reported neonatal deaths more accurately than simple statistical "
          "benchmarks, at any horizon from one to thirteen weeks, and none of the models anticipated the few "
          "weeks with exceptionally high counts. The best models (moving average, exponential smoothing, ARIMA "
          "and LightGBM) explained at most about 20% of the week-to-week variance in the 2022–2023 test period, with "
          "one-week-ahead errors of about 2.6–3.2 deaths for a mean of 6.6 deaths per week. These findings indicate that, at the regional "
          "level, the weekly series contains a slowly varying level that can be estimated from recent weeks, "
          "but little additional exploitable structure: week-to-week fluctuations behave largely as noise "
          "around that level, and peaks are not preceded by detectable signals in the lagged counts. The models "
          "identify temporal patterns associated with fluctuations in reported counts; they do not explain the "
          "causal mechanisms of neonatal mortality, which depend on factors such as access to skilled birth "
          "attendance, the quality of intrapartum and newborn care, infections, nutrition and insecurity, none "
          "of which were included as individual-level information; adding lagged malaria incidence and climate "
          "covariates at the regional level did not improve forecasts. The external validation on 2024–2025, with "
          "models frozen at the end of 2023, confirmed these findings on data never used for development: all "
          "methods had similar errors, none explained the week-to-week variance, and no machine-learning model "
          "anticipated any alert week.")
d.replace(B[142], "The sensitivity analysis with leaky rolling means shows how easily an apparently excellent "
          f"performance can arise: when the rolling means include the predicted week, which combined with three "
          f"lags determines the outcome, test R² reaches {leak_l['R2']:.2f}–{leak_x['R2']:.2f}, whereas it falls "
          "to 0.20 or less with strictly past-only predictors. Such errors are easy to make with standard "
          "rolling-window and cross-validation functions and are invisible without temporal validation and "
          "benchmarks; this supports systematic reporting of feature "
          "definitions, validation splits and naive benchmarks [34,35,41]. The apparent superiority of "
          "LightGBM over XGBoost is of limited practical relevance, since neither outperformed the simplest "
          "methods. In addition, the series is strongly affected by changes in reporting completeness: the "
          "increase in counts up to 2020 coincided with an increase in the number of reporting districts, and "
          "explicit zero reporting only became the norm in 2021, so that models trained on these data partly "
          "learn the history of the reporting system rather than that of mortality. The district analysis "
          "reinforces this interpretation: two thirds of reported deaths came from four districts that include "
          "the regional capital and district hospital towns, many districts reported almost no deaths, and the main contributor stopped "
          "reporting deaths from May 2023 until the end of 2024. Modelling the main districts separately brought LightGBM to the level "
          "of the moving average, which suggests that disaggregation is a more promising direction than "
          "algorithmic complexity, but it did not provide a significant gain.")
d.edit(B[144], "5.2 Comparison with Related Work")
d.replace(B[146], "Comparisons with previous ML studies of neonatal mortality are limited because the modelling "
          "objectives differ substantially. Studies reporting AUC values above 0.95 [9,11,14] classified "
          "individual newborns using rich clinical or survey covariates, whereas we forecast an aggregated "
          "count from its own history; AUC and R² or MAE are not comparable, and we do not claim superiority "
          "over these studies. The two approaches are complementary: individual-level models can support "
          "clinical risk stratification where patient data exist, whereas population-level series support "
          "monitoring where only aggregated reports are available. Silva et al. [18] showed with a "
          "time-period hold-out that the performance of individual-level models can deteriorate across "
          "periods, a concern that our temporal validation confirms at the population level.")
d.replace(B[147], "Our findings are consistent with large forecasting competitions, in which simple statistical "
          "methods frequently matched or outperformed ML methods on short univariate series [33], and with "
          "Sullivan et al. [10], who found that simple models were competitive in a neonatal modelling "
          "competition. The gradient boosting studies conducted in Ethiopia and Zambia [11,15,16] benefited "
          "from many individual-level predictors; with only lagged counts and calendar variables, the "
          "flexibility of gradient boosting mainly increases variance. Shoko et al. [17] reported advantages "
          "of XGBoost-based hierarchical forecasting for COVID-19 in Africa, a setting with much larger and "
          "more structured epidemic dynamics than weekly neonatal deaths in a single region.")
d.replace(B[148], "From a methodological perspective, the present study adds a reproducible framework for "
          "evaluating forecasts from routine HMIS data: assessment of reporting completeness, strictly past-only "
          "features, forward-chaining cross-validation, multi-horizon recursive evaluation, benchmarks, "
          "calibrated prediction intervals and confusion-matrix evaluation of alert thresholds. This framework, "
          "whose code is openly available, can be applied to other DHIS2 data elements, districts or countries.")
d.edit(B[150], "5.3 Public Health Implications")
d.replace(B[151], "<b>Monitoring rather than early warning:</b> Our results do not support the use of the "
          "evaluated models as an operational early-warning system. A more realistic use of routine counts is "
          "prospective monitoring: each week, the reported count can be compared with an expected baseline "
          "(e.g., the 8-week moving average with its empirical prediction interval) and with a percentile "
          "threshold; weeks above the threshold can then trigger verification of the data and, if confirmed, "
          "MPDSR reviews and supportive supervision of the facilities concerned [30,31]. Such a baseline is "
          "transparent, can be computed in DHIS2 without additional software and performed at least as well as "
          "the ML models in this study.")
d.replace(B[152], "<b>Planning:</b> Because forecasts converge rapidly to the recent average level, the expected "
          "weekly and annual numbers of reported neonatal deaths, with their uncertainty, can inform the "
          "routine planning of neonatal care commodities and staffing; they do not identify specific high-risk "
          "weeks or seasons. The seasonality suggested by visual inspection was weak and inconsistent between "
          "years, and our data do not justify season-specific pre-positioning.")
d.replace(B[153], "<b>Data quality as a priority:</b> The completeness assessment shows that the reporting system "
          "itself changed considerably over 2018–2021, and the district analysis revealed a probable reporting "
          "interruption in the largest district from May 2023 to December 2024, confirmed by the 2024–2025 data, "
          "districts reporting almost no deaths, and a change in data elements in 2024. Simple district-level "
          "expected baselines, such as the rule used here, can flag both unusual months and unexpected silences for "
          "verification. Monitoring completeness and timeliness, encouraging the "
          "explicit reporting of zero deaths and adding the number of live births for each district and week "
          "would allow the computation of mortality rates and would make routine data more informative for "
          "both monitoring and research [32].")
d.replace(B[154], "<b>Policy implications:</b> Long-term projections, such as multi-year "
          "forecasts of weekly counts, are not supported by these data; strategic decisions on facilities and the "
          "workforce should rely on demographic projections, coverage indicators and survey-based mortality "
          "estimates rather than on extrapolation of a short HMIS series. Any decision-support use of "
          "forecasts would require prospective validation in real-time use and in other settings, and an evaluation of its effect on "
          "decision-making, which this study did not assess.")
d.edit(B[156], "5.4 Limitations")
d.replace(B[158], "<b>Small sample and few events:</b> The analysis relied on a single regional series of "
          f"{S['n_weeks']} weeks for development, a test period of {SP['n_test']} weeks containing only "
          f"{S['n_test_alert_weeks']} weeks above the alert threshold, and an external validation period of "
          f"{EV['n_validation_weeks']} weeks containing {EV['n_alert_weeks']}. Accuracy estimates therefore have wide confidence intervals, and the "
          "evaluation of alerts is very imprecise; these limitations weigh directly on the interpretation of "
          "all findings.")
d.replace(B[159], "<b>HMIS data quality:</b> Completeness changed considerably over time, empty district-weeks "
          "could not be distinguished from true zeros before 2021, timeliness could not be assessed, and deaths "
          "occurring outside health facilities are not captured. Reported counts thus reflect both mortality "
          "and reporting behaviour, which limits the validity of any trend interpretation.")
d.replace(B[160], "<b>No denominator:</b> Live births were not available, so mortality rates could not be "
          "computed, and changes in counts cannot be separated from changes in births or facility utilisation.")
d.replace(B[161], "<b>Absence of explanatory covariates and limited spatial information:</b> The models used only past "
          "counts and calendar variables; regional malaria and climate covariates were examined only in a "
          "sensitivity analysis, at a monthly resolution and with a two-month availability lag, which may have "
          "masked short-term effects. District-level analyses were limited by very small counts in most "
          "districts, the lack of district populations or births, and the absence of health-district boundaries; "
          "the monitoring rule was not validated against confirmed events; security and service-delivery covariates (e.g., assisted "
          "deliveries, stock-outs) were not available, and causal inference is not possible.")
d.replace(B[162], "<b>Limited external validation:</b> The temporal validation on 2024–2025 concerned the same "
          "region and a reporting system whose definitions changed in 2024 (early and late neonatal deaths recorded "
          "separately); some 2025 values await verification. Prospective real-time use, other regions and countries "
          "were not evaluated, and the impact of forecasts or monitoring signals on decision-making remains unknown.")
d.replace(B[163], "<b>Uncertainty and model scope:</b> Prediction intervals were calibrated on a short training "
          "period and under-covered on the test period for the gradient boosting models, reflecting a change in "
          "level between training and test periods, although they were well calibrated in 2024–2025; the gradient boosting grids and feature sets examined were "
          "limited, and other ML specifications could perform differently.")
d.edit(B[165], "5.5 Recommendations")
d.replace(B[167], "<b>Strengthen the data:</b> Prioritise completeness and timeliness monitoring, explicit zero "
          "reporting and the routine extraction of live births at district level, so that mortality rates and "
          "reporting-adjusted series can be analysed; verify the reports of Maroua 2 for May 2023–December 2024, "
          "the extreme counts of Koza in 2025 and the near-absence of reported deaths in several districts.")
d.replace(B[168], "<b>Enrich the models and extend to spatial modelling:</b> Evaluate whether covariates available "
          "at no cost (rainfall and temperature from remote sensing, assisted deliveries, epidemic alerts, "
          "security events) and district-level hierarchical or spatio-temporal models improve on simple "
          "baselines, always with temporal validation.")
d.replace(B[169], "<b>Use transparent baselines for monitoring:</b> Pending such evidence, implement simple expected "
          "baselines and percentile thresholds as monitoring aids in DHIS2 dashboards, combined with data "
          "verification and MPDSR procedures.")
d.replace(B[170], "<b>Report forecasting studies rigorously:</b> Use strictly past-only features, forward-chaining "
          "validation, multi-horizon evaluation, naive and statistical benchmarks, uncertainty estimates and "
          "public code, following TRIPOD+AI [41].")
d.replace(B[171], "<b>Validate prospectively and externally:</b> Continue the evaluation of frozen models "
          "prospectively as new weeks are reported, and replicate the framework in other regions of Cameroon and in comparable "
          "Sahelian settings before any operational use.")
d.delete_para(B[172])

d.replace(B[175], " \tThis study evaluated, with temporal validation and conventional benchmarks, whether "
          "gradient boosting models can forecast weekly reported neonatal deaths from routinely collected HMIS "
          f"data in a resource-limited setting. Using {S['n_weeks']} weeks of DHIS-Minsante-CM data from the Far "
          "North Region of Cameroon and strictly past-only features, neither XGBoost nor LightGBM forecast the "
          "regional counts more accurately than a moving average, exponential smoothing or ARIMA, at horizons of "
          "one to thirteen weeks, and none of the models anticipated the few weeks with exceptionally high "
          "counts; an external validation on 2024–2025 confirmed these results, and an apparently high accuracy arose "
          "only when the rolling-mean predictors included the predicted week. "
          "Routine counts were also strongly affected by changes in reporting completeness. Aggregated weekly "
          "counts alone are therefore insufficient for reliable forecasting or early warning of neonatal deaths "
          "in this setting; they remain useful for monitoring against simple, transparent baselines. Improving "
          "data completeness, adding live-birth denominators, incorporating contextual covariates and "
          "district-level information, and conducting prospective validation in other settings are prerequisites "
          "before forecasting tools can be expected to support timely interventions and progress towards "
          "Sustainable Development Goal 3.2 in Cameroon and other sub-Saharan African countries.")

# ======================================================================
# DECLARATIONS
# ======================================================================
roles = [
    ("Conceptualization", "Isaac Touza, Faraï Lossou Raihana"),
    ("Data curation", "Faraï Lossou Raihana, Isaac Touza"),
    ("Formal analysis", "Faraï Lossou Raihana, Isaac Touza"),
    ("Investigation", "Isaac Touza, Faraï Lossou Raihana"),
    ("Methodology", "Isaac Touza, Faraï Lossou Raihana"),
    ("Project administration", "Isaac Touza, Guidedi Kaladzavi"),
    ("Software", "Isaac Touza"),
    ("Supervision", "Guidedi Kaladzavi"),
    ("Validation", "Isaac Touza, Guidedi Kaladzavi"),
    ("Visualization", "Faraï Lossou Raihana, Isaac Touza"),
    ("Writing – original draft", "Isaac Touza"),
    ("Writing – review & editing", "Isaac Touza, Guidedi Kaladzavi, Faraï Lossou Raihana"),
]
d.replace(B[179], f"<b>{roles[0][0]}:</b> {roles[0][1]}.")
r = B[179]
for role, names in roles[1:]:
    r = d.insert_after(r, d.new_para(B[179], f"<b>{role}:</b> {names}."))
d.replace(B[181], "All data underlying the findings are aggregated weekly counts of reported neonatal deaths by "
          "health district, which contain no individual-level or identifiable information. The complete "
          "dataset is provided as Supporting Information (S1 Data) and, together with the full analysis code "
          "needed to reproduce all tables and figures, is publicly available at "
          "https://github.com/2zalab/Neonatal-Mortality-Far-North-Cameroon. The data were originally extracted "
          "from the DHIS-Minsante-CM platform (https://dhis-minsante-cm.org), administered by the Cameroon "
          "Ministry of Public Health, with access facilitated by the Regional Health Delegation of Maroua. The "
          "monthly malaria series (DHIS-Minsante-CM) and the regional climate series derived from CHIRPS v3 and "
          "ERA5-Land (both openly licensed), with the extraction script, are available in the same repository. The "
          "2024–2025 counts used for external validation (extract of 9 November 2026) are included in S1 Data.")
d.edit(B[184], "Competing Interests")
d.edit(B[185], "The authors have declared that no competing interests exist.")
d.edit(B[187], "The authors received no specific funding for this work.")

# Supporting information section (before References)
r = heading(B[190], "Supporting Information", template=B[178])
for lbl, txt in [
    ("S1 Data.", "Weekly reported neonatal deaths by health district and regional total, Far North Region of "
     "Cameroon, 2018–2025 (CSV; 2018–2023 used for development, 2024–2025 for external validation)."),
    ("S1 Table.", "Reporting completeness and data-quality indicators by year and by health district."),
    ("S2 Table.", "Time frames of the forward-chaining cross-validation folds."),
    ("S3 Table.", "Test-period performance of all models at horizons of 1–13 weeks."),
    ("S4 Table.", "Diebold–Mariano tests comparing XGBoost and LightGBM with each benchmark."),
    ("S5 Table.", "Empirical coverage and width of 80% and 95% prediction intervals by horizon."),
    ("S6 Table.", "Permutation and split/gain importance of predictors."),
    ("S7 Table.", "Sensitivity analyses, including a leaky feature definition (rolling means including the predicted week)."),
    ("S8 Table.", "Simulated weekly forecasts 2024–2028 (median and simulation intervals)."),
    ("S9 Table.", "Sensitivity analysis with lagged monthly malaria cases and climate covariates (CHIRPS v3, ERA5-Land)."),
    ("S10 Table.", "District-level descriptive statistics, completeness and concentration of reported deaths."),
    ("S11 Table.", "Hierarchical (bottom-up) forecasts by district series and for the region, horizons 1–4 weeks."),
    ("S12 Table.", "District monitoring: expected values, upper bounds and signals by district and month."),
    ("S13 Table.", "Sensitivity analysis excluding Maroua 2 (reporting interruption from May 2023)."),
    ("S14 Table.", "External temporal validation 2024–2025: accuracy, alerts and Diebold–Mariano tests by model and horizon."),
    ("S15 Table.", "External temporal validation 2024–2025: coverage and width of prediction intervals."),
    ("S16 Table.", "Simulations made from the end of 2023 versus observed 2024–2025 weekly counts and annual totals."),
    ("S17 Table.", "District monitoring signals, 2024–2025."),
    ("S18 Table.", "Alert evaluation on the test period for all models, horizons 1–4 weeks, the 90th-percentile threshold and the 75th-percentile tier."),
    ("S19 Table.", "Sensitivity analysis: models re-trained on 2018–2024 (re-tuned hyperparameters) and evaluated on 2025, overall, without the week of 27 October 2025 and excluding Maroua 2, compared with the frozen 2018–2023 models."),
    ("S1 Fig.", "Permutation importance of predictors on the test period."),
    ("S2 Fig.", "Simulated 2024–2028 trajectories with 80% and 95% simulation intervals."),
    ("S1 Checklist.", "TRIPOD+AI checklist."),
]:
    r = body(r, f"<b>{lbl}</b> {txt}", template=B[185])

# new references 30-41
refs = [
    "World Health Organization. (2021). Maternal and perinatal death surveillance and response: materials to "
    "support implementation. Geneva: WHO. https://www.who.int/publications/i/item/9789240036666",
    "Unkel, S., Farrington, C. P., Garthwaite, P. H., Robertson, C., & Andrews, N. (2012). Statistical methods "
    "for the prospective detection of infectious disease outbreaks: a review. Journal of the Royal Statistical "
    "Society: Series A, 175(1), 49–82. https://doi.org/10.1111/j.1467-985X.2011.00714.x",
    "Maïga, A., Jiwani, S. S., Mutua, M. K., Porth, T. A., Taylor, C. M., Asiki, G., et al. (2019). Generating "
    "statistics from health facility data: the state of routine health information systems in Eastern and "
    "Southern Africa. BMJ Global Health, 4(5), e001849. https://doi.org/10.1136/bmjgh-2019-001849",
    "Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018). Statistical and machine learning forecasting "
    "methods: Concerns and ways forward. PLOS ONE, 13(3), e0194889. https://doi.org/10.1371/journal.pone.0194889",
    "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, "
    "detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), 15. "
    "https://doi.org/10.1145/2382577.2382579",
    "Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor "
    "evaluation. Information Sciences, 191, 192–213. https://doi.org/10.1016/j.ins.2011.12.014",
    "Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. International "
    "Journal of Forecasting, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001",
    "Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. The Annals of "
    "Statistics, 17(3), 1217–1241. https://doi.org/10.1214/aos/1176347265",
    "Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business & Economic "
    "Statistics, 13(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599",
    "Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. "
    "International Journal of Forecasting, 13(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4",
    "Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive "
    "inference for regression. Journal of the American Statistical Association, 113(523), 1094–1111. "
    "https://doi.org/10.1080/01621459.2017.1307116",
    "Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., Van Calster, B., et al. (2024). "
    "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or "
    "machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378",
    "Funk, C., Peterson, P., Landsfeld, M., Pedreros, D., Verdin, J., Shukla, S., et al. (2015). The climate "
    "hazards infrared precipitation with stations—a new environmental record for monitoring extremes. Scientific "
    "Data, 2, 150066. https://doi.org/10.1038/sdata.2015.66",
    "Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., et al. (2021). "
    "ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. Earth System Science Data, "
    "13(9), 4349–4383. https://doi.org/10.5194/essd-13-4349-2021",
]
# order of citation: 30 WHO MPDSR, 31 Unkel, 32 Maiga, 33 Makridakis, 34 Kaufman, 35 Bergmeir,
# 36 Hyndman-Koehler, 37 Kunsch, 38 DM, 39 HLN, 40 Lei, 41 TRIPOD+AI
ref_tmpl = B[220]
r = ref_tmpl
for t in refs:
    p = d.new_para(ref_tmpl, t)
    r = d.insert_after(r, p)

_t25 = d.text(B[25])
d.edit(B[25], _t25.replace("Pimentel et al. [18]", "Silva et al. [18]")
       .replace("James et al. [19] provided a systematic review of AI-based early warning systems for public health "
                "surveillance, confirming the readiness of gradient boosting methods for deployment in "
                "resource-constrained epidemiological surveillance.",
                "James et al. [19] reviewed the role of predictive analytics, including AI-based early warning "
                "systems, in public health surveillance."))
_t36 = d.text(B[36])
d.edit(B[36], _t36.replace("temporal patterns of neonatal mortality analysed in this study",
                           "temporal patterns of reported neonatal deaths analysed in this study"))
_t61 = d.text(B[61])
d.edit(B[61], _t61.replace("gradient-boosted decision trees that", "gradient-boosted decision trees [8,24] that"))


def fix_ref(p, new_text):
    d.delete_para(p)
    d.insert_after(p, d.new_para(p, new_text))


fix_ref(B[195], "World Bank. (2025). Mortality rate, neonatal (per 1,000 live births) — Cameroon. World Bank Open "
        "Data. https://data.worldbank.org/indicator/SH.DYN.NMRT?locations=CM")
fix_ref(B[204], "Kedy Koum, D. C., Essomba, N. E., Ngaba, G. P., Sintat, S., Koki Ndombo, P., & Coppieters, Y. "
        "(2015). Morbidité et facteurs de risque de mortalité néonatale dans un hôpital de référence de Douala. "
        "Pan African Medical Journal, 20, 258. https://doi.org/10.11604/pamj.2015.20.258.5648")
fix_ref(B[218], "del Río, R., Thió, M., Bosio, M., Figueras, J., & Iriondo, M. (2020). Predicción de mortalidad en "
        "recién nacidos prematuros. Revisión sistemática actualizada. Anales de Pediatría, 93(1), 24–33. "
        "https://doi.org/10.1016/j.anpede.2019.11.005")
rid, cx, cyy, did = add_image(FIG / "Fig1_study_area.png", 6.6)
d.replace_image(B[38], rid, cx, cyy, did)
d.replace(B[39], "<b>Figure 1.</b> Study area: the Far North (Extrême-Nord) Region of Cameroon and its six "
          "departments (colours; white lines, arrondissements), with (A) its location in Central Africa and (B) "
          "among the regions of Cameroon. The 32 health districts are listed by department; health-district "
          "boundaries are not openly available and are not drawn. Boundaries: OCHA Common Operational Datasets "
          "(INC/OCHA, CC BY-IGO 3.0) and Natural Earth (public domain).")
d.save()
rels.write(str(rels_path), xml_declaration=True, encoding="UTF-8", standalone=True)

# ------------------------------------------------------------- package
OUT.mkdir(parents=True, exist_ok=True)
settings = WORK / "x" / "word" / "settings.xml"
st = settings.read_text(encoding="utf8")


def pack(folder, target):
    if target.exists():
        target.unlink()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        ct = folder / "[Content_Types].xml"
        z.write(ct, "[Content_Types].xml")
        for f in sorted(folder.rglob("*")):
            if f.is_file() and f != ct:
                z.write(f, f.relative_to(folder).as_posix())


marked = OUT / "Paper_Revision1_marked.docx"
pack(WORK / "x", marked)

clean_dir = WORK / "clean"
shutil.copytree(WORK / "x", clean_dir)
accept_all(str(DOCXML), str(clean_dir / "word" / "document.xml"))
# drop media no longer referenced in the clean version
pack(clean_dir, OUT / "Paper_Revision1.docx")
print("written", marked, OUT / "Paper_Revision1.docx")
