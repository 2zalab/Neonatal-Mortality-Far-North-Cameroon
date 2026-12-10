"""Build 'Response to Reviewers' and the revision cover letter (Word)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "revision1"
S = json.load(open(ROOT / "results" / "summary.json"))
P = {(r["model"], r["h"]): r for r in S["performance"]}
AL = {(r["model"], r["rule"], r["h"]): r for r in S["alerts"]}
SE = S["sensitivity"]
XG, LG, MA = "XGBoost (tuned)", "LightGBM (tuned)", "Moving average (8 wk)"
cy = {r["year"]: r for r in S["completeness_by_year"]}
SP = S["split"]


import pandas as _pd
_c = _pd.read_csv(ROOT / "results" / "tables" / "S9_Table_covariates_malaria_climate.csv")
CO = {(r.model, r.h): r for r in _c.itertuples()}
_cov = [k for k in _c.model.unique() if "+" in k]
COB = min(_cov, key=lambda k: CO[(k, 1)].MAE)


EV = json.load(open(ROOT / "results" / "external_validation_summary.json"))
PE = {(r["model"], r["h"]): r for r in EV["performance"]}
SIM = {(r["model"], r["year"]): r for r in EV["simulations"]}
CE = {(r["model"], r["h"], r["level"]): r for r in EV["coverage"]}
RT = json.load(open(ROOT / "results" / "retrain_2024_summary.json"))
RR = {(r["analysis"], r["model"], r["h"]): r for r in RT["results"]}
ma, et, lg, xg, bu = (PE[(k, 1)] for k in ("Moving average (8 wk)", "ETS", "LightGBM (tuned)", "XGBoost (tuned)",
                                           "Bottom-up global LightGBM"))


def f2(x):
    return f"{x:.2f}".replace("-", "−")


def sens(a, mo, h):
    return [r for r in SE if r["analysis"] == a and r["model"] == mo and r["h"] == h][0]


LEAK = "Leaky feature definition (rolling means include week t)"
lx, ll = sens(LEAK, "XGBoost (leaky features)", 1), sens(LEAK, "LightGBM (leaky features)", 1)


def base_doc():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(6)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2)
        s.top_margin = s.bottom_margin = Cm(2.0)
    return doc


def para(doc, text="", bold=False, italic=False, size=None, align=None, color=None, indent=None):
    p = doc.add_paragraph()
    # simple **bold** markup
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
    if align:
        p.alignment = align
    if indent:
        p.paragraph_format.left_indent = Cm(indent)
    return p


def shade(p, fill="F2F2F2"):
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def comment(doc, label, text):
    p = para(doc, f"**{label}** {text}", italic=True, color="1F3864")
    shade(p, "EEF3FA")
    return p


def response(doc, text, changes=None):
    para(doc, f"**Response:** {text}")
    if changes:
        para(doc, f"**Changes in the manuscript:** {changes}", color="404040")


def table(doc, rows, widths=None, header=True):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            r = c.paragraphs[0].add_run(str(val))
            r.font.size = Pt(9.5)
            r.bold = header and i == 0
            if widths:
                c.width = Cm(widths[j])
    doc.add_paragraph()
    return t


# =========================================================================
# RESPONSE TO REVIEWERS
# =========================================================================
doc = base_doc()
para(doc, "Response to Reviewers", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER)
para(doc, "Manuscript PGPH-D-26-02192 — PLOS Global Public Health", align=WD_ALIGN_PARAGRAPH.CENTER)
para(doc, "Revised title: “Machine learning forecasting of weekly reported neonatal deaths from routine HMIS "
     "data in Far North Cameroon: a temporally validated comparison of XGBoost, LightGBM and conventional "
     "time-series benchmarks”", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
para(doc, "(Original title: “Machine Learning-Based Prediction of Neonatal Mortality in Resource-Limited "
     "Settings: A Comparative Study of XGBoost and LightGBM Using Time Series Data from Far North Cameroon”)",
     size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
para(doc, "Isaac Touza (corresponding author), Faraï Lossou Raihana, Guidedi Kaladzavi",
     align=WD_ALIGN_PARAGRAPH.CENTER)

para(doc, "Dear Dr. Janin, dear Reviewers,")
para(doc, "We thank the Editor and the two Reviewers for their careful and constructive evaluation of our "
     "manuscript. Their comments led us to re-examine every step of the analysis. Below we respond point by "
     "point; reviewer comments are reproduced in blue boxes, followed by our response and the corresponding "
     "changes. A version of the manuscript with all changes tracked (“Revised Manuscript with Track Changes”) "
     "and a clean version (“Manuscript”) are provided. Section numbers refer to the revised manuscript. All "
     "analyses were re-implemented as an open, tested Python package; every number, table and figure of the "
     "revised manuscript is produced by scripts of the public repository (run_pipeline.py and the covariate, "
     "district and external-validation modules) available at "
     "https://github.com/2zalab/Neonatal-Mortality-Far-North-Cameroon.")

para(doc, "Important preliminary note: correction of an error that changes the main conclusions", bold=True, size=12)
para(doc, "While addressing Reviewer 2’s question on the exact definition of the 4- and 8-week rolling means "
     "(comment 11) and both Reviewers’ questions on temporal validation (Reviewer 1; Reviewer 2, comments 12–13), "
     "we discovered that our original code computed the rolling means over windows ending at week t, i.e., "
     "including the very value being predicted (pandas rolling(window=4).mean() applied without shifting). "
     "Because the 4-week mean that includes week t, together with the three lags, determines the outcome "
     "exactly (y_t = 4·RM4_t − y_{t−1} − y_{t−2} − y_{t−3}), the models had access to the target. This target "
     "leakage, not the predictive ability of the models, explains the R² of 80.7% (XGBoost) and 75.0% "
     "(LightGBM) reported in the original submission: re-running the original specification on the same "
     f"test weeks reproduces R² = {lx['R2']:.2f} and {ll['R2']:.2f} (S7 Table). In addition, hyperparameters had been "
     "tuned with a non-shuffled K-fold splitter (GridSearchCV with cv = 5), which allows later weeks to be used "
     "to predict earlier ones, and the prospective forecasts had been generated with the untuned baseline "
     "model and an added random perturbation.")
para(doc, "We corrected all of these issues: predictors are now strictly past-only (verified by automated "
     "tests), tuning uses forward-chaining cross-validation, models are evaluated at horizons of 1–13 weeks "
     "with recursive forecasts, and, as requested by Reviewer 2, they are compared with six conventional "
     "benchmarks. With this corrected design, neither XGBoost nor LightGBM outperforms simple benchmarks, and "
     "no model anticipates the few weeks above the alert threshold. We have therefore rewritten the Results, "
     "Discussion, Abstract and Conclusion so that the conclusions follow from the corrected evidence, and we "
     "quantify the effect of the leaky feature definition as a sensitivity analysis in the manuscript (Sections "
     "3.5, 4.3 and 5.1; S7 Table), without referring to the previous version. We sincerely regret the "
     "error. We believe that the revised article, a transparent, temporally validated evaluation showing that "
     "aggregated HMIS counts alone do not support ML-based early warning, together with a data-quality "
     "assessment and an open, reusable evaluation framework, remains a useful and honest contribution for "
     "public health practitioners who are considering such tools. We leave it to the Editor to judge whether "
     "the revised article remains suitable for the journal.")
para(doc, "Summary of key results before and after correction (test period, one-week horizon):", bold=True)
table(doc, [
    ["Model", "Original submission R²", "Original submission MAE", "Revised R² (95% CI)", "Revised MAE (95% CI)"],
    ["XGBoost (tuned)", "0.807", "1.30", f"{f2(P[(XG,1)]['R2'])} ({f2(P[(XG,1)]['R2_lo'])} to {f2(P[(XG,1)]['R2_hi'])})",
     f"{f2(P[(XG,1)]['MAE'])} ({f2(P[(XG,1)]['MAE_lo'])}–{f2(P[(XG,1)]['MAE_hi'])})"],
    ["LightGBM (tuned)", "0.750", "1.60", f"{f2(P[(LG,1)]['R2'])} ({f2(P[(LG,1)]['R2_lo'])} to {f2(P[(LG,1)]['R2_hi'])})",
     f"{f2(P[(LG,1)]['MAE'])} ({f2(P[(LG,1)]['MAE_lo'])}–{f2(P[(LG,1)]['MAE_hi'])})"],
    ["8-week moving average (new benchmark)", "–", "–", f"{f2(P[(MA,1)]['R2'])} ({f2(P[(MA,1)]['R2_lo'])} to {f2(P[(MA,1)]['R2_hi'])})",
     f"{f2(P[(MA,1)]['MAE'])} ({f2(P[(MA,1)]['MAE_lo'])}–{f2(P[(MA,1)]['MAE_hi'])})"],
    ["ARIMA(3,1,1) (new benchmark)", "–", "–", f"{f2(P[('ARIMA',1)]['R2'])} ({f2(P[('ARIMA',1)]['R2_lo'])} to {f2(P[('ARIMA',1)]['R2_hi'])})",
     f"{f2(P[('ARIMA',1)]['MAE'])} ({f2(P[('ARIMA',1)]['MAE_lo'])}–{f2(P[('ARIMA',1)]['MAE_hi'])})"],
], widths=[4.6, 2.6, 2.6, 3.6, 3.4])

para(doc, "Summary of the main changes", bold=True, size=12)
for t in [
    "Title, Abstract and terminology now refer to reported neonatal death counts (no denominator was available).",
    "Introduction rewritten around the public health need (population-level surveillance where individual data "
    "are unavailable); redundancy with Related Work removed; novelty claims moderated; objectives aligned with "
    "what the study evaluates.",
    "New data-quality assessment (Section 3.3, Section 4.1, Fig 3B, S1 Table): completeness by year and district, "
    "explicit zeros, weeks without any report, outlier screening.",
    "Corrected, strictly past-only feature definitions with exact formulas (Section 3.5, Table 2); eight inputs.",
    "Exact chronological split (training targets 26 February 2018–24 October 2022, 244 weeks; test 31 October "
    "2022–25 December 2023, 61 weeks); forward-chaining cross-validation with fold dates (S2 Table); no "
    "standardisation (justified); corrected pipeline figure (Fig 2).",
    "Six conventional benchmarks (naive, seasonal naive, moving average, exponential smoothing, ARIMA, negative "
    "binomial regression) (Section 3.8, Table 4).",
    "Performance by horizon (1–13 weeks) with recursive forecasts (Fig 6, Fig 7, S3 Table); block-bootstrap "
    "confidence intervals; Diebold–Mariano tests (S4 Table); prediction intervals and their coverage (S5 Table).",
    "Quantitative alert evaluation: alerts issued, correct alerts, false alarms, missed alerts, sensitivity, "
    "specificity, PPV and NPV (Table 5; all models and thresholds in S18 Table).",
    "Five-year deterministic forecasts replaced by 2024–2025 Monte Carlo simulations with uncertainty "
    "(Fig 8; 2024–2028 in S2 Fig) interpreted cautiously.",
    "Sensitivity analyses (S7 Table), permutation importance (S1 Fig), TRIPOD+AI checklist (S1 Checklist).",
    "New covariate sensitivity analysis (S9 Table): lagged monthly malaria cases (DHIS-Minsante-CM) and regional "
    "climate variables (CHIRPS v3 rainfall; ERA5-Land temperature, humidity and soil water) did not make the "
    "gradient boosting models better than the moving average.",
    "New district-level analyses (Section 3.11, Section 4.8, Fig 9, Table 6, S10–S13 Tables): concentration of "
    "reported deaths (four districts, 63%), hierarchical bottom-up forecasting, a district monitoring rule "
    "(unusually high months and unexpected silences), and the identification of a probable reporting interruption "
    "in the largest district (Maroua 2) from May 2023, with a sensitivity analysis excluding it.",
    "New external temporal validation on 2024–2025 (104 weeks never used for development; Section 3.12, Section "
    "4.9, Table 7, Fig 10, S14–S17 Tables) with models frozen at the end of 2023, as requested by Reviewer 2 "
    "(comment 15), with a sensitivity analysis re-training the models on 2018–2024 and evaluating them on 2025 "
    "(S19 Table).",
    "Figure 1 redrawn from official boundaries (OCHA COD-AB, Natural Earth); the previous map contained "
    "inaccuracies (duplicated district numbers, Central African Republic shown as a neighbouring country).",
    "Discussion, public health implications and limitations rewritten; claims of operational readiness removed.",
    "Full proofreading: a factual error was corrected (the Far North borders Nigeria and Chad, not the Central "
    "African Republic); the reference list was checked (author name of reference 18, URL of reference 4 now "
    "pointing to the neonatal indicator, DOI formats; all references are now cited in the text); cross-references, "
    "numbers and terminology were harmonised.",
    "Declarations updated (CRediT contributions, ORCID iDs, funding and competing-interest statements in PLOS "
    "wording, Data Availability with public deposition of the data and code).",
]:
    doc.add_paragraph(t, style="List Bullet")

# --------------------------------------------------------------- editor
para(doc, "Journal requirements", bold=True, size=13)
comment(doc, "Requirement 1.", "Please provide a/amend your detailed Financial Disclosure statement. [...] If you did "
        "not receive any funding for this study, please simply state: “The authors received no specific funding "
        "for this work.”")
response(doc, "The Funding statement has been amended accordingly.",
         "Declarations – Funding: “The authors received no specific funding for this work.” We will enter the same "
         "wording in the online submission form.")
comment(doc, "Requirement 2.", "All PLOS journals now require all data underlying the findings described in their "
        "manuscript to be freely available [...].")
response(doc, "The data underlying all findings are aggregated weekly counts of reported neonatal deaths for each of "
         "the 32 health districts (417 weeks × 32 districts, 2018–2025). They contain no individual-level or identifiable "
         "information, so no exemption is required. The complete dataset is now provided as Supporting "
         "Information (S1 Data, CSV) and is deposited, together with the complete analysis code, in a public "
         "repository.",
         "Data Availability Statement: “All data underlying the findings are aggregated weekly counts of reported "
         "neonatal deaths by health district, which contain no individual-level or identifiable information. The "
         "complete dataset is provided as Supporting Information (S1 Data) and, together with the full analysis "
         "code needed to reproduce all tables and figures, is publicly available at "
         "https://github.com/2zalab/Neonatal-Mortality-Far-North-Cameroon. The data were originally extracted from "
         "the DHIS-Minsante-CM platform (https://dhis-minsante-cm.org), administered by the Cameroon Ministry of "
         "Public Health, with access facilitated by the Regional Health Delegation of Maroua. The monthly malaria "
         "series (DHIS-Minsante-CM) and the regional climate series derived from CHIRPS v3 and ERA5-Land (both "
         "openly licensed), with the extraction script, are available in the same repository. The 2024–2025 counts "
         "used for external validation (extract of 9 November 2026) are included in S1 Data.”")
comment(doc, "ORCID.", "We encourage all coauthors to register for an ORCID iD and use it as well.")
response(doc, "All authors have ORCID iDs, now listed on the title page: Isaac Touza 0009-0003-6288-9458; Faraï "
         "Lossou Raihana 0009-0000-2599-9584; Guidedi Kaladzavi 0000-0002-8414-214X. The co-authors will verify "
         "their iDs in Editorial Manager. We also corrected the spelling and order of the co-authors’ names "
         "(Faraï Lossou Raihana; Guidedi Kaladzavi).")
ROLES = [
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
para(doc, "**Author contributions (submission form).** The Author Contributions section of the manuscript has "
     "been rewritten with the CRediT taxonomy, and the online submission form will be updated with exactly the "
     "same roles:")
for role, names in ROLES:
    para(doc, f"**{role}:** {names}.", indent=0.8)
comment(doc, "Suggested citations.", "If the reviewer comments include a recommendation to cite specific previously "
        "published works, please review and evaluate these publications [...].")
response(doc, "Reviewer 2 referred to previous applications of gradient boosting to neonatal mortality in Ethiopia and "
         "other sub-Saharan African settings. These studies (Mengstie & Telake [11]; Lumumba et al. [14]; Mokoena "
         "et al. [15]; Abdulkarim et al. [16]) were already cited; they are now explicitly acknowledged when "
         "positioning the study (Sections 1 and 2). We added references on forecasting methodology, leakage, "
         "temporal cross-validation, forecast evaluation, MPDSR, outbreak detection, routine information "
         "systems and TRIPOD+AI [30–41], and the data sources of the new covariate analysis (CHIRPS [42], "
         "ERA5-Land [43]). The whole reference list was checked and corrected where needed (references 4, 13, 18 "
         "and 27); previously uncited references (8, 24 and 26) are now cited in the text.")

# --------------------------------------------------------------- reviewer 1
para(doc, "Reviewer #1", bold=True, size=13)
R1 = [
    ("Overall recommendation.",
     "The manuscript makes an interesting methodological contribution [...]. However, the paper remains overly "
     "focused on algorithmic performance and does not sufficiently articulate its broader public health "
     "contribution. [...] clarify the added value of this approach for neonatal surveillance, preparedness, and "
     "resource allocation in low-resource settings [...] a stronger epidemiological and public health "
     "interpretation of the findings and a reduced emphasis on performance metrics alone.",
     "We agree and have reorganised the manuscript around the public health question: can routinely reported "
     "aggregated counts support surveillance and planning where individual-level data are unavailable? The "
     "Introduction now explains the surveillance need, the Results include a data-quality assessment and an "
     "evaluation of alerts in terms meaningful for managers (correct alerts, false alarms, missed alerts), and "
     "the Discussion interprets the findings epidemiologically (reporting artefacts, absence of denominators, "
     "absence of causal interpretation) and in terms of what health managers can realistically do with these "
     "data (Section 5.3). To test whether contextual information changes the picture, we also added lagged monthly "
     "malaria cases and regional climate variables (rainfall, temperature, humidity, soil water) as covariates; "
     "they did not improve forecasts beyond a simple moving average (Section 4.7, S9 Table). Overall, "
     "as explained in the preliminary note, the corrected analysis shows that the "
     "algorithms add no value over simple baselines; the public health message is accordingly that routine "
     "counts are best used for monitoring against transparent baselines, and that improving data completeness "
     "and adding denominators are prerequisites for forecasting.",
     "Abstract; Section 1 (paragraphs 4–7); Sections 4.1, 4.6, 4.8 and 4.9; Sections 5.1 and 5.3; Conclusion."),
    ("Major comment 1 (Introduction).",
     "Why is predicting neonatal mortality at the population level important for health system decision-making? "
     "What specific surveillance gap does this approach address? How could such predictions realistically inform "
     "prevention strategies?",
     "A new paragraph answers these three questions. Population-level forecasts could (i) provide an expected "
     "baseline against which unusually high weeks are flagged, as in prospective outbreak detection; (ii) support "
     "the anticipatory allocation of staff and newborn-care commodities; and (iii) reveal reporting anomalies "
     "requiring verification. The gap is the absence of a forward-looking use of the weekly HMIS counts, which "
     "are currently reviewed retrospectively, while MPDSR focuses on the review of individual deaths. Prevention "
     "would be informed indirectly, by triggering data verification, MPDSR reviews and supportive supervision "
     "in facilities concerned by unusual weeks. In light of the corrected results, Section 5.3 now explains that "
     "this role can currently be fulfilled by simple baselines rather than ML forecasts. To illustrate this "
     "surveillance use concretely, we added a district monitoring rule (expected count from the previous 12 months "
     "with a negative binomial upper bound) that flags unusually high district-months for verification and death "
     "review, and unexpected silences for data verification (Section 4.8, Fig 9B, S12 Table).",
     "Section 1, paragraph “Population-level forecasting addresses a different and complementary public health "
     "need…”; Sections 3.11, 4.8 and 5.3."),
    ("Major comment 2 (repetition).",
     "Several concepts are repeated between the Introduction and the Related Work section [limitations of "
     "classical statistical models; limitations of individual-level prediction approaches; advantages of machine "
     "learning approaches].",
     "The Introduction no longer reviews individual studies and the advantages of ML (this is done once, in "
     "Section 2); the description of classical models has been rewritten (see also Reviewer 2, comment 8) and "
     "removed from Section 2; the individual- vs population-level distinction is presented once in the "
     "Introduction and only referred to in Section 2.",
     "Section 1, paragraphs 4–6 rewritten; Section 2, first and last paragraphs shortened."),
    ("Major comment 3 (unmet public health need).",
     "The current gap is mainly framed as the lack of machine learning-based time-series prediction using "
     "aggregated HMIS data. However, the manuscript should better articulate the unmet public health need [...] "
     "especially in settings where individual-level clinical information is unavailable.",
     "The gap is now framed as a public health need (anticipatory, population-level information in settings "
     "where only aggregated counts exist) rather than as a methodological niche. The text emphasises that the "
     "relevant question for managers is “how many deaths should the region expect and is the current week "
     "unusual?”, and that whether routine counts can answer it better than simple methods is unknown.",
     "Section 1, paragraphs 6–7; Section 2, last paragraph."),
    ("Major comment 4 (contributions and claims).",
     "The final paragraph of the Introduction presents several contributions, including operational deployment "
     "and health system integration. [...] Claims regarding operational implementation and health system impact "
     "should be moderated unless they are directly evaluated.",
     "The list of contributions has been replaced by a concise statement of the primary and secondary objectives, "
     "and we state explicitly that operational deployment and impact on decision-making were not evaluated. The "
     "hypothesis of R² > 75% was removed. Claims of DHIS2-ready deployment have been removed from the Abstract, "
     "Discussion and Conclusion.",
     "Section 1, last paragraph; Abstract; Section 5.3; Conclusion."),
    ("Major comment 5 (HMIS data quality).",
     "The authors should provide additional information on the quality and completeness of the HMIS data [...] "
     "completeness of weekly reporting; missing weeks or delayed reporting; inconsistencies across health "
     "districts; quality control procedures applied before analysis.",
     "We added a pre-specified data-quality assessment. The series has no missing or duplicated weeks, but "
     f"completeness changed markedly: the proportion of district-weeks with a value entered was "
     f"{cy[2018]['pct_cells_with_value']:.1f}% in 2018, {cy[2019]['pct_cells_with_value']:.1f}% in 2019, "
     f"{cy[2020]['pct_cells_with_value']:.1f}% in 2020, {cy[2021]['pct_cells_with_value']:.1f}% in 2021, "
     f"{cy[2022]['pct_cells_with_value']:.1f}% in 2022 and {cy[2023]['pct_cells_with_value']:.1f}% in 2023; only "
     f"{cy[2018]['districts_ever_reporting']:.0f} districts reported in 2018 and explicit zeros became the norm "
     "only in 2021. Because DHIS2 stores zeros only when entered, empty district-weeks cannot be classified as "
     "true zeros or missing reports. Timeliness metadata were not available in the extract, so delayed "
     "reporting could not be quantified; this is stated as a limitation. District-level completeness is given in "
     "S1 Table and shown weekly in Fig 3B. Quality-control steps (continuity of weeks, implausible values, "
     "outlier screening with a modified z-score) are described. Importantly, these findings changed the "
     "interpretation of the series: the increase in counts from 2018 to 2020 coincides with the expansion of "
     "reporting and cannot be interpreted as an increase in mortality. Sensitivity analyses restricting the "
     "training data to 2019 onwards or to 2021 onwards are reported (S7 Table). We also examined the 32 district "
     "series (new Section 4.8, Fig 9, S10 Table): 86% of district-weeks recorded no death, four districts accounted "
     "for 63% of reported deaths, two districts reported none over 30 months, and the largest district (Maroua 2) "
     "reported no death from May 2023 (36 deaths in 2023 vs. 173 in 2022) while entering zeros every week, which "
     f"points to a reporting interruption; the 2024–2025 extract confirmed it ({EV['maroua2_annual']['2024']:.0f} "
     f"deaths in 2024) and showed that reporting resumed in 2025 ({EV['maroua2_annual']['2025']:.0f} deaths). This interruption explains most of the apparent 2023 decrease in "
     "regional counts; excluding Maroua 2 did not change the model comparison (S13 Table).",
     "New Section 3.3 (Data Quality Assessment); new Sections 4.1 and 4.8; Figs 3B and 9; S1, S10 and S13 Tables; "
     "Sections 5.1, 5.3 and 5.4."),
    ("Major comment 6 (validation and temporal leakage).",
     "Standard cross-validation approaches may underestimate prediction error in time-series settings [...]. The "
     "authors should better justify the 80/20 training-test split and clarify how the 5-fold cross-validation "
     "[...] accounted for temporal dependence. The possibility of temporal leakage should be explicitly "
     "addressed, particularly in Lines 208–212 and 251–257.",
     "We thank the Reviewer for this comment, which led to the discovery of the leakage described in the "
     "preliminary note. (1) The chronological 80/20 split is justified as reproducing real-time use (a model "
     "trained on the past forecasts the future) while keeping a test period long enough (61 weeks, more than one "
     "annual cycle) for evaluation; the test period is never used for tuning, thresholds or interval "
     "calibration. (2) The original cross-validation (GridSearchCV with cv = 5, i.e., non-shuffled K-fold) did not "
     "respect temporal order; it has been replaced by forward-chaining cross-validation (TimeSeriesSplit, five "
     "folds, each validating on the 40 weeks following its training window; dates in S2 Table). (3) Two sources "
     "of leakage were addressed: the rolling means, which included the target week, are now lagged; the "
     "intermediate observations are never used in multi-step forecasts. Automated tests in the repository "
     "check that changing y_t does not change any predictor of week t.",
     "Sections 3.5, 3.6 and 3.9; S2 Table; S7 Table (reproduction of the original specification)."),
    ("Major comment 7 (evaluation dataset).",
     "The authors should specify: the exact temporal period included in the test set; the number of "
     "observations used for evaluation; whether all performance metrics were calculated only on the held-out "
     "period.",
     f"The test set covers {SP['n_test']} weeks, from the week starting 31 October 2022 to the week starting 25 "
     "December 2023; the training set covers 244 target weeks from 26 February 2018 to 24 October 2022 (the "
     "first eight weeks of 2018 were used only to initialise lags). All reported performance metrics, alert "
     "statistics and interval coverages were computed exclusively on the held-out test weeks; Table 3 now "
     "describes the training and test periods separately. In addition, an external temporal validation on "
     f"{EV['n_validation_weeks']} weeks of 2024–2025 (1 January 2024–22 December 2025), never used for development, "
     "is reported separately (Section 4.9, Table 7).",
     "Sections 3.6, 3.10 and 3.12; Table 3; Tables 4, 5 and 7."),
    ("Major comment 8 (“clinically meaningful precision”).",
     "The statement that the RMSE represents “clinically meaningful precision” appears too strong given the "
     "limited number of observations, the possible prediction errors during extreme mortality periods, and the "
     "absence of external validation.",
     "We agree; the statement has been removed. We now report bootstrap confidence intervals, the distribution "
     "of errors (proportion of weeks with an absolute error of at most two deaths; maximum error) and the "
     "comparison with benchmarks, and we emphasise that errors are largest in high-count weeks.",
     "Section 4.3; Table 4."),
    ("Major comment 9 (early-warning capability).",
     "The authors should provide a quantitative evaluation of: detection of high-mortality periods; false "
     "alarms; missed alerts; predictive value of the proposed threshold.",
     "We added this evaluation (Table 5). The threshold is now defined as the 90th percentile of training-period "
     "counts only (12.9, i.e., ≥ 13 deaths/week) to avoid using test information. Four test weeks reached it. No "
     "model’s point forecast correctly anticipated any of them at horizons of 1–4 weeks; using the upper bound of "
     "the 80% prediction interval detected them but generated alerts in almost every week (PPV ≤ 10%). At a lower "
     f"75th-percentile tier (10 deaths, 12 test weeks), the moving average anticipated "
     f"{AL[(MA,'point forecast >= P75 (tier-1 alert)',1)]['TP']} weeks and the tuned XGBoost and LightGBM "
     f"{AL[(XG,'point forecast >= P75 (tier-1 alert)',1)]['TP']} and {AL[(LG,'point forecast >= P75 (tier-1 alert)',1)]['TP']}. "
     f"In the external validation on 2024–2025, no machine-learning model anticipated any of the {EV['n_alert_weeks']} "
     f"alert weeks, whereas the moving average anticipated {ma['alert_TP']} with {ma['alert_FP']} false alarms "
     "(Table 7). Results for all models, horizons and thresholds are given in S18 Table. "
     "The claim of an early-warning capability “2–3 weeks in advance” has been withdrawn.",
     "Sections 3.10, 4.6 and 4.9; Tables 5 and 7; S18 Table; Sections 5.1, 5.3 and Conclusion."),
    ("Major comment 10 (projections).",
     "Given the limited historical period and the possibility of structural changes [...] these projections "
     "should either include uncertainty estimates or be interpreted more cautiously.",
     "Both. The deterministic five-year forecasts (which also contained an artificial random perturbation in "
     "the original code) were replaced by 1,000 Monte Carlo recursive simulations for 2024–2025 with "
     "bootstrapped forecast errors, shown with 80% and 95% simulation intervals (Fig 8); the 2024–2028 "
     "simulations are relegated to S2 Fig and S8 Table. The text states that these projections essentially "
     "restate the recent level with wide uncertainty, that they cannot anticipate structural changes "
     "(epidemics, climate shocks, insecurity, health-system disruptions or reporting changes) and that they "
     "should not inform long-term strategic decisions. Comparing these simulations with the 2024–2025 observations "
     "(Section 4.9, Fig 10B) showed that their 95% intervals contained the observed annual totals and 96–100% of "
     "weekly counts, but were too wide to be informative.",
     "Sections 3.10, 4.6 and 5.3 (Policy implications); Fig 8; S2 Fig; S8 Table."),
    ("Major comment 11 (determinants).",
     "The authors should clarify that the model identifies temporal patterns associated with mortality "
     "fluctuations but does not explain causal mechanisms.",
     "This clarification has been added; references to “determinants” have been removed and the "
     "permutation-importance results are explicitly described as statistical associations with past counts. To "
     "explore whether plausible contextual drivers carry predictive information, we added lagged monthly malaria "
     "cases and regional climate variables as covariates (Section 3.10, S9 Table); their monthly correlations with "
     "reported neonatal deaths were weak (|r| ≤ 0.24) and they did not improve the forecasts. This sensitivity "
     "analysis remains predictive, not causal.",
     "Sections 3.10, 4.7 and 5.1; Limitations; S9 Table."),
    ("Major comment 12 (operational readiness).",
     "The authors should acknowledge that: prospective validation is needed; external validation is required; "
     "the impact on decision-making remains unknown.",
     "Agreed. The manuscript no longer presents the framework as an operational early-warning system, and these "
     "three points are stated explicitly in the Introduction (scope), Discussion, Limitations, Recommendations "
     "and Conclusion. In addition, we performed an external temporal validation on 2024–2025 with models frozen "
     "at the end of 2023 (Sections 3.12 and 4.9; see Reviewer 2, comment 15); prospective real-time use, external "
     "validation in other regions and the impact on decision-making remain to be evaluated.",
     "Section 1 (last paragraph); Sections 5.3–5.5; Conclusion."),
    ("Major comment 13 (comparisons with AUC-based studies).",
     "Comparisons with previous studies using AUC metrics and individual-level datasets are difficult [...]. The "
     "authors should avoid implying superiority and instead emphasise methodological complementarity "
     "(Lines 387–396 and 401–404).",
     "The section has been rewritten: we state that AUC and R²/MAE are not comparable, that we do not claim "
     "superiority, and that individual-level and population-level approaches are complementary. The sentence "
     "“Our results are contextually superior…” was deleted.",
     "Section 5.2."),
    ("Major comment 14 (limitations).",
     "The limitations section appropriately identifies several issues, but these limitations should play a "
     "stronger role in the interpretation of the findings [small sample size; lack of external validation; HMIS "
     "data quality limitations; absence of uncertainty estimates].",
     "The Limitations section now opens with the small sample and small number of alert events, followed by "
     "HMIS data quality, the absence of a denominator, the limited covariates and spatial information, the "
     "limited external validation (2024–2025 only, same region; no prospective real-time evaluation), and the "
     "limits of the uncertainty estimates (under-coverage of prediction intervals in the test period, although "
     "they were well calibrated in 2024–2025), and the covariate limitation now refers to the new sensitivity analysis with "
     "malaria and climate covariates (S9 Table), which did not change the conclusions. These limitations are also used in the interpretation of the findings "
     "(Sections 4.1, 4.6, 5.1) and are reflected in the Abstract and Conclusion. Uncertainty estimates are now "
     "reported for all metrics (bootstrap CIs), forecasts (prediction intervals) and projections.",
     "Sections 5.1 and 5.4; Abstract; Conclusion."),
]
for lbl, c, rtext, ch in R1:
    comment(doc, lbl, c)
    response(doc, rtext, ch)

# --------------------------------------------------------------- reviewer 2
para(doc, "Reviewer #2", bold=True, size=13)
comment(doc, "General comment.", "This manuscript addresses a relevant public health question [...] several "
        "methodological and interpretative issues should be addressed [...] time-series validation strategy, "
        "feature construction, long-term forecasting, and interpretation of the proposed alert threshold [...]. "
        "I would recommend major revision.")
response(doc, "We are grateful for this detailed review. Each issue raised has been addressed with additional "
         "analyses. As detailed in the preliminary note, the questions on feature construction (comment 11) and "
         "cross-validation (comment 13) revealed target leakage in the original analysis; the corrected "
         "analysis changes the main conclusions.")
R2 = [
    ("Minor 1 (novelty).",
     "I would also recommend that the authors moderate the claims regarding the novelty of the study [...] "
     "similar machine-learning approaches [...] in Ethiopia and other sub-Saharan African settings have already "
     "applied gradient-boosting and ensemble machine-learning approaches, including LightGBM and XGBoost. The "
     "novelty of the study lies specifically in the use of aggregated weekly HMIS data for population-level "
     "time-series forecasting?",
     "Yes, exactly. Claims such as “the first application” and “novel” have been removed, and we now state that "
     "gradient boosting has already been applied to neonatal mortality in Ethiopia, Kenya and Zambia [11,14–16], "
     "and that the contribution lies in the use of aggregated weekly HMIS counts for population-level forecasting "
     "evaluated with temporal validation against benchmarks.",
     "Section 1 (paragraph 5); Section 2 (last paragraph)."),
    ("Minor 2 (number of features).",
     "Abstract, line 17: The manuscript stated nine temporal features were used, based on the table 2 I count "
     "eight predictors if the outcome (Region) is excluded.",
     "Thank you. The original model used nine inputs, including the day of the month, which was omitted from "
     "Table 2, whereas the target (Region) was wrongly listed. The day of the month carries no information for "
     "Monday-indexed weekly data and was removed; the revised models use exactly eight inputs (year, month, ISO "
     "week, Lag1–Lag3, lagged RM4 and RM8), all listed in the revised Table 2 with their definitions; the "
     "target is described separately.",
     "Abstract; Section 3.5; Table 2."),
    ("Minor 3 (study period).",
     "Lines 94–95: The manuscript refers to a five-years range from 2018–2023, but this actually corresponds to 6 "
     "years.",
     "Correct: the study period comprises six complete calendar years (ISO week 1 of 2018, starting 1 January "
     "2018, to the week starting 25 December 2023; 313 weeks). “Five years” has been corrected throughout.",
     "Abstract; Sections 1 and 3.2."),
    ("Minor 4 (Figure 3 caption).",
     "The figure caption indicates the time frame from 2018 to 2024 however the text stated that the data from "
     "2024 were removed.",
     "Corrected: the caption now reads 2018–2023. Figure 3 shows only the development data; the 2024–2025 data "
     "obtained later are used solely for the external temporal validation (Section 4.9, Figure 10). Figure 3 has also been redrawn with "
     "dated axes, the test period, and a new panel on reporting completeness.",
     "Figure 3 and caption."),
    ("Minor 5 (RMSE interpretation).",
     "The statement that an RMSE of 1.73 deaths/week means that predictions “deviate from observed values by "
     "fewer than 2 neonatal deaths per week” is unclear [...].",
     "We agree that this interpretation was incorrect: the RMSE is a quadratic mean and does not bound individual "
     "errors. The sentence has been removed. We now state this explicitly and report, in addition, the "
     "proportion of weeks with an absolute error of at most two deaths and the maximum error (e.g., for "
     f"LightGBM at one week: {P[(LG,1)]['pct_abs_err_le2']:.0f}% of weeks within two deaths; maximum error "
     f"{P[(LG,1)]['MaxAE']:.0f} deaths). (The value 1.73 itself resulted from the leakage described above.)",
     "Section 4.3."),
    ("Minor 6 (Figure 7 reference).",
     "Line 330: “Figure 7 demonstrates that LightGBM…”, while Figure 7 appears to present XGBoost predictions.",
     "Thank you; this was an error (the sentence referred to the former Figure 10). The test-period figures have "
     "been merged into a single new Figure 6 showing observed values, XGBoost, LightGBM and the seasonal naive "
     "benchmark at one- and four-week horizons, and all figure references were checked.",
     "Section 4.5; Figure 6."),
    ("Minor 7 (reactivity vs. stability).",
     "The text at Lines 355–356 is inconsistent with what is shown in the figure 10 and the table 5. XGBoost "
     "appears more reactive to short-term fluctuations, while LightGBM appears smoother and more stable.",
     "The Reviewer is right; the row “Prediction stability” of the former Table 5 had the two models inverted. "
     "The revised text consistently describes XGBoost as more reactive and LightGBM as smoother and more stable "
     "(Sections 4.5 and 4.7). The former multi-dimensional Table 5, whose qualitative entries (memory usage, "
     "retraining frequency) were not measured, has been removed and replaced by measured quantities.",
     "Sections 4.5 and 4.7."),
    ("Minor 8 (logistic regression and Cox models).",
     "Lines 60–65: The statement that logistic regression and Cox models “assume linear relationships” and mainly "
     "provide retrospective analyses seems too restrictive. [...] The main distinction here seems rather to be "
     "that the present study uses an aggregated temporal count series instead of individual-level observations "
     "with covariates.",
     "We fully agree and have rewritten this paragraph accordingly: these models can include non-linear terms, "
     "transformations and interactions and are used for prediction; the relevant distinction is the unit of "
     "analysis (aggregated count series vs individual records). Consistently, a conventional count regression "
     "model (negative binomial regression with non-linear inputs) is now included among the benchmarks.",
     "Section 1, paragraph 4; Section 2, paragraph 1; Section 3.8."),
    ("Major 9 (abstract vs results; threshold vs figure axes).",
     "The abstract states that future peaks may reach approximately 30 deaths/week, while the forecasts shown in "
     "Figures 8 and 9 appear substantially lower. In addition, the text refers to confirmation of the threshold "
     "of 12 deaths/week, while the axes in these figures stop at approximately 4.5 and 6.25 deaths/week.",
     "The Reviewer identified real inconsistencies. The value of 30 deaths/week was the historical maximum "
     "(week of 18 November 2019), not a forecast, and was wrongly presented as a projected peak; the original "
     "forecasts never approached the 12-death threshold, so the statement that the threshold was “confirmed” in "
     "the forecasts was unfounded. These statements have been removed. The revised Figure 8 shows the simulated "
     "2024–2025 trajectories on the same scale as the observed data, with 80% and 95% simulation intervals and "
     "the alert threshold, and the alert threshold is now evaluated quantitatively on the test period (Table 5).",
     "Abstract; Section 4.6; Figure 8; Table 5."),
    ("Major 10 (counts vs. rates).",
     "The outcome appears to be the weekly reported number of neonatal deaths, rather than a neonatal mortality "
     "rate [...] the manuscript should consistently refer to reported neonatal death counts.",
     "Correct: no denominator was available. The title, Abstract, Methods, Results and Discussion now refer "
     "consistently to “reported neonatal deaths” or “reported neonatal death counts”; Section 3.2 explains that "
     "live births were not available, and the absence of a denominator is discussed as a limitation and as a "
     "data-system recommendation.",
     "Title; Abstract; Section 3.2; Sections 5.3–5.5."),
    ("Major 11 (rolling mean formula).",
     "For the 4-week and 8-week rolling mean variables, it is not clear to me whether the value for the week "
     "being predicted was excluded. Could the authors provide the exact formula used [...]?",
     "We are particularly grateful for this question. In the original code the value of the predicted week was "
     "included (RM4_t = (y_t + y_{t−1} + y_{t−2} + y_{t−3})/4), which constituted target leakage and explains "
     f"the originally reported performance (reproduced R² = {lx['R2']:.2f} for XGBoost; S7 Table). The revised "
     "features exclude the predicted week: RM4_t = (y_{t−1} + y_{t−2} + y_{t−3} + y_{t−4})/4 and RM8_t = "
     "(1/8)·Σ_{k=1..8} y_{t−k}. The exact formulas are given in Section 3.5 and Table 2, and an automated test "
     "verifies that no predictor of week t depends on y_t. All results were recomputed.",
     "Section 3.5; Table 2; Sections 4.3 and 5.1; S7 Table."),
    ("Major 12 (Z-score standardisation).",
     "How the mean and standard deviation used for Z-score standardization were calculated? [...] Figure 2 seems "
     "to place normalization before the train/test split [...] given that XGBoost and LightGBM are tree-based "
     "methods, could the authors justify why standardization was needed?",
     "In the original code, the scaler was fitted on the training data only and applied to the test data, but "
     "the scaled matrices were in fact not used to fit the models; the original Figure 2 was therefore "
     "inaccurate. As the Reviewer notes, standardisation is unnecessary for tree-based models (they are invariant "
     "to monotone transformations of inputs); it is not used in the revised analysis, and Figure 2 has been "
     "redrawn to reflect the actual pipeline.",
     "Section 3.6; Figure 2."),
    ("Major 13 (cross-validation splitter).",
     "What splitter was used for the 5-fold cross-validation in GridSearchCV? Could the authors provide the time "
     "frame included in each training and validation fold [...]?",
     "The original analysis used GridSearchCV with cv = 5, i.e., a non-shuffled standard K-fold, in which later "
     "weeks could indeed be used for training while earlier weeks were used for validation. The revised "
     "analysis uses TimeSeriesSplit (five forward-chaining folds): fold k trains on all weeks from 26 February "
     "2018 to its cut-off and validates on the next 40 weeks (fold 1: training to 24 December 2018, validation "
     "31 December 2018–30 September 2019; …; fold 5: training to 17 January 2022, validation 24 January–24 "
     "October 2022). The dates and sizes of all folds are listed in S2 Table.",
     "Section 3.9; S2 Table."),
    ("Major 14 (performance by horizon).",
     "Could the authors provide performance by forecast horizon, for example at 1, 2 and 3 weeks ahead? Ideally, "
     "this should be evaluated without using the observed values of the intermediate weeks [...] I would suggest "
     "including uncertainty around these predictions.",
     "Done. All models now produce recursive forecasts for horizons of 1–13 weeks, in which predictions are fed "
     "back as lags and the observed values of intermediate weeks are never used; each horizon is evaluated on "
     f"the same {SP['n_test']} test weeks (Table 4 for h = 1 and 4, Figure 7 and S3 Table for all horizons). For "
     f"LightGBM, the MAE was {f2(P[(LG,1)]['MAE'])}, {f2(P[(LG,2)]['MAE'])}, {f2(P[(LG,3)]['MAE'])} and "
     f"{f2(P[(LG,4)]['MAE'])} deaths/week at 1, 2, 3 and 4 weeks. Uncertainty is reported as block-bootstrap "
     "95% CIs of the metrics and as horizon-specific 80%/95% prediction intervals calibrated on out-of-fold "
     "errors from the training period, whose empirical coverage on the test period is reported (S5 Table). "
     "These analyses showed that errors grow only slightly with the horizon because forecasts converge to a "
     "recent average level, and that the prediction intervals of the gradient boosting models under-cover.",
     "Sections 3.10, 4.5 and 4.6; Table 4; Figures 6–7; S3 and S5 Tables."),
    ("Major 15 (2024–2025 observed data).",
     "Since the manuscript is being reviewed in 2026 and the forecast begins in 2024, would it be possible to "
     "compare at least the 2024–2025 predictions with the observed data, if these data are available? [...] If "
     "the data are not available, I recommend stating it in the manuscript.",
     "Thank you for this valuable suggestion. We obtained a new DHIS-Minsante-CM extract (9 November 2026) "
     "covering 2018–2025; its 2018–2023 values are identical to those analysed. We used the 104 weeks of 2024–2025 "
     "as an external temporal validation: all models were refitted once on 2018–2023 with the previously selected "
     "hyperparameters and then frozen (no re-tuning), and recursive forecasts at 1–4 weeks were produced from each "
     "origin using only the data available at that origin. Note that from 2024 neonatal deaths are recorded as two "
     "data elements (early and late), which we summed. Results: all models performed similarly "
     f"(one-week MAE {f2(et['MAE'])} for exponential smoothing, {f2(bu['MAE'])} for the bottom-up LightGBM, "
     f"{f2(lg['MAE'])} for LightGBM, {f2(ma['MAE'])} for the moving average, {f2(xg['MAE'])} for XGBoost; R² ≤ 0.07); "
     f"no machine-learning model anticipated any of the {EV['n_alert_weeks']} alert weeks; prediction intervals were "
     f"well calibrated (80% coverage {CE[('LightGBM (tuned)',1,0.8)]['coverage_pct']:.0f}% for LightGBM); and the "
     "trajectories simulated from the end of 2023 contained the observed annual totals "
     f"(2024: {EV['annual_observed']['2024']:.0f} vs. simulated medians {SIM[('XGBoost (tuned)',2024)]['simulated_median_total']:.0f} "
     f"and {SIM[('LightGBM (tuned)',2024)]['simulated_median_total']:.0f}; 2025: {EV['annual_observed']['2025']:.0f} vs. "
     f"{SIM[('XGBoost (tuned)',2025)]['simulated_median_total']:.0f} and {SIM[('LightGBM (tuned)',2025)]['simulated_median_total']:.0f}), "
     "although their intervals were too wide to be useful for planning. The new data also confirmed the reporting "
     f"interruption in Maroua 2 ({EV['maroua2_annual']['2024']:.0f} deaths in 2024, {EV['maroua2_annual']['2025']:.0f} "
     "in 2025) and revealed an outlying week (27 October 2025, 62 deaths, 36 in Koza) that is flagged for "
     "verification; results without that week are also reported. In an additional sensitivity analysis "
     "reproducing annual re-training, models re-trained and re-tuned on 2018–2024 and evaluated on 2025 did not "
     "perform better: one-week MAE "
     f"{f2(RR[('Region: re-trained on 2018–2024','LightGBM',1)]['MAE'])} for LightGBM, "
     f"{f2(RR[('Region: re-trained on 2018–2024','XGBoost',1)]['MAE'])} for XGBoost and "
     f"{f2(RR[('Region: re-trained on 2018–2024','Bottom-up global LightGBM',1)]['MAE'])} for the bottom-up LightGBM, "
     f"versus {f2(RR[('Region: re-trained on 2018–2024','ETS',1)]['MAE'])} for exponential smoothing (S19 Table).",
     "New Sections 3.12 and 4.9; Table 7; Figure 10; S14–S17 and S19 Tables; Sections 3.4, 4.1, 4.6, 5.1, 5.4, 5.5; "
     "Abstract and Conclusion."),
    ("Major 16 (conventional benchmarks).",
     "Could the authors include at least one conventional or simple time-series forecasting benchmark, such as "
     "ARIMA, exponential smoothing, or a seasonal naïve model?",
     "We included six benchmarks: naive, seasonal naive (52 weeks), 8-week moving average, exponential smoothing "
     "(selected by AIC), ARIMA with optional Fourier seasonal terms (selected by AICc: ARIMA(3,1,1)) and negative "
     "binomial count regression. This comparison was decisive: the 8-week moving average "
     f"(one-week MAE {f2(P[(MA,1)]['MAE'])}), exponential smoothing ({f2(P[('ETS',1)]['MAE'])}) and ARIMA "
     f"({f2(P[('ARIMA',1)]['MAE'])}) were more accurate than LightGBM ({f2(P[(LG,1)]['MAE'])}) and XGBoost "
     f"({f2(P[(XG,1)]['MAE'])}); XGBoost was significantly worse than the moving average and ARIMA "
     "(Diebold–Mariano tests, S4 Table), and the 8-week moving average was the most accurate model at 11 of 13 "
     "horizons. Only the seasonal naive forecast (and, from four weeks onwards, the negative binomial "
     "regression) was worse than both gradient boosting models. In an additional sensitivity analysis, adding "
     "lagged monthly malaria cases and climate covariates (CHIRPS v3 rainfall; ERA5-Land temperature, humidity and "
     f"soil water) did not change this result: the best covariate-augmented model ({COB.replace(' (lag 2 mo)', '').replace(' (lag 1 mo)', '')}) "
     f"reached a one-week MAE of {f2(CO[(COB, 1)].MAE)}, still above the moving average ({f2(P[(MA,1)]['MAE'])}).",
     "Sections 3.8, 3.10 and 4.3–4.7; Table 4; Figure 7; S3, S4 and S9 Tables."),
]
for lbl, c, rtext, ch in R2:
    comment(doc, lbl, c)
    response(doc, rtext, ch)

para(doc, "Figures", bold=True, size=13)
para(doc, "All figures have been regenerated at 300 dpi in TIFF format (RGB, LZW compression, width ≤ 7.5 in) "
     "and will be checked with the PLOS NAAS tool before upload. Figure 1 was redrawn from official boundary data "
     "(OCHA COD-AB and Natural Earth), because the previous map contained inaccuracies (duplicated district "
     "numbers and the Central African Republic shown as a neighbouring country); health-district boundaries are "
     "not openly available, so districts are listed by department. Figures 2–10 are new or redrawn; former "
     "Figures 5, 9 and 10 were merged into Figures 4, 8 and 6, respectively.")
para(doc, "We thank the Editor and the Reviewers again for their time and for comments that substantially improved "
     "the rigour and honesty of this work.")
para(doc, "On behalf of all authors,")
para(doc, "Isaac Touza\nUniversity of Maroua, Cameroon\nisaac_touza@outlook.fr — ORCID 0009-0003-6288-9458")
OUT.mkdir(parents=True, exist_ok=True)
doc.save(OUT / "Response_to_Reviewers.docx")

# =========================================================================
# COVER LETTER
# =========================================================================
doc = base_doc()
para(doc, "Isaac Touza\nDepartment of Mathematics-Computer Science, Faculty of Science, University of Maroua\n"
     "Laboratoire de Recherche en Informatique (LARI), P.O. Box 46, Maroua, Cameroon\n"
     "isaac_touza@outlook.fr — ORCID 0009-0003-6288-9458")
para(doc, "Katrien G. Janin, PhD\nStaff Editor, PLOS Global Public Health")
para(doc, "Subject: Submission of revised manuscript PGPH-D-26-02192", bold=True)
para(doc, "Dear Dr. Janin,")
para(doc, "Please find enclosed the revised version of our manuscript, now entitled “Machine learning forecasting "
     "of weekly reported neonatal deaths from routine HMIS data in Far North Cameroon: a temporally validated "
     "comparison of XGBoost, LightGBM and conventional time-series benchmarks”, together with a point-by-point "
     "Response to Reviewers, a marked-up copy with tracked changes, a clean manuscript, the Supporting "
     "Information files and the figure files.")
para(doc, "We are grateful to the two Reviewers for their thorough and constructive comments. In addressing their "
     "questions on the construction of the rolling-mean features and on temporal cross-validation, we identified "
     "an error in our original analysis: the rolling means included the week being predicted, which introduced "
     "target leakage and explains the high accuracy (R² ≈ 0.80) reported in the first submission. We have "
     "corrected this error, replaced K-fold by forward-chaining cross-validation, evaluated forecasts at horizons "
     "of 1–13 weeks, added six conventional benchmarks, a data-quality assessment, uncertainty estimates and a "
     "quantitative evaluation of the alert threshold. We also tested, as a sensitivity analysis, whether lagged "
     "monthly malaria cases (DHIS-Minsante-CM) and regional climate covariates (CHIRPS v3 rainfall and ERA5-Land "
     "temperature, humidity and soil water) improve the forecasts. The corrected analysis shows that gradient "
     "boosting does not outperform simple statistical baselines, with or without these covariates, and cannot "
     "anticipate high-mortality weeks. New district-level analyses show that reported deaths are concentrated in "
     "four districts that include the regional capital and district hospital towns, and reveal a reporting "
     "interruption in the largest district from May 2023 to December 2024, confirmed by the 2024–2025 data, with direct implications for the use of these data. Finally, as suggested by Reviewer 2, we "
     "added an external temporal validation on 2024–2025 (104 new weeks) with models frozen at the end of 2023, "
     "which confirmed the main findings. The title, Abstract, Results, Discussion and Conclusion have been rewritten accordingly, and the "
     "correction is disclosed transparently in this letter and in the response to reviewers; the manuscript "
     "itself quantifies the effect of the leaky feature definition as a sensitivity analysis (S7 Table).")
para(doc, "We believe the revised article provides a useful and rigorous message for public health practitioners "
     "considering machine-learning tools for routine HMIS data in low-resource settings: the importance of data "
     "completeness and denominators, of temporal validation and of simple benchmarks, together with an open, "
     "reusable evaluation framework.")
para(doc, "In line with the journal requirements: (1) the Funding statement now reads “The authors received no "
     "specific funding for this work.”; (2) all data underlying the findings (aggregated, non-identifiable "
     "weekly counts by district) are provided as S1 Data and deposited, together with the malaria and climate "
     "covariate series and the full analysis code, at "
     "https://github.com/2zalab/Neonatal-Mortality-Far-North-Cameroon; no data-access exemption is therefore "
     "requested; (3) the ORCID iDs of all authors are listed on the title page. The authors declare no competing "
     "interests. The manuscript has not been published and is not under consideration elsewhere, and all "
     "authors have approved the revised version.")
para(doc, "Sincerely,")
para(doc, "Isaac Touza, on behalf of Faraï Lossou Raihana (ORCID 0009-0000-2599-9584, farailossouraihana@gmail.com) "
     "and Guidedi Kaladzavi (ORCID 0000-0002-8414-214X, kaladzavi@ymail.com)")
doc.save(OUT / "Cover_Letter_Revision1.docx")
print("letters written")
