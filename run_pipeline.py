#!/usr/bin/env python
"""Reproduce the main analysis (2018-2023 development data).

    pip install -r requirements.txt
    python run_pipeline.py          # main analysis only (~4 min)
    python run_pipeline.py --all    # main analysis + every additional analysis of the article

Outputs are written to results/ (tables as CSV, figures as PNG and TIFF, summaries as JSON).
"""
import argparse

from nnm_forecast.pipeline import run

STEPS = [
    ("covariate sensitivity analysis (S9 Table)", "nnm_forecast.covariate_analysis"),
    ("district-level analyses (Fig 9, Table 6, S10-S13 Tables)", "nnm_forecast.district"),
    ("external temporal validation 2024-2025 (Table 7, Fig 10, S14-S17 Tables)", "nnm_forecast.external_validation"),
    ("annual re-training sensitivity analysis (S19 Table)", "nnm_forecast.retrain_2024"),
    ("Figure 1 (study area)", "nnm_forecast.maps"),
    ("Figure 2 (pipeline)", "nnm_forecast.fig_pipeline"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="also run all additional analyses, in order")
    args = ap.parse_args()
    run()
    if args.all:
        import importlib
        import runpy
        for label, mod in STEPS:
            print(f"\n=== {label} ===")
            importlib.invalidate_caches()
            runpy.run_module(mod, run_name="__main__")
