"""nnm_forecast: forecasting weekly reported neonatal death counts from routine
HMIS (DHIS2) data — Far North Region, Cameroon.

Revision 1 implementation (PLOS Global Public Health, PGPH-D-26-02192).
All features are strictly past-only, all tuning uses forward-chaining
(time-series) cross-validation, and every model is evaluated on the same
chronologically held-out test period at multiple forecast horizons.
"""
__version__ = "1.0.0"
