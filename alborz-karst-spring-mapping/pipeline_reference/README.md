# Reference Analysis Scripts (Full Pipeline)

These sanitized reference scripts document the exact computational logic used for:
1. `01_audited_moran_aoa_calibration.py` — 12-raster verification, residual Moran's I, Meyer & Pebesma (2021) Area of Applicability (AoA), and 10-bin Murphy calibration diagnostics.
2. `02_hydrochem_spatial_oof_audit.py` — Spatially held-out (5-fold, LOBO, 5 km exclusion) hydrochemical rank correlations and block-bootstrap confidence intervals.
3. `03_final_conformal_geodesic_checks.py` — Controlled 2×2 conformal calibration (reference seed 42 and seeds 1–20), WGS 84 geodesic buffer verification, and zero-NaN OOF checks.

**Note:** Local file paths have been replaced with `./private_data` placeholders because raw provincial records and restricted geospatial layers are governed by the Iran Water Resources Management Company and are not distributed publicly. For runnable verification of all published aggregate tables and vector figures (Figs. 3, S3, S4), run `python run.py` in the repository root.
