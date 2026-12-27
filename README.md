# Mapping karst-associated springs in the Alborz Mountains

Code and derived-summary verification package (v19) accompanying *"Mapping karst-associated springs in the Alborz Mountains, Iran: How inventory screening shapes spatial prediction"*.

This release contains derived aggregate summaries, verification scripts, figure-generation scripts, and sanitized reference scripts from the modeling pipeline. **No station coordinates or restricted provincial water-resources records are included.** The automated checks verify numerical consistency against archived manuscript tables and figures; they do not validate original field measurements.

## Quick start (aggregate verification & figures)

Tested with Python 3.12+. Run inside a clean virtual environment from the repository root:

```bash
python -m pip install -r requirements.txt
python run.py
```

`run.py` verifies SHA-256 hashes (`data.sha256`), checks all reported numerical identities (`check.py`), writes checked summary tables to `build/`, and generates Figures 3, S3, and S4 as vector PDF and 600 dpi PNG (`figures.py`). To run numerical checks only:

```bash
python check.py
```

## Repository structure

- `run.py`, `check.py`, `figures.py`: End-to-end integrity, numerical identity checks, and publication-figure generation from derived CSV summaries.
- `data/` & `data.sha256`: Derived aggregate CSV tables (`Model_metrics`, `Spatial_sensitivity`, `Moran`, `Class_areas`, `AoA_S8`, `S9`, `S2_499`, `S3`, `S4`, `S7`, `S7_intervals`, `Table_S7_OOF`, `Conformal_by_seed`) and their SHA-256 checksums.
- `pipeline_reference/`: Sanitized reference versions of the three core primary-analysis scripts (`01_audited_moran_aoa_calibration.py`, `02_hydrochem_spatial_oof_audit.py`, `03_final_conformal_geodesic_checks.py`) with local paths replaced by `./private_data` placeholders. See `pipeline_reference/README.md` for required private inputs.
- `refit.py` & `legend.py`: Optional diagnostic scripts (independent model refit check and vector legend patch for Figure S7). Neither is executed by `run.py`.
- `WORKFLOW.md`: Detailed mapping of manuscript tables, figures, and processing stages.
- `LICENSE`: MIT License (covers code in this repository; restricted third-party water-resources data are not distributed).

## Input provenance

- `Model_metrics`, `Spatial_sensitivity`, `Moran`, and `Class_areas`: Cross-validation metrics, spatial scenarios, permutation statistics, and WGS 84 geodesic class areas.
- `AoA_S8` and `S9`: Area of Applicability (Meyer & Pebesma, 2021) coverage and 10-bin Murphy (1973) calibration diagnostics.
- `S2_499`, `S3`, `S4`, `S7`, `S7_intervals`, and `Table_S7_OOF`: Full-sample and spatially held-out (1,999 spatial block-bootstrap draws) hydrochemical sensitivity summaries. Only the 24 held-out analyses (48 adjusted intervals) enter the 45/48 count.
- `Conformal_by_seed`: Four controlled 2x2 conformal calibration protocols across reference seed 42 and 20 repeat seeds (1–20; seed 42 excluded from 20-seed means).

## Optional tools

`refit.py` reconstructs the primary classifiers from recorded settings when supplied with verified private inputs (requires the original environment: Python 3.13.5, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1, matplotlib; do not commit private data):

```bash
python refit.py private/alborz_karst_modeling_dataset.csv private/oof_fold_ids_05deg.csv
```

`legend.py` updates the two legend labels of the original vector Figure S7 using PyMuPDF:

```bash
python legend.py private/FigS7.pdf build/FigS7.pdf
```

## License

Code in this repository is released under the MIT License (see `LICENSE`).
