# Source register and missing components

A script name below is a search lead from project records, not proof of which version ran. Only files actually present here are included in this release. Original code locations and version history must be confirmed from the research computer.

| Stage | Candidate original scripts or search terms | Included coverage |
|---|---|---|
| Inventory | scan_project.py, phase1_audit_collect.py, phase1_build_clean_datasets.py | No original scripts or station archives |
| Raster preparation | GEE, GLO-30, SAVI, ERA5, MODIS, slope_true_deg | No original exports or JavaScript |
| Vector QA | phase4_audit_vectors.py, phase4b_build_distances_and_inspect.py | Not included |
| Predictor selection | phase3_verify_and_vif.py, phase4b_build_final_dataset.py | Feature names in refit.py only |
| Models and mapping | phase5_karst_modeling_and_map.py | Optional reconstruction of Table 2 and ROC only |
| Chemistry and area | phase6_hydrochem_and_area_validation.py | check.py verifies corrections and areas |
| Clipping and ablation | phase7_clipped_map_and_ablation.py | Aggregate and optional refit checks |
| Explanations | phase8_shap_benchmark.py, TreeSHAP, precipitation splits | Original code needed |
| Spatial tests | Alborz_Audit.py, Moran, matched margin, vector, radius, block, AoA | Selected checks and Figures S3, S4 only |
| Hydrochemical sensitivity | Hydro_4Groups, S7_v3, slope_true_deg, LOBO | S7 coefficients and confidence limits checked, no station-level fitting |
| Calibration | conformal, calibration, seed | Per-seed aggregation only |
| Maps and GIS | make-astra6.3.py, export_gis_editable_package.py, build_full_arcgis_layouts.py, 02_Pro.py, 03_ArcMap.py | Original scripts needed |
| Final figures | figures.py, legend.py | New code for 3, S3, S4 and label change to S7 |
| Other figures | Fig1, Fig2, Fig4, Fig5, Fig6, Fig7, FigS1, FigS2, FigS5, FigS6, FigS8 | Supplied as artwork, no creation code in this release |

For full reproduction, identify the exact inputs by hash, restore the original package versions, test on a clean machine and compare outputs with the archived values. Do not presume that the most recent copy produced the published results. Preserve restricted source material outside the public tree.
