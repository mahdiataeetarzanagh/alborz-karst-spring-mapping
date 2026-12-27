# -*- coding: utf-8 -*-
"""
Alborz Karst Q1 — Spatial Out-of-Fold (OOF) Hydrochemical Sensitivity Audit
===========================================================================
Computes leak-free spatial out-of-fold (OOF) susceptibility scores for all 213
hydrochemical stations WITHOUT altering any existing main maps, figures, or
locked Phase 12 tables:
  1. Verifies exact reproduction of locked Phase 12 0.50-deg Spatial-Block RF
     (ROC-AUC = 0.9049 across 37 blocks, n = 294).
  2. Extracts the exact 12 environmental predictors at all 213 hydrochemical
     station coordinates (matching modeling coordinates directly where identical
     and sampling the aligned 100 m Phase 4/GEE rasters for all stations, with
     consistency cross-check on the 128 overlapping stations).
  3. Computes THREE leak-free spatial OOF susceptibility scores per station:
       - oof_5fold_block : 5-Fold 0.50-deg GroupKFold OOF (test fold excluding
                           the station's 0.50-deg block; 5-fold ensemble mean
                           for stations in unoccupied blocks)
       - oof_lobo_block  : Strict Leave-One-Block-Out (RF trained excluding all
                           modeling points in the station's 0.50-deg block)
       - oof_5km_buffer  : Strict 5 km geodesic exclusion (RF trained excluding
                           all modeling points within 5 km of the station)
     alongside the full-sample RF score (and raster score if .tif exists).
  4. Recomputes unadjusted Spearman correlations, source-adjusted partial rank
     correlations, and source x province adjusted partial rank correlations for
     mg_ca_molar_ratio, mg_meq, tds, and si_calcite_approx across nested subsets
     (all 213, no_overlap 85, >=500m 69, >=1km 58, springs_only 155), with
     spatial block-bootstrap 95% CIs (both 499 and 1,999 draws, seed=42).
"""

import argparse
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

# Exact locked Phase 5 / 7 / 8 / 12 feature order and RF hyperparameters
FULL_FEATURES = [
    "temp_mean_c",
    "snow_days_yr",
    "savi",
    "precip_mm_yr",
    "dist_fault_m",
    "dist_karst_fm_m",
    "slope_deg",
    "dist_lineament_m",
    "is_karst_fm",
    "dist_stream_m",
    "northness",
    "curvature",
]

RF_PARAMS = dict(
    n_estimators=500,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)

# Default search locations for the project root
DEFAULT_PROJECT_CANDIDATES = [
    Path(r"./private_data"),
    Path.cwd(),
    Path.cwd().parent,
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parent.parent,
]


def find_project_dir(cli_dir: str | None) -> Path:
    if cli_dir:
        p = Path(cli_dir).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"Provided --project-dir does not exist: {p}")

    for cand in DEFAULT_PROJECT_CANDIDATES:
        if (cand / "05_phase4_features" / "alborz_karst_modeling_dataset.csv").exists():
            return cand
        if list(cand.glob("**/alborz_karst_modeling_dataset.csv")):
            return cand

    print("[INPUT] Could not auto-locate './private_data'.")
    user_path = input("Please paste the full path to your Alborz_Karst_Q1 folder and press Enter: ").strip().strip('"')
    p = Path(user_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Folder not found: {p}")
    return p


def locate_file(root: Path, relative_candidates: list[str], glob_patterns: list[str]) -> Path | None:
    for rel in relative_candidates:
        p = root / rel
        if p.exists():
            return p
    for pat in glob_patterns:
        matches = sorted(root.rglob(pat))
        if matches:
            return matches[0]
    return None


def haversine_m(lon1, lat1, lon2_arr, lat2_arr) -> np.ndarray:
    R = 6371008.8
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2_arr)
    dphi = np.radians(lat2_arr - lat1)
    dlam = np.radians(lon2_arr - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def make_block_id(lon_s: pd.Series, lat_s: pd.Series) -> np.ndarray:
    return (
        np.floor(lon_s.to_numpy(dtype=float) * 2.0).astype(int).astype(str)
        + "_"
        + np.floor(lat_s.to_numpy(dtype=float) * 2.0).astype(int).astype(str)
    )


def normalize_source_type(val) -> str:
    if pd.isna(val):
        return "unknown"
    s = str(val).strip().lower()
    if any(k in s for k in ["spring", "چشمه", "cheshmeh", "cheshme"]):
        return "spring"
    if any(k in s for k in ["semi", "نیمه", "نيمه", "nime"]):
        return "semi_deep"
    if any(k in s for k in ["deep", "عمیق", "عميق", "amigh"]):
        return "deep"
    if any(k in s for k in ["qanat", "قنات", "ghanat"]):
        return "qanat"
    if "چاه" in s or "well" in s:
        return "deep"
    return s


def detect_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in df.columns:
        cl = col.lower()
        for cand in candidates:
            if cand.lower() in cl:
                return col
    return None


def load_and_aggregate_hydrochem(project_dir: Path) -> pd.DataFrame:
    chem_csv = locate_file(
        project_dir,
        [
            "03_phase1_clean/Alborz_Karst_Hydrochem_CBE10.csv",
            "03_phase1_clean/Alborz_Karst_Hydrochem_CBE10.gpkg",
        ],
        ["*Hydrochem_CBE10.csv", "*Hydrochem_CBE10.gpkg"],
    )
    if chem_csv is None:
        raise FileNotFoundError("Could not find Alborz_Karst_Hydrochem_CBE10.csv or .gpkg")

    print(f"[INFO] Loading hydrochemistry from: {chem_csv}")
    if chem_csv.suffix.lower() == ".gpkg":
        import geopandas as gpd
        gdf = gpd.read_file(chem_csv)
        if "lon" not in gdf.columns:
            gdf["lon"] = gdf.geometry.x
        if "lat" not in gdf.columns:
            gdf["lat"] = gdf.geometry.y
        raw = pd.DataFrame(gdf.drop(columns=["geometry"], errors="ignore"))
    else:
        raw = pd.read_csv(chem_csv, low_memory=False)

    # Ensure key chemical variables exist
    for col in ["mg_ca_molar_ratio", "mg_meq", "tds", "si_calcite_approx", "ca_meq", "ca", "mg"]:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    if "mg_meq" not in raw.columns and "mg" in raw.columns:
        raw["mg_meq"] = pd.to_numeric(raw["mg"], errors="coerce")
    if "ca_meq" not in raw.columns and "ca" in raw.columns:
        raw["ca_meq"] = pd.to_numeric(raw["ca"], errors="coerce")
    if "mg_ca_molar_ratio" not in raw.columns and "mg_meq" in raw.columns and "ca_meq" in raw.columns:
        raw["mg_ca_molar_ratio"] = (raw["mg_meq"].clip(lower=1e-6) / 2.0) / (raw["ca_meq"].clip(lower=1e-6) / 2.0)

    # Detect province and source type columns
    prov_col = detect_column(raw, ["province_folder", "province", "ostan", "prov"])
    src_col = detect_column(raw, ["source_type", "water_source", "source", "manba", "type_source", "no_manba", "kind", "type"])

    if prov_col is None:
        raw["_province"] = "unknown"
    else:
        raw["_province"] = raw[prov_col].astype(str).str.strip().str.lower()

    if src_col is None:
        raw["_source_type"] = "unknown"
    else:
        raw["_source_type"] = raw[src_col].map(normalize_source_type)

    # Round coordinates to 7 decimals (~1 cm) to avoid floating-point grouping jitter
    raw["_lon_key"] = raw["lon"].round(7)
    raw["_lat_key"] = raw["lat"].round(7)

    def mode_val(s):
        vc = s.dropna().value_counts()
        return vc.index[0] if len(vc) > 0 else "unknown"

    agg_dict = {
        "lon": ("lon", "first"),
        "lat": ("lat", "first"),
        "n_samples": ("lon", "count"),
        "province": ("_province", mode_val),
        "source_type": ("_source_type", mode_val),
    }
    for v in ["mg_ca_molar_ratio", "mg_meq", "tds", "si_calcite_approx"]:
        if v in raw.columns:
            agg_dict[v] = (v, "median")

    stations = raw.groupby(["_lon_key", "_lat_key"], as_index=False).agg(**agg_dict)
    stations = stations.drop(columns=["_lon_key", "_lat_key"]).reset_index(drop=True)
    print(f"[OK] Aggregated {len(raw)} records -> {len(stations)} unique hydrochemical stations.")
    print("     Source composition:", stations["source_type"].value_counts().to_dict())
    print("     Province counts:", stations["province"].value_counts().to_dict())
    return stations


def extract_features_for_stations(
    stations: pd.DataFrame, model_df: pd.DataFrame, project_dir: Path
) -> tuple[pd.DataFrame, dict]:
    """
    Extract all 12 predictors at each of the 213 station coordinates.
    Priority:
      1. Sample the exact 100 m Phase 4 rasters in 05_phase4_features/ (with
         fallback to Alborz_GEE_Layers_100m.tif and Alborz_8Karst_Formations_WGS84.gpkg).
      2. Cross-check extracted values against alborz_karst_modeling_dataset.csv
         on the 128 overlapping coordinates; for any feature missing a raster
         file, fill overlapping stations from model_df and report clearly.
    """
    import rasterio

    coords = list(zip(stations["lon"].to_numpy(dtype=float), stations["lat"].to_numpy(dtype=float)))
    feat_df = pd.DataFrame(index=stations.index)
    diagnostics = {}

    # Expected individual raster filenames in 05_phase4_features/
    raster_candidates = {
        "precip_mm_yr": ["05_phase4_features/precip_100m.tif", "05_phase4_features/precip_mm_yr.tif"],
        "temp_mean_c": ["05_phase4_features/temp_100m.tif", "05_phase4_features/temp_mean_c.tif"],
        "snow_days_yr": ["05_phase4_features/snow_days_100m.tif", "05_phase4_features/snow_days_yr.tif"],
        "savi": ["05_phase4_features/savi_100m.tif", "05_phase4_features/savi.tif"],
        "slope_deg": ["05_phase4_features/slope_100m.tif", "05_phase4_features/slope_deg.tif"],
        "northness": ["05_phase4_features/northness_100m.tif", "05_phase4_features/northness.tif"],
        "curvature": ["05_phase4_features/curvature_100m.tif", "05_phase4_features/curvature.tif"],
        "dist_fault_m": ["05_phase4_features/dist_fault_100m.tif", "05_phase4_features/dist_fault_m.tif"],
        "dist_lineament_m": ["05_phase4_features/dist_lineament_100m.tif", "05_phase4_features/dist_lineament_m.tif"],
        "dist_stream_m": ["05_phase4_features/dist_stream_100m.tif", "05_phase4_features/dist_stream_m.tif"],
        "dist_karst_fm_m": ["05_phase4_features/dist_karst_fm_100m.tif", "05_phase4_features/dist_karst_fm_m.tif"],
        "is_karst_fm": ["05_phase4_features/is_karst_fm_100m.tif", "05_phase4_features/is_karst_fm.tif"],
    }

    # Check multi-band GEE fallback if needed
    gee_tif = locate_file(
        project_dir,
        ["04_gee_rasters/Alborz_GEE_Layers_100m.tif", "04_phase2_gee/Alborz_GEE_Layers_100m.tif"],
        ["Alborz_GEE_Layers_100m.tif"],
    )
    gee_band_map = {
        "slope_deg": 2,
        "precip_mm_yr": 4,
        "temp_mean_c": 5,
        "snow_days_yr": 6,
        "savi": 7,
    }

    for feat in FULL_FEATURES:
        rpath = locate_file(project_dir, raster_candidates[feat], [f"*{feat}*.tif"])
        if rpath is not None:
            with rasterio.open(rpath) as src:
                vals = np.array([v[0] for v in src.sample(coords)], dtype=float)
                if src.nodata is not None:
                    vals = np.where(np.isclose(vals, src.nodata), np.nan, vals)
            feat_df[feat] = vals
            diagnostics[feat] = f"raster:{rpath.name}"
        elif feat == "is_karst_fm":
            # Derive from karst polygon intersection (exact definition) or dist_karst_fm_m == 0
            karst_gpkg = locate_file(
                project_dir,
                ["03_phase1_clean/Alborz_8Karst_Formations_WGS84.gpkg"],
                ["Alborz_8Karst_Formations_WGS84.gpkg", "karst_asl.shp"],
            )
            if karst_gpkg is not None:
                import geopandas as gpd
                kg = gpd.read_file(karst_gpkg).to_crs("EPSG:4326")
                pts = gpd.GeoDataFrame(
                    geometry=gpd.points_from_xy(stations["lon"], stations["lat"]),
                    crs="EPSG:4326",
                )
                union_fn = getattr(kg, "union_all", None)
                ku = union_fn() if callable(union_fn) else kg.unary_union
                feat_df[feat] = pts.geometry.intersects(ku).astype(float).to_numpy()
                diagnostics[feat] = f"vector_intersect:{karst_gpkg.name}"
            elif "dist_karst_fm_m" in feat_df.columns:
                feat_df[feat] = (feat_df["dist_karst_fm_m"] <= 0.0).astype(float)
                diagnostics[feat] = "derived:dist_karst_fm_m==0"
        elif gee_tif is not None and feat in gee_band_map:
            bidx = gee_band_map[feat]
            with rasterio.open(gee_tif) as src:
                vals = np.array([v[bidx - 1] for v in src.sample(coords)], dtype=float)
            feat_df[feat] = vals
            diagnostics[feat] = f"gee_band_{bidx}:{gee_tif.name}"
        else:
            feat_df[feat] = np.nan
            diagnostics[feat] = "MISSING"

    # Also sample full-sample continuous probability raster if available
    prob_tif = locate_file(
        project_dir,
        [
            "06_phase5_modeling/Alborz_Karst_Susceptibility_Prob_Random_Forest.tif",
            "08_phase7_final_map/Alborz_Provinces_Karst_Susceptibility_Prob.tif",
        ],
        ["*Susceptibility_Prob*Random_Forest*.tif", "*Susceptibility_Prob*.tif"],
    )
    if prob_tif is not None:
        with rasterio.open(prob_tif) as src:
            rvals = np.array([v[0] for v in src.sample(coords)], dtype=float)
            if src.nodata is not None:
                rvals = np.where(np.isclose(rvals, src.nodata), np.nan, rvals)
        stations["raster_full_prob"] = rvals
        diagnostics["raster_full_prob"] = f"raster:{prob_tif.name}"
    else:
        stations["raster_full_prob"] = np.nan
        diagnostics["raster_full_prob"] = "not_found_will_use_refit_full_rf"

    # Compute exact distance from each hydrochemical station to nearest modeling point
    m_lons = model_df["lon"].to_numpy(dtype=float)
    m_lats = model_df["lat"].to_numpy(dtype=float)
    min_dists = []
    nearest_idx = []
    for lo, la in coords:
        dists = haversine_m(lo, la, m_lons, m_lats)
        i_min = int(np.argmin(dists))
        min_dists.append(float(dists[i_min]))
        nearest_idx.append(i_min)

    stations["nearest_model_dist_m"] = min_dists
    stations["nearest_model_idx"] = nearest_idx
    stations["is_exact_overlap"] = stations["nearest_model_dist_m"] <= 5.0

    # Cross-check & align overlapping stations with exact modeling features
    ov_mask = stations["is_exact_overlap"].to_numpy()
    max_diff_report = {}
    for feat in FULL_FEATURES:
        if ov_mask.sum() > 0:
            m_vals = model_df.iloc[stations.loc[ov_mask, "nearest_model_idx"]][feat].to_numpy(dtype=float)
            e_vals = feat_df.loc[ov_mask, feat].to_numpy(dtype=float)
            valid_cmp = np.isfinite(e_vals) & np.isfinite(m_vals)
            if valid_cmp.any():
                max_diff_report[feat] = float(np.max(np.abs(e_vals[valid_cmp] - m_vals[valid_cmp])))
            # Use exact modeling feature on overlapping sites to guarantee 100% consistency
            feat_df.loc[ov_mask, feat] = m_vals

    missing_feats = [f for f in FULL_FEATURES if feat_df[f].isna().any()]
    if missing_feats:
        print(f"[WARN] Some NaN feature values detected in: {missing_feats}")
        for f in missing_feats:
            n_nan = int(feat_df[f].isna().sum())
            print(f"       {f}: {n_nan} NaNs (source: {diagnostics[f]})")
            # Fill any isolated boundary NaN with median of modeling dataset (never silently drop stations)
            feat_df[f] = feat_df[f].fillna(float(model_df[f].median()))

    diagnostics["max_abs_diff_on_overlap"] = max_diff_report
    return feat_df, diagnostics


def partial_spearman_rho(x: np.ndarray, y: np.ndarray, strata: np.ndarray) -> float:
    """
    Exact partial Spearman rank correlation controlling for categorical strata:
    rank-transforms x and y, removes stratum means (equivalent to OLS residuals
    on stratum dummy indicators), and computes Pearson correlation of residuals.
    """
    valid = np.isfinite(x) & np.isfinite(y)
    x, y, s = x[valid], y[valid], strata[valid]
    if len(x) < 5:
        return np.nan
    rx = rankdata(x).astype(float)
    ry = rankdata(y).astype(float)
    df_tmp = pd.DataFrame({"rx": rx, "ry": ry, "s": s})
    rx_res = df_tmp["rx"] - df_tmp.groupby("s")["rx"].transform("mean")
    ry_res = df_tmp["ry"] - df_tmp.groupby("s")["ry"].transform("mean")
    if rx_res.std() < 1e-12 or ry_res.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(rx_res, ry_res)[0, 1])


def spatial_block_bootstrap_partial(
    df_sub: pd.DataFrame,
    score_col: str,
    var_col: str,
    strata_col: str,
    block_col: str = "block_id",
    n_draws: int = 499,
    seed: int = 42,
) -> tuple[float, float, float, int]:
    sub = df_sub[[score_col, var_col, strata_col, block_col]].dropna().copy()
    blocks = sub[block_col].unique()
    n_blocks = len(blocks)
    point_est = partial_spearman_rho(
        sub[score_col].to_numpy(dtype=float),
        sub[var_col].to_numpy(dtype=float),
        sub[strata_col].astype(str).to_numpy(),
    )
    if n_blocks < 3 or np.isnan(point_est):
        return point_est, np.nan, np.nan, n_blocks

    # Group indices by block for fast resampling
    blk_indices = {b: sub.index[sub[block_col] == b].to_numpy() for b in blocks}
    rng = np.random.RandomState(seed)
    boot_vals = []
    for _ in range(n_draws):
        sampled_blocks = rng.choice(blocks, size=n_blocks, replace=True)
        idx = np.concatenate([blk_indices[b] for b in sampled_blocks])
        b_df = sub.loc[idx]
        r = partial_spearman_rho(
            b_df[score_col].to_numpy(dtype=float),
            b_df[var_col].to_numpy(dtype=float),
            b_df[strata_col].astype(str).to_numpy(),
        )
        if np.isfinite(r):
            boot_vals.append(r)

    if len(boot_vals) < 10:
        return point_est, np.nan, np.nan, n_blocks
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(point_est), float(lo), float(hi), n_blocks


def main():
    parser = argparse.ArgumentParser(description="Compute Spatial OOF Hydrochemical Audit (n=213).")
    parser.add_argument("--project-dir", default=None, help="Path to Alborz_Karst_Q1 project root")
    parser.add_argument("--out-dir", default="output_oof_hydrochem", help="Output folder")
    args = parser.parse_args()

    project_dir = find_project_dir(args.project_dir)
    out_dir = Path(__file__).resolve().parent / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Project directory: {project_dir}")
    print(f"[INFO] Output directory : {out_dir}")

    # 1. Load modeling dataset (n = 294)
    model_csv = locate_file(
        project_dir,
        ["05_phase4_features/alborz_karst_modeling_dataset.csv"],
        ["alborz_karst_modeling_dataset.csv"],
    )
    if model_csv is None:
        raise FileNotFoundError("Could not find alborz_karst_modeling_dataset.csv")

    model_df = pd.read_csv(model_csv)
    X_mod = model_df[FULL_FEATURES].to_numpy(dtype=np.float64)
    y_mod = model_df["presence"].to_numpy(dtype=int)
    model_df["block_id"] = make_block_id(model_df["lon"], model_df["lat"])
    groups_mod = model_df["block_id"].to_numpy()
    print(f"[OK] Loaded modeling dataset: n={len(model_df)}, unique 0.5-deg blocks={len(np.unique(groups_mod))}")

    # 2. Reproduce exact Phase 12 5-fold Spatial-Block CV & keep all 5 fold models
    gkf = GroupKFold(n_splits=5)
    fold_models = []
    block_to_fold = {}
    oof_mod = np.zeros(len(model_df), dtype=float)

    for f_idx, (tr_idx, te_idx) in enumerate(gkf.split(X_mod, y_mod, groups_mod)):
        rf = RandomForestClassifier(**RF_PARAMS)
        rf.fit(X_mod[tr_idx], y_mod[tr_idx])
        oof_mod[te_idx] = rf.predict_proba(X_mod[te_idx])[:, 1]
        fold_models.append(rf)
        for b in np.unique(groups_mod[te_idx]):
            block_to_fold[b] = f_idx

    repro_auc = float(roc_auc_score(y_mod, oof_mod))
    repro_brier = float(brier_score_loss(y_mod, oof_mod))
    print(f"[CHECK] Phase 12 Reproduction -> Spatial 5-Fold ROC-AUC = {repro_auc:.6f} (expected 0.904947), Brier = {repro_brier:.6f}")

    # Train full-sample RF (baseline reference)
    rf_full = RandomForestClassifier(**RF_PARAMS)
    rf_full.fit(X_mod, y_mod)

    # 3. Load 213 hydrochemical stations and extract 12 features
    stations = load_and_aggregate_hydrochem(project_dir)
    stations["block_id"] = make_block_id(stations["lon"], stations["lat"])
    feat_st, feat_diag = extract_features_for_stations(stations, model_df, project_dir)
    X_st = feat_st[FULL_FEATURES].to_numpy(dtype=np.float64)

    # 4. Compute Full-Sample RF and THREE Spatial OOF Scores for all 213 stations
    print("[INFO] Computing Full-Sample, 5-Fold Spatial-Block OOF, LOBO OOF, and 5 km Exclusion OOF scores...")
    stations["score_full_rf"] = rf_full.predict_proba(X_st)[:, 1]

    # (A) 5-Fold Spatial-Block OOF (exact fold model excluding station's block)
    oof_5fold = np.zeros(len(stations), dtype=float)
    n_in_model_blocks = 0
    for i, blk in enumerate(stations["block_id"]):
        if blk in block_to_fold:
            f_idx = block_to_fold[blk]
            oof_5fold[i] = fold_models[f_idx].predict_proba(X_st[i : i + 1])[0, 1]
            n_in_model_blocks += 1
        else:
            # Station's 0.5-deg block has ZERO modeling points -> average of all 5 fold models
            oof_5fold[i] = float(np.mean([m.predict_proba(X_st[i : i + 1])[0, 1] for m in fold_models]))
    stations["score_oof_5fold"] = oof_5fold

    # (B) Strict Leave-One-Block-Out (LOBO) Spatial OOF
    oof_lobo = np.zeros(len(stations), dtype=float)
    for blk in stations["block_id"].unique():
        st_idx = np.where(stations["block_id"].to_numpy() == blk)[0]
        tr_mask = (groups_mod != blk)
        rf_blk = RandomForestClassifier(**RF_PARAMS)
        rf_blk.fit(X_mod[tr_mask], y_mod[tr_mask])
        oof_lobo[st_idx] = rf_blk.predict_proba(X_st[st_idx])[:, 1]
    stations["score_oof_lobo"] = oof_lobo

    # (C) Strict 5 km Geodesic Spatial-Exclusion OOF
    m_lons = model_df["lon"].to_numpy(dtype=float)
    m_lats = model_df["lat"].to_numpy(dtype=float)
    oof_5km = np.zeros(len(stations), dtype=float)
    mask_cache = {}
    for i in range(len(stations)):
        dists = haversine_m(stations.loc[i, "lon"], stations.loc[i, "lat"], m_lons, m_lats)
        tr_mask = dists >= 5000.0
        key = tr_mask.tobytes()
        if key not in mask_cache:
            rf_buf = RandomForestClassifier(**RF_PARAMS)
            rf_buf.fit(X_mod[tr_mask], y_mod[tr_mask])
            mask_cache[key] = rf_buf
        oof_5km[i] = mask_cache[key].predict_proba(X_st[i : i + 1])[0, 1]
    stations["score_oof_5km"] = oof_5km
    print(f"[OK] Computed all OOF variants (unique 5 km exclusion models fitted: {len(mask_cache)}).")

    # Strata columns
    stations["source_x_province"] = stations["source_type"].astype(str) + "__" + stations["province"].astype(str)

    # Nested subsets matching Phase 12
    subsets = {
        "all": stations,
        "no_overlap": stations[~stations["is_exact_overlap"]].copy(),
        "ge500": stations[stations["nearest_model_dist_m"] >= 500.0].copy(),
        "ge1000": stations[stations["nearest_model_dist_m"] >= 1000.0].copy(),
        "springs_only": stations[stations["source_type"] == "spring"].copy(),
    }
    print("[INFO] Subset counts:", {k: len(v) for k, v in subsets.items()})

    # 5. Compute Unadjusted & Adjusted Correlations across Score Variants
    chem_vars = [v for v in ["mg_ca_molar_ratio", "mg_meq", "tds", "si_calcite_approx"] if v in stations.columns]
    score_cols = ["score_full_rf", "score_oof_5fold", "score_oof_lobo", "score_oof_5km"]
    if stations["raster_full_prob"].notna().sum() >= 200:
        score_cols = ["raster_full_prob"] + score_cols

    raw_rows = []
    for sc in score_cols:
        for grp_name, df_g in subsets.items():
            for var in chem_vars:
                tmp = df_g[[sc, var]].dropna()
                if len(tmp) < 5:
                    continue
                rho, pval = spearmanr(tmp[sc], tmp[var])
                raw_rows.append({
                    "score_type": sc,
                    "subset": grp_name,
                    "n": len(tmp),
                    "variable": var,
                    "raw_spearman_rho": float(rho),
                    "raw_p": float(pval),
                })
    raw_df = pd.DataFrame(raw_rows)

    # Adjusted + Spatial Block-Bootstrap (499 and 1999 draws) for primary tracers mg_ca_molar_ratio & mg_meq
    primary_vars = [v for v in ["mg_ca_molar_ratio", "mg_meq"] if v in chem_vars]
    boot_tables = {}
    for n_draws in (499, 1999):
        b_rows = []
        for sc in score_cols:
            for grp_name in ["all", "no_overlap", "ge1000", "springs_only"]:
                df_g = subsets[grp_name]
                for var in primary_vars:
                    tmp = df_g[[sc, var]].dropna()
                    raw_r, raw_p = spearmanr(tmp[sc], tmp[var]) if len(tmp) >= 5 else (np.nan, np.nan)
                    p_src, lo_src, hi_src, n_bl = spatial_block_bootstrap_partial(
                        df_g, sc, var, "source_type", "block_id", n_draws=n_draws, seed=42
                    )
                    p_sp, lo_sp, hi_sp, _ = spatial_block_bootstrap_partial(
                        df_g, sc, var, "source_x_province", "block_id", n_draws=n_draws, seed=42
                    )
                    b_rows.append({
                        "score_type": sc,
                        "subset": grp_name,
                        "n": len(tmp),
                        "blocks": n_bl,
                        "draws": n_draws,
                        "variable": var,
                        "raw_rho": round(float(raw_r), 4),
                        "raw_p": float(raw_p),
                        "partial_source_rho": round(float(p_src), 4) if np.isfinite(p_src) else np.nan,
                        "source_ci_lo": round(float(lo_src), 4) if np.isfinite(lo_src) else np.nan,
                        "source_ci_hi": round(float(hi_src), 4) if np.isfinite(hi_src) else np.nan,
                        "source_ci_spans_zero": bool(lo_src <= 0.0 <= hi_src) if np.isfinite(lo_src) else None,
                        "partial_source_prov_rho": round(float(p_sp), 4) if np.isfinite(p_sp) else np.nan,
                        "source_prov_ci_lo": round(float(lo_sp), 4) if np.isfinite(lo_sp) else np.nan,
                        "source_prov_ci_hi": round(float(hi_sp), 4) if np.isfinite(hi_sp) else np.nan,
                        "source_prov_ci_spans_zero": bool(lo_sp <= 0.0 <= hi_sp) if np.isfinite(lo_sp) else None,
                    })
        boot_tables[n_draws] = pd.DataFrame(b_rows)

    # 6. Verification summary table
    ver_rows = [
        {"check": "Modeling_n", "value": len(model_df)},
        {"check": "Modeling_0.5deg_blocks", "value": len(np.unique(groups_mod))},
        {"check": "Reproduced_Spatial_5Fold_ROC_AUC", "value": round(repro_auc, 6)},
        {"check": "Reproduced_Spatial_5Fold_Brier", "value": round(repro_brier, 6)},
        {"check": "Hydrochem_unique_stations", "value": len(stations)},
        {"check": "Exact_overlap_stations", "value": int(stations["is_exact_overlap"].sum())},
        {"check": "Non_overlap_stations", "value": int((~stations["is_exact_overlap"]).sum())},
        {"check": "Ge500m_stations", "value": len(subsets["ge500"])},
        {"check": "Ge1000m_stations", "value": len(subsets["ge1000"])},
        {"check": "Springs_only_stations", "value": len(subsets["springs_only"])},
        {"check": "Stations_in_37_modeling_blocks", "value": n_in_model_blocks},
        {"check": "Corr_Full_vs_OOF_5Fold", "value": round(float(spearmanr(stations["score_full_rf"], stations["score_oof_5fold"])[0]), 4)},
        {"check": "Corr_Full_vs_OOF_LOBO", "value": round(float(spearmanr(stations["score_full_rf"], stations["score_oof_lobo"])[0]), 4)},
        {"check": "Corr_Full_vs_OOF_5km", "value": round(float(spearmanr(stations["score_full_rf"], stations["score_oof_5km"])[0]), 4)},
    ]
    ver_df = pd.DataFrame(ver_rows)

    # Export Excel + CSVs
    excel_out = out_dir / "Alborz_Hydrochem_Spatial_OOF_Audit.xlsx"
    with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
        ver_df.to_excel(writer, sheet_name="00_Verification_Checks", index=False)
        stations.to_excel(writer, sheet_name="01_Station_Scores_213", index=False)
        raw_df.to_excel(writer, sheet_name="02_Unadjusted_Correlations", index=False)
        boot_tables[499].to_excel(writer, sheet_name="03_Adjusted_Boot499", index=False)
        boot_tables[1999].to_excel(writer, sheet_name="04_Adjusted_Boot1999", index=False)

    ver_df.to_csv(out_dir / "00_Verification_Checks.csv", index=False)
    stations.to_csv(out_dir / "01_Station_Scores_213.csv", index=False)
    raw_df.to_csv(out_dir / "02_Unadjusted_Correlations.csv", index=False)
    boot_tables[499].to_csv(out_dir / "03_Adjusted_Boot499.csv", index=False)
    boot_tables[1999].to_csv(out_dir / "04_Adjusted_Boot1999.csv", index=False)

    # Write concise text summary for direct upload/paste into Gemini
    lines = [
        "=== ALBORZ KARST Q1 — SPATIAL OOF HYDROCHEMICAL AUDIT SUMMARY ===",
        "",
        "1. VERIFICATION CHECKS:",
        ver_df.to_string(index=False),
        "",
        "2. PRIMARY COMPARISON (ALL 213 STATIONS — BOOTSTRAP 1,999 DRAWS):",
        boot_tables[1999][boot_tables[1999]["subset"] == "all"][[
            "score_type", "variable", "raw_rho", "partial_source_rho",
            "source_ci_lo", "source_ci_hi", "partial_source_prov_rho",
            "source_prov_ci_lo", "source_prov_ci_hi"
        ]].to_string(index=False),
        "",
        "3. FULL ADJUSTED TABLE (1,999 DRAWS — OOF 5-FOLD & LOBO & 5KM):",
        boot_tables[1999][boot_tables[1999]["score_type"].isin(["score_oof_5fold", "score_oof_lobo", "score_oof_5km"])][[
            "score_type", "subset", "n", "variable", "raw_rho",
            "partial_source_rho", "source_ci_lo", "source_ci_hi",
            "partial_source_prov_rho", "source_prov_ci_lo", "source_prov_ci_hi"
        ]].to_string(index=False),
        "",
        "4. FEATURE EXTRACTION SOURCES:",
    ]
    for k, v in feat_diag.items():
        if k != "max_abs_diff_on_overlap":
            lines.append(f"   {k}: {v}")
    summary_txt = out_dir / "SUMMARY_FOR_GEMINI.txt"
    summary_txt.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "\n".join(lines[:35]))
    print(f"\n[SAVED] Excel  : {excel_out}")
    print(f"[SAVED] Summary: {summary_txt}")


if __name__ == "__main__":
    main()
