# -*- coding: utf-8 -*-
"""
Alborz Karst Q1 — Pre-Submission Technical Audit Package (v10 Checks)
=====================================================================
Runs three focused, self-auditing technical checks WITHOUT modifying any
existing main figures (Figs. 1-7), supplementary figures (Figs. S1-S5),
or locked Phase 12 rasters/tables:

  CHECK 1 — Zero-NaN Spatial OOF Hydrochemical Audit (n = 213)
    - Uses verified `slope_true_deg.tif` (0 NaNs across all 213 stations,
      eliminating the 12-station median imputation from the earlier GEE Band 2 run).
    - If any isolated NaN ever occurred, imputes strictly inside each training fold.
    - Reports exact 5 km exclusion diagnostics (min/median/mean/max training
      points dropped and remaining per station).
    - Recomputes all unadjusted and source / source x province partial Spearman
      rank correlations with 499 and 1,999 spatial block-bootstrap draws.

  CHECK 2 — Fair 2x2 Conformal Prediction Comparison (n = 294, target = 90%)
    - Compares Random Split vs. Spatial-Block Calibration under BOTH:
        (a) Standard empirical (1 - alpha) quantile
        (b) Identical finite-sample ceil((n_cal + 1)*(1 - alpha))/n_cal quantile
      using the EXACT same fitted proper-training RF models for both quantiles.
    - Logs exact per-fold n_proper_train, n_cal, n_test, q_hat, and coverage,
      plus a 20-seed stability check (mean +/- SD) under identical finite-sample Q.

  CHECK 3 — Exact WGS 84 Geodesic vs. UTM 39N 1 km Buffer Audit, Threshold
            Sensitivity (500 m / 1 km / 2 km), and Exact 12-Raster GIS Metadata
    - Computes exact WGS 84 ellipsoidal geodesic distances from the 147 screened
      springs (and all 576 positive-flow springs if the deduplicated/raw flow
      table is located) to the 8 mapped carbonate formations.
    - Quantifies UTM 39N metric distortion across the Alborz (especially lon >= 54E),
      checks any boundary springs near 1,000 m (including ~1,010 m raster cell cases),
      and reports positive-flow spring counts at 500 m, 1,000 m, and 2,000 m.
    - Dumps exact CRS, affine transform, pixel dimensions, dtype, nodata, and
      band descriptions for all 12 predictors for verbatim v10 Methods reporting.

Outputs saved to: output_v10_checks/
  - SUMMARY_V10_CHECKS_FOR_GEMINI.txt  (upload this directly in Gemini!)
  - Alborz_v10_Final_Checks.xlsx       (all detailed tables)
  - Individual CSVs for every check
"""

import argparse
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore")

# Exact locked Phase 12 feature order and Random Forest hyperparameters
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

DEFAULT_PROJECT_CANDIDATES = [
    Path(r"./private_data"),
    Path(r"./private_data"),
    Path(r"./private_data"),
    Path.cwd(),
    Path.cwd().parent,
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parent.parent,
]


# ==============================================================================
# UTILITIES
# ==============================================================================
def find_project_dir(cli_dir: str | None) -> Path:
    if cli_dir:
        p = Path(cli_dir).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"Provided --project-dir does not exist: {p}")

    for cand in DEFAULT_PROJECT_CANDIDATES:
        if not cand.exists():
            continue
        if (cand / "05_phase4_features" / "alborz_karst_modeling_dataset.csv").exists():
            return cand
        matches = list(cand.glob("**/alborz_karst_modeling_dataset.csv"))
        if matches:
            return matches[0].parent.parent

    print("[INPUT] Could not auto-locate Alborz_Karst_Q1 project folder.")
    user_path = input("Paste the full path to your Alborz_Karst_Q1 folder and press Enter: ").strip().strip('"')
    p = Path(user_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Folder not found: {p}")
    return p


def locate_file(root: Path, rel_cands: list[str], glob_pats: list[str]) -> Path | None:
    for rel in rel_cands:
        p = root / rel
        if p.exists():
            return p
    for pat in glob_pats:
        matches = sorted(root.rglob(pat))
        if matches:
            return matches[0]
    return None


def make_block_id(lon_s: pd.Series, lat_s: pd.Series) -> np.ndarray:
    bx = np.floor(lon_s.to_numpy(dtype=float) * 2.0).astype(int)
    by = np.floor(lat_s.to_numpy(dtype=float) * 2.0).astype(int)
    return np.array([f"{x}_{y}" for x, y in zip(bx, by)], dtype=object)


def haversine_m(lon1, lat1, lon2_arr, lat2_arr) -> np.ndarray:
    R = 6371008.8
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2_arr)
    dphi = np.radians(lat2_arr - lat1)
    dlam = np.radians(lon2_arr - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def clean_nodata_scalar(vals: np.ndarray, nd) -> np.ndarray:
    out = np.asarray(vals, dtype=float).copy()
    if nd is not None and not (isinstance(nd, float) and math.isnan(nd)):
        nd_f = float(nd)
        if abs(nd_f) > 100.0 or nd_f < -100.0:
            out[np.isclose(out, nd_f)] = np.nan
    out[np.abs(out) > 1e20] = np.nan
    return out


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


def partial_spearman_rho(x: np.ndarray, y: np.ndarray, strata: np.ndarray) -> float:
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
    n_draws: int = 1999,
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


# ==============================================================================
# CHECK 1: ZERO-NAN SPATIAL OOF HYDROCHEMICAL AUDIT (USING slope_true_deg.tif)
# ==============================================================================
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

    for col in ["mg_ca_molar_ratio", "mg_meq", "tds", "si_calcite_approx", "ca_meq", "ca", "mg"]:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    if "mg_meq" not in raw.columns and "mg" in raw.columns:
        raw["mg_meq"] = pd.to_numeric(raw["mg"], errors="coerce")
    if "ca_meq" not in raw.columns and "ca" in raw.columns:
        raw["ca_meq"] = pd.to_numeric(raw["ca"], errors="coerce")
    if "mg_ca_molar_ratio" not in raw.columns and "mg_meq" in raw.columns and "ca_meq" in raw.columns:
        raw["mg_ca_molar_ratio"] = (raw["mg_meq"].clip(lower=1e-6) / 2.0) / (raw["ca_meq"].clip(lower=1e-6) / 2.0)

    prov_col = detect_column(raw, ["province_folder", "province", "ostan", "prov"])
    src_col = detect_column(raw, ["source_type", "water_source", "source", "manba", "type_source", "no_manba", "kind", "type"])
    raw["_province"] = raw[prov_col].astype(str).str.strip().str.lower() if prov_col else "unknown"
    raw["_source_type"] = raw[src_col].map(normalize_source_type) if src_col else "unknown"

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
    return stations.drop(columns=["_lon_key", "_lat_key"]).reset_index(drop=True)


def extract_verified_12_features_and_metadata(
    stations: pd.DataFrame, model_df: pd.DataFrame, project_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import rasterio

    coords_294 = list(zip(model_df["lon"].to_numpy(dtype=float), model_df["lat"].to_numpy(dtype=float)))
    coords_213 = list(zip(stations["lon"].to_numpy(dtype=float), stations["lat"].to_numpy(dtype=float)))

    gee_tif = locate_file(
        project_dir,
        ["04_gee_rasters/Alborz_GEE_Layers_100m.tif", "04_phase2_gee/Alborz_GEE_Layers_100m.tif"],
        ["Alborz_GEE_Layers_100m.tif"],
    )

    rel_map = {
        "precip_mm_yr": ["05_phase4_features/precip_100m.tif", "05_phase4_features/precip_mm_yr.tif"],
        "temp_mean_c": ["05_phase4_features/temp_100m.tif", "05_phase4_features/temp_mean_c.tif"],
        "snow_days_yr": ["05_phase4_features/snow_days_100m.tif", "05_phase4_features/snow_days_yr.tif"],
        "savi": ["05_phase4_features/savi_100m.tif", "05_phase4_features/savi.tif"],
        "slope_deg": ["05_phase4_features/slope_true_deg.tif", "05_phase4_features/slope_100m.tif", "05_phase4_features/slope_deg.tif"],
        "northness": ["05_phase4_features/northness.tif", "05_phase4_features/northness_100m.tif"],
        "curvature": ["05_phase4_features/curvature.tif", "05_phase4_features/curvature_100m.tif"],
        "dist_fault_m": ["05_phase4_features/dist_fault_m.tif", "05_phase4_features/dist_fault_100m.tif"],
        "dist_lineament_m": ["05_phase4_features/dist_lineament_m.tif", "05_phase4_features/dist_lineament_100m.tif"],
        "dist_stream_m": ["05_phase4_features/dist_stream_m.tif", "05_phase4_features/dist_stream_100m.tif"],
        "dist_karst_fm_m": ["05_phase4_features/dist_karst_fm_m.tif", "05_phase4_features/dist_karst_fm_100m.tif"],
        "is_karst_fm": ["05_phase4_features/is_karst_fm.tif", "05_phase4_features/is_karst_fm_100m.tif"],
    }
    gee_default = {"slope_deg": 2, "precip_mm_yr": 4, "temp_mean_c": 5, "snow_days_yr": 6, "savi": 7}

    feat_st = pd.DataFrame(index=stations.index)
    meta_rows = []

    for feat in FULL_FEATURES:
        cands = []
        seen = set()
        for rel in rel_map[feat]:
            p = project_dir / rel
            if p.exists() and (p.resolve(), 1) not in seen:
                cands.append((p, 1, f"raster:{p.name}"))
                seen.add((p.resolve(), 1))
        for p in sorted(project_dir.rglob(f"*{feat}*.tif")):
            if (p.resolve(), 1) not in seen:
                cands.append((p, 1, f"raster:{p.name}"))
                seen.add((p.resolve(), 1))
        if feat == "slope_deg":
            for p in sorted(project_dir.rglob("*slope*.tif")):
                if "gee" not in p.name.lower() and (p.resolve(), 1) not in seen:
                    cands.append((p, 1, f"raster:{p.name}"))
                    seen.add((p.resolve(), 1))
        if gee_tif is not None and feat in gee_default:
            cands.append((gee_tif, gee_default[feat], f"gee_band_{gee_default[feat]}:{gee_tif.name}"))

        gt_294 = model_df[feat].to_numpy(dtype=float)
        best = None
        for rp, bidx, lbl in cands:
            with rasterio.open(rp) as src:
                v294 = clean_nodata_scalar([v[bidx - 1] for v in src.sample(coords_294)], src.nodata)
                v213 = clean_nodata_scalar([v[bidx - 1] for v in src.sample(coords_213)], src.nodata)
                ok = np.isfinite(v294) & np.isfinite(gt_294)
                if ok.sum() < 50:
                    continue
                r_val = 1.0 if np.allclose(v294[ok], gt_294[ok]) else float(pearsonr(v294[ok], gt_294[ok])[0])
                mae_val = float(np.mean(np.abs(v294[ok] - gt_294[ok])))
                n213_nan = int(np.isnan(v213).sum())
                tf = src.transform
                desc = src.descriptions[bidx - 1] if src.descriptions and len(src.descriptions) >= bidx else ""
                info = {
                    "feature": feat,
                    "source": lbl,
                    "band": bidx,
                    "band_desc": str(desc or ""),
                    "crs": str(src.crs),
                    "shape": f"{src.height}x{src.width}",
                    "dtype": str(src.dtypes[bidx - 1]),
                    "nodata": str(src.nodata),
                    "pixel_dx": round(abs(float(tf.a)), 8),
                    "pixel_dy": round(abs(float(tf.e)), 8),
                    "origin_x": round(float(tf.c), 6),
                    "origin_y": round(float(tf.f), 6),
                    "r_vs_294": round(r_val, 5),
                    "mae_vs_294": round(mae_val, 5),
                    "nan_at_294": int(np.isnan(v294).sum()),
                    "nan_at_213": n213_nan,
                    "vals_213": v213,
                }
                if best is None or (r_val > best["r_vs_294"] + 0.005) or (abs(r_val - best["r_vs_294"]) <= 0.005 and n213_nan < best["nan_at_213"]):
                    best = info
                if r_val >= 0.999 and n213_nan == 0:
                    break

        if best is None:
            raise FileNotFoundError(f"Could not extract raster for feature '{feat}'")

        feat_st[feat] = best.pop("vals_213")
        meta_rows.append(best)

    prob_tif = locate_file(
        project_dir,
        [
            "08_phase7_final_map/Alborz_Provinces_Karst_Susceptibility_Prob.tif",
            "06_phase5_modeling/Alborz_Karst_Susceptibility_Prob_Random_Forest.tif",
        ],
        ["*Provinces*Prob*.tif", "*Susceptibility_Prob*Random_Forest*.tif", "*Susceptibility_Prob*.tif"],
    )
    if prob_tif is not None:
        with rasterio.open(prob_tif) as src:
            rvals = clean_nodata_scalar([v[0] for v in src.sample(coords_213)], src.nodata)
            tf = src.transform
            stations["raster_full_prob"] = rvals
            meta_rows.append({
                "feature": "raster_full_prob",
                "source": f"raster:{prob_tif.name}",
                "band": 1,
                "band_desc": str(src.descriptions[0] or "") if src.descriptions else "",
                "crs": str(src.crs),
                "shape": f"{src.height}x{src.width}",
                "dtype": str(src.dtypes[0]),
                "nodata": str(src.nodata),
                "pixel_dx": round(abs(float(tf.a)), 8),
                "pixel_dy": round(abs(float(tf.e)), 8),
                "origin_x": round(float(tf.c), 6),
                "origin_y": round(float(tf.f), 6),
                "r_vs_294": np.nan,
                "mae_vs_294": np.nan,
                "nan_at_294": np.nan,
                "nan_at_213": int(np.isnan(rvals).sum()),
            })
    else:
        stations["raster_full_prob"] = np.nan

    m_lons = model_df["lon"].to_numpy(dtype=float)
    m_lats = model_df["lat"].to_numpy(dtype=float)
    min_dists, nearest_idx = [], []
    for lo, la in coords_213:
        dists = haversine_m(lo, la, m_lons, m_lats)
        i_min = int(np.argmin(dists))
        min_dists.append(float(dists[i_min]))
        nearest_idx.append(i_min)

    stations["nearest_model_dist_m"] = min_dists
    stations["nearest_model_idx"] = nearest_idx
    stations["is_exact_overlap"] = stations["nearest_model_dist_m"] <= 5.0

    ov_mask = stations["is_exact_overlap"].to_numpy()
    if ov_mask.sum() > 0:
        for feat in FULL_FEATURES:
            feat_st.loc[ov_mask, feat] = model_df.iloc[stations.loc[ov_mask, "nearest_model_idx"]][feat].to_numpy(dtype=float)

    return feat_st, pd.DataFrame(meta_rows)


def run_check1_spatial_oof_hydrochem(model_df: pd.DataFrame, project_dir: Path) -> dict:
    print("\n" + "=" * 76)
    print("  CHECK 1 — ZERO-NAN SPATIAL OOF HYDROCHEMICAL AUDIT (slope_true_deg.tif)")
    print("=" * 76)

    X_mod = model_df[FULL_FEATURES].to_numpy(dtype=np.float64)
    y_mod = model_df["presence"].to_numpy(dtype=int)
    groups_mod = make_block_id(model_df["lon"], model_df["lat"])

    gkf = GroupKFold(n_splits=5)
    fold_models = []
    fold_train_medians = []
    fold_train_blocks = []
    block_to_fold = {}
    oof_mod = np.zeros(len(model_df), dtype=float)

    for f_idx, (tr_idx, te_idx) in enumerate(gkf.split(X_mod, y_mod, groups_mod)):
        rf = RandomForestClassifier(**RF_PARAMS)
        rf.fit(X_mod[tr_idx], y_mod[tr_idx])
        oof_mod[te_idx] = rf.predict_proba(X_mod[te_idx])[:, 1]
        fold_models.append(rf)
        fold_train_medians.append(np.nanmedian(X_mod[tr_idx], axis=0))
        fold_train_blocks.append(set(np.unique(groups_mod[tr_idx])))
        for b in np.unique(groups_mod[te_idx]):
            block_to_fold[b] = f_idx

    repro_auc = float(roc_auc_score(y_mod, oof_mod))
    repro_brier = float(brier_score_loss(y_mod, oof_mod))
    print(f"[CHECK] Phase 12 Reproduction -> Spatial 5-Fold ROC-AUC = {repro_auc:.6f}, Brier = {repro_brier:.6f}")

    rf_full = RandomForestClassifier(**RF_PARAMS)
    rf_full.fit(X_mod, y_mod)
    full_medians = np.nanmedian(X_mod, axis=0)

    stations = load_and_aggregate_hydrochem(project_dir)
    stations["block_id"] = make_block_id(stations["lon"], stations["lat"])
    feat_st, gis_meta_df = extract_verified_12_features_and_metadata(stations, model_df, project_dir)

    total_nan_213 = int(feat_st[FULL_FEATURES].isna().sum().sum())
    print(f"[CHECK] Total NaNs across ALL 12 features x 213 stations = {total_nan_213} (expected 0!)")
    for _, mr in gis_meta_df[gis_meta_df["feature"].isin(FULL_FEATURES)].iterrows():
        print(f"        {mr['feature']:17s} | r_294={mr['r_vs_294']:.5f} | nan_213={int(mr['nan_at_213']):3d} | {mr['source']}")

    X_st_raw = feat_st[FULL_FEATURES].to_numpy(dtype=np.float64)

    def impute_row(row_vec: np.ndarray, tr_med: np.ndarray) -> np.ndarray:
        if not np.isnan(row_vec).any():
            return row_vec
        out = row_vec.copy()
        nan_m = np.isnan(out)
        out[nan_m] = tr_med[nan_m]
        return out

    X_st_full = np.vstack([impute_row(X_st_raw[i], full_medians) for i in range(len(stations))])
    stations["score_full_rf"] = rf_full.predict_proba(X_st_full)[:, 1]

    # (A) 5-Fold Spatial-Block OOF with explicit block-isolation assertion
    oof_5fold = np.zeros(len(stations), dtype=float)
    n_in_blocks = 0
    isolation_violations = 0
    for i, blk in enumerate(stations["block_id"]):
        if blk in block_to_fold:
            f_idx = block_to_fold[blk]
            if blk in fold_train_blocks[f_idx]:
                isolation_violations += 1
            x_row = impute_row(X_st_raw[i], fold_train_medians[f_idx]).reshape(1, -1)
            oof_5fold[i] = fold_models[f_idx].predict_proba(x_row)[0, 1]
            n_in_blocks += 1
        else:
            preds = []
            for f_idx, m in enumerate(fold_models):
                x_row = impute_row(X_st_raw[i], fold_train_medians[f_idx]).reshape(1, -1)
                preds.append(m.predict_proba(x_row)[0, 1])
            oof_5fold[i] = float(np.mean(preds))
    stations["score_oof_5fold"] = oof_5fold
    print(f"[CHECK] 5-Fold block isolation violations = {isolation_violations} (must be 0)")

    # (B) Strict Leave-One-Block-Out (LOBO)
    oof_lobo = np.zeros(len(stations), dtype=float)
    lobo_dropped_counts = []
    for blk in stations["block_id"].unique():
        st_idx = np.where(stations["block_id"].to_numpy() == blk)[0]
        tr_mask = (groups_mod != blk)
        lobo_dropped_counts.extend([int((~tr_mask).sum())] * len(st_idx))
        rf_blk = RandomForestClassifier(**RF_PARAMS)
        rf_blk.fit(X_mod[tr_mask], y_mod[tr_mask])
        tr_med = np.nanmedian(X_mod[tr_mask], axis=0)
        X_sub = np.vstack([impute_row(X_st_raw[j], tr_med) for j in st_idx])
        oof_lobo[st_idx] = rf_blk.predict_proba(X_sub)[:, 1]
    stations["score_oof_lobo"] = oof_lobo

    # (C) Strict 5 km Geodesic Exclusion OOF + dropped/remaining diagnostics
    m_lons = model_df["lon"].to_numpy(dtype=float)
    m_lats = model_df["lat"].to_numpy(dtype=float)
    oof_5km = np.zeros(len(stations), dtype=float)
    dropped_5km = np.zeros(len(stations), dtype=int)
    rem_total_5km = np.zeros(len(stations), dtype=int)
    rem_pos_5km = np.zeros(len(stations), dtype=int)
    rem_ctl_5km = np.zeros(len(stations), dtype=int)
    mask_cache = {}
    med_cache = {}

    for i in range(len(stations)):
        dists = haversine_m(stations.loc[i, "lon"], stations.loc[i, "lat"], m_lons, m_lats)
        tr_mask = dists >= 5000.0
        dropped_5km[i] = int((~tr_mask).sum())
        rem_total_5km[i] = int(tr_mask.sum())
        rem_pos_5km[i] = int(y_mod[tr_mask].sum())
        rem_ctl_5km[i] = int((y_mod[tr_mask] == 0).sum())
        key = tr_mask.tobytes()
        if key not in mask_cache:
            rf_buf = RandomForestClassifier(**RF_PARAMS)
            rf_buf.fit(X_mod[tr_mask], y_mod[tr_mask])
            mask_cache[key] = rf_buf
            med_cache[key] = np.nanmedian(X_mod[tr_mask], axis=0)
        x_row = impute_row(X_st_raw[i], med_cache[key]).reshape(1, -1)
        oof_5km[i] = mask_cache[key].predict_proba(x_row)[0, 1]

    stations["score_oof_5km"] = oof_5km
    stations["n_train_dropped_5km"] = dropped_5km
    stations["n_train_remaining_5km"] = rem_total_5km
    stations["source_x_province"] = stations["source_type"].astype(str) + "__" + stations["province"].astype(str)

    excl_diag_df = pd.DataFrame([
        {
            "Exclusion_Protocol": "5 km geodesic exclusion (all 213 stations)",
            "Dropped_Min": int(dropped_5km.min()),
            "Dropped_Q25": round(float(np.percentile(dropped_5km, 25)), 1),
            "Dropped_Median": round(float(np.median(dropped_5km)), 1),
            "Dropped_Mean": round(float(np.mean(dropped_5km)), 2),
            "Dropped_Q75": round(float(np.percentile(dropped_5km, 75)), 1),
            "Dropped_Max": int(dropped_5km.max()),
            "Remaining_Min": int(rem_total_5km.min()),
            "Remaining_Median": round(float(np.median(rem_total_5km)), 1),
            "Remaining_Max": int(rem_total_5km.max()),
            "Min_Pos_Remaining": int(rem_pos_5km.min()),
            "Min_Ctl_Remaining": int(rem_ctl_5km.min()),
            "Unique_Models_Fitted": len(mask_cache),
        },
        {
            "Exclusion_Protocol": "Leave-One-Block-Out 0.50 deg (all 213 stations)",
            "Dropped_Min": int(np.min(lobo_dropped_counts)),
            "Dropped_Q25": round(float(np.percentile(lobo_dropped_counts, 25)), 1),
            "Dropped_Median": round(float(np.median(lobo_dropped_counts)), 1),
            "Dropped_Mean": round(float(np.mean(lobo_dropped_counts)), 2),
            "Dropped_Q75": round(float(np.percentile(lobo_dropped_counts, 75)), 1),
            "Dropped_Max": int(np.max(lobo_dropped_counts)),
            "Remaining_Min": int(len(model_df) - np.max(lobo_dropped_counts)),
            "Remaining_Median": round(float(len(model_df) - np.median(lobo_dropped_counts)), 1),
            "Remaining_Max": int(len(model_df) - np.min(lobo_dropped_counts)),
            "Min_Pos_Remaining": np.nan,
            "Min_Ctl_Remaining": np.nan,
            "Unique_Models_Fitted": int(stations["block_id"].nunique()),
        },
    ])

    subsets = {
        "all": stations,
        "no_overlap": stations[~stations["is_exact_overlap"]].copy(),
        "ge500": stations[stations["nearest_model_dist_m"] >= 500.0].copy(),
        "ge1000": stations[stations["nearest_model_dist_m"] >= 1000.0].copy(),
        "springs_only": stations[stations["source_type"] == "spring"].copy(),
    }

    score_cols = ["score_full_rf", "score_oof_5fold", "score_oof_lobo", "score_oof_5km"]
    if stations["raster_full_prob"].notna().sum() >= 200:
        score_cols = ["raster_full_prob"] + score_cols

    primary_vars = [v for v in ["mg_ca_molar_ratio", "mg_meq"] if v in stations.columns]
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
                        "source_spans_zero": bool(lo_src <= 0.0 <= hi_src) if np.isfinite(lo_src) else None,
                        "partial_source_prov_rho": round(float(p_sp), 4) if np.isfinite(p_sp) else np.nan,
                        "source_prov_ci_lo": round(float(lo_sp), 4) if np.isfinite(lo_sp) else np.nan,
                        "source_prov_ci_hi": round(float(hi_sp), 4) if np.isfinite(hi_sp) else np.nan,
                        "source_prov_spans_zero": bool(lo_sp <= 0.0 <= hi_sp) if np.isfinite(lo_sp) else None,
                    })
        boot_tables[n_draws] = pd.DataFrame(b_rows)

    return {
        "repro_auc": repro_auc,
        "repro_brier": repro_brier,
        "total_nan_213": total_nan_213,
        "n_in_blocks": n_in_blocks,
        "isolation_violations": isolation_violations,
        "stations": stations,
        "gis_meta_df": gis_meta_df,
        "excl_diag_df": excl_diag_df,
        "boot_499": boot_tables[499],
        "boot_1999": boot_tables[1999],
    }


# ==============================================================================
# CHECK 2: FAIR 2x2 CONFORMAL PREDICTION COMPARISON (IDENTICAL FINITE-SAMPLE Q)
# ==============================================================================
def conformal_quantile(scores: np.ndarray, alpha: float = 0.10, finite_sample: bool = True) -> float:
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if finite_sample:
        k = int(math.ceil((n + 1) * (1.0 - alpha)))
        k = min(max(k, 1), n)
        return float(s[k - 1])
    else:
        return float(np.quantile(s, 1.0 - alpha))


def evaluate_conformal_both_quantiles(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    spatial_folds: list,
    cal_mode: str,
    seed: int = 42,
    alpha: float = 0.10,
) -> tuple[dict, dict, list[dict]]:
    """
    Fits each proper-training RF ONCE per outer fold and evaluates BOTH
    Empirical_Q and FiniteSample_Q on the exact same calibration & test scores.
    """
    n = len(y)
    in0 = {False: np.zeros(n, dtype=bool), True: np.zeros(n, dtype=bool)}
    in1 = {False: np.zeros(n, dtype=bool), True: np.zeros(n, dtype=bool)}
    fold_logs = []

    for f_idx, (tr_idx, te_idx) in enumerate(spatial_folds):
        X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        if cal_mode == "random_split":
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + f_idx)
            prop_rel, cal_rel = next(sss.split(X_tr, y_tr))
        elif cal_mode == "block_split":
            uniq_blocks = np.unique(g_tr)
            if seed == 42:
                gkf_in = GroupKFold(n_splits=4)
                prop_rel, cal_rel = next(gkf_in.split(X_tr, y_tr, g_tr))
            else:
                rng = np.random.RandomState(seed * 100 + f_idx)
                perm_b = rng.permutation(uniq_blocks)
                n_cal_b = max(1, int(round(0.25 * len(uniq_blocks))))
                cal_mask = np.isin(g_tr, perm_b[:n_cal_b])
                cal_rel = np.where(cal_mask)[0]
                prop_rel = np.where(~cal_mask)[0]
        else:
            raise ValueError(cal_mode)

        rf = RandomForestClassifier(**RF_PARAMS)
        rf.fit(X_tr[prop_rel], y_tr[prop_rel])

        p_cal = rf.predict_proba(X_tr[cal_rel])
        s_cal = 1.0 - p_cal[np.arange(len(cal_rel)), y_tr[cal_rel]]
        p_te = rf.predict_proba(X_te)

        for fs in (False, True):
            q_hat = conformal_quantile(s_cal, alpha=alpha, finite_sample=fs)
            c0 = (1.0 - p_te[:, 0]) <= q_hat
            c1 = (1.0 - p_te[:, 1]) <= q_hat
            in0[fs][te_idx] = c0
            in1[fs][te_idx] = c1
            covered_f = np.where(y_te == 1, c1, c0)
            sizes_f = c0.astype(int) + c1.astype(int)
            fold_logs.append({
                "Protocol": f"{cal_mode} | {'FiniteSample_Q' if fs else 'Empirical_Q'}",
                "Fold": f_idx + 1,
                "n_proper_train": int(len(prop_rel)),
                "n_cal": int(len(cal_rel)),
                "n_test": int(len(te_idx)),
                "q_hat": round(q_hat, 4),
                "Fold_Coverage_pct": round(100.0 * float(covered_f.mean()), 2),
                "Fold_Mean_Size": round(float(sizes_f.mean()), 3),
            })

    summaries = {}
    for fs in (False, True):
        covered = np.where(y == 1, in1[fs], in0[fs])
        sizes = in0[fs].astype(int) + in1[fs].astype(int)
        summaries[fs] = {
            "Calibration_Split": "Random 25% split" if cal_mode == "random_split" else "Disjoint 0.50 deg blocks (~25%)",
            "Quantile_Rule": "Finite-sample ceil((n+1)(1-a))/n" if fs else "Standard empirical (1-a)",
            "Target_pct": round(100.0 * (1.0 - alpha), 2),
            "Empirical_Coverage_pct": round(100.0 * float(covered.mean()), 2),
            "Gap_pp": round(100.0 * (float(covered.mean()) - (1.0 - alpha)), 2),
            "Spring_Coverage_pct": round(100.0 * float(covered[y == 1].mean()), 2),
            "Control_Coverage_pct": round(100.0 * float(covered[y == 0].mean()), 2),
            "Mean_Set_Size": round(float(sizes.mean()), 3),
            "Empty_n": int((sizes == 0).sum()),
            "Singletons_n": int((sizes == 1).sum()),
            "Singletons_pct": round(100.0 * float((sizes == 1).mean()), 2),
            "Doubletons_n": int((sizes == 2).sum()),
            "Doubletons_pct": round(100.0 * float((sizes == 2).mean()), 2),
        }
    return summaries[False], summaries[True], fold_logs


def run_check2_conformal_fair(model_df: pd.DataFrame, n_stability_seeds: int = 20) -> dict:
    print("\n" + "=" * 76)
    print("  CHECK 2 — FAIR 2x2 CONFORMAL PREDICTION COMPARISON (IDENTICAL FINITE-SAMPLE Q)")
    print("=" * 76)

    X = model_df[FULL_FEATURES].to_numpy(dtype=np.float64)
    y = model_df["presence"].to_numpy(dtype=int)
    groups = make_block_id(model_df["lon"], model_df["lat"])
    gkf = GroupKFold(n_splits=5)
    spatial_folds = list(gkf.split(X, y, groups))

    rows_2x2 = []
    all_fold_logs = []
    for cm in ("random_split", "block_split"):
        s_emp, s_fs, flogs = evaluate_conformal_both_quantiles(X, y, groups, spatial_folds, cm, seed=42, alpha=0.10)
        rows_2x2.extend([s_emp, s_fs])
        all_fold_logs.extend(flogs)

    df_2x2 = pd.DataFrame(rows_2x2)
    df_folds = pd.DataFrame(all_fold_logs)

    print(f"[INFO] Running {n_stability_seeds}-seed stability check (both empirical & finite-sample quantiles)...")
    seed_rows = []
    for cm in ("random_split", "block_split"):
        cov_fs, sz_fs, sc_fs, cc_fs = [], [], [], []
        cov_em, sz_em = [], []
        for s in range(1, n_stability_seeds + 1):
            s_em, s_fs, _ = evaluate_conformal_both_quantiles(X, y, groups, spatial_folds, cm, seed=s, alpha=0.10)
            cov_em.append(s_em["Empirical_Coverage_pct"])
            sz_em.append(s_em["Mean_Set_Size"])
            cov_fs.append(s_fs["Empirical_Coverage_pct"])
            sz_fs.append(s_fs["Mean_Set_Size"])
            sc_fs.append(s_fs["Spring_Coverage_pct"])
            cc_fs.append(s_fs["Control_Coverage_pct"])
        lbl = f"Random 25% split ({n_stability_seeds} seeds)" if cm == "random_split" else f"Disjoint 0.50 deg blocks ({n_stability_seeds} seeds)"
        seed_rows.append({
            "Calibration_Split": lbl,
            "Quantile_Rule": "Standard empirical (1-a)",
            "Mean_Coverage_pct": round(float(np.mean(cov_em)), 2),
            "SD_Coverage_pp": round(float(np.std(cov_em, ddof=1)), 2) if n_stability_seeds > 1 else 0.0,
            "Min_Coverage_pct": round(float(np.min(cov_em)), 2),
            "Max_Coverage_pct": round(float(np.max(cov_em)), 2),
            "Mean_Spring_Cov_pct": np.nan,
            "Mean_Control_Cov_pct": np.nan,
            "Mean_Set_Size": round(float(np.mean(sz_em)), 3),
        })
        seed_rows.append({
            "Calibration_Split": lbl,
            "Quantile_Rule": "Finite-sample ceil((n+1)(1-a))/n",
            "Mean_Coverage_pct": round(float(np.mean(cov_fs)), 2),
            "SD_Coverage_pp": round(float(np.std(cov_fs, ddof=1)), 2) if n_stability_seeds > 1 else 0.0,
            "Min_Coverage_pct": round(float(np.min(cov_fs)), 2),
            "Max_Coverage_pct": round(float(np.max(cov_fs)), 2),
            "Mean_Spring_Cov_pct": round(float(np.mean(sc_fs)), 2),
            "Mean_Control_Cov_pct": round(float(np.mean(cc_fs)), 2),
            "Mean_Set_Size": round(float(np.mean(sz_fs)), 3),
        })
    df_seeds = pd.DataFrame(seed_rows)

    print(df_2x2[["Calibration_Split", "Quantile_Rule", "Empirical_Coverage_pct", "Gap_pp", "Mean_Set_Size", "Singletons_pct", "Doubletons_pct"]].to_string(index=False))
    print("\nMulti-Seed Stability Summary:")
    print(df_seeds.to_string(index=False))

    return {"conformal_2x2": df_2x2, "conformal_folds": df_folds, "conformal_20seeds": df_seeds}


# ==============================================================================
# CHECK 3: EXACT WGS 84 GEODESIC VS UTM 39N 1 KM BUFFER AUDIT & SENSITIVITY
# ==============================================================================
def compute_exact_geodesic_and_utm_distances(lons: np.ndarray, lats: np.ndarray, karst_gdf) -> pd.DataFrame:
    from pyproj import Geod, Transformer
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    geod = Geod(ellps="WGS84")
    k_wgs = karst_gdf.to_crs("EPSG:4326")
    k_u39 = karst_gdf.to_crs("EPSG:32639")
    k_u40 = karst_gdf.to_crs("EPSG:32640")

    def unary(g):
        fn = getattr(g, "union_all", None)
        return fn() if callable(fn) else g.unary_union

    u_wgs = unary(k_wgs.geometry)
    u_39 = unary(k_u39.geometry)
    u_40 = unary(k_u40.geometry)

    tf_to_39 = Transformer.from_crs("EPSG:4326", "EPSG:32639", always_xy=True)
    tf_from_39 = Transformer.from_crs("EPSG:32639", "EPSG:4326", always_xy=True)
    tf_to_40 = Transformer.from_crs("EPSG:4326", "EPSG:32640", always_xy=True)
    tf_from_40 = Transformer.from_crs("EPSG:32640", "EPSG:4326", always_xy=True)

    rows = []
    for i, (lo, la) in enumerate(zip(lons, lats)):
        p_wgs = Point(lo, la)
        x39, y39 = tf_to_39.transform(lo, la)
        x40, y40 = tf_to_40.transform(lo, la)
        p39 = Point(x39, y39)
        p40 = Point(x40, y40)

        d_u39 = float(p39.distance(u_39))
        d_u40 = float(p40.distance(u_40))

        if u_wgs.contains(p_wgs) or u_wgs.touches(p_wgs) or d_u39 == 0.0:
            d_geod = 0.0
        else:
            if lo < 54.0:
                _, np_poly = nearest_points(p39, u_39)
                nlo, nla = tf_from_39.transform(np_poly.x, np_poly.y)
            else:
                _, np_poly = nearest_points(p40, u_40)
                nlo, nla = tf_from_40.transform(np_poly.x, np_poly.y)
            _, _, d_geod = geod.inv(lo, la, nlo, nla)
            d_geod = float(d_geod)

        rows.append({
            "idx": i,
            "lon": round(float(lo), 6),
            "lat": round(float(la), 6),
            "utm_zone_true": "40N" if lo >= 54.0 else "39N",
            "dist_utm39_m": round(d_u39, 3),
            "dist_utm40_m": round(d_u40, 3),
            "dist_geodesic_wgs84_m": round(d_geod, 3),
            "diff_utm39_minus_geod_m": round(d_u39 - d_geod, 3),
        })
    return pd.DataFrame(rows)


def load_576_positive_springs_if_available(project_dir: Path) -> pd.DataFrame | None:
    flow_cand = locate_file(
        project_dir,
        [
            "03_phase1_clean/Alborz_All_Positive_Springs_576.csv",
            "03_phase1_clean/Alborz_Positive_Springs_576.csv",
            "03_phase1_clean/Alborz_Springs_Flow_Clean.csv",
            "03_phase1_clean/Alborz_Flow_Positive.csv",
        ],
        ["*576*.csv", "*576*.gpkg", "*Spring*Flow*.csv", "*Flow*Clean*.csv", "*debi*.csv", "*Debi*.csv"],
    )
    if flow_cand is None:
        return None
    try:
        if flow_cand.suffix.lower() == ".gpkg":
            import geopandas as gpd
            g = gpd.read_file(flow_cand).to_crs("EPSG:4326")
            df = pd.DataFrame({"lon": g.geometry.x, "lat": g.geometry.y})
        else:
            raw = pd.read_csv(flow_cand, low_memory=False)
            lo_c = detect_column(raw, ["lon", "longitude", "x_wgs", "x"])
            la_c = detect_column(raw, ["lat", "latitude", "y_wgs", "y"])
            if lo_c is None or la_c is None:
                return None
            df = raw[[lo_c, la_c]].rename(columns={lo_c: "lon", la_c: "lat"}).dropna()
            df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
            df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
            df = df.dropna()
            df = df[(df["lon"].between(48.0, 57.0)) & (df["lat"].between(35.0, 39.0))]
            df = df.assign(_lk=df["lon"].round(6), _ak=df["lat"].round(6)).drop_duplicates(["_lk", "_ak"])[["lon", "lat"]].reset_index(drop=True)
        print(f"[INFO] Loaded regional positive-flow spring archive: {flow_cand.name} (n = {len(df)} unique sites)")
        return df
    except Exception as exc:
        print(f"[WARN] Could not parse optional 576-spring file {flow_cand.name}: {exc}")
        return None


def run_check3_geodesic_buffer_audit(model_df: pd.DataFrame, project_dir: Path) -> dict:
    print("\n" + "=" * 76)
    print("  CHECK 3 — EXACT WGS 84 GEODESIC VS UTM 39N 1 KM BUFFER AUDIT")
    print("=" * 76)

    import geopandas as gpd

    karst_path = locate_file(
        project_dir,
        ["03_phase1_clean/Alborz_8Karst_Formations_WGS84.gpkg"],
        ["Alborz_8Karst_Formations_WGS84.gpkg", "*8Karst*.gpkg", "*karst_asl*.shp"],
    )
    if karst_path is None:
        print("[WARN] Could not find Alborz_8Karst_Formations_WGS84.gpkg; skipping vector geodesic buffer check.")
        return {"buffer_summary": pd.DataFrame([{"Metric": "Karst_vector_file", "Value": "NOT_FOUND"}]), "boundary_cases": pd.DataFrame(), "threshold_sens": pd.DataFrame()}

    karst_gdf = gpd.read_file(karst_path)
    print(f"[OK] Loaded 8 carbonate formations from: {karst_path.name} ({len(karst_gdf)} features)")

    springs_147 = model_df[model_df["presence"] == 1].reset_index(drop=True)
    dist_147 = compute_exact_geodesic_and_utm_distances(
        springs_147["lon"].to_numpy(dtype=float),
        springs_147["lat"].to_numpy(dtype=float),
        karst_gdf,
    )
    dist_147["raster_dist_karst_fm_m"] = springs_147["dist_karst_fm_m"].round(2)
    dist_147["is_karst_fm_csv"] = springs_147["is_karst_fm"].astype(int)

    east_mask = dist_147["lon"] >= 54.0
    n_east = int(east_mask.sum())
    max_abs_diff_all = float(dist_147["diff_utm39_minus_geod_m"].abs().max())
    max_abs_diff_east = float(dist_147.loc[east_mask, "diff_utm39_minus_geod_m"].abs().max()) if n_east > 0 else 0.0

    summary_rows = [
        {"Metric": "Screened springs audited", "Value": len(dist_147)},
        {"Metric": "Springs in eastern sector (lon >= 54E, UTM 40N)", "Value": n_east},
        {"Metric": "Springs directly on carbonate outcrop (geodesic = 0 m)", "Value": int((dist_147["dist_geodesic_wgs84_m"] == 0.0).sum())},
        {"Metric": "Max |UTM 39N - WGS84 Geodesic| across all 147 springs (m)", "Value": round(max_abs_diff_all, 3)},
        {"Metric": "Max |UTM 39N - WGS84 Geodesic| in eastern sector lon>=54E (m)", "Value": round(max_abs_diff_east, 3)},
        {"Metric": "Springs with exact WGS84 geodesic dist > 1,000.0 m", "Value": int((dist_147["dist_geodesic_wgs84_m"] > 1000.0).sum())},
        {"Metric": "Springs with exact UTM 39N vector dist > 1,000.0 m", "Value": int((dist_147["dist_utm39_m"] > 1000.0).sum())},
        {"Metric": "Springs with 100 m raster dist_karst_fm_m > 1,000.0 m", "Value": int((dist_147["raster_dist_karst_fm_m"] > 1000.0).sum())},
        {"Metric": "Max exact WGS84 geodesic distance among 147 springs (m)", "Value": round(float(dist_147["dist_geodesic_wgs84_m"].max()), 3)},
        {"Metric": "Max 100 m raster dist_karst_fm_m among 147 springs (m)", "Value": round(float(dist_147["raster_dist_karst_fm_m"].max()), 2)},
    ]

    boundary_cases = dist_147[
        (dist_147["dist_geodesic_wgs84_m"] >= 950.0) | (dist_147["raster_dist_karst_fm_m"] >= 950.0)
    ].sort_values("dist_geodesic_wgs84_m", ascending=False).reset_index(drop=True)

    sens_rows = []
    for thr in (0.0, 500.0, 1000.0, 2000.0):
        sens_rows.append({
            "Dataset": "Locked 147 springs",
            "Threshold_m": int(thr),
            "Count_Geodesic_WGS84": int((dist_147["dist_geodesic_wgs84_m"] <= thr).sum()),
            "Count_UTM39N_Vector": int((dist_147["dist_utm39_m"] <= thr).sum()),
            "Boundary_Reclassified_n": int(((dist_147["dist_geodesic_wgs84_m"] <= thr) != (dist_147["dist_utm39_m"] <= thr)).sum()),
        })

    df_576 = load_576_positive_springs_if_available(project_dir)
    if df_576 is not None and len(df_576) >= 147:
        dist_576 = compute_exact_geodesic_and_utm_distances(
            df_576["lon"].to_numpy(dtype=float),
            df_576["lat"].to_numpy(dtype=float),
            karst_gdf,
        )
        for thr in (0.0, 500.0, 1000.0, 2000.0):
            sens_rows.append({
                "Dataset": f"Positive-flow spring archive (n={len(dist_576)})",
                "Threshold_m": int(thr),
                "Count_Geodesic_WGS84": int((dist_576["dist_geodesic_wgs84_m"] <= thr).sum()),
                "Count_UTM39N_Vector": int((dist_576["dist_utm39_m"] <= thr).sum()),
                "Boundary_Reclassified_n": int(((dist_576["dist_geodesic_wgs84_m"] <= thr) != (dist_576["dist_utm39_m"] <= thr)).sum()),
            })
        near1k = dist_576[(dist_576["dist_geodesic_wgs84_m"] >= 900.0) & (dist_576["dist_geodesic_wgs84_m"] <= 1100.0)]
        summary_rows.append({
            "Metric": f"Archive sites (n={len(dist_576)}) crossing 1,000 m (Geod vs UTM39N)",
            "Value": int(((dist_576["dist_geodesic_wgs84_m"] <= 1000.0) != (dist_576["dist_utm39_m"] <= 1000.0)).sum()),
        })
        summary_rows.append({
            "Metric": "Archive sites within 900-1,100 m geodesic band",
            "Value": len(near1k),
        })

    buf_sum_df = pd.DataFrame(summary_rows)
    sens_df = pd.DataFrame(sens_rows)

    print(buf_sum_df.to_string(index=False))
    if len(boundary_cases) > 0:
        print("\nBoundary springs (>= 950 m geodesic or raster):")
        print(boundary_cases.to_string(index=False))
    print("\nDistance-Threshold Sensitivity:")
    print(sens_df.to_string(index=False))

    return {
        "buffer_summary": buf_sum_df,
        "boundary_cases": boundary_cases,
        "threshold_sens": sens_df,
        "dist_147_all": dist_147,
    }


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Alborz Karst Q1 — v10 Pre-Submission Technical Audit.")
    parser.add_argument("--project-dir", default=None, help="Path to Alborz_Karst_Q1 project folder")
    parser.add_argument("--out-dir", default="output_v10_checks", help="Output folder")
    args = parser.parse_args()

    project_dir = find_project_dir(args.project_dir)
    out_dir = Path(__file__).resolve().parent / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Project directory : {project_dir}")
    print(f"[INFO] Output directory  : {out_dir}")

    model_csv = locate_file(
        project_dir,
        ["05_phase4_features/alborz_karst_modeling_dataset.csv"],
        ["alborz_karst_modeling_dataset.csv"],
    )
    if model_csv is None:
        raise FileNotFoundError("Could not find alborz_karst_modeling_dataset.csv")
    model_df = pd.read_csv(model_csv)
    print(f"[OK] Loaded modeling dataset: n = {len(model_df)}")

    c1 = run_check1_spatial_oof_hydrochem(model_df, project_dir)
    c2 = run_check2_conformal_fair(model_df, n_stability_seeds=20)
    c3 = run_check3_geodesic_buffer_audit(model_df, project_dir)

    excel_out = out_dir / "Alborz_v10_Final_Checks.xlsx"
    with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
        c1["gis_meta_df"].to_excel(writer, sheet_name="01_GIS_Raster_Metadata", index=False)
        c1["excl_diag_df"].to_excel(writer, sheet_name="02_OOF_Exclusion_Diag", index=False)
        c1["boot_499"].to_excel(writer, sheet_name="03_OOF_Hydrochem_B499", index=False)
        c1["boot_1999"].to_excel(writer, sheet_name="04_OOF_Hydrochem_B1999", index=False)
        c2["conformal_2x2"].to_excel(writer, sheet_name="05_Conformal_2x2_Fair", index=False)
        c2["conformal_folds"].to_excel(writer, sheet_name="06_Conformal_FoldDetail", index=False)
        c2["conformal_20seeds"].to_excel(writer, sheet_name="07_Conformal_20Seeds", index=False)
        c3["buffer_summary"].to_excel(writer, sheet_name="08_Geodesic_Buffer_Audit", index=False)
        if len(c3["boundary_cases"]) > 0:
            c3["boundary_cases"].to_excel(writer, sheet_name="09_Boundary_Springs", index=False)
        if len(c3["threshold_sens"]) > 0:
            c3["threshold_sens"].to_excel(writer, sheet_name="10_Threshold_Sensitivity", index=False)

    c1["gis_meta_df"].to_csv(out_dir / "01_GIS_Raster_Metadata.csv", index=False)
    c1["excl_diag_df"].to_csv(out_dir / "02_OOF_Exclusion_Diag.csv", index=False)
    c1["boot_1999"].to_csv(out_dir / "04_OOF_Hydrochem_B1999.csv", index=False)
    c2["conformal_2x2"].to_csv(out_dir / "05_Conformal_2x2_Fair.csv", index=False)
    c2["conformal_20seeds"].to_csv(out_dir / "07_Conformal_20Seeds.csv", index=False)
    c3["buffer_summary"].to_csv(out_dir / "08_Geodesic_Buffer_Audit.csv", index=False)

    b1999 = c1["boot_1999"]
    oof_only = b1999[b1999["score_type"].isin(["score_oof_5fold", "score_oof_lobo", "score_oof_5km"])]
    lines = [
        "=== ALBORZ KARST Q1 — v10 FINAL PRE-SUBMISSION TECHNICAL CHECKS SUMMARY ===",
        "",
        "0. REPRODUCTION & ZERO-NAN VERIFICATION:",
        f"   Spatial 5-Fold ROC-AUC = {c1['repro_auc']:.6f} (expected 0.904947)",
        f"   Spatial 5-Fold Brier   = {c1['repro_brier']:.6f} (expected 0.119766)",
        f"   Total NaNs across ALL 12 predictors x 213 hydrochem stations = {c1['total_nan_213']}",
        f"   Hydrochem stations mapped to occupied 37 modeling blocks     = {c1['n_in_blocks']} / {len(c1['stations'])}",
        f"   5-Fold spatial block isolation violations                    = {c1['isolation_violations']}",
        "",
        "1A. OOF EXCLUSION DIAGNOSTICS (5 KM & LOBO):",
        c1["excl_diag_df"].to_string(index=False),
        "",
        "1B. ZERO-NAN HYDROCHEMICAL AUDIT — ALL 213 STATIONS (1,999 BOOTSTRAP DRAWS):",
        b1999[b1999["subset"] == "all"][[
            "score_type", "variable", "raw_rho",
            "partial_source_rho", "source_ci_lo", "source_ci_hi",
            "partial_source_prov_rho", "source_prov_ci_lo", "source_prov_ci_hi"
        ]].to_string(index=False),
        "",
        "1C. ZERO-NAN HYDROCHEMICAL AUDIT — 5-FOLD OOF ACROSS ALL SUBSETS (1,999 DRAWS):",
        b1999[b1999["score_type"] == "score_oof_5fold"][[
            "subset", "n", "variable", "raw_rho",
            "partial_source_rho", "source_ci_lo", "source_ci_hi",
            "partial_source_prov_rho", "source_prov_ci_lo", "source_prov_ci_hi"
        ]].to_string(index=False),
        "",
        "1D. TOTAL OOF ADJUSTED CI CHECK (48 COMBINATIONS: 3 OOF x 4 SUBSETS x 2 VARS x 2 CONTROLS):",
        f"   Source-adjusted CI spans zero           : {int(oof_only['source_spans_zero'].sum())} / 24",
        f"   Source x Province-adjusted CI spans zero: {int(oof_only['source_prov_spans_zero'].sum())} / 24",
        "",
        "2A. FAIR 2x2 CONFORMAL PREDICTION COMPARISON (SEED = 42, TARGET = 90.00%):",
        c2["conformal_2x2"][[
            "Calibration_Split", "Quantile_Rule", "Empirical_Coverage_pct", "Gap_pp",
            "Spring_Coverage_pct", "Control_Coverage_pct", "Mean_Set_Size", "Singletons_pct", "Doubletons_pct"
        ]].to_string(index=False),
        "",
        "2B. CONFORMAL 20-SEED STABILITY (BOTH QUANTILE RULES):",
        c2["conformal_20seeds"].to_string(index=False),
        "",
        "2C. CONFORMAL PER-FOLD DETAIL (FINITE-SAMPLE QUANTILE ROWS):",
        c2["conformal_folds"][c2["conformal_folds"]["Protocol"].str.contains("FiniteSample_Q")].to_string(index=False),
        "",
        "3A. EXACT WGS 84 GEODESIC VS UTM 39N 1 KM BUFFER AUDIT:",
        c3["buffer_summary"].to_string(index=False),
        "",
        "3B. BOUNDARY SPRINGS (>= 950 M GEODESIC OR RASTER):",
        c3["boundary_cases"].to_string(index=False) if len(c3["boundary_cases"]) > 0 else "   None >= 950 m",
        "",
        "3C. DISTANCE-THRESHOLD SENSITIVITY (0 m, 500 m, 1,000 m, 2,000 m):",
        c3["threshold_sens"].to_string(index=False) if len(c3["threshold_sens"]) > 0 else "   N/A",
        "",
        "4. EXACT 12-PREDICTOR GIS RASTER METADATA (FOR v10 METHODS):",
        c1["gis_meta_df"][[
            "feature", "source", "crs", "shape", "dtype", "nodata", "pixel_dx", "pixel_dy", "r_vs_294", "nan_at_213"
        ]].to_string(index=False),
    ]
    summary_path = out_dir / "SUMMARY_V10_CHECKS_FOR_GEMINI.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n[SAVED] Excel  :", excel_out)
    print("[SAVED] Summary:", summary_path)


if __name__ == "__main__":
    main()
