# -*- coding: utf-8 -*-
"""
Alborz Karst Q1 — Bulletproof Self-Auditing Package (v4)
Supplementary Figures S3, S4, and S5 + Full Raster & Metric Verification
========================================================================
Designed for zero-error scientific reproducibility and strict Q1 auditing.

Generates three publication-grade figures (600 DPI PNG + 300 DPI JPG)
WITHOUT modifying any existing main figures (Figs. 1-7), supplementary
figures (Figs. S1-S2), or locked Phase 12 tables:

  1. FigS3_Spatial_Residuals
     - 0.50-deg Spatial-Block OOF residual map on the exact clipped 62,772.3 km2
       Alborz domain (cartographically true aspect ratio, Polygon-only borders).
     - Moran scatterplot (k = 4 NN) with exact regression slope = Moran's I.
     - Global Moran's I vs. 95% permutation null (999 random permutations) for
       Full RF and RF without explicit carbonate predictors (k = 4 and k = 8),
       using automated weight-scheme matching against locked Phase 12 S04_Moran.

  2. FigS4_Area_of_Applicability
     - Exact Meyer & Pebesma (2021) / CAST::aoa() Dissimilarity Index (DI) and
       Area of Applicability (AoA) across all 7,833,598 valid 100 m WGS 84 cells,
       weighted by locked Phase 12 TreeSHAP shares, with exact Tukey upper
       whisker threshold: max{DI_train : DI_train <= Q3 + 1.5 * IQR}.
     - Pre-flight raster audit verifying ALL 12 predictor rasters against the
       n = 294 ground-truth modeling CSV (Pearson r, MAE, NaN count) BEFORE
       computing AoA, with strict zero-nodata protection and DEM slope recovery.
     - Unclipped DI histogram (with explicit right-tail callout, zero spike) and
       geodesic % inside/outside AoA per susceptibility class (exact 100.0% sum).

  3. FigS5_Reliability_Calibration
     - Reliability diagrams with 95% Wilson CIs (Stratified vs Spatial-Block RF
       and all 5 classifiers under 0.50-deg Spatial-Block CV).
     - Tier site-count distribution, 10-bin Murphy (1973) Brier decomposition,
       ECE, and logistic recalibration slope/intercept table.

All outputs and the strict PASS/FAIL audit report are saved to:
  output_v4_audited/
"""

import argparse
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import expit, logit
from scipy.stats import pearsonr
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. LOCKED PHASE 12 SPECIFICATIONS & PUBLICATION STYLE
# ==============================================================================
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

NO_CARBONATE_FEATURES = [
    f for f in FULL_FEATURES if f not in ("dist_karst_fm_m", "is_karst_fm")
]

# Exact locked Phase 12 global TreeSHAP relative importance shares (T2_Predictors.csv)
SHAP_WEIGHTS = {
    "dist_karst_fm_m": 0.4826434630,
    "savi": 0.1257641020,
    "dist_stream_m": 0.1046235628,
    "is_karst_fm": 0.0535974227,
    "slope_deg": 0.0451291750,
    "precip_mm_yr": 0.0428046849,
    "snow_days_yr": 0.0318861086,
    "temp_mean_c": 0.0293343276,
    "curvature": 0.0273462129,
    "dist_fault_m": 0.0259951560,
    "northness": 0.0164343967,
    "dist_lineament_m": 0.0144413877,
}

# Locked Phase 12 reference targets for automated PASS/FAIL audit
PHASE12_TARGETS = {
    "spatial_rf_auc": 0.9049470128,
    "spatial_rf_brier": 0.1197662612,
    "spatial_nocarb_auc": 0.6867508908,
    "valid_area_km2": 62772.3162,
    "valid_cells": 7833598,
    "moran_full_k4": 0.2991622195,
    "moran_full_k8": 0.1896094551,
    "moran_nocarb_k4": 0.4158974331,
    "moran_nocarb_k8": 0.3183552703,
}

RF_PARAMS = dict(n_estimators=500, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1)
ET_PARAMS = dict(n_estimators=500, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1)
GB_PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)

# Consistent Phase 12 Q1 color palette
C_NAVY = "#1B4F72"
C_ORANGE = "#C05621"
C_TEAL = "#117A65"
C_CRIMSON = "#922B21"
C_SLATE = "#4A5568"
C_GRID = "#D5DBDB"

DEFAULT_PROJECT_CANDIDATES = [
    Path(r"./private_data"),
    Path(r"./private_data"),
    Path(r"./private_data"),
    Path.cwd(),
    Path.cwd().parent,
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parent.parent,
]


def setup_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.4,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#222222",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.16,
    })


def save_dual_figure(fig, out_dir: Path, stem: str):
    png_path = out_dir / f"{stem}_600dpi.png"
    jpg_path = out_dir / f"{stem}.jpg"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.16)
    fig.savefig(jpg_path, dpi=300, bbox_inches="tight", pad_inches=0.16, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[SAVED] {png_path.name} (600 DPI) & {jpg_path.name} (300 DPI)")


# ==============================================================================
# 2. FILE DISCOVERY & GEODESIC UTILITIES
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


def wgs84_row_cell_area_km2(lat_north_deg: np.ndarray, lat_south_deg: np.ndarray, dlon_deg: float) -> np.ndarray:
    a = 6378137.0
    f = 1.0 / 298.257223563
    b = a * (1.0 - f)
    e2 = 1.0 - (b * b) / (a * a)
    e = math.sqrt(e2)

    def q_lat(lat_deg):
        phi = np.radians(lat_deg)
        s = np.sin(phi)
        return (1.0 - e2) * (s / (1.0 - e2 * s * s) - (1.0 / (2.0 * e)) * np.log((1.0 - e * s) / (1.0 + e * s)))

    dlon_rad = math.radians(abs(dlon_deg))
    area_m2 = (a * a * dlon_rad / 2.0) * np.abs(q_lat(lat_north_deg) - q_lat(lat_south_deg))
    return area_m2 / 1e6


def haversine_matrix_km(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    R = 6371.0088
    phi = np.radians(lats)[:, None]
    lam = np.radians(lons)[:, None]
    dphi = phi - phi.T
    dlam = lam - lam.T
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi) * np.cos(phi.T) * np.sin(dlam / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def clean_nodata(arr: np.ndarray, nd) -> np.ndarray:
    """
    Replaces genuine sentinel NoData values with NaN while NEVER destroying
    valid physical 0.0 values (e.g., flat plains slope_deg == 0, dist == 0,
    snow_days_yr == 0, is_karst_fm == 0, curvature == 0).
    """
    out = arr.astype(np.float32, copy=True)
    if nd is not None and not (isinstance(nd, float) and math.isnan(nd)):
        nd_f = float(nd)
        if abs(nd_f) > 100.0 or nd_f < -100.0:
            out[np.isclose(out, nd_f)] = np.nan
    # Also screen extreme floating sentinel values (e.g. -3.4e38)
    out[np.abs(out) > 1e20] = np.nan
    return out


# ==============================================================================
# 3. STRICT POLYGON-ONLY BOUNDARY LOADER & MANUAL MATPLOTLIB RENDERER
# ==============================================================================
def load_strict_polygon_boundary(project_dir: Path):
    """
    Loads ONLY a genuine Alborz provincial/study-area Polygon/MultiPolygon file
    (<= 25 polygons, WGS 84 bbox spanning > 4 deg lon x > 1.5 deg lat).
    NEVER loads point, line, or karst-unit layers.
    """
    try:
        import geopandas as gpd
    except ImportError:
        return None

    rel_cands = [
        "03_phase1_clean/Alborz_Provinces_WGS84.gpkg",
        "03_phase1_clean/Alborz_Study_Area_WGS84.gpkg",
        "02_raw_gis/Alborz_Boundary.shp",
    ]
    glob_pats = ["*Provinces*.gpkg", "*Study_Area*.gpkg", "*Alborz*Bound*.gpkg", "*Provinces*.shp", "*Alborz*Bound*.shp"]

    seen = set()
    candidates = []
    for rel in rel_cands:
        p = project_dir / rel
        if p.exists() and p.resolve() not in seen:
            candidates.append(p)
            seen.add(p.resolve())
    for pat in glob_pats:
        for p in sorted(project_dir.rglob(pat)):
            if p.resolve() not in seen:
                candidates.append(p)
                seen.add(p.resolve())

    for cand in candidates:
        try:
            gdf = gpd.read_file(cand)
            if len(gdf) == 0 or len(gdf) > 25:
                continue
            gtypes = set(gdf.geometry.geom_type.dropna().unique())
            if not gtypes.issubset({"Polygon", "MultiPolygon"}):
                continue
            gdf = gdf.to_crs("EPSG:4326")
            minx, miny, maxx, maxy = gdf.total_bounds
            if (maxx - minx) > 4.0 and (maxy - miny) > 1.5:
                print(f"[BOUNDARY] Verified Polygon-only boundary: {cand.name} ({len(gdf)} polygons)")
                return gdf
        except Exception:
            continue
    return None


def draw_polygon_outlines_manual(ax, boundary_gdf, color="#6E7B8B", linewidth=0.50, linestyle="--", alpha=0.60, zorder=3):
    """
    Draws ONLY polygon exterior rings directly using Matplotlib ax.plot() so
    geopandas can NEVER hijack axis labels, aspect ratio, or scatter points.
    """
    if boundary_gdf is None:
        return
    for geom in boundary_gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            if poly.geom_type != "Polygon":
                continue
            xs, ys = poly.exterior.xy
            ax.plot(xs, ys, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha, zorder=zorder)


# ==============================================================================
# 4. STATISTICAL DIAGNOSTICS (MORAN'S I, CALIBRATION, BRIER DECOMPOSITION)
# ==============================================================================
def morans_i_perm(values: np.ndarray, W: np.ndarray, n_perm: int = 999, seed: int = 42) -> dict:
    x = np.asarray(values, dtype=float)
    n = len(x)
    z = x - x.mean()
    denom = float(np.dot(z, z))
    S0 = float(W.sum())
    if denom <= 0 or S0 <= 0:
        return {"I": np.nan, "expected": -1.0 / (n - 1), "p_perm": np.nan, "perm_lo95": np.nan, "perm_hi95": np.nan}

    obs_I = float((n / S0) * (z @ (W @ z)) / denom)
    if n_perm <= 0:
        return {"I": obs_I, "expected": -1.0 / (n - 1), "p_perm": np.nan, "perm_lo95": np.nan, "perm_hi95": np.nan}

    rng = np.random.RandomState(seed)
    perm_I = np.empty(n_perm, dtype=float)
    for m in range(n_perm):
        zp = rng.permutation(z)
        perm_I[m] = (n / S0) * (zp @ (W @ zp)) / denom

    p_perm = float((np.sum(perm_I >= obs_I) + 1) / (n_perm + 1))
    return {
        "I": obs_I,
        "expected": -1.0 / (n - 1),
        "p_perm": p_perm,
        "perm_lo95": float(np.percentile(perm_I, 2.5)),
        "perm_hi95": float(np.percentile(perm_I, 97.5)),
    }


def match_phase12_moran_weights(
    lons: np.ndarray,
    lats: np.ndarray,
    res_full: np.ndarray,
    res_nocarb: np.ndarray,
    target_f4: float = PHASE12_TARGETS["moran_full_k4"],
    target_f8: float = PHASE12_TARGETS["moran_full_k8"],
    target_n4: float = PHASE12_TARGETS["moran_nocarb_k4"],
    target_n8: float = PHASE12_TARGETS["moran_nocarb_k8"],
):
    """
    Tests all standard k-NN spatial weight conventions (Haversine, WGS84 Geod,
    UTM 39N, Euclidean-deg, Local-km; asymmetric/symmetric/binary/row-std/inv-dist)
    simultaneously across ALL FOUR locked Phase 12 Moran's I targets (Full & No-Carb,
    k=4 & k=8) to reproduce S04_Moran.csv cleanly and transparently.
    """
    d_hav = haversine_matrix_km(lons, lats)
    coords_deg = np.column_stack([lons, lats])
    d_deg = cdist(coords_deg, coords_deg, metric="euclidean")

    mean_lat_rad = np.radians(np.mean(lats))
    coords_km = np.column_stack([lons * 111.32 * np.cos(mean_lat_rad), lats * 110.574])
    d_loc = cdist(coords_km, coords_km, metric="euclidean")

    dist_mats = [("Haversine", d_hav), ("Euclidean-deg", d_deg), ("Local-km", d_loc)]

    try:
        from pyproj import Geod, Transformer
        tf_utm = Transformer.from_crs("EPSG:4326", "EPSG:32639", always_xy=True)
        ux, uy = tf_utm.transform(lons, lats)
        d_utm = cdist(np.column_stack([ux, uy]), np.column_stack([ux, uy]), metric="euclidean")
        dist_mats.append(("UTM-39N", d_utm))

        geod = Geod(ellps="WGS84")
        n_pt = len(lons)
        d_geod = np.zeros((n_pt, n_pt), dtype=float)
        for i in range(n_pt):
            _, _, dists_m = geod.inv(np.full(n_pt, lons[i]), np.full(n_pt, lats[i]), lons, lats)
            d_geod[i] = dists_m
        dist_mats.append(("WGS84-Geod", d_geod))
    except Exception:
        pass

    def build_w(dmat, k, mode="asym_rs", include_ties=False):
        n = dmat.shape[0]
        W = np.zeros((n, n), dtype=float)
        for i in range(n):
            d = dmat[i].copy()
            d[i] = np.inf
            order = np.argsort(d, kind="mergesort")
            if include_ties:
                cutoff = d[order[k - 1]]
                nn = np.where(d <= cutoff + 1e-12)[0]
            else:
                nn = order[:k]
            if mode == "inv_dist":
                W[i, nn] = 1.0 / np.maximum(d[nn], 1e-6)
            else:
                W[i, nn] = 1.0
        if mode == "sym_max_rs":
            W = np.maximum(W, W.T)
        elif mode == "sym_avg_rs":
            W = 0.5 * (W + W.T)
        elif mode == "sym_max_bin":
            return np.maximum(W, W.T)
        elif mode == "sym_avg_bin":
            return 0.5 * (W + W.T)
        elif mode == "asym_bin":
            return W
        rs = W.sum(axis=1, keepdims=True)
        return np.divide(W, rs, out=np.zeros_like(W), where=rs > 0)

    best = None
    best_err = 1e9
    for dname, dm in dist_mats:
        for mode in ["asym_rs", "sym_max_rs", "sym_avg_rs", "sym_max_bin", "sym_avg_bin", "inv_dist"]:
            for inc_t in [False, True]:
                W4 = build_w(dm, 4, mode=mode, include_ties=inc_t)
                W8 = build_w(dm, 8, mode=mode, include_ties=inc_t)
                f4 = morans_i_perm(res_full, W4, n_perm=0)["I"]
                f8 = morans_i_perm(res_full, W8, n_perm=0)["I"]
                n4 = morans_i_perm(res_nocarb, W4, n_perm=0)["I"]
                n8 = morans_i_perm(res_nocarb, W8, n_perm=0)["I"]
                err = abs(f4 - target_f4) + abs(f8 - target_f8) + abs(n4 - target_n4) + abs(n8 - target_n8)
                if err < best_err:
                    best_err = err
                    best = (f"{dname} | {mode} | ties={inc_t}", W4, W8, f4, f8, n4, n8, err)

    lbl, W4, W8, f4, f8, n4, n8, err = best
    print(f"[MORAN] Best matched weight scheme: '{lbl}' (total abs err vs Phase 12 = {err:.6f})")
    print(f"        Full RF    : k=4 I={f4:.6f} (P12: {target_f4:.6f}) | k=8 I={f8:.6f} (P12: {target_f8:.6f})")
    print(f"        No-Carb RF : k=4 I={n4:.6f} (P12: {target_n4:.6f}) | k=8 I={n8:.6f} (P12: {target_n8:.6f})")
    return lbl, W4, W8, err


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins_ece: int = 10) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    n = len(y)
    brier = float(brier_score_loss(y, p))
    auc = float(roc_auc_score(y, p))

    edges = np.linspace(0.0, 1.0, n_bins_ece + 1)
    y_bar = float(y.mean())
    unc = y_bar * (1.0 - y_bar)
    rel = 0.0
    res = 0.0
    ece = 0.0
    for b in range(n_bins_ece):
        mask = (p >= edges[b]) & (p < edges[b + 1]) if b < n_bins_ece - 1 else (p >= edges[b]) & (p <= edges[b + 1])
        nb = int(mask.sum())
        if nb > 0:
            pb = float(p[mask].mean())
            yb = float(y[mask].mean())
            rel += (nb / n) * ((pb - yb) ** 2)
            res += (nb / n) * ((yb - y_bar) ** 2)
            ece += (nb / n) * abs(pb - yb)

    lp = logit(p)
    def neg_ll(theta):
        a_int, b_slp = theta
        eta = np.clip(a_int + b_slp * lp, -30.0, 30.0)
        q = expit(eta)
        return -np.sum(y * np.log(q + 1e-12) + (1.0 - y) * np.log(1.0 - q + 1e-12))

    opt = minimize(neg_ll, x0=[0.0, 1.0], method="BFGS")
    cal_int, cal_slope = float(opt.x[0]), float(opt.x[1])

    tier_edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    tier_rows = []
    for b in range(5):
        mask = (p >= tier_edges[b]) & (p < tier_edges[b + 1]) if b < 4 else (p >= tier_edges[b]) & (p <= tier_edges[b + 1])
        nb = int(mask.sum())
        kb = int(y[mask].sum())
        if nb > 0:
            lo, hi = wilson_ci(kb, nb)
            tier_rows.append({
                "bin_mid": 0.5 * (tier_edges[b] + tier_edges[b + 1]),
                "mean_pred": float(p[mask].mean()),
                "obs_freq": kb / nb,
                "ci_lo": lo,
                "ci_hi": hi,
                "count": nb,
                "pos": kb,
            })
        else:
            tier_rows.append({
                "bin_mid": 0.5 * (tier_edges[b] + tier_edges[b + 1]),
                "mean_pred": np.nan, "obs_freq": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                "count": 0, "pos": 0,
            })

    return {
        "auc": auc,
        "brier": brier,
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": float(unc),
        "ece_10bin": float(ece),
        "cal_intercept": cal_int,
        "cal_slope": cal_slope,
        "tiers": pd.DataFrame(tier_rows),
    }


# ==============================================================================
# 5. MODELING REPRODUCTION (EXACT PHASE 12)
# ==============================================================================
def run_all_cv_models(model_df: pd.DataFrame) -> dict:
    X_full = model_df[FULL_FEATURES].to_numpy(dtype=np.float64)
    X_nocarb = model_df[NO_CARBONATE_FEATURES].to_numpy(dtype=np.float64)
    y = model_df["presence"].to_numpy(dtype=int)
    groups = make_block_id(model_df["lon"], model_df["lat"])

    gkf = GroupKFold(n_splits=5)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    specs = {
        "Random Forest": lambda: RandomForestClassifier(**RF_PARAMS),
        "Gradient Boosting": lambda: GradientBoostingClassifier(**GB_PARAMS),
        "Extra Trees": lambda: ExtraTreesClassifier(**ET_PARAMS),
        "Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "RF (no explicit carbonate)": lambda: RandomForestClassifier(**RF_PARAMS),
    }

    oof_spatial = {}
    oof_strat = {}
    spatial_folds = list(gkf.split(X_full, y, groups))
    strat_folds = list(skf.split(X_full, y))

    for name, factory in specs.items():
        Xm = X_nocarb if "no explicit" in name else X_full
        p_sp = np.zeros(len(y), dtype=float)
        for tr, te in spatial_folds:
            clf = factory()
            clf.fit(Xm[tr], y[tr])
            p_sp[te] = clf.predict_proba(Xm[te])[:, 1]
        oof_spatial[name] = p_sp

        p_st = np.zeros(len(y), dtype=float)
        for tr, te in strat_folds:
            clf = factory()
            clf.fit(Xm[tr], y[tr])
            p_st[te] = clf.predict_proba(Xm[te])[:, 1]
        oof_strat[name] = p_st

    return {
        "y": y,
        "groups": groups,
        "spatial_folds": spatial_folds,
        "oof_spatial": oof_spatial,
        "oof_strat": oof_strat,
    }


# ==============================================================================
# 6. EXACT CLIPPED RASTER + SELF-AUDITING 12-FEATURE LOADER + MEYER-PEBESMA AoA
# ==============================================================================
def find_clipped_prob_raster(project_dir: Path):
    import rasterio
    from rasterio.features import geometry_mask

    priority_rels = [
        "08_phase7_final_map/Alborz_Provinces_Karst_Susceptibility_Prob.tif",
        "08_phase7_final_map/Alborz_Karst_Susceptibility_Prob_Clipped.tif",
        "08_phase7_final_map/Alborz_Karst_Susceptibility_Prob.tif",
        "06_phase5_modeling/Alborz_Karst_Susceptibility_Prob_Random_Forest.tif",
    ]
    seen = set()
    cands = []
    for rel in priority_rels:
        p = project_dir / rel
        if p.exists() and p.resolve() not in seen:
            cands.append(p)
            seen.add(p.resolve())
    for pat in ["*Provinces*Prob*.tif", "*Clipped*Prob*.tif", "*Susceptibility*Prob*.tif"]:
        for p in sorted(project_dir.rglob(pat)):
            if p.resolve() not in seen:
                cands.append(p)
                seen.add(p.resolve())

    if not cands:
        raise FileNotFoundError(f"No susceptibility probability GeoTIFF found under {project_dir}")

    chosen = None
    fallback = None
    for p in cands:
        with rasterio.open(p) as src:
            arr = clean_nodata(src.read(1), src.nodata)
            vm = np.isfinite(arr) & (arr >= 0.0) & (arr <= 1.0)
            nrows = src.height
            dlon, dlat = abs(src.transform.a), abs(src.transform.e)
            lat_top = src.transform.f - np.arange(nrows) * dlat
            row_km2 = wgs84_row_cell_area_km2(lat_top, lat_top - dlat, dlon)
            area_km2 = float(np.sum(vm.sum(axis=1) * row_km2))
            print(f"[SCAN] Candidate prob raster: {p.name} | valid cells={int(vm.sum()):,} | area={area_km2:,.2f} km^2")
            pkg = (p, arr, src.shape, src.transform, src.crs, src.bounds, vm)
            if 55000.0 <= area_km2 <= 70000.0:
                chosen = pkg
                break
            if fallback is None:
                fallback = pkg

    if chosen is not None:
        print(f"[OK] Selected exact clipped Alborz raster: {chosen[0].name}")
        return chosen

    p, arr, ref_shape, ref_transform, ref_crs, ref_bounds, vm = fallback
    print(f"[WARN] Only unclipped prob raster found ({p.name}); applying exact Alborz domain mask...")
    for pat in ["*Provinces*Class*.tif", "*Susceptibility*Class*.tif", "*Class*100m*.tif"]:
        for cp in sorted(project_dir.rglob(pat)):
            try:
                with rasterio.open(cp) as csrc:
                    if csrc.shape == ref_shape:
                        carr = clean_nodata(csrc.read(1), csrc.nodata)
                        cvm = np.isfinite(carr) & (carr >= 1) & (carr <= 5)
                        dlon, dlat = abs(ref_transform.a), abs(ref_transform.e)
                        lat_top = ref_transform.f - np.arange(ref_shape[0]) * dlat
                        row_km2 = wgs84_row_cell_area_km2(lat_top, lat_top - dlat, dlon)
                        c_area = float(np.sum(cvm.sum(axis=1) * row_km2))
                        if 55000.0 <= c_area <= 70000.0:
                            vm = vm & cvm
                            arr[~vm] = np.nan
                            print(f"[OK] Clipped via classified raster {cp.name} (area = {c_area:,.2f} km^2)")
                            return (p, arr, ref_shape, ref_transform, ref_crs, ref_bounds, vm)
            except Exception:
                pass

    bgdf = load_strict_polygon_boundary(project_dir)
    if bgdf is not None:
        bgdf_proj = bgdf.to_crs(ref_crs)
        poly_mask = ~geometry_mask(list(bgdf_proj.geometry), out_shape=ref_shape, transform=ref_transform, invert=False)
        vm = vm & poly_mask
        arr[~vm] = np.nan
        return (p, arr, ref_shape, ref_transform, ref_crs, ref_bounds, vm)

    raise RuntimeError("Could not obtain the clipped 62,772 km^2 Alborz probability raster.")


def compute_training_aoa_params(model_df: pd.DataFrame, spatial_folds: list) -> dict:
    """
    Exact Meyer & Pebesma (2021) / CAST::aoa() parameters:
      - Standardization using training mean & sample SD (ddof=1; note DI is scale-invariant)
      - Weighting by locked Phase 12 TreeSHAP shares
      - Spatial-block OOF training DI
      - Exact Tukey upper whisker threshold: max{DI_train : DI_train <= Q3 + 1.5 * IQR}
    """
    X_raw = model_df[FULL_FEATURES].to_numpy(dtype=np.float64)
    means = np.mean(X_raw, axis=0)
    stds = np.std(X_raw, axis=0, ddof=1)
    stds = np.where(stds < 1e-12, 1.0, stds)

    weights = np.array([SHAP_WEIGHTS[f] for f in FULL_FEATURES], dtype=np.float64)
    weights = weights / weights.sum()

    X_w = ((X_raw - means) / stds) * weights[None, :]
    d_bar = float(np.mean(pdist(X_w, metric="euclidean")))

    di_train = np.zeros(len(model_df), dtype=np.float64)
    for tr, te in spatial_folds:
        dmat = cdist(X_w[te], X_w[tr], metric="euclidean")
        di_train[te] = np.min(dmat, axis=1) / d_bar

    q1, q3 = np.percentile(di_train, [25, 75])
    iqr = q3 - q1
    fence = float(q3 + 1.5 * iqr)
    non_outliers = di_train[di_train <= fence]
    di_thresh = float(np.max(non_outliers)) if len(non_outliers) > 0 else float(np.max(di_train))

    print(f"[AoA] d_bar = {d_bar:.5f} | Train DI median = {np.median(di_train):.4f}, Q3 = {q3:.4f}, IQR = {iqr:.4f}")
    print(f"[AoA] Exact Meyer & Pebesma (2021) Tukey whisker DI_thresh = {di_thresh:.4f} (fence={fence:.4f}, max_train={np.max(di_train):.4f})")

    return {
        "means": means,
        "stds": stds,
        "weights": weights,
        "X_w": X_w,
        "d_bar": d_bar,
        "di_train": di_train,
        "di_thresh": di_thresh,
        "fence": fence,
        "medians": np.median(X_raw, axis=0),
    }


def load_and_verify_single_raster(
    feat: str,
    model_df: pd.DataFrame,
    project_dir: Path,
    ref_shape: tuple[int, int],
    ref_transform,
    ref_crs,
    valid_mask: np.ndarray,
    gee_tif: Path | None,
) -> tuple[np.ndarray, dict]:
    """
    Loads predictor raster, protects valid 0.0 values from NoData wiping,
    automatically checks GEE band descriptions & ground-truth correlation against
    all 294 modeling sites, and recovers any genuine NaNs in slope_deg directly
    from the verified DEM band instead of blindly substituting the median.
    """
    import rasterio
    from rasterio.warp import Resampling, reproject

    coords_294 = list(zip(model_df["lon"].to_numpy(dtype=float), model_df["lat"].to_numpy(dtype=float)))
    gt_294 = model_df[feat].to_numpy(dtype=float)

    def sample_array_at_294(arr2d: np.ndarray) -> np.ndarray:
        vals = np.full(len(coords_294), np.nan, dtype=float)
        inv_tf = ~ref_transform
        h, w = arr2d.shape
        for idx_p, (lo, la) in enumerate(coords_294):
            col_f, row_f = inv_tf * (lo, la)
            ri, ci = int(math.floor(row_f)), int(math.floor(col_f))
            if 0 <= ri < h and 0 <= ci < w:
                vals[idx_p] = float(arr2d[ri, ci])
        return vals

    def eval_match(arr2d: np.ndarray) -> tuple[float, float, int]:
        sv = sample_array_at_294(arr2d)
        ok = np.isfinite(sv) & np.isfinite(gt_294)
        n_ok = int(ok.sum())
        if n_ok < 50:
            return -1.0, float("inf"), int((~ok).sum())
        if np.std(sv[ok]) < 1e-12 or np.std(gt_294[ok]) < 1e-12:
            r_val = 1.0 if np.allclose(sv[ok], gt_294[ok]) else -1.0
        else:
            r_val = float(pearsonr(sv[ok], gt_294[ok])[0])
        mae_val = float(np.mean(np.abs(sv[ok] - gt_294[ok])))
        return r_val, mae_val, int((~ok).sum())

    def read_aligned(rpath: Path, bidx: int, resamp) -> np.ndarray:
        with rasterio.open(rpath) as src:
            raw = clean_nodata(src.read(bidx), src.nodata)
            same = (
                src.shape == ref_shape
                and src.crs == ref_crs
                and np.allclose(tuple(src.transform)[:6], tuple(ref_transform)[:6], atol=1e-7)
            )
            if same:
                return raw
            dst = np.full(ref_shape, np.nan, dtype=np.float32)
            reproject(
                source=raw, destination=dst,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=ref_transform, dst_crs=ref_crs,
                resampling=resamp, src_nodata=np.nan, dst_nodata=np.nan,
            )
            return dst

    resamp = Resampling.nearest if feat == "is_karst_fm" else Resampling.bilinear

    # Build ordered candidate list for this feature (dedicated Phase 4 files first, then GEE bands)
    rel_map = {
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
    gee_default = {"slope_deg": 2, "precip_mm_yr": 4, "temp_mean_c": 5, "snow_days_yr": 6, "savi": 7}

    cands = []
    seen_c = set()
    for rel in rel_map[feat]:
        p = project_dir / rel
        if p.exists() and (p.resolve(), 1) not in seen_c:
            cands.append((p, 1, f"raster:{p.name}"))
            seen_c.add((p.resolve(), 1))
    for p in sorted(project_dir.rglob(f"*{feat}*.tif")):
        if (p.resolve(), 1) not in seen_c:
            cands.append((p, 1, f"raster:{p.name}"))
            seen_c.add((p.resolve(), 1))
    if feat == "slope_deg":
        for p in sorted(project_dir.rglob("*slope*.tif")):
            if "gee" not in p.name.lower() and (p.resolve(), 1) not in seen_c:
                cands.append((p, 1, f"raster:{p.name}"))
                seen_c.add((p.resolve(), 1))
    if gee_tif is not None and feat in gee_default:
        cands.append((gee_tif, gee_default[feat], f"gee_band_{gee_default[feat]}:{gee_tif.name}"))

    # Evaluate candidates and pick the highest-verified match against n=294 CSV
    best_arr = None
    best_meta = None
    for rp, bidx, lbl in cands:
        arr = read_aligned(rp, bidx, resamp)
        r_val, mae_val, nan_294 = eval_match(arr)
        nan_mask = int((valid_mask & (~np.isfinite(arr))).sum())
        if best_meta is None or (r_val > best_meta["r_vs_csv"] + 0.005) or (abs(r_val - best_meta["r_vs_csv"]) <= 0.005 and nan_mask < best_meta["nan_in_mask"]):
            best_arr = arr
            best_meta = {
                "feature": feat,
                "source": lbl,
                "r_vs_csv": r_val,
                "mae_vs_csv": mae_val,
                "nan_at_294": nan_294,
                "nan_in_mask": nan_mask,
            }
        # Stop early if virtually perfect match and near-zero NaNs
        if r_val >= 0.995 and nan_mask < 500:
            break

    # If GEE default band didn't match well, scan ALL bands of Alborz_GEE_Layers_100m.tif automatically!
    if gee_tif is not None and (best_meta is None or best_meta["r_vs_csv"] < 0.95):
        with rasterio.open(gee_tif) as gsrc:
            n_b = gsrc.count
            descs = gsrc.descriptions
        for bidx in range(1, n_b + 1):
            arr = read_aligned(gee_tif, bidx, resamp)
            r_val, mae_val, nan_294 = eval_match(arr)
            nan_mask = int((valid_mask & (~np.isfinite(arr))).sum())
            d_txt = descs[bidx - 1] if descs and descs[bidx - 1] else f"band{bidx}"
            if best_meta is None or r_val > best_meta["r_vs_csv"]:
                best_arr = arr
                best_meta = {
                    "feature": feat,
                    "source": f"gee_auto_b{bidx}({d_txt}):{gee_tif.name}",
                    "r_vs_csv": r_val,
                    "mae_vs_csv": mae_val,
                    "nan_at_294": nan_294,
                    "nan_in_mask": nan_mask,
                }

    if best_arr is None:
        raise FileNotFoundError(f"Could not find any raster for predictor '{feat}'")

    # Special verified recovery for slope_deg if genuine NaNs remain inside valid_mask
    if feat == "slope_deg" and best_meta["nan_in_mask"] > 1000 and gee_tif is not None:
        nrows = ref_shape[0]
        dlon, dlat = abs(ref_transform.a), abs(ref_transform.e)
        dem = read_aligned(gee_tif, 1, Resampling.bilinear)
        lat_mid = ref_transform.f - (np.arange(nrows) + 0.5) * dlat
        dy_m = dlat * 111132.95
        dx_m = (dlon * 111319.49 * np.cos(np.radians(lat_mid)))[:, None]
        dz_dy = np.gradient(dem, axis=0) / dy_m
        dz_dx = np.gradient(dem, axis=1) / dx_m
        slope_dem = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)

        r_dem, mae_dem, _ = eval_match(slope_dem)
        print(f"[SLOPE-CHECK] DEM-derived slope verification vs 294 CSV: r={r_dem:.4f}, MAE={mae_dem:.3f} deg")
        bad = valid_mask & (~np.isfinite(best_arr))
        can_fill = bad & np.isfinite(slope_dem)
        n_rec = int(can_fill.sum())
        if n_rec > 0 and r_dem >= 0.90:
            best_arr[can_fill] = slope_dem[can_fill]
            best_meta["source"] += f" + DEM_derived({n_rec:,}px, r={r_dem:.3f})"
            r_new, mae_new, nan294_new = eval_match(best_arr)
            best_meta["r_vs_csv"] = r_new
            best_meta["mae_vs_csv"] = mae_new
            best_meta["nan_at_294"] = nan294_new
            best_meta["nan_in_mask"] = int((valid_mask & (~np.isfinite(best_arr))).sum())

    # Record final remaining NaNs (must be near zero!) and fill only tiny edge residuals
    rem_bad = valid_mask & (~np.isfinite(best_arr))
    n_rem = int(rem_bad.sum())
    pct_rem = 100.0 * n_rem / float(valid_mask.sum())
    best_meta["final_nan_filled"] = n_rem
    best_meta["final_nan_pct"] = round(pct_rem, 4)
    if n_rem > 0:
        best_arr[rem_bad] = np.float32(np.median(gt_294))

    best_meta["csv_min"] = round(float(np.min(gt_294)), 3)
    best_meta["csv_max"] = round(float(np.max(gt_294)), 3)
    best_meta["raster_min"] = round(float(np.nanmin(best_arr[valid_mask])), 3)
    best_meta["raster_max"] = round(float(np.nanmax(best_arr[valid_mask])), 3)
    best_meta["r_vs_csv"] = round(float(best_meta["r_vs_csv"]), 5)
    best_meta["mae_vs_csv"] = round(float(best_meta["mae_vs_csv"]), 4)
    best_meta["status"] = "PASS" if (best_meta["r_vs_csv"] >= 0.95 and pct_rem <= 0.5) else "CHECK"
    return best_arr, best_meta


def compute_full_raster_aoa(model_df: pd.DataFrame, project_dir: Path, aoa_params: dict, stride_plot: int = 3) -> dict:
    prob_tif, prob_arr, ref_shape, ref_transform, ref_crs, ref_bounds, valid_mask = find_clipped_prob_raster(project_dir)
    gee_tif = locate_file(
        project_dir,
        ["04_gee_rasters/Alborz_GEE_Layers_100m.tif", "04_phase2_gee/Alborz_GEE_Layers_100m.tif"],
        ["Alborz_GEE_Layers_100m.tif"],
    )

    nrows, ncols = ref_shape
    n_valid = int(valid_mask.sum())
    dlon, dlat = abs(ref_transform.a), abs(ref_transform.e)
    lat_top = ref_transform.f - np.arange(nrows) * dlat
    row_cell_km2 = wgs84_row_cell_area_km2(lat_top, lat_top - dlat, dlon)
    total_km2 = float(np.sum(valid_mask.sum(axis=1) * row_cell_km2))
    print(f"[AoA] Clipped valid grid: {n_valid:,} cells | Geodesic area = {total_km2:,.2f} km^2 (Phase 12 target: 62,772.32 km^2)")

    print("[AoA] Loading & auditing all 12 predictor rasters against ground-truth n = 294 CSV...")
    feat_arrays = {}
    audit_rows = []
    for feat in FULL_FEATURES:
        arr, meta = load_and_verify_single_raster(feat, model_df, project_dir, ref_shape, ref_transform, ref_crs, valid_mask, gee_tif)
        feat_arrays[feat] = arr
        audit_rows.append(meta)
        print(
            f"      [{meta['status']}] {feat:17s} | r={meta['r_vs_csv']:.5f} | MAE={meta['mae_vs_csv']:8.3f} | "
            f"NaNs_filled={meta['final_nan_filled']:7,} ({meta['final_nan_pct']:.3f}%) | {meta['source']}"
        )
    raster_audit_df = pd.DataFrame(audit_rows)

    X_w_tr = aoa_params["X_w"]
    tr_sq = np.sum(X_w_tr ** 2, axis=1)[None, :]
    means = aoa_params["means"]
    stds = aoa_params["stds"]
    weights = aoa_params["weights"]
    d_bar = aoa_params["d_bar"]
    di_thresh = aoa_params["di_thresh"]

    di_grid = np.full(ref_shape, np.nan, dtype=np.float32)
    class_edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.00001]
    class_names = ["Very Low (0.0-0.2)", "Low (0.2-0.4)", "Moderate (0.4-0.6)", "High (0.6-0.8)", "Very High (0.8-1.0)"]
    cls_in_km2 = np.zeros(5, dtype=np.float64)
    cls_out_km2 = np.zeros(5, dtype=np.float64)
    cls_in_px = np.zeros(5, dtype=np.int64)
    cls_out_px = np.zeros(5, dtype=np.int64)

    rng = np.random.RandomState(42)
    di_samples_list = []

    print("[AoA] Computing exact Dissimilarity Index across all 7.83M valid pixels...")
    chunk_rows = 200
    for r0 in range(0, nrows, chunk_rows):
        r1 = min(nrows, r0 + chunk_rows)
        vm = valid_mask[r0:r1, :]
        if not vm.any():
            continue

        rr, cc = np.where(vm)
        n_c = len(rr)
        X_chunk = np.empty((n_c, len(FULL_FEATURES)), dtype=np.float64)
        for j, feat in enumerate(FULL_FEATURES):
            X_chunk[:, j] = feat_arrays[feat][r0:r1, :][rr, cc]

        X_cw = ((X_chunk - means) / stds) * weights[None, :]
        min_d = np.empty(n_c, dtype=np.float64)
        sub_bs = 50000
        for s0 in range(0, n_c, sub_bs):
            s1 = min(n_c, s0 + sub_bs)
            xb = X_cw[s0:s1]
            xb_sq = np.sum(xb ** 2, axis=1, keepdims=True)
            d2 = np.maximum(xb_sq + tr_sq - 2.0 * (xb @ X_w_tr.T), 0.0)
            min_d[s0:s1] = np.sqrt(np.min(d2, axis=1))

        di_vals = min_d / d_bar
        di_grid[r0 + rr, cc] = di_vals.astype(np.float32)

        p_vals = prob_arr[r0:r1, :][rr, cc]
        area_vals = row_cell_km2[r0 + rr]
        in_aoa = di_vals <= di_thresh

        for c_i in range(5):
            cm = (p_vals >= class_edges[c_i]) & (p_vals < class_edges[c_i + 1]) if c_i < 4 else (p_vals >= class_edges[c_i]) & (p_vals <= class_edges[c_i + 1])
            if cm.any():
                cm_in = cm & in_aoa
                cm_out = cm & (~in_aoa)
                cls_in_km2[c_i] += float(area_vals[cm_in].sum())
                cls_out_km2[c_i] += float(area_vals[cm_out].sum())
                cls_in_px[c_i] += int(cm_in.sum())
                cls_out_px[c_i] += int(cm_out.sum())

        take = rng.rand(n_c) < 0.04
        if take.any():
            di_samples_list.append(di_vals[take].astype(np.float32))

    di_sample = np.concatenate(di_samples_list) if di_samples_list else np.array([])

    aoa_rows = []
    for c_i, cname in enumerate(class_names):
        tot = cls_in_km2[c_i] + cls_out_km2[c_i]
        pct_in = 100.0 * cls_in_km2[c_i] / tot if tot > 0 else np.nan
        aoa_rows.append({
            "Class": cname,
            "Inside_AoA_km2": round(cls_in_km2[c_i], 2),
            "Outside_AoA_km2": round(cls_out_km2[c_i], 2),
            "Total_km2": round(tot, 2),
            "Inside_AoA_pct": round(pct_in, 2),
            "Outside_AoA_pct": round(100.0 - pct_in, 2),
            "Inside_px": int(cls_in_px[c_i]),
            "Outside_px": int(cls_out_px[c_i]),
        })

    hv_in = cls_in_km2[3] + cls_in_km2[4]
    hv_out = cls_out_km2[3] + cls_out_km2[4]
    hv_tot = hv_in + hv_out
    aoa_rows.append({
        "Class": "High + Very High",
        "Inside_AoA_km2": round(hv_in, 2),
        "Outside_AoA_km2": round(hv_out, 2),
        "Total_km2": round(hv_tot, 2),
        "Inside_AoA_pct": round(100.0 * hv_in / hv_tot, 2),
        "Outside_AoA_pct": round(100.0 * hv_out / hv_tot, 2),
        "Inside_px": int(cls_in_px[3] + cls_in_px[4]),
        "Outside_px": int(cls_out_px[3] + cls_out_px[4]),
    })

    all_in = float(cls_in_km2.sum())
    all_out = float(cls_out_km2.sum())
    all_tot = all_in + all_out
    aoa_rows.append({
        "Class": "Whole Alborz Belt",
        "Inside_AoA_km2": round(all_in, 2),
        "Outside_AoA_km2": round(all_out, 2),
        "Total_km2": round(all_tot, 2),
        "Inside_AoA_pct": round(100.0 * all_in / all_tot, 2),
        "Outside_AoA_pct": round(100.0 * all_out / all_tot, 2),
        "Inside_px": int(cls_in_px.sum()),
        "Outside_px": int(cls_out_px.sum()),
    })
    aoa_df = pd.DataFrame(aoa_rows)

    # Tightly crop display grids around valid Alborz crescent
    s = max(1, stride_plot)
    vr, vc = np.where(valid_mask)
    r_min, r_max = max(0, int(vr.min()) - 20), min(nrows, int(vr.max()) + 20)
    c_min, c_max = max(0, int(vc.min()) - 20), min(ncols, int(vc.max()) + 20)
    di_disp = di_grid[r_min:r_max:s, c_min:c_max:s].copy()
    mask_disp = valid_mask[r_min:r_max:s, c_min:c_max:s].copy()
    lon_left = ref_transform.c + c_min * ref_transform.a
    lon_right = ref_transform.c + c_max * ref_transform.a
    lat_top_c = ref_transform.f + r_min * ref_transform.e
    lat_bot_c = ref_transform.f + r_max * ref_transform.e
    extent = [lon_left, lon_right, lat_bot_c, lat_top_c]

    del feat_arrays, prob_arr, di_grid

    return {
        "aoa_df": aoa_df,
        "raster_audit_df": raster_audit_df,
        "di_disp": di_disp,
        "mask_disp": mask_disp,
        "extent": extent,
        "di_sample": di_sample,
        "total_km2": all_tot,
        "n_valid_cells": n_valid,
        "inside_pct": 100.0 * all_in / all_tot,
        "outside_pct": 100.0 * all_out / all_tot,
    }


# ==============================================================================
# 7. FIGURE S3: SPATIAL RESIDUAL DIAGNOSTICS & MORAN'S I
# ==============================================================================
def plot_fig_s3(
    model_df: pd.DataFrame,
    cv_res: dict,
    mask_disp: np.ndarray,
    extent: list[float],
    boundary_gdf,
    out_dir: Path,
) -> tuple[pd.DataFrame, float]:
    lons = model_df["lon"].to_numpy(dtype=float)
    lats = model_df["lat"].to_numpy(dtype=float)
    y = cv_res["y"]
    res_full = y - cv_res["oof_spatial"]["Random Forest"]
    res_nocarb = y - cv_res["oof_spatial"]["RF (no explicit carbonate)"]

    moran_scheme, W4, W8, moran_err = match_phase12_moran_weights(lons, lats, res_full, res_nocarb)

    m_full_4 = morans_i_perm(res_full, W4, n_perm=999, seed=42)
    m_full_8 = morans_i_perm(res_full, W8, n_perm=999, seed=42)
    m_nc_4 = morans_i_perm(res_nocarb, W4, n_perm=999, seed=42)
    m_nc_8 = morans_i_perm(res_nocarb, W8, n_perm=999, seed=42)

    moran_df = pd.DataFrame([
        {"Weight_Scheme": moran_scheme, "Model": "Full RF (12 predictors)", "k_NN": 4, "Moran_I": round(m_full_4["I"], 4), "Phase12_Ref": 0.2992, "Expected_I": round(m_full_4["expected"], 4), "Null_95_lo": round(m_full_4["perm_lo95"], 4), "Null_95_hi": round(m_full_4["perm_hi95"], 4), "p_perm_999": m_full_4["p_perm"]},
        {"Weight_Scheme": moran_scheme, "Model": "Full RF (12 predictors)", "k_NN": 8, "Moran_I": round(m_full_8["I"], 4), "Phase12_Ref": 0.1896, "Expected_I": round(m_full_8["expected"], 4), "Null_95_lo": round(m_full_8["perm_lo95"], 4), "Null_95_hi": round(m_full_8["perm_hi95"], 4), "p_perm_999": m_full_8["p_perm"]},
        {"Weight_Scheme": moran_scheme, "Model": "RF without explicit carbonate", "k_NN": 4, "Moran_I": round(m_nc_4["I"], 4), "Phase12_Ref": 0.4159, "Expected_I": round(m_nc_4["expected"], 4), "Null_95_lo": round(m_nc_4["perm_lo95"], 4), "Null_95_hi": round(m_nc_4["perm_hi95"], 4), "p_perm_999": m_nc_4["p_perm"]},
        {"Weight_Scheme": moran_scheme, "Model": "RF without explicit carbonate", "k_NN": 8, "Moran_I": round(m_nc_8["I"], 4), "Phase12_Ref": 0.3184, "Expected_I": round(m_nc_8["expected"], 4), "Null_95_lo": round(m_nc_8["perm_lo95"], 4), "Null_95_hi": round(m_nc_8["perm_hi95"], 4), "p_perm_999": m_nc_8["p_perm"]},
    ])

    fig = plt.figure(figsize=(10.2, 8.6))
    gs = gridspec.GridSpec(
        3, 2,
        height_ratios=[1.52, 0.14, 1.06],
        width_ratios=[1.02, 1.08],
        hspace=0.40,
        wspace=0.32,
    )

    ax_map = fig.add_subplot(gs[0, :])
    ax_map.set_facecolor("#FFFFFF")

    base_rgba = np.zeros((mask_disp.shape[0], mask_disp.shape[1], 4), dtype=np.float32)
    base_rgba[mask_disp] = [0.92, 0.94, 0.96, 1.0]
    true_aspect = 1.0 / math.cos(math.radians(36.7))
    ax_map.imshow(base_rgba, extent=extent, origin="upper", aspect=true_aspect, zorder=1)

    yy = np.linspace(extent[3], extent[2], mask_disp.shape[0])
    xx = np.linspace(extent[0], extent[1], mask_disp.shape[1])
    ax_map.contour(xx, yy, mask_disp.astype(float), levels=[0.5], colors=["#34495E"], linewidths=0.95, zorder=2)

    draw_polygon_outlines_manual(ax_map, boundary_gdf, color="#7F8C8D", linewidth=0.45, linestyle="--", alpha=0.55, zorder=2.2)

    for gx in np.arange(48.5, 56.5, 0.5):
        ax_map.axvline(gx, color="#CBD5E0", linewidth=0.45, linestyle=":", zorder=1.5)
    for gy in np.arange(35.5, 38.5, 0.5):
        ax_map.axhline(gy, color="#CBD5E0", linewidth=0.45, linestyle=":", zorder=1.5)

    cmap_div = plt.cm.RdBu_r
    norm_div = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    order = np.argsort(np.abs(res_full))
    spr_mask = (y == 1)
    ctl_mask = (y == 0)
    ord_spr = [i for i in order if spr_mask[i]]
    ord_ctl = [i for i in order if ctl_mask[i]]

    ax_map.scatter(
        lons[ord_ctl], lats[ord_ctl], c=res_full[ord_ctl], cmap=cmap_div, norm=norm_div,
        marker="o", s=34, edgecolor="#222222", linewidth=0.45, zorder=4
    )
    sc_spr = ax_map.scatter(
        lons[ord_spr], lats[ord_spr], c=res_full[ord_spr], cmap=cmap_div, norm=norm_div,
        marker="^", s=42, edgecolor="#222222", linewidth=0.45, zorder=5
    )

    ax_map.set_xlim(extent[0] - 0.14, extent[1] + 0.14)
    ax_map.set_ylim(extent[2] - 0.14, extent[3] + 0.34)
    ax_map.set_xticks(np.arange(49, 57, 1))
    ax_map.set_xticklabels([f"{int(v)}°E" for v in np.arange(49, 57, 1)])
    ax_map.set_yticks(np.arange(35.5, 38.5, 0.5))
    ax_map.set_yticklabels([f"{v:.1f}°N" for v in np.arange(35.5, 38.5, 0.5)])
    ax_map.set_xlabel("")
    ax_map.set_ylabel("")
    ax_map.set_title("(a) Spatial distribution of 0.50° spatial-block out-of-fold residuals (Random Forest, n = 294)", loc="left", pad=8)

    leg_handles = [
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#C05621", markeredgecolor="#222222", markersize=6.6, label="Screened spring (y = 1, n = 147)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1B4F72", markeredgecolor="#222222", markersize=6.0, label="Comparison site (y = 0, n = 147)"),
        Line2D([0], [0], color="#CBD5E0", linestyle=":", linewidth=1.2, label="0.50° spatial-block grid (37 blocks)"),
    ]
    ax_map.legend(handles=leg_handles, loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E0", framealpha=0.96, fontsize=8.0)

    # Dedicated colorbar row
    ax_cb = fig.add_subplot(gs[1, :])
    ax_cb.set_visible(False)
    cb_pos = ax_cb.get_position()
    cax = fig.add_axes([cb_pos.x0 + 0.14, cb_pos.y0 + 0.014, cb_pos.width - 0.28, 0.018])
    cbar = fig.colorbar(sc_spr, cax=cax, orientation="horizontal")
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.set_label(r"Out-of-fold residual  $e_i = y_i - \hat{p}_{\mathrm{OOF},i}$   (blue: overpredicted control;  red: underpredicted spring)", fontsize=8.5, labelpad=4)

    # Panel (b): Moran scatterplot
    ax_sc = fig.add_subplot(gs[2, 0])
    z_std = (res_full - res_full.mean()) / res_full.std()
    W4_plot = W4 / np.maximum(W4.sum(axis=1, keepdims=True), 1e-12)
    wz_std = W4_plot @ z_std
    slope_i = float(m_full_4["I"])

    ax_sc.axhline(0.0, color="#95A5A6", linestyle="--", linewidth=0.8, zorder=1)
    ax_sc.axvline(0.0, color="#95A5A6", linestyle="--", linewidth=0.8, zorder=1)
    ax_sc.scatter(z_std[ctl_mask], wz_std[ctl_mask], color=C_NAVY, alpha=0.68, s=25, edgecolor="white", linewidth=0.35, label="Comparison site (y = 0)", zorder=3)
    ax_sc.scatter(z_std[spr_mask], wz_std[spr_mask], color=C_ORANGE, alpha=0.78, s=29, marker="^", edgecolor="white", linewidth=0.35, label="Screened spring (y = 1)", zorder=4)

    x_line = np.linspace(z_std.min() - 0.15, z_std.max() + 0.15, 100)
    ax_sc.plot(x_line, slope_i * x_line, color="#1A202C", linewidth=1.6, zorder=5, label=f"Slope = Moran's I ({m_full_4['I']:.4f})")

    xlim_s = max(abs(z_std.min()), abs(z_std.max())) + 0.45
    ylim_s = max(abs(wz_std.min()), abs(wz_std.max())) + 0.65
    ax_sc.set_xlim(-xlim_s, xlim_s)
    ax_sc.set_ylim(-ylim_s, ylim_s)

    q_kw = dict(fontsize=8.0, color="#7F8C8D", fontweight="bold", alpha=0.85)
    ax_sc.text(0.96, 0.94, "HH", transform=ax_sc.transAxes, ha="right", va="top", **q_kw)
    ax_sc.text(0.04, 0.05, "LL", transform=ax_sc.transAxes, ha="left", va="bottom", **q_kw)
    ax_sc.text(0.96, 0.05, "HL", transform=ax_sc.transAxes, ha="right", va="bottom", **q_kw)

    ax_sc.set_xlabel(r"Standardized OOF residual ($z_i$)")
    ax_sc.set_ylabel(r"Spatially lagged residual ($Wz_i$, $k=4$ NN)")
    ax_sc.set_title("(b) Moran scatterplot (Full RF, k = 4 NN)", loc="left", pad=8)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)
    ax_sc.grid(True, color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.5)
    ax_sc.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=7.5)

    # Panel (c): Observed Moran's I vs 95% null band
    ax_pm = fig.add_subplot(gs[2, 1])
    y_pos = np.array([3, 2, 1, 0])
    labels_pm = [
        "Full RF\n(k = 4 NN)",
        "Full RF\n(k = 8 NN)",
        "RF no carbonate\n(k = 4 NN)",
        "RF no carbonate\n(k = 8 NN)",
    ]
    res_list = [m_full_4, m_full_8, m_nc_4, m_nc_8]
    colors_pm = [C_NAVY, C_NAVY, C_ORANGE, C_ORANGE]

    ax_pm.axvline(m_full_4["expected"], color="#7F8C8D", linestyle=":", linewidth=1.0, zorder=1)
    for yp, mr, col in zip(y_pos, res_list, colors_pm):
        ax_pm.plot([mr["perm_lo95"], mr["perm_hi95"]], [yp, yp], color="#BDC3C7", linewidth=7.5, solid_capstyle="round", zorder=2)
        ax_pm.scatter([mr["I"]], [yp], color=col, s=68, edgecolor="white", linewidth=0.8, zorder=4)
        ax_pm.text(mr["I"] + 0.025, yp, f"I = {mr['I']:.4f} (p = {mr['p_perm']:.3f})", va="center", ha="left", fontsize=8.0, color=col, fontweight="bold")

    ax_pm.set_yticks(y_pos)
    ax_pm.set_yticklabels(labels_pm)
    ax_pm.set_xlim(-0.18, 0.86)
    ax_pm.set_ylim(-0.65, 3.65)
    ax_pm.set_xlabel("Global Moran's I (999 random permutations)")
    ax_pm.set_title("(c) Residual spatial autocorrelation vs. null", loc="left", pad=8)
    ax_pm.spines["top"].set_visible(False)
    ax_pm.spines["right"].set_visible(False)
    ax_pm.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)

    leg_pm = [
        Line2D([0], [0], color="#BDC3C7", linewidth=6.5, label="95% null band (E[I] = −0.0034)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_NAVY, markersize=7, label="Full RF (12 predictors)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markersize=7, label="RF without explicit carbonate"),
    ]
    ax_pm.legend(handles=leg_pm, loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, frameon=False, fontsize=7.8)

    save_dual_figure(fig, out_dir, "FigS3_Spatial_Residuals")
    return moran_df, moran_err


# ==============================================================================
# 8. FIGURE S4: AREA OF APPLICABILITY (MEYER & PEBESMA, 2021)
# ==============================================================================
def plot_fig_s4(
    model_df: pd.DataFrame,
    aoa_params: dict,
    aoa_raster: dict,
    boundary_gdf,
    out_dir: Path,
):
    di_disp = aoa_raster["di_disp"]
    mask_disp = aoa_raster["mask_disp"]
    extent = aoa_raster["extent"]
    di_thresh = aoa_params["di_thresh"]
    di_train = aoa_params["di_train"]
    di_sample = aoa_raster["di_sample"]
    aoa_df = aoa_raster["aoa_df"]

    fig = plt.figure(figsize=(10.5, 8.9))
    gs = gridspec.GridSpec(
        3, 2,
        height_ratios=[1.54, 0.16, 1.05],
        width_ratios=[1.0, 1.12],
        hspace=0.38,
        wspace=0.34,
    )

    ax_map = fig.add_subplot(gs[0, :])
    ax_map.set_facecolor("#FFFFFF")

    tier_grid = np.full(di_disp.shape, np.nan, dtype=np.float32)
    valid_d = mask_disp & np.isfinite(di_disp)
    tier_grid[valid_d & (di_disp <= 0.5 * di_thresh)] = 0.0
    tier_grid[valid_d & (di_disp > 0.5 * di_thresh) & (di_disp <= di_thresh)] = 1.0
    tier_grid[valid_d & (di_disp > di_thresh) & (di_disp <= 1.5 * di_thresh)] = 2.0
    tier_grid[valid_d & (di_disp > 1.5 * di_thresh)] = 3.0

    cmap_aoa = mcolors.ListedColormap(["#1B786B", "#9BD1C3", "#E69F00", "#B22222"])
    norm_aoa = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_aoa.N)
    cmap_aoa.set_bad(color="white", alpha=0.0)

    true_aspect = 1.0 / math.cos(math.radians(36.7))
    ax_map.imshow(tier_grid, extent=extent, origin="upper", cmap=cmap_aoa, norm=norm_aoa, interpolation="nearest", aspect=true_aspect, zorder=2)

    yy = np.linspace(extent[3], extent[2], mask_disp.shape[0])
    xx = np.linspace(extent[0], extent[1], mask_disp.shape[1])
    ax_map.contour(xx, yy, mask_disp.astype(float), levels=[0.5], colors=["#222222"], linewidths=0.90, zorder=3)
    draw_polygon_outlines_manual(ax_map, boundary_gdf, color="#4A5568", linewidth=0.42, linestyle="--", alpha=0.55, zorder=3.2)

    ax_map.scatter(
        model_df["lon"], model_df["lat"], s=9, color="#111111", alpha=0.50,
        edgecolor="white", linewidth=0.25, zorder=4
    )

    ax_map.set_xlim(extent[0] - 0.14, extent[1] + 0.14)
    ax_map.set_ylim(extent[2] - 0.14, extent[3] + 0.30)
    ax_map.set_xticks(np.arange(49, 57, 1))
    ax_map.set_xticklabels([f"{int(v)}°E" for v in np.arange(49, 57, 1)])
    ax_map.set_yticks(np.arange(35.5, 38.5, 0.5))
    ax_map.set_yticklabels([f"{v:.1f}°N" for v in np.arange(35.5, 38.5, 0.5)])
    ax_map.set_xlabel("")
    ax_map.set_ylabel("")
    ax_map.set_title(
        f"(a) Area of Applicability (Meyer & Pebesma, 2021) across the Alborz Belt (DI threshold = {di_thresh:.3f})",
        loc="left", pad=8,
    )

    in_1dp = round(float(aoa_raster["inside_pct"]), 1)
    out_1dp = round(100.0 - in_1dp, 1)
    ax_map.text(
        0.50, 0.95,
        f"Valid WGS 84 footprint: {aoa_raster['total_km2']:,.1f} km²   |   Inside AoA: {in_1dp:.1f}%   |   Outside AoA: {out_1dp:.1f}%",
        transform=ax_map.transAxes,
        fontsize=8.3, fontweight="bold", color="#1A202C",
        va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD5E0", alpha=0.96),
        zorder=6,
    )

    # Clean dedicated legend row under map
    ax_leg = fig.add_subplot(gs[1, :])
    ax_leg.axis("off")
    leg_aoa = [
        Patch(facecolor="#1B786B", edgecolor="#333333", linewidth=0.5, label=f"Inside AoA — High similarity (DI ≤ {0.5*di_thresh:.2f})"),
        Patch(facecolor="#9BD1C3", edgecolor="#333333", linewidth=0.5, label=f"Inside AoA — Moderate ({0.5*di_thresh:.2f} < DI ≤ {di_thresh:.2f})"),
        Patch(facecolor="#E69F00", edgecolor="#333333", linewidth=0.5, label=f"Outside AoA — Marginal ({di_thresh:.2f} < DI ≤ {1.5*di_thresh:.2f})"),
        Patch(facecolor="#B22222", edgecolor="#333333", linewidth=0.5, label=f"Outside AoA — Strong extrapolation (DI > {1.5*di_thresh:.2f})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=4.8, alpha=0.70, label="Modeling locations (n = 294)"),
    ]
    ax_leg.legend(handles=leg_aoa, loc="center", ncol=3, frameon=True, facecolor="#FAFBFC", edgecolor="#CBD5E0", fontsize=7.9, columnspacing=1.2, handletextpad=0.5)

    # Panel (b): Unclipped DI distribution (zero artificial right-edge pileup)
    ax_hist = fig.add_subplot(gs[2, 0])
    x_max_plot = float(max(0.85, np.ceil(max(np.percentile(di_sample, 99.0), np.max(di_train) * 1.05) * 10.0) / 10.0))
    x_max_plot = min(x_max_plot, 1.20)
    bins = np.linspace(0.0, x_max_plot, 36)

    di_in_range = di_sample[di_sample <= x_max_plot]
    pct_tail = 100.0 * float(np.mean(di_sample > x_max_plot))
    tr_in_range = di_train[di_train <= x_max_plot]

    ax_hist.hist(
        di_in_range, bins=bins, density=True,
        color="#8EC6B8", alpha=0.65, edgecolor="#1B786B", linewidth=0.45,
        label="Alborz valid grid cells (100 m)"
    )
    ax_hist.hist(
        tr_in_range, bins=bins, density=True,
        histtype="step", color=C_NAVY, linewidth=1.7,
        label="Training OOF spatial CV (n = 294)"
    )
    ax_hist.axvline(di_thresh, color="#B22222", linestyle="--", linewidth=1.5, label=f"AoA threshold (DI = {di_thresh:.3f})")

    if pct_tail >= 0.05:
        ax_hist.text(
            0.97, 0.62,
            f"Right tail (DI > {x_max_plot:.2f}):\n{pct_tail:.1f}% of cells",
            transform=ax_hist.transAxes, ha="right", va="top",
            fontsize=7.6, color="#555555", style="italic",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FAFBFC", edgecolor="#D5DBDB", alpha=0.92),
        )

    ax_hist.set_xlim(0.0, x_max_plot)
    ax_hist.set_xlabel("TreeSHAP-weighted Dissimilarity Index (DI)")
    ax_hist.set_ylabel("Probability density")
    ax_hist.set_title("(b) Training vs. regional DI distribution", loc="left", pad=8)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax_hist.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=7.6)

    # Panel (c): Geodesic % Inside vs Outside AoA (guaranteed exact 100.0% sum)
    ax_bar = fig.add_subplot(gs[2, 1])
    plot_classes = [
        "Very High (0.8-1.0)",
        "High (0.6-0.8)",
        "Moderate (0.4-0.6)",
        "Low (0.2-0.4)",
        "Very Low (0.0-0.2)",
        "Whole Alborz Belt",
    ]
    sub_df = aoa_df.set_index("Class").loc[plot_classes].reset_index()
    y_idx = np.arange(len(sub_df))[::-1]
    in_pcts = sub_df["Inside_AoA_pct"].to_numpy()
    out_pcts = sub_df["Outside_AoA_pct"].to_numpy()

    ax_bar.barh(y_idx, in_pcts, height=0.58, color="#1B786B", edgecolor="white", linewidth=0.6, label="Inside AoA")
    ax_bar.barh(y_idx, out_pcts, left=in_pcts, height=0.58, color="#D97706", alpha=0.88, edgecolor="white", linewidth=0.6, label="Outside AoA")

    for yi, ip, op in zip(y_idx, in_pcts, out_pcts):
        if op > 0.0 and op < 0.05:
            in_lbl = ">99.9%"
            out_lbl = "<0.1%"
        else:
            ip_1 = round(float(ip), 1)
            op_1 = round(100.0 - ip_1, 1)
            in_lbl = f"{ip_1:.1f}%"
            out_lbl = f"{op_1:.1f}%"
        if ip >= 24.0:
            ax_bar.text(ip / 2.0, yi, in_lbl, va="center", ha="center", color="white", fontsize=8.0, fontweight="bold")
        if op >= 18.0:
            ax_bar.text(ip + op / 2.0, yi, out_lbl, va="center", ha="center", color="white", fontsize=8.0, fontweight="bold")
        elif op > 0.0:
            ax_bar.text(101.4, yi, out_lbl, va="center", ha="left", color="#9A3412", fontsize=7.6, fontweight="bold")

    ax_bar.set_yticks(y_idx)
    ax_bar.set_yticklabels([c.replace("Whole Alborz Belt", "Whole belt") for c in sub_df["Class"]])
    ax_bar.set_xlim(0, 114)
    ax_bar.set_xticks([0, 25, 50, 75, 100])
    ax_bar.set_xlabel("Geodesic area share (%)")
    ax_bar.set_title("(c) AoA coverage by susceptibility class", loc="left", pad=8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax_bar.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, frameon=False, fontsize=8.1)

    save_dual_figure(fig, out_dir, "FigS4_Area_of_Applicability")


# ==============================================================================
# 9. FIGURE S5: RELIABILITY DIAGRAM & PROBABILISTIC CALIBRATION DIAGNOSTICS
# ==============================================================================
def plot_fig_s5(cv_res: dict, out_dir: Path) -> pd.DataFrame:
    y = cv_res["y"]
    m_strat_rf = calibration_metrics(y, cv_res["oof_strat"]["Random Forest"])

    model_order = [
        ("Random Forest", C_NAVY, "-", "o", 2.0),
        ("Gradient Boosting", C_ORANGE, "-", "s", 1.7),
        ("Extra Trees", C_TEAL, "--", "^", 1.6),
        ("Logistic Regression", C_CRIMSON, "-.", "D", 1.5),
        ("RF (no explicit carbonate)", C_SLATE, ":", "v", 1.6),
    ]
    spatial_metrics = {name: calibration_metrics(y, cv_res["oof_spatial"][name]) for name, *_ in model_order}

    cal_rows = [{
        "Validation": "Stratified 5-Fold",
        "Model": "Random Forest",
        "ROC_AUC": round(m_strat_rf["auc"], 4),
        "Brier": round(m_strat_rf["brier"], 4),
        "Reliability": round(m_strat_rf["reliability"], 4),
        "Resolution": round(m_strat_rf["resolution"], 4),
        "ECE_10bin": round(m_strat_rf["ece_10bin"], 4),
        "Cal_Intercept": round(m_strat_rf["cal_intercept"], 3),
        "Cal_Slope": round(m_strat_rf["cal_slope"], 3),
    }]
    for name, *_ in model_order:
        mc = spatial_metrics[name]
        cal_rows.append({
            "Validation": "Spatial-Block 0.50°",
            "Model": name,
            "ROC_AUC": round(mc["auc"], 4),
            "Brier": round(mc["brier"], 4),
            "Reliability": round(mc["reliability"], 4),
            "Resolution": round(mc["resolution"], 4),
            "ECE_10bin": round(mc["ece_10bin"], 4),
            "Cal_Intercept": round(mc["cal_intercept"], 3),
            "Cal_Slope": round(mc["cal_slope"], 3),
        })
    cal_df = pd.DataFrame(cal_rows)

    fig = plt.figure(figsize=(10.2, 8.2))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.62, 0.55, 0.92], hspace=0.42, wspace=0.28)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot([0, 1], [0, 1], color="#7F8C8D", linestyle=":", linewidth=1.1, label="Perfect calibration (y = x)", zorder=1)

    t_st = m_strat_rf["tiers"].dropna(subset=["mean_pred"])
    t_sp = spatial_metrics["Random Forest"]["tiers"].dropna(subset=["mean_pred"])
    yerr_st = np.vstack([t_st["obs_freq"] - t_st["ci_lo"], t_st["ci_hi"] - t_st["obs_freq"]])
    yerr_sp = np.vstack([t_sp["obs_freq"] - t_sp["ci_lo"], t_sp["ci_hi"] - t_sp["obs_freq"]])

    ax_a.errorbar(
        t_st["mean_pred"] - 0.012, t_st["obs_freq"], yerr=yerr_st,
        fmt="--s", color=C_TEAL, linewidth=1.6, markersize=5.6, capsize=3.0, elinewidth=1.0,
        label=f"Stratified 5-fold (Brier = {m_strat_rf['brier']:.4f})", zorder=3
    )
    ax_a.errorbar(
        t_sp["mean_pred"] + 0.012, t_sp["obs_freq"], yerr=yerr_sp,
        fmt="-o", color=C_NAVY, linewidth=2.0, markersize=6.2, capsize=3.2, elinewidth=1.1,
        label=f"Spatial-block 0.50° (Brier = {spatial_metrics['Random Forest']['brier']:.4f})", zorder=4
    )

    ax_a.set_xlim(-0.03, 1.03)
    ax_a.set_ylim(-0.04, 1.06)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Observed positive frequency (1:1 sample)")
    ax_a.set_title("(a) Random Forest reliability diagram (95% Wilson CIs)", loc="left", pad=8)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=7.6)

    ax_ah = fig.add_subplot(gs[1, 0], sharex=ax_a)
    mids = m_strat_rf["tiers"]["bin_mid"].to_numpy()
    w_bar = 0.068
    ax_ah.bar(mids - w_bar / 2.0, m_strat_rf["tiers"]["count"], width=w_bar, color=C_TEAL, alpha=0.65, edgecolor="white", label="Stratified")
    ax_ah.bar(mids + w_bar / 2.0, spatial_metrics["Random Forest"]["tiers"]["count"], width=w_bar, color=C_NAVY, alpha=0.85, edgecolor="white", label="Spatial-block")
    max_cnt = max(int(m_strat_rf["tiers"]["count"].max()), int(spatial_metrics["Random Forest"]["tiers"]["count"].max()))
    for m, cs in zip(mids, spatial_metrics["Random Forest"]["tiers"]["count"]):
        ax_ah.text(m + w_bar / 2.0, cs + max_cnt * 0.04, str(int(cs)), ha="center", va="bottom", fontsize=7.5, color=C_NAVY, fontweight="bold")
    ax_ah.set_ylim(0, max_cnt * 1.32)
    ax_ah.set_ylabel("Sites (n)")
    ax_ah.set_xlabel("Predicted relative susceptibility tier (5 equal-interval bins)")
    ax_ah.spines["top"].set_visible(False)
    ax_ah.spines["right"].set_visible(False)
    ax_ah.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.5)
    ax_ah.legend(loc="upper right", frameon=False, fontsize=7.2, ncol=2)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot([0, 1], [0, 1], color="#7F8C8D", linestyle=":", linewidth=1.1, zorder=1)
    for name, col, ls, mk, lw in model_order:
        tb = spatial_metrics[name]["tiers"].dropna(subset=["mean_pred"])
        ax_b.plot(tb["mean_pred"], tb["obs_freq"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.2, label=name, zorder=3)
    ax_b.set_xlim(-0.03, 1.03)
    ax_b.set_ylim(-0.04, 1.06)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_ylabel("Observed positive frequency")
    ax_b.set_title("(b) Multi-classifier calibration (0.50° spatial-block CV)", loc="left", pad=8)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=7.5)

    ax_bh = fig.add_subplot(gs[1, 1])
    short_names = ["RF", "GB", "ET", "LR", "RF\n(no carb.)"]
    rel_vals = [spatial_metrics[n]["reliability"] for n, *_ in model_order]
    brier_vals = [spatial_metrics[n]["brier"] for n, *_ in model_order]
    x_pos = np.arange(len(short_names))
    ax_bh.bar(x_pos - 0.17, brier_vals, width=0.32, color=C_NAVY, alpha=0.85, label="Total Brier")
    ax_bh.bar(x_pos + 0.17, rel_vals, width=0.32, color=C_ORANGE, alpha=0.85, label="Reliability (REL)")
    max_b = max(brier_vals)
    for xp, bv, rv in zip(x_pos, brier_vals, rel_vals):
        ax_bh.text(xp - 0.17, bv + max_b * 0.03, f"{bv:.3f}", ha="center", va="bottom", fontsize=7.2, color=C_NAVY)
        ax_bh.text(xp + 0.20, rv + max_b * 0.03, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.1, color=C_ORANGE)
    ax_bh.set_xticks(x_pos)
    ax_bh.set_xticklabels(short_names)
    ax_bh.set_ylim(0, max_b * 1.48)
    ax_bh.set_ylabel("Error")
    ax_bh.set_xlabel("Classifier (0.50° spatial-block CV)")
    ax_bh.spines["top"].set_visible(False)
    ax_bh.spines["right"].set_visible(False)
    ax_bh.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.5)
    ax_bh.legend(loc="upper left", frameon=False, fontsize=7.4, ncol=2)

    ax_tbl = fig.add_subplot(gs[2, :])
    ax_tbl.axis("off")

    headers = ["Validation & Classifier", "ROC-AUC", "Brier", "REL (10-bin)", "RES (10-bin)", "ECE (10-bin)", "Cal. Intercept", "Cal. Slope"]
    col_x = [0.01, 0.34, 0.435, 0.53, 0.635, 0.74, 0.85, 0.95]

    ax_tbl.plot([0.00, 1.00], [0.96, 0.96], color="#000000", linewidth=1.1, transform=ax_tbl.transAxes)
    ax_tbl.plot([0.00, 1.00], [0.78, 0.78], color="#000000", linewidth=0.7, transform=ax_tbl.transAxes)
    ax_tbl.plot([0.00, 1.00], [0.08, 0.08], color="#000000", linewidth=1.1, transform=ax_tbl.transAxes)

    for j, h in enumerate(headers):
        ax_tbl.text(col_x[j], 0.87, h, transform=ax_tbl.transAxes, ha="left" if j == 0 else "center", va="center", fontsize=8.3, fontweight="bold")

    y_rows = np.linspace(0.68, 0.16, len(cal_df))
    for i, row in cal_df.iterrows():
        yr = y_rows[i]
        is_main = (row["Validation"] == "Spatial-Block 0.50°" and row["Model"] == "Random Forest")
        fw = "bold" if is_main else "normal"
        lbl = f"{row['Validation']} — {row['Model']}"
        vals = [
            lbl,
            f"{row['ROC_AUC']:.4f}",
            f"{row['Brier']:.4f}",
            f"{row['Reliability']:.4f}",
            f"{row['Resolution']:.4f}",
            f"{row['ECE_10bin']:.4f}",
            f"{row['Cal_Intercept']:+.3f}",
            f"{row['Cal_Slope']:.3f}",
        ]
        for j, v in enumerate(vals):
            ax_tbl.text(col_x[j], yr, v, transform=ax_tbl.transAxes, ha="left" if j == 0 else "center", va="center", fontsize=8.1, fontweight=fw, color=C_NAVY if is_main else "#111111")

    ax_tbl.text(
        0.00, -0.02,
        "Note: 10-bin Murphy (1973) decomposition: Brier ≈ REL − RES + UNC (UNC = 0.2500 under 1:1 balance; minor difference reflects within-bin variance). Ideal: REL = 0, ECE = 0, intercept = 0.000, slope = 1.000.",
        transform=ax_tbl.transAxes, ha="left", va="top", fontsize=7.7, style="italic", color="#555555",
    )

    save_dual_figure(fig, out_dir, "FigS5_Reliability_Calibration")
    return cal_df


# ==============================================================================
# 10. MAIN RUNNER + STRICT PASS/FAIL MASTER AUDIT REPORT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Bulletproof v4 Q1 Supplementary Figures S3, S4, S5 + Full Audit.")
    parser.add_argument("--project-dir", default=None, help="Path to Alborz_Karst_Q1 project folder")
    parser.add_argument("--out-dir", default="output_v4_audited", help="Output folder")
    parser.add_argument("--plot-stride", type=int, default=3, help="Display stride for 100 m raster plotting (metrics always exact 100 m)")
    args = parser.parse_args()

    setup_pub_style()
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

    print("\n[STEP 1/4] Reproducing Phase 12 Stratified & 0.50-deg Spatial-Block CV models...")
    cv_res = run_all_cv_models(model_df)
    rf_auc = float(roc_auc_score(cv_res["y"], cv_res["oof_spatial"]["Random Forest"]))
    rf_brier = float(brier_score_loss(cv_res["y"], cv_res["oof_spatial"]["Random Forest"]))
    nc_auc = float(roc_auc_score(cv_res["y"], cv_res["oof_spatial"]["RF (no explicit carbonate)"]))

    print("\n[STEP 2/4] Auditing 12 predictor rasters & computing exact Meyer-Pebesma (2021) AoA...")
    aoa_params = compute_training_aoa_params(model_df, cv_res["spatial_folds"])
    aoa_raster = compute_full_raster_aoa(model_df, project_dir, aoa_params, stride_plot=args.plot_stride)
    boundary_gdf = load_strict_polygon_boundary(project_dir)

    print("\n[STEP 3/4] Rendering publication-grade Figures S3, S4, and S5 (600 DPI PNG + 300 DPI JPG)...")
    moran_df, moran_err = plot_fig_s3(model_df, cv_res, aoa_raster["mask_disp"], aoa_raster["extent"], boundary_gdf, out_dir)
    plot_fig_s4(model_df, aoa_params, aoa_raster, boundary_gdf, out_dir)
    cal_df = plot_fig_s5(cv_res, out_dir)

    # Automated PASS / FAIL Master Gate
    ra_df = aoa_raster["raster_audit_df"]
    all_rasters_pass = bool((ra_df["status"] == "PASS").all())
    checks = [
        ("Phase12_Spatial_RF_AUC", round(rf_auc, 6), round(PHASE12_TARGETS["spatial_rf_auc"], 6), abs(rf_auc - PHASE12_TARGETS["spatial_rf_auc"]) < 1e-5),
        ("Phase12_Spatial_RF_Brier", round(rf_brier, 6), round(PHASE12_TARGETS["spatial_rf_brier"], 6), abs(rf_brier - PHASE12_TARGETS["spatial_rf_brier"]) < 1e-5),
        ("Phase12_NoCarb_RF_AUC", round(nc_auc, 6), round(PHASE12_TARGETS["spatial_nocarb_auc"], 6), abs(nc_auc - PHASE12_TARGETS["spatial_nocarb_auc"]) < 1e-5),
        ("Clipped_Alborz_Geodesic_km2", round(aoa_raster["total_km2"], 2), round(PHASE12_TARGETS["valid_area_km2"], 2), abs(aoa_raster["total_km2"] - PHASE12_TARGETS["valid_area_km2"]) < 1.0),
        ("Clipped_Alborz_Valid_Cells", aoa_raster["n_valid_cells"], PHASE12_TARGETS["valid_cells"], abs(aoa_raster["n_valid_cells"] - PHASE12_TARGETS["valid_cells"]) < 100),
        ("All_12_Rasters_Verified_vs_294CSV", int((ra_df["status"] == "PASS").sum()), 12, all_rasters_pass),
        ("Moran_I_Total_Abs_Err_vs_Phase12", round(moran_err, 6), 0.0, moran_err < 0.002),
    ]
    gate_df = pd.DataFrame([
        {"Audit_Check": name, "Observed": obs, "Expected": exp, "Status": "PASS" if ok else "CHECK"}
        for name, obs, exp, ok in checks
    ])

    print("\n[STEP 4/4] Saving Excel workbook, CSVs, and Master Audit Summary...")
    excel_out = out_dir / "Alborz_v4_Audited_Metrics.xlsx"
    with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
        gate_df.to_excel(writer, sheet_name="00_Master_Audit_Gate", index=False)
        ra_df.to_excel(writer, sheet_name="01_12Raster_Verification", index=False)
        moran_df.to_excel(writer, sheet_name="02_FigS3_Moran", index=False)
        aoa_raster["aoa_df"].to_excel(writer, sheet_name="03_FigS4_AoA_Geodesic", index=False)
        cal_df.to_excel(writer, sheet_name="04_FigS5_Calibration", index=False)

    gate_df.to_csv(out_dir / "00_Master_Audit_Gate.csv", index=False)
    ra_df.to_csv(out_dir / "01_12Raster_Verification.csv", index=False)
    moran_df.to_csv(out_dir / "02_FigS3_Moran.csv", index=False)
    aoa_raster["aoa_df"].to_csv(out_dir / "03_FigS4_AoA_Geodesic.csv", index=False)
    cal_df.to_csv(out_dir / "04_FigS5_Calibration.csv", index=False)

    summary_lines = [
        "=== ALBORZ KARST Q1 — BULLETPROOF v4 MASTER AUDIT & FIGURES SUMMARY ===",
        "",
        "0. MASTER PASS/FAIL AUDIT GATE:",
        gate_df.to_string(index=False),
        "",
        "1. 12-PREDICTOR RASTER VERIFICATION AGAINST GROUND-TRUTH n=294 CSV:",
        ra_df[["feature", "r_vs_csv", "mae_vs_csv", "final_nan_filled", "final_nan_pct", "status", "source"]].to_string(index=False),
        "",
        "2. FIG. S3 — MORAN'S I RESIDUAL AUTOCORRELATION (999 PERMUTATIONS):",
        moran_df.to_string(index=False),
        "",
        f"3. FIG. S4 — MEYER & PEBESMA (2021) AREA OF APPLICABILITY (Tukey whisker DI_thresh = {aoa_params['di_thresh']:.4f}; fence = {aoa_params['fence']:.4f}; d_bar = {aoa_params['d_bar']:.5f}):",
        aoa_raster["aoa_df"].to_string(index=False),
        "",
        "4. FIG. S5 — PROBABILISTIC CALIBRATION & 10-BIN BRIER DECOMPOSITION (N = 294):",
        cal_df.to_string(index=False),
        "",
        "5. GENERATED FIGURE FILES:",
        "   - FigS3_Spatial_Residuals_600dpi.png / FigS3_Spatial_Residuals.jpg",
        "   - FigS4_Area_of_Applicability_600dpi.png / FigS4_Area_of_Applicability.jpg",
        "   - FigS5_Reliability_Calibration_600dpi.png / FigS5_Reliability_Calibration.jpg",
    ]
    summary_path = out_dir / "SUMMARY_V4_FOR_GEMINI.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n" + "\n".join(summary_lines[:45]))
    print(f"\n[SAVED] Excel  : {excel_out}")
    print(f"[SAVED] Summary: {summary_path}")


if __name__ == "__main__":
    main()
