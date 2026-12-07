"""
Solar Power Plant Siting & Area Segmentation Pipeline (Full Multi-Model + Tuning + Plots)
========================================================================================
Designed as a constant-driven script ready to convert directly into Jupyter Notebook
cells (no CLI/argparse, no `main()`).

What this script includes:
1. All paths, column names, geography levels, model grids, and siting weights as constants.
2. Data cleaning, deduplication, physical bounds validation, and multi-level area feature
   engineering across ALL geography levels (`Zip`, `City/Town`, `County`, `Division`, `Utility`).
3. Multi-model training & hyperparameter tuning (`KMeans`, `GMM`, `AgglomerativeWard`,
   `MiniBatchKMeans`) with explicit **Before Tuning (Baseline)** vs. **After Tuning (Best)**
   evaluation and comparison tables per level.
4. Siting Suitability Score (0-100) + Strategic Area identification per level and across all levels.
5. Comprehensive matplotlib/seaborn diagnostic & strategic plots saved to disk AND displayed in Jupyter:
   - Before vs. After Tuning performance comparison (Silhouette, Calinski-Harabasz, Davies-Bouldin,
     Balanced Score, and min cluster size across `k` & model families)
   - Elbow / Silhouette / tuning curve across `k`
   - 2D PCA cluster scatter plots + cluster size distributions + yield/scale profiles
   - Top Strategic Areas horizontal bar charts & suitability score breakdown charts per level
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# Constants (Edit these directly before running in Jupyter)
# ---------------------------------------------------------------------------
INPUT_FILE = "cleaned_solar_energy_data.csv"
OUTPUT_DIR = "artifacts/solar_siting_full"
SHOW_PLOTS = True  # Set False if running headless without display

# Source dataset columns
PROD_COL = "Estimated Annual PV Energy Production (kWh)"
AC_COL = "PV System Size (kWac)"
DC_COL = "Estimated PV System Size (kWdc)"
STORAGE_COL = "Energy Storage System Size (kWac)"
METERING_COL = "Metering Method"
PROJECT_ID_COL = "Project ID"
NUM_PROJECTS_COL = "Number of Projects"
INTERCONN_DATE_COL = "Interconnection Date"
DATA_THROUGH_DATE_COL = "Data Through Date"
SUNLIGHT_COL = None  # e.g. "GHI_kWh_m2_day" if external irradiance column is joined

# All geography levels to evaluate
ALL_GEO_LEVELS = ["Zip", "City/Town", "County", "Division", "Utility"]
PARENT_GEO_LEVELS = ["Zip", "City/Town", "County", "Division", "Utility"]

# Physical & data quality guardrails
MIN_DC_KW = 0.1
MIN_AC_KW = 0.1
DC_AC_CLIP_BOUNDS = (0.5, 3.0)
SPEC_YIELD_CLIP_BOUNDS = (200.0, 3000.0)
AC_YIELD_CLIP_BOUNDS = (200.0, 4000.0)
MIN_PROJECTS_PER_AREA = 1

# Baseline (Before Tuning) vs. Hyperparameter Tuning Grid
BASELINE_MODEL = "KMeans"
BASELINE_K = 3
BASELINE_N_INIT = 5

K_CANDIDATES = [2, 3, 4, 5, 6, 7]
KMEANS_N_INIT_GRID = [15, 30, 50]
MINIBATCH_SIZE_GRID = [128, 256]
GMM_COV_GRID = ["full", "diag", "tied"]
WARD_LINKAGE_GRID = ["ward"]
MIN_CLUSTER_FRAC = 0.02  # Guard against 1-row outlier singleton collapse
RANDOM_STATE = 42

# Siting Suitability Score constants (weights must sum to 1.0)
TARGET_DC_AC_RATIO = 1.25
SCORE_WEIGHTS = {
    "yield_score": 0.40,
    "dc_ac_fit_score": 0.20,
    "scale_score": 0.25,
    "storage_and_activity_score": 0.15,
}
TOP_N_STRATEGIC = 10

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("solar_siting_full")
plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.grid"] = True


# ---------------------------------------------------------------------------
# 1. Data Loading & Validation
# ---------------------------------------------------------------------------
def load_and_validate(input_path=INPUT_FILE, sunlight_col=SUNLIGHT_COL):
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = (
        pd.read_excel(path)
        if path.suffix.lower() in {".xlsx", ".xls"}
        else pd.read_csv(path, low_memory=False)
    )

    required = [PROD_COL, AC_COL, DC_COL, METERING_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if sunlight_col and sunlight_col not in df.columns:
        raise ValueError(f"Configured SUNLIGHT_COL '{sunlight_col}' not found.")

    df = df.copy()
    initial_rows = len(df)

    if PROJECT_ID_COL in df.columns:
        df = df.drop_duplicates(subset=[PROJECT_ID_COL], keep="last")
        if len(df) < initial_rows:
            logger.info("Deduplicated %d rows by %s", initial_rows - len(df), PROJECT_ID_COL)

    for col in [PROD_COL, AC_COL, DC_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if STORAGE_COL in df.columns:
        df[STORAGE_COL] = (
            pd.to_numeric(df[STORAGE_COL], errors="coerce").fillna(0.0).clip(lower=0.0)
        )
    else:
        df[STORAGE_COL] = 0.0

    if sunlight_col:
        df[sunlight_col] = pd.to_numeric(df[sunlight_col], errors="coerce")

    for dt_col in [INTERCONN_DATE_COL, DATA_THROUGH_DATE_COL]:
        if dt_col in df.columns:
            df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce", dayfirst=True)

    valid_mask = (
        (df[DC_COL] >= MIN_DC_KW)
        & (df[AC_COL] >= MIN_AC_KW)
        & (df[PROD_COL] >= 0.0)
    )
    dropped = int((~valid_mask).sum())
    if dropped:
        logger.warning("Dropped %d invalid rows", dropped)
    df = df.loc[valid_mask].copy()

    df["_has_storage"] = (df[STORAGE_COL] > 0.0).astype(float)

    for geo in set(ALL_GEO_LEVELS) | set(PARENT_GEO_LEVELS):
        if geo in df.columns:
            df[geo] = df[geo].astype("string").str.strip()
            df.loc[df[geo].isin(["", "nan", "None", "NA", "<NA>"]), geo] = pd.NA

    logger.info("Validated dataset shape: %s", df.shape)
    return df


# ---------------------------------------------------------------------------
# 2. Area-Level Feature Engineering
# ---------------------------------------------------------------------------
def build_area_table(df, area_level, sunlight_col=SUNLIGHT_COL, min_projects=MIN_PROJECTS_PER_AREA):
    sub = df.dropna(subset=[area_level]).copy()
    grouped = sub.groupby(area_level, observed=True)

    if PROJECT_ID_COL in sub.columns:
        proj_count = grouped[PROJECT_ID_COL].nunique()
    elif NUM_PROJECTS_COL in sub.columns:
        proj_count = (
            pd.to_numeric(sub[NUM_PROJECTS_COL], errors="coerce")
            .fillna(1)
            .groupby(sub[area_level])
            .sum()
        )
    else:
        proj_count = grouped.size()

    area = pd.DataFrame(index=grouped.groups.keys())
    area.index.name = area_level

    area["Project_Count"] = proj_count
    area["Total_Production_kWh"] = grouped[PROD_COL].sum()
    area["Total_kWac"] = grouped[AC_COL].sum()
    area["Total_kWdc"] = grouped[DC_COL].sum()
    area["Total_Storage_kWac"] = grouped[STORAGE_COL].sum()
    area["Mean_Project_kWdc"] = grouped[DC_COL].mean()
    area["Median_Project_kWdc"] = grouped[DC_COL].median()
    area["Max_Project_kWdc"] = grouped[DC_COL].max()
    area["Storage_Share"] = grouped["_has_storage"].mean()

    area["DC_AC_Ratio"] = (
        area["Total_kWdc"] / area["Total_kWac"].replace(0.0, np.nan)
    ).clip(*DC_AC_CLIP_BOUNDS)

    area["Specific_Yield_kWh_per_kWdc"] = (
        area["Total_Production_kWh"] / area["Total_kWdc"].replace(0.0, np.nan)
    ).clip(*SPEC_YIELD_CLIP_BOUNDS)

    area["AC_Yield_kWh_per_kWac"] = (
        area["Total_Production_kWh"] / area["Total_kWac"].replace(0.0, np.nan)
    ).clip(*AC_YIELD_CLIP_BOUNDS)

    area["Storage_to_AC_Ratio"] = (
        area["Total_Storage_kWac"] / area["Total_kWac"].replace(0.0, np.nan)
    ).fillna(0.0)

    if sunlight_col and sunlight_col in sub.columns:
        weighted_sun = (
            sub.assign(_ws=sub[sunlight_col] * sub[DC_COL])
            .groupby(area_level, observed=True)["_ws"]
            .sum()
            / grouped[DC_COL].sum().replace(0.0, np.nan)
        )
        area["Sunlight_Exposure"] = weighted_sun.fillna(grouped[sunlight_col].mean())

    if INTERCONN_DATE_COL in sub.columns and sub[INTERCONN_DATE_COL].notna().any():
        max_dt = sub[INTERCONN_DATE_COL].max()
        cutoff_dt = max_dt - pd.DateOffset(years=2)
        recent_flag = (sub[INTERCONN_DATE_COL] >= cutoff_dt).astype(float)
        area["Recent_2Yr_Project_Share"] = recent_flag.groupby(sub[area_level]).mean()

    for parent in PARENT_GEO_LEVELS:
        if parent != area_level and parent in sub.columns:
            area[parent] = grouped[parent].agg(
                lambda s: s.mode().iloc[0] if not s.mode().empty else pd.NA
            )

    metering_clean = (
        sub[METERING_COL]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
    )
    m_share = pd.crosstab(sub[area_level], metering_clean, normalize="index")
    m_share.columns = [f"Metering_Share_{c}" for c in m_share.columns]
    area = area.join(m_share, how="left")

    area = area[area["Project_Count"] >= min_projects].copy()

    num_cols = area.select_dtypes(include=[np.number]).columns
    area[num_cols] = area[num_cols].replace([np.inf, -np.inf], np.nan)
    area[num_cols] = area[num_cols].fillna(area[num_cols].median())

    return area


# ---------------------------------------------------------------------------
# 3. Multi-Model Training, Before/After Tuning & Cluster Selection
# ---------------------------------------------------------------------------
def _fit_predict_estimator(estimator, X_proc):
    if hasattr(estimator, "fit_predict"):
        return estimator.fit_predict(X_proc)
    estimator.fit(X_proc)
    return estimator.predict(X_proc)


def _evaluate_labels(X_proc, labels, k, min_required):
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return None
    counts = np.bincount(labels, minlength=k)
    min_size = int(counts.min())
    valid_size = bool(min_size >= min_required)
    sil = float(silhouette_score(X_proc, labels))
    db = float(davies_bouldin_score(X_proc, labels))
    ch = float(calinski_harabasz_score(X_proc, labels))
    balanced_score = (
        (sil + 1.0) / 2.0 - 0.15 * min(db, 3.0) + 0.05 * float(np.log1p(ch))
    )
    return {
        "k": int(k),
        "min_cluster_size": min_size,
        "valid_size": valid_size,
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
        "balanced_score": balanced_score,
    }


def _remap_by_yield(area_df, raw_labels):
    yield_means = (
        pd.Series(area_df["Specific_Yield_kWh_per_kWdc"].values, index=raw_labels)
        .groupby(level=0)
        .mean()
        .sort_values()
    )
    remap = {int(old_c): int(new_c) for new_c, old_c in enumerate(yield_means.index)}
    ordered_labels = np.array([remap.get(int(c), int(c)) for c in raw_labels], dtype=int)
    return ordered_labels, remap


def train_and_tune_models(area_df):
    """
    Trains a baseline model (Before Tuning) and runs a multi-model hyperparameter
    grid across KMeans, MiniBatchKMeans, GaussianMixture, and AgglomerativeClustering
    (After Tuning). Returns baseline metrics, full tuning grid results, before/after
    comparison table, and best tuned model bundle.
    """
    skewed_cols = [
        c
        for c in [
            "Total_Production_kWh",
            "Total_kWac",
            "Total_kWdc",
            "Total_Storage_kWac",
            "Mean_Project_kWdc",
            "Median_Project_kWdc",
            "Max_Project_kWdc",
            "Project_Count",
        ]
        if c in area_df.columns
    ]
    ratio_cols = [
        c
        for c in [
            "Specific_Yield_kWh_per_kWdc",
            "AC_Yield_kWh_per_kWac",
            "DC_AC_Ratio",
            "Storage_Share",
            "Storage_to_AC_Ratio",
            "Recent_2Yr_Project_Share",
            "Sunlight_Exposure",
        ]
        if c in area_df.columns
    ]
    metering_cols = sorted([c for c in area_df.columns if c.startswith("Metering_Share_")])
    cluster_features = skewed_cols + ratio_cols + metering_cols

    X_raw = area_df[cluster_features].copy()
    for c in skewed_cols:
        X_raw[c] = np.log1p(X_raw[c].clip(lower=0.0))

    prep = Pipeline([
        ("robust", RobustScaler()),
        ("std", StandardScaler()),
    ])
    X_proc = prep.fit_transform(X_raw)
    n_samples = len(X_proc)
    min_required = max(2, int(np.ceil(n_samples * MIN_CLUSTER_FRAC)))

    # --- A. Baseline Model (Before Tuning) ---
    base_k = min(BASELINE_K, max(2, n_samples - 1))
    base_est = KMeans(n_clusters=base_k, random_state=RANDOM_STATE, n_init=BASELINE_N_INIT)
    base_raw_labels = _fit_predict_estimator(base_est, X_proc)
    base_metrics = _evaluate_labels(X_proc, base_raw_labels, base_k, min_required) or {
        "k": base_k,
        "min_cluster_size": int(n_samples),
        "valid_size": False,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "balanced_score": -999.0,
    }
    base_labels, _ = _remap_by_yield(area_df, base_raw_labels)
    baseline_record = {
        "stage": "Before Tuning (Baseline)",
        "candidate": f"{BASELINE_MODEL}_k{base_k}_ninit{BASELINE_N_INIT}",
        "model_family": BASELINE_MODEL,
        "params": f"k={base_k}, n_init={BASELINE_N_INIT}",
        **base_metrics,
    }

    # --- B. Multi-Model Hyperparameter Tuning Grid (After Tuning) ---
    grid_records = []
    fitted_estimators = {}
    fitted_raw_labels = {}

    for k in K_CANDIDATES:
        if k >= n_samples:
            continue

        # 1) KMeans tuning
        for n_init in KMEANS_N_INIT_GRID:
            key = f"KMeans_k{k}_init{n_init}"
            est = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=n_init)
            lbl = _fit_predict_estimator(est, X_proc)
            m = _evaluate_labels(X_proc, lbl, k, min_required)
            if m:
                fitted_estimators[key] = est
                fitted_raw_labels[key] = lbl
                grid_records.append({
                    "stage": "Tuned Candidate",
                    "candidate": key,
                    "model_family": "KMeans",
                    "params": f"k={k}, n_init={n_init}",
                    **m,
                })

        # 2) MiniBatchKMeans tuning
        for bsize in MINIBATCH_SIZE_GRID:
            key = f"MiniBatchKMeans_k{k}_b{bsize}"
            est = MiniBatchKMeans(
                n_clusters=k, batch_size=bsize, random_state=RANDOM_STATE, n_init=10
            )
            lbl = _fit_predict_estimator(est, X_proc)
            m = _evaluate_labels(X_proc, lbl, k, min_required)
            if m:
                fitted_estimators[key] = est
                fitted_raw_labels[key] = lbl
                grid_records.append({
                    "stage": "Tuned Candidate",
                    "candidate": key,
                    "model_family": "MiniBatchKMeans",
                    "params": f"k={k}, batch_size={bsize}",
                    **m,
                })

        # 3) GaussianMixture tuning
        for cov_type in GMM_COV_GRID:
            key = f"GMM_k{k}_{cov_type}"
            est = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                random_state=RANDOM_STATE,
                n_init=10,
                reg_covar=1e-5,
            )
            lbl = _fit_predict_estimator(est, X_proc)
            m = _evaluate_labels(X_proc, lbl, k, min_required)
            if m:
                fitted_estimators[key] = est
                fitted_raw_labels[key] = lbl
                grid_records.append({
                    "stage": "Tuned Candidate",
                    "candidate": key,
                    "model_family": "GMM",
                    "params": f"k={k}, cov={cov_type}",
                    **m,
                })

        # 4) Agglomerative (Ward) tuning
        for linkage in WARD_LINKAGE_GRID:
            key = f"Agglomerative_{linkage}_k{k}"
            est = AgglomerativeClustering(n_clusters=k, linkage=linkage)
            lbl = _fit_predict_estimator(est, X_proc)
            m = _evaluate_labels(X_proc, lbl, k, min_required)
            if m:
                fitted_estimators[key] = est
                fitted_raw_labels[key] = lbl
                grid_records.append({
                    "stage": "Tuned Candidate",
                    "candidate": key,
                    "model_family": "Agglomerative",
                    "params": f"k={k}, linkage={linkage}",
                    **m,
                })

    tuning_df = pd.DataFrame(grid_records).sort_values(
        ["valid_size", "balanced_score"], ascending=[False, False]
    ).reset_index(drop=True)

    best_row = tuning_df.iloc[0]
    best_key = str(best_row["candidate"])
    best_est = fitted_estimators[best_key]
    best_raw_labels = fitted_raw_labels[best_key]
    best_labels, remap = _remap_by_yield(area_df, best_raw_labels)

    after_record = {
        "stage": "After Tuning (Best Selected)",
        "candidate": best_key,
        "model_family": str(best_row["model_family"]),
        "params": str(best_row["params"]),
        "k": int(best_row["k"]),
        "min_cluster_size": int(best_row["min_cluster_size"]),
        "valid_size": bool(best_row["valid_size"]),
        "silhouette": float(best_row["silhouette"]),
        "davies_bouldin": float(best_row["davies_bouldin"]),
        "calinski_harabasz": float(best_row["calinski_harabasz"]),
        "balanced_score": float(best_row["balanced_score"]),
    }

    before_after_df = pd.DataFrame([baseline_record, after_record])
    before_after_df["delta_silhouette"] = before_after_df["silhouette"] - baseline_record["silhouette"]
    before_after_df["delta_balanced_score"] = (
        before_after_df["balanced_score"] - baseline_record["balanced_score"]
    )

    bundle = {
        "prep": prep,
        "estimator": best_est,
        "X_proc": X_proc,
        "cluster_features": cluster_features,
        "skewed_cols": skewed_cols,
        "remap": remap,
        "candidate": best_key,
        "baseline_labels": base_labels,
    }
    return best_labels, bundle, tuning_df, before_after_df, best_key


# ---------------------------------------------------------------------------
# 4. Siting Suitability Score & Strategic Area Identification
# ---------------------------------------------------------------------------
def _minmax(s):
    rng = float(s.max() - s.min())
    if rng <= 1e-12:
        return pd.Series(0.5, index=s.index)
    return ((s - s.min()) / rng).clip(0.0, 1.0)


def compute_siting_scores(area_df, weights=SCORE_WEIGHTS):
    out = area_df.copy()

    yield_norm = _minmax(out["Specific_Yield_kWh_per_kWdc"])
    if "Sunlight_Exposure" in out.columns:
        out["Yield_Subscore"] = 0.65 * yield_norm + 0.35 * _minmax(out["Sunlight_Exposure"])
    else:
        out["Yield_Subscore"] = yield_norm

    dc_ac_dist = (out["DC_AC_Ratio"] - TARGET_DC_AC_RATIO).abs()
    out["DC_AC_Fit_Subscore"] = 1.0 - (dc_ac_dist / 0.75).clip(0.0, 1.0)

    non_nm = 1.0 - out.get("Metering_Share_NM", pd.Series(0.0, index=out.index))
    scale_norm = 0.5 * _minmax(np.log1p(out["Mean_Project_kWdc"].clip(lower=0.0))) + 0.5 * _minmax(
        np.log1p(out["Total_kWdc"].clip(lower=0.0))
    )
    out["Scale_Subscore"] = 0.75 * scale_norm + 0.25 * non_nm.clip(0.0, 1.0)

    storage_norm = _minmax(out["Storage_Share"])
    activity_norm = _minmax(np.log1p(out["Project_Count"].clip(lower=0.0)))
    out["Storage_Activity_Subscore"] = 0.5 * storage_norm + 0.5 * activity_norm

    out["Siting_Suitability_Score"] = (
        100.0
        * (
            weights["yield_score"] * out["Yield_Subscore"]
            + weights["dc_ac_fit_score"] * out["DC_AC_Fit_Subscore"]
            + weights["scale_score"] * out["Scale_Subscore"]
            + weights["storage_and_activity_score"] * out["Storage_Activity_Subscore"]
        )
    ).round(2)

    out["Siting_Priority_Tier"] = pd.cut(
        out["Siting_Suitability_Score"],
        bins=[-0.1, 45.0, 65.0, 100.1],
        labels=[
            "Tier 3 - Lower Priority",
            "Tier 2 - Secondary Target",
            "Tier 1 - Priority Target",
        ],
    )

    return out.sort_values("Siting_Suitability_Score", ascending=False)


def build_strategic_summary(ranked_by_level, top_n=TOP_N_STRATEGIC):
    rows = []
    for lvl, df_lvl in ranked_by_level.items():
        top_sub = df_lvl.head(top_n)
        for rank_idx, (area_name, row) in enumerate(top_sub.iterrows(), start=1):
            rows.append({
                "Geography_Level": lvl,
                "Rank_In_Level": rank_idx,
                "Strategic_Area": str(area_name),
                "Siting_Suitability_Score": row["Siting_Suitability_Score"],
                "Priority_Tier": str(row["Siting_Priority_Tier"]),
                "Yield_Cluster": int(row["Yield_Cluster"]),
                "Specific_Yield_kWh_kWdc": round(float(row["Specific_Yield_kWh_per_kWdc"]), 1),
                "Mean_Project_kWdc": round(float(row["Mean_Project_kWdc"]), 1),
                "Total_kWdc": round(float(row["Total_kWdc"]), 1),
                "Total_Production_kWh": round(float(row["Total_Production_kWh"]), 0),
                "Storage_Share": round(float(row["Storage_Share"]), 3),
                "DC_AC_Ratio": round(float(row["DC_AC_Ratio"]), 3),
            })

    strategic_df = pd.DataFrame(rows)
    if not strategic_df.empty:
        strategic_df = strategic_df.sort_values(
            ["Siting_Suitability_Score", "Geography_Level", "Rank_In_Level"],
            ascending=[False, True, True],
        ).reset_index(drop=True)
    return strategic_df


# ---------------------------------------------------------------------------
# 5. Clustering & Siting Diagnostic Graphs (Before/After Tuning + Segments)
# ---------------------------------------------------------------------------
def plot_level_diagnostics(
    lvl,
    area_tbl,
    scored_tbl,
    tuning_df,
    before_after_df,
    X_proc,
    plots_dir,
    show_plots=SHOW_PLOTS,
):
    safe_lvl = lvl.replace("/", "_")
    lvl_plot_dir = Path(plots_dir) / safe_lvl
    lvl_plot_dir.mkdir(parents=True, exist_ok=True)

    # --- Plot 1: Before vs After Tuning Performance Comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    stages = before_after_df["stage"].tolist()
    x_pos = np.arange(len(stages))
    colors = ["#7f8c8d", "#1f77b4"]

    axes[0].bar(x_pos, before_after_df["silhouette"], color=colors, width=0.5)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(stages, rotation=10)
    axes[0].set_title(f"[{lvl}] Silhouette Score: Before vs. After Tuning")
    axes[0].set_ylabel("Silhouette Score")

    axes[1].bar(x_pos, before_after_df["davies_bouldin"], color=colors, width=0.5)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(stages, rotation=10)
    axes[1].set_title(f"[{lvl}] Davies-Bouldin (Lower = Better)")
    axes[1].set_ylabel("Davies-Bouldin Index")

    axes[2].bar(x_pos, before_after_df["balanced_score"], color=colors, width=0.5)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(stages, rotation=10)
    axes[2].set_title(f"[{lvl}] Composite Balanced Score")
    axes[2].set_ylabel("Balanced Score")

    plt.tight_layout()
    p1 = lvl_plot_dir / f"01_before_after_tuning_{safe_lvl}.png"
    plt.savefig(p1, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)

    # --- Plot 2: Hyperparameter Tuning Curves Across k & Model Families ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for fam, grp in tuning_df.groupby("model_family"):
        by_k = grp.groupby("k", as_index=False)["silhouette"].max()
        axes[0].plot(by_k["k"], by_k["silhouette"], marker="o", label=fam)
    axes[0].set_title(f"[{lvl}] Best Silhouette Across k by Model Family")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Max Silhouette Score")
    axes[0].legend()

    for fam, grp in tuning_df.groupby("model_family"):
        by_k = grp.groupby("k", as_index=False)["balanced_score"].max()
        axes[1].plot(by_k["k"], by_k["balanced_score"], marker="s", label=fam)
    axes[1].set_title(f"[{lvl}] Composite Balanced Score Across k by Model Family")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Max Balanced Score")
    axes[1].legend()

    plt.tight_layout()
    p2 = lvl_plot_dir / f"02_tuning_curves_{safe_lvl}.png"
    plt.savefig(p2, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)

    # --- Plot 3: 2D PCA Cluster Scatter & Cluster Size Distribution ---
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords_2d = pca.fit_transform(X_proc)
    cluster_aligned = scored_tbl["Yield_Cluster"].reindex(area_tbl.index).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    scatter = axes[0].scatter(
        coords_2d[:, 0],
        coords_2d[:, 1],
        c=cluster_aligned.values,
        cmap="viridis",
        alpha=0.75,
        s=28,
    )
    axes[0].set_title(
        f"[{lvl}] PCA Projection of Tuned Clusters (Var: {pca.explained_variance_ratio_.sum():.1%})"
    )
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    plt.colorbar(scatter, ax=axes[0], label="Yield Cluster")

    c_counts = scored_tbl["Yield_Cluster"].value_counts().sort_index()
    axes[1].bar(c_counts.index.astype(str), c_counts.values, color="#2ca02c")
    axes[1].set_title(f"[{lvl}] Area Count per Yield Cluster")
    axes[1].set_xlabel("Yield Cluster (0 = Lowest Yield, Higher = Higher Yield)")
    axes[1].set_ylabel("Number of Areas")

    plt.tight_layout()
    p3 = lvl_plot_dir / f"03_pca_clusters_{safe_lvl}.png"
    plt.savefig(p3, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)

    # --- Plot 4: Cluster Yield & Project Scale Profile ---
    c_prof = scored_tbl.groupby("Yield_Cluster", observed=True)[
        ["Specific_Yield_kWh_per_kWdc", "Mean_Project_kWdc", "Siting_Suitability_Score"]
    ].mean()

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    axes[0].bar(
        c_prof.index.astype(str),
        c_prof["Specific_Yield_kWh_per_kWdc"],
        color="#ff7f0e",
    )
    axes[0].set_title(f"[{lvl}] Mean Specific Yield (kWh/kWdc) by Cluster")
    axes[0].set_xlabel("Yield Cluster")
    axes[0].set_ylabel("kWh / kWdc")

    axes[1].bar(
        c_prof.index.astype(str),
        c_prof["Siting_Suitability_Score"],
        color="#1f77b4",
    )
    axes[1].set_title(f"[{lvl}] Mean Siting Suitability Score by Cluster")
    axes[1].set_xlabel("Yield Cluster")
    axes[1].set_ylabel("Suitability Score (0-100)")

    plt.tight_layout()
    p4 = lvl_plot_dir / f"04_cluster_profiles_{safe_lvl}.png"
    plt.savefig(p4, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)

    # --- Plot 5: Top Strategic Areas Bar Chart ---
    top_areas = scored_tbl.head(TOP_N_STRATEGIC).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.barh(
        top_areas.index.astype(str),
        top_areas["Siting_Suitability_Score"],
        color="#2b5c8f",
    )
    ax.set_title(f"[{lvl}] Top {len(top_areas)} Strategic Areas by Siting Suitability Score")
    ax.set_xlabel("Siting Suitability Score (0-100)")
    ax.set_ylabel(lvl)
    ax.set_xlim(0, 105)

    plt.tight_layout()
    p5 = lvl_plot_dir / f"05_top_strategic_areas_{safe_lvl}.png"
    plt.savefig(p5, dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close(fig)


def plot_cross_level_overview(strategic_df, before_after_all_df, plots_dir, show_plots=SHOW_PLOTS):
    plots_root = Path(plots_dir)
    plots_root.mkdir(parents=True, exist_ok=True)

    # Cross-level Before vs After Silhouette
    if not before_after_all_df.empty:
        piv_sil = before_after_all_df.pivot(
            index="geography_level", columns="stage", values="silhouette"
        )
        fig, ax = plt.subplots(figsize=(11, 5))
        piv_sil.plot(kind="bar", ax=ax, color=["#7f8c8d", "#1f77b4"])
        ax.set_title("Silhouette Score Across All Levels: Before vs. After Tuning")
        ax.set_ylabel("Silhouette Score")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        plt.tight_layout()
        p_all1 = plots_root / "all_levels_before_after_silhouette.png"
        plt.savefig(p_all1, dpi=150, bbox_inches="tight")
        if show_plots:
            plt.show()
        plt.close(fig)

    # Top strategic areas across all levels
    if not strategic_df.empty:
        top_overall = strategic_df.head(15).copy()
        top_overall["Label"] = (
            "[" + top_overall["Geography_Level"] + "] " + top_overall["Strategic_Area"]
        )
        top_overall = top_overall.iloc[::-1]

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.barh(
            top_overall["Label"],
            top_overall["Siting_Suitability_Score"],
            color="#2ca02c",
        )
        ax.set_title("Top 15 Strategic Areas Across All Geography Levels")
        ax.set_xlabel("Siting Suitability Score (0-100)")
        ax.set_xlim(0, 105)
        plt.tight_layout()
        p_all2 = plots_root / "all_levels_top_strategic_areas.png"
        plt.savefig(p_all2, dpi=150, bbox_inches="tight")
        if show_plots:
            plt.show()
        plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Execute Across All Levels
# ---------------------------------------------------------------------------
out_root = Path(OUTPUT_DIR)
models_dir = out_root / "models"
reports_dir = out_root / "reports"
plots_dir = out_root / "plots"
for d in [models_dir, reports_dir, plots_dir]:
    d.mkdir(parents=True, exist_ok=True)

df_clean = load_and_validate(INPUT_FILE, SUNLIGHT_COL)

ranked_by_level = {}
profiles_by_level = {}
tuning_by_level = {}
before_after_by_level = {}
before_after_frames = []
level_meta = {}

for lvl in ALL_GEO_LEVELS:
    if lvl not in df_clean.columns:
        logger.warning("Level '%s' not present in dataset; skipping.", lvl)
        continue

    area_tbl = build_area_table(df_clean, area_level=lvl, sunlight_col=SUNLIGHT_COL)
    if len(area_tbl) < 4:
        logger.warning("Level '%s' has only %d areas; skipping clustering.", lvl, len(area_tbl))
        continue

    labels, bundle, tuning_df, before_after_df, best_key = train_and_tune_models(area_tbl)
    scored_tbl = compute_siting_scores(area_tbl)
    scored_tbl["Yield_Cluster"] = pd.Series(labels, index=area_tbl.index).reindex(scored_tbl.index)

    profile_tbl = scored_tbl.groupby("Yield_Cluster", observed=True).agg(
        Area_Count=("Siting_Suitability_Score", "count"),
        Mean_Siting_Score=("Siting_Suitability_Score", "mean"),
        Mean_Specific_Yield_kWh_kWdc=("Specific_Yield_kWh_per_kWdc", "mean"),
        Mean_DC_AC_Ratio=("DC_AC_Ratio", "mean"),
        Mean_Project_kWdc=("Mean_Project_kWdc", "mean"),
        Mean_Storage_Share=("Storage_Share", "mean"),
        Total_Production_kWh=("Total_Production_kWh", "sum"),
        Total_kWdc=("Total_kWdc", "sum"),
    )

    safe_lvl = lvl.replace("/", "_")
    scored_tbl.to_csv(reports_dir / f"siting_ranked_{safe_lvl}.csv")
    tuning_df.to_csv(reports_dir / f"tuning_grid_{safe_lvl}.csv", index=False)
    before_after_df.to_csv(reports_dir / f"before_after_tuning_{safe_lvl}.csv", index=False)
    profile_tbl.to_csv(reports_dir / f"cluster_profiles_{safe_lvl}.csv")
    joblib.dump(bundle, models_dir / f"model_{safe_lvl}.joblib")

    plot_level_diagnostics(
        lvl=lvl,
        area_tbl=area_tbl,
        scored_tbl=scored_tbl,
        tuning_df=tuning_df,
        before_after_df=before_after_df,
        X_proc=bundle["X_proc"],
        plots_dir=plots_dir,
        show_plots=SHOW_PLOTS,
    )

    ba_with_lvl = before_after_df.copy()
    ba_with_lvl.insert(0, "geography_level", lvl)
    before_after_frames.append(ba_with_lvl)

    ranked_by_level[lvl] = scored_tbl
    profiles_by_level[lvl] = profile_tbl
    tuning_by_level[lvl] = tuning_df
    before_after_by_level[lvl] = before_after_df

    best_area = str(scored_tbl.index[0])
    best_score = float(scored_tbl.iloc[0]["Siting_Suitability_Score"])
    level_meta[lvl] = {
        "areas_evaluated": int(len(scored_tbl)),
        "selected_model": best_key,
        "top_strategic_area": best_area,
        "top_siting_score": best_score,
        "top_areas": scored_tbl.index[:TOP_N_STRATEGIC].astype(str).tolist(),
    }
    logger.info(
        "[%s] Top Strategic Area: %s (Score: %.2f) | Tuned Model: %s",
        lvl,
        best_area,
        best_score,
        best_key,
    )

before_after_all_df = (
    pd.concat(before_after_frames, ignore_index=True)
    if before_after_frames
    else pd.DataFrame()
)
before_after_all_df.to_csv(reports_dir / "before_after_tuning_all_levels.csv", index=False)

strategic_areas_df = build_strategic_summary(ranked_by_level, top_n=TOP_N_STRATEGIC)
strategic_areas_df.to_csv(reports_dir / "strategic_areas_all_levels.csv", index=False)

best_per_level_df = pd.DataFrame([
    {
        "Geography_Level": lvl,
        "Top_Strategic_Area": info["top_strategic_area"],
        "Siting_Suitability_Score": info["top_siting_score"],
        "Areas_Evaluated": info["areas_evaluated"],
        "Selected_Model": info["selected_model"],
    }
    for lvl, info in level_meta.items()
])
best_per_level_df.to_csv(reports_dir / "best_strategic_area_per_level.csv", index=False)

plot_cross_level_overview(
    strategic_df=strategic_areas_df,
    before_after_all_df=before_after_all_df,
    plots_dir=plots_dir,
    show_plots=SHOW_PLOTS,
)

run_metadata = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "input_file": INPUT_FILE,
    "output_dir": OUTPUT_DIR,
    "sunlight_col": SUNLIGHT_COL,
    "score_weights": SCORE_WEIGHTS,
    "levels": level_meta,
}
(models_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2))

print("=== BEFORE VS AFTER TUNING (ALL LEVELS) ===")
print(before_after_all_df.to_string(index=False))
print("\n=== BEST STRATEGIC AREA PER LEVEL ===")
print(best_per_level_df.to_string(index=False))
