import io
import json
import tempfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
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

st.set_page_config(
    page_title="Solar Siting & Clustering Studio",
    page_icon="☀️",
    layout="wide",
)

# Default constants matching Solar_Energy_Clustering_Model_Training_v1.py
DEFAULT_PROD_COL = "Estimated Annual PV Energy Production (kWh)"
DEFAULT_AC_COL = "PV System Size (kWac)"
DEFAULT_DC_COL = "Estimated PV System Size (kWdc)"
DEFAULT_STORAGE_COL = "Energy Storage System Size (kWac)"
DEFAULT_METERING_COL = "Metering Method"
DEFAULT_PROJECT_ID_COL = "Project ID"
DEFAULT_NUM_PROJECTS_COL = "Number of Projects"
DEFAULT_INTERCONN_DATE_COL = "Interconnection Date"
DEFAULT_DATA_THROUGH_DATE_COL = "Data Through Date"

ALL_GEO_LEVELS = ["Zip", "City/Town", "County", "Division", "Utility"]
K_CANDIDATES_DEFAULT = [2, 3, 4, 5, 6, 7]
KMEANS_N_INIT_GRID = [15, 30, 50]
MINIBATCH_SIZE_GRID = [128, 256]
GMM_COV_GRID = ["full", "diag", "tied"]
WARD_LINKAGE_GRID = ["ward"]


def load_uploaded_or_local_df(uploaded_file, local_path_str, sunlight_col):
    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix.lower()
        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(uploaded_file)
        else:
            df = pd.read_csv(uploaded_file, low_memory=False)
    else:
        path = Path(local_path_str)
        if not path.exists():
            raise FileNotFoundError(
                f"File not found at '{path}'. Upload a CSV/XLSX file or provide a valid path."
            )
        if path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path, low_memory=False)

    required = [
        DEFAULT_PROD_COL,
        DEFAULT_AC_COL,
        DEFAULT_DC_COL,
        DEFAULT_METERING_COL,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    if sunlight_col and sunlight_col not in df.columns:
        raise ValueError(f"Selected sunlight column '{sunlight_col}' not found.")

    df = df.copy()
    if DEFAULT_PROJECT_ID_COL in df.columns:
        df = df.drop_duplicates(subset=[DEFAULT_PROJECT_ID_COL], keep="last")

    for col in [DEFAULT_PROD_COL, DEFAULT_AC_COL, DEFAULT_DC_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if DEFAULT_STORAGE_COL in df.columns:
        df[DEFAULT_STORAGE_COL] = (
            pd.to_numeric(df[DEFAULT_STORAGE_COL], errors="coerce")
            .fillna(0.0)
            .clip(lower=0.0)
        )
    else:
        df[DEFAULT_STORAGE_COL] = 0.0

    if sunlight_col:
        df[sunlight_col] = pd.to_numeric(df[sunlight_col], errors="coerce")

    for dt_col in [DEFAULT_INTERCONN_DATE_COL, DEFAULT_DATA_THROUGH_DATE_COL]:
        if dt_col in df.columns:
            df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce", dayfirst=True)

    valid_mask = (
        (df[DEFAULT_DC_COL] >= 0.1)
        & (df[DEFAULT_AC_COL] >= 0.1)
        & (df[DEFAULT_PROD_COL] >= 0.0)
    )
    df = df.loc[valid_mask].copy()
    df["_has_storage"] = (df[DEFAULT_STORAGE_COL] > 0.0).astype(float)

    for geo in ALL_GEO_LEVELS:
        if geo in df.columns:
            df[geo] = df[geo].astype("string").str.strip()
            df.loc[df[geo].isin(["", "nan", "None", "NA", "<NA>"]), geo] = pd.NA

    return df


def build_area_table(df, area_level, sunlight_col=None, min_projects=1):
    sub = df.dropna(subset=[area_level]).copy()
    grouped = sub.groupby(area_level, observed=True)

    if DEFAULT_PROJECT_ID_COL in sub.columns:
        proj_count = grouped[DEFAULT_PROJECT_ID_COL].nunique()
    elif DEFAULT_NUM_PROJECTS_COL in sub.columns:
        proj_count = (
            pd.to_numeric(sub[DEFAULT_NUM_PROJECTS_COL], errors="coerce")
            .fillna(1)
            .groupby(sub[area_level])
            .sum()
        )
    else:
        proj_count = grouped.size()

    area = pd.DataFrame(index=grouped.groups.keys())
    area.index.name = area_level

    area["Project_Count"] = proj_count
    area["Total_Production_kWh"] = grouped[DEFAULT_PROD_COL].sum()
    area["Total_kWac"] = grouped[DEFAULT_AC_COL].sum()
    area["Total_kWdc"] = grouped[DEFAULT_DC_COL].sum()
    area["Total_Storage_kWac"] = grouped[DEFAULT_STORAGE_COL].sum()
    area["Mean_Project_kWdc"] = grouped[DEFAULT_DC_COL].mean()
    area["Median_Project_kWdc"] = grouped[DEFAULT_DC_COL].median()
    area["Max_Project_kWdc"] = grouped[DEFAULT_DC_COL].max()
    area["Storage_Share"] = grouped["_has_storage"].mean()

    area["DC_AC_Ratio"] = (
        area["Total_kWdc"] / area["Total_kWac"].replace(0.0, np.nan)
    ).clip(0.5, 3.0)

    area["Specific_Yield_kWh_per_kWdc"] = (
        area["Total_Production_kWh"] / area["Total_kWdc"].replace(0.0, np.nan)
    ).clip(200.0, 3000.0)

    area["AC_Yield_kWh_per_kWac"] = (
        area["Total_Production_kWh"] / area["Total_kWac"].replace(0.0, np.nan)
    ).clip(200.0, 4000.0)

    area["Storage_to_AC_Ratio"] = (
        area["Total_Storage_kWac"] / area["Total_kWac"].replace(0.0, np.nan)
    ).fillna(0.0)

    if sunlight_col and sunlight_col in sub.columns:
        weighted_sun = (
            sub.assign(_ws=sub[sunlight_col] * sub[DEFAULT_DC_COL])
            .groupby(area_level, observed=True)["_ws"]
            .sum()
            / grouped[DEFAULT_DC_COL].sum().replace(0.0, np.nan)
        )
        area["Sunlight_Exposure"] = weighted_sun.fillna(grouped[sunlight_col].mean())

    if DEFAULT_INTERCONN_DATE_COL in sub.columns and sub[DEFAULT_INTERCONN_DATE_COL].notna().any():
        max_dt = sub[DEFAULT_INTERCONN_DATE_COL].max()
        cutoff_dt = max_dt - pd.DateOffset(years=2)
        recent_flag = (sub[DEFAULT_INTERCONN_DATE_COL] >= cutoff_dt).astype(float)
        area["Recent_2Yr_Project_Share"] = recent_flag.groupby(sub[area_level]).mean()

    for parent in ALL_GEO_LEVELS:
        if parent != area_level and parent in sub.columns:
            area[parent] = grouped[parent].agg(
                lambda s: s.mode().iloc[0] if not s.mode().empty else pd.NA
            )

    metering_clean = (
        sub[DEFAULT_METERING_COL]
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


def _fit_predict(estimator, X_proc):
    if hasattr(estimator, "fit_predict"):
        return estimator.fit_predict(X_proc)
    estimator.fit(X_proc)
    return estimator.predict(X_proc)


def _evaluate_labels(X_proc, labels, k, min_required):
    if len(np.unique(labels)) < 2:
        return None
    counts = np.bincount(labels, minlength=k)
    min_size = int(counts.min())
    sil = float(silhouette_score(X_proc, labels))
    db = float(davies_bouldin_score(X_proc, labels))
    ch = float(calinski_harabasz_score(X_proc, labels))
    balanced_score = (
        (sil + 1.0) / 2.0 - 0.15 * min(db, 3.0) + 0.05 * float(np.log1p(ch))
    )
    return {
        "k": int(k),
        "min_cluster_size": min_size,
        "valid_size": bool(min_size >= min_required),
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
    ordered = np.array([remap.get(int(c), int(c)) for c in raw_labels], dtype=int)
    return ordered, remap


def train_and_tune_models(
    area_df,
    k_candidates,
    min_cluster_frac=0.02,
    baseline_k=3,
    baseline_n_init=5,
    random_state=42,
):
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

    prep = Pipeline([("robust", RobustScaler()), ("std", StandardScaler())])
    X_proc = prep.fit_transform(X_raw)
    n_samples = len(X_proc)
    min_required = max(2, int(np.ceil(n_samples * min_cluster_frac)))

    base_k = min(baseline_k, max(2, n_samples - 1))
    base_est = KMeans(n_clusters=base_k, random_state=random_state, n_init=baseline_n_init)
    base_raw_labels = _fit_predict(base_est, X_proc)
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
        "candidate": f"KMeans_k{base_k}_ninit{baseline_n_init}",
        "model_family": "KMeans",
        "params": f"k={base_k}, n_init={baseline_n_init}",
        **base_metrics,
    }

    grid_records = []
    fitted_estimators = {}
    fitted_raw_labels = {}

    for k in k_candidates:
        if k >= n_samples:
            continue

        for n_init in KMEANS_N_INIT_GRID:
            key = f"KMeans_k{k}_init{n_init}"
            est = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
            lbl = _fit_predict(est, X_proc)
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

        for bsize in MINIBATCH_SIZE_GRID:
            key = f"MiniBatchKMeans_k{k}_b{bsize}"
            est = MiniBatchKMeans(
                n_clusters=k, batch_size=bsize, random_state=random_state, n_init=10
            )
            lbl = _fit_predict(est, X_proc)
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

        for cov_type in GMM_COV_GRID:
            key = f"GMM_k{k}_{cov_type}"
            est = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                random_state=random_state,
                n_init=10,
                reg_covar=1e-5,
            )
            lbl = _fit_predict(est, X_proc)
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

        for linkage in WARD_LINKAGE_GRID:
            key = f"Agglomerative_{linkage}_k{k}"
            est = AgglomerativeClustering(n_clusters=k, linkage=linkage)
            lbl = _fit_predict(est, X_proc)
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

    if not grid_records:
        best_labels, remap = _remap_by_yield(area_df, base_raw_labels)
        tuning_df = pd.DataFrame([baseline_record])
        before_after_df = pd.DataFrame([
            {**baseline_record, "delta_silhouette": 0.0, "delta_balanced_score": 0.0}
        ])
        bundle = {
            "prep": prep,
            "estimator": base_est,
            "X_proc": X_proc,
            "cluster_features": cluster_features,
            "skewed_cols": skewed_cols,
            "remap": remap,
            "candidate": baseline_record["candidate"],
            "baseline_labels": base_labels,
        }
        return best_labels, bundle, tuning_df, before_after_df, baseline_record["candidate"]

    tuning_df = (
        pd.DataFrame(grid_records)
        .sort_values(["valid_size", "balanced_score"], ascending=[False, False])
        .reset_index(drop=True)
    )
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
    before_after_df["delta_silhouette"] = (
        before_after_df["silhouette"] - baseline_record["silhouette"]
    )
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


def _minmax(s):
    rng = float(s.max() - s.min())
    if rng <= 1e-12:
        return pd.Series(0.5, index=s.index)
    return ((s - s.min()) / rng).clip(0.0, 1.0)


def compute_siting_scores(area_df, weights, target_dc_ac_ratio=1.25):
    out = area_df.copy()

    yield_norm = _minmax(out["Specific_Yield_kWh_per_kWdc"])
    if "Sunlight_Exposure" in out.columns:
        out["Yield_Subscore"] = 0.65 * yield_norm + 0.35 * _minmax(out["Sunlight_Exposure"])
    else:
        out["Yield_Subscore"] = yield_norm

    dc_ac_dist = (out["DC_AC_Ratio"] - target_dc_ac_ratio).abs()
    out["DC_AC_Fit_Subscore"] = 1.0 - (dc_ac_dist / 0.75).clip(0.0, 1.0)

    non_nm = 1.0 - out.get("Metering_Share_NM", pd.Series(0.0, index=out.index))
    scale_norm = 0.5 * _minmax(
        np.log1p(out["Mean_Project_kWdc"].clip(lower=0.0))
    ) + 0.5 * _minmax(np.log1p(out["Total_kWdc"].clip(lower=0.0)))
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


def render_level_charts(lvl, area_tbl, scored_tbl, tuning_df, before_after_df, X_proc, top_n):
    st.subheader(f"Before vs. After Tuning ({lvl})")
    fig1, axes1 = plt.subplots(1, 3, figsize=(15, 4.2))
    stages = before_after_df["stage"].tolist()
    x_pos = np.arange(len(stages))
    colors = ["#7f8c8d", "#1f77b4"]

    axes1[0].bar(x_pos, before_after_df["silhouette"], color=colors, width=0.5)
    axes1[0].set_xticks(x_pos)
    axes1[0].set_xticklabels(stages, rotation=10)
    axes1[0].set_title("Silhouette Score")

    axes1[1].bar(x_pos, before_after_df["davies_bouldin"], color=colors, width=0.5)
    axes1[1].set_xticks(x_pos)
    axes1[1].set_xticklabels(stages, rotation=10)
    axes1[1].set_title("Davies-Bouldin (Lower = Better)")

    axes1[2].bar(x_pos, before_after_df["balanced_score"], color=colors, width=0.5)
    axes1[2].set_xticks(x_pos)
    axes1[2].set_xticklabels(stages, rotation=10)
    axes1[2].set_title("Balanced Score")

    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

    if len(tuning_df) > 1 and "model_family" in tuning_df.columns:
        st.subheader(f"Tuning Curves Across k ({lvl})")
        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 4.2))
        for fam, grp in tuning_df.groupby("model_family"):
            by_k = grp.groupby("k", as_index=False)["silhouette"].max()
            axes2[0].plot(by_k["k"], by_k["silhouette"], marker="o", label=fam)
            by_b = grp.groupby("k", as_index=False)["balanced_score"].max()
            axes2[1].plot(by_b["k"], by_b["balanced_score"], marker="s", label=fam)
        axes2[0].set_title("Max Silhouette by k")
        axes2[0].set_xlabel("k")
        axes2[0].legend()
        axes2[1].set_title("Max Balanced Score by k")
        axes2[1].set_xlabel("k")
        axes2[1].legend()
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader(f"Cluster Projection & Siting Rankings ({lvl})")
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(X_proc)
    cluster_aligned = scored_tbl["Yield_Cluster"].reindex(area_tbl.index).astype(int)

    fig3, axes3 = plt.subplots(1, 2, figsize=(14, 4.5))
    sc = axes3[0].scatter(
        coords_2d[:, 0], coords_2d[:, 1], c=cluster_aligned.values, cmap="viridis", alpha=0.75, s=28
    )
    axes3[0].set_title(f"PCA Projection (Var: {pca.explained_variance_ratio_.sum():.1%})")
    axes3[0].set_xlabel("PC1")
    axes3[0].set_ylabel("PC2")
    plt.colorbar(sc, ax=axes3[0], label="Yield Cluster")

    top_areas = scored_tbl.head(top_n).iloc[::-1]
    axes3[1].barh(
        top_areas.index.astype(str), top_areas["Siting_Suitability_Score"], color="#2b5c8f"
    )
    axes3[1].set_title(f"Top {len(top_areas)} Strategic Areas")
    axes3[1].set_xlabel("Siting Suitability Score (0–100)")
    axes3[1].set_xlim(0, 105)
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.title("☀️ Solar Energy Clustering & Siting Suitability App")
st.caption(
    "Train and tune multi-model area clusters (`KMeans`, `MiniBatchKMeans`, `GMM`, `Agglomerative`), "
    "compare baseline vs. tuned metrics, and rank strategic siting areas."
)

with st.sidebar:
    st.header("1. Data Source")
    uploaded = st.file_uploader("Upload CSV or Excel dataset", type=["csv", "xlsx", "xls"])
    local_file_path = st.text_input(
        "Or local file path", value="cleaned_solar_energy_data.csv"
    )
    sunlight_input = st.text_input("Optional Sunlight/Irradiance column", value="")
    sunlight_col = sunlight_input.strip() or None

    st.header("2. Geography & Tuning")
    selected_levels = st.multiselect(
        "Geography levels to evaluate",
        options=ALL_GEO_LEVELS,
        default=ALL_GEO_LEVELS,
    )
    k_candidates = st.multiselect(
        "Candidate cluster counts (k)",
        options=[2, 3, 4, 5, 6, 7, 8, 9],
        default=K_CANDIDATES_DEFAULT,
    )
    min_cluster_frac = st.slider(
        "Minimum cluster size fraction", min_value=0.005, max_value=0.15, value=0.02, step=0.005
    )
    top_n = st.slider("Top strategic areas per level", min_value=3, max_value=25, value=10)

    st.header("3. Siting Score Weights")
    w_yield = st.slider("Yield weight", 0.0, 1.0, 0.40, 0.05)
    w_fit = st.slider("DC/AC fit weight", 0.0, 1.0, 0.20, 0.05)
    w_scale = st.slider("Project scale weight", 0.0, 1.0, 0.25, 0.05)
    w_storage = st.slider("Storage & activity weight", 0.0, 1.0, 0.15, 0.05)
    target_dc_ac = st.number_input(
        "Target DC/AC ratio", min_value=0.6, max_value=2.5, value=1.25, step=0.05
    )

    run_btn = st.button("Run Training & Tuning Pipeline", type="primary", use_container_width=True)

weight_sum = w_yield + w_fit + w_scale + w_storage
if abs(weight_sum - 1.0) > 1e-6:
    st.warning(
        f"Siting weights currently sum to {weight_sum:.2f}. Normalizing proportionally to sum to 1.00."
    )
    norm_denom = weight_sum if weight_sum > 0 else 1.0
    weights = {
        "yield_score": w_yield / norm_denom,
        "dc_ac_fit_score": w_fit / norm_denom,
        "scale_score": w_scale / norm_denom,
        "storage_and_activity_score": w_storage / norm_denom,
    }
else:
    weights = {
        "yield_score": w_yield,
        "dc_ac_fit_score": w_fit,
        "scale_score": w_scale,
        "storage_and_activity_score": w_storage,
    }

if run_btn:
    if not selected_levels:
        st.error("Select at least one geography level.")
        st.stop()
    if not k_candidates:
        st.error("Select at least one candidate cluster count k.")
        st.stop()

    try:
        with st.spinner("Loading, validating, and tuning clustering models..."):
            df_clean = load_uploaded_or_local_df(uploaded, local_file_path, sunlight_col)

            results = {}
            all_ba = []
            all_top = []

            for lvl in selected_levels:
                if lvl not in df_clean.columns:
                    st.warning(f"Column '{lvl}' not found in dataset; skipping.")
                    continue
                area_tbl = build_area_table(df_clean, lvl, sunlight_col=sunlight_col)
                if len(area_tbl) < 4:
                    st.warning(f"Level '{lvl}' has fewer than 4 areas ({len(area_tbl)}); skipping.")
                    continue

                labels, bundle, tuning_df, before_after_df, best_key = train_and_tune_models(
                    area_tbl,
                    k_candidates=sorted(k_candidates),
                    min_cluster_frac=min_cluster_frac,
                )
                scored_tbl = compute_siting_scores(
                    area_tbl, weights=weights, target_dc_ac_ratio=target_dc_ac
                )
                scored_tbl["Yield_Cluster"] = pd.Series(labels, index=area_tbl.index).reindex(
                    scored_tbl.index
                )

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

                ba_lvl = before_after_df.copy()
                ba_lvl.insert(0, "geography_level", lvl)
                all_ba.append(ba_lvl)

                top_sub = scored_tbl.head(top_n).copy()
                top_sub.insert(0, "Geography_Level", lvl)
                top_sub.insert(1, "Strategic_Area", top_sub.index.astype(str))
                all_top.append(top_sub)

                results[lvl] = {
                    "area_tbl": area_tbl,
                    "scored_tbl": scored_tbl,
                    "profile_tbl": profile_tbl,
                    "tuning_df": tuning_df,
                    "before_after_df": before_after_df,
                    "best_key": best_key,
                    "bundle": bundle,
                }

            st.session_state["pipeline_results"] = {
                "clean_rows": len(df_clean),
                "results": results,
                "all_ba": pd.concat(all_ba, ignore_index=True) if all_ba else pd.DataFrame(),
                "all_top": pd.concat(all_top, ignore_index=True) if all_top else pd.DataFrame(),
                "weights": weights,
            }
    except Exception as exc:
        st.error(f"Pipeline failed: {exc}")
        st.stop()

if "pipeline_results" in st.session_state:
    state = st.session_state["pipeline_results"]
    results = state["results"]

    if not results:
        st.info("No geography levels met the minimum area threshold.")
        st.stop()

    st.success(f"Evaluated {state['clean_rows']:,} validated project rows across {len(results)} geography level(s).")

    overview_tab, detail_tab, export_tab = st.tabs(
        ["Cross-Level Overview", "Level Deep Dive", "Export Artifacts"]
    )

    with overview_tab:
        st.subheader("Before vs. After Tuning Summary")
        if not state["all_ba"].empty:
            st.dataframe(state["all_ba"], use_container_width=True)

        st.subheader("Top Strategic Areas Across Evaluated Levels")
        if not state["all_top"].empty:
            cols_show = [
                c
                for c in [
                    "Geography_Level",
                    "Strategic_Area",
                    "Siting_Suitability_Score",
                    "Siting_Priority_Tier",
                    "Yield_Cluster",
                    "Specific_Yield_kWh_per_kWdc",
                    "Total_kWdc",
                ]
                if c in state["all_top"].columns
            ]
            st.dataframe(state["all_top"][cols_show], use_container_width=True)

    with detail_tab:
        active_lvl = st.selectbox("Select geography level", options=list(results.keys()))
        lvl_data = results[active_lvl]

        c1, c2, c3 = st.columns(3)
        c1.metric("Selected Tuned Model", lvl_data["best_key"])
        c2.metric("Areas Evaluated", len(lvl_data["scored_tbl"]))
        c3.metric(
            "Top Strategic Area",
            f"{lvl_data['scored_tbl'].index[0]} ({lvl_data['scored_tbl'].iloc[0]['Siting_Suitability_Score']:.1f})",
        )

        st.dataframe(lvl_data["before_after_df"], use_container_width=True)
        render_level_charts(
            active_lvl,
            lvl_data["area_tbl"],
            lvl_data["scored_tbl"],
            lvl_data["tuning_df"],
            lvl_data["before_after_df"],
            lvl_data["bundle"]["X_proc"],
            top_n=top_n,
        )

        st.subheader("Cluster Profiles")
        st.dataframe(lvl_data["profile_tbl"], use_container_width=True)

        st.subheader("Ranked Siting Table")
        st.dataframe(lvl_data["scored_tbl"], use_container_width=True)

        with st.expander("Full Hyperparameter Tuning Grid"):
            st.dataframe(lvl_data["tuning_df"], use_container_width=True)

    with export_tab:
        st.subheader("Download Reports & Tuned Models")
        if not state["all_top"].empty:
            st.download_button(
                "Download Strategic Areas Summary (CSV)",
                data=state["all_top"].to_csv(index=False).encode("utf-8"),
                file_name="strategic_areas_summary.csv",
                mime="text/csv",
            )

        selected_export_lvl = st.selectbox(
            "Choose level for model & report export",
            options=list(results.keys()),
            key="export_lvl",
        )
        exp = results[selected_export_lvl]
        st.download_button(
            f"Download {selected_export_lvl} Ranked Siting CSV",
            data=exp["scored_tbl"].to_csv().encode("utf-8"),
            file_name=f"siting_ranked_{selected_export_lvl.replace('/', '_')}.csv",
            mime="text/csv",
        )

        buf = io.BytesIO()
        joblib.dump(exp["bundle"], buf)
        st.download_button(
            f"Download {selected_export_lvl} Tuned Model Bundle (.joblib)",
            data=buf.getvalue(),
            file_name=f"model_{selected_export_lvl.replace('/', '_')}.joblib",
            mime="application/octet-stream",
        )

        meta_payload = json.dumps(
            {
                "level": selected_export_lvl,
                "selected_model": exp["best_key"],
                "weights": state["weights"],
                "top_area": str(exp["scored_tbl"].index[0]),
            },
            indent=2,
        )
        st.download_button(
            "Download Run Metadata (JSON)",
            data=meta_payload.encode("utf-8"),
            file_name="run_metadata.json",
            mime="application/json",
        )