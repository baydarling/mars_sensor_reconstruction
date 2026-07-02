import os
import numpy as np
import pandas as pd


# =====================================================
# PATHS
# =====================================================
BASE_DIR = r"C:\mars2020_meda\neuralnetwork"
DATA_DIR = os.path.join(BASE_DIR, "cleaned")

STATS_FILE = os.path.join(DATA_DIR, "cleaned_dataset_target_statistics.csv")
OUT_FILE = os.path.join(BASE_DIR, "final_reconstruction_accuracy_table_manual.csv")


# =====================================================
# MANUAL MODEL METRICS
# Values taken from training summaries
# =====================================================
METRICS = [
    # =====================
    # ATS
    # =====================
    {"group": "ATS", "target": "ATS_LOCAL_TEMP1", "mae": 1.646607, "rmse": 2.319939, "r2": 0.979641},
    {"group": "ATS", "target": "ATS_LOCAL_TEMP2", "mae": 2.569257, "rmse": 3.537624, "r2": 0.942621},
    {"group": "ATS", "target": "ATS_LOCAL_TEMP3", "mae": 2.440592, "rmse": 3.555246, "r2": 0.960161},
    {"group": "ATS", "target": "ATS_LOCAL_TEMP4", "mae": 0.788027, "rmse": 1.275160, "r2": 0.995821},
    {"group": "ATS", "target": "ATS_LOCAL_TEMP5", "mae": 0.972560, "rmse": 1.520536, "r2": 0.993643},

    # =====================
    # PS
    # =====================
    {"group": "PS", "target": "BAROCAP1_PRESSURE", "mae": 0.360890, "rmse": 0.521315, "r2": 0.999073},
    {"group": "PS", "target": "BAROCAP2_PRESSURE", "mae": 0.654441, "rmse": 0.899568, "r2": 0.997235},
    {"group": "PS", "target": "BAROCAP3_PRESSURE", "mae": 0.440159, "rmse": 0.642612, "r2": 0.999953},

    # =====================
    # TIRS
    # =====================
    {"group": "TIRS", "target": "AIR_TEMP", "mae": 0.806535, "rmse": 1.110939, "r2": 0.995770},
    {"group": "TIRS", "target": "GROUND_TEMP", "mae": 0.321423, "rmse": 0.622359, "r2": 0.999366},
    {"group": "TIRS", "target": "DOWNWARD_LW_IRRADIANCE", "mae": 0.114382, "rmse": 0.160690, "r2": 0.998987},
    {"group": "TIRS", "target": "UPWARD_LW_IRRADIANCE", "mae": 0.517110, "rmse": 1.287773, "r2": 0.998878},
    {"group": "TIRS", "target": "UPWARD_SW_IRRADIANCE", "mae": 0.244715, "rmse": 0.518175, "r2": 0.999195},

    # =====================
    # RHS
    # =====================
    {"group": "RHS", "target": "HUMICAP_A_HUMIDITY", "mae": 0.019412, "rmse": 0.048532, "r2": 0.999687},
    {"group": "RHS", "target": "HUMICAP_B_HUMIDITY", "mae": 0.014468, "rmse": 0.041026, "r2": 0.999818},
    {"group": "RHS", "target": "HUMICAP_TEMP", "mae": 0.103350, "rmse": 0.141049, "r2": 0.999937},
    {"group": "RHS", "target": "THERMOCAP1_TEMP", "mae": 0.108166, "rmse": 0.145749, "r2": 0.999933},
    {"group": "RHS", "target": "THERMOCAP2_TEMP", "mae": 0.145946, "rmse": 0.207163, "r2": 0.999865},

    # =====================
    # RDS TOP
    # =====================
    {"group": "RDS", "target": "RDS_TOP_1", "mae": 1.427771e-04, "rmse": 4.172553e-04, "r2": 9.990699e-01},
    {"group": "RDS", "target": "RDS_TOP_2", "mae": 8.898548e-04, "rmse": 2.526953e-03, "r2": 9.997086e-01},
    {"group": "RDS", "target": "RDS_TOP_3", "mae": 2.561568e-02, "rmse": 9.163125e-02, "r2": 9.986133e-01},
    {"group": "RDS", "target": "RDS_TOP_4", "mae": 3.079972e-02, "rmse": 1.095641e-01, "r2": 9.990154e-01},
    {"group": "RDS", "target": "RDS_TOP_5", "mae": 2.383726e-02, "rmse": 7.535785e-02, "r2": 9.983218e-01},
    {"group": "RDS", "target": "RDS_TOP_6", "mae": 6.749513e-03, "rmse": 2.042896e-02, "r2": 9.988229e-01},
    {"group": "RDS", "target": "RDS_TOP_7", "mae": 1.158850e+00, "rmse": 3.156033e+00, "r2": 9.989819e-01},
    {"group": "RDS", "target": "RDS_TOP_8", "mae": 5.202154e-02, "rmse": 1.517790e-01, "r2": 9.930573e-01},

    # =====================
    # RDS LAT
    # =====================
    {"group": "RDS", "target": "RDS_LAT_1", "mae": 4.264187e-08, "rmse": 3.171090e-07, "r2": -7.573295e+08},
    {"group": "RDS", "target": "RDS_LAT_2", "mae": 1.347084e-04, "rmse": 2.327413e-04, "r2": 9.995886e-01},
    {"group": "RDS", "target": "RDS_LAT_3", "mae": 1.123427e-04, "rmse": 2.433525e-04, "r2": 9.972052e-01},
    {"group": "RDS", "target": "RDS_LAT_4", "mae": 3.829153e-04, "rmse": 1.016343e-03, "r2": 9.907453e-01},
    {"group": "RDS", "target": "RDS_LAT_5", "mae": 9.439489e-05, "rmse": 1.831604e-04, "r2": 9.970657e-01},
    {"group": "RDS", "target": "RDS_LAT_6", "mae": 1.858210e-04, "rmse": 3.987832e-04, "r2": 9.957904e-01},
    {"group": "RDS", "target": "RDS_LAT_7", "mae": 1.088317e-04, "rmse": 2.018927e-04, "r2": 9.985312e-01},
    {"group": "RDS", "target": "RDS_LAT_8", "mae": 5.770014e-05, "rmse": 1.071768e-04, "r2": 9.983753e-01},
]


# =====================================================
# LOAD DATASET STATISTICS
# =====================================================
if not os.path.exists(STATS_FILE):
    raise FileNotFoundError(f"Statistics file not found: {STATS_FILE}")

stats_df = pd.read_csv(STATS_FILE)
metrics_df = pd.DataFrame(METRICS)


required_stats_cols = [
    "sensor_group",
    "target",
    "unit",
    "mean",
    "mean_abs",
    "std",
    "min",
    "max",
]

missing_stats_cols = [c for c in required_stats_cols if c not in stats_df.columns]
if missing_stats_cols:
    raise ValueError(f"Missing columns in statistics file: {missing_stats_cols}")


# =====================================================
# MERGE MODEL METRICS WITH DATASET STATISTICS
# =====================================================
merged = pd.merge(
    metrics_df,
    stats_df,
    left_on=["group", "target"],
    right_on=["sensor_group", "target"],
    how="left"
)


missing_rows = merged[merged["mean_abs"].isna()]
if len(missing_rows) > 0:
    print("\nWARNING: Some targets were not matched with cleaned dataset statistics:")
    print(missing_rows[["group", "target"]])


# =====================================================
# ACCURACY-LIKE CALCULATION
# =====================================================
EPS = 1e-12


def safe_div(num, den):
    if pd.isna(num) or pd.isna(den) or abs(den) < EPS:
        return np.nan
    return num / den


relative_mae_mean = []
accuracy_like_mean = []

nmae_range = []
accuracy_like_range = []

recommended_accuracy = []
recommended_norm = []
notes = []

for _, row in merged.iterrows():
    group = row["group"]
    target = row["target"]
    mae = row["mae"]

    mean_abs = row["mean_abs"]
    min_val = row["min"]
    max_val = row["max"]

    value_range = max_val - min_val if pd.notna(max_val) and pd.notna(min_val) else np.nan

    # -------------------------------------------------
    # 1) Mean-based relative MAE
    # Relative MAE (%) = MAE / mean(abs(y_true)) * 100
    # -------------------------------------------------
    rel_mean = safe_div(mae, mean_abs) * 100
    acc_mean = 100 - rel_mean if pd.notna(rel_mean) else np.nan

    # -------------------------------------------------
    # 2) Range-based normalized MAE
    # NMAE range (%) = MAE / (max(y_true) - min(y_true)) * 100
    # -------------------------------------------------
    rel_range = safe_div(mae, value_range) * 100
    acc_range = 100 - rel_range if pd.notna(rel_range) else np.nan

    relative_mae_mean.append(rel_mean)
    accuracy_like_mean.append(acc_mean)

    nmae_range.append(rel_range)
    accuracy_like_range.append(acc_range)

    # -------------------------------------------------
    # Recommended accuracy metric
    # Most physical variables: mean_abs-based
    # RDS and near-zero variables: range-based is safer
    # -------------------------------------------------
    if group == "RDS" or (pd.notna(mean_abs) and abs(mean_abs) < 1e-6):
        recommended_accuracy.append(acc_range)
        recommended_norm.append("range-based")
        notes.append(
            "RDS or near-zero signal: range-based normalization is safer than mean-based percentage."
        )
    else:
        recommended_accuracy.append(acc_mean)
        recommended_norm.append("mean-absolute-based")
        notes.append(
            "Mean-absolute-based accuracy-like score is suitable for this physical variable."
        )


merged["Relative_MAE_mean_%"] = relative_mae_mean
merged["Accuracy_like_mean_%"] = accuracy_like_mean

merged["NMAE_range_%"] = nmae_range
merged["Accuracy_like_range_%"] = accuracy_like_range

merged["Recommended_accuracy_like_%"] = recommended_accuracy
merged["Recommended_normalization"] = recommended_norm
merged["Accuracy_note"] = notes


# =====================================================
# FINAL TABLE
# =====================================================
final_cols = [
    "group",
    "target",
    "unit",
    "mae",
    "rmse",
    "r2",
    "mean_abs",
    "std",
    "min",
    "max",
    "Relative_MAE_mean_%",
    "Accuracy_like_mean_%",
    "NMAE_range_%",
    "Accuracy_like_range_%",
    "Recommended_accuracy_like_%",
    "Recommended_normalization",
    "Accuracy_note",
]

final_df = merged[[c for c in final_cols if c in merged.columns]].copy()


# =====================================================
# ROUNDING
# =====================================================
round_cols = [
    "mae",
    "rmse",
    "r2",
    "mean_abs",
    "std",
    "min",
    "max",
    "Relative_MAE_mean_%",
    "Accuracy_like_mean_%",
    "NMAE_range_%",
    "Accuracy_like_range_%",
    "Recommended_accuracy_like_%",
]

for c in round_cols:
    if c in final_df.columns:
        final_df[c] = final_df[c].round(6)


# =====================================================
# SAVE
# =====================================================
final_df.to_csv(OUT_FILE, index=False)

print("\nFinal accuracy-like table saved:")
print(OUT_FILE)

print("\nPreview:")
print(final_df.to_string(index=False))


# =====================================================
# GROUP SUMMARY
# =====================================================
print("\n\nGroup-level recommended accuracy summary:")
group_summary = (
    final_df
    .groupby("group")["Recommended_accuracy_like_%"]
    .agg(["mean", "min", "max"])
    .reset_index()
)

group_summary[["mean", "min", "max"]] = group_summary[["mean", "min", "max"]].round(4)

print(group_summary.to_string(index=False))