import os
import json
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =============================
# PATHS
# =============================
DATA_DIR = r"C:\mars2020_meda\neuralnetwork\cleaned"
ATS_SAVE_DIR = r"C:\mars2020_meda\neuralnetwork\saved_models\atssavedmodels"

TARGET = "ATS_LOCAL_TEMP1"
OUT_FILE = r"C:\mars2020_meda\neuralnetwork\ats_temp1_fault_switch_log.csv"

# =============================
# SELECTION
# =============================
LMST_PREFIX = "00001M16:06"
N_ROWS = 20

# =============================
# FAULT INJECTION (TEST ICIN)
# =============================
ENABLE_FAULT_INJECTION = True

# Bu listedeki satirlarda measurement'i NaN yapacak
INJECT_NAN_ROWS = [5, 6, 7]

# Bu listedeki satirlarda measurement'i fiziksel olarak anlamsiz yapacak
INJECT_RANGE_ROWS = [12]

# Bu satirlarda measurement'i sabit yapacak (stuck simulasyonu)
INJECT_STUCK_ROWS = [15, 16, 17]

# =============================
# FAULT RULES
# =============================
TEMP_MIN = 150.0
TEMP_MAX = 320.0
JUMP_THRESHOLD = 8.0
STUCK_WINDOW = 3
STUCK_STD_THRESHOLD = 0.02


# =============================
# 1) LOAD NON-ATS INPUTS
# =============================
sensor_files = {
    "ENG": "cleaned_ENG.csv",
    "RDS": "cleaned_RDS.csv",
    "RHS": "cleaned_RHS.csv",
    "TIRS": "cleaned_TIRS.csv",
    "PS":  "cleaned_PS.csv",
}
dfs = {k: pd.read_csv(os.path.join(DATA_DIR, v)) for k, v in sensor_files.items()}

common_lmst = set(dfs["PS"]["LMST"])
for df in dfs.values():
    common_lmst &= set(df["LMST"])

for k in dfs:
    dfs[k] = dfs[k][dfs[k]["LMST"].isin(common_lmst)].reset_index(drop=True)

merged = dfs["PS"]
for k in ["ENG", "RDS", "RHS", "TIRS"]:
    merged = pd.merge(merged, dfs[k], on="LMST", suffixes=("", f"_{k}"))

merged = merged.sort_values("LMST").reset_index(drop=True)

# =============================
# 2) SELECT SUBSET
# =============================
subset = merged[merged["LMST"].astype(str).str.startswith(LMST_PREFIX)].copy()
subset = subset.sort_values("LMST").head(N_ROWS).reset_index(drop=True)

if len(subset) == 0:
    print("Example LMSTs:", merged["LMST"].head(10).tolist())
    raise ValueError("No rows matched LMST_PREFIX.")

print(f"\nLMST_PREFIX = {LMST_PREFIX}")
print(f"Rows selected = {len(subset)}\n")

# =============================
# 3) LOAD TRUE ATS MEASUREMENTS (FOR EVAL ONLY)
# =============================
ats_df = pd.read_csv(os.path.join(DATA_DIR, "cleaned_ATS.csv"))
ats_df = ats_df[["LMST", TARGET]].copy()
ats_df = ats_df.rename(columns={TARGET: f"{TARGET}_meas_true"})

subset = pd.merge(subset, ats_df, on="LMST", how="left")

# =============================
# 4) OPTIONAL FAULT INJECTION
# =============================
if ENABLE_FAULT_INJECTION:
    # NaN injection
    for idx in INJECT_NAN_ROWS:
        if 0 <= idx < len(subset):
            subset.loc[idx, f"{TARGET}_meas_true"] = np.nan

    # Range fault injection
    for idx in INJECT_RANGE_ROWS:
        if 0 <= idx < len(subset):
            subset.loc[idx, f"{TARGET}_meas_true"] = 999.0

    # Stuck fault injection
    if INJECT_STUCK_ROWS:
        valid_rows = [i for i in INJECT_STUCK_ROWS if 0 <= i < len(subset)]
        if valid_rows:
            stuck_value = subset.loc[valid_rows[0], f"{TARGET}_meas_true"]
            for idx in valid_rows:
                subset.loc[idx, f"{TARGET}_meas_true"] = stuck_value

# =============================
# 5) BUILD INPUT FEATURES
# =============================
feature_groups = {
    "RDS": [c for c in merged.columns if c.startswith("RDS")],
    "RHS": [c for c in merged.columns if c.startswith("HUMICAP") or c.startswith("THERMOCAP")],
    "TIRS": [c for c in merged.columns if c in [
        "DOWNWARD_LW_IRRADIANCE", "DOWNWARD_LW_IRRADIANCE_UNCERTAINTY",
        "AIR_TEMP", "AIR_TEMP_UNCERTAINTY",
        "UPWARD_SW_IRRADIANCE", "UPWARD_SW_IRRADIANCE_UNCERTAINTY",
        "UPWARD_LW_IRRADIANCE", "UPWARD_LW_IRRADIANCE_UNCERTAINTY",
        "GROUND_TEMP", "GROUND_TEMP_UNCERTAINTY"
    ]],
    "ENG": [c for c in merged.columns if c in [
        "RSM_HEAD_OUTSIDE_TIRS_UPWARD_LOOKING_FOV",
        "WHEEL_OUTSIDE_TIRS_DOWNWARD_LOOKING_FOV",
        "SUN_OUTSIDE_TIRS_FOV",
        "ROVER_LOW_TILT",
        "TIRS_GROUND_FOOTPRINT_NOT_IN_SHADOW",
        "ROVER_HGA_OFF",
        "SKYCAM_OFF",
        "ROVER_STILL"
    ]],
    "PS": [c for c in merged.columns if "PRESSURE" in c.upper() or c.startswith("PS_") or c.startswith("BAROCAP")],
}
BASE_FEATURES = sum(feature_groups.values(), [])

# =============================
# 6) LOAD MODEL BUNDLE
# =============================
name = TARGET.lower()
model_path = os.path.join(ATS_SAVE_DIR, f"{name}_model.keras")
scaler_path = os.path.join(ATS_SAVE_DIR, f"{name}_scaler.pkl")
encoder_path = os.path.join(ATS_SAVE_DIR, f"{name}_encoder.pkl")
order_path = os.path.join(ATS_SAVE_DIR, f"{name}_feature_order.json")

for p in [model_path, scaler_path, order_path]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing required file: {p}")

model = load_model(model_path)
scaler = joblib.load(scaler_path)
encoder = joblib.load(encoder_path) if os.path.exists(encoder_path) else None

with open(order_path, "r", encoding="utf-8") as f:
    order = json.load(f)

num_cols = order["numeric_cols"]
cat_cols = order["categorical_cols"]

def preprocess_row(row_df: pd.DataFrame) -> np.ndarray:
    if num_cols:
        num = row_df[num_cols].apply(pd.to_numeric, errors="coerce")
        num = num.fillna(num.median(numeric_only=True))
        X_num = num.to_numpy(dtype=np.float32)
    else:
        X_num = np.zeros((len(row_df), 0), dtype=np.float32)

    if cat_cols:
        if encoder is None:
            raise ValueError("categorical_cols exist but encoder.pkl missing.")
        cat = row_df[cat_cols].fillna("<<MISSING>>")
        X_cat = encoder.transform(cat).astype(np.float32)
    else:
        X_cat = np.zeros((len(row_df), 0), dtype=np.float32)

    X = np.hstack([X_num, X_cat])
    return scaler.transform(X)

# =============================
# 7) FAULT DETECTOR
# =============================
history_meas = []

def detect_fault(meas_value):
    if pd.isna(meas_value):
        return True, "NAN"

    try:
        x = float(meas_value)
    except Exception:
        return True, "PARSE"

    if x < TEMP_MIN or x > TEMP_MAX:
        return True, "RANGE"

    if len(history_meas) > 0:
        prev = history_meas[-1]
        if pd.notna(prev):
            if abs(x - prev) > JUMP_THRESHOLD:
                return True, "JUMP"

    recent = [v for v in history_meas[-(STUCK_WINDOW-1):] if pd.notna(v)]
    if len(recent) == STUCK_WINDOW - 1:
        arr = np.array(recent + [x], dtype=float)
        if np.std(arr) < STUCK_STD_THRESHOLD:
            return True, "STUCK"

    return False, "OK"

# =============================
# 8) PREDICT + SWITCH
# =============================
rows_out = []

for i in range(len(subset)):
    row = subset.iloc[i]
    row_in = pd.DataFrame([row[BASE_FEATURES].to_dict()])

    Xs = preprocess_row(row_in)
    pred = float(model.predict(Xs, verbose=0).reshape(-1)[0])

    meas = row[f"{TARGET}_meas_true"]
    is_fault, reason = detect_fault(meas)

    final_val = pred if is_fault else float(meas)
    source = "PRED" if is_fault else "MEAS"

    rows_out.append({
        "LMST": row["LMST"],
        f"{TARGET}_meas": meas,
        f"{TARGET}_pred": pred,
        f"{TARGET}_final": final_val,
        "source": source,
        "fault_reason": reason
    })

    history_meas.append(meas)

# =============================
# 9) SAVE LOG
# =============================
out_df = pd.DataFrame(rows_out)
out_df.to_csv(OUT_FILE, index=False)

print(f"\n✅ Fault-switch log saved: {OUT_FILE}\n")
print(out_df)

# =============================
# 10) METRICS
# =============================
valid_mask = out_df[f"{TARGET}_meas"].notna() & \
             (out_df[f"{TARGET}_meas"] >= TEMP_MIN) & \
             (out_df[f"{TARGET}_meas"] <= TEMP_MAX)

if valid_mask.sum() > 1:
    y_true = out_df.loc[valid_mask, f"{TARGET}_meas"].astype(float)
    y_pred = out_df.loc[valid_mask, f"{TARGET}_pred"].astype(float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print("\nPrediction vs valid measurements:")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²  : {r2:.4f}")
else:
    print("\nNot enough valid measurement rows for metric calculation.")

print("\nSource counts:")
print(out_df["source"].value_counts())

print("\nFault reasons:")
print(out_df["fault_reason"].value_counts())