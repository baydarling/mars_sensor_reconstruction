import os
import json
import joblib
import numpy as np
import pandas as pd
import random

from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =============================
# PATHS
# =============================
DATA_DIR = r"C:\mars2020_meda\neuralnetwork\cleaned"

# Yeni temiz modeller
ATS_SAVE_DIR = r"C:\mars2020_meda\neuralnetwork\saved_models_fixed\atssavedmodels"

OUT_FILE = r"C:\mars2020_meda\neuralnetwork\ats_full_fault_switch_log_fixed.csv"


# =============================
# SELECTION
# =============================
LMST_PREFIX = "00001M"
N_ROWS = 100


TARGETS = [
    "ATS_LOCAL_TEMP1",
    "ATS_LOCAL_TEMP2",
    "ATS_LOCAL_TEMP3",
    "ATS_LOCAL_TEMP4",
    "ATS_LOCAL_TEMP5",
]


# =============================
# FAULT INJECTION
# =============================
ENABLE_FAULT_INJECTION = True

FAULT_CONFIG = {
    "ATS_LOCAL_TEMP1": {
        "nan_rows":   [5, 6, 7, 40],
        "range_rows": [12, 45],
        "stuck_rows": [15, 16, 17, 18, 19, 20],
    },

    "ATS_LOCAL_TEMP2": {
        "nan_rows":   [2, 3, 35],
        "range_rows": [10, 42],
        "stuck_rows": [14, 15, 16, 17, 18, 19],
    },

    "ATS_LOCAL_TEMP3": {
        "nan_rows":   [8, 28],
        "range_rows": [11, 48],
        "stuck_rows": [17, 18, 19, 20, 21, 22],
    },

    "ATS_LOCAL_TEMP4": {
        "nan_rows":   [1, 22],
        "range_rows": [9, 44],
        "stuck_rows": [12, 13, 14, 15, 16, 17],
    },

    "ATS_LOCAL_TEMP5": {
        "nan_rows":   [4, 26],
        "range_rows": [7, 38],
        "stuck_rows": [10, 11, 12, 13, 14, 15],
    },
}


# =============================
# FAULT RULES
# =============================
TEMP_MIN = 242.0
TEMP_MAX = 257.0
JUMP_THRESHOLD = 8.0
STUCK_WINDOW = 6
STUCK_STD_THRESHOLD = 0.02


# =============================
# 1) LOAD NON-ATS INPUT DATA
# ATS input yok. Leakage olmasin.
# =============================
sensor_files = {
    "ENG": "cleaned_ENG.csv",
    "RDS": "cleaned_RDS.csv",
    "RHS": "cleaned_RHS.csv",
    "TIRS": "cleaned_TIRS.csv",
    "PS":  "cleaned_PS.csv",
}

dfs = {
    k: pd.read_csv(os.path.join(DATA_DIR, v))
    for k, v in sensor_files.items()
}


# Common LMST
common_lmst = set(dfs["PS"]["LMST"])

for df_sensor in dfs.values():
    common_lmst &= set(df_sensor["LMST"])

for k in dfs:
    dfs[k] = dfs[k][dfs[k]["LMST"].isin(common_lmst)].reset_index(drop=True)


# Merge non-ATS data
merged = dfs["PS"].copy()

for k in ["ENG", "RDS", "RHS", "TIRS"]:
    merged = pd.merge(
        merged,
        dfs[k],
        on="LMST",
        how="inner",
        suffixes=("", f"_{k}")
    )

merged = merged.sort_values("LMST").reset_index(drop=True)


# =============================
# 2) SELECT SUBSET
# =============================
subset = merged[merged["LMST"].astype(str).str.startswith(LMST_PREFIX)].copy()
subset = subset.sort_values("LMST").head(N_ROWS).reset_index(drop=True)

if len(subset) == 0:
    print("Example LMST values:", merged["LMST"].head(10).tolist())
    raise ValueError("No rows matched LMST_PREFIX.")

print(f"\nLMST_PREFIX = {LMST_PREFIX}")
print(f"Rows selected = {len(subset)}\n")


# =============================
# 3) LOAD TRUE ATS MEASUREMENTS
# Only for measurement/fault/evaluation.
# =============================
ats_df = pd.read_csv(os.path.join(DATA_DIR, "cleaned_ATS.csv"))

keep_cols = ["LMST"] + TARGETS
ats_df = ats_df[keep_cols].copy()

for t in TARGETS:
    ats_df = ats_df.rename(columns={t: f"{t}_meas_true"})

subset = pd.merge(subset, ats_df, on="LMST", how="left")


# =============================
# 4) OPTIONAL FAULT INJECTION
# =============================
if ENABLE_FAULT_INJECTION:
    RANGE_FAULT_VALUES = [241.0, 241.2, 257.5, 258.0]

    for target in TARGETS:
        meas_col = f"{target}_meas_true"
        cfg = FAULT_CONFIG.get(target, {})

        # NaN injection
        for idx in cfg.get("nan_rows", []):
            if 0 <= idx < len(subset):
                subset.loc[idx, meas_col] = np.nan

        # Range injection
        for idx in cfg.get("range_rows", []):
            if 0 <= idx < len(subset):
                subset.loc[idx, meas_col] = random.choice(RANGE_FAULT_VALUES)

        # Stuck injection
        stuck_rows = [i for i in cfg.get("stuck_rows", []) if 0 <= i < len(subset)]

        if stuck_rows:
            stuck_value = subset.loc[stuck_rows[0], meas_col]
            for idx in stuck_rows:
                subset.loc[idx, meas_col] = stuck_value


# =============================
# 5) LOAD MODEL BUNDLES
# =============================
def load_bundle(target: str):
    name = target.lower()

    model_path = os.path.join(ATS_SAVE_DIR, f"{name}_model.keras")
    scaler_path = os.path.join(ATS_SAVE_DIR, f"{name}_scaler.pkl")
    encoder_path = os.path.join(ATS_SAVE_DIR, f"{name}_encoder.pkl")
    order_path = os.path.join(ATS_SAVE_DIR, f"{name}_feature_order.json")

    for p in [model_path, scaler_path, order_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required file: {p}")

    model = load_model(model_path)
    scaler = joblib.load(scaler_path)

    encoder = None
    if os.path.exists(encoder_path):
        encoder = joblib.load(encoder_path)

    with open(order_path, "r", encoding="utf-8") as f:
        order = json.load(f)

    return {
        "model": model,
        "scaler": scaler,
        "encoder": encoder,
        "order": order,
    }


bundles = {t: load_bundle(t) for t in TARGETS}


# =============================
# 6) FEATURE CHECK
# =============================
print("\nChecking model input features...")

for target in TARGETS:
    order = bundles[target]["order"]
    required_features = order["numeric_cols"] + order["categorical_cols"]

    missing = [c for c in required_features if c not in subset.columns]

    print(f"\n{target}")
    print("Required features:", len(required_features))

    if missing:
        print("MISSING FEATURES:")
        for m in missing:
            print(" -", m)
        raise KeyError(
            f"{target} has missing model input features. "
            f"Feature/order mismatch still exists."
        )
    else:
        print("All required features found.")


# =============================
# 7) PREPROCESS
# =============================
def preprocess_row(row_df: pd.DataFrame, bundle) -> np.ndarray:
    order = bundle["order"]
    scaler = bundle["scaler"]
    encoder = bundle["encoder"]

    num_cols = order["numeric_cols"]
    cat_cols = order["categorical_cols"]

    # Numeric
    if num_cols:
        missing_num = [c for c in num_cols if c not in row_df.columns]
        if missing_num:
            raise KeyError(f"Missing numeric features: {missing_num}")

        num = row_df[num_cols].apply(pd.to_numeric, errors="coerce")

        # Tek satir prediction oldugu icin NaN kalirsa 0 yerine train-time median bilinmedigi icin
        # burada forward fallback olarak 0.0 kullaniyoruz. Normalde feature zaten NaN olmamali.
        num = num.fillna(0.0)

        X_num = num.to_numpy(dtype=np.float32)
    else:
        X_num = np.zeros((len(row_df), 0), dtype=np.float32)

    # Categorical
    if cat_cols:
        missing_cat = [c for c in cat_cols if c not in row_df.columns]
        if missing_cat:
            raise KeyError(f"Missing categorical features: {missing_cat}")

        if encoder is None:
            raise ValueError("categorical_cols exist but encoder.pkl missing.")

        cat = row_df[cat_cols].fillna("<<MISSING>>")
        X_cat = encoder.transform(cat).astype(np.float32)
    else:
        X_cat = np.zeros((len(row_df), 0), dtype=np.float32)

    X = np.hstack([X_num, X_cat])
    return scaler.transform(X)


# =============================
# 8) FAULT DETECTOR CLASS
# =============================
class FaultDetector:
    def __init__(self, temp_min, temp_max, jump_threshold, stuck_window, stuck_std_threshold):
        self.temp_min = temp_min
        self.temp_max = temp_max
        self.jump_threshold = jump_threshold
        self.stuck_window = stuck_window
        self.stuck_std_threshold = stuck_std_threshold
        self.history_meas = []

    def detect(self, meas_value):
        if pd.isna(meas_value):
            return True, "NAN"

        try:
            x = float(meas_value)
        except Exception:
            return True, "PARSE"

        if x < self.temp_min or x > self.temp_max:
            return True, "RANGE"

        if len(self.history_meas) > 0:
            prev = self.history_meas[-1]
            if pd.notna(prev):
                if abs(x - float(prev)) > self.jump_threshold:
                    return True, "JUMP"

        if self.stuck_std_threshold > 0:
            recent = [
                v for v in self.history_meas[-(self.stuck_window - 1):]
                if pd.notna(v)
            ]

            if len(recent) == self.stuck_window - 1:
                arr = np.array(recent + [x], dtype=float)
                if np.std(arr) < self.stuck_std_threshold:
                    return True, "STUCK"

        return False, "OK"

    def update(self, meas_value):
        self.history_meas.append(meas_value)


detectors = {
    t: FaultDetector(
        temp_min=TEMP_MIN,
        temp_max=TEMP_MAX,
        jump_threshold=JUMP_THRESHOLD,
        stuck_window=STUCK_WINDOW,
        stuck_std_threshold=STUCK_STD_THRESHOLD,
    )
    for t in TARGETS
}


# =============================
# 9) PREDICT + SWITCH
# =============================
rows_out = []

for i in range(len(subset)):
    row = subset.iloc[i]

    # Yeni modeller feature_order ile calisiyor.
    # Bu nedenle row'un tamamini veriyoruz.
    row_in = pd.DataFrame([row.to_dict()])

    out_row = {
        "LMST": row["LMST"]
    }

    for target in TARGETS:
        meas_col = f"{target}_meas_true"

        Xs = preprocess_row(row_in, bundles[target])

        pred = float(
            bundles[target]["model"]
            .predict(Xs, verbose=0)
            .reshape(-1)[0]
        )

        meas = row[meas_col]
        is_fault, reason = detectors[target].detect(meas)

        final_val = pred if is_fault else float(meas)
        source = "PRED" if is_fault else "MEAS"

        out_row[f"{target}_meas"] = meas
        out_row[f"{target}_pred"] = pred
        out_row[f"{target}_final"] = final_val
        out_row[f"{target}_source"] = source
        out_row[f"{target}_fault_reason"] = reason

        detectors[target].update(meas)

    rows_out.append(out_row)


# =============================
# 10) SAVE LOG
# =============================
out_df = pd.DataFrame(rows_out)
out_df.to_csv(OUT_FILE, index=False)

print(f"\nFull ATS fault-switch log saved: {OUT_FILE}\n")
print(out_df)


# =============================
# 11) METRICS
# =============================
for target in TARGETS:
    meas_col = f"{target}_meas"
    pred_col = f"{target}_pred"

    valid_mask = (
        out_df[meas_col].notna()
        & out_df[pred_col].notna()
        & (out_df[meas_col] >= TEMP_MIN)
        & (out_df[meas_col] <= TEMP_MAX)
    )

    print(f"\n--- {target} ---")

    if valid_mask.sum() > 1:
        y_true = out_df.loc[valid_mask, meas_col].astype(float)
        y_pred = out_df.loc[valid_mask, pred_col].astype(float)

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        try:
            r2 = r2_score(y_true, y_pred)
        except Exception:
            r2 = np.nan

        print(f"MAE : {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²  : {r2:.4f}")
    else:
        print("Not enough valid measurement rows for metric calculation.")

    print("Source counts:")
    print(out_df[f"{target}_source"].value_counts())

    print("Fault reasons:")
    print(out_df[f"{target}_fault_reason"].value_counts())