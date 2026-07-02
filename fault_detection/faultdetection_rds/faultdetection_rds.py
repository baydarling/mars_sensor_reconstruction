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
RDS_SAVE_DIR = r"C:\mars2020_meda\neuralnetwork\saved_models_fixed\rdssavedmodels"

OUT_FILE = r"C:\mars2020_meda\neuralnetwork\rds_full_fault_switch_log_fixed.csv"


# =============================
# SELECTION
# =============================
LMST_PREFIX = "00001M"
N_ROWS = 100


TARGETS = [
    "RDS_TOP_1", "RDS_TOP_2", "RDS_TOP_3", "RDS_TOP_4",
    "RDS_TOP_5", "RDS_TOP_6", "RDS_TOP_7", "RDS_TOP_8",
    "RDS_LAT_1", "RDS_LAT_2", "RDS_LAT_3", "RDS_LAT_4",
    "RDS_LAT_5", "RDS_LAT_6", "RDS_LAT_7", "RDS_LAT_8",
]


# =============================
# FAULT INJECTION
# =============================
ENABLE_FAULT_INJECTION = True

# RDS icin STUCK testini kapattik.
# Cunku RDS sinyalleri kisa zaman araliklarinda dogal olarak cok flat olabilir.
FAULT_CONFIG = {}

for i, target in enumerate(TARGETS):
    offset = i % 5

    FAULT_CONFIG[target] = {
        "nan_rows":   [5 + offset, 35 + offset],
        "range_rows": [12 + offset, 45 + offset],
        "stuck_rows": [],   # RDS icin STUCK fault injection yok
    }


# =============================
# STUCK SETTINGS
# =============================
STUCK_WINDOW = 6

# RDS icin stuck detection tamamen kapali
RDS_STUCK_DISABLED_VALUE = -1.0


# =============================
# 1) LOAD NON-RDS INPUT DATA
# RDS input yok, leakage olmasin
# =============================
sensor_files = {
    "ATS": "cleaned_ATS.csv",
    "ENG": "cleaned_ENG.csv",
    "RHS": "cleaned_RHS.csv",
    "TIRS": "cleaned_TIRS.csv",
    "PS":  "cleaned_PS.csv",
}

dfs = {
    k: pd.read_csv(os.path.join(DATA_DIR, v))
    for k, v in sensor_files.items()
}

rds_df = pd.read_csv(os.path.join(DATA_DIR, "cleaned_RDS.csv"))


# =============================
# 2) COMMON LMST
# =============================
common_lmst = set(rds_df["LMST"])

for df_sensor in dfs.values():
    common_lmst &= set(df_sensor["LMST"])

for k in dfs:
    dfs[k] = dfs[k][dfs[k]["LMST"].isin(common_lmst)].reset_index(drop=True)

rds_df = rds_df[rds_df["LMST"].isin(common_lmst)].reset_index(drop=True)


# =============================
# 3) MERGE NON-RDS INPUTS
# =============================
merged = dfs["ATS"].copy()

for k in ["ENG", "RHS", "TIRS", "PS"]:
    merged = pd.merge(
        merged,
        dfs[k],
        on="LMST",
        how="inner",
        suffixes=("", f"_{k}")
    )

merged = merged.sort_values("LMST").reset_index(drop=True)


# =============================
# 4) ADD TRUE RDS MEASUREMENTS
# =============================
keep_cols = ["LMST"] + TARGETS
rds_true = rds_df[keep_cols].copy()

for t in TARGETS:
    rds_true = rds_true.rename(columns={t: f"{t}_meas_true"})

merged = pd.merge(merged, rds_true, on="LMST", how="left")
merged = merged.sort_values("LMST").reset_index(drop=True)


# =============================
# 5) SELECT SUBSET
# =============================
subset = merged[merged["LMST"].astype(str).str.startswith(LMST_PREFIX)].copy()
subset = subset.sort_values("LMST").head(N_ROWS).reset_index(drop=True)

if len(subset) == 0:
    print("Example LMST values:", merged["LMST"].head(10).tolist())
    raise ValueError("No rows matched LMST_PREFIX.")

print(f"\nLMST_PREFIX = {LMST_PREFIX}")
print(f"Rows selected = {len(subset)}\n")

print("Available measurement counts in selected subset:")
for t in TARGETS:
    print(t, ":", subset[f"{t}_meas_true"].notna().sum(), "/", len(subset))


# =============================
# 6) BUILD DATA-DRIVEN FAULT RULES
# =============================
def build_rds_fault_rules(full_df: pd.DataFrame, target: str):
    """
    RDS kanallarinin scale'i cok farkli oldugu icin
    sabit min/max yerine target bazli range ve jump rule uretiyoruz.

    STUCK detection RDS icin kapali.
    """

    s = pd.to_numeric(full_df[target], errors="coerce").dropna()

    if len(s) < 10:
        return {
            "min": -1e9,
            "max": 1e9,
            "jump": 1e9,
            "stuck_std": RDS_STUCK_DISABLED_VALUE,
        }

    q001 = s.quantile(0.001)
    q999 = s.quantile(0.999)

    span = q999 - q001
    mean_abs = abs(s.mean())

    eps = max(mean_abs * 1e-9, 1e-12)

    # Range margin
    if span <= eps:
        min_val = q001 - eps
        max_val = q999 + eps
    else:
        min_val = q001 - 0.2 * span
        max_val = q999 + 0.2 * span

    # Jump threshold
    diffs = s.diff().abs().dropna()

    if len(diffs) > 10:
        median_diff = diffs.median()
        q99_diff = diffs.quantile(0.99)

        jump = max(
            q99_diff * 3.0,
            median_diff * 10.0,
            eps
        )
    else:
        jump = max(span * 0.5, eps)

    # RDS icin STUCK kapali
    stuck_std = RDS_STUCK_DISABLED_VALUE

    return {
        "min": float(min_val),
        "max": float(max_val),
        "jump": float(jump),
        "stuck_std": float(stuck_std),
    }


FAULT_RULES = {
    target: build_rds_fault_rules(rds_df, target)
    for target in TARGETS
}

print("\nRDS fault rules:")
for target, rules in FAULT_RULES.items():
    print(
        target,
        "| min:", rules["min"],
        "| max:", rules["max"],
        "| jump:", rules["jump"],
        "| stuck_std:", rules["stuck_std"],
    )


# =============================
# 7) OPTIONAL FAULT INJECTION
# =============================
def make_range_fault_values(rules):
    min_val = rules["min"]
    max_val = rules["max"]

    span = max(abs(max_val - min_val), 1e-9)

    return [
        min_val - 2.0 * span,
        min_val - 1.0 * span,
        max_val + 1.0 * span,
        max_val + 2.0 * span,
    ]


if ENABLE_FAULT_INJECTION:

    for target in TARGETS:
        meas_col = f"{target}_meas_true"
        cfg = FAULT_CONFIG.get(target, {})
        rules = FAULT_RULES[target]

        range_fault_values = make_range_fault_values(rules)

        # NaN injection
        for idx in cfg.get("nan_rows", []):
            if 0 <= idx < len(subset):
                subset.loc[idx, meas_col] = np.nan

        # Range injection
        for idx in cfg.get("range_rows", []):
            if 0 <= idx < len(subset):
                subset.loc[idx, meas_col] = random.choice(range_fault_values)

        # RDS icin stuck injection kapali
        for idx in cfg.get("stuck_rows", []):
            pass


# =============================
# 8) LOAD MODEL BUNDLES
# =============================
def load_bundle(target: str):
    name = target.lower()

    model_path = os.path.join(RDS_SAVE_DIR, f"{name}_model.keras")
    scaler_path = os.path.join(RDS_SAVE_DIR, f"{name}_scaler.pkl")
    encoder_path = os.path.join(RDS_SAVE_DIR, f"{name}_encoder.pkl")
    order_path = os.path.join(RDS_SAVE_DIR, f"{name}_feature_order.json")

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
# 9) FEATURE CHECK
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
# 10) PREPROCESS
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
# 11) FAULT DETECTOR CLASS
# =============================
class FaultDetector:
    def __init__(self, min_val, max_val, jump_threshold, stuck_window, stuck_std_threshold):
        self.min_val = min_val
        self.max_val = max_val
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

        if x < self.min_val or x > self.max_val:
            return True, "RANGE"

        if len(self.history_meas) > 0:
            prev = self.history_meas[-1]
            if pd.notna(prev):
                if abs(x - float(prev)) > self.jump_threshold:
                    return True, "JUMP"

        # RDS icin stuck_std negatif oldugu icin bu blok calismaz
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


detectors = {}

for t in TARGETS:
    rules = FAULT_RULES[t]

    detectors[t] = FaultDetector(
        min_val=rules["min"],
        max_val=rules["max"],
        jump_threshold=rules["jump"],
        stuck_window=STUCK_WINDOW,
        stuck_std_threshold=rules["stuck_std"],
    )


# =============================
# 12) PREDICT + SWITCH
# =============================
rows_out = []

for i in range(len(subset)):
    row = subset.iloc[i]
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
# 13) SAVE LOG
# =============================
out_df = pd.DataFrame(rows_out)
out_df.to_csv(OUT_FILE, index=False)

print(f"\nFull RDS fault-switch log saved: {OUT_FILE}\n")
print(out_df)


# =============================
# 14) METRICS
# =============================
for target in TARGETS:
    meas_col = f"{target}_meas"
    pred_col = f"{target}_pred"

    rules = FAULT_RULES[target]

    valid_mask = (
        out_df[meas_col].notna()
        & out_df[pred_col].notna()
        & (out_df[meas_col] >= rules["min"])
        & (out_df[meas_col] <= rules["max"])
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

        print(f"MAE : {mae:.8f}")
        print(f"RMSE: {rmse:.8f}")
        print(f"R²  : {r2:.8f}")

    else:
        print("Not enough valid measurement rows for metric calculation.")

    print("Source counts:")
    print(out_df[f"{target}_source"].value_counts())

    print("Fault reasons:")
    print(out_df[f"{target}_fault_reason"].value_counts())