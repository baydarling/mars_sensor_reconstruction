# =====================================================
#   ATS FALLBACK MODEL TEMPLATE (NO FEATURE IMPORTANCE)
#   - Predicts one ATS_LOCAL_TEMP* using OTHER sensors
#   - Robust preprocessing (train-fit encoder/scaler)
#   - Exports: .keras + SavedModel + scaler + encoder + feature_order
# =====================================================

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping


# =============================
# CONFIG
# =============================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = "cleaned"

# Change ONLY this:
TARGET = "ATS_LOCAL_TEMP5"   # <-- set to TEMP2 / TEMP3 / TEMP4 / TEMP5


# =============================
# 1) LOAD + MERGE (same logic)
# =============================
sensor_files = {
    "ATS": "cleaned_ATS.csv",
    "ENG": "cleaned_ENG.csv",
    "RDS": "cleaned_RDS.csv",
    "RHS": "cleaned_RHS.csv",
    "TIRS": "cleaned_TIRS.csv",
    "PS":  "cleaned_PS.csv",
}

dfs = {k: pd.read_csv(os.path.join(DATA_DIR, v)) for k, v in sensor_files.items()}

# Common LMST using PS as base (same as your ATS temp4 trainer)
common_lmst = set(dfs["PS"]["LMST"])
for df in dfs.values():
    common_lmst &= set(df["LMST"])

for k in dfs:
    dfs[k] = dfs[k][dfs[k]["LMST"].isin(common_lmst)].reset_index(drop=True)

merged = dfs["PS"]
for k in ["ENG", "RDS", "RHS", "TIRS", "ATS"]:
    merged = pd.merge(merged, dfs[k], on="LMST", suffixes=("", f"_{k}"))


# =============================
# 2) FEATURES (NO ATS in inputs)
# =============================
feature_groups = {
    "RDS": [col for col in merged.columns if col.startswith("RDS")],

    "RHS": [
        col for col in merged.columns
        if col.startswith("HUMICAP") or col.startswith("THERMOCAP")
    ],

    "TIRS": [
        col for col in merged.columns if col in [
            "DOWNWARD_LW_IRRADIANCE", "DOWNWARD_LW_IRRADIANCE_UNCERTAINTY",
            "AIR_TEMP", "AIR_TEMP_UNCERTAINTY",
            "UPWARD_SW_IRRADIANCE", "UPWARD_SW_IRRADIANCE_UNCERTAINTY",
            "UPWARD_LW_IRRADIANCE", "UPWARD_LW_IRRADIANCE_UNCERTAINTY",
            "GROUND_TEMP", "GROUND_TEMP_UNCERTAINTY"
        ]
    ],

    "ENG": [col for col in merged.columns if col in [
        "RSM_HEAD_OUTSIDE_TIRS_UPWARD_LOOKING_FOV",
        "WHEEL_OUTSIDE_TIRS_DOWNWARD_LOOKING_FOV",
        "SUN_OUTSIDE_TIRS_FOV",
        "ROVER_LOW_TILT",
        "TIRS_GROUND_FOOTPRINT_NOT_IN_SHADOW",
        "ROVER_HGA_OFF",
        "SKYCAM_OFF",
        "ROVER_STILL"
    ]],

    "PS": [
        col for col in merged.columns
        if "PRESSURE" in col.upper() or col.startswith("PS_") or col.startswith("BAROCAP")
    ]
}

all_features = sum(feature_groups.values(), [])
X_raw = merged[all_features].copy()

if TARGET not in merged.columns:
    raise KeyError(f"TARGET '{TARGET}' not found in merged columns. Check cleaned_ATS.csv and merge result.")

y = merged[TARGET].astype(float).copy()


# =============================
# 3) SPLIT FIRST (NO LEAKAGE)
# =============================
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=SEED
)

# Identify categorical vs numeric
cat_cols = [c for c in X_train_raw.columns if X_train_raw[c].dtype == "object"]
num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

# numeric: coerce + fill with TRAIN medians
train_num = X_train_raw[num_cols].apply(pd.to_numeric, errors="coerce") if num_cols else pd.DataFrame(index=X_train_raw.index)
num_medians = train_num.median(numeric_only=True) if num_cols else None

def prep_numeric(df: pd.DataFrame) -> np.ndarray:
    if not num_cols:
        return np.zeros((len(df), 0), dtype=np.float32)
    out = df[num_cols].apply(pd.to_numeric, errors="coerce")
    out = out.fillna(num_medians)
    return out.to_numpy(dtype=np.float32)

encoder = None
if cat_cols:
    X_train_raw[cat_cols] = X_train_raw[cat_cols].fillna("<<MISSING>>")
    X_test_raw[cat_cols] = X_test_raw[cat_cols].fillna("<<MISSING>>")
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(X_train_raw[cat_cols])

def prep_categorical(df: pd.DataFrame) -> np.ndarray:
    if not cat_cols:
        return np.zeros((len(df), 0), dtype=np.float32)
    dfc = df[cat_cols].fillna("<<MISSING>>")
    return encoder.transform(dfc).astype(np.float32)

def transform(df: pd.DataFrame) -> np.ndarray:
    return np.hstack([prep_numeric(df), prep_categorical(df)])

X_train_proc = transform(X_train_raw)
X_test_proc  = transform(X_test_raw)

# Scale train-fit
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train_proc)
X_test  = scaler.transform(X_test_proc)


# =============================
# 4) MODEL TRAIN
# =============================
model = Sequential([
    Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

early_stop = EarlyStopping(patience=10, restore_best_weights=True, monitor="val_loss")
model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)


# =============================
# 5) EVALUATION
# =============================
loss, mae = model.evaluate(X_test, y_test, verbose=0)
y_pred = model.predict(X_test, verbose=0).reshape(-1)

mse_val = mean_squared_error(y_test, y_pred)
rmse_val = float(np.sqrt(mse_val))
r2_val = r2_score(y_test, y_pred)

print(f"\n📊 {TARGET} FALLBACK MODEL RESULTS")
print("MAE :", float(mae))
print("RMSE:", rmse_val)
print("R²  :", float(r2_val))


# =============================
# 6) EXPORT (KERAS + SAVEDMODEL + PREPROCESS)
# =============================
os.makedirs("saved_models", exist_ok=True)

name = TARGET.lower()
KERAS_MODEL_PATH = f"saved_models/{name}_model.keras"
SAVEDMODEL_DIR   = f"saved_models/{name}_savedmodel"
SCALER_PATH      = f"saved_models/{name}_scaler.pkl"
ENCODER_PATH     = f"saved_models/{name}_encoder.pkl"
FEATURE_ORDER    = f"saved_models/{name}_feature_order.json"

model.save(KERAS_MODEL_PATH)
print(f"\n✅ Keras model saved: {KERAS_MODEL_PATH}")

# SavedModel export (Keras 3) with fallback
try:
    model.export(SAVEDMODEL_DIR)
    print(f"✅ SavedModel exported (model.export): {SAVEDMODEL_DIR}")
except Exception:
    tf.saved_model.save(model, SAVEDMODEL_DIR)
    print(f"✅ SavedModel exported (tf.saved_model.save): {SAVEDMODEL_DIR}")

joblib.dump(scaler, SCALER_PATH)
if encoder is not None:
    joblib.dump(encoder, ENCODER_PATH)

with open(FEATURE_ORDER, "w", encoding="utf-8") as f:
    json.dump({"numeric_cols": num_cols, "categorical_cols": cat_cols}, f, ensure_ascii=False, indent=2)

print(f"✅ Scaler saved: {SCALER_PATH}")
if encoder is not None:
    print(f"✅ Encoder saved: {ENCODER_PATH}")
print(f"✅ Feature order saved: {FEATURE_ORDER}")