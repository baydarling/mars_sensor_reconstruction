import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.metrics import mean_squared_error, r2_score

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
SAVE_DIR = os.path.join("saved_models", "rdssavedmodels")
os.makedirs(SAVE_DIR, exist_ok=True)

USE_MANUAL_TARGETS = True

MANUAL_TARGETS = [
    #"RDS_TOP_1",
    #"RDS_TOP_2",
   # "RDS_TOP_3",
    # "RDS_TOP_4",
    # "RDS_TOP_5",
    # "RDS_TOP_6",
    # "RDS_TOP_7",
    # "RDS_TOP_8",
    # "RDS_LAT_1",
    # "RDS_LAT_2",
    # "RDS_LAT_3",
    # "RDS_LAT_4",
     #"RDS_LAT_5",
    # "RDS_LAT_6",
    #"RDS_LAT_7",
     "RDS_LAT_8",
]

AUTO_TARGETS = [
    "RDS_TOP_1", "RDS_TOP_2", "RDS_TOP_3", "RDS_TOP_4",
    "RDS_TOP_5", "RDS_TOP_6", "RDS_TOP_7", "RDS_TOP_8",
    "RDS_LAT_1", "RDS_LAT_2", "RDS_LAT_3", "RDS_LAT_4",
    "RDS_LAT_5", "RDS_LAT_6", "RDS_LAT_7", "RDS_LAT_8",
]


# =============================
# 1) LOAD + MERGE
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

common_lmst = set(dfs["ATS"]["LMST"])
for df in dfs.values():
    common_lmst &= set(df["LMST"])

for k in dfs:
    dfs[k] = dfs[k][dfs[k]["LMST"].isin(common_lmst)].reset_index(drop=True)

merged = dfs["ATS"]
for k in ["ENG", "RDS", "RHS", "TIRS", "PS"]:
    merged = pd.merge(merged, dfs[k], on="LMST", suffixes=("", f"_{k}"))

merged = merged.sort_values("LMST").reset_index(drop=True)


# =============================
# 2) SELECT TARGETS
# =============================
rds_cols = dfs["RDS"].columns.tolist()

if USE_MANUAL_TARGETS:
    TARGETS = MANUAL_TARGETS
else:
    TARGETS = [c for c in AUTO_TARGETS if c in rds_cols]

if not TARGETS:
    raise ValueError("No RDS targets selected.")

missing_targets = [t for t in TARGETS if t not in merged.columns]
if missing_targets:
    raise ValueError(f"These targets were not found in merged data: {missing_targets}")

print("\nSelected RDS targets:")
for t in TARGETS:
    print(" -", t)


# =============================
# 3) FEATURE GROUPS
# RDS target tahmininde tum RDS inputtan cikariliyor
# =============================
base_feature_groups = {
    "ATS": [col for col in merged.columns if col.startswith("ATS_LOCAL_TEMP")],

    "RHS": [
        col for col in merged.columns
        if (
            col.startswith("HUMICAP")
            or col.startswith("THERMOCAP")
        )
    ],

    "TIRS": [
        col for col in merged.columns if col in [
            "DOWNWARD_LW_IRRADIANCE",
            "AIR_TEMP",
            "UPWARD_SW_IRRADIANCE",
            "UPWARD_LW_IRRADIANCE",
            "GROUND_TEMP",
        ]
    ],

    "ENG": [
        col for col in merged.columns if col in [
            "RSM_HEAD_OUTSIDE_TIRS_UPWARD_LOOKING_FOV",
            "WHEEL_OUTSIDE_TIRS_DOWNWARD_LOOKING_FOV",
            "SUN_OUTSIDE_TIRS_FOV",
            "ROVER_LOW_TILT",
            "TIRS_GROUND_FOOTPRINT_NOT_IN_SHADOW",
            "ROVER_HGA_OFF",
            "SKYCAM_OFF",
            "ROVER_STILL",
        ]
    ],

    "PS": [
        col for col in merged.columns
        if (
            "PRESSURE" in col.upper()
            or col.startswith("PS_")
            or col.startswith("BAROCAP")
        )
    ],

    "RDS": [],
}


# =============================
# 4) TRAIN ONE TARGET
# =============================
def train_one_target(target: str):
    print("\n" + "=" * 70)
    print(f"TRAINING TARGET: {target}")
    print("=" * 70)

    feature_groups = {k: list(v) for k, v in base_feature_groups.items()}

    # No RDS leakage
    feature_groups["RDS"] = []

    all_features = sum(feature_groups.values(), [])
    all_features = [c for c in all_features if c in merged.columns]

    X_raw = merged[all_features].copy()
    y = merged[target].astype(float).copy()

    # =============================
    # DEBUG CHECKS
    # =============================
    print("\nFEATURES USED:")
    for f in all_features:
        print(f)

    print("\nSUSPICIOUS RDS FEATURES:")
    suspicious = [f for f in all_features if "RDS" in f.upper()]
    if suspicious:
        for f in suspicious:
            print(f)
    else:
        print("No RDS features found in input. Direct RDS leakage unlikely.")

    print("\nTARGET STATS:")
    print("min :", y.min())
    print("max :", y.max())
    print("mean:", y.mean())
    print("std :", y.std())

    # =============================
    # TIME-BASED SPLIT
    # =============================
    split_idx = int(len(X_raw) * 0.8)

    X_train_raw = X_raw.iloc[:split_idx].copy()
    X_test_raw  = X_raw.iloc[split_idx:].copy()

    y_train = y.iloc[:split_idx].copy()
    y_test  = y.iloc[split_idx:].copy()

    print("\nSplit information:")
    print("Total rows:", len(X_raw))
    print("Train rows:", len(X_train_raw))
    print("Test rows :", len(X_test_raw))

    # categorical vs numeric
    cat_cols = [c for c in X_train_raw.columns if X_train_raw[c].dtype == "object"]
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

    train_num = (
        X_train_raw[num_cols].apply(pd.to_numeric, errors="coerce")
        if num_cols else pd.DataFrame(index=X_train_raw.index)
    )
    num_medians = train_num.median(numeric_only=True) if num_cols else None

    def prep_numeric(df):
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

    def prep_categorical(df):
        if not cat_cols:
            return np.zeros((len(df), 0), dtype=np.float32)
        dfc = df[cat_cols].fillna("<<MISSING>>")
        return encoder.transform(dfc).astype(np.float32)

    def transform(df):
        return np.hstack([prep_numeric(df), prep_categorical(df)])

    X_train_proc = transform(X_train_raw)
    X_test_proc = transform(X_test_raw)

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_proc)
    X_test = scaler.transform(X_test_proc)

    model = Sequential([
        Dense(256, activation="relu", input_shape=(X_train.shape[1],)),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(1),
    ])

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    early_stop = EarlyStopping(
        patience=10,
        restore_best_weights=True,
        monitor="val_loss"
    )

    model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    y_pred = model.predict(X_test, verbose=0).reshape(-1)

    rmse_val = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2_val = r2_score(y_test, y_pred)

    print(f"\nRDS TARGET RESULTS: {target}")
    print("MAE :", float(mae))
    print("RMSE:", rmse_val)
    print("R²  :", float(r2_val))

    name = target.lower()

    keras_model_path = os.path.join(SAVE_DIR, f"{name}_model.keras")
    savedmodel_dir = os.path.join(SAVE_DIR, f"{name}_savedmodel")
    scaler_path = os.path.join(SAVE_DIR, f"{name}_scaler.pkl")
    encoder_path = os.path.join(SAVE_DIR, f"{name}_encoder.pkl")
    feature_order_path = os.path.join(SAVE_DIR, f"{name}_feature_order.json")

    model.save(keras_model_path)
    print(f"Saved Keras model: {keras_model_path}")

    try:
        model.export(savedmodel_dir)
        print(f"Saved SavedModel: {savedmodel_dir}")
    except Exception:
        tf.saved_model.save(model, savedmodel_dir)
        print(f"Saved SavedModel fallback: {savedmodel_dir}")

    joblib.dump(scaler, scaler_path)

    if encoder is not None:
        joblib.dump(encoder, encoder_path)

    with open(feature_order_path, "w", encoding="utf-8") as f:
        json.dump(
            {"numeric_cols": num_cols, "categorical_cols": cat_cols},
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved scaler: {scaler_path}")
    if encoder is not None:
        print(f"Saved encoder: {encoder_path}")
    print(f"Saved feature order: {feature_order_path}")


# =============================
# 5) LOOP
# =============================
for target in TARGETS:
    train_one_target(target)

print("\nAll selected RDS target trainings completed.")