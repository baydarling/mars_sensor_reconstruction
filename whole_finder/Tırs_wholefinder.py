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
SAVE_DIR = os.path.join("saved_models", "tirssavedmodels")
os.makedirs(SAVE_DIR, exist_ok=True)

# True ise asagidaki MANUAL_TARGETS kullanilir
# False ise cleaned_TIRS.csv'den otomatik bulunur
USE_MANUAL_TARGETS = True

MANUAL_TARGETS = [
   # "AIR_TEMP",
    # "GROUND_TEMP",
    # "DOWNWARD_LW_IRRADIANCE",
    # "UPWARD_LW_IRRADIANCE",
     "UPWARD_SW_IRRADIANCE",
]

# Otomatik mod aciksa:
AUTO_TARGETS = [
    "AIR_TEMP",
    "GROUND_TEMP",
    "DOWNWARD_LW_IRRADIANCE",
    "UPWARD_SW_IRRADIANCE",
    "UPWARD_LW_IRRADIANCE",
    "AIR_TEMP_UNCERTAINTY",
    "GROUND_TEMP_UNCERTAINTY",
    "DOWNWARD_LW_IRRADIANCE_UNCERTAINTY",
    "UPWARD_SW_IRRADIANCE_UNCERTAINTY",
    "UPWARD_LW_IRRADIANCE_UNCERTAINTY",
]


# =============================
# 1) LOAD + MERGE
#    (ATS base, PS ve ATS wholefinder mantigi gibi)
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


# =============================
# 2) SELECT TARGETS
# =============================
tirs_cols = dfs["TIRS"].columns.tolist()

if USE_MANUAL_TARGETS:
    TARGETS = MANUAL_TARGETS
else:
    TARGETS = [c for c in AUTO_TARGETS if c in tirs_cols]

if not TARGETS:
    raise ValueError("No TIRS targets selected.")

missing_targets = [t for t in TARGETS if t not in merged.columns]
if missing_targets:
    raise ValueError(f"These targets were not found in merged data: {missing_targets}")

print("\nSelected TIRS targets:")
for t in TARGETS:
    print(" -", t)


# =============================
# 3) FEATURE GROUPS
#    target TIRS kolonunu inputtan cikaracagiz
#    hatta tum TIRS grubunu komple inputtan cikariyoruz
#    cunku amac: bir TIRS kanalini diger sensor gruplariyla tahmin etmek
# =============================
base_feature_groups = {
    "ATS": [col for col in merged.columns if col.startswith("ATS_LOCAL_TEMP")],

    "RDS": [
        col for col in merged.columns
        if col.startswith("RDS_LAT") or col.startswith("RDS_TOP")
    ],

    "RHS": [
        col for col in merged.columns
        if (col.startswith("HUMICAP") or col.startswith("THERMOCAP"))
        and not col.endswith("_PS")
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
            "ROVER_STILL"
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

    "TIRS": [
        
    ],
}


# =============================
# 4) TRAIN ONE TARGET FUNCTION
# =============================
def train_one_target(target: str):
    print("\n" + "=" * 70)
    print(f"TRAINING TARGET: {target}")
    print("=" * 70)

    if target not in merged.columns:
        print(f"[SKIP] {target} not found in merged columns.")
        return

    feature_groups = {k: list(v) for k, v in base_feature_groups.items()}

    # TIRS hedef tahmini yaparken tum TIRS grubunu inputtan cikar
    feature_groups["TIRS"] = []

    all_features = sum(feature_groups.values(), [])
    all_features = [c for c in all_features if c in merged.columns]

    X_raw = merged[all_features].copy()
    y = merged[target].astype(float).copy()

    # split first
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=SEED
    )

    # categorical vs numeric
    cat_cols = [c for c in X_train_raw.columns if X_train_raw[c].dtype == "object"]
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

    # numeric preprocessing
    train_num = (
        X_train_raw[num_cols].apply(pd.to_numeric, errors="coerce")
        if num_cols else pd.DataFrame(index=X_train_raw.index)
    )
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
    X_test_proc = transform(X_test_raw)

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_proc)
    X_test = scaler.transform(X_test_proc)

    # model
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
        X_train, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    # evaluation
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    y_pred = model.predict(X_test, verbose=0).reshape(-1)

    mse_val = mean_squared_error(y_test, y_pred)
    rmse_val = float(np.sqrt(mse_val))
    r2_val = r2_score(y_test, y_pred)

    print(f"\nTIRS TARGET RESULTS: {target}")
    print("MAE :", float(mae))
    print("RMSE:", rmse_val)
    print("R²  :", float(r2_val))

    # export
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
        print(f"Saved SavedModel (fallback): {savedmodel_dir}")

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
# 5) LOOP OVER SELECTED TARGETS
# =============================
for target in TARGETS:
    train_one_target(target)

print("\nAll selected TIRS target trainings completed.")