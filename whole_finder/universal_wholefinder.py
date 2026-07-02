import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.metrics import mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping


# =====================================================
# CONFIG
# =====================================================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = r"C:\mars2020_meda\neuralnetwork\cleaned"

# Eski saved_models klasorunu ezmemek icin fixed klasore kaydediyoruz
MODEL_ROOT = r"C:\mars2020_meda\neuralnetwork\saved_models_fixed"

# Burayi sirayla degistir:
# "ATS", "PS", "TIRS", "RHS", "RDS"
GROUP_TO_TRAIN = "RHS"

USE_MANUAL_TARGETS = False

MANUAL_TARGETS = [
    # Ornek:
    # "ATS_LOCAL_TEMP4"
]

SPLIT_MODE = "random"   # "random" veya "time"
EPOCHS = 100
BATCH_SIZE = 32


# =====================================================
# TARGET DEFINITIONS
# =====================================================
TARGETS_BY_GROUP = {
    "ATS": [
        "ATS_LOCAL_TEMP1",
        "ATS_LOCAL_TEMP2",
        "ATS_LOCAL_TEMP3",
        "ATS_LOCAL_TEMP4",
        "ATS_LOCAL_TEMP5",
    ],

    "PS": [
        "BAROCAP1_PRESSURE",
        "BAROCAP2_PRESSURE",
        "BAROCAP3_PRESSURE",
    ],

    "TIRS": [
        "AIR_TEMP",
        "GROUND_TEMP",
        "DOWNWARD_LW_IRRADIANCE",
        "UPWARD_LW_IRRADIANCE",
        "UPWARD_SW_IRRADIANCE",
    ],

    "RHS": [
        "HUMICAP_A_HUMIDITY",
        "HUMICAP_B_HUMIDITY",
        "HUMICAP_TEMP",
        "THERMOCAP1_TEMP",
        "THERMOCAP2_TEMP",
    ],

    "RDS": [
        "RDS_TOP_1", "RDS_TOP_2", "RDS_TOP_3", "RDS_TOP_4",
        "RDS_TOP_5", "RDS_TOP_6", "RDS_TOP_7", "RDS_TOP_8",
        "RDS_LAT_1", "RDS_LAT_2", "RDS_LAT_3", "RDS_LAT_4",
        "RDS_LAT_5", "RDS_LAT_6", "RDS_LAT_7", "RDS_LAT_8",
    ],
}


SAVE_FOLDERS = {
    "ATS": "atssavedmodels",
    "PS": "pssavedmodels",
    "TIRS": "tirssavedmodels",
    "RHS": "rhssavedmodels",
    "RDS": "rdssavedmodels",
}


BAD_OLD_ENG_FEATURES = [
    "RSM_HEAD_OUTSIDE_TIRS_UPWARD_LOOKING_FOV",
    "WHEEL_OUTSIDE_TIRS_DOWNWARD_LOOKING_FOV",
    "SUN_OUTSIDE_TIRS_FOV",
    "ROVER_LOW_TILT",
    "TIRS_GROUND_FOOTPRINT_NOT_IN_SHADOW",
    "ROVER_HGA_OFF",
    "SKYCAM_OFF",
    "ROVER_STILL",
]


# =====================================================
# CONFIG CHECK
# =====================================================
if GROUP_TO_TRAIN not in TARGETS_BY_GROUP:
    raise ValueError(f"Unknown GROUP_TO_TRAIN: {GROUP_TO_TRAIN}")

SAVE_DIR = os.path.join(MODEL_ROOT, SAVE_FOLDERS[GROUP_TO_TRAIN])
os.makedirs(SAVE_DIR, exist_ok=True)


# =====================================================
# 1) LOAD DATA
# =====================================================
sensor_files = {
    "ATS": "cleaned_ATS.csv",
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


# =====================================================
# 2) COMMON LMST
# =====================================================
common_lmst = set(dfs["ATS"]["LMST"])

for df in dfs.values():
    common_lmst &= set(df["LMST"])

for k in dfs:
    dfs[k] = dfs[k][dfs[k]["LMST"].isin(common_lmst)].reset_index(drop=True)


# =====================================================
# 3) MERGE ALL SENSOR DATA
# =====================================================
merged = dfs["ATS"].copy()

for k in ["ENG", "RDS", "RHS", "TIRS", "PS"]:
    merged = pd.merge(
        merged,
        dfs[k],
        on="LMST",
        how="inner",
        suffixes=("", f"_{k}")
    )

merged = merged.sort_values("LMST").reset_index(drop=True)

print("\nMerged data shape:", merged.shape)


# =====================================================
# 4) TARGET SELECTION
# =====================================================
if USE_MANUAL_TARGETS:
    TARGETS = MANUAL_TARGETS
else:
    TARGETS = TARGETS_BY_GROUP[GROUP_TO_TRAIN]

TARGETS = [t for t in TARGETS if t in merged.columns]

if not TARGETS:
    print("\nAvailable columns:")
    for c in merged.columns:
        print(c)
    raise ValueError(f"No valid targets found for group {GROUP_TO_TRAIN}.")

print("\n=====================================================")
print(f"TRAINING GROUP: {GROUP_TO_TRAIN}")
print("=====================================================")

print("\nSelected targets:")
for t in TARGETS:
    print(" -", t)


# =====================================================
# 5) FEATURE GROUPS
# =====================================================
def build_feature_groups(merged_df: pd.DataFrame):

    feature_groups = {
        "ATS": [
            c for c in merged_df.columns
            if c.startswith("ATS_LOCAL_TEMP")
        ],

        "PS": [
            c for c in merged_df.columns
            if (
                "PRESSURE" in c.upper()
                or c.startswith("PS_")
                or c.startswith("BAROCAP")
            )
        ],

        "TIRS": [
            c for c in merged_df.columns
            if c in [
                "DOWNWARD_LW_IRRADIANCE",
                "AIR_TEMP",
                "UPWARD_SW_IRRADIANCE",
                "UPWARD_LW_IRRADIANCE",
                "GROUND_TEMP",
            ]
        ],

        "RHS": [
            c for c in merged_df.columns
            if (
                c.startswith("HUMICAP")
                or c.startswith("THERMOCAP")
            )
            and not c.endswith("_PS")
        ],

        "RDS": [
            c for c in merged_df.columns
            if c.startswith("RDS_TOP") or c.startswith("RDS_LAT")
        ],

        # Yeni ve dogru ENG feature set:
        # Eski RSM/SUN/ROVER flagleri yerine mevcut cleaned_ENG.csv'deki ICU_Analog kolonlari kullaniliyor.
        "ENG": [
            c for c in merged_df.columns
            if c.startswith("ICU_Analog")
        ],
    }

    return feature_groups


base_feature_groups = build_feature_groups(merged)

print("\nENG features used:")
if base_feature_groups["ENG"]:
    for c in base_feature_groups["ENG"]:
        print(" -", c)
else:
    print("No ENG features found.")


# =====================================================
# 6) TRAIN ONE TARGET
# =====================================================
def train_one_target(target: str):

    print("\n" + "=" * 70)
    print(f"TRAINING TARGET: {target}")
    print("=" * 70)

    feature_groups = {k: list(v) for k, v in base_feature_groups.items()}

    # Hedef sensor grubunu inputtan tamamen cikar.
    # Ornek: ATS tahmininde ATS yok, PS tahmininde PS yok.
    feature_groups[GROUP_TO_TRAIN] = []

    all_features = sum(feature_groups.values(), [])
    all_features = [c for c in all_features if c in merged.columns]

    # Eski hatali ENG kolonlari kesinlikle inputta olmamali
    bad_hits = [c for c in BAD_OLD_ENG_FEATURES if c in all_features]
    if bad_hits:
        raise RuntimeError(f"Old invalid ENG features still found: {bad_hits}")

    print(f"\nNumber of input features: {len(all_features)}")

    print("\nFirst 40 input features:")
    for f in all_features[:40]:
        print(" -", f)

    X_raw = merged[all_features].copy()

    y_raw = pd.to_numeric(merged[target], errors="coerce")

    # Target NaN ise trainingden cikar
    valid_y = y_raw.notna()
    X_raw = X_raw.loc[valid_y].reset_index(drop=True)
    y = y_raw.loc[valid_y].astype(float).reset_index(drop=True)

    print("\nTarget stats:")
    print("rows:", len(y))
    print("min :", y.min())
    print("max :", y.max())
    print("mean:", y.mean())
    print("std :", y.std())

    if len(y) < 100:
        print(f"[SKIP] Not enough valid rows for {target}.")
        return None

    # =============================
    # SPLIT
    # =============================
    if SPLIT_MODE == "time":
        split_idx = int(len(X_raw) * 0.8)

        X_train_raw = X_raw.iloc[:split_idx].copy()
        X_test_raw = X_raw.iloc[split_idx:].copy()

        y_train = y.iloc[:split_idx].copy()
        y_test = y.iloc[split_idx:].copy()

    else:
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw,
            y,
            test_size=0.2,
            random_state=SEED
        )

    print("\nSplit:")
    print("train rows:", len(X_train_raw))
    print("test rows :", len(X_test_raw))

    # =============================
    # PREPROCESSING
    # =============================
    cat_cols = [
        c for c in X_train_raw.columns
        if X_train_raw[c].dtype == "object"
    ]

    num_cols = [
        c for c in X_train_raw.columns
        if c not in cat_cols
    ]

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
        X_train_raw.loc[:, cat_cols] = X_train_raw[cat_cols].fillna("<<MISSING>>")
        X_test_raw.loc[:, cat_cols] = X_test_raw[cat_cols].fillna("<<MISSING>>")

        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
        encoder.fit(X_train_raw[cat_cols])

    def prep_categorical(df: pd.DataFrame) -> np.ndarray:
        if not cat_cols:
            return np.zeros((len(df), 0), dtype=np.float32)

        dfc = df[cat_cols].fillna("<<MISSING>>")
        return encoder.transform(dfc).astype(np.float32)

    def transform(df: pd.DataFrame) -> np.ndarray:
        return np.hstack([
            prep_numeric(df),
            prep_categorical(df)
        ])

    X_train_proc = transform(X_train_raw)
    X_test_proc = transform(X_test_raw)

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_proc)
    X_test = scaler.transform(X_test_proc)

    # =============================
    # MODEL
    # =============================
    model = Sequential([
        Dense(256, activation="relu", input_shape=(X_train.shape[1],)),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(1),
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    early_stop = EarlyStopping(
        patience=10,
        restore_best_weights=True,
        monitor="val_loss"
    )

    model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )

    # =============================
    # EVALUATION
    # =============================
    loss, mae = model.evaluate(X_test, y_test, verbose=0)

    y_pred = model.predict(X_test, verbose=0).reshape(-1)

    rmse_val = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2_val = r2_score(y_test, y_pred)

    print(f"\n{GROUP_TO_TRAIN} TARGET RESULTS: {target}")
    print("MAE :", float(mae))
    print("RMSE:", rmse_val)
    print("R²  :", float(r2_val))

    # =============================
    # SAVE
    # =============================
    name = target.lower()

    keras_model_path = os.path.join(SAVE_DIR, f"{name}_model.keras")
    savedmodel_dir = os.path.join(SAVE_DIR, f"{name}_savedmodel")
    scaler_path = os.path.join(SAVE_DIR, f"{name}_scaler.pkl")
    encoder_path = os.path.join(SAVE_DIR, f"{name}_encoder.pkl")
    feature_order_path = os.path.join(SAVE_DIR, f"{name}_feature_order.json")

    model.save(keras_model_path)
    print(f"\nSaved Keras model: {keras_model_path}")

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
            {
                "numeric_cols": num_cols,
                "categorical_cols": cat_cols,
                "group": GROUP_TO_TRAIN,
                "target": target,
                "eng_feature_mode": "ICU_Analog_only",
                "split_mode": SPLIT_MODE,
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved scaler: {scaler_path}")

    if encoder is not None:
        print(f"Saved encoder: {encoder_path}")

    print(f"Saved feature order: {feature_order_path}")

    return {
        "group": GROUP_TO_TRAIN,
        "target": target,
        "mae": float(mae),
        "rmse": rmse_val,
        "r2": float(r2_val),
        "n_rows": int(len(y)),
        "n_features": int(len(all_features)),
    }


# =====================================================
# 7) TRAIN LOOP
# =====================================================
results = []

for target in TARGETS:
    result = train_one_target(target)
    if result is not None:
        results.append(result)

if results:
    results_df = pd.DataFrame(results)
    results_path = os.path.join(SAVE_DIR, f"{GROUP_TO_TRAIN.lower()}_training_summary.csv")
    results_df.to_csv(results_path, index=False)

    print("\nTraining summary:")
    print(results_df)
    print(f"\nSaved summary: {results_path}")

print(f"\nAll {GROUP_TO_TRAIN} trainings completed.")
print(f"Models saved under: {SAVE_DIR}")