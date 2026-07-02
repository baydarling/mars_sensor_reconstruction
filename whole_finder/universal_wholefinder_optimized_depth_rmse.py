import os
import json
import joblib
import numpy as np
import pandas as pd
import optuna

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.metrics import mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

# =====================================================
# OPTUNA LOGGING
# =====================================================
optuna.logging.set_verbosity(optuna.logging.INFO)


# =====================================================
# CONFIG
# =====================================================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = r"C:\mars2020_meda\neuralnetwork\cleaned"

# Optimized models are saved separately so old/fixed models are not overwritten.
MODEL_ROOT = r"C:\mars2020_meda\neuralnetwork\saved_models_optimized_depth_rmse"

# Change this sequentially:
# "ATS", "PS", "TIRS", "RHS", "RDS"
GROUP_TO_TRAIN = "RHS   "

USE_MANUAL_TARGETS = False
MANUAL_TARGETS = []

SPLIT_MODE = "random"   # "random" or "time"
EPOCHS = 100            # Final model training epochs
OPTUNA_TRIALS = 50      # Recommended because n_layers is also optimized now

# Hidden-layer depth search space
MIN_LAYERS = 2
MAX_LAYERS = 4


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
# CONFIG CHECK & FOLDER CREATION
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
    return {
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

        # Correct ENG feature set based on current cleaned_ENG.csv
        "ENG": [
            c for c in merged_df.columns
            if c.startswith("ICU_Analog")
        ],
    }


base_feature_groups = build_feature_groups(merged)

print("\nENG features used:")
for c in base_feature_groups["ENG"]:
    print(" -", c)


# =====================================================
# HELPER FUNCTIONS FOR VARIABLE-DEPTH MODEL BUILDING
# =====================================================
def suggest_units_for_layer(trial: optuna.trial.Trial, layer_idx: int) -> int:
    """
    Layer-width search space.
    The first layers are allowed to be wider, later layers are narrower.
    """
    if layer_idx == 0:
        return trial.suggest_int("units_l0", 128, 512, step=32)
    if layer_idx == 1:
        return trial.suggest_int("units_l1", 64, 256, step=16)
    if layer_idx == 2:
        return trial.suggest_int("units_l2", 32, 128, step=16)
    if layer_idx == 3:
        return trial.suggest_int("units_l3", 16, 64, step=8)

    raise ValueError(f"Unsupported layer index: {layer_idx}")


def build_dense_model(
    input_dim: int,
    n_layers: int,
    units: list,
    learning_rate: float,
    include_metrics: bool = True,
) -> Sequential:
    """
    Builds a feedforward MLP with variable number of hidden layers.
    """
    model = Sequential()

    for i, u in enumerate(units):
        if i == 0:
            model.add(Dense(u, activation="relu", input_shape=(input_dim,)))
        else:
            model.add(Dense(u, activation="relu"))

    model.add(Dense(1, activation="linear"))

    metrics = [
        "mae",
        tf.keras.metrics.RootMeanSquaredError(name="rmse")
    ] if include_metrics else None

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=metrics,
    )

    return model


# =====================================================
# 6) TRAIN ONE TARGET WITH OPTUNA
# =====================================================
def train_one_target(target: str):
    print("\n" + "=" * 70)
    print(f"TRAINING TARGET: {target}")
    print("=" * 70)

    feature_groups = {k: list(v) for k, v in base_feature_groups.items()}

    # Leakage prevention: remove the target sensor group from inputs.
    feature_groups[GROUP_TO_TRAIN] = []

    all_features = sum(feature_groups.values(), [])
    all_features = [c for c in all_features if c in merged.columns]

    bad_hits = [c for c in BAD_OLD_ENG_FEATURES if c in all_features]
    if bad_hits:
        raise RuntimeError(f"Old invalid ENG features still found: {bad_hits}")

    print(f"Number of input features: {len(all_features)}")

    X_raw = merged[all_features].copy()
    y_raw = pd.to_numeric(merged[target], errors="coerce")

    valid_y = y_raw.notna()
    X_raw = X_raw.loc[valid_y].reset_index(drop=True)
    y = y_raw.loc[valid_y].astype(float).reset_index(drop=True)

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
    # OPTUNA OPTIMIZATION
    # =============================
    print(f"\nOptuna optimization starts for target: {target}")
    print("Objective: minimize validation RMSE")
    print("Optimized hyperparameters: n_layers, units per layer, learning_rate, batch_size")

    def objective(trial):
        tf.keras.backend.clear_session()

        # -------------------------------------------------
        # The number of hidden layers is now optimized.
        # Optuna chooses 2, 3, or 4 hidden layers.
        # -------------------------------------------------
        n_layers = trial.suggest_int("n_layers", MIN_LAYERS, MAX_LAYERS)

        units = []
        for i in range(n_layers):
            units.append(suggest_units_for_layer(trial, i))

        learning_rate = trial.suggest_float(
            "learning_rate",
            5e-4,
            2e-3,
            log=True
        )

        batch_size = trial.suggest_categorical(
            "batch_size",
            [32, 64]
        )

        model = build_dense_model(
            input_dim=X_train.shape[1],
            n_layers=n_layers,
            units=units,
            learning_rate=learning_rate,
            include_metrics=True,
        )

        early_stop_opt = EarlyStopping(
            patience=10,
            restore_best_weights=True,
            monitor="val_rmse",
            mode="min"
        )

        history = model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=50,
            batch_size=batch_size,
            callbacks=[early_stop_opt],
            verbose=0
        )

        # Optuna minimizes validation RMSE.
        best_val_rmse = float(min(history.history["val_rmse"]))

        return best_val_rmse

    # Seeded TPE sampler for reproducibility.
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name=f"{GROUP_TO_TRAIN}_{target}_depth_rmse"
    )

    study.optimize(objective, n_trials=OPTUNA_TRIALS)

    print(f"\nOptimization completed for {target}.")
    print(f"Best validation RMSE: {study.best_value:.6f}")

    best_params = study.best_params
    print("Best parameters:", best_params)

    # Save all Optuna trials.
    name = target.lower()
    trials_df = study.trials_dataframe()
    trials_csv_path = os.path.join(SAVE_DIR, f"{name}_optuna_all_trials.csv")
    trials_df.to_csv(trials_csv_path, index=False)
    print(f"All Optuna trials saved: {trials_csv_path}")

    # =============================
    # FINAL MODEL TRAINING
    # =============================
    print("\nTraining final model with best Optuna parameters...")

    best_n_layers = int(best_params["n_layers"])
    best_units = []

    for i in range(best_n_layers):
        best_units.append(int(best_params[f"units_l{i}"]))

    final_model = build_dense_model(
        input_dim=X_train.shape[1],
        n_layers=best_n_layers,
        units=best_units,
        learning_rate=float(best_params["learning_rate"]),
        include_metrics=True,
    )

    early_stop_final = EarlyStopping(
        patience=15,
        restore_best_weights=True,
        monitor="val_rmse",
        mode="min"
    )

    final_history = final_model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=best_params["batch_size"],
        callbacks=[early_stop_final],
        verbose=1
    )

    # =============================
    # EVALUATION
    # =============================
    eval_results = final_model.evaluate(
        X_test,
        y_test,
        verbose=0,
        return_dict=True
    )

    loss = float(eval_results["loss"])
    mae = float(eval_results["mae"])

    y_pred = final_model.predict(X_test, verbose=0).reshape(-1)

    rmse_val = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2_val = float(r2_score(y_test, y_pred))

    print(f"\n{GROUP_TO_TRAIN} TARGET RESULTS: {target}")
    print("Selected hidden layers:", best_n_layers)
    print("Selected units:", best_units)
    print("Test MSE :", loss)
    print("Test MAE :", mae)
    print("Test RMSE:", rmse_val)
    print("Test R²  :", r2_val)

    # =============================
    # SAVE MODEL AND ARTIFACTS
    # =============================
    keras_model_path = os.path.join(SAVE_DIR, f"{name}_model.keras")
    savedmodel_dir = os.path.join(SAVE_DIR, f"{name}_savedmodel")
    scaler_path = os.path.join(SAVE_DIR, f"{name}_scaler.pkl")
    encoder_path = os.path.join(SAVE_DIR, f"{name}_encoder.pkl")
    feature_order_path = os.path.join(SAVE_DIR, f"{name}_feature_order.json")
    training_history_path = os.path.join(SAVE_DIR, f"{name}_final_training_history.csv")

    final_model.save(keras_model_path)
    print(f"\nSaved Keras model: {keras_model_path}")

    try:
        final_model.export(savedmodel_dir)
        print(f"Saved SavedModel: {savedmodel_dir}")
    except Exception:
        tf.saved_model.save(final_model, savedmodel_dir)
        print(f"Saved SavedModel fallback: {savedmodel_dir}")

    joblib.dump(scaler, scaler_path)
    print(f"Saved scaler: {scaler_path}")

    if encoder is not None:
        joblib.dump(encoder, encoder_path)
        print(f"Saved encoder: {encoder_path}")

    # Save final training history for later plotting/inspection.
    pd.DataFrame(final_history.history).to_csv(training_history_path, index=False)
    print(f"Saved final training history: {training_history_path}")

    with open(feature_order_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "numeric_cols": num_cols,
                "categorical_cols": cat_cols,
                "group": GROUP_TO_TRAIN,
                "target": target,
                "eng_feature_mode": "ICU_Analog_only",
                "split_mode": SPLIT_MODE,
                "optuna_sampler": "TPESampler",
                "optuna_objective": "validation_rmse",
                "optuna_trials": OPTUNA_TRIALS,
                "optimized_hyperparameters": [
                    "n_layers",
                    "units_l0",
                    "units_l1",
                    "units_l2",
                    "units_l3",
                    "learning_rate",
                    "batch_size",
                ],
                "optuna_best_value_val_rmse": float(study.best_value),
                "optuna_best_params": best_params,
                "selected_n_layers": best_n_layers,
                "selected_units": best_units,
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved feature order and metadata: {feature_order_path}")

    return {
        "group": GROUP_TO_TRAIN,
        "target": target,
        "selected_n_layers": best_n_layers,
        "selected_units": str(best_units),
        "best_val_rmse": float(study.best_value),
        "test_mse": loss,
        "mae": mae,
        "rmse": rmse_val,
        "r2": r2_val,
        "n_rows": int(len(y)),
        "n_features": int(len(all_features)),
        "learning_rate": float(best_params["learning_rate"]),
        "batch_size": int(best_params["batch_size"]),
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
