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
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# İLERLEMEYİ GÖREBİLMEK İÇİN INFO MODU AÇIK BIRAKILDI
optuna.logging.set_verbosity(optuna.logging.INFO)

# =====================================================
# CONFIG
# =====================================================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = r"C:\mars2020_meda\neuralnetwork\cleaned"

# Optimize edilmiş modelleri farklı bir klasöre kaydediyoruz
MODEL_ROOT = r"C:\mars2020_meda\neuralnetwork\saved_models_optimized"

# Burayi sirayla degistir:
# "ATS", "PS", "TIRS", "RHS", "RDS"
GROUP_TO_TRAIN = "TIRS"

USE_MANUAL_TARGETS = False

MANUAL_TARGETS = []

SPLIT_MODE = "random"   # "random" veya "time"
EPOCHS = 100            # Nihai eğitim için epoch
OPTUNA_TRIALS = 30      # Her sensör için Optuna'nın deneme sayısı


# =====================================================
# TARGET DEFINITIONS
# =====================================================
TARGETS_BY_GROUP = {
    "ATS": ["ATS_LOCAL_TEMP1", "ATS_LOCAL_TEMP2", "ATS_LOCAL_TEMP3", "ATS_LOCAL_TEMP4", "ATS_LOCAL_TEMP5"],
    "PS": ["BAROCAP1_PRESSURE", "BAROCAP2_PRESSURE", "BAROCAP3_PRESSURE"],
    "TIRS": ["AIR_TEMP", "GROUND_TEMP", "DOWNWARD_LW_IRRADIANCE", "UPWARD_LW_IRRADIANCE", "UPWARD_SW_IRRADIANCE"],
    "RHS": ["HUMICAP_A_HUMIDITY", "HUMICAP_B_HUMIDITY", "HUMICAP_TEMP", "THERMOCAP1_TEMP", "THERMOCAP2_TEMP"],
    "RDS": ["RDS_TOP_1", "RDS_TOP_2", "RDS_TOP_3", "RDS_TOP_4", "RDS_TOP_5", "RDS_TOP_6", "RDS_TOP_7", "RDS_TOP_8",
            "RDS_LAT_1", "RDS_LAT_2", "RDS_LAT_3", "RDS_LAT_4", "RDS_LAT_5", "RDS_LAT_6", "RDS_LAT_7", "RDS_LAT_8"],
}

SAVE_FOLDERS = {
    "ATS": "atssavedmodels",
    "PS": "pssavedmodels",
    "TIRS": "tirssavedmodels",
    "RHS": "rhssavedmodels",
    "RDS": "rdssavedmodels",
}

BAD_OLD_ENG_FEATURES = [
    "RSM_HEAD_OUTSIDE_TIRS_UPWARD_LOOKING_FOV", "WHEEL_OUTSIDE_TIRS_DOWNWARD_LOOKING_FOV",
    "SUN_OUTSIDE_TIRS_FOV", "ROVER_LOW_TILT", "TIRS_GROUND_FOOTPRINT_NOT_IN_SHADOW",
    "ROVER_HGA_OFF", "SKYCAM_OFF", "ROVER_STILL",
]

# =====================================================
# CONFIG CHECK & FOLDER CREATION
# =====================================================
if GROUP_TO_TRAIN not in TARGETS_BY_GROUP:
    raise ValueError(f"Unknown GROUP_TO_TRAIN: {GROUP_TO_TRAIN}")

SAVE_DIR = os.path.join(MODEL_ROOT, SAVE_FOLDERS[GROUP_TO_TRAIN])
os.makedirs(SAVE_DIR, exist_ok=True)

# =====================================================
# 1-5) DATA LOADING & PREP 
# =====================================================
sensor_files = {
    "ATS": "cleaned_ATS.csv", "ENG": "cleaned_ENG.csv", "RDS": "cleaned_RDS.csv",
    "RHS": "cleaned_RHS.csv", "TIRS": "cleaned_TIRS.csv", "PS":  "cleaned_PS.csv",
}

dfs = {k: pd.read_csv(os.path.join(DATA_DIR, v)) for k, v in sensor_files.items()}

common_lmst = set(dfs["ATS"]["LMST"])
for df in dfs.values():
    common_lmst &= set(df["LMST"])
for k in dfs:
    dfs[k] = dfs[k][dfs[k]["LMST"].isin(common_lmst)].reset_index(drop=True)

merged = dfs["ATS"].copy()
for k in ["ENG", "RDS", "RHS", "TIRS", "PS"]:
    merged = pd.merge(merged, dfs[k], on="LMST", how="inner", suffixes=("", f"_{k}"))

merged = merged.sort_values("LMST").reset_index(drop=True)
print("\nMerged data shape:", merged.shape)

if USE_MANUAL_TARGETS: TARGETS = MANUAL_TARGETS
else: TARGETS = TARGETS_BY_GROUP[GROUP_TO_TRAIN]
TARGETS = [t for t in TARGETS if t in merged.columns]

if not TARGETS: raise ValueError(f"No valid targets found for group {GROUP_TO_TRAIN}.")

print("\n=====================================================")
print(f"TRAINING GROUP: {GROUP_TO_TRAIN}")
print("=====================================================")
print("\nSelected targets:")
for t in TARGETS: print(" -", t)

def build_feature_groups(merged_df: pd.DataFrame):
    return {
        "ATS": [c for c in merged_df.columns if c.startswith("ATS_LOCAL_TEMP")],
        "PS": [c for c in merged_df.columns if ("PRESSURE" in c.upper() or c.startswith("PS_") or c.startswith("BAROCAP"))],
        "TIRS": [c for c in merged_df.columns if c in ["DOWNWARD_LW_IRRADIANCE", "AIR_TEMP", "UPWARD_SW_IRRADIANCE", "UPWARD_LW_IRRADIANCE", "GROUND_TEMP"]],
        "RHS": [c for c in merged_df.columns if (c.startswith("HUMICAP") or c.startswith("THERMOCAP")) and not c.endswith("_PS")],
        "RDS": [c for c in merged_df.columns if c.startswith("RDS_TOP") or c.startswith("RDS_LAT")],
        "ENG": [c for c in merged_df.columns if c.startswith("ICU_Analog")],
    }

base_feature_groups = build_feature_groups(merged)


# =====================================================
# 6) TRAIN ONE TARGET (AĞIR SIKLET OPTUNA)
# =====================================================
def train_one_target(target: str):
    print("\n" + "=" * 70)
    print(f"TRAINING TARGET: {target}")
    print("=" * 70)

    feature_groups = {k: list(v) for k, v in base_feature_groups.items()}
    feature_groups[GROUP_TO_TRAIN] = [] # Leakage engellemek için kendi grubunu çıkarma

    all_features = sum(feature_groups.values(), [])
    all_features = [c for c in all_features if c in merged.columns]

    bad_hits = [c for c in BAD_OLD_ENG_FEATURES if c in all_features]
    if bad_hits: raise RuntimeError(f"Old invalid ENG features still found: {bad_hits}")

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
    # SPLIT & PREPROCESSING
    # =============================
    if SPLIT_MODE == "time":
        split_idx = int(len(X_raw) * 0.8)
        X_train_raw, X_test_raw = X_raw.iloc[:split_idx].copy(), X_raw.iloc[split_idx:].copy()
        y_train, y_test = y.iloc[:split_idx].copy(), y.iloc[split_idx:].copy()
    else:
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=SEED)

    cat_cols = [c for c in X_train_raw.columns if X_train_raw[c].dtype == "object"]
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

    train_num = (X_train_raw[num_cols].apply(pd.to_numeric, errors="coerce") if num_cols else pd.DataFrame(index=X_train_raw.index))
    num_medians = train_num.median(numeric_only=True) if num_cols else None

    def prep_numeric(df: pd.DataFrame) -> np.ndarray:
        if not num_cols: return np.zeros((len(df), 0), dtype=np.float32)
        out = df[num_cols].apply(pd.to_numeric, errors="coerce")
        out = out.fillna(num_medians)
        return out.to_numpy(dtype=np.float32)

    encoder = None
    if cat_cols:
        X_train_raw.loc[:, cat_cols] = X_train_raw[cat_cols].fillna("<<MISSING>>")
        X_test_raw.loc[:, cat_cols] = X_test_raw[cat_cols].fillna("<<MISSING>>")
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        encoder.fit(X_train_raw[cat_cols])

    def prep_categorical(df: pd.DataFrame) -> np.ndarray:
        if not cat_cols: return np.zeros((len(df), 0), dtype=np.float32)
        dfc = df[cat_cols].fillna("<<MISSING>>")
        return encoder.transform(dfc).astype(np.float32)

    def transform(df: pd.DataFrame) -> np.ndarray:
        return np.hstack([prep_numeric(df), prep_categorical(df)])

    X_train_proc = transform(X_train_raw)
    X_test_proc = transform(X_test_raw)

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_proc)
    X_test = scaler.transform(X_test_proc)

    # =============================
    # AĞIR SIKLET OPTUNA ARAMASI
    # =============================
    print(f"\n🔍 {target} için Ağır Sıklet Optimizasyon Başlıyor...")
    
    def objective(trial):
        model = Sequential()
        
        # Orijinal başarılı modelinin genetiğine uygun 4 SABİT katman
        # Dropout (Unutma) tamamen kaldırıldı!
        u0 = trial.suggest_int('units_l0', 128, 512, step=32)
        model.add(Dense(u0, activation='relu'))
        
        u1 = trial.suggest_int('units_l1', 64, 256, step=16)
        model.add(Dense(u1, activation='relu'))
        
        u2 = trial.suggest_int('units_l2', 32, 128, step=16)
        model.add(Dense(u2, activation='relu'))
        
        u3 = trial.suggest_int('units_l3', 16, 64, step=8)
        model.add(Dense(u3, activation='relu'))
        
        model.add(Dense(1, activation='linear'))
        
        # Learning Rate'i biraz daha spesifik aratıyoruz
        lr = trial.suggest_float('learning_rate', 5e-4, 2e-3, log=True)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss='mse')
        
        # Batch size 32 ve 64 arasında (derin ağlar çok büyük batch_size sevmez)
        batch_size = trial.suggest_categorical('batch_size', [32, 64])
        
        # Optuna modellerinin potansiyeline ulaşması için epoch'u 50'ye çıkardık
        early_stop_opt = EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss')
        
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=50, 
            batch_size=batch_size,
            callbacks=[early_stop_opt],
            verbose=0 # Sadece fit'in ilerleme çubukları kapalı, loglar açık
        )
        return min(history.history['val_loss'])

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=OPTUNA_TRIALS)

    print(f"✅ Optimizasyon Tamamlandı. En İyi MSE: {study.best_value:.5f}")
    best_params = study.best_params
    print("🏆 En İyi Parametreler:", best_params)

    # ========================================================
    # YENİ EKLENEN KISIM: TÜM OPTUNA DENEMELERİNİ CSV'YE KAYDET
    # ========================================================
    trials_df = study.trials_dataframe()
    name = target.lower()
    trials_csv_path = os.path.join(SAVE_DIR, f"{name}_optuna_all_trials.csv")
    trials_df.to_csv(trials_csv_path, index=False)
    print(f"📊 Tüm Optuna deneme raporu kaydedildi: {trials_csv_path}")

    # =============================
    # NİHAİ MODELİN OLUŞTURULMASI 
    # =============================
    print(f"\n🚀 Bulunan en iyi parametreler ile nihai model eğitiliyor...")
    final_model = Sequential()
    
    # 4 katmanı tam olarak Optuna'nın bulduğu nöronlarla ekliyoruz
    final_model.add(Dense(best_params['units_l0'], activation='relu'))
    final_model.add(Dense(best_params['units_l1'], activation='relu'))
    final_model.add(Dense(best_params['units_l2'], activation='relu'))
    final_model.add(Dense(best_params['units_l3'], activation='relu'))
    
    final_model.add(Dense(1, activation='linear'))
    
    final_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=best_params['learning_rate']),
        loss='mse',
        metrics=['mae']
    )

    # Nihai eğitim için EarlyStopping
    early_stop_final = EarlyStopping(
        patience=15, 
        restore_best_weights=True,
        monitor="val_loss"
    )

    final_model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=best_params['batch_size'],
        callbacks=[early_stop_final],
        verbose=1
    )

    # =============================
    # EVALUATION
    # =============================
    loss, mae = final_model.evaluate(X_test, y_test, verbose=0)
    y_pred = final_model.predict(X_test, verbose=0).reshape(-1)

    rmse_val = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2_val = r2_score(y_test, y_pred)

    print(f"\n✨ {GROUP_TO_TRAIN} TARGET RESULTS: {target}")
    print("MAE :", float(mae))
    print("RMSE:", rmse_val)
    print("R²  :", float(r2_val))

    # =============================
    # SAVE
    # =============================
    keras_model_path = os.path.join(SAVE_DIR, f"{name}_model.keras")
    savedmodel_dir = os.path.join(SAVE_DIR, f"{name}_savedmodel")
    scaler_path = os.path.join(SAVE_DIR, f"{name}_scaler.pkl")
    encoder_path = os.path.join(SAVE_DIR, f"{name}_encoder.pkl")
    feature_order_path = os.path.join(SAVE_DIR, f"{name}_feature_order.json")

    final_model.save(keras_model_path)
    print(f"\nSaved Keras model: {keras_model_path}")

    try:
        final_model.export(savedmodel_dir)
    except Exception:
        tf.saved_model.save(final_model, savedmodel_dir)
        
    joblib.dump(scaler, scaler_path)
    if encoder is not None: joblib.dump(encoder, encoder_path)

    with open(feature_order_path, "w", encoding="utf-8") as f:
        json.dump({
            "numeric_cols": num_cols,
            "categorical_cols": cat_cols,
            "group": GROUP_TO_TRAIN,
            "target": target,
            "eng_feature_mode": "ICU_Analog_only",
            "split_mode": SPLIT_MODE,
            "optuna_best_params": best_params
        }, f, ensure_ascii=False, indent=2)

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