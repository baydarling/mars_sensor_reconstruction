import os
import json
import joblib
import numpy as np
import pandas as pd
import random

from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================================
# 1) AYARLAR VE DOSYA YOLLARI (CONFIG)
# =====================================================
DATA_DIR = r"C:\mars2020_meda\neuralnetwork\cleaned"

# FİNAL SEÇİLMİŞ MODELLERİN KLASÖRÜ
MODEL_ROOT = r"C:\mars2020_meda\neuralnetwork\savedmodels_final"

OUT_FILE = r"C:\mars2020_meda\neuralnetwork\unified_fault_switch_log_final.csv"

# Çalıştırmak istediğin grupları buradan seçebilirsin
ACTIVE_GROUPS = ["ATS", "PS", "TIRS", "RDS", "RHS"] 

# =====================================================
# 2) ZAMAN ARALIĞI SEÇİMİ (TIME RANGE SELECTION)
# =====================================================
# İncelemek istediğin başlangıç ve bitiş LMST değerlerini buraya gir.
LMST_START = "00001M00:00:00"
LMST_END   = "00003M23:59:59"

# =====================================================
# 3) HEDEF SENSÖRLER (TARGETS)
# =====================================================
TARGETS_BY_GROUP = {
    "ATS": ["ATS_LOCAL_TEMP1", "ATS_LOCAL_TEMP2", "ATS_LOCAL_TEMP3", "ATS_LOCAL_TEMP4", "ATS_LOCAL_TEMP5"],
    "PS":  ["BAROCAP1_PRESSURE", "BAROCAP2_PRESSURE", "BAROCAP3_PRESSURE"],
    "TIRS":["AIR_TEMP", "GROUND_TEMP", "DOWNWARD_LW_IRRADIANCE", "UPWARD_LW_IRRADIANCE", "UPWARD_SW_IRRADIANCE"],
    "RHS": ["HUMICAP_A_HUMIDITY", "HUMICAP_B_HUMIDITY", "HUMICAP_TEMP", "THERMOCAP1_TEMP", "THERMOCAP2_TEMP"],
    "RDS": ["RDS_TOP_1", "RDS_TOP_2", "RDS_TOP_3", "RDS_TOP_4", "RDS_TOP_5", "RDS_TOP_6", "RDS_TOP_7", "RDS_TOP_8",
            "RDS_LAT_1", "RDS_LAT_2", "RDS_LAT_3", "RDS_LAT_4", "RDS_LAT_5", "RDS_LAT_6", "RDS_LAT_7", "RDS_LAT_8"]
}

SAVE_FOLDERS = {
    "ATS": "ats_savedmodels_final",
    "PS": "ps_savedmodels_final",
    "TIRS": "tirs_savedmodels_final",
    "RHS": "rhs_savedmodels_final",
    "RDS": "rds_savedmodels_final",
}

ALL_TARGETS = []
for g in ACTIVE_GROUPS:
    ALL_TARGETS.extend(TARGETS_BY_GROUP[g])

# =====================================================
# 4) HATA KURALLARI (FAULT RULES)
# =====================================================
ENABLE_FAULT_INJECTION = True
STUCK_WINDOW = 6

FAULT_RULES = {
    # ATS (Hava Sıcaklığı) - Gece ~180K (-90°C), Gündüz ~275K (+2°C).
    "ATS_LOCAL_TEMP1": {"min": 170.0, "max": 285.0, "jump": 15.0, "stuck_std": 0.05},
    "ATS_LOCAL_TEMP2": {"min": 170.0, "max": 285.0, "jump": 15.0, "stuck_std": 0.05},
    "ATS_LOCAL_TEMP3": {"min": 170.0, "max": 285.0, "jump": 15.0, "stuck_std": 0.05},
    "ATS_LOCAL_TEMP4": {"min": 170.0, "max": 285.0, "jump": 15.0, "stuck_std": 0.05},
    "ATS_LOCAL_TEMP5": {"min": 170.0, "max": 285.0, "jump": 15.0, "stuck_std": 0.05},
    
    # PS (Basınç) - Mars atmosferi Dünya'nın %1'i kadardır (yaklaşık 600 - 900 Pascal).
    "BAROCAP1_PRESSURE": {"min": 500.0, "max": 1000.0, "jump": 20.0, "stuck_std": 0.01},
    "BAROCAP2_PRESSURE": {"min": 500.0, "max": 1000.0, "jump": 20.0, "stuck_std": 0.01},
    "BAROCAP3_PRESSURE": {"min": -5.0,  "max": 5.0,    "jump": 0.5,  "stuck_std": -1.0}, # Stuck kapali
    
    # TIRS (Radyasyon ve Yüzey Sıcaklığı)
    "AIR_TEMP":               {"min": 150.0, "max": 330.0, "jump": 10.0, "stuck_std": 0.02},
    "GROUND_TEMP":            {"min": 160.0, "max": 300.0, "jump": 25.0, "stuck_std": 0.05},
    "DOWNWARD_LW_IRRADIANCE": {"min": -10.0, "max": 1000.0,"jump": 100.0,"stuck_std": 0.001},
    "UPWARD_LW_IRRADIANCE":   {"min": -10.0, "max": 1000.0,"jump": 100.0,"stuck_std": 0.001},
    "UPWARD_SW_IRRADIANCE":   {"min": -10.0, "max": 2000.0,"jump": 200.0,"stuck_std": 0.001},
    
    # RHS (Nem ve İç Sıcaklıklar) - Mars çok kurudur, nem sabit kalabilir (STUCK kapalı veya çok düşük tutulmalı).
    "HUMICAP_A_HUMIDITY": {"min": 0.0, "max": 100.0, "jump": 10.0, "stuck_std": -1.0}, # STUCK kapalı
    "HUMICAP_B_HUMIDITY": {"min": 0.0, "max": 100.0, "jump": 10.0, "stuck_std": -1.0}, # STUCK kapalı
    "HUMICAP_TEMP":       {"min": 170.0, "max": 330.0, "jump": 10.0, "stuck_std": 0.001},
    "THERMOCAP1_TEMP":    {"min": 170.0, "max": 330.0, "jump": 10.0, "stuck_std": 0.001},
    "THERMOCAP2_TEMP":    {"min": 170.0, "max": 330.0, "jump": 10.0, "stuck_std": 0.001},
}

def build_rds_fault_rules(s):
    s = s.dropna()
    if len(s) < 10: return {"min": -1e9, "max": 1e9, "jump": 1e9, "stuck_std": -1.0}
    q001, q999 = s.quantile(0.001), s.quantile(0.999)
    span = q999 - q001
    eps = max(abs(s.mean()) * 1e-9, 1e-12)
    min_val = q001 - eps if span <= eps else q001 - 0.2 * span
    max_val = q999 + eps if span <= eps else q999 + 0.2 * span
    diffs = s.diff().abs().dropna()
    jump = max(diffs.quantile(0.99) * 3.0, diffs.median() * 10.0, eps) if len(diffs) > 10 else max(span * 0.5, eps)
    return {"min": float(min_val), "max": float(max_val), "jump": float(jump), "stuck_std": -1.0}

# =====================================================
# 5) TÜM VERİLERİ YÜKLEME VE BİRLEŞTİRME
# =====================================================
print("Tüm sensör verileri yükleniyor ve birleştiriliyor...")
sensor_files = {
    "ATS": "cleaned_ATS.csv", "ENG": "cleaned_ENG.csv", "RDS": "cleaned_RDS.csv",
    "RHS": "cleaned_RHS.csv", "TIRS": "cleaned_TIRS.csv", "PS":  "cleaned_PS.csv"
}

dfs = {k: pd.read_csv(os.path.join(DATA_DIR, v)) for k, v in sensor_files.items()}

# Ortak LMST'leri bul ve filtrele
common_lmst = set(dfs["ATS"]["LMST"])
for df in dfs.values(): common_lmst &= set(df["LMST"])
for k in dfs: dfs[k] = dfs[k][dfs[k]["LMST"].isin(common_lmst)].reset_index(drop=True)

# Master Dataframe oluştur
merged = dfs["ATS"].copy()
for k in ["ENG", "RDS", "RHS", "TIRS", "PS"]:
    merged = pd.merge(merged, dfs[k], on="LMST", how="inner", suffixes=("", f"_{k}"))

merged = merged.sort_values("LMST").reset_index(drop=True)

# RDS Kurallarını Dinamik Oluştur
if "RDS" in ACTIVE_GROUPS:
    for t in TARGETS_BY_GROUP["RDS"]:
        FAULT_RULES[t] = build_rds_fault_rules(pd.to_numeric(merged[t], errors="coerce"))

# =====================================================
# 6) ZAMAN ARALIĞINA GÖRE FİLTRELEME (SUBSET)
# =====================================================
subset = merged[(merged["LMST"] >= LMST_START) & (merged["LMST"] <= LMST_END)].copy()
subset = subset.sort_values("LMST").reset_index(drop=True)

if len(subset) == 0:
    raise ValueError(f"Belirtilen zaman aralığında ({LMST_START} - {LMST_END}) veri bulunamadı!")

print(f"\nSeçilen Zaman Aralığı: {LMST_START} ile {LMST_END} arası")
print(f"Toplam Satır Sayısı: {len(subset)}\n")

# Orijinal (True) ölçümleri kenara ayır
for t in ALL_TARGETS:
    subset[f"{t}_meas_true"] = subset[t]

# =====================================================
# 7) MANUEL HATA ENJEKSİYONU (OPSİYONEL)
# =====================================================
if ENABLE_FAULT_INJECTION:
    print("Yapay hatalar (Fault Injection) uygulanıyor...")
    for target in ALL_TARGETS:
        meas_col = f"{target}_meas_true"
        rules = FAULT_RULES[target]
        span = max(abs(rules["max"] - rules["min"]), 1e-9)
        range_faults = [rules["min"] - 2*span, rules["max"] + 2*span]
        
        # Basit rastgele hata enjeksiyonu (% ihtimalle)
        for idx in range(len(subset)):
            rand_val = random.random()
            if rand_val < 0.01: # %1 ihtimalle NaN yap
                subset.loc[idx, meas_col] = np.nan
            elif rand_val < 0.02: # %1 ihtimalle Range hatası yap
                subset.loc[idx, meas_col] = random.choice(range_faults)

# =====================================================
# 8) MODEL YÜKLEME VE TOPLU TAHMİN (BULK PREDICTION)
# =====================================================
print("Final seçilmiş modeller yükleniyor ve toplu tahminler yapılıyor...")
bundles = {}
predictions = {}

def preprocess_bulk(df: pd.DataFrame, bundle) -> np.ndarray:
    order, scaler, encoder = bundle["order"], bundle["scaler"], bundle["encoder"]
    num_cols, cat_cols = order["numeric_cols"], order["categorical_cols"]
    
    X_num = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) if num_cols else np.zeros((len(df), 0), dtype=np.float32)
    X_cat = encoder.transform(df[cat_cols].fillna("<<MISSING>>")).astype(np.float32) if cat_cols else np.zeros((len(df), 0), dtype=np.float32)
    
    return scaler.transform(np.hstack([X_num, X_cat]))

for group in ACTIVE_GROUPS:
    group_dir = os.path.join(MODEL_ROOT, SAVE_FOLDERS[group])
    for target in TARGETS_BY_GROUP[group]:
        name = target.lower()
        model_path = os.path.join(group_dir, f"{name}_model.keras")
        
        if not os.path.exists(model_path):
            print(f"[UYARI] {target} modeli bulunamadı, atlanıyor. (Yol: {model_path})")
            continue
            
        bundles[target] = {
            "model": load_model(model_path),
            "scaler": joblib.load(os.path.join(group_dir, f"{name}_scaler.pkl")),
            "encoder": joblib.load(os.path.join(group_dir, f"{name}_encoder.pkl")) if os.path.exists(os.path.join(group_dir, f"{name}_encoder.pkl")) else None,
            "order": json.load(open(os.path.join(group_dir, f"{name}_feature_order.json"), "r", encoding="utf-8"))
        }
        
        # Tüm satırlar için tek seferde HIZLI tahmin
        X_bulk = preprocess_bulk(subset, bundles[target])
        predictions[target] = bundles[target]["model"].predict(X_bulk, batch_size=256, verbose=0).reshape(-1)

loaded_targets = list(bundles.keys())

expected_targets = []
for g in ACTIVE_GROUPS:
    expected_targets.extend(TARGETS_BY_GROUP[g])

missing_loaded = [t for t in expected_targets if t not in loaded_targets]

if missing_loaded:
    print("\n[UYARI] Bazı final modeller yüklenemedi:")
    for t in missing_loaded:
        print(" -", t)
    print("Bu targetlar output log dosyasına eklenmeyecek. Klasör/file isimlerini kontrol et.")

print(f"\nYüklenen final model sayısı: {len(loaded_targets)} / {len(expected_targets)}")

# =====================================================
# 9) HATA TESPİTİ (FAULT DETECTION) VE KARAR (SWITCH)
# =====================================================
class FaultDetector:
    def __init__(self, rules):
        self.rules = rules
        self.history = []

    def detect(self, x):
        if pd.isna(x): return True, "NAN"
        try: x = float(x)
        except: return True, "PARSE"
        
        if x < self.rules["min"] or x > self.rules["max"]: return True, "RANGE"
        
        if self.history and pd.notna(self.history[-1]) and abs(x - float(self.history[-1])) > self.rules["jump"]:
            return True, "JUMP"
            
        if self.rules["stuck_std"] > 0:
            recent = [v for v in self.history[-(STUCK_WINDOW-1):] if pd.notna(v)]
            if len(recent) == STUCK_WINDOW - 1 and np.std(recent + [x]) < self.rules["stuck_std"]:
                return True, "STUCK"
                
        return False, "OK"
        
    def update(self, x): self.history.append(x)

print("\nHata tespiti yapılıyor ve nihai kararlar veriliyor...")
detectors = {t: FaultDetector(FAULT_RULES[t]) for t in loaded_targets}
out_df = subset[["LMST"]].copy()

for t in loaded_targets:
    meas_col = f"{t}_meas_true"
    
    meas_list = subset[meas_col].values
    pred_list = predictions[t]
    
    final_list, source_list, reason_list = [], [], []
    
    for i in range(len(subset)):
        meas = meas_list[i]
        pred = pred_list[i]
        
        is_fault, reason = detectors[t].detect(meas)
        detectors[t].update(meas)
        
        final_list.append(pred if is_fault else float(meas))
        source_list.append("PRED" if is_fault else "MEAS")
        reason_list.append(reason)
        
    out_df[f"{t}_meas"] = meas_list
    out_df[f"{t}_pred"] = pred_list
    out_df[f"{t}_final"] = final_list
    out_df[f"{t}_source"] = source_list
    out_df[f"{t}_fault_reason"] = reason_list

# =====================================================
# 10) SONUÇLARI KAYDET VE RAPORLA
# =====================================================
out_df.to_csv(OUT_FILE, index=False)
print(f"\n✅ Tüm işlemler tamamlandı! Birleşik dosya kaydedildi: {OUT_FILE}\n")

print("="*50)
print("SENSÖR BAŞARIM METRİKLERİ (Sadece Hata Olmayan Durumlar)")
print("="*50)

for t in loaded_targets:
    mask = out_df[f"{t}_meas"].notna() & out_df[f"{t}_pred"].notna() & (out_df[f"{t}_fault_reason"] == "OK")
    
    if mask.sum() > 1:
        y_t = out_df.loc[mask, f"{t}_meas"].astype(float)
        y_p = out_df.loc[mask, f"{t}_pred"].astype(float)
        print(f"{t:<25} | MAE: {mean_absolute_error(y_t, y_p):.4f} | R²: {r2_score(y_t, y_p):.4f}")
    
    # Hata istatistiklerini göster
    fault_counts = out_df[out_df[f"{t}_fault_reason"] != "OK"][f"{t}_fault_reason"].value_counts().to_dict()
    if fault_counts:
        print(f"  -> Tespit Edilen Yapay Hatalar: {fault_counts}")