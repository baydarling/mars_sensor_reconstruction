import os
import pandas as pd

data_dir = "csv_files"  # dosyaların bulunduğu klasör
output_dir = "cleaned"  # temiz dosyaların kaydedileceği klasör
os.makedirs(output_dir, exist_ok=True)

sensor_types = ["ATS", "ENG", "PS", "RDS", "RHS", "TIRS"]
files_by_sensor = {sensor: [] for sensor in sensor_types}

# Dosyaları ayır
for f in os.listdir(data_dir):
    for sensor in sensor_types:
        if sensor in f and f.endswith(".csv"):
            files_by_sensor[sensor].append(os.path.join(data_dir, f))

# Temizle ve kaydet
for sensor, paths in files_by_sensor.items():
    all_dfs = []
    for path in paths:
        try:
            df = pd.read_csv(path)
            all_dfs.append(df)
        except Exception as e:
            print(f"Hata: {path} | {e}")
    if all_dfs:
        merged = pd.concat(all_dfs, ignore_index=True)
        thresh = int(len(merged) * 0.6)
        cleaned = merged.dropna(axis=1, thresh=thresh).dropna()
        cleaned.to_csv(os.path.join(output_dir, f"cleaned_{sensor}.csv"), index=False)
        print(f"{sensor} verisi temizlendi: {len(cleaned)} satır, {cleaned.shape[1]} sütun")
