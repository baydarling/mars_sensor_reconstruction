import pandas as pd
import os
from functools import reduce

data_dir = "cleaned"
expected_files = ["ATS", "ENG", "RDS", "RHS", "TIRS", "PS"]

dfs = {}
lmst_sets = []

# 1. Dosyaları oku ve LMST kümelerini çıkar
for name in expected_files:
    path = os.path.join(data_dir, f"cleaned_{name}.csv")
    df = pd.read_csv(path)
    dfs[name] = df
    lmst_sets.append(set(df["LMST"]))
    print(f"{name} → {len(df)} satır, benzersiz LMST: {df['LMST'].nunique()}")

# 2. Ortak LMST değerlerinin kesişimini al
common_lmst = set.intersection(*lmst_sets)
print(f"\n🔗 Ortak LMST sayısı: {len(common_lmst)}")

# 3. Kesişen LMST'ler ile tüm verileri filtrele
for name in expected_files:
    dfs[name] = dfs[name][dfs[name]["LMST"].isin(common_lmst)]

# 4. Birleştir
merged = reduce(lambda left, right: pd.merge(left, right, on="LMST", suffixes=("", "_dup")), dfs.values())
print(f"\n📌 Birleştirilmiş veri boyutu: {merged.shape}")
