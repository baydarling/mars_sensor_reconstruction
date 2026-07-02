import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =============================
# PATH
# =============================
LOG_FILE = r"C:\mars2020_meda\neuralnetwork\ats_full_fault_switch_log.csv"

TARGETS = [
    "ATS_LOCAL_TEMP1",
    "ATS_LOCAL_TEMP2",
    "ATS_LOCAL_TEMP3",
    "ATS_LOCAL_TEMP4",
    "ATS_LOCAL_TEMP5",
]

# =============================
# LOAD DATA
# =============================
df = pd.read_csv(LOG_FILE)

print("Loaded rows:", len(df))

# =============================
# METRICS
# =============================
def evaluate_target(df, target):

    meas_col = f"{target}_meas"
    pred_col = f"{target}_pred"
    final_col = f"{target}_final"

    valid = df[meas_col].notna()

    y_true = df.loc[valid, meas_col].astype(float)
    y_pred = df.loc[valid, pred_col].astype(float)
    y_final = df.loc[valid, final_col].astype(float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n--- {target} ---")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²  : {r2:.4f}")


# =============================
# MAIN GRAPH
# =============================
def plot_target(df, target):

    meas_col = f"{target}_meas"
    pred_col = f"{target}_pred"
    final_col = f"{target}_final"
    source_col = f"{target}_source"

    plt.figure(figsize=(12,5))

    x = np.arange(len(df))

    # 🔵 Measurement → nokta
    plt.scatter(
        x,
        df[meas_col],
        s=25,
        alpha=0.4,
        label="Measurement"
    )

    # 🟠 Prediction → kesikli çizgi
    plt.plot(
        x,
        df[pred_col],
        "--",
        linewidth=2,
        label="Prediction"
    )

    # 🟢 Final → kalın çizgi
    plt.plot(
        x,
        df[final_col],
        linewidth=3,
        label="Final Output"
    )

    # 🔴 Fault noktaları (measurement hatalı olan yerler)
    fault_idx = df.index[df[source_col] == "PRED"]

    if len(fault_idx) > 0:
        plt.scatter(
            fault_idx,
            df.loc[fault_idx, meas_col],
            color="red",
            s=60,
            label="Faulty Measurement"
        )

    # ❌ Switching noktaları (X işareti)
    plt.scatter(
        fault_idx,
        df.loc[fault_idx, final_col],
        marker="x",
        s=80,
        color="black",
        label="Switched to Prediction"
    )

    # 🔥 Axis limit (sunum için)
    plt.ylim(240, 260)

    plt.title(f"{target}: Measurement vs Prediction vs Final")
    plt.xlabel("Sample Index")
    plt.ylabel("Temperature (°K)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# =============================
# ERROR GRAPH
# =============================
def plot_error(df, target):

    meas_col = f"{target}_meas"
    pred_col = f"{target}_pred"

    valid = df[meas_col].notna()

    error = df.loc[valid, meas_col] - df.loc[valid, pred_col]

    plt.figure(figsize=(12,4))

    plt.plot(error.values, linewidth=2)

    plt.axhline(0, linestyle="--")

    plt.title(f"{target}: Prediction Error (Measurement − Prediction)")
    plt.xlabel("Sample Index")
    plt.ylabel("Error (K)")
    plt.grid(True)
    plt.tight_layout()

    plt.show()


# =============================
# ERROR HISTOGRAM
# =============================
def plot_error_hist(df, target):

    meas_col = f"{target}_meas"
    pred_col = f"{target}_pred"

    valid = df[meas_col].notna()

    error = df.loc[valid, meas_col] - df.loc[valid, pred_col]

    plt.figure(figsize=(6,4))

    plt.hist(error, bins=20)

    plt.title(f"{target}: Error Distribution")
    plt.xlabel("Prediction Error (K)")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()

    plt.show()


# =============================
# RUN ANALYSIS
# =============================
for target in TARGETS:

    evaluate_target(df, target)

    plot_target(df, target)

    plot_error(df, target)

    plot_error_hist(df, target) 