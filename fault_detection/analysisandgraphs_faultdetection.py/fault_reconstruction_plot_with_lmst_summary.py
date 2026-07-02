import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# =====================================================
# 1) CONFIGURATION
# =====================================================
CSV_FILE = r"C:\mars2020_meda\neuralnetwork\unified_fault_switch_log_final_checked.csv"

# Sensors to plot
SENSORS_TO_PLOT = [
    #"AIR_TEMP",
     "ATS_LOCAL_TEMP5",
     #"HUMICAP_A_HUMIDITY",
    #"BAROCAP1_PRESSURE",
     # "RDS_TOP_8",
     #"DOWNWARD_LW_IRRADIANCE"
]

# Output folder and filename
OUTPUT_DIR = r"C:\mars2020_meda\neuralnetwork\fault_plots"
SAVE_PREFIX = "fault_reconstruction"

# Show real LMST labels on x-axis instead of only numeric index
USE_LMST_TICK_LABELS = True
N_X_TICKS = 8

# Plot style
DPI = 300
SHOW_PLOT = True

# Fault style definitions
FAULT_STYLES = {
    "RANGE": {"color": "crimson",    "marker": "X"},
    "STUCK": {"color": "darkorange", "marker": "s"},
    "JUMP":  {"color": "darkviolet", "marker": "^"},
    "NAN":   {"color": "black",      "marker": "d"},
    "PARSE": {"color": "saddlebrown","marker": "P"},
}


# =====================================================
# 2) HELPER FUNCTIONS
# =====================================================
def get_y_label(sensor_name: str) -> str:
    name = sensor_name.upper()

    if "TEMP" in name:
        return "Temperature (K)"
    if "PRESSURE" in name:
        return "Pressure (Pa)"
    if "HUMIDITY" in name:
        return "Relative Humidity (%)"
    if "IRRADIANCE" in name:
        return "Irradiance (W/m²)"
    if "RDS" in name:
        return "Sensor Signal"
    return "Sensor Value"


def safe_filename(text: str) -> str:
    text = "_".join(text.split())
    return re.sub(r"[^A-Za-z0-9_\-]+", "", text)


def validate_columns(df: pd.DataFrame, sensors: list[str]) -> None:
    required = ["LMST"]

    for target in sensors:
        required.extend([
            f"{target}_meas",
            f"{target}_pred",
            f"{target}_final",
            f"{target}_fault_reason",
            f"{target}_source",
        ])

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise KeyError(
            "The following required columns are missing in the CSV file:\n"
            + "\n".join(missing)
        )


def get_lmst_range_text(df: pd.DataFrame) -> str:
    if "LMST" not in df.columns or len(df) == 0:
        return "Selected time period"

    return f"LMST range: {df['LMST'].iloc[0]} – {df['LMST'].iloc[-1]}"


def apply_lmst_xticks(ax, df: pd.DataFrame, x: np.ndarray) -> None:
    if not USE_LMST_TICK_LABELS or "LMST" not in df.columns or len(df) == 0:
        ax.set_xlabel("Time Step (LMST Index)", fontsize=12, fontweight="bold")
        return

    n_ticks = min(N_X_TICKS, len(df))
    tick_positions = np.linspace(0, len(df) - 1, n_ticks, dtype=int)
    tick_labels = df["LMST"].iloc[tick_positions].astype(str).tolist()

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=35, ha="right")
    ax.set_xlabel("Local Mean Solar Time (LMST)", fontsize=12, fontweight="bold")


def compute_axis_limits(*arrays, padding_ratio: float = 0.18):
    values = []

    for arr in arrays:
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            values.append(arr)

    if not values:
        return -1.0, 1.0

    combined = np.concatenate(values)
    y_min = float(np.nanmin(combined))
    y_max = float(np.nanmax(combined))

    span = y_max - y_min
    if span == 0:
        span = max(abs(y_min), 1.0)

    padding = span * padding_ratio
    return y_min - padding, y_max + padding


# =====================================================
# 3) LOAD DATA
# =====================================================
print(f"Loading data from: {CSV_FILE}")

df = pd.read_csv(CSV_FILE)
validate_columns(df, SENSORS_TO_PLOT)

x = np.arange(len(df))
lmst_range_text = get_lmst_range_text(df)

print(f"Rows loaded: {len(df)}")
print(lmst_range_text)


# =====================================================
# 4) PLOTTING
# =====================================================
sns.set_theme(
    style="whitegrid",
    rc={
        "axes.edgecolor": "black",
        "xtick.bottom": True,
        "ytick.left": True,
    }
)

num_sensors = len(SENSORS_TO_PLOT)

# Plot rows + one summary table row
fig_height = 5.2 * num_sensors + 2.6
fig, axes = plt.subplots(
    nrows=num_sensors + 1,
    ncols=1,
    figsize=(15, fig_height),
    gridspec_kw={"height_ratios": [5] * num_sensors + [1.7]}
)

if not isinstance(axes, np.ndarray):
    axes = np.array([axes])

table_columns = [
    "Sensor",
    "OK",
    "RANGE",
    "STUCK",
    "JUMP",
    "NAN",
    "PRED used",
    "Total faults",
    "PRED ratio (%)",
]

table_data = []

for i, target in enumerate(SENSORS_TO_PLOT):
    ax = axes[i]

    col_meas = f"{target}_meas"
    col_pred = f"{target}_pred"
    col_final = f"{target}_final"
    col_reason = f"{target}_fault_reason"
    col_source = f"{target}_source"

    meas = pd.to_numeric(df[col_meas], errors="coerce").to_numpy(dtype=float)
    pred = pd.to_numeric(df[col_pred], errors="coerce").to_numpy(dtype=float)
    final = pd.to_numeric(df[col_final], errors="coerce").to_numpy(dtype=float)
    reason = df[col_reason].astype(str).to_numpy()
    source = df[col_source].astype(str).to_numpy()

    counts = pd.Series(reason).value_counts().to_dict()
    source_counts = pd.Series(source).value_counts().to_dict()

    ok_count = counts.get("OK", 0)
    range_count = counts.get("RANGE", 0)
    stuck_count = counts.get("STUCK", 0)
    jump_count = counts.get("JUMP", 0)
    nan_count = counts.get("NAN", 0)
    pred_count = source_counts.get("PRED", 0)
    total_faults = range_count + stuck_count + jump_count + nan_count
    pred_ratio = 100.0 * pred_count / len(df) if len(df) > 0 else 0.0

    table_data.append([
        target,
        ok_count,
        range_count,
        stuck_count,
        jump_count,
        nan_count,
        pred_count,
        total_faults,
        f"{pred_ratio:.2f}",
    ])

    # Main curves
    ax.plot(
        x,
        meas,
        label="Raw Measurement",
        color="dodgerblue",
        linestyle="-",
        alpha=0.45,
        linewidth=2.0,
    )

    ax.plot(
        x,
        pred,
        label="NN Prediction",
        color="orange",
        linestyle="--",
        alpha=0.85,
        linewidth=1.8,
    )

    ax.plot(
        x,
        final,
        label="Reconstructed Signal",
        color="forestgreen",
        linestyle="-",
        linewidth=2.8,
    )

    # Fault markers
    for fault_type in ["RANGE", "STUCK", "JUMP", "NAN", "PARSE"]:
        mask = reason == fault_type

        if not np.any(mask):
            continue

        style = FAULT_STYLES.get(fault_type, {"color": "saddlebrown", "marker": "P"})

        # For NAN measurements, plot marker at final reconstructed value.
        y_fault = np.where(np.isnan(meas[mask]), final[mask], meas[mask])

        ax.scatter(
            x[mask],
            y_fault,
            color=style["color"],
            marker=style["marker"],
            s=82,
            label=f"Fault: {fault_type}",
            zorder=6,
            edgecolors="white",
            linewidths=0.9,
        )

    ax.set_title(
        f"Fault Detection and Signal Reconstruction: {target}",
        fontsize=15,
        fontweight="bold",
        pad=28,
    )

    ax.text(
        0.01,
        1.02,
        lmst_range_text,
        transform=ax.transAxes,
        fontsize=10,
        ha="left",
        va="bottom",
        color="dimgray",
    )

    ax.set_ylabel(get_y_label(target), fontsize=12, fontweight="bold")
    apply_lmst_xticks(ax, df, x)

    ax.tick_params(axis="both", which="major", labelsize=10)

    # Use prediction and reconstructed signal for axis limits.
    # This avoids artificial RANGE outliers from stretching the y-axis.
    y_min, y_max = compute_axis_limits(pred, final, padding_ratio=0.12)
    ax.set_ylim(y_min, y_max)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        borderaxespad=0.0,
        frameon=True,
        fontsize=10,
        facecolor="white",
        framealpha=0.95,
        edgecolor="black",
    )


# =====================================================
# 5) SUMMARY TABLE
# =====================================================
ax_table = axes[-1]
ax_table.axis("off")

ax_table.set_title(
    f"Fault Summary Report ({lmst_range_text})",
    fontsize=14,
    fontweight="bold",
    pad=10,
)

table = ax_table.table(
    cellText=table_data,
    colLabels=table_columns,
    loc="center",
    cellLoc="center",
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.55)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("black")

    if row == 0:
        cell.set_text_props(weight="bold", color="white")
        cell.set_facecolor("#4C72B0")
    else:
        if row % 2 == 0:
            cell.set_facecolor("#F3F4F6")
        else:
            cell.set_facecolor("white")


# =====================================================
# 6) SAVE
# =====================================================
plt.tight_layout(rect=[0, 0, 0.88, 1], h_pad=3.2)

os.makedirs(OUTPUT_DIR, exist_ok=True)

sensor_tag = "_".join([safe_filename(s) for s in SENSORS_TO_PLOT])
save_path = os.path.join(
    OUTPUT_DIR,
    f"{SAVE_PREFIX}_{sensor_tag}_with_summary.png"
)

plt.savefig(save_path, dpi=DPI, bbox_inches="tight")

print(f"\nHigh-resolution plot with table saved:")
print(save_path)

if SHOW_PLOT:
    plt.show()
else:
    plt.close(fig)
