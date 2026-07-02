import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# =====================================================
# 1) CONFIGURATION (SADECE RHS, TIRS VE PS)
# =====================================================
# Optimize edilmiş modellerin bulunduğu ana klasör
MODEL_ROOT = r"C:\mars2020_meda\neuralnetwork\saved_models_optimized"

# Sadece işlem yapılacak gruplar ve hedefleri
TARGETS_BY_GROUP = {
    "PS":   ["BAROCAP1_PRESSURE", "BAROCAP2_PRESSURE", "BAROCAP3_PRESSURE"],
    "TIRS": ["AIR_TEMP", "GROUND_TEMP", "DOWNWARD_LW_IRRADIANCE", "UPWARD_LW_IRRADIANCE", "UPWARD_SW_IRRADIANCE"],
    "RHS":  ["HUMICAP_A_HUMIDITY", "HUMICAP_B_HUMIDITY", "HUMICAP_TEMP", "THERMOCAP1_TEMP", "THERMOCAP2_TEMP"]
}

SAVE_FOLDERS = {
    "PS":   "pssavedmodels",
    "TIRS": "tirssavedmodels",
    "RHS":  "rhssavedmodels"
}

# Seaborn akademik stil
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "black", "xtick.bottom": True, "ytick.left": True})

# =====================================================
# 2) OTOMATİK TARAMA VE ÇİZİM DÖNGÜSÜ
# =====================================================
for group, targets in TARGETS_BY_GROUP.items():
    group_dir = os.path.join(MODEL_ROOT, SAVE_FOLDERS[group])
    
    print(f"\n{'='*50}\nProcessing Group: {group}\n{'='*50}")
    
    for target in targets:
        sensor_name = target.lower()
        csv_file = os.path.join(group_dir, f"{sensor_name}_optuna_all_trials.csv")
        
        if not os.path.exists(csv_file):
            print(f"[SKIP] CSV not found for {target}: {csv_file}")
            continue
            
        print(f"Plotting charts for: {target}...")
        df = pd.read_csv(csv_file)

        # Sadece başarıyla tamamlanmış denemeleri al
        if 'state' in df.columns:
            df = df[df['state'] == 'COMPLETE'].copy()

        if len(df) == 0:
            print(f"[SKIP] No completed trials found for {target}.")
            continue

        df = df.reset_index(drop=True)
        df['trial_number'] = df.index
        df['best_value'] = df['value'].cummin()
        param_cols = [col for col in df.columns if col.startswith('params_')]

        # Y Eksenini Daralt (Aşırı kötü denemeler grafiği ezmesin diye)
        y_min = df['value'].min()
        y_median = df['value'].median()
        y_upper_limit = y_median * 1.5

        # ---------------------------------------------------------
        # PLOT 1: OPTIMIZATION HISTORY (CONVERGENCE)
        # ---------------------------------------------------------
        fig1, ax1 = plt.subplots(figsize=(10, 6))

        ax1.scatter(df['trial_number'], df['value'], color='gray', alpha=0.5, s=60, label='Individual Trial (MSE)')
        ax1.plot(df['trial_number'], df['best_value'], color='crimson', linewidth=2.5, label='Best Value Track')

        ax1.set_title(f"Optimization History for {target}", fontsize=16, fontweight='bold', pad=15)
        ax1.set_xlabel("Trial Number", fontsize=14, fontweight='bold')
        ax1.set_ylabel("Objective Value (Validation MSE)", fontsize=14, fontweight='bold')
        ax1.legend(loc="upper right", frameon=True, fontsize=12, facecolor='white', framealpha=0.9, edgecolor='black')
        
        ax1.set_ylim([y_min * 0.9, y_upper_limit]) 
        ax1.tick_params(axis='both', which='major', labelsize=12)
        plt.tight_layout()

        save_path_hist = os.path.join(group_dir, f"{sensor_name}_optimization_history_EN.png")
        fig1.savefig(save_path_hist, dpi=300, bbox_inches='tight')
        plt.close(fig1) # RAM'i şişirmemek için figürü kapat

        # ---------------------------------------------------------
        # PLOT 2: HYPERPARAMETER SCATTER PLOTS
        # ---------------------------------------------------------
        n_params = len(param_cols)
        ncols = 3
        nrows = int(np.ceil(n_params / ncols))

        fig2, axes2 = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 5 * nrows))
        
        # Eğer sadece 1 satır varsa axes2 1D olur, çok satır varsa 2D olur. Garantiye alalım:
        axes2_flat = axes2.flatten() if isinstance(axes2, np.ndarray) else [axes2]

        for i, param in enumerate(param_cols):
            ax = axes2_flat[i]
            clean_param_name = param.replace('params_', '').replace('_', ' ').title()
            
            # Nokta bulutu
            scatter = ax.scatter(df[param], df['value'], c=df['value'], cmap='viridis_r', s=80, alpha=0.8, edgecolor='k', linewidth=0.5)
            
            ax.set_title(f"{clean_param_name} vs MSE", fontsize=14, fontweight='bold', pad=10)
            ax.set_xlabel(clean_param_name, fontsize=12, fontweight='bold')
            ax.set_ylabel("Validation MSE", fontsize=12, fontweight='bold')
            
            if 'learning_rate' in param.lower():
                ax.set_xscale('log')
                
            ax.set_ylim([y_min * 0.9, y_upper_limit])
            ax.tick_params(axis='both', which='major', labelsize=10)

        # Kullanılmayan boş grafikleri gizle
        for j in range(i + 1, len(axes2_flat)):
            axes2_flat[j].axis('off')

        plt.tight_layout(pad=3.0)

        save_path_scatter = os.path.join(group_dir, f"{sensor_name}_param_scatter_EN.png")
        fig2.savefig(save_path_scatter, dpi=300, bbox_inches='tight')
        plt.close(fig2) # RAM'i şişirmemek için figürü kapat

print("\n✅ All specified sensors have been plotted successfully!")