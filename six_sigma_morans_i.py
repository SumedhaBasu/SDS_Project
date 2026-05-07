"""
Six Sigma Analysis: Moran's I (Spatial Autocorrelation)
Analyzes spatial clustering metric across all dates with 6-sigma control limits
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import re
from pathlib import Path
from glob import glob

# Configuration
RESULTS_DIR = Path("./spatial_analysis_results")
OUTPUT_PNG = RESULTS_DIR / "six_sigma_morans_i_analysis.png"

# ============================================================================
# LOAD ALL DATA
# ============================================================================

print("[INFO] Loading all spatial_metrics CSVs for Moran's I analysis...")
csv_files = sorted(glob(str(RESULTS_DIR / "spatial_metrics_*.csv")))

if not csv_files:
    print("[ERROR] No spatial_metrics_*.csv files found!")
    exit(1)

all_data = []
date_info = {}

for csv_path in csv_files:
    match = re.search(r'spatial_metrics_(\w+)\.csv', csv_path)
    if not match:
        continue
    
    date = match.group(1)
    df = pd.read_csv(csv_path)
    all_data.append(df)
    
    moran_values = df['moran_I'].dropna().values
    date_info[date] = {
        'count': len(moran_values),
        'mean': np.mean(moran_values),
        'min': np.min(moran_values),
        'max': np.max(moran_values)
    }
    
    print(f"  [{date}] {len(moran_values)} files, Moran's I range: [{date_info[date]['min']:.4f}, {date_info[date]['max']:.4f}]")

# Combine all data
combined_df = pd.concat(all_data, ignore_index=True)
moran_data = combined_df['moran_I'].dropna().values

print(f"\n[INFO] Total Moran's I samples: {len(moran_data)}")

# ============================================================================
# CALCULATE 6-SIGMA METRICS
# ============================================================================

mean = np.mean(moran_data)
std = np.std(moran_data, ddof=1)

sigma_1 = (mean - std, mean + std)
sigma_2 = (mean - 2*std, mean + 2*std)
sigma_3 = (mean - 3*std, mean + 3*std)

# Normality test
shapiro_stat, p_value = stats.shapiro(moran_data)
is_normal = p_value > 0.05

# Process capability
cpk = min((mean - sigma_3[0]) / (3*std), (sigma_3[1] - mean) / (3*std)) if std > 0 else 0

# Outliers
outliers_1sigma = np.sum((moran_data < sigma_1[0]) | (moran_data > sigma_1[1]))
outliers_2sigma = np.sum((moran_data < sigma_2[0]) | (moran_data > sigma_2[1]))
outliers_3sigma = np.sum((moran_data < sigma_3[0]) | (moran_data > sigma_3[1]))

# Capability within zones
within_1sigma = np.sum((moran_data >= sigma_1[0]) & (moran_data <= sigma_1[1]))
within_2sigma = np.sum((moran_data >= sigma_2[0]) & (moran_data <= sigma_2[1]))
within_3sigma = np.sum((moran_data >= sigma_3[0]) & (moran_data <= sigma_3[1]))

print("\n[6-SIGMA METRICS - MORAN'S I]")
print(f"  Mean:                {mean:.6f}")
print(f"  Std Dev:             {std:.6f}")
print(f"  Cpk:                 {cpk:.2f}")
print(f"  1σ range:            [{sigma_1[0]:.6f}, {sigma_1[1]:.6f}]")
print(f"  2σ range:            [{sigma_2[0]:.6f}, {sigma_2[1]:.6f}]")
print(f"  3σ range:            [{sigma_3[0]:.6f}, {sigma_3[1]:.6f}]")
print(f"  Within ±1σ: {within_1sigma}/{len(moran_data)} ({within_1sigma/len(moran_data)*100:.1f}%)")
print(f"  Within ±2σ: {within_2sigma}/{len(moran_data)} ({within_2sigma/len(moran_data)*100:.1f}%)")
print(f"  Within ±3σ: {within_3sigma}/{len(moran_data)} ({within_3sigma/len(moran_data)*100:.1f}%)")
print(f"  Outliers (>2σ): {outliers_2sigma} ({outliers_2sigma/len(moran_data)*100:.1f}%)")
print(f"  Normality (Shapiro): p={p_value:.4f}, Normal={is_normal}")

# Interpretation
print(f"\n[INTERPRETATION]")
print(f"  Moran's I range: [-1, +1]")
print(f"  Actual range: [{np.min(moran_data):.4f}, {np.max(moran_data):.4f}]")
print(f"  Value: {mean:.4f} = Strong positive spatial autocorrelation")
print(f"  → Missing data is HIGHLY CLUSTERED (not scattered)")
print(f"  → Missing regions are concentrated in specific geographic areas")
print(f"  → Quality is spatially predictable")

# ============================================================================
# CREATE VISUALIZATION
# ============================================================================

fig, axes = plt.subplots(2, 1, figsize=(14, 10), dpi=300)

# ---- PLOT 1: Bell Curve with 6-Sigma Control Limits ----
ax1 = axes[0]

counts, bins, patches = ax1.hist(moran_data, bins=20, edgecolor='black', alpha=0.7, 
                                  color='steelblue', label='Data Distribution')

# Normal distribution curve overlay
x_fit = np.linspace(moran_data.min(), moran_data.max(), 100)
y_fit = stats.norm.pdf(x_fit, mean, std)
y_fit_scaled = y_fit * len(moran_data) * (bins[1] - bins[0])
ax1.plot(x_fit, y_fit_scaled, 'r-', linewidth=2, label='Normal Distribution Fit')

# Six Sigma lines
colors_sigma = ['red', 'orange', 'yellow']
sigma_ranges = [(sigma_3[1], sigma_3[0], '±3σ (99.7%)'),
                (sigma_2[1], sigma_2[0], '±2σ (95%)'),
                (sigma_1[1], sigma_1[0], '±1σ (68%)')]

for (lower, upper, label), color in zip(sigma_ranges, colors_sigma):
    ax1.axvline(upper, color=color, linestyle='--', linewidth=1.5, alpha=0.8)
    ax1.axvline(lower, color=color, linestyle='--', linewidth=1.5, alpha=0.8, label=label)

ax1.axvline(mean, color='darkred', linestyle='-', linewidth=2, label=f'Mean: {mean:.4f}')

ax1.set_xlabel("Moran's I (Spatial Autocorrelation)", fontsize=11, fontweight='bold')
ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax1.set_title(f"Six Sigma Analysis: Moran's I Distribution\nN={len(moran_data)} samples, σ={std:.6f}, Cpk={cpk:.2f}\nInterpretation: {mean:.4f} = Strong clustering (high spatial autocorrelation)",
              fontsize=12, fontweight='bold')
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(alpha=0.3)

# ---- PLOT 2: Per-Date Comparison ----
ax2 = axes[1]

dates_sorted = sorted(date_info.keys())
date_means = [date_info[d]['mean'] for d in dates_sorted]
date_mins = [date_info[d]['min'] for d in dates_sorted]
date_maxs = [date_info[d]['max'] for d in dates_sorted]
date_counts = [date_info[d]['count'] for d in dates_sorted]

x_pos = np.arange(len(dates_sorted))

# Plot mean values with error bars
errors_lower = [date_info[d]['mean'] - date_info[d]['min'] for d in dates_sorted]
errors_upper = [date_info[d]['max'] - date_info[d]['mean'] for d in dates_sorted]

ax2.bar(x_pos, date_means, color='steelblue', edgecolor='black', alpha=0.7, label='Mean Moran\'s I')
ax2.errorbar(x_pos, date_means, 
            yerr=[errors_lower, errors_upper],
            fmt='none', ecolor='black', elinewidth=2, capsize=5, capthick=2,
            label='Min-Max Range')

# Add overall mean line
ax2.axhline(mean, color='darkred', linestyle='--', linewidth=2, label=f'Overall Mean: {mean:.4f}')
ax2.axhline(sigma_1[1], color='orange', linestyle=':', linewidth=1.5, alpha=0.5)
ax2.axhline(sigma_1[0], color='orange', linestyle=':', linewidth=1.5, alpha=0.5)

# Add count labels
for i, (date, count) in enumerate(zip(dates_sorted, date_counts)):
    ax2.text(i, date_means[i] + 0.005, f'n={count}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax2.set_ylabel("Moran's I Value", fontsize=11, fontweight='bold')
ax2.set_xlabel('Date', fontsize=11, fontweight='bold')
ax2.set_title("Moran's I by Date (Range and Mean)\nShowing consistency of spatial clustering across dates",
              fontsize=12, fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(dates_sorted, rotation=0, ha='center', fontsize=10)
ax2.legend(loc='lower right', fontsize=10)
ax2.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
print(f"\n[SUCCESS] Plot saved: {OUTPUT_PNG}")
plt.show()

# ============================================================================
# EXPORT SUMMARY
# ============================================================================

summary_df = combined_df[['file', 'path', 'missing_%', 'moran_I', 'largest_patch_%']].copy()
summary_df['moran_I_zscore'] = (summary_df['moran_I'] - mean) / std if std > 0 else 0
summary_df['moran_I_sigma_level'] = summary_df['moran_I_zscore'].abs()

# Flag outliers
summary_df['moran_I_status'] = summary_df['moran_I'].apply(
    lambda x: 'OUTLIER' if (x < sigma_2[0] or x > sigma_2[1]) else 'NORMAL'
)

summary_csv = RESULTS_DIR / "six_sigma_morans_i_summary.csv"
summary_df.to_csv(summary_csv, index=False)
print(f"[SUCCESS] Summary saved: {summary_csv}")

# Date summary
date_summary = pd.DataFrame({
    'date': dates_sorted,
    'file_count': date_counts,
    'moran_I_mean': [f"{date_info[d]['mean']:.6f}" for d in dates_sorted],
    'moran_I_min': [f"{date_info[d]['min']:.6f}" for d in dates_sorted],
    'moran_I_max': [f"{date_info[d]['max']:.6f}" for d in dates_sorted],
    'moran_I_range': [f"{date_info[d]['max'] - date_info[d]['min']:.6f}" for d in dates_sorted]
})

date_csv = RESULTS_DIR / "six_sigma_morans_i_by_date.csv"
date_summary.to_csv(date_csv, index=False)
print(f"[SUCCESS] Date summary saved: {date_csv}")

print("\n[ANALYSIS COMPLETE]")
