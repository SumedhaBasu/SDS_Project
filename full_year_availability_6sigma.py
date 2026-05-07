"""
Full-Year (1 JAN - 30 DEC) File Availability + 6-Sigma Analysis
Analyzes file availability per bihrly timestamp with statistical quality metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re
from glob import glob
from scipy import stats

# Configuration
RESULTS_DIR = Path("./spatial_analysis_results")
OUTPUT_PNG = RESULTS_DIR / "full_year_availability_6sigma.png"

# ============================================================================
# LOAD ALL AVAILABLE DATA
# ============================================================================

print("[INFO] Loading all spatial_metrics CSVs (1 JAN - 30 DEC)...")
csv_files = sorted(glob(str(RESULTS_DIR / "spatial_metrics_*.csv")))

if not csv_files:
    print("[ERROR] No spatial_metrics_*.csv files found!")
    exit(1)

print(f"[INFO] Found {len(csv_files)} CSV files")

all_data = []
date_timestamps = {}
all_timestamps = {}

for csv_path in csv_files:
    match = re.search(r'spatial_metrics_(\w+)\.csv', csv_path)
    if not match:
        continue
    
    date = match.group(1)
    df = pd.read_csv(csv_path)
    all_data.append(df)
    
    date_timestamps[date] = set()
    
    for _, row in df.iterrows():
        filename = row['file']
        ts_match = re.search(r'_\d{2}[A-Z]{3}\d{4}_(\d{4})_', filename)
        if ts_match:
            timestamp = ts_match.group(1)
            date_timestamps[date].add(timestamp)
            
            if timestamp not in all_timestamps:
                all_timestamps[timestamp] = {'count': 0, 'dates': set()}
            all_timestamps[timestamp]['count'] += 1
            all_timestamps[timestamp]['dates'].add(date)
    
    print(f"  [{date}] {len(df)} files, {len(date_timestamps[date])} unique timestamps")

# ============================================================================
# PREPARE AVAILABILITY DATA
# ============================================================================

num_dates = len(date_timestamps)
timestamps_sorted = sorted(all_timestamps.keys())
availability = []

for ts in timestamps_sorted:
    count = all_timestamps[ts]['count']
    availability.append(count)

availability_array = np.array(availability)

print(f"\n[SUMMARY] Full-Year File Availability (1 JAN - 30 DEC)")
print(f"  Dates analyzed: {num_dates}")
print(f"  Timestamps: {len(timestamps_sorted)}")
print(f"  Expected files: {num_dates * len(timestamps_sorted)}")
print(f"  Actual files: {sum(availability)}")
print(f"  Overall completion: {sum(availability) / (num_dates * len(timestamps_sorted)) * 100:.1f}%")

# ============================================================================
# CALCULATE 6-SIGMA METRICS
# ============================================================================

mean = np.mean(availability_array)
std = np.std(availability_array, ddof=1)

sigma_1 = (mean - std, mean + std)
sigma_2 = (mean - 2*std, mean + 2*std)
sigma_3 = (mean - 3*std, mean + 3*std)

# Count outliers
outliers_1sigma = np.sum((availability_array < sigma_1[0]) | (availability_array > sigma_1[0]))
outliers_2sigma = np.sum((availability_array < sigma_2[0]) | (availability_array > sigma_2[0]))
outliers_3sigma = np.sum((availability_array < sigma_3[0]) | (availability_array > sigma_3[0]))

# Cpk calculation
cpk = min((mean - sigma_3[0]) / (3*std), (sigma_3[1] - mean) / (3*std)) if std > 0 else 0

# Capability analysis
within_1sigma = np.sum((availability_array >= sigma_1[0]) & (availability_array <= sigma_1[1]))
within_2sigma = np.sum((availability_array >= sigma_2[0]) & (availability_array <= sigma_2[1]))
within_3sigma = np.sum((availability_array >= sigma_3[0]) & (availability_array <= sigma_3[1]))

print(f"\n[6-SIGMA ANALYSIS - FILE AVAILABILITY PER TIMESTAMP]")
print(f"  Mean availability: {mean:.2f} dates/timestamp")
print(f"  Std Dev: {std:.2f}")
print(f"  Cpk (Process Capability): {cpk:.2f}")
print(f"  Within 1σ: {within_1sigma}/{len(availability)} ({within_1sigma/len(availability)*100:.1f}%)")
print(f"  Within 2σ: {within_2sigma}/{len(availability)} ({within_2sigma/len(availability)*100:.1f}%)")
print(f"  Within 3σ: {within_3sigma}/{len(availability)} ({within_3sigma/len(availability)*100:.1f}%)")
print(f"  Outliers (>2σ): {outliers_2sigma} timestamps")

# Identify outliers
problem_ts = []
for ts, count in zip(timestamps_sorted, availability):
    if count < sigma_2[0] or count > sigma_2[1]:
        problem_ts.append((ts, count))

print(f"\n[PROBLEM TIMESTAMPS] (Beyond ±2σ control limits)")
if problem_ts:
    for ts, count in problem_ts:
        sigma_level = abs(count - mean) / std if std > 0 else 0
        print(f"  {ts}: {count} files ({sigma_level:.2f}σ from mean)")
else:
    print(f"  None - all timestamps within 2σ control limits")

# ============================================================================
# CREATE VISUALIZATION
# ============================================================================

fig, axes = plt.subplots(2, 1, figsize=(16, 10), dpi=300)

# ---- PLOT 1: File Availability with 6-Sigma Zones ----
ax1 = axes[0]

colors = []
for av in availability:
    if av >= mean + 2*std:
        colors.append('darkgreen')  # Above +2σ
    elif av >= mean + std:
        colors.append('green')  # +1σ to +2σ
    elif av >= mean - std:
        colors.append('lightgreen')  # ±1σ (normal)
    elif av >= mean - 2*std:
        colors.append('orange')  # -1σ to -2σ
    else:
        colors.append('red')  # Below -2σ

bars = ax1.bar(range(len(timestamps_sorted)), availability, 
               color=colors, edgecolor='black', alpha=0.85, linewidth=0.5)

# Add value labels
for i, (bar, count) in enumerate(zip(bars, availability)):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height/2,
            f'{int(count)}', ha='center', va='center', fontsize=7, fontweight='bold', color='black')

# 6-Sigma zones as horizontal bands
ax1.axhspan(sigma_3[0], sigma_3[1], alpha=0.05, color='blue', label='±3σ (99.7%)')
ax1.axhspan(sigma_2[0], sigma_2[1], alpha=0.1, color='blue', label='±2σ (95%)')
ax1.axhspan(sigma_1[0], sigma_1[1], alpha=0.15, color='blue', label='±1σ (68%)')

# Control lines
ax1.axhline(mean, color='darkred', linestyle='-', linewidth=2, label=f'Mean: {mean:.2f}')
ax1.axhline(sigma_1[1], color='orange', linestyle='--', linewidth=1.5, alpha=0.7, label=f'+1σ: {sigma_1[1]:.2f}')
ax1.axhline(sigma_1[0], color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
ax1.axhline(sigma_2[1], color='red', linestyle='--', linewidth=1.5, alpha=0.7, label=f'+2σ: {sigma_2[1]:.2f}')
ax1.axhline(sigma_2[0], color='red', linestyle='--', linewidth=1.5, alpha=0.7)

ax1.set_xlabel('Bihrly Timestamp (UTC)', fontsize=11, fontweight='bold')
ax1.set_ylabel(f'File Count (Expected: {num_dates} dates)', fontsize=11, fontweight='bold')
ax1.set_title(f'Full-Year File Availability by Timestamp (1 JAN - 30 DEC)\nWith 6-Sigma Control Limits (μ={mean:.2f}, σ={std:.2f}, Cpk={cpk:.2f})',
              fontsize=12, fontweight='bold')
ax1.set_xticks(range(len(timestamps_sorted)))
ax1.set_xticklabels(timestamps_sorted, rotation=45, ha='right', fontsize=8)
ax1.set_ylim([0, num_dates + 0.5])
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(axis='y', alpha=0.3, linestyle='--')

# ---- PLOT 2: Distribution Analysis ----
ax2 = axes[1]

# Histogram with normal curve overlay
counts_hist, bins, patches = ax2.hist(availability_array, bins=12, edgecolor='black', alpha=0.7, 
                                       color='steelblue', label='Actual Distribution')

# Normal distribution fit
x_fit = np.linspace(availability_array.min() - 1, availability_array.max() + 1, 100)
y_fit = stats.norm.pdf(x_fit, mean, std)
y_fit_scaled = y_fit * len(availability_array) * (bins[1] - bins[0])
ax2.plot(x_fit, y_fit_scaled, 'r-', linewidth=2.5, label='Normal Distribution Fit')

# Sigma zones
ax2.axvline(mean, color='darkred', linestyle='-', linewidth=2, label=f'Mean: {mean:.2f}')
ax2.axvline(sigma_1[1], color='orange', linestyle='--', linewidth=1.5, alpha=0.7, label=f'±1σ')
ax2.axvline(sigma_1[0], color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.axvline(sigma_2[1], color='red', linestyle='--', linewidth=1.5, alpha=0.7, label=f'±2σ')
ax2.axvline(sigma_2[0], color='red', linestyle='--', linewidth=1.5, alpha=0.7)

ax2.set_xlabel('File Count Per Timestamp', fontsize=11, fontweight='bold')
ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax2.set_title(f'6-Sigma Analysis: Distribution of Availability\n{within_1sigma} timestamps within ±1σ, {within_2sigma} within ±2σ',
              fontsize=12, fontweight='bold')
ax2.legend(loc='upper right', fontsize=10)
ax2.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
print(f"\n[SUCCESS] Plot saved: {OUTPUT_PNG}")
plt.show()

# ============================================================================
# EXPORT DETAILED RESULTS
# ============================================================================

results_df = pd.DataFrame({
    'timestamp': timestamps_sorted,
    'file_count': availability,
    'expected': [num_dates] * len(timestamps_sorted),
    'missing': [num_dates - count for count in availability],
    'availability_%': [f"{count/num_dates*100:.1f}" for count in availability],
    'sigma_level': [f"{(count - mean) / std:.2f}" if std > 0 else 0 for count in availability],
    'status': ['GOOD' if sigma_2[0] <= count <= sigma_2[1] else 'OUTLIER' for count in availability]
})

results_csv = RESULTS_DIR / "full_year_availability_6sigma.csv"
results_df.to_csv(results_csv, index=False)
print(f"[SUCCESS] Detailed results saved: {results_csv}")

print("\n[ANALYSIS COMPLETE]")
