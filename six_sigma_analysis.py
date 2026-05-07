"""
Six Sigma Analysis: Combined Missing % and File Availability
Generates 2 plots:
1. Bell curve: Missing % distribution across 3 days (30JAN, 01MAY, 01JUL) with 6-sigma control limits
2. Bar chart: File availability per bihrly timestamp
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import re
from pathlib import Path

# Configuration
RESULTS_DIR = Path("./spatial_analysis_results")
DATES = ["30JAN", "01MAY", "01JUL"]
OUTPUT_DIR = RESULTS_DIR
OUTPUT_PNG = OUTPUT_DIR / "six_sigma_combined_analysis.png"

# ============================================================================
# LOAD DATA
# ============================================================================

print("[INFO] Loading spatial metrics from 3 days...")
all_data = []
all_timestamps = {}

for date in DATES:
    csv_path = RESULTS_DIR / f"spatial_metrics_{date}.csv"
    if not csv_path.exists():
        print(f"[WARNING] File not found: {csv_path}")
        continue
    
    df = pd.read_csv(csv_path)
    all_data.append(df)
    
    # Extract timestamp from filename (e.g., "3RIMG_30JAN2025_0015_...")
    for _, row in df.iterrows():
        filename = row['file']
        # Pattern: 3RIMG_DDMMMYYYY_HHMM_L2B_...
        # Extract the timestamp (4 digits after the date)
        match = re.search(r'_\d{2}[A-Z]{3}\d{4}_(\d{4})_', filename)
        if match:
            timestamp = match.group(1)  # e.g., "0015"
            if timestamp not in all_timestamps:
                all_timestamps[timestamp] = 0
            all_timestamps[timestamp] += 1
        else:
            print(f"[DEBUG] No match for: {filename}")
    
    print(f"  [{date}] Loaded {len(df)} files, unique timestamps so far: {len(all_timestamps)}")

# Combine all data
combined_df = pd.concat(all_data, ignore_index=True)
missing_pct = combined_df['missing_%'].values

print(f"[INFO] Total samples: {len(missing_pct)}")

# ============================================================================
# CALCULATE SIX SIGMA METRICS
# ============================================================================

mean = np.mean(missing_pct)
std = np.std(missing_pct, ddof=1)  # Sample std

# Six Sigma control limits
sigma_1 = mean + std, mean - std
sigma_2 = mean + 2*std, mean - 2*std
sigma_3 = mean + 3*std, mean - 3*std

# Normality test
shapiro_stat, p_value = stats.shapiro(missing_pct)
is_normal = p_value > 0.05

# Process capability
cpk = min((mean - (mean - 3*std)) / (3*std), ((mean + 3*std) - mean) / (3*std))

# Outliers
outliers_2sigma = missing_pct[(missing_pct > sigma_2[0]) | (missing_pct < sigma_2[1])]

print("\n[SIX SIGMA METRICS]")
print(f"  Mean:                {mean:.2f}%")
print(f"  Std Dev:             {std:.2f}%")
print(f"  1σ range:            [{sigma_1[1]:.2f}%, {sigma_1[0]:.2f}%]")
print(f"  2σ range:            [{sigma_2[1]:.2f}%, {sigma_2[0]:.2f}%]")
print(f"  3σ range:            [{sigma_3[1]:.2f}%, {sigma_3[0]:.2f}%]")
print(f"  Cpk:                 {cpk:.2f}")
print(f"  Normality (Shapiro): p={p_value:.4f}, Normal={is_normal}")
print(f"  Outliers (>2σ):      {len(outliers_2sigma)} samples ({len(outliers_2sigma)/len(missing_pct)*100:.1f}%)")

# ============================================================================
# CREATE PLOTS
# ============================================================================

fig, axes = plt.subplots(2, 1, figsize=(14, 10), dpi=300)

# ---- PLOT 1: Bell Curve with 6-Sigma Control Limits ----
ax1 = axes[0]

# Histogram
counts, bins, patches = ax1.hist(missing_pct, bins=20, edgecolor='black', alpha=0.7, 
                                  color='steelblue', label='Data Distribution')

# Normal distribution curve overlay
x_fit = np.linspace(missing_pct.min(), missing_pct.max(), 100)
y_fit = stats.norm.pdf(x_fit, mean, std)
y_fit_scaled = y_fit * len(missing_pct) * (bins[1] - bins[0])
ax1.plot(x_fit, y_fit_scaled, 'r-', linewidth=2, label='Normal Distribution Fit')

# Six Sigma lines
colors = ['red', 'orange', 'yellow']
sigma_ranges = [(sigma_3[1], sigma_3[0], '±3σ (99.7%)'),
                (sigma_2[1], sigma_2[0], '±2σ (95%)'),
                (sigma_1[1], sigma_1[0], '±1σ (68%)')]

for (lower, upper, label), color in zip(sigma_ranges, colors):
    ax1.axvline(upper, color=color, linestyle='--', linewidth=1.5, alpha=0.8)
    ax1.axvline(lower, color=color, linestyle='--', linewidth=1.5, alpha=0.8, label=label)

ax1.axvline(mean, color='darkred', linestyle='-', linewidth=2, label=f'Mean: {mean:.2f}%')

ax1.set_xlabel('Missing Data %', fontsize=11, fontweight='bold')
ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax1.set_title(f'Six Sigma Analysis: Combined Missing % (30JAN, 01MAY, 01JUL)\nN={len(missing_pct)} samples, σ={std:.2f}%, Cpk={cpk:.2f}', 
              fontsize=12, fontweight='bold')
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(alpha=0.3)

# ---- PLOT 2: File Availability Per Timestamp ----
ax2 = axes[1]

# Sort timestamps chronologically
timestamps_sorted = sorted(all_timestamps.keys())
counts_per_timestamp = [all_timestamps[ts] for ts in timestamps_sorted]

# Create bar chart
bars = ax2.bar(range(len(timestamps_sorted)), counts_per_timestamp, 
               color=['green' if c == 3 else 'orange' if c == 2 else 'red' 
                      for c in counts_per_timestamp],
               edgecolor='black', alpha=0.8)

# Add value labels on bars
for i, (bar, count) in enumerate(zip(bars, counts_per_timestamp)):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{count}', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax2.set_xlabel('Bihrly Timestamp (UTC)', fontsize=11, fontweight='bold')
ax2.set_ylabel('File Count (Expected: 3)', fontsize=11, fontweight='bold')
ax2.set_title('File Availability Per Timestamp\nGreen=3/3 (Complete), Orange=2/3 (Missing 1), Red=1/3 (Missing 2)',
              fontsize=12, fontweight='bold')
ax2.set_xticks(range(len(timestamps_sorted)))
ax2.set_xticklabels(timestamps_sorted, rotation=45, ha='right', fontsize=9)
ax2.set_ylim([0, 3.5])
ax2.axhline(3, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Expected (3 days)')
ax2.axhline(2, color='orange', linestyle='--', linewidth=1, alpha=0.5)
ax2.grid(axis='y', alpha=0.3)
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
print(f"\n[SUCCESS] Plot saved: {OUTPUT_PNG}")
plt.show()

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================

print("\n[FILE AVAILABILITY SUMMARY]")
missing_counts = [count for count in counts_per_timestamp if count < 3]
print(f"  Total bihrly timestamps: {len(timestamps_sorted)}")
print(f"  Complete (3/3 files):    {sum(1 for c in counts_per_timestamp if c == 3)}")
print(f"  Missing 1 (2/3 files):   {sum(1 for c in counts_per_timestamp if c == 2)}")
print(f"  Missing 2 (1/3 files):   {sum(1 for c in counts_per_timestamp if c == 1)}")

# Identify problem timestamps
problem_timestamps = [ts for ts, count in zip(timestamps_sorted, counts_per_timestamp) if count < 3]
if problem_timestamps:
    print(f"  Problem timestamps: {', '.join(problem_timestamps)}")
else:
    print(f"  Problem timestamps: None")

print("\n[ANALYSIS COMPLETE]")
