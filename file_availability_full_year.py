"""
Full-Year File Availability Analysis
Analyzes file availability per bihrly timestamp across ALL dates in the year
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re
from glob import glob

# Configuration
RESULTS_DIR = Path("./spatial_analysis_results")
OUTPUT_PNG = RESULTS_DIR / "file_availability_full_year.png"

# ============================================================================
# LOAD ALL AVAILABLE DATA
# ============================================================================

print("[INFO] Loading all spatial_metrics CSVs...")
csv_files = sorted(glob(str(RESULTS_DIR / "spatial_metrics_*.csv")))

if not csv_files:
    print("[ERROR] No spatial_metrics_*.csv files found!")
    exit(1)

print(f"[INFO] Found {len(csv_files)} CSV files")

all_data = []
date_timestamps = {}  # Track which dates have which timestamps
all_timestamps = {}   # Count files per timestamp

for csv_path in csv_files:
    # Extract date from filename
    match = re.search(r'spatial_metrics_(\w+)\.csv', csv_path)
    if not match:
        continue
    
    date = match.group(1)
    df = pd.read_csv(csv_path)
    all_data.append(df)
    
    date_timestamps[date] = set()
    
    # Extract timestamp from each filename in the CSV
    for _, row in df.iterrows():
        filename = row['file']
        # Pattern: 3RIMG_DDMMMYYYY_HHMM_L2B_...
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
# ANALYZE AVAILABILITY
# ============================================================================

num_dates = len(date_timestamps)
timestamps_sorted = sorted(all_timestamps.keys())
availability = []
availability_pct = []

for ts in timestamps_sorted:
    count = all_timestamps[ts]['count']
    pct = (count / num_dates) * 100
    availability.append(count)
    availability_pct.append(pct)

print(f"\n[SUMMARY] Full-Year File Availability")
print(f"  Total dates analyzed: {num_dates}")
print(f"  Total timestamps: {len(timestamps_sorted)}")
print(f"  Expected total files: {num_dates * len(timestamps_sorted)}")
print(f"  Actual total files: {sum(availability)}")
print(f"  Overall completion: {sum(availability) / (num_dates * len(timestamps_sorted)) * 100:.1f}%")

# Identify problem timestamps
perfect_timestamps = sum(1 for av in availability if av == num_dates)
partial_timestamps = sum(1 for av in availability if 0 < av < num_dates)
missing_timestamps = sum(1 for av in availability if av == 0)

print(f"\n[TIMESTAMP ANALYSIS]")
print(f"  Perfect (all dates): {perfect_timestamps}")
print(f"  Partial (missing some): {partial_timestamps}")
print(f"  Missing (no data): {missing_timestamps}")

problem_ts = [(ts, all_timestamps[ts]['count']) for ts in timestamps_sorted 
              if all_timestamps[ts]['count'] < num_dates]

if problem_ts:
    print(f"\n[PROBLEM TIMESTAMPS]")
    for ts, count in problem_ts[:10]:  # Show first 10
        dates_missing = num_dates - count
        print(f"  {ts}: {count}/{num_dates} available (missing {dates_missing} dates)")
    if len(problem_ts) > 10:
        print(f"  ... and {len(problem_ts) - 10} more")

# ============================================================================
# CREATE VISUALIZATION
# ============================================================================

fig, ax = plt.subplots(figsize=(16, 6), dpi=300)

# Color based on availability
colors = []
for av in availability:
    if av == num_dates:
        colors.append('green')  # All dates available
    elif av >= num_dates * 0.75:
        colors.append('lightgreen')  # 75%+
    elif av >= num_dates * 0.5:
        colors.append('yellow')  # 50%+
    elif av > 0:
        colors.append('orange')  # Partial
    else:
        colors.append('red')  # None

bars = ax.bar(range(len(timestamps_sorted)), availability, 
              color=colors, edgecolor='black', alpha=0.85, linewidth=0.5)

# Add value labels on bars
for i, (bar, count) in enumerate(zip(bars, availability)):
    if count > 0:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height/2,
                f'{count}', ha='center', va='center', fontsize=7, fontweight='bold', color='black')

ax.set_xlabel('Bihrly Timestamp (UTC)', fontsize=12, fontweight='bold')
ax.set_ylabel(f'File Count (Max: {num_dates} dates)', fontsize=12, fontweight='bold')
ax.set_title(f'Full-Year File Availability by Timestamp\n{num_dates} dates analyzed, {len(timestamps_sorted)} timestamps',
             fontsize=13, fontweight='bold')
ax.set_xticks(range(len(timestamps_sorted)))
ax.set_xticklabels(timestamps_sorted, rotation=45, ha='right', fontsize=9)
ax.set_ylim([0, num_dates + 0.5])

# Add horizontal line at max
ax.axhline(num_dates, color='darkgreen', linestyle='--', linewidth=1.5, alpha=0.6, label=f'Complete ({num_dates} dates)')
if num_dates >= 2:
    ax.axhline(num_dates - 1, color='lightgreen', linestyle=':', linewidth=1, alpha=0.4, label=f'Missing 1 ({num_dates-1} dates)')

ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.legend(loc='lower right', fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
print(f"\n[SUCCESS] Plot saved: {OUTPUT_PNG}")
plt.show()

# ============================================================================
# EXPORT SUMMARY TABLE
# ============================================================================

summary_df = pd.DataFrame({
    'timestamp': timestamps_sorted,
    'file_count': availability,
    'availability_%': [f"{pct:.1f}" for pct in availability_pct],
    'expected': [num_dates] * len(timestamps_sorted),
    'missing_dates': [num_dates - count for count in availability]
})

summary_csv = RESULTS_DIR / "file_availability_full_year.csv"
summary_df.to_csv(summary_csv, index=False)
print(f"[SUCCESS] Summary saved: {summary_csv}")
