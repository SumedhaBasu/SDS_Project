"""
Six Sigma Reliability Analysis - Interval Level Visualization
Creates comprehensive plots showing performance zones and interval patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import json

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)

# Load data
daily_results = pd.read_csv(r'c:\Users\basus\Downloads\mdapi\six_sigma_daily_reliability.csv')

with open(r'c:\Users\basus\Downloads\mdapi\six_sigma_reliability_summary.json', 'r') as f:
    summary = json.load(f)

# Create figure with subplots
fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

# ========== PLOT 1: Six Sigma Level Gauge ==========
ax1 = fig.add_subplot(gs[0, 0])

sigma_levels = [1, 2, 3, 4, 5, 6]
sigma_colors = ['#d73027', '#fc8d59', '#fee090', '#91bfdb', '#4575b4', '#1a9850']
sigma_labels = ['Poor\n(1σ)', 'Weak\n(2σ)', 'Average\n(3σ)', 'Good\n(4σ)', 'Excellent\n(5σ)', 'World-Class\n(6σ)']

bars = ax1.barh(sigma_levels, [1]*6, color=sigma_colors, edgecolor='black', linewidth=2)

# Highlight current level
current_sigma = summary['sigma_level']
ax1.axvline(current_sigma, color='red', linestyle='--', linewidth=3, label=f'Current: {current_sigma:.2f}σ')

ax1.set_yticks(sigma_levels)
ax1.set_yticklabels(sigma_labels)
ax1.set_xlabel('Sigma Level', fontsize=11, fontweight='bold')
ax1.set_title('Current Performance Zone', fontsize=13, fontweight='bold')
ax1.set_xlim(0, 6.5)
ax1.legend(loc='lower right', fontsize=10)
ax1.grid(axis='x', alpha=0.3)

# ========== PLOT 2: Performance Metrics ==========
ax2 = fig.add_subplot(gs[0, 1])

metrics = ['Availability', 'Defect Rate', 'DPMO\n(÷100k)', 'Sigma\nLevel']
values = [
    summary['overall_availability_pct'],
    100 - summary['overall_availability_pct'],
    summary['dpmo'] / 100000,
    summary['sigma_level'] * 20  # Scale for visibility
]
colors_metrics = ['#2ecc71', '#e74c3c', '#e67e22', '#3498db']

bars = ax2.bar(metrics, values, color=colors_metrics, edgecolor='black', linewidth=1.5, alpha=0.8)

# Add value labels on bars
for i, (bar, val) in enumerate(zip(bars, values)):
    if i == 2:
        label = f'{val:.1f}k'
    elif i == 3:
        label = f'{summary["sigma_level"]:.2f}σ'
    else:
        label = f'{val:.1f}%'
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, label,
             ha='center', va='bottom', fontweight='bold', fontsize=10)

ax2.set_ylabel('Value', fontsize=11, fontweight='bold')
ax2.set_title('Key Performance Indicators', fontsize=13, fontweight='bold')
ax2.set_ylim(0, max(values) * 1.15)
ax2.grid(axis='y', alpha=0.3)

# ========== PLOT 3: Daily Availability Distribution ==========
ax3 = fig.add_subplot(gs[1, 0])

availability_data = daily_results['availability_pct'].values
ax3.hist(availability_data, bins=15, color='#3498db', edgecolor='black', linewidth=1.2, alpha=0.7)

# Add mean and std lines
mean_avail = availability_data.mean()
std_avail = availability_data.std()
ax3.axvline(mean_avail, color='red', linestyle='--', linewidth=2.5, label=f'Mean: {mean_avail:.1f}%')
ax3.axvline(mean_avail - std_avail, color='orange', linestyle=':', linewidth=2, label=f'±1σ: {mean_avail-std_avail:.1f}%')
ax3.axvline(mean_avail + std_avail, color='orange', linestyle=':', linewidth=2)

ax3.set_xlabel('Daily Availability (%)', fontsize=11, fontweight='bold')
ax3.set_ylabel('Frequency (Days)', fontsize=11, fontweight='bold')
ax3.set_title('Distribution of Daily Availability', fontsize=13, fontweight='bold')
ax3.legend(fontsize=9)
ax3.grid(axis='y', alpha=0.3)

# ========== PLOT 4: Time Interval Analysis ==========
ax4 = fig.add_subplot(gs[1, 1])

# Extract missing timestamps and count by interval
all_missing = []
for entry in summary['dates_with_missing']:
    all_missing.extend(entry['missing_timestamps'])

# Group by hour intervals
hour_bins = {
    '00:00-02:59': 0, '03:00-05:59': 0, '06:00-08:59': 0, '09:00-11:59': 0,
    '12:00-14:59': 0, '15:00-17:59': 0, '18:00-20:59': 0, '21:00-23:59': 0
}

for ts in all_missing:
    hour = int(ts[:2])
    if hour < 3:
        hour_bins['00:00-02:59'] += 1
    elif hour < 6:
        hour_bins['03:00-05:59'] += 1
    elif hour < 9:
        hour_bins['06:00-08:59'] += 1
    elif hour < 12:
        hour_bins['09:00-11:59'] += 1
    elif hour < 15:
        hour_bins['12:00-14:59'] += 1
    elif hour < 18:
        hour_bins['15:00-17:59'] += 1
    elif hour < 21:
        hour_bins['18:00-20:59'] += 1
    else:
        hour_bins['21:00-23:59'] += 1

intervals = list(hour_bins.keys())
missing_counts = list(hour_bins.values())
colors_interval = ['#e74c3c' if x > np.mean(missing_counts) else '#3498db' for x in missing_counts]

bars = ax4.bar(intervals, missing_counts, color=colors_interval, edgecolor='black', linewidth=1.5, alpha=0.8)

# Add value labels
for bar, val in zip(bars, missing_counts):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, str(val),
             ha='center', va='bottom', fontweight='bold', fontsize=9)

ax4.axhline(np.mean(missing_counts), color='green', linestyle='--', linewidth=2, label='Average', alpha=0.7)
ax4.set_ylabel('Missing Slot Count', fontsize=11, fontweight='bold')
ax4.set_xlabel('Time Interval (24-hour)', fontsize=11, fontweight='bold')
ax4.set_title('Missing Data Distribution by Time Interval', fontsize=13, fontweight='bold')
ax4.tick_params(axis='x', rotation=45)
ax4.legend(fontsize=9)
ax4.grid(axis='y', alpha=0.3)

# ========== PLOT 5: Performance Zones Categorization ==========
ax5 = fig.add_subplot(gs[2, :])

# Categorize dates into performance zones
availability_zones = {
    'Excellent (95-100%)': [],
    'Good (85-94%)': [],
    'Acceptable (75-84%)': [],
    'Poor (65-74%)': [],
    'Critical (<65%)': []
}

for _, row in daily_results.iterrows():
    avail = row['availability_pct']
    if avail >= 95:
        availability_zones['Excellent (95-100%)'].append(row['date'])
    elif avail >= 85:
        availability_zones['Good (85-94%)'].append(row['date'])
    elif avail >= 75:
        availability_zones['Acceptable (75-84%)'].append(row['date'])
    elif avail >= 65:
        availability_zones['Poor (65-74%)'].append(row['date'])
    else:
        availability_zones['Critical (<65%)'].append(row['date'])

# Create summary
zone_colors = ['#2ecc71', '#3498db', '#f39c12', '#e67e22', '#e74c3c']
zone_names = list(availability_zones.keys())
zone_counts = [len(dates) for dates in availability_zones.values()]

bars = ax5.bar(zone_names, zone_counts, color=zone_colors, edgecolor='black', linewidth=2, alpha=0.8)

# Add count labels and percentages
for bar, count, total in zip(bars, zone_counts, [sum(zone_counts)] * len(zone_counts)):
    pct = (count / total) * 100
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontweight='bold', fontsize=10)

ax5.set_ylabel('Number of Days', fontsize=11, fontweight='bold')
ax5.set_title('Days Categorized by Performance Zone', fontsize=13, fontweight='bold')
ax5.tick_params(axis='x', rotation=15)
ax5.grid(axis='y', alpha=0.3)

# Overall title
fig.suptitle(
    f'Six Sigma Reliability Analysis: Interval Level Performance Review\n' + 
    f'Period: {summary["period"]} | Current Sigma: {summary["sigma_level"]:.2f}σ ({summary["sigma_interpretation"]})',
    fontsize=16, fontweight='bold', y=0.995
)

plt.savefig(r'c:\Users\basus\Downloads\mdapi\six_sigma_interval_levels_plot.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Saved visualization: six_sigma_interval_levels_plot.png")

# ========== ADDITIONAL DETAILED INTERVAL ANALYSIS PLOT ==========
fig2, axes = plt.subplots(2, 2, figsize=(16, 10))

# Plot 1: Hourly missing data pattern
ax = axes[0, 0]
hourly_missing = {}
for ts in all_missing:
    hour = int(ts[:2])
    hourly_missing[hour] = hourly_missing.get(hour, 0) + 1

hours = list(range(24))
counts = [hourly_missing.get(h, 0) for h in hours]
colors_hourly = ['#e74c3c' if c > np.mean([x for x in counts if x > 0]) else '#3498db' for c in counts]

ax.bar(hours, counts, color=colors_hourly, edgecolor='black', linewidth=1, alpha=0.8)
ax.set_xlabel('Hour of Day', fontsize=11, fontweight='bold')
ax.set_ylabel('Missing Count', fontsize=11, fontweight='bold')
ax.set_title('Hourly Missing Data Pattern', fontsize=12, fontweight='bold')
ax.set_xticks(range(0, 24, 2))
ax.grid(axis='y', alpha=0.3)

# Plot 2: Monthly trend
ax = axes[0, 1]
monthly_data = daily_results.copy()
monthly_data['month'] = monthly_data['date'].str[-3:]
monthly_avail = monthly_data.groupby('month')['availability_pct'].agg(['mean', 'std', 'count'])
months = monthly_avail.index.tolist()
means = monthly_avail['mean'].values
stds = monthly_avail['std'].values

ax.errorbar(range(len(months)), means, yerr=stds, marker='o', linestyle='-', linewidth=2.5, 
            markersize=8, capsize=5, color='#2c3e50', ecolor='#e74c3c', label='Mean ± Std Dev')
ax.axhline(summary['overall_availability_pct'], color='green', linestyle='--', linewidth=2, 
           label=f'Overall Avg: {summary["overall_availability_pct"]:.1f}%', alpha=0.7)
ax.fill_between(range(len(months)), 85, 100, alpha=0.1, color='green', label='Target Zone')
ax.set_xticks(range(len(months)))
ax.set_xticklabels(months, rotation=45)
ax.set_ylabel('Availability (%)', fontsize=11, fontweight='bold')
ax.set_title('Monthly Availability Trend', fontsize=12, fontweight='bold')
ax.set_ylim(50, 105)
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)

# Plot 3: Missing vs Expected pie
ax = axes[1, 0]
sizes = [summary['actual_total_slots'], summary['missing_slots']]
labels = [f'Present\n{summary["actual_total_slots"]}\n({summary["overall_availability_pct"]:.1f}%)',
          f'Missing\n{summary["missing_slots"]}\n({100-summary["overall_availability_pct"]:.1f}%)']
colors_pie = ['#2ecc71', '#e74c3c']
explode = (0, 0.1)

ax.pie(sizes, explode=explode, labels=labels, colors=colors_pie, autopct='%1.1f%%',
       shadow=True, startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
ax.set_title('Overall Slot Distribution', fontsize=12, fontweight='bold')

# Plot 4: Performance Zone Summary Table
ax = axes[1, 1]
ax.axis('off')

table_data = []
for zone_name, dates in availability_zones.items():
    pct = (len(dates) / sum(zone_counts)) * 100
    table_data.append([zone_name.split('(')[0].strip(), len(dates), f'{pct:.1f}%'])

table = ax.table(cellText=table_data,
                colLabels=['Performance Zone', 'Days', 'Percentage'],
                cellLoc='center',
                loc='center',
                colWidths=[0.4, 0.2, 0.2])

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2.5)

# Color code the rows
zone_colors_table = ['#2ecc71', '#3498db', '#f39c12', '#e67e22', '#e74c3c']
for i in range(1, len(table_data) + 1):
    table[(i, 0)].set_facecolor(zone_colors_table[i-1])
    table[(i, 1)].set_facecolor(zone_colors_table[i-1])
    table[(i, 2)].set_facecolor(zone_colors_table[i-1])
    for j in range(3):
        table[(i, j)].set_text_props(weight='bold', color='white')

# Header styling
for j in range(3):
    table[(0, j)].set_facecolor('#2c3e50')
    table[(0, j)].set_text_props(weight='bold', color='white')

ax.set_title('Performance Zone Summary', fontsize=12, fontweight='bold', pad=20)

fig2.suptitle(
    f'Detailed Interval Level Analysis: Missing Data Patterns\n' +
    f'Total Missing Slots: {len(all_missing)} across {summary["dates_with_missing_count"]} days',
    fontsize=14, fontweight='bold', y=0.995
)

plt.tight_layout()
plt.savefig(r'c:\Users\basus\Downloads\mdapi\six_sigma_detailed_interval_analysis.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Saved detailed analysis: six_sigma_detailed_interval_analysis.png")

plt.show()

print("\n" + "="*80)
print("INTERVAL LEVEL REVIEW SUMMARY")
print("="*80)
print(f"\nPerformance Zone Distribution:")
for zone, dates in availability_zones.items():
    pct = (len(dates) / sum(zone_counts)) * 100
    print(f"  {zone}: {len(dates):3d} days ({pct:5.1f}%)")

print(f"\nTime Interval Analysis:")
for interval, count in hour_bins.items():
    pct = (count / len(all_missing)) * 100 if all_missing else 0
    status = "🔴 CRITICAL" if count > np.mean(list(hour_bins.values())) else "🟢 OK"
    print(f"  {interval}: {count:3d} missing slots ({pct:5.1f}%) {status}")

print("\n" + "="*80)
