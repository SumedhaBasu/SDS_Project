"""
Generate Yearly Availability Plot from file_availability_report.json
Creates a similar visualization to plot_yearly_availability.png using report data
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime, timedelta
import numpy as np

def get_all_timestamps():
    """Generate all 48 expected timestamps (30-minute intervals)."""
    timestamps = []
    for hour in range(24):
        for minute in [15, 45]:
            timestamps.append(f"{hour:02d}{minute:02d}")
    return sorted(timestamps)

def load_availability_data(json_file):
    """Load availability data from JSON report."""
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

def build_availability_matrix(report_data):
    """
    Build a 365x48 availability matrix from report data.
    Returns: (availability_matrix, total_files)
    """
    all_timestamps = get_all_timestamps()
    availability_matrix = {}
    total_files = 0
    
    start_date = datetime.strptime(report_data['start_date'], "%d%b%Y")
    
    # Iterate through each day
    days_with_data = report_data.get('days_with_data', {})
    
    for day_offset in range(report_data['date_range_days']):
        current_date = start_date + timedelta(days=day_offset)
        date_key = current_date.strftime("%d%b%Y").upper()
        
        # Get available times for this day
        available_times = set()
        if date_key in days_with_data:
            available_times = set(days_with_data[date_key].get('times', []))
            total_files += days_with_data[date_key].get('count', 0)
        
        # Map availability to matrix indices (0-47 for 48 timestamps)
        for ts_idx, ts in enumerate(all_timestamps):
            is_available = 1 if ts in available_times else 0
            availability_matrix[(day_offset, ts_idx)] = is_available
    
    return availability_matrix, total_files

def plot_yearly_availability(availability_matrix, total_files, start_date_str, output_file="plot_yearly_availability_from_report.png"):
    """Plot 365 days x 48 timestamps with ±Y axis split (AM/PM)."""
    all_timestamps = get_all_timestamps()
    
    # Create figure with custom scaling
    fig, ax = plt.subplots(figsize=(28, 14))
    
    # Box dimensions
    box_size_x = 1.0  # Width per day
    am_box_height = 0.4  # Height per AM timestamp
    pm_box_height = 0.4  # Height per PM timestamp
    
    # Plot AM timestamps (+Y axis)
    for day in range(365):
        for ts_idx in range(24):  # AM: indices 0-23
            color = '#2ca02c' if availability_matrix.get((day, ts_idx), 0) == 1 else '#d62728'
            
            # Position: +Y above x-axis
            y_pos = ts_idx * am_box_height
            rect = patches.Rectangle((day * box_size_x, y_pos), box_size_x, am_box_height,
                                     linewidth=0.2, edgecolor='black', facecolor=color, alpha=0.9)
            ax.add_patch(rect)
    
    # Plot PM timestamps (-Y axis)
    for day in range(365):
        for ts_idx in range(24, 48):  # PM: indices 24-47
            color = '#2ca02c' if availability_matrix.get((day, ts_idx), 0) == 1 else '#d62728'
            
            # Position: -Y below x-axis (negative)
            pm_idx = ts_idx - 24
            y_pos = -(pm_idx + 1) * pm_box_height  # Negative to go below
            rect = patches.Rectangle((day * box_size_x, y_pos), box_size_x, -pm_box_height,
                                     linewidth=0.2, edgecolor='black', facecolor=color, alpha=0.9)
            ax.add_patch(rect)
    
    # Set axis limits
    ax.set_xlim(0, 365 * box_size_x)
    ax.set_ylim(-24 * pm_box_height - 1, 24 * am_box_height + 1)
    
    # X-axis: All 365 dates
    start_dt = datetime.strptime(start_date_str, "%d%b%Y")
    all_dates = []
    for day in range(365):
        date_obj = start_dt + timedelta(days=day)
        all_dates.append(date_obj.strftime("%d%b"))
    
    # Show every 7th date to avoid overcrowding
    date_ticks = [d * box_size_x for d in range(0, 365, 7)]
    date_labels = [all_dates[d] for d in range(0, 365, 7)]
    
    ax.set_xticks(date_ticks)
    ax.set_xticklabels(date_labels, fontsize=8, rotation=45, ha='right')
    
    # Y-axis: Time labels
    am_labels = [f"{int(ts[:2]):02d}:{ts[2:]}" for ts in all_timestamps[:24]]
    pm_labels = [f"{int(ts[:2]):02d}:{ts[2:]}" for ts in all_timestamps[24:]]
    
    # Set y-axis ticks
    am_ticks = [i * am_box_height + am_box_height/2 for i in range(24)]
    pm_ticks = [-(i + 1) * pm_box_height + pm_box_height/2 for i in range(24)]
    
    all_ticks = am_ticks + pm_ticks
    all_labels = am_labels + pm_labels
    
    ax.set_yticks(all_ticks)
    ax.set_yticklabels(all_labels, fontsize=7)
    
    # Add horizontal line at y=0 (AM/PM separator)
    ax.axhline(y=0, color='black', linewidth=2, linestyle='-', alpha=0.8)
    
    # Labels and title
    year = start_dt.year
    ax.set_xlabel("Date", fontsize=12, fontweight="bold")
    ax.set_ylabel("Time Slots\n(+Y: AM | -Y: PM)", fontsize=12, fontweight="bold")
    ax.set_title(f"Yearly Data Availability - {year}\n(Green=Available, Red=Missing) | Total Files: {total_files:,}", 
                 fontsize=14, fontweight="bold")
    
    # Grid
    ax.grid(True, alpha=0.1, axis='x', linestyle='--')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ca02c', edgecolor='black', label='Data Available'),
        Patch(facecolor='#d62728', edgecolor='black', label='Data Missing')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=11, framealpha=0.95)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"✓ Yearly availability plot saved: {output_file}")
    plt.close()

def generate_statistics(availability_matrix, report_data):
    """Generate summary statistics."""
    all_timestamps = get_all_timestamps()
    
    # Count available and missing
    total_available = sum(1 for v in availability_matrix.values() if v == 1)
    total_missing = sum(1 for v in availability_matrix.values() if v == 0)
    total_slots = total_available + total_missing
    
    # Per-timestamp statistics
    timestamp_stats = {}
    for ts_idx, ts in enumerate(all_timestamps):
        available = sum(1 for day in range(365) if availability_matrix.get((day, ts_idx), 0) == 1)
        timestamp_stats[ts] = {
            'available_days': available,
            'missing_days': 365 - available,
            'availability_pct': (available / 365) * 100
        }
    
    # Find worst performing timestamps
    worst_timestamps = sorted(timestamp_stats.items(), 
                             key=lambda x: x[1]['availability_pct'])[:10]
    
    return {
        'total_available': total_available,
        'total_missing': total_missing,
        'total_slots': total_slots,
        'availability_percentage': (total_available / total_slots) * 100,
        'worst_10_timestamps': {ts: stats for ts, stats in worst_timestamps},
        'report_summary': report_data.get('summary', {})
    }

# Main execution
if __name__ == "__main__":
    print("\n" + "="*80)
    print("GENERATE YEARLY AVAILABILITY PLOT FROM REPORT DATA")
    print("="*80)
    
    # Load data
    json_file = r'c:\Users\basus\Downloads\mdapi\file_availability_report.json'
    print(f"\n[1/3] Loading data from: {json_file}")
    report_data = load_availability_data(json_file)
    
    # Build matrix
    print("[2/3] Building availability matrix...")
    availability_matrix, total_files = build_availability_matrix(report_data)
    print(f"  ✓ Matrix built: 365 days × 48 timestamps")
    print(f"  ✓ Total files: {total_files:,}")
    
    # Generate plot
    print("[3/3] Generating visualization...")
    start_date = report_data['start_date']
    output_file = r'c:\Users\basus\Downloads\mdapi\plot_yearly_availability_from_report.png'
    plot_yearly_availability(availability_matrix, total_files, start_date, output_file)
    
    # Generate statistics
    print("\nGenerating statistics...")
    stats = generate_statistics(availability_matrix, report_data)
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"\nDate Range: {report_data['start_date']} to {report_data['end_date']}")
    print(f"Total Slots (365 × 48): {stats['total_slots']:,}")
    print(f"Available Slots: {stats['total_available']:,}")
    print(f"Missing Slots: {stats['total_missing']:,}")
    print(f"Overall Availability: {stats['availability_percentage']:.2f}%")
    
    if 'summary' in report_data:
        summary = report_data['summary']
        print(f"\nComplete Days: {summary.get('days_with_complete_data', 0)}")
        print(f"Partial Days: {summary.get('days_with_partial_data', 0)}")
        print(f"Missing Days: {summary.get('days_without_data', 0)}")
        print(f"Report Completeness: {summary.get('completeness_percentage', 0)}%")
    
    print(f"\n10 Worst Performing Time Slots:")
    for ts, stats_ts in stats['worst_10_timestamps'].items():
        print(f"  {int(ts[:2]):02d}:{ts[2:]} - {stats_ts['availability_pct']:.1f}% available ({stats_ts['available_days']}/365 days)")
    
    print("\n" + "="*80)
