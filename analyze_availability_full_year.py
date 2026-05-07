"""
Yearly Availability Analysis - Single visualization with ±Y axis split (AM/PM)
Scans E:\MOSDAC_LST\3RIMG_L2B_LST\2025\ and creates a 365-day x 48-timestamp grid.
X-axis: 365 days of the year
+Y-axis: AM timestamps (00:15 to 11:45)
-Y-axis: PM timestamps (12:15 to 23:45)
Colors: Green=available, Red=missing
Timestamps are at 15-minute and 45-minute intervals (0015, 0045, 0115, 0145, ... 2315, 2345)
"""

import os
import json
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Configuration
SOURCE_BASE = Path("E:\\MOSDAC_LST\\3RIMG_L2B_LST\\2025")
YEAR = 2025
EXPECTED_FILES_PER_DAY = 48  # 30-min intervals

# Month names for formatting
MONTH_NAMES = {
    1: "JAN", 2: "FEB", 3: "MAR", 4: "APR", 5: "MAY", 6: "JUN",
    7: "JUL", 8: "AUG", 9: "SEP", 10: "OCT", 11: "NOV", 12: "DEC"
}


def get_all_timestamps():
    """Get all 48 timestamps for the day (15-min and 45-min intervals)."""
    timestamps = []
    for hour in range(24):
        timestamps.append(f"{hour:02d}15")  # 15 minutes
        timestamps.append(f"{hour:02d}45")  # 45 minutes
    return timestamps


def scan_year_data():
    """Scan all date folders and extract availability data."""
    # Dictionary: (day_of_year, timestamp_idx) -> 1 if available, 0 if missing
    availability_matrix = {}
    total_files = 0
    
    all_timestamps = get_all_timestamps()
    
    if not SOURCE_BASE.exists():
        print(f"❌ Source directory not found: {SOURCE_BASE}")
        return availability_matrix, 0
    
    # Initialize matrix with all zeros (missing)
    for day in range(365):
        for ts_idx in range(48):
            availability_matrix[(day, ts_idx)] = 0
    
    # Scan all DDMMM folders
    for date_folder in sorted(SOURCE_BASE.iterdir()):
        if not date_folder.is_dir():
            continue
        
        folder_name = date_folder.name  # e.g., "01MAY", "15JUL"
        h5_files = list(date_folder.glob("*.h5"))
        
        if not h5_files:
            continue
        
        try:
            # Parse date from folder name to get day of year
            # Folder format: DDMMM (e.g., "01JAN")
            date_str = f"{folder_name}2025"  # Add year
            date_obj = datetime.strptime(date_str, "%d%b%Y")
            day_of_year = date_obj.timetuple().tm_yday - 1  # 0-indexed
            
            # Process each file to get timestamp
            for h5_file in h5_files:
                filename = h5_file.stem  # Remove .h5
                # Extract timestamp from filename (format: 3RIMG_DDMMMYYYY_HHMM_...)
                parts = filename.split("_")
                if len(parts) >= 3:
                    timestamp = parts[2]  # HHMM
                    try:
                        ts_idx = all_timestamps.index(timestamp)
                        availability_matrix[(day_of_year, ts_idx)] = 1
                        total_files += 1
                    except ValueError:
                        continue
        except ValueError:
            continue
    return availability_matrix, total_files


def export_to_json(availability_matrix, total_files):
    """Export availability statistics to JSON."""
    all_timestamps = get_all_timestamps()
    
    # Calculate statistics per timestamp
    timestamp_stats = {}
    for ts_idx, ts in enumerate(all_timestamps):
        available_count = 0
        for day in range(365):
            if availability_matrix.get((day, ts_idx), 0) == 1:
                available_count += 1
        
        missing_count = 365 - available_count
        availability_pct = (available_count / 365 * 100) if 365 > 0 else 0
        
        timestamp_stats[ts] = {
            "available_count": available_count,
            "missing_count": missing_count,
            "total_expected": 365,
            "availability_percentage": round(availability_pct, 2)
        }
    
    # Summary statistics
    summary = {
        "year": 2025,
        "total_files_found": total_files,
        "total_expected_files": 365 * 48,
        "total_available": total_files,
        "total_missing": (365 * 48) - total_files,
        "overall_availability_percentage": round((total_files / (365 * 48) * 100), 2),
        "timestamps": timestamp_stats
    }
    
    # Export to JSON
    json_file = Path("c:/Users/basus/Downloads/mdapi/availability_statistics.json")
    with open(json_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"✓ JSON exported: {json_file}")
    return json_file


def plot_yearly_availability(availability_matrix, total_files):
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
    all_dates = []
    for day in range(365):
        date_obj = datetime(2025, 1, 1) + timedelta(days=day)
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
    ax.set_xlabel("Date (2025)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Time Slots\n(+Y: AM | -Y: PM)", fontsize=12, fontweight="bold")
    ax.set_title(f"Yearly Data Availability - 2025\n(Green=Available, Red=Missing) | Total Files: {total_files:,}", 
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
    plt.savefig("c:/Users/basus/Downloads/mdapi/plot_yearly_availability.png", dpi=300, bbox_inches="tight")
    print("✓ Yearly availability plot saved: plot_yearly_availability.png")
    plt.close()


def main():
    """Run analysis."""
    print("\n" + "="*70)
    print("YEARLY DATA AVAILABILITY ANALYSIS - 2025")
    print("="*70 + "\n")
    
    print("[1/2] Scanning data and generating visualization...")
    availability_matrix, total_files = scan_year_data()
    
    if not availability_matrix:
        print("⚠️  No files found. Check SOURCE_BASE path.")
        return
    
    print(f"  ✓ Found {total_files} files")
    
    plot_yearly_availability(availability_matrix, total_files)
    
    print("\n[2/2] Exporting statistics to JSON...")
    export_to_json(availability_matrix, total_files)
    
    print("\n" + "="*70)
    print("✓ ANALYSIS COMPLETE")
    print("="*70)
    print("\nGenerated files:")
    print("  📊 plot_yearly_availability.png")
    print("  📄 availability_statistics.json")
    print("\n")


if __name__ == "__main__":
    main()
