"""
Six Sigma-style Reliability Analysis on 30-minute Timestamp Intervals
Analyzes data availability and calculates Six Sigma metrics (DPMO, Sigma Level)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

def generate_expected_timestamps():
    """Generate all expected 30-minute interval timestamps in a day (00:15 to 23:45)"""
    timestamps = []
    for hour in range(24):
        for minute in [15, 45]:
            timestamps.append(f"{hour:02d}{minute:02d}")
    return sorted(timestamps)

def analyze_csv_reliability(csv_file):
    """Perform Six Sigma reliability analysis on timestamp intervals"""
    
    # Read CSV
    df = pd.read_csv(csv_file)
    
    # Convert timestamp to standardized format
    df['timestamp_str'] = df['timestamp'].astype(str).str.zfill(4)
    
    # Expected timestamps per day
    expected_timestamps = generate_expected_timestamps()
    total_expected_per_day = len(expected_timestamps)  # 48 timestamps
    
    # Group by date
    results = []
    summary_stats = {
        'total_days': 0,
        'total_expected_slots': 0,
        'total_actual_slots': 0,
        'total_missing_slots': 0,
        'overall_availability': 0.0,
        'defects': 0,
        'defect_opportunities': 0,
        'dpmo': 0.0,
        'sigma_level': 0.0,
        'dates_with_missing': []
    }
    
    dates = df['date'].unique()
    
    for date in sorted(dates):
        date_df = df[df['date'] == date]
        actual_timestamps = set(date_df['timestamp_str'].values)
        expected_set = set(expected_timestamps)
        
        # Missing timestamps
        missing = expected_set - actual_timestamps
        available = expected_set & actual_timestamps
        
        availability_pct = (len(available) / total_expected_per_day) * 100
        defects = len(missing)  # Missing slots = defects
        
        summary_stats['total_days'] += 1
        summary_stats['total_expected_slots'] += total_expected_per_day
        summary_stats['total_actual_slots'] += len(available)
        summary_stats['total_missing_slots'] += defects
        summary_stats['defects'] += defects
        
        # Track dates with missing data
        if missing:
            summary_stats['dates_with_missing'].append({
                'date': date,
                'missing_count': len(missing),
                'missing_timestamps': sorted(list(missing))
            })
        
        results.append({
            'date': date,
            'expected_slots': total_expected_per_day,
            'actual_slots': len(available),
            'missing_slots': defects,
            'availability_pct': availability_pct,
            'missing_timestamps': ','.join(sorted(list(missing))) if missing else 'None'
        })
    
    # Calculate Six Sigma Metrics
    # DPMO = (Defects / Opportunities) * 1,000,000
    summary_stats['defect_opportunities'] = summary_stats['total_expected_slots']
    
    if summary_stats['defect_opportunities'] > 0:
        summary_stats['dpmo'] = (summary_stats['defects'] / summary_stats['defect_opportunities']) * 1_000_000
        summary_stats['overall_availability'] = (summary_stats['total_actual_slots'] / summary_stats['total_expected_slots']) * 100
        
        # Calculate Sigma Level from DPMO
        # Using approximation: Sigma = NORMSINV(1 - DPMO/1000000) + 1.5
        # More practical: lookup table or function
        summary_stats['sigma_level'] = calculate_sigma_level(summary_stats['dpmo'])
    
    return pd.DataFrame(results), summary_stats

def calculate_sigma_level(dpmo):
    """
    Calculate Six Sigma level from DPMO
    Using statistical conversion: Sigma = NORMSINV(1 - DPMO/1,000,000) + 1.5
    The +1.5 is the shift assumption (long-term vs short-term)
    """
    from scipy.stats import norm
    
    if dpmo >= 1_000_000:
        return 0.0
    
    # Probability of conformance
    p_conform = 1 - (dpmo / 1_000_000)
    
    # Convert to z-score
    if p_conform <= 0 or p_conform >= 1:
        return 0.0
    
    z_score = norm.ppf(p_conform)
    
    # Add 1.5 for long-term shift
    sigma_level = z_score + 1.5
    
    return max(0, sigma_level)

def interpret_sigma_level(sigma):
    """Provide interpretation of sigma level"""
    if sigma >= 6:
        return "World-class (≥6 sigma): < 3.4 DPMO"
    elif sigma >= 5:
        return "Excellent (5-6 sigma): 233 - 3.4 DPMO"
    elif sigma >= 4:
        return "Good (4-5 sigma): 6,210 - 233 DPMO"
    elif sigma >= 3:
        return "Average (3-4 sigma): 66,807 - 6,210 DPMO"
    else:
        return "Poor (<3 sigma): > 66,807 DPMO"

# Main analysis
print("=" * 80)
print("SIX SIGMA RELIABILITY ANALYSIS: 30-MINUTE TIMESTAMP INTERVALS")
print("=" * 80)

csv_file = r'c:\Users\basus\Downloads\mdapi\availability_full_year.csv'

# Run analysis
daily_results, summary = analyze_csv_reliability(csv_file)

# Display summary statistics
print(f"\n{'SUMMARY STATISTICS':^80}")
print("-" * 80)
print(f"Analysis Period: {daily_results['date'].iloc[0]} to {daily_results['date'].iloc[-1]}")
print(f"Total Days Analyzed: {summary['total_days']}")
print(f"Expected Slots (30-min intervals): {summary['total_expected_slots']} ({summary['total_days']} days × 48 slots/day)")
print(f"Actual Slots Present: {summary['total_actual_slots']}")
print(f"Missing Slots (Defects): {summary['total_missing_slots']}")
print(f"\nOVERALL AVAILABILITY: {summary['overall_availability']:.2f}%")
print(f"\nDEFECT RATE: {(summary['defects'] / summary['defect_opportunities']) * 100:.4f}%")
print(f"DPMO (Defects Per Million Opportunities): {summary['dpmo']:,.1f}")
print(f"SIGMA LEVEL: {summary['sigma_level']:.2f}σ")
print(f"INTERPRETATION: {interpret_sigma_level(summary['sigma_level'])}")

# Display daily breakdown
print(f"\n{'DAILY BREAKDOWN':^80}")
print("-" * 80)
print(daily_results.to_string(index=False))

# Dates with missing data
print(f"\n{'DATES WITH MISSING TIMESTAMPS':^80}")
print("-" * 80)
if summary['dates_with_missing']:
    for entry in summary['dates_with_missing']:
        print(f"\n{entry['date']}: {entry['missing_count']} missing slot(s)")
        print(f"  Missing timestamps: {', '.join(entry['missing_timestamps'])}")
else:
    print("✓ No missing timestamps - all expected slots present!")

# Generate output files
# 1. Daily results CSV
daily_csv_output = r'c:\Users\basus\Downloads\mdapi\six_sigma_daily_reliability.csv'
daily_results.to_csv(daily_csv_output, index=False)
print(f"\n✓ Saved daily results: {daily_csv_output}")

# 2. Summary JSON
summary_json_output = r'c:\Users\basus\Downloads\mdapi\six_sigma_reliability_summary.json'
summary_export = {
    'analysis_date': datetime.now().isoformat(),
    'period': f"{daily_results['date'].iloc[0]} to {daily_results['date'].iloc[-1]}",
    'total_days': summary['total_days'],
    'expected_total_slots': summary['total_expected_slots'],
    'actual_total_slots': summary['total_actual_slots'],
    'missing_slots': summary['total_missing_slots'],
    'overall_availability_pct': round(summary['overall_availability'], 2),
    'defect_rate_pct': round((summary['defects'] / summary['defect_opportunities']) * 100, 4),
    'dpmo': round(summary['dpmo'], 1),
    'sigma_level': round(summary['sigma_level'], 2),
    'sigma_interpretation': interpret_sigma_level(summary['sigma_level']),
    'dates_with_missing_count': len(summary['dates_with_missing']),
    'dates_with_missing': summary['dates_with_missing']
}

with open(summary_json_output, 'w') as f:
    json.dump(summary_export, f, indent=2)
print(f"✓ Saved summary report: {summary_json_output}")

print("\n" + "=" * 80)
