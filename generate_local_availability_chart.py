"""
Generate AM/PM Availability Chart from Local MOSDAC Files

Scans a local directory for INSAT-3DR LST files and generates an AM/PM 
availability visualization for the entire year.

File Format: 3RIMG_DDMMMYYYY_HHMM_L2B_LST_V01R00.h5
- DDMMMYYYY: Date (e.g., 01JAN2024)
- HHMM: Time (e.g., 0015)

Usage:
    python generate_local_availability_chart.py E:\MOSDAC_LST
"""

import sys
import re
import json
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


class LocalFileAvailabilityAnalyzer:
    """Analyzes file availability from local directory."""
    
    # Extracting Date and time from filename
    # Example: 3RIMG_01JAN2024_0015_L2B_LST_V01R00.h5
    FILE_PATTERN = r'_(\d{2}[A-Z]{3}\d{4})_(\d{4})_'
    EXPECTED_FILES_PER_DAY = 48
    
    def __init__(self):
        self.files_by_date = defaultdict(list)
        self.parsed_files = []
    
    def parse_filename(self, filename: str) -> Optional[Tuple[str, str, datetime]]:
        """
        Parse filename to extract date and time.
        
        Args:
            filename: Name of the file
            
        Returns:
            Tuple of (date_str, time_str, datetime_obj) or None if parsing fails
        """
        match = re.search(self.FILE_PATTERN, filename)
        if not match:
            return None
        
        date_str = match.group(1)  # e.g., "01JAN2024"
        time_str = match.group(2)  # e.g., "0015"
        
        try:
            # Parse date: DDMMMYYYY format
            datetime_obj = datetime.strptime(f"{date_str}{time_str}", "%d%b%Y%H%M")
            return date_str, time_str, datetime_obj
        except ValueError:
            return None
    
    def scan_directory(self, directory_path: str) -> Tuple[int, int]:
        """
        Scan local directory for LST files (recursive).
        
        Args:
            directory_path: Path to directory containing LST files
            
        Returns:
            Tuple of (total_files, successfully_parsed)
        """
        dir_path = Path(directory_path)
        
        if not dir_path.exists():
            print(f"[ERROR] Directory not found: {directory_path}")
            return 0, 0
        
        if not dir_path.is_dir():
            print(f"[ERROR] Not a directory: {directory_path}")
            return 0, 0
        
        print(f"\n[INFO] Scanning directory (recursive): {directory_path}")
        
        # Find all .h5 files recursively (DDMMM folder structure)
        h5_files = list(dir_path.glob("**/*.h5"))
        print(f"[INFO] Found {len(h5_files):,} .h5 files")
        
        parsed_count = 0
        failed_count = 0
        
        for i, filepath in enumerate(sorted(h5_files)):
            filename = filepath.name
            
            parsed = self.parse_filename(filename)
            
            if parsed:
                date_str, time_str, datetime_obj = parsed
                self.files_by_date[date_str].append({
                    'filename': filename,
                    'date': date_str,
                    'time': time_str,
                    'datetime': datetime_obj,
                    'path': str(filepath),
                    'size_mb': filepath.stat().st_size / (1024 * 1024)
                })
                self.parsed_files.append({
                    'filename': filename,
                    'date': date_str,
                    'time': time_str,
                    'datetime': datetime_obj
                })
                parsed_count += 1
            else:
                failed_count += 1
            
            if (i + 1) % 500 == 0:
                print(f"[INFO] Scanned {i + 1}/{len(h5_files)} files...", end='\r')
        
        print(f"\n[SUCCESS] Parsed {parsed_count:,}/{len(h5_files):,} files")
        if failed_count > 0:
            print(f"[WARNING] {failed_count:,} files could not be parsed")
        
        return len(h5_files), parsed_count
    
    def filter_by_date_range(self, start_date: str, end_date: str) -> Dict:
        """
        Filter files within a specified date range.
        
        Args:
            start_date: Start date in format "DDMMMYYYY" (e.g., "01JAN2024")
            end_date: End date in format "DDMMMYYYY" (e.g., "31DEC2024")
            
        Returns:
            Dictionary with filtered results and statistics
        """
        try:
            start_dt = datetime.strptime(start_date, "%d%b%Y")
            end_dt = datetime.strptime(end_date, "%d%b%Y")
        except ValueError:
            raise ValueError("Date format must be DDMMMYYYY (e.g., 01JAN2024)")
        
        if start_dt > end_dt:
            raise ValueError("Start date cannot be after end date")
        
        # Generate expected dates in range
        expected_dates = []
        current = start_dt
        while current <= end_dt:
            date_str = current.strftime("%d%b%Y").upper()
            expected_dates.append(date_str)
            current += timedelta(days=1)
        
        # Analyze files in range
        results = {
            'start_date': start_date,
            'end_date': end_date,
            'date_range_days': len(expected_dates),
            'days_with_data': {},
            'incomplete_days': [],
            'missing_days': [],
            'complete_days': [],
            'total_files': 0,
            'summary': {}
        }
        
        for date_str in expected_dates:
            file_count = len(self.files_by_date.get(date_str, []))
            missing_times_count = len(self.get_missing_times(date_str))
            results['total_files'] += file_count
            
            if file_count == 0:
                results['missing_days'].append(date_str)
            elif file_count < self.EXPECTED_FILES_PER_DAY:
                results['incomplete_days'].append({
                    'date': date_str,
                    'file_count': file_count,
                    'missing': missing_times_count
                })
            else:
                results['complete_days'].append(date_str)
            
            if file_count > 0:
                results['days_with_data'][date_str] = {
                    'count': file_count,
                    'times': sorted([f['time'] for f in self.files_by_date[date_str]])
                }
        
        # Summary statistics
        results['summary'] = {
            'total_days_in_range': len(expected_dates),
            'days_with_complete_data': len(results['complete_days']),
            'days_with_partial_data': len(results['incomplete_days']),
            'days_without_data': len(results['missing_days']),
            'total_files_in_range': results['total_files'],
            'expected_total_files': len(expected_dates) * self.EXPECTED_FILES_PER_DAY,
            'completeness_percentage': round(
                (results['total_files'] / (len(expected_dates) * self.EXPECTED_FILES_PER_DAY) * 100)
                if len(expected_dates) * self.EXPECTED_FILES_PER_DAY > 0 else 0,
                2
            )
        }
        
        return results
    
    def get_missing_times(self, date_str: str) -> List[str]:
        """Get expected times missing for a specific day."""
        available_times = set([f['time'] for f in self.files_by_date.get(date_str, [])])
        
        # Generate expected times (every 30 minutes at :15 and :45)
        expected_times = []
        for hour in range(24):
            for minute in [15, 45]:
                expected_times.append(f"{hour:02d}{minute:02d}")
        
        missing = [t for t in expected_times if t not in available_times]
        return missing
    
    def format_time_12h(self, time_str: str) -> str:
        """Convert military time (HHMM) to 12-hour format with AM/PM."""
        try:
            hours = int(time_str[:2])
            minutes = int(time_str[2:4])
            
            period = "AM" if hours < 12 else "PM"
            display_hours = hours if hours <= 12 else hours - 12
            if display_hours == 0:
                display_hours = 12
            
            return f"{display_hours:02d}:{minutes:02d} {period}"
        except (ValueError, IndexError):
            return time_str
    
    def print_analysis(self, results: Dict) -> None:
        """Print formatted analysis results."""
        summary = results['summary']
        
        print("\n" + "="*70)
        print("FILE AVAILABILITY ANALYSIS")
        print("="*70)
        print(f"Date Range: {results['start_date']} to {results['end_date']}")
        print(f"Total Days: {summary['total_days_in_range']}")
        print("-"*70)
        print(f"Complete Days (48 files):        {summary['days_with_complete_data']}")
        print(f"Partial Days (< 48 files):       {summary['days_with_partial_data']}")
        print(f"Missing Days (0 files):          {summary['days_without_data']}")
        print("-"*70)
        print(f"Total Files Available:           {summary['total_files_in_range']:,}")
        print(f"Expected Total Files:            {summary['expected_total_files']:,}")
        print(f"Completeness:                    {summary['completeness_percentage']}%")
        print("="*70)
    
    def generate_am_pm_availability_plot(self, results: Dict, output_file: str = "file_availability_am_pm_plot.png") -> bool:
        """Generate a per-timestamp AM/PM availability block plot by day."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("[WARNING] matplotlib is not installed. Install it with: pip install matplotlib")
            return False
        
        try:
            start_dt = datetime.strptime(results['start_date'], "%d%b%Y")
            end_dt = datetime.strptime(results['end_date'], "%d%b%Y")
            
            dates = []
            current = start_dt
            while current <= end_dt:
                dates.append(current)
                current += timedelta(days=1)
            
            if not dates:
                print("[WARNING] No dates available for plotting")
                return False
            
            x_vals = list(range(len(dates)))
            expected_am_times = [f"{hour:02d}{minute:02d}" for hour in range(0, 12) for minute in (15, 45)]
            expected_pm_times = [f"{hour:02d}{minute:02d}" for hour in range(12, 24) for minute in (15, 45)]
            
            fig_width = max(16, len(dates) * 0.25)
            fig, ax = plt.subplots(figsize=(fig_width, 14))
            
            half_block_width = 0.44
            block_thickness = 8
            present_label_used = False
            missing_label_used = False
            
            for x_pos, date_obj in zip(x_vals, dates):
                date_key = date_obj.strftime("%d%b%Y").upper()
                available_times = set([f['time'] for f in self.files_by_date.get(date_key, [])])
                
                # AM slots: y = +1..+24
                for idx, ts in enumerate(expected_am_times, start=1):
                    is_present = ts in available_times
                    color = 'green' if is_present else 'red'
                    label = None
                    if is_present and not present_label_used:
                        label = 'Present timestamp'
                        present_label_used = True
                    elif (not is_present) and not missing_label_used:
                        label = 'Missing timestamp'
                        missing_label_used = True
                    ax.hlines(
                        y=idx,
                        xmin=x_pos - half_block_width,
                        xmax=x_pos + half_block_width,
                        colors=color,
                        linewidth=block_thickness,
                        alpha=0.9,
                        label=label
                    )
                
                # PM slots: y = -1..-24
                for idx, ts in enumerate(expected_pm_times, start=1):
                    is_present = ts in available_times
                    color = 'green' if is_present else 'red'
                    label = None
                    if is_present and not present_label_used:
                        label = 'Present timestamp'
                        present_label_used = True
                    elif (not is_present) and not missing_label_used:
                        label = 'Missing timestamp'
                        missing_label_used = True
                    ax.hlines(
                        y=-idx,
                        xmin=x_pos - half_block_width,
                        xmax=x_pos + half_block_width,
                        colors=color,
                        linewidth=block_thickness,
                        alpha=0.9,
                        label=label
                    )
            
            ax.set_title('Daily Timestamp Availability - Full Year (AM +, PM -)', fontsize=16, pad=20, weight='bold')
            ax.set_xlabel('Date', fontsize=12, weight='bold')
            ax.set_ylabel('Time Slot (HH:MM AM/PM)', fontsize=12, weight='bold')
            
            date_labels = [d.strftime("%d-%b") for d in dates]
            ax.set_xticks(x_vals)
            ax.set_xticklabels(date_labels, rotation=75, ha='right', fontsize=8)
            
            ax.axhline(0, color='black', linewidth=2)
            ax.axhline(24.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
            ax.axhline(-24.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
            ax.set_ylim(-25.5, 25.5)
            
            # Y-axis labels
            am_labels = [self.format_time_12h(ts) for ts in expected_am_times]
            pm_labels = [self.format_time_12h(ts) for ts in expected_pm_times]
            
            y_positions = list(range(1, 25)) + [-(i) for i in range(1, 25)]
            y_labels = am_labels + pm_labels[::-1]
            
            ax.set_yticks(y_positions)
            ax.set_yticklabels(y_labels, fontsize=7)
            
            ax.legend(loc='upper right', fontsize=11)
            ax.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"\n[SUCCESS] AM/PM chart saved to: {output_file}")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to generate plot: {e}")
            return False


def main():
    if len(sys.argv) < 2:
        print("Usage: python generate_local_availability_chart.py <directory_path> [start_date] [end_date]")
        print("Example: python generate_local_availability_chart.py E:\\MOSDAC_LST 01JAN2024 31DEC2024")
        sys.exit(1)
    
    directory_path = sys.argv[1]
    
    # Auto-detect date range from parsed files
    analyzer = LocalFileAvailabilityAnalyzer()
    total, parsed = analyzer.scan_directory(directory_path)
    
    if parsed == 0:
        print("[ERROR] No LST files could be parsed")
        sys.exit(1)
    
    # Determine date range from parsed files
    if analyzer.parsed_files:
        dates = sorted([f['datetime'] for f in analyzer.parsed_files])
        start_date = dates[0].strftime("%d%b%Y").upper()
        end_date = dates[-1].strftime("%d%b%Y").upper()
        
        # Override with command-line args if provided
        if len(sys.argv) >= 4:
            start_date = sys.argv[2].upper()
            end_date = sys.argv[3].upper()
        
        print(f"\n[INFO] Detected date range: {start_date} to {end_date}")
        
        try:
            results = analyzer.filter_by_date_range(start_date, end_date)
            analyzer.print_analysis(results)
            
            # Generate chart
            output_file = f"availability_chart_{start_date}_to_{end_date}.png"
            success = analyzer.generate_am_pm_availability_plot(results, output_file)
            
            if success:
                print(f"[SUCCESS] Analysis complete!")
            
        except Exception as e:
            print(f"[ERROR] {e}")
            sys.exit(1)
    else:
        print("[ERROR] No files could be parsed from directory")
        sys.exit(1)


if __name__ == "__main__":
    main()
