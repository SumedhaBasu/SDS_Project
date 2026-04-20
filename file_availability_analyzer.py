"""
File Availability Analyzer for MOSDAC Data

This module analyzes file availability from the MOSDAC website within a given date range.
It fetches data directly from the MOSDAC API, parses filenames to extract dates and times,
counts files per day, and provides filtering based on daily file completeness.

File Format: 3RIMG_DDMMMYYYY_HHMM_L2B_LST_V01R00.h5
- DDMMMYYYY: Date (e.g., 01JAN2024)
- HHMM: Time (e.g., 0015)
- Expected: 48 files per day (one every 30 minutes)
"""

import os
import re
import json
import sys
import requests
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


class FileAvailabilityAnalyzer:
    """Analyzes file availability from MOSDAC API by date range and daily file count."""
    
    # MOSDAC API URLs
    TOKEN_URL = "https://mosdac.gov.in/download_api/gettoken"
    SEARCH_URL = "https://mosdac.gov.in/apios/datasets.json"
    
    # Extracting Date and time from filename
    # Example: 3RIMG_01JAN2024_0015_L2B_LST_V01R00.h5
    FILE_PATTERN = r'_(\d{2}[A-Z]{3}\d{4})_(\d{4})_'
    EXPECTED_FILES_PER_DAY = 48
    
    def __init__(self, config_file: str = "config.json"):
        """
        Initialize the analyzer with MOSDAC credentials and configuration.
        
        Args:
            config_file: Path to config.json file with credentials
        """
        self.config = self._load_config(config_file)
        self.access_token = None
        self.files_by_date = defaultdict(list)
        self.parsed_files = []
        
    def _load_config(self, config_file: str) -> Dict:
        """Load configuration from config.json."""
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            return config
        except FileNotFoundError:
            print(f"[ERROR] Config file not found: {config_file}")
            sys.exit(1)
        except json.JSONDecodeError:
            print(f"[ERROR] Invalid JSON in config file: {config_file}")
            sys.exit(1)
    
    def authenticate(self) -> bool:
        """
        Authenticate with MOSDAC API using credentials from config.
        
        Returns:
            True if authentication successful, False otherwise
        """
        try:
            credentials = self.config.get('user_credentials', {})
            username = credentials.get('username/email')
            password = credentials.get('password')
            
            if not username or not password:
                print("[ERROR] Username/email and password not found in config.json")
                return False
            
            data = {
                "username": username,
                "password": password
            }
            
            print("[INFO] Authenticating with MOSDAC...")
            response = requests.post(self.TOKEN_URL, json=data, timeout=10)
            
            if response.status_code == 200:
                token_data = response.json()
                self.access_token = token_data.get('access_token')
                print("[SUCCESS] Authentication successful")
                return True
            else:
                print(f"[ERROR] Authentication failed: Status {response.status_code}")
                if response.status_code == 401:
                    print("[ERROR] Invalid username or password")
                return False
                
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Network error during authentication: {e}")
            return False
    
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
    
    def search_files(self, start_date: str, end_date: str, dataset_id: str = "3RIMG_L2B_LST") -> Tuple[int, int]:
        """
        Search for files on MOSDAC within a date range.
        
        Args:
            start_date: Start date in format "YYYY-MM-DD"
            end_date: End date in format "YYYY-MM-DD"
            dataset_id: MOSDAC dataset ID
            
        Returns:
            Tuple of (total_files, successfully_parsed)
        """
        if not self.access_token:
            print("[ERROR] Not authenticated. Call authenticate() first.")
            return 0, 0
        
        try:
            print(f"\n[INFO] Searching MOSDAC for {dataset_id}")
            print(f"[INFO] Date range: {start_date} to {end_date}")
            
            params = {
                "datasetId": dataset_id,
                "startTime": start_date,
                "endTime": end_date
            }
            
            # Initial search to get total count
            response = requests.get(self.SEARCH_URL, params=params, timeout=30)
            
            if response.status_code != 200:
                print(f"[ERROR] Search failed: Status {response.status_code}")
                return 0, 0
            
            search_data = response.json()
            total_results = search_data.get('totalResults', 0)
            total_size = search_data.get('totalSizeMB', 0)
            
            print(f"[INFO] Found {total_results:,} files (Total size: {total_size:,.2f} MB)")
            
            # Fetch all entries with pagination
            batch_size = 100
            start_index = 1
            parsed_count = 0
            failed_count = 0
            
            while start_index <= total_results:
                params['startIndex'] = start_index
                
                try:
                    response = requests.get(self.SEARCH_URL, params=params, timeout=30)
                    
                    if response.status_code != 200:
                        print(f"[WARNING] Batch fetch failed at index {start_index}")
                        break
                    
                    entries = response.json().get('entries', [])
                    
                    if not entries:
                        break
                    
                    for entry in entries:
                        filename = entry.get('identifier', '')
                        record_id = entry.get('id', '')
                        prod_date = entry.get('updated', '')
                        file_size = entry.get('sizeMB', 0)
                        
                        parsed = self.parse_filename(filename)
                        
                        if parsed:
                            date_str, time_str, datetime_obj = parsed
                            self.files_by_date[date_str].append({
                                'filename': filename,
                                'date': date_str,
                                'time': time_str,
                                'datetime': datetime_obj,
                                'record_id': record_id,
                                'size_mb': file_size,
                                'prod_date': prod_date
                            })
                            self.parsed_files.append({
                                'filename': filename,
                                'date': date_str,
                                'time': time_str,
                                'datetime': datetime_obj,
                                'file_size_mb': file_size
                            })
                            parsed_count += 1
                        else:
                            failed_count += 1
                    
                    start_index += batch_size
                    print(f"[INFO] Fetched {min(start_index + batch_size - 1, total_results)}/{total_results} files...", end='\r')
                    
                except requests.exceptions.RequestException as e:
                    print(f"[WARNING] Error fetching batch at index {start_index}: {e}")
                    break
            
            print(f"\n[SUCCESS] Parsed {parsed_count}/{total_results} files")
            if failed_count > 0:
                print(f"[WARNING] {failed_count} files could not be parsed")
            
            return total_results, parsed_count
            
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Network error during search: {e}")
            return 0, 0
    
    def filter_by_date_range(self, start_date: str, end_date: str) -> Dict:
        """
        Filter files within a specified date range.
        
        Args:
            start_date: Start date in format "DDMMMYYYY" (e.g., "01JAN2024")
            end_date: End date in format "DDMMMYYYY" (e.g., "31JAN2024")
            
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
                    'missing': missing_times_count  # Use actual missing times count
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
    
    def print_analysis(self, results: Dict) -> None:
        """
        Print formatted analysis results.
        
        Args:
            results: Results dictionary from filter_by_date_range
        """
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
        print(f"Total Files Available:           {summary['total_files_in_range']}")
        print(f"Expected Total Files:            {summary['expected_total_files']}")
        print(f"Completeness:                    {summary['completeness_percentage']}%")
        print("="*70)
        
        if results['incomplete_days']:
            print("\nPARTIAL DATA DAYS (Missing files):")
            print("-"*70)
            for day_info in sorted(results['incomplete_days'], key=lambda x: x['date']):
                date_str = day_info['date']
                missing_times = self.get_missing_times(date_str)
                print(f"\n{date_str}: {day_info['file_count']}/48 files ({day_info['missing']} missing)")
                
                if missing_times:
                    print(f"  Missing times ({len(missing_times)}):")
                    for i, time_code in enumerate(missing_times):
                        if i < 8:  # Show first 8
                            time_12h = self.format_time_12h(time_code)
                            print(f"    {time_12h}", end="  ")
                            if (i + 1) % 4 == 0:  # New line every 4 items
                                print()
                    if len(missing_times) > 8:
                        print(f"\n    ... and {len(missing_times) - 8} more")
                    else:
                        print()
        
        if results['missing_days']:
            print("\nMISSING DATA DAYS (No files):")
            print("-"*70)
            for date_str in sorted(results['missing_days']):
                print(f"  {date_str}")
    
    def export_report(self, results: Dict, output_file: str) -> None:
        """
        Export analysis results to a JSON file.
        
        Args:
            results: Results dictionary from filter_by_date_range
            output_file: Path to output JSON file
        """
        # Convert datetime objects to strings for JSON serialization
        export_data = results.copy()
        export_data['days_with_data'] = {
            date: info for date, info in results['days_with_data'].items()
        }
        
        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"\n[SUCCESS] Report exported to: {output_file}")
    
    def get_files_for_day(self, date_str: str) -> List[Dict]:
        """
        Get all files for a specific day.
        
        Args:
            date_str: Date in format "DDMMMYYYY"
            
        Returns:
            List of file information dictionaries
        """
        return sorted(
            self.files_by_date.get(date_str, []),
            key=lambda x: x['time']
        )
    
    def get_missing_times(self, date_str: str) -> List[str]:
        """
        Get expected times missing for a specific day.
        Assumes files should be at 30-minute intervals starting at :15 and :45.
        
        Args:
            date_str: Date in format "DDMMMYYYY"
            
        Returns:
            List of missing times in HHMM format
        """
        available_times = set([f['time'] for f in self.files_by_date.get(date_str, [])])
        
        # Generate expected times (every 30 minutes at :15 and :45)
        expected_times = []
        for hour in range(24):
            for minute in [15, 45]:
                expected_times.append(f"{hour:02d}{minute:02d}")
        
        missing = [t for t in expected_times if t not in available_times]
        return missing
    
    def format_time_12h(self, time_str: str) -> str:
        """
        Convert military time (HHMM) to 12-hour format with AM/PM.
        
        Args:
            time_str: Time in HHMM format (e.g., "0015")
            
        Returns:
            Formatted time string (e.g., "12:15 AM")
        """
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

    def generate_am_pm_availability_plot(self, results: Dict, output_file: str = "file_availability_am_pm_plot.png") -> bool:
        """
        Generate a per-timestamp AM/PM availability block plot by day.

        Positive Y-axis contains 24 AM timestamp slots, and negative Y-axis contains
        24 PM timestamp slots. Each slot is rendered as a thick block-like line per day:
        green for present timestamps and red for missing timestamps.

        Args:
            results: Results dictionary from filter_by_date_range
            output_file: Path to output image file

        Returns:
            True if plot generated successfully, False otherwise
        """
        try:
            try:
                import matplotlib.pyplot as plt
            except ImportError:
                print("[WARNING] matplotlib is not installed. Install it with: pip install matplotlib")
                return False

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

            fig_width = max(12, len(dates) * 0.35)
            fig, ax = plt.subplots(figsize=(fig_width, 12))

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

            ax.set_title('Daily Timestamp Availability (AM +, PM -)', fontsize=14, pad=12)
            ax.set_xlabel('Date', fontsize=11)
            ax.set_ylabel('Timestamp slots', fontsize=11)

            date_labels = [d.strftime("%d-%b") for d in dates]
            ax.set_xticks(x_vals)
            ax.set_xticklabels(date_labels, rotation=60, ha='right')

            ax.axhline(0, color='black', linewidth=1.1)
            ax.axhline(24.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
            ax.axhline(-24.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
            ax.set_ylim(-25.5, 25.5)

            # Y-axis ticks: 24 AM slots on positive side, 24 PM slots on negative side.
            y_positions = list(range(1, 25)) + [-(i) for i in range(1, 25)]
            am_labels = [self.format_time_12h(ts) for ts in expected_am_times]
            pm_labels = [self.format_time_12h(ts) for ts in expected_pm_times]
            y_labels = am_labels + pm_labels
            ax.set_yticks(y_positions)
            ax.set_yticklabels(y_labels, fontsize=7)

            # Keep a clean legend with one entry per meaning
            handles, labels = ax.get_legend_handles_labels()
            unique = {}
            for handle, label in zip(handles, labels):
                if label not in unique:
                    unique[label] = handle
            ax.legend(unique.values(), unique.keys(), loc='upper right')

            ax.grid(axis='x', alpha=0.15)
            plt.tight_layout()
            plt.savefig(output_file, dpi=160, bbox_inches='tight')
            plt.close(fig)

            print(f"\n[SUCCESS] AM/PM availability plot saved to: {output_file}")
            return True

        except Exception as e:
            print(f"[WARNING] Could not generate AM/PM availability plot: {e}")
            return False


def main():
    """Main function demonstrating usage of the analyzer."""
    
    print("\n" + "="*70)
    print("FILE AVAILABILITY ANALYZER - MOSDAC API")
    print("="*70)
    
    try:
        # Initialize analyzer (uses config.json for credentials)
        analyzer = FileAvailabilityAnalyzer("config.json")
        
        # Authenticate with MOSDAC
        if not analyzer.authenticate():
            print("[ERROR] Authentication failed. Check credentials in config.json")
            sys.exit(1)
        
        # Get date range from user input
        print("\n[INFO] Enter date range for analysis")
        print("[INFO] Date format: DDMMMYYYY (e.g., 01JAN2024)")
        
        while True:
            try:
                start_date_display = input("Start date (DDMMMYYYY): ").strip().upper()
                end_date_display = input("End date (DDMMMYYYY): ").strip().upper()
                
                # Validate date format
                datetime.strptime(start_date_display, "%d%b%Y")
                datetime.strptime(end_date_display, "%d%b%Y")
                break
            except ValueError:
                print("[ERROR] Invalid date format. Please use DDMMMYYYY (e.g., 01JAN2024)")
                continue
        
        # Convert to YYYY-MM-DD format for API
        start_dt = datetime.strptime(start_date_display, "%d%b%Y")
        end_dt = datetime.strptime(end_date_display, "%d%b%Y")
        start_date_api = start_dt.strftime("%Y-%m-%d")
        end_date_api = end_dt.strftime("%Y-%m-%d")
        
        # Search MOSDAC
        total, parsed = analyzer.search_files(start_date_api, end_date_api)
        
        if parsed == 0:
            print("[ERROR] No files found or could not parse results")
            sys.exit(1)
        
        # Analyze date range
        results = analyzer.filter_by_date_range(start_date_display, end_date_display)
        
        # Print analysis
        analyzer.print_analysis(results)
        
        # Export report
        report_file = "file_availability_report.json"
        analyzer.export_report(results, report_file)

        # Export AM/PM availability plot
        plot_file = "file_availability_am_pm_plot.png"
        analyzer.generate_am_pm_availability_plot(results, plot_file)
        
        # Check specific day
        print("\n" + "="*70)
        print("CHECK SPECIFIC DAY")
        print("="*70)
        
        while True:
            try:
                check_date = input("Enter date to check (DDMMMYYYY) [or press Enter to skip]: ").strip().upper()
                
                if not check_date:
                    break
                
                # Validate date format
                datetime.strptime(check_date, "%d%b%Y")
                
                files = analyzer.get_files_for_day(check_date)
                print(f"\nFiles found for {check_date}: {len(files)}")
                
                if files:
                    print("Available times:")
                    for f in files[:10]:  # Show first 10
                        time_12h = analyzer.format_time_12h(f['time'])
                        print(f"  {time_12h} - {f['filename']}")
                    if len(files) > 10:
                        print(f"  ... and {len(files) - 10} more")
                
                missing = analyzer.get_missing_times(check_date)
                if missing:
                    print(f"\nMissing times ({len(missing)} total):")
                    for i, time_code in enumerate(missing):
                        if i < 10:
                            time_12h = analyzer.format_time_12h(time_code)
                            print(f"  {time_12h}")
                    if len(missing) > 10:
                        print(f"  ... and {len(missing) - 10} more")
                else:
                    print("✓ All times available for this day!")
                
                # Ask if user wants to check another date
                another = input("\nCheck another date? [Y/N]: ").strip().upper()
                if another != 'Y':
                    break
            
            except ValueError:
                print("[ERROR] Invalid date format. Please use DDMMMYYYY (e.g., 01JAN2024)")
                continue
        
    except ValueError as e:
        print(f"\n[ERROR] {e}")
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")


if __name__ == "__main__":
    main()
