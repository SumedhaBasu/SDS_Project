from file_availability_analyzer import FileAvailabilityAnalyzer
from collections import Counter

analyzer = FileAvailabilityAnalyzer('config.json')
analyzer.authenticate()
analyzer.search_files('2025-02-01', '2025-02-05')

for date in ['02FEB2025']:
    files = analyzer.files_by_date.get(date, [])
    times = [f['time'] for f in files]
    
    print(f'{date}: Total files: {len(files)}')
    print(f'Unique times: {len(set(times))}')
    
    # Check for duplicates
    time_counts = Counter(times)
    duplicates = {t: c for t, c in time_counts.items() if c > 1}
    if duplicates:
        print(f'Duplicate times: {duplicates}')
    
    # Sort and show all times
    print(f'All times: {sorted(times)}')
    
    # Check expected
    expected_times = []
    for hour in range(24):
        for minute in [15, 45]:
            expected_times.append(f"{hour:02d}{minute:02d}")
    
    missing = [t for t in expected_times if t not in set(times)]
    print(f'\nExpected times: {len(expected_times)}')
    print(f'Available times: {len(set(times))}')
    print(f'Missing times: {len(missing)}')
    print(f'Sum: {len(set(times))} + {len(missing)} = {len(set(times)) + len(missing)}')
