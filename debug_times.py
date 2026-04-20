from file_availability_analyzer import FileAvailabilityAnalyzer

analyzer = FileAvailabilityAnalyzer('config.json')
analyzer.authenticate()
analyzer.search_files('2025-02-01', '2025-02-02')

print('Sample files from 01FEB2025:')
files_01 = analyzer.files_by_date.get('01FEB2025', [])
for f in files_01[:5]:
    time_val = f.get('time', 'NONE')
    filename = f.get('filename', 'NONE')
    print(f'  Time stored: [{time_val}]  Filename: {filename}')

print(f'\nTotal files in files_by_date for 01FEB2025: {len(files_01)}')

# Check what times are available
available_times = set([f['time'] for f in files_01])
print(f'Unique times in available_times: {len(available_times)}')
if available_times:
    sorted_times = sorted(list(available_times))
    print(f'Sample times: {sorted_times[:10]}')
else:
    print('NO TIMES FOUND!')

# Also check the raw stored data
print('\nDirect check of files_01[0]:')
if files_01:
    print(f'Full entry: {files_01[0]}')
