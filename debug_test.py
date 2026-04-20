from file_availability_analyzer import FileAvailabilityAnalyzer

analyzer = FileAvailabilityAnalyzer('config.json')
if analyzer.authenticate():
    print("Searching files...")
    analyzer.search_files('2025-02-01', '2025-02-02')
    
    print(f'\nTotal parsed files: {len(analyzer.parsed_files)}')
    print('First 3 parsed files:')
    for f in analyzer.parsed_files[:3]:
        print(f'  Filename: {f["filename"]}, Date: {f["date"]}, Time: {f["time"]}')
    
    print(f'\nFiles by date: {list(analyzer.files_by_date.keys())}')
    
    if analyzer.files_by_date:
        for date, files in analyzer.files_by_date.items():
            print(f'{date}: {len(files)} files')
            if files:
                print(f'  Sample: {files[0]["filename"]}')
