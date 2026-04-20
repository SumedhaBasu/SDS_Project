from file_availability_analyzer import FileAvailabilityAnalyzer

analyzer = FileAvailabilityAnalyzer('config.json')
analyzer.authenticate()
analyzer.search_files('2025-02-01', '2025-02-05')

results = analyzer.filter_by_date_range('01FEB2025', '05FEB2025')
print('Incomplete days info:')
for day in results['incomplete_days'][:3]:
    print(f"  {day['date']}: {day['file_count']}/48 ({day['missing']} missing)")
