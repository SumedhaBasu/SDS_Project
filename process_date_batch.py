"""
Batch Process All Files for Specific Dates
Convert H5 → TIF → Clip to India boundary → Save with folder structure

Usage:
    python process_date_batch.py <boundary_shapefile> <date1> <date2> ...
    
Example:
    python process_date_batch.py India_Country.shp 15MAY 31JUL
    
This will process all files from:
    E:\MOSDAC_LST\3RIMG_L2B_LST\2025\15MAY\
    E:\MOSDAC_LST\3RIMG_L2B_LST\2025\31JUL\

And save to:
    E:\MOSDAC_LST\clipped\2025\15MAY\
    E:\MOSDAC_LST\clipped\2025\31JUL\
"""

import sys
from pathlib import Path
from h5_to_tif_converter import convert_h5_file
from clip_and_validate import clip_tif_to_boundary


def process_date_batch(boundary_file, dates, source_base="E:\\MOSDAC_LST\\3RIMG_L2B_LST", output_base="E:\\MOSDAC_LST\\clipped"):
    """
    Process all files for specified dates.
    
    Args:
        boundary_file: Path to boundary shapefile
        dates: List of date strings (e.g., ["15MAY", "31JUL"])
        source_base: Base path to source files
        output_base: Base path for output files
    """
    
    if not Path(boundary_file).exists():
        print(f"[ERROR] Boundary file not found: {boundary_file}")
        return False
    
    total_processed = 0
    total_failed = 0
    
    for date_str in dates:
        print(f"\n{'='*70}")
        print(f"Processing date: {date_str}")
        print(f"{'='*70}")
        
        # Find year from the files (2025)
        year = 2025
        source_dir = Path(source_base) / str(year) / date_str
        
        if not source_dir.exists():
            print(f"[WARNING] Source directory not found: {source_dir}")
            continue
        
        # Find all H5 files for this date
        h5_files = sorted(source_dir.glob("*.h5"))
        print(f"[INFO] Found {len(h5_files)} files for {date_str}")
        
        if len(h5_files) == 0:
            print(f"[WARNING] No H5 files found in {source_dir}")
            continue
        
        # Create output directory structure
        output_dir = Path(output_base) / str(year) / date_str
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Output directory: {output_dir}")
        
        # Process each file
        for i, h5_file in enumerate(h5_files, 1):
            try:
                print(f"\n[{i}/{len(h5_files)}] Processing: {h5_file.name}")
                
                # Convert H5 to temporary TIF
                temp_tif = output_dir / f"{h5_file.stem}_temp.tif"
                convert_h5_file(str(h5_file), str(temp_tif))
                
                # Clip to India boundary
                clipped_file = output_dir / f"{h5_file.stem}_clipped.tif"
                clip_tif_to_boundary(str(temp_tif), boundary_file, str(clipped_file))
                
                # Clean up temporary file
                if temp_tif.exists():
                    temp_tif.unlink()
                
                # Check output
                if clipped_file.exists():
                    file_size_mb = clipped_file.stat().st_size / (1024 * 1024)
                    print(f"      ✓ Success: {clipped_file.name} ({file_size_mb:.2f} MB)")
                    total_processed += 1
                else:
                    print(f"      ✗ Failed: Output file not created")
                    total_failed += 1
                    
            except Exception as e:
                print(f"      ✗ Error: {e}")
                total_failed += 1
                
                # Clean up temp file on error
                if temp_tif.exists():
                    temp_tif.unlink()
        
        print(f"\n[INFO] Date {date_str} complete: {len(h5_files) - total_failed}/{len(h5_files)} succeeded")
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"BATCH PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Total Processed:     {total_processed}")
    print(f"Total Failed:        {total_failed}")
    print(f"Success Rate:        {(total_processed / (total_processed + total_failed) * 100) if (total_processed + total_failed) > 0 else 0:.1f}%")
    print(f"Output Base:         {output_base}")
    print(f"{'='*70}")
    
    return total_failed == 0


def main():
    if len(sys.argv) < 3:
        print("Usage: python process_date_batch.py <boundary_shapefile> <date1> <date2> ...")
        print("\nExample:")
        print("  python process_date_batch.py India_Country.shp 15MAY 31JUL")
        print("\nDates should be in DDMMM format (e.g., 15MAY, 31JUL, 01JAN)")
        sys.exit(1)
    
    boundary_file = sys.argv[1]
    dates = sys.argv[2:]
    
    print(f"\n{'='*70}")
    print(f"BATCH PROCESSING - MULTIPLE DATES")
    print(f"{'='*70}")
    print(f"Boundary:            {boundary_file}")
    print(f"Dates to process:    {', '.join(dates)}")
    print(f"Source base:         E:\\MOSDAC_LST\\3RIMG_L2B_LST")
    print(f"Output base:         E:\\MOSDAC_LST\\clipped")
    print(f"{'='*70}\n")
    
    success = process_date_batch(boundary_file, dates)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
