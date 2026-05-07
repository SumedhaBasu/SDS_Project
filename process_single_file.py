"""
Single File Processing Pipeline
Convert H5 → TIF → Clip to India boundary → Save clipped TIF

Usage:
    python process_single_file.py <input_h5_path> <boundary_shapefile> <output_directory>
    
Example:
    python process_single_file.py "E:\MOSDAC_LST\3RIMG_L2B_LST\2025\15MAY\3RIMG_15MAY2025_0015_L2B_LST_V01R00.h5" India_Country.shp "E:\MOSDAC_LST\clipped"
"""

import sys
import rasterio
import numpy as np
from pathlib import Path
from h5_to_tif_converter import convert_h5_file
from clip_and_validate import clip_tif_to_boundary


def process_single_file(h5_file, boundary_file, output_dir):
    """
    Process a single H5 file: H5 → TIF → Clip → Save
    
    Args:
        h5_file: Path to input HDF5 file
        boundary_file: Path to boundary shapefile
        output_dir: Path to output directory for clipped file
    """
    h5_path = Path(h5_file)
    output_path = Path(output_dir)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_path}")
    
    if not h5_path.exists():
        print(f"[ERROR] Input file not found: {h5_file}")
        return False
    
    if not Path(boundary_file).exists():
        print(f"[ERROR] Boundary file not found: {boundary_file}")
        return False
    
    # Step 1: Convert H5 to TIF (in memory, temp file)
    print(f"\n[1/3] Converting H5 to TIF: {h5_path.name}")
    
    try:
        temp_tif = output_path / f"{h5_path.stem}_temp.tif"
        print(f"      Creating temporary TIF...")
        convert_h5_file(str(h5_path), str(temp_tif))
        print(f"      ✓ Temporary TIF created")
        
    except Exception as e:
        print(f"[ERROR] Conversion failed: {e}")
        return False
    
    # Step 2: Clip to India boundary
    print(f"\n[2/3] Clipping to India boundary...")
    
    try:
        clipped_file = output_path / f"{h5_path.stem}_clipped.tif"
        
        print(f"      Reading TIF and boundary...")
        clip_tif_to_boundary(str(temp_tif), boundary_file, str(clipped_file))
        print(f"      ✓ Clipped file created: {clipped_file.name}")
        
    except Exception as e:
        print(f"[ERROR] Clipping failed: {e}")
        if temp_tif.exists():
            temp_tif.unlink()
        return False
    
    # Step 3: Clean up temporary file and report
    print(f"\n[3/3] Cleanup...")
    
    if temp_tif.exists():
        temp_tif.unlink()
        print(f"      ✓ Temporary TIF removed")
    
    # Validate output
    if clipped_file.exists():
        file_size_mb = clipped_file.stat().st_size / (1024 * 1024)
        
        # Get raster info
        with rasterio.open(clipped_file) as src:
            width = src.width
            height = src.height
            bands = src.count
        
        print(f"\n{'='*70}")
        print(f"PROCESSING COMPLETE")
        print(f"{'='*70}")
        print(f"Input:          {h5_path.name}")
        print(f"Output:         {clipped_file.name}")
        print(f"Output Path:    {clipped_file}")
        print(f"File Size:      {file_size_mb:.2f} MB")
        print(f"Dimensions:     {width}x{height} pixels")
        print(f"Bands:          {bands}")
        print(f"{'='*70}")
        
        return True
    else:
        print(f"[ERROR] Output file not created: {clipped_file}")
        return False


def main():
    if len(sys.argv) < 4:
        print("Usage: python process_single_file.py <input_h5_path> <boundary_shapefile> <output_directory>")
        print("\nExample:")
        print('  python process_single_file.py "E:\\MOSDAC_LST\\3RIMG_L2B_LST\\2025\\15MAY\\3RIMG_15MAY2025_0015_L2B_LST_V01R00.h5" India_Country.shp "E:\\MOSDAC_LST\\clipped"')
        sys.exit(1)
    
    h5_file = sys.argv[1]
    boundary_file = sys.argv[2]
    output_dir = sys.argv[3]
    
    print(f"\n{'='*70}")
    print(f"SINGLE FILE PROCESSING PIPELINE")
    print(f"{'='*70}")
    print(f"Input (H5):     {h5_file}")
    print(f"Boundary:       {boundary_file}")
    print(f"Output Dir:     {output_dir}")
    print(f"{'='*70}\n")
    
    success = process_single_file(h5_file, boundary_file, output_dir)
    
    if success:
        print("\n[SUCCESS] File processing complete!")
        sys.exit(0)
    else:
        print("\n[FAILED] File processing failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
