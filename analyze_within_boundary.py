"""
Analyze invalid pixels in a clipped TIF within a boundary shapefile.
"""

import argparse
import importlib
import os

import numpy as np


def analyze_clipped_tif_with_boundary(tif_path, shp_path):
    """
    Count invalid pixels only inside the boundary shapefile geometry.
    """
    try:
        rasterio = importlib.import_module("rasterio")
        from rasterio.features import geometry_mask
    except ImportError as exc:
        raise ImportError(
            "Missing dependencies. Install with: pip install rasterio geopandas"
        ) from exc
    
    if not os.path.exists(tif_path):
        raise FileNotFoundError(f"TIF file not found: {tif_path}")
    if not os.path.exists(shp_path):
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")
    
    print(f"\n[INFO] Analyzing: {tif_path}")
    print(f"[INFO] Boundary: {shp_path}")
    
    with rasterio.open(tif_path) as src:
        data = src.read(1)
        nodata_value = src.nodata
        
        print(f"[INFO] Data shape: {data.shape}")
        print(f"[INFO] Data type: {data.dtype}")
        print(f"[INFO] Nodata value: {nodata_value}")
        
        # Read and reproject boundary
        try:
            geopandas = importlib.import_module("geopandas")
            boundary_gdf = geopandas.read_file(shp_path)
            
            if boundary_gdf.crs != src.crs:
                print(f"[INFO] Reprojecting boundary from {boundary_gdf.crs} to {src.crs}")
                boundary_gdf = boundary_gdf.to_crs(src.crs)
            
            geometries = boundary_gdf.geometry.values
            
            # Create mask: True inside boundary, False outside
            boundary_mask = geometry_mask(geometries, out_shape=data.shape, transform=src.transform, invert=True)
            pixels_inside = np.sum(boundary_mask)
            print(f"[INFO] Pixels inside boundary: {pixels_inside:,}")
        except Exception as e:
            print(f"[ERROR] Could not create boundary mask: {e}")
            raise
        
        # Count invalid pixels (nodata and NaN)
        if nodata_value is not None:
            nodata_mask = data == nodata_value
        else:
            nodata_mask = np.zeros_like(data, dtype=bool)
        
        nan_mask = np.isnan(data)
        invalid_mask = nodata_mask | nan_mask
        
        # Apply boundary mask
        invalid_inside = np.sum(invalid_mask & boundary_mask)
        valid_inside = pixels_inside - invalid_inside
        
        valid_data = data[boundary_mask & ~invalid_mask]
        
        # Stats
        print("\n" + "="*60)
        print("PIXEL STATISTICS (Inside India Boundary Only)")
        print("="*60)
        print(f"Total pixels inside boundary:    {pixels_inside:>15,}")
        print(f"Valid pixels:                    {valid_inside:>15,}")
        print(f"Invalid pixels:                  {invalid_inside:>15,}")
        print(f"  - NoData pixels:               {np.sum(nodata_mask & boundary_mask):>15,}")
        print(f"  - NaN pixels:                  {np.sum(nan_mask & boundary_mask):>15,}")
        
        if pixels_inside > 0:
            invalid_pct = (invalid_inside / pixels_inside) * 100
            print(f"Invalid percentage:             {invalid_pct:>14.2f}%")
        
        if len(valid_data) > 0:
            print(f"\nValid Data Statistics:")
            print(f"Min value:                       {np.nanmin(valid_data):>15.2f} K")
            print(f"Max value:                       {np.nanmax(valid_data):>15.2f} K")
            print(f"Mean value:                      {np.nanmean(valid_data):>15.2f} K")
            print(f"Std deviation:                   {np.nanstd(valid_data):>15.2f} K")
        else:
            print(f"\n⚠️  All pixels inside boundary are invalid!")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze invalid pixels in clipped TIF within boundary."
    )
    parser.add_argument("tif_path", help="Path to clipped GeoTIFF")
    parser.add_argument("shp_path", help="Path to boundary shapefile")
    
    args = parser.parse_args()
    analyze_clipped_tif_with_boundary(args.tif_path, args.shp_path)


if __name__ == "__main__":
    main()
