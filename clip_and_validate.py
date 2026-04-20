"""
Clip resampled TIF to India boundary and report invalid pixel statistics.
"""

import argparse
import importlib
import os
from pathlib import Path

import numpy as np


def clip_tif_to_boundary(tif_path, shp_path, output_tif_path=None):
    """
    Clip a GeoTIFF to a shapefile boundary.
    
    Args:
        tif_path: Path to input GeoTIFF
        shp_path: Path to boundary shapefile
        output_tif_path: Path to save clipped GeoTIFF (if None, auto-generates)
    
    Returns:
        Path to clipped GeoTIFF
    """
    try:
        rasterio = importlib.import_module("rasterio")
        geopandas = importlib.import_module("geopandas")
        from rasterio.mask import mask
    except ImportError as exc:
        raise ImportError(
            "Missing dependencies. Install with: pip install rasterio geopandas"
        ) from exc
    
    if not os.path.exists(tif_path):
        raise FileNotFoundError(f"TIF file not found: {tif_path}")
    if not os.path.exists(shp_path):
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")
    
    # Default output path
    if output_tif_path is None:
        base_name = os.path.splitext(os.path.basename(tif_path))[0]
        output_tif_path = os.path.join(
            os.path.dirname(tif_path), f"{base_name}_clipped.tif"
        )
    
    os.makedirs(os.path.dirname(output_tif_path) or ".", exist_ok=True)
    
    print(f"\n[INFO] Reading shapefile: {shp_path}")
    boundary_gdf = geopandas.read_file(shp_path)
    
    # Ensure geometry is valid
    if boundary_gdf.empty:
        raise ValueError("Shapefile contains no geometries")
    
    geometries = boundary_gdf.geometry.values
    print(f"[INFO] Found {len(geometries)} geometry/geometries in shapefile")
    print(f"[INFO] Shapefile CRS: {boundary_gdf.crs}")
    
    # Open and clip TIF
    print(f"[INFO] Opening TIF: {tif_path}")
    with rasterio.open(tif_path) as src:
        src_profile = src.profile.copy()
        tif_crs = src.crs
        print(f"[INFO] Original TIF shape: {src.shape}, CRS: {tif_crs}")
        
        # Reproject shapefile to match TIF CRS if needed
        if boundary_gdf.crs != tif_crs:
            print(f"[INFO] Reprojecting shapefile from {boundary_gdf.crs} to {tif_crs}")
            boundary_gdf = boundary_gdf.to_crs(tif_crs)
            geometries = boundary_gdf.geometry.values
        
        # Clip to boundary
        print("[INFO] Clipping to boundary...")
        clipped_data, clipped_transform = mask(src, geometries, crop=True)
        
        # Update profile
        clipped_profile = src_profile.copy()
        clipped_profile.update({
            "height": clipped_data.shape[1],
            "width": clipped_data.shape[2],
            "transform": clipped_transform
        })
        
        # Write clipped output
        print(f"[INFO] Writing clipped TIF: {output_tif_path}")
        with rasterio.open(output_tif_path, "w", **clipped_profile) as dst:
            dst.write(clipped_data)
    
    print(f"[SUCCESS] Clipped TIF saved: {output_tif_path}")
    return output_tif_path


def count_invalid_pixels(tif_path, shp_path=None):
    """
    Count nodata/invalid pixels in a GeoTIFF, optionally within a boundary.
    
    Args:
        tif_path: Path to GeoTIFF
        shp_path: Optional path to boundary shapefile for masking
    
    Returns:
        Dictionary with pixel statistics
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
    
    print(f"\n[INFO] Analyzing pixels: {tif_path}")
    
    with rasterio.open(tif_path) as src:
        data = src.read(1)  # Read first band
        nodata_value = src.nodata
        
        print(f"[INFO] Nodata value: {nodata_value}")
        print(f"[INFO] Data shape: {data.shape}")
        print(f"[INFO] Data type: {data.dtype}")
        
        # Create boundary mask if shapefile provided
        boundary_mask = None
        if shp_path and os.path.exists(shp_path):
            try:
                geopandas = importlib.import_module("geopandas")
                print(f"[INFO] Reading boundary: {shp_path}")
                boundary_gdf = geopandas.read_file(shp_path)
                
                # Reproject to match TIF CRS
                if boundary_gdf.crs != src.crs:
                    print(f"[INFO] Reprojecting boundary from {boundary_gdf.crs} to {src.crs}")
                    boundary_gdf = boundary_gdf.to_crs(src.crs)
                
                geometries = boundary_gdf.geometry.values
                
                # Create mask: True inside boundary, False outside
                boundary_mask = geometry_mask(geometries, out_shape=data.shape, transform=src.transform, invert=True)
                pixels_inside_boundary = np.sum(boundary_mask)
                print(f"[INFO] Pixels inside boundary: {pixels_inside_boundary:,}")
            except Exception as e:
                print(f"[WARNING] Could not create boundary mask: {e}")
                boundary_mask = None
        
        # Count invalid pixels (nodata and NaN)
        if nodata_value is not None:
            nodata_mask = data == nodata_value
        else:
            nodata_mask = np.zeros_like(data, dtype=bool)
        
        nan_mask = np.isnan(data)
        invalid_mask = nodata_mask | nan_mask
        
        # Apply boundary mask if available
        if boundary_mask is not None:
            total_pixels_counted = np.sum(boundary_mask)
            invalid_count = np.sum(invalid_mask & boundary_mask)
            valid_count = total_pixels_counted - invalid_count
            valid_data = data[boundary_mask & ~invalid_mask]
            count_context = "inside boundary"
        else:
            total_pixels_counted = data.size
            invalid_count = np.sum(invalid_mask)
            valid_count = data.size - invalid_count
            valid_data = data[~invalid_mask]
            count_context = "in entire clipped area"
        
        print(f"[INFO] Total pixels {count_context}: {total_pixels_counted:,}")
        
        # Statistics for valid pixels only
        if len(valid_data) > 0:
            stats = {
                "total_pixels": total_pixels_counted,
                "valid_pixels": valid_count,
                "invalid_pixels": invalid_count,
                "nodata_pixels": np.sum(nodata_mask & boundary_mask if boundary_mask is not None else nodata_mask),
                "nan_pixels": np.sum(nan_mask & boundary_mask if boundary_mask is not None else nan_mask),
                "invalid_percentage": (invalid_count / total_pixels_counted) * 100 if total_pixels_counted > 0 else 0,
                "min_valid": float(np.nanmin(valid_data)),
                "max_valid": float(np.nanmax(valid_data)),
                "mean_valid": float(np.nanmean(valid_data)),
                "std_valid": float(np.nanstd(valid_data))
            }
        else:
            stats = {
                "total_pixels": total_pixels_counted,
                "valid_pixels": 0,
                "invalid_pixels": invalid_count,
                "nodata_pixels": np.sum(nodata_mask & boundary_mask if boundary_mask is not None else nodata_mask),
                "nan_pixels": np.sum(nan_mask & boundary_mask if boundary_mask is not None else nan_mask),
                "invalid_percentage": 100.0 if total_pixels_counted > 0 else 0,
                "min_valid": None,
                "max_valid": None,
                "mean_valid": None,
                "std_valid": None
            }
    
    return stats


def report_statistics(stats):
    """Print pixel statistics in a nice format."""
    print("\n" + "="*60)
    print("PIXEL STATISTICS")
    print("="*60)
    print(f"Total pixels:             {stats['total_pixels']:>15,}")
    print(f"Valid pixels:             {stats['valid_pixels']:>15,}")
    print(f"Invalid pixels:           {stats['invalid_pixels']:>15,}")
    print(f"  - NoData pixels:        {stats['nodata_pixels']:>15,}")
    print(f"  - NaN pixels:           {stats['nan_pixels']:>15,}")
    print(f"Invalid percentage:       {stats['invalid_percentage']:>14.2f}%")
    if stats['valid_pixels'] > 0:
        print(f"\nValid Data Statistics:")
        print(f"Min value:                {stats['min_valid']:>15.2f}")
        print(f"Max value:                {stats['max_valid']:>15.2f}")
        print(f"Mean value:               {stats['mean_valid']:>15.2f}")
        print(f"Std deviation:            {stats['std_valid']:>15.2f}")
    else:
        print(f"\n⚠️  All pixels are invalid!")
    print("="*60)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Clip TIF to boundary shapefile and analyze invalid pixels."
    )
    parser.add_argument(
        "tif_path",
        help="Path to input GeoTIFF"
    )
    parser.add_argument(
        "shp_path",
        help="Path to boundary shapefile"
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Path to save clipped TIF (auto-generated if not provided)"
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    
    clipped_tif = clip_tif_to_boundary(args.tif_path, args.shp_path, args.output)
    stats = count_invalid_pixels(clipped_tif, shp_path=args.shp_path)
    report_statistics(stats)
