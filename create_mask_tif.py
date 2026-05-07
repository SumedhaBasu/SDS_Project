#!/usr/bin/env python3
"""
Create and save mask TIF (0/1 values)
0 = outside India or missing, 1 = valid data inside India
Uses India shapefile to distinguish boundary pixels from actual missing data
"""

import rasterio
import numpy as np
import geopandas
from rasterio.features import geometry_mask
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_TIF = r"E:\MOSDAC_LST\clipped\2025\01MAY\3RIMG_01MAY2025_0015_L2B_LST_V01R00_clipped.tif"
INDIA_SHAPEFILE = r"./India_Country.shp"
OUTPUT_DIR = r"./masked_tifs"
OUTPUT_NAME = "mask_01MAY_0015.tif"

# Create output directory
Path(OUTPUT_DIR).mkdir(exist_ok=True)

# ============================================================
# LOAD DATA AND CREATE MASK
# ============================================================

print(f"Loading clipped data: {Path(INPUT_TIF).name}")

with rasterio.open(INPUT_TIF) as src:
    data = src.read(1)
    profile = src.profile
    nodata = src.nodata
    transform = src.transform
    tif_crs = src.crs
    print(f"  Shape: {data.shape}")
    print(f"  Nodata value: {nodata}")
    print(f"  Data dtype: {data.dtype}")
    print(f"  Data min: {np.nanmin(data)}")
    print(f"  Data max: {np.nanmax(data)}")

# Load India boundary
print(f"\nLoading India boundary: {INDIA_SHAPEFILE}")
gdf = geopandas.read_file(INDIA_SHAPEFILE)
if gdf.crs != tif_crs:
    print(f"  Reprojecting from {gdf.crs} to {tif_crs}")
    gdf = gdf.to_crs(tif_crs)

# Create boundary mask: True inside India, False outside
geometries = gdf.geometry.values
boundary_mask = geometry_mask(geometries, out_shape=data.shape, transform=transform, invert=True)
pixels_inside_india = boundary_mask.sum()
print(f"  Pixels inside India: {pixels_inside_india:,}")

# Create mask: 
# 1 = valid data inside India
# 0 = missing data or outside India boundary
mask = np.zeros_like(data, dtype=np.uint8)

# Only set to 1 where: (1) inside boundary AND (2) not missing/NaN
valid_pixels = boundary_mask & ~((data == nodata) | np.isnan(data))
mask[valid_pixels] = 1

print(f"\nMask Statistics:")
print(f"  Pixels inside India: {pixels_inside_india:,}")
print(f"  Valid pixels (1): {np.sum(mask == 1):,}")
print(f"  Missing pixels (0): {np.sum(mask == 0):,}")
if pixels_inside_india > 0:
    print(f"  Valid % (inside India): {(np.sum(mask == 1) / pixels_inside_india) * 100:.2f}%")
    print(f"  Missing % (inside India): {(np.sum(mask == 0) / pixels_inside_india) * 100:.2f}%")

# ============================================================
# SAVE MASK
# ============================================================

# Update profile for mask (uint8, single band)
profile.update(
    dtype=rasterio.uint8,
    count=1,
    nodata=None,  # No nodata value for binary mask
    compress='lzw'
)

output_path = Path(OUTPUT_DIR) / OUTPUT_NAME

with rasterio.open(output_path, 'w', **profile) as dst:
    dst.write(mask, 1)

print(f"\n✓ Mask saved: {output_path}")
print(f"  Shape: {mask.shape}")
print(f"  Values: 0 (outside India or missing) and 1 (valid data inside India)")

