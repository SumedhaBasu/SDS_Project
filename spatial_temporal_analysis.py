#!/usr/bin/env python3
"""
Spatial-Temporal Analysis of LST Data
Computes: Moran's I, missing patches, temporal changes
"""

import rasterio
import numpy as np
import pandas as pd
import glob
import matplotlib.pyplot as plt
import os
from pathlib import Path

import geopandas
from rasterio.features import geometry_mask
from libpysal.weights import lat2W
from esda.moran import Moran
from scipy.ndimage import label

# ============================================================
# 1. CONFIGURATION
# ============================================================

# Change this to analyze different days
DATE_FOLDER = r"E:\MOSDAC_LST\clipped\2025\30JAN"
OUTPUT_DIR = r"./spatial_analysis_results"
INDIA_SHAPEFILE = r"./India_Country.shp"  # India boundary
NODATA = -999
DOWNSAMPLE_FACTOR = 3  # For Moran's I computation
MAX_FILES = None  # Set to None for all files, or int for first N

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data(tif_path, nodata=NODATA, shapefile_path=None):
    """Load TIF and create validity mask, optionally bounded by shapefile"""
    with rasterio.open(tif_path) as src:
        data = src.read(1)
        profile = src.profile
        tif_crs = src.crs
        transform = src.transform
        # Use the nodata value from the file if available
        file_nodata = src.nodata
        if file_nodata is not None:
            nodata = file_nodata
    
    # Create mask: 1 = valid, 0 = missing
    # Handle both numeric nodata and NaN values
    mask = np.where((data == nodata) | np.isnan(data), 0, 1)
    
    # Load boundary mask if shapefile provided
    boundary_mask = None
    if shapefile_path and os.path.exists(shapefile_path):
        try:
            gdf = geopandas.read_file(shapefile_path)
            # Reproject to match TIF CRS if needed
            if gdf.crs != tif_crs:
                gdf = gdf.to_crs(tif_crs)
            # Create boundary mask: True inside India, False outside
            geometries = gdf.geometry.values
            boundary_mask = geometry_mask(geometries, out_shape=data.shape, transform=transform, invert=True)
        except Exception as e:
            print(f"  ⚠️  Warning: Could not load boundary shapefile: {e}")
    
    return data, mask, boundary_mask


# ============================================================
# 3. MORAN'S I (SPATIAL AUTOCORRELATION)
# ============================================================

def compute_moran(mask):
    """Compute Moran's I for spatial autocorrelation of missing data"""
    # Downsample for speed
    mask_ds = mask[::DOWNSAMPLE_FACTOR, ::DOWNSAMPLE_FACTOR]
    
    rows, cols = mask_ds.shape
    values = mask_ds.flatten()
    
    try:
        w = lat2W(rows, cols)
        mi = Moran(values, w)
        return mi.I
    except Exception as e:
        return np.nan


# ============================================================
# 4. LARGEST MISSING PATCH
# ============================================================

def largest_missing_patch(data, nodata=NODATA):
    """Find largest contiguous missing data region (% of total)"""
    # Handle both numeric nodata and NaN values
    missing = (data == nodata) | np.isnan(data)
    
    labeled, num = label(missing)
    
    if num == 0:
        return 0.0
    
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0  # ignore background
    
    largest_patch = sizes.max()
    largest_patch_pct = (largest_patch / missing.size) * 100
    
    return largest_patch_pct


# ============================================================
# 5. BASIC STATISTICS
# ============================================================

def compute_stats(data, nodata=NODATA):
    """Compute mean and std of valid LST values"""
    valid = data[data != nodata]
    
    if valid.size == 0:
        return np.nan, np.nan
    
    mean = np.mean(valid)
    std = np.std(valid)
    
    return mean, std


# ============================================================
# 6. ANALYZE SINGLE FILE
# ============================================================

def analyze_file(tif_path, shapefile_path=None):
    """Complete analysis for one TIF file"""
    try:
        data, mask, boundary_mask = load_data(tif_path, shapefile_path=shapefile_path)
        
        # Only count missing pixels INSIDE India boundary
        if boundary_mask is not None:
            pixels_inside = boundary_mask.sum()
            missing_inside = ((mask == 0) & boundary_mask).sum()
            missing_pct = (missing_inside / pixels_inside * 100) if pixels_inside > 0 else 0
        else:
            missing_pct = (mask == 0).mean() * 100
        
        moran_I = compute_moran(mask)
        largest_patch_pct = largest_missing_patch(data)
        mean, std = compute_stats(data)
        
        return {
            "file": Path(tif_path).name,
            "path": tif_path,
            "missing_%": missing_pct,
            "moran_I": moran_I,
            "largest_patch_%": largest_patch_pct,
            "mean_LST": mean,
            "std_LST": std
        }
    except Exception as e:
        print(f"❌ Error analyzing {Path(tif_path).name}: {e}")
        return None


# ============================================================
# 7. TEMPORAL ΔMORAN
# ============================================================

def delta_moran(file1, file2, shapefile_path=None):
    """Compute change in Moran's I between two files"""
    try:
        _, mask1, _ = load_data(file1, shapefile_path=shapefile_path)
        _, mask2, _ = load_data(file2, shapefile_path=shapefile_path)
        
        I1 = compute_moran(mask1)
        I2 = compute_moran(mask2)
        
        if np.isnan(I1) or np.isnan(I2):
            return np.nan
        
        return abs(I2 - I1)
    except Exception as e:
        print(f"❌ Error computing delta Moran: {e}")
        return np.nan


# ============================================================
# 8. MAIN ANALYSIS
# ============================================================

def main():
    print("=" * 70)
    print("SPATIAL-TEMPORAL ANALYSIS OF LST DATA")
    print("=" * 70)
    
    # Find all clipped TIF files
    pattern = os.path.join(DATE_FOLDER, "*.tif")
    files = sorted(glob.glob(pattern))
    
    if not files:
        print(f"❌ No TIF files found in {DATE_FOLDER}")
        return
    
    # Limit to MAX_FILES if specified
    if MAX_FILES is not None:
        files = files[:MAX_FILES]
    
    print(f"\n📁 Folder: {DATE_FOLDER}")
    print(f"📊 Found {len(files)} files (analyzing)")
    print(f"📍 Output: {OUTPUT_DIR}\n")
    
    # Analyze all files
    print("🔄 Analyzing files...")
    results = []
    
    for i, f in enumerate(files, 1):
        fname = Path(f).name
        print(f"  [{i}/{len(files)}] {fname}...", end=" ")
        res = analyze_file(f, shapefile_path=INDIA_SHAPEFILE)
        if res:
            results.append(res)
            print("✓")
        else:
            print("✗")
    
    if not results:
        print("❌ No files analyzed successfully")
        return
    
    df = pd.DataFrame(results)
    
    # Compute temporal changes
    print("\n🔄 Computing temporal deltas...")
    delta_vals = []
    
    for i in range(len(files) - 1):
        dI = delta_moran(files[i], files[i + 1], shapefile_path=INDIA_SHAPEFILE)
        delta_vals.append(dI)
        print(f"  Δ Moran [{i}->{i+1}]: {dI:.6f}")
    
    df_delta = pd.DataFrame({"delta_moran": delta_vals})
    
    # ============================================================
    # 9. GENERATE PLOTS
    # ============================================================
    
    print("\n📈 Generating plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Spatial-Temporal Analysis: {Path(DATE_FOLDER).name}", fontsize=16)
    
    # Plot 1: Missing %
    ax = axes[0, 0]
    ax.plot(range(len(df)), df['missing_%'], marker='o', linewidth=2, markersize=6)
    ax.set_title("Missing Pixel % over Time")
    ax.set_ylabel("Missing %")
    ax.set_xlabel("Image Index")
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Moran's I
    ax = axes[0, 1]
    ax.plot(range(len(df)), df['moran_I'], marker='s', linewidth=2, markersize=6, color='green')
    ax.set_title("Moran's I (Spatial Autocorrelation)")
    ax.set_ylabel("Moran's I")
    ax.set_xlabel("Image Index")
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Largest Patch
    ax = axes[1, 0]
    ax.plot(range(len(df)), df['largest_patch_%'], marker='^', linewidth=2, markersize=6, color='orange')
    ax.set_title("Largest Missing Patch Size")
    ax.set_ylabel("% of Total Area")
    ax.set_xlabel("Image Index")
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Delta Moran
    ax = axes[1, 1]
    ax.plot(range(len(df_delta)), df_delta['delta_moran'], marker='D', linewidth=2, markersize=6, color='red')
    ax.set_title("Δ Moran's I (Temporal Change)")
    ax.set_ylabel("Absolute Change in I")
    ax.set_xlabel("Transition Index")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, f"spatial_temporal_analysis_{Path(DATE_FOLDER).name}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {plot_path}")
    plt.close()
    
    # ============================================================
    # 10. SAVE RESULTS
    # ============================================================
    
    print("\n💾 Saving results...")
    
    csv_path_main = os.path.join(OUTPUT_DIR, f"spatial_metrics_{Path(DATE_FOLDER).name}.csv")
    df.to_csv(csv_path_main, index=False)
    print(f"  ✓ {csv_path_main}")
    
    csv_path_delta = os.path.join(OUTPUT_DIR, f"temporal_metrics_{Path(DATE_FOLDER).name}.csv")
    df_delta.to_csv(csv_path_delta, index=False)
    print(f"  ✓ {csv_path_delta}")
    
    # Print summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"\nFiles analyzed: {len(df)}")
    print(f"\nMissing Data %:")
    print(f"  Mean:   {df['missing_%'].mean():.2f}%")
    print(f"  Min:    {df['missing_%'].min():.2f}%")
    print(f"  Max:    {df['missing_%'].max():.2f}%")
    
    print(f"\nMoran's I (Spatial Autocorrelation):")
    print(f"  Mean:   {df['moran_I'].mean():.4f}")
    print(f"  Min:    {df['moran_I'].min():.4f}")
    print(f"  Max:    {df['moran_I'].max():.4f}")
    
    print(f"\nLargest Missing Patch %:")
    print(f"  Mean:   {df['largest_patch_%'].mean():.2f}%")
    print(f"  Min:    {df['largest_patch_%'].min():.2f}%")
    print(f"  Max:    {df['largest_patch_%'].max():.2f}%")
    
    print(f"\nMean LST (K):")
    print(f"  Mean:   {df['mean_LST'].mean():.2f}")
    print(f"  Min:    {df['mean_LST'].min():.2f}")
    print(f"  Max:    {df['mean_LST'].max():.2f}")
    
    print(f"\nTemporal Δ Moran's I:")
    valid_deltas = df_delta['delta_moran'].dropna()
    if len(valid_deltas) > 0:
        print(f"  Mean:   {valid_deltas.mean():.6f}")
        print(f"  Max:    {valid_deltas.max():.6f}")
    
    print("\n" + "=" * 70)
    print("✅ Analysis complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
