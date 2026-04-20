"""
Visualize detected cloud/missing pixel clusters on a map.

Usage:
  python visualize_clusters.py file_clipped.tif India_Country.shp
"""

import argparse
import numpy as np
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import ndimage
from pathlib import Path


def visualize_clusters(tif_file, boundary_file, output_file=None):
    """
    Visualize missing pixel clusters on a map.
    
    Args:
        tif_file: Path to clipped TIF file
        boundary_file: Path to India boundary shapefile
        output_file: Path to save visualization
    """
    print("[INFO] Loading data...")
    
    # Load TIF
    with rasterio.open(tif_file) as src:
        data = src.read(1)
        nodata = src.nodata
        bounds = src.bounds
        crs = src.crs
    
    # Create missing mask
    missing_mask = np.isnan(data) | (data == nodata)
    print(f"[INFO] Missing pixels: {np.sum(missing_mask)} ({np.sum(missing_mask)/data.size*100:.2f}%)")
    
    # Label connected components
    print("[INFO] Detecting clusters...")
    # Use structure=ndimage.generate_binary_structure(2, 2) for 8-connectivity (diagonal connections)
    structure = ndimage.generate_binary_structure(2, 2)  # 8-connectivity
    labeled_array, num_clusters = ndimage.label(missing_mask, structure=structure)
    print(f"[INFO] Found {num_clusters} clusters (using 8-connectivity)")
    
    # Get cluster sizes
    cluster_sizes = np.bincount(labeled_array.flatten())
    cluster_sizes = cluster_sizes[1:]  # Remove background (0)
    
    # Sort by size
    sorted_clusters = np.argsort(-cluster_sizes)
    
    print("\n[INFO] Top 10 clusters:")
    for i, cluster_id in enumerate(sorted_clusters[:10]):
        size = cluster_sizes[cluster_id]
        percent = (size / np.sum(missing_mask)) * 100
        print(f"  {i+1}. Cluster {cluster_id+1}: {size:,} pixels ({percent:.2f}%)")
    
    # Create visualization
    print("\n[INFO] Creating visualization...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: Original data with missing pixels
    ax1 = axes[0]
    valid_data = np.ma.array(data, mask=missing_mask)
    im1 = ax1.imshow(valid_data, cmap='RdYlBu_r', origin='upper')
    ax1.set_title('LST Data (Valid Pixels)', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=ax1, label='Temperature (K)')
    ax1.set_xlabel('Pixel X')
    ax1.set_ylabel('Pixel Y')
    
    # Plot 2: Cluster visualization
    ax2 = axes[1]
    
    # Create colored cluster map
    cluster_map = np.zeros_like(labeled_array, dtype=float)
    for cluster_id in range(1, num_clusters + 1):
        cluster_map[labeled_array == cluster_id] = cluster_sizes[cluster_id - 1]
    
    # Log scale for better visibility
    cluster_map_display = np.log10(cluster_map + 1)
    im2 = ax2.imshow(cluster_map_display, cmap='tab20', origin='upper', interpolation='nearest')
    ax2.set_title(f'Missing Pixel Clusters (log scale, {num_clusters} clusters)', 
                  fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=ax2, label='Log10(Cluster Size)')
    ax2.set_xlabel('Pixel X')
    ax2.set_ylabel('Pixel Y')
    
    # Overlay boundary if available
    try:
        boundary = gpd.read_file(boundary_file)
        if boundary.crs != crs:
            boundary = boundary.to_crs(crs)
        
        # Draw boundary on both plots
        for ax in axes:
            for geom in boundary.geometry:
                if geom.geom_type == 'Polygon':
                    x, y = geom.exterior.xy
                    ax.plot(x, y, 'r-', linewidth=1, alpha=0.5, label='India Boundary')
                elif geom.geom_type == 'MultiPolygon':
                    for poly in geom.geoms:
                        x, y = poly.exterior.xy
                        ax.plot(x, y, 'r-', linewidth=1, alpha=0.5)
    except Exception as e:
        print(f"[WARNING] Could not overlay boundary: {e}")
    
    plt.tight_layout()
    
    # Save
    if output_file is None:
        output_file = f"clusters_{Path(tif_file).stem}.png"
    
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n[SUCCESS] Visualization saved to: {output_file}")
    
    # Print statistics
    print("\n" + "="*70)
    print("CLUSTER STATISTICS")
    print("="*70)
    print(f"Total clusters: {num_clusters}")
    print(f"Total missing pixels: {np.sum(missing_mask):,}")
    print(f"Largest cluster: {np.max(cluster_sizes):,} pixels ({np.max(cluster_sizes)/np.sum(missing_mask)*100:.2f}%)")
    print(f"Average cluster size: {np.mean(cluster_sizes):.0f} pixels")
    print(f"Median cluster size: {np.median(cluster_sizes):.0f} pixels")
    print(f"Std dev: {np.std(cluster_sizes):.0f} pixels")
    print("="*70)
    
    return labeled_array, num_clusters, cluster_sizes


def create_detailed_cluster_map(tif_file, labeled_array, cluster_sizes, output_file=None):
    """
    Create a detailed colored map where each cluster is a distinct color.
    
    Args:
        tif_file: Path to original TIF
        labeled_array: Labeled cluster array
        cluster_sizes: Array of cluster sizes
        output_file: Output path
    """
    print("\n[INFO] Creating detailed cluster color map...")
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create RGB image with different color per cluster
    num_clusters = len(cluster_sizes)
    
    # Create indexed image for colormapping
    display_array = np.zeros_like(labeled_array, dtype=float)
    for cluster_id in range(1, num_clusters + 1):
        display_array[labeled_array == cluster_id] = cluster_id
    
    # Use a colormap with many colors
    im = ax.imshow(display_array, cmap='tab20c', origin='upper', interpolation='nearest')
    ax.set_title(f'All Detected Missing Pixel Clusters ({num_clusters} clusters)', 
                 fontsize=13, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label='Cluster ID')
    ax.set_xlabel('Pixel X')
    ax.set_ylabel('Pixel Y')
    
    # Add text with cluster info
    textstr = f'Clusters: {num_clusters}\nLargest: {np.max(cluster_sizes):,} px\nAvg: {np.mean(cluster_sizes):.0f} px'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    if output_file is None:
        output_file = f"detailed_clusters_{Path(tif_file).stem}.png"
    
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"[SUCCESS] Detailed cluster map saved to: {output_file}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Visualize missing pixel clusters from LST file"
    )
    parser.add_argument("tif_file", help="Path to clipped TIF file")
    parser.add_argument("boundary_file", help="Path to India boundary shapefile")
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output image file (default: clusters_<filename>.png)"
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Also create detailed cluster color map"
    )
    return parser


def main():
    args = build_parser().parse_args()
    
    labeled_array, num_clusters, cluster_sizes = visualize_clusters(
        args.tif_file, 
        args.boundary_file,
        args.output
    )
    
    if args.detailed:
        detailed_output = args.output.replace('.png', '_detailed.png') if args.output else None
        create_detailed_cluster_map(args.tif_file, labeled_array, cluster_sizes, detailed_output)


if __name__ == "__main__":
    main()
