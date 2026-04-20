"""
Metadata analysis for INSAT GeoTIFFs and HDF5 products.

This script consolidates the notebook-style inspection code into a standalone
CLI-friendly module. It can:
- inspect GeoTIFF metadata and pixel statistics
- inspect HDF5 datasets and print basic dataset metadata
- optionally save quick-look plots

Examples:
  python metadata_analysis.py --file 3RIMG_17FEB2026_2344_L2B_LST_V01R00_LST.tif
  python metadata_analysis.py --file 3RIMG_02JAN2021_0515_L2G_AOD_V01R00.h5 --h5-dataset AOD --h5-lat latitude --h5-lon longitude
"""

from __future__ import annotations

import argparse
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np


def _lazy_imports():
    """Import optional dependencies only when needed."""
    try:
        import h5py
        import matplotlib.pyplot as plt
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "Missing dependencies. Install with: pip install h5py rasterio matplotlib"
        ) from exc
    return h5py, plt, rasterio


def parse_insat_filename(filename: str) -> dict:
    """Parse common INSAT file naming patterns."""
    patterns = [
        r"^(?P<sensor>\w+)_(?P<date>\d{2}[A-Z]{3}\d{4})_(?P<time>\d{4})_(?P<level>\w+)_(?P<product>\w+)_V(?P<version>\d+)R(?P<revision>\d+)(?:_(?P<variable>\w+))?$",
        r"^(?P<sensor>\w+)_(?P<date>\d{2}[A-Z]{3}\d{4})_(?P<time>\d{4})_(?P<level>\w+)_(?P<product>\w+)_V(?P<version>\d+)R(?P<revision>\d+)$",
    ]

    for pattern in patterns:
        match = re.match(pattern, filename)
        if match:
            info = match.groupdict()
            acq_utc = datetime.strptime(info["date"] + info["time"], "%d%b%Y%H%M")
            info["acquisition_utc"] = acq_utc
            info["acquisition_ist"] = acq_utc + timedelta(hours=5, minutes=30)
            return info

    return {"filename": filename, "matched": False}


def print_filename_metadata(file_path: str) -> None:
    """Print metadata inferred from filename."""
    filename = os.path.basename(file_path)
    stem = Path(filename).stem
    info = parse_insat_filename(stem)

    print("\n" + "=" * 48)
    print("FILENAME INFORMATION")
    print("=" * 48)

    if not info.get("matched", True) and "sensor" not in info:
        print(f"Filename does not match expected INSAT patterns: {filename}")
        return

    print(f"Filename            : {filename}")
    print(f"Sensor Code         : {info.get('sensor', '')}")
    print(f"Processing Level    : {info.get('level', '')}")
    print(f"Product             : {info.get('product', '')}")
    if info.get("variable"):
        print(f"Variable            : {info.get('variable')}")
    print(f"Version             : V{info.get('version', '')}R{info.get('revision', '')}")
    print(f"Acquisition Time UTC: {info.get('acquisition_utc')}")
    print(f"Acquisition Time IST: {info.get('acquisition_ist')}")


def analyze_tif(file_path: str, show_plots: bool = False, save_plots: bool = False) -> None:
    """Analyze a GeoTIFF file and print metadata/statistics."""
    h5py, plt, rasterio = _lazy_imports()
    _ = h5py  # h5py not used here; imported to keep dependency check uniform

    print_filename_metadata(file_path)

    with rasterio.open(file_path) as src:
        width = src.width
        height = src.height
        bands = src.count
        crs = src.crs
        bounds = src.bounds
        pixel_size = src.res
        transform = src.transform
        nodata = src.nodata
        dtype = src.dtypes[0]
        data = src.read(1)

        center_lon = (bounds.left + bounds.right) / 2
        center_lat = (bounds.top + bounds.bottom) / 2

        print("\n" + "=" * 48)
        print("BASIC RASTER INFORMATION")
        print("=" * 48)
        print(f"Driver        : {src.driver}")
        print(f"Width         : {width}")
        print(f"Height        : {height}")
        print(f"Bands         : {bands}")
        print(f"Data Type     : {dtype}")
        print(f"NoData Value  : {nodata}")
        print(f"CRS           : {crs}")

        print("\n" + "=" * 48)
        print("SPATIAL INFORMATION")
        print("=" * 48)
        print(f"Pixel Size X : {pixel_size[0]:.6f} degrees")
        print(f"Pixel Size Y : {pixel_size[1]:.6f} degrees")
        print("\nBounds")
        print(f"West  : {bounds.left:.6f}")
        print(f"East  : {bounds.right:.6f}")
        print(f"South : {bounds.bottom:.6f}")
        print(f"North : {bounds.top:.6f}")
        print("\nScene Center")
        print(f"Latitude  : {center_lat:.6f}")
        print(f"Longitude : {center_lon:.6f}")

        print("\n" + "=" * 48)
        print("AFFINE TRANSFORM MATRIX")
        print("=" * 48)
        print(f"| {transform.a:.6f}  {transform.b:.6f}  {transform.c:.6f} |")
        print(f"| {transform.d:.6f}  {transform.e:.6f}  {transform.f:.6f} |")
        print("| 0.000000  0.000000  1.000000 |")

        print("\n" + "=" * 48)
        print("FULL METADATA DICTIONARY")
        print("=" * 48)
        for key, value in src.meta.items():
            print(f"{key:15}: {value}")

        print("\n" + "=" * 48)
        print("DEFAULT TIFF TAGS")
        print("=" * 48)
        tags = src.tags()
        if tags:
            for key, value in tags.items():
                print(f"{key:20}: {value}")
        else:
            print("No default tags found")

        print("\n" + "=" * 48)
        print("PIXEL STATISTICS")
        print("=" * 48)

        if nodata is not None and np.isfinite(nodata):
            valid_data = data[data != nodata]
        else:
            valid_data = data[np.isfinite(data)]

        if valid_data.size == 0:
            print("No valid pixels found")
            return

        print(f"Raw Minimum : {np.nanmin(data)}")
        print(f"Raw Maximum : {np.nanmax(data)}")
        print(f"Raw Mean    : {np.nanmean(data)}")

        print("\nStatistics ignoring NoData")
        print(f"Min      : {np.nanmin(valid_data):.2f}")
        print(f"Max      : {np.nanmax(valid_data):.2f}")
        print(f"Mean     : {np.nanmean(valid_data):.2f}")
        print(f"Std Dev  : {np.nanstd(valid_data):.2f}")

        print("\nTemperature (Celsius)")
        print(f"Min      : {np.nanmin(valid_data) - 273.15:.2f} °C")
        print(f"Max      : {np.nanmax(valid_data) - 273.15:.2f} °C")
        print(f"Mean     : {np.nanmean(valid_data) - 273.15:.2f} °C")

        print("\n" + "=" * 48)
        print("DATA QUALITY")
        print("=" * 48)
        total_pixels = data.size
        valid_pixels = valid_data.size
        missing_pixels = total_pixels - valid_pixels
        missing_percentage = (missing_pixels / total_pixels) * 100 if total_pixels else 0
        print(f"Total Pixels     : {total_pixels}")
        print(f"Valid Pixels     : {valid_pixels}")
        print(f"Missing Pixels   : {missing_pixels}")
        print(f"Missing %        : {missing_percentage:.2f}")

        print("\n" + "=" * 48)
        print("SPATIAL ANALYSIS")
        print("=" * 48)
        km_per_degree = 111
        pixel_km = pixel_size[0] * km_per_degree
        lat_extent = bounds.top - bounds.bottom
        lon_extent = bounds.right - bounds.left
        lat_km = lat_extent * km_per_degree
        lon_km = lon_extent * km_per_degree
        coverage_area = lat_km * lon_km

        print(f"Pixel Resolution (deg) : {pixel_size[0]:.6f}")
        print(f"Pixel Resolution (km)  : {pixel_km:.2f}")
        print(f"Latitude Extent        : {lat_extent:.2f}°")
        print(f"Longitude Extent       : {lon_extent:.2f}°")
        print(f"Approx Coverage Area   : {coverage_area/1e6:.2f} million sq km")

        if show_plots or save_plots:
            masked = np.ma.masked_equal(data, nodata) if nodata is not None else np.ma.masked_invalid(data)
            plt.figure(figsize=(8, 6))
            plt.imshow(masked, cmap="inferno")
            plt.title("INSAT Raster")
            cbar = plt.colorbar()
            cbar.set_label("Value")
            if save_plots:
                out_path = Path(file_path).with_name(Path(file_path).stem + "_preview.png")
                plt.savefig(out_path, dpi=150, bbox_inches="tight")
                print(f"[INFO] Saved preview plot: {out_path}")
            if show_plots:
                plt.show()
            else:
                plt.close()

            plt.figure(figsize=(8, 5))
            plt.hist(valid_data.flatten(), bins=50)
            plt.title("Value Distribution")
            plt.xlabel("Value")
            plt.ylabel("Pixel Count")
            if save_plots:
                out_path = Path(file_path).with_name(Path(file_path).stem + "_hist.png")
                plt.savefig(out_path, dpi=150, bbox_inches="tight")
                print(f"[INFO] Saved histogram: {out_path}")
            if show_plots:
                plt.show()
            else:
                plt.close()


def analyze_h5(
    file_path: str,
    dataset_name: Optional[str] = None,
    lat_name: str = "Latitude",
    lon_name: str = "Longitude",
    time_index: int = 0,
    show_plots: bool = False,
    save_plots: bool = False,
) -> None:
    """Inspect HDF5 metadata and optionally summarize a scientific dataset."""
    h5py, plt, _ = _lazy_imports()

    print_filename_metadata(file_path)

    with h5py.File(file_path, "r") as f:
        print("\n" + "=" * 48)
        print("HDF5 DATASET INFORMATION")
        print("=" * 48)
        print("Datasets inside file:")
        for key in f.keys():
            print(f"- {key}")

        if dataset_name is None:
            dataset_name = next(iter(f.keys()), None)

        if dataset_name is None or dataset_name not in f:
            print("[ERROR] No valid dataset name found in HDF5 file")
            return

        data = f[dataset_name][:]
        print(f"\nSelected dataset: {dataset_name}")
        print(f"Shape: {data.shape}")
        print(f"Dtype: {data.dtype}")

        if lat_name in f and lon_name in f:
            lat = f[lat_name][:]
            lon = f[lon_name][:]
            print(f"Latitude dataset: {lat_name} shape={lat.shape}")
            print(f"Longitude dataset: {lon_name} shape={lon.shape}")
        else:
            lat = lon = None
            print(f"[WARNING] Latitude/longitude datasets not found using {lat_name}/{lon_name}")

        fill_value = f[dataset_name].attrs.get("_FillValue", None)

        if data.ndim == 3:
            data = data[time_index, :, :]
            print(f"Using time slice: {time_index}")

        data = np.asarray(data)
        if fill_value is not None:
            data = data.astype("float32")
            data[data == fill_value] = np.nan

        valid_data = data[np.isfinite(data)]
        if valid_data.size == 0:
            print("[WARNING] No valid data found after masking")
            return

        print("\n" + "=" * 48)
        print("PIXEL STATISTICS")
        print("=" * 48)
        print(f"Minimum : {np.nanmin(valid_data):.4f}")
        print(f"Maximum : {np.nanmax(valid_data):.4f}")
        print(f"Mean    : {np.nanmean(valid_data):.4f}")
        print(f"Std Dev : {np.nanstd(valid_data):.4f}")

        total_pixels = data.size
        valid_pixels = valid_data.size
        missing_pixels = total_pixels - valid_pixels
        print("\n" + "=" * 48)
        print("DATA QUALITY")
        print("=" * 48)
        print(f"Total Pixels   : {total_pixels}")
        print(f"Valid Pixels   : {valid_pixels}")
        print(f"Missing Pixels : {missing_pixels}")
        print(f"Missing %      : {(missing_pixels / total_pixels) * 100:.2f}")

        if show_plots or save_plots:
            plt.figure(figsize=(8, 6))
            plt.imshow(np.ma.masked_invalid(data), cmap="plasma")
            plt.title(dataset_name)
            cbar = plt.colorbar()
            cbar.set_label(dataset_name)
            if save_plots:
                out_path = Path(file_path).with_name(Path(file_path).stem + f".{dataset_name}.preview.png")
                plt.savefig(out_path, dpi=150, bbox_inches="tight")
                print(f"[INFO] Saved preview plot: {out_path}")
            if show_plots:
                plt.show()
            else:
                plt.close()

            plt.figure(figsize=(8, 5))
            plt.hist(valid_data.flatten(), bins=50)
            plt.title(f"{dataset_name} Distribution")
            plt.xlabel(dataset_name)
            plt.ylabel("Pixel Count")
            if save_plots:
                out_path = Path(file_path).with_name(Path(file_path).stem + f".{dataset_name}.hist.png")
                plt.savefig(out_path, dpi=150, bbox_inches="tight")
                print(f"[INFO] Saved histogram: {out_path}")
            if show_plots:
                plt.show()
            else:
                plt.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect INSAT HDF5 or GeoTIFF metadata.")
    parser.add_argument("file", help="Path to .h5 or .tif file")
    parser.add_argument("--type", choices=["auto", "h5", "tif"], default="auto", help="Force file type")
    parser.add_argument("--dataset", default=None, help="HDF5 dataset name to inspect")
    parser.add_argument("--lat-name", default="Latitude", help="Latitude dataset name for HDF5 files")
    parser.add_argument("--lon-name", default="Longitude", help="Longitude dataset name for HDF5 files")
    parser.add_argument("--time-index", type=int, default=0, help="Time slice index for 3D HDF5 datasets")
    parser.add_argument("--show-plots", action="store_true", help="Display plots interactively")
    parser.add_argument("--save-plots", action="store_true", help="Save preview and histogram plots")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    file_path = args.file
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    file_type = args.type
    if file_type == "auto":
        suffix = Path(file_path).suffix.lower()
        if suffix in {".tif", ".tiff"}:
            file_type = "tif"
        elif suffix in {".h5", ".hdf5"}:
            file_type = "h5"
        else:
            raise ValueError("Could not infer file type. Use --type h5 or --type tif")

    if file_type == "tif":
        analyze_tif(file_path, show_plots=args.show_plots, save_plots=args.save_plots)
    else:
        analyze_h5(
            file_path,
            dataset_name=args.dataset,
            lat_name=args.lat_name,
            lon_name=args.lon_name,
            time_index=args.time_index,
            show_plots=args.show_plots,
            save_plots=args.save_plots,
        )


if __name__ == "__main__":
    main()
