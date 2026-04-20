import argparse
import importlib
import os
from pathlib import Path

import numpy as np


def convert_h5_file(
    h5_file_path,
    output_tif_path=None,
    lst_var="LST",
    lat_var="Latitude",
    lon_var="Longitude",
    time_index=0,
    resolution=0.02,
    radius_of_influence=50000,
    fallback_fill_value=-999.0,
):
    """Convert INSAT-3DR LST HDF5 swath data to a gridded GeoTIFF."""
    try:
        rasterio = importlib.import_module("rasterio")
        xr = importlib.import_module("xarray")
        geometry = importlib.import_module("pyresample.geometry")
        kd_tree = importlib.import_module("pyresample.kd_tree")
        from_bounds = importlib.import_module("rasterio.transform").from_bounds
    except ImportError as exc:
        raise ImportError(
            "Missing dependencies. Install with: pip install xarray pyresample rasterio"
        ) from exc

    if not os.path.exists(h5_file_path):
        raise FileNotFoundError(f"Input file not found: {h5_file_path}")

    if output_tif_path is None:
        base_name = os.path.splitext(os.path.basename(h5_file_path))[0]
        output_tif_path = os.path.join(os.path.dirname(h5_file_path), f"{base_name}.tif")

    os.makedirs(os.path.dirname(output_tif_path) or ".", exist_ok=True)

    print(f"\n[INFO] Loading: {h5_file_path}")
    ds = xr.open_dataset(h5_file_path)

    if lst_var not in ds or lat_var not in ds or lon_var not in ds:
        available = ", ".join(ds.variables.keys())
        raise KeyError(
            f"Expected variables ({lst_var}, {lat_var}, {lon_var}) not found. "
            f"Available variables: {available}"
        )

    lst_da = ds[lst_var]
    if "time" in lst_da.dims:
        lst = lst_da.isel(time=time_index).values
    elif lst_da.ndim > 2:
        # Fallback for products with an unnamed leading axis.
        lst = lst_da.isel({lst_da.dims[0]: time_index}).values
    else:
        lst = lst_da.values

    lat = ds[lat_var].values
    lon = ds[lon_var].values

    # Respect product fill value metadata when available.
    fill_value = lst_da.attrs.get("_FillValue", fallback_fill_value)
    lst = lst.astype("float32")
    lst[lst == fill_value] = np.nan

    print("[INFO] Defining swath geometry")
    swath_def = geometry.SwathDefinition(lons=lon, lats=lat)

    lon_min, lon_max = np.nanmin(lon), np.nanmax(lon)
    lat_min, lat_max = np.nanmin(lat), np.nanmax(lat)

    lon_grid = np.arange(lon_min, lon_max, resolution)
    lat_grid = np.arange(lat_max, lat_min, -resolution)
    lon2d, lat2d = np.meshgrid(lon_grid, lat_grid)

    grid_def = geometry.GridDefinition(lons=lon2d, lats=lat2d)

    print("[INFO] Resampling swath to regular grid")
    result = kd_tree.resample_nearest(
        source_geo_def=swath_def,
        data=lst,
        target_geo_def=grid_def,
        radius_of_influence=radius_of_influence,
        fill_value=np.nan,
    ).astype("float32")

    transform = from_bounds(
        lon_min, lat_min, lon_max, lat_max, result.shape[1], result.shape[0]
    )

    with rasterio.open(
        output_tif_path,
        "w",
        driver="GTiff",
        height=result.shape[0],
        width=result.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
        compress="LZW",
    ) as dst:
        dst.write(result, 1)

    ds.close()
    print(f"[SUCCESS] GeoTIFF saved: {output_tif_path}")
    return output_tif_path


def convert_directory(
    input_dir,
    output_dir=None,
    file_pattern="*.h5",
    resolution=0.02,
    radius_of_influence=50000,
):
    """Convert all matching H5 files in a directory to GeoTIFF."""
    input_dir = Path(input_dir)
    if output_dir is None:
        output_dir = input_dir
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    h5_files = sorted(input_dir.glob(file_pattern))
    if not h5_files:
        print(f"[WARNING] No files matching '{file_pattern}' found in {input_dir}")
        return []

    print(f"[INFO] Found {len(h5_files)} files to convert")
    converted = []
    failed = 0

    for idx, h5_path in enumerate(h5_files, start=1):
        print(f"\n[{idx}/{len(h5_files)}] Converting {h5_path.name}")
        out_tif = output_dir / f"{h5_path.stem}.tif"
        try:
            convert_h5_file(
                str(h5_path),
                output_tif_path=str(out_tif),
                resolution=resolution,
                radius_of_influence=radius_of_influence,
            )
            converted.append(str(out_tif))
        except Exception as exc:
            failed += 1
            print(f"[ERROR] Failed for {h5_path.name}: {exc}")

    print(f"\n[SUMMARY] Converted {len(converted)} files, {failed} failed")
    return converted


def build_parser():
    parser = argparse.ArgumentParser(
        description="INSAT-3DR LST HDF5 to GeoTIFF converter (swath to grid)."
    )
    parser.add_argument("input_path", help="Input H5 file or directory")
    parser.add_argument(
        "output_path",
        nargs="?",
        default=None,
        help="Output TIF path (single file) or output directory (directory mode)",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.02,
        help="Target grid resolution in degrees (default: 0.02)",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=50000,
        help="Resampling search radius in meters (default: 50000)",
    )
    parser.add_argument(
        "--pattern",
        default="*.h5",
        help="File pattern for directory mode (default: *.h5)",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    input_path = Path(args.input_path)

    if input_path.is_file():
        convert_h5_file(
            str(input_path),
            output_tif_path=args.output_path,
            resolution=args.resolution,
            radius_of_influence=args.radius,
        )
    elif input_path.is_dir():
        convert_directory(
            str(input_path),
            output_dir=args.output_path,
            file_pattern=args.pattern,
            resolution=args.resolution,
            radius_of_influence=args.radius,
        )
    else:
        raise FileNotFoundError(f"Path not found: {input_path}")
