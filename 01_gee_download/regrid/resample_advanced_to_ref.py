"""
Resample 5 advanced GEE features to match the existing 18 proxy files' grid.

Reference grid: VIIRS_nightlight_2020_005deg.tif
  shape: (3602, 7202)
  bounds: left=-180.0185, top=90.0342
  pixel size: 0.05 deg
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")

import os
import sys
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


PROXY_DIR = CINEI_WORK + "/cinei_v2.1/static/proxy"
REF_FILE = "VIIRS_nightlight_2020_005deg.tif"

FILES_TO_RESAMPLE = [
    "VIIRS_nightlight_CV_2020_005deg.tif",
    "VIIRS_winter_summer_ratio_2020_005deg.tif",
    "TROPOMI_NO2_SO2_ratio_2020_005deg.tif",
    "TROPOMI_HCHO_2020_005deg.tif",
    "TROPOMI_CO_2020_005deg.tif",
]


def resample_to_ref(src_path, ref_path, out_path, resampling=Resampling.bilinear):
    with rasterio.open(ref_path) as ref:
        ref_transform = ref.transform
        ref_crs = ref.crs
        ref_shape = ref.shape

    with rasterio.open(src_path) as src:
        src_data = src.read(1)
        src_nodata = src.nodata if src.nodata is not None else -9999

        dst_data = np.full(ref_shape, -9999.0, dtype=np.float32)

        reproject(
            source=src_data.astype(np.float32),
            destination=dst_data,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            src_nodata=src_nodata,
            dst_nodata=-9999.0,
            resampling=resampling,
        )

        profile = {
            "driver": "GTiff",
            "height": ref_shape[0],
            "width": ref_shape[1],
            "count": 1,
            "dtype": "float32",
            "crs": ref_crs,
            "transform": ref_transform,
            "nodata": -9999.0,
            "compress": "LZW",
            "tiled": True,
        }

        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(dst_data, 1)

    return dst_data


def main():
    os.chdir(PROXY_DIR)

    if not os.path.exists(REF_FILE):
        print(f"ERROR: Reference file not found: {REF_FILE}")
        sys.exit(1)

    with rasterio.open(REF_FILE) as ref:
        print("=" * 70)
        print(f"REFERENCE: {REF_FILE}")
        print(f"  shape:     {ref.shape}")
        print(f"  bounds:    {ref.bounds}")
        print(f"  transform: {ref.transform}")
        print(f"  crs:       {ref.crs}")
        print("=" * 70)
        print()

    for src_file in FILES_TO_RESAMPLE:
        if not os.path.exists(src_file):
            print(f"SKIP (not found): {src_file}")
            continue

        out_file = src_file.replace("_2020_005deg.tif", "_2020_005deg_aligned.tif")
        print(f"Resampling: {src_file}")
        print(f"  -> {out_file}")

        with rasterio.open(src_file) as src:
            print(f"  src bounds: {src.bounds}")
            src_arr = src.read(1)
            valid_in = src_arr[(src_arr != -9999) & np.isfinite(src_arr)]
            print(f"  src valid pixels: {len(valid_in):,}")
            if len(valid_in) > 0:
                print(f"  src range: [{valid_in.min():.4g}, {valid_in.max():.4g}], mean={valid_in.mean():.4g}")

        dst_arr = resample_to_ref(src_file, REF_FILE, out_file)

        valid_out = dst_arr[(dst_arr != -9999) & np.isfinite(dst_arr)]
        print(f"  dst valid pixels: {len(valid_out):,}")
        if len(valid_out) > 0:
            print(f"  dst range: [{valid_out.min():.4g}, {valid_out.max():.4g}], mean={valid_out.mean():.4g}")

        with rasterio.open(out_file) as dst:
            with rasterio.open(REF_FILE) as ref:
                bounds_match = (
                    abs(dst.bounds.left - ref.bounds.left) < 1e-9
                    and abs(dst.bounds.top - ref.bounds.top) < 1e-9
                )
                shape_match = dst.shape == ref.shape
                print(f"  bounds match ref: {bounds_match}")
                print(f"  shape  match ref: {shape_match}")
        print()

    print("=" * 70)
    print("Done. Aligned files written with suffix _aligned.tif")
    print("=" * 70)


if __name__ == "__main__":
    main()
