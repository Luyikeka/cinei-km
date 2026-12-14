"""
Build a province ID mask aligned to the CINEI v1.1 grid (0.25 degrees, 200x320).

Each cell gets:
  province_id = 1..31 if center falls inside a Chinese province polygon
  province_id = 0     if outside China
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")

import csv
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
import xarray as xr


SHP_PATH = Path(CINEI_WORK + "/cinei_v2.1/static/gadm/gadm41_CHN_1.shp")
CINEI_PATH = Path(CINEI_EMISSION_DATA + "/CINEIv1.1/NOx_2020.nc")
OUT_DIR = Path(CINEI_WORK + "/cinei_v2.1/static/province_mask")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NC = OUT_DIR / "china_province_id_025deg.nc"
OUT_CSV = OUT_DIR / "province_id_mapping.csv"


def main():
    cinei = xr.open_dataset(CINEI_PATH)
    lat = cinei.lat.values
    lon = cinei.lon.values
    cinei.close()

    print(f"CINEI grid: {len(lat)} x {len(lon)}")
    print(f"  lat: {lat[0]:.3f} to {lat[-1]:.3f} "
          f"({'ascending' if lat[1] > lat[0] else 'descending'})")
    print(f"  lon: {lon[0]:.3f} to {lon[-1]:.3f}")

    dlat = abs(lat[1] - lat[0])
    dlon = abs(lon[1] - lon[0])
    print(f"  pixel: {dlat:.3f} x {dlon:.3f} deg")

    top = lat.max() + dlat / 2
    left = lon.min() - dlon / 2
    transform = from_origin(left, top, dlon, dlat)
    height = len(lat)
    width = len(lon)

    gdf = gpd.read_file(SHP_PATH)
    print(f"\nLoaded {len(gdf)} rows from GADM CHN level 1")

    gdf_dissolved = gdf.dissolve(by="NAME_1", as_index=False)
    gdf_dissolved = gdf_dissolved.sort_values("NAME_1").reset_index(drop=True)
    gdf_dissolved["province_id"] = np.arange(1, len(gdf_dissolved) + 1, dtype=np.int16)
    print(f"After merge by NAME_1: {len(gdf_dissolved)} unique provinces")
    print()
    for _, row in gdf_dissolved.iterrows():
        print(f"  {row['province_id']:2d}: {row['NAME_1']}")

    gdf_dissolved[["province_id", "NAME_1"]].to_csv(OUT_CSV, index=False)
    print(f"\nWrote mapping: {OUT_CSV}")

    shapes = [(geom, int(pid)) for geom, pid
              in zip(gdf_dissolved.geometry, gdf_dissolved["province_id"])]

    print(f"\nRasterizing {len(shapes)} provinces onto "
          f"{height}x{width} grid (0 = outside China)...")
    province_grid_north_up = rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.int16,
        all_touched=False,
    )

    province_grid = province_grid_north_up[::-1, :]

    n_china = np.count_nonzero(province_grid)
    n_total = province_grid.size
    print(f"  China cells: {n_china:,} / {n_total:,} "
          f"({100*n_china/n_total:.1f}%)")

    print(f"\n  Cells per province:")
    for _, row in gdf_dissolved.iterrows():
        pid = int(row["province_id"])
        count = int(np.sum(province_grid == pid))
        print(f"    {pid:2d} {row['NAME_1']:<20s} {count:>5,} cells")

    out = xr.Dataset(
        data_vars={
            "province_id": (
                ("lat", "lon"),
                province_grid.astype(np.int16),
                {
                    "long_name": "China province ID",
                    "description": "0=outside China; 1-N=province ID per mapping CSV",
                    "_FillValue": np.int16(0),
                },
            ),
        },
        coords={
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        attrs={
            "title": "China province ID mask on CINEI v1.1 0.25 deg grid",
            "source_shapefile": str(SHP_PATH),
            "method": "rasterio.features.rasterize, all_touched=False (cell center)",
            "shapefile_version": "GADM 4.1 CHN level 1, July 2022",
        },
    )
    out.to_netcdf(OUT_NC)
    print(f"\nWrote: {OUT_NC} ({OUT_NC.stat().st_size/1024:.1f} KB)")
    print("\nDone.")


if __name__ == "__main__":
    main()
