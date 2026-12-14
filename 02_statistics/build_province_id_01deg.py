"""
Build a 0.1 deg province ID mask aligned to the MEIC 0.1 deg grid.

Mirrors scripts/build_province_id.py but:
  - reference grid is the MEIC 0.1 deg file (500 x 800, lon 70.05..149.95,
    lat 59.95..10.05 i.e. NORTH-DOWN / descending),
  - same GADM CHN level-1 shapefile and the same NAME_1 alphabetical numbering
    (1..33) as the 0.25 deg mask, so province IDs match province_id_mapping.csv,
  - latitude orientation handled from the actual MEIC lat array (no blind flip).

Output: china_province_id_01deg.nc on the MEIC grid.

Run (geo_io env):
    python build_province_id_01deg.py
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")

from pathlib import Path
import numpy as np
import xarray as xr
import geopandas as gpd
from rasterio.transform import from_origin
from rasterio.features import rasterize

# ---- paths (fill SHP_PATH with the GADM shp used by the 0.25 deg script) ----
SHP_PATH   = Path(CINEI_WORK + "/cinei_v2.1/static/gadm/gadm41_CHN_1.shp")  # CONFIRM
MEIC_PATH  = Path(CINEI_EMISSION_DATA + "/meic/MEIC0.1/NOx_0.1x0.1.nc")
OUT_DIR    = Path(CINEI_WORK + "/cinei_v2.1/static/province_mask")
OUT_NC     = OUT_DIR / "china_province_id_01deg.nc"
OUT_CSV    = OUT_DIR / "province_id_mapping_01deg.csv"


def main():
    # reference grid from MEIC
    meic = xr.open_dataset(MEIC_PATH, mask_and_scale=False)
    lat = meic.lat.values.astype(float)
    lon = meic.lon.values.astype(float)
    meic.close()
    H, W = len(lat), len(lon)
    dlat = abs(lat[1] - lat[0])
    dlon = abs(lon[1] - lon[0])
    lat_descending = lat[1] < lat[0]
    print(f"MEIC grid: {H} x {W}, pixel {dlat:.3f} x {dlon:.3f}")
    print(f"  lat {lat[0]:.3f} -> {lat[-1]:.3f} "
          f"({'descending/north-down' if lat_descending else 'ascending/south-up'})")
    print(f"  lon {lon[0]:.3f} -> {lon[-1]:.3f}")

    # transform always describes a NORTH-UP raster (top-left origin)
    top  = max(lat) + dlat / 2
    left = min(lon) - dlon / 2
    transform = from_origin(left, top, dlon, dlat)

    # provinces: GADM level 1, dissolve by NAME_1, alphabetical numbering 1..N
    gdf = gpd.read_file(SHP_PATH)
    print(f"\nLoaded {len(gdf)} rows from {SHP_PATH.name}")
    gdf = gdf.dissolve(by="NAME_1", as_index=False).sort_values("NAME_1").reset_index(drop=True)
    gdf["province_id"] = np.arange(1, len(gdf) + 1, dtype=np.int16)
    print(f"{len(gdf)} provinces")
    gdf[["province_id", "NAME_1"]].to_csv(OUT_CSV, index=False)

    shapes = [(geom, int(pid)) for geom, pid in zip(gdf.geometry, gdf["province_id"])]
    grid_north_up = rasterize(shapes, out_shape=(H, W), transform=transform,
                              fill=0, dtype=np.int16, all_touched=False)

    # match raster row order to the MEIC lat order:
    # rasterize output is north-up (row 0 = northmost). If MEIC lat is also
    # descending (north first), keep as is; if ascending, flip.
    province_grid = grid_north_up if lat_descending else grid_north_up[::-1, :]

    n_china = int(np.count_nonzero(province_grid))
    print(f"China cells: {n_china:,} / {province_grid.size:,} "
          f"({100*n_china/province_grid.size:.1f}%)")
    for _, row in gdf.iterrows():
        pid = int(row["province_id"])
        print(f"  {pid:2d} {row['NAME_1']:<18s} {int(np.sum(province_grid==pid)):>6,} cells")

    out = xr.Dataset(
        {"province_id": (("lat", "lon"), province_grid.astype(np.int16),
                         {"long_name": "China province ID",
                          "description": "0=outside China; 1-33 per mapping CSV",
                          "_FillValue": np.int16(0)})},
        coords={"lat": ("lat", lat, {"units": "degrees_north"}),
                "lon": ("lon", lon, {"units": "degrees_east"})},
        attrs={"title": "China province ID mask on MEIC 0.1 deg grid",
               "source_shapefile": str(SHP_PATH),
               "method": "rasterio.features.rasterize, all_touched=False"},
    )
    out.to_netcdf(OUT_NC)
    print(f"\nwrote {OUT_NC}")


if __name__ == "__main__":
    main()
