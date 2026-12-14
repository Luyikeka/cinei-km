"""
OSM roads -> 0.05 deg CINEI grid, v4.

v3 finished all computation but crashed (double free) at the rasterio GeoTIFF
write, in both the cinei_v21 and a clean geo_io env. The likely cause is a
non-contiguous numpy array (built by the row-chunked block_sum) handed to
rasterio's C writer. v4 forces a contiguous float32 array before writing, and
also saves a .npy as a safety net.

Output: v21_005_road_density.tif (+ .npy) on the 0.05 deg grid (1600 x 1000).

Run:
    python cinei_v21_roads_local_v4.py --gpkg ./osm/roads_cn.gpkg --out_dir ./features_005
"""

import os, argparse, gc
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from rasterio.features import rasterize

LON0, LAT0, RES = 70.0, 60.0, 0.05
W, H = 1600, 1000
DST_T = from_origin(LON0, LAT0, RES, RES)
DST_CRS = "EPSG:4326"

FINE = 10
fW, fH = W * FINE, H * FINE
FINE_T = from_origin(LON0, LAT0, RES / FINE, RES / FINE)

WEIGHTS = {
    "motorway": 5.0, "motorway_link": 4.0,
    "trunk": 4.0, "trunk_link": 3.0,
    "primary": 3.0, "primary_link": 2.5,
    "secondary": 2.0, "tertiary": 1.0,
}


def block_sum(fine, n):
    out = np.zeros((H, W), dtype="float32")
    for i in range(H):
        band = fine[i * n:(i + 1) * n, :]
        out[i, :] = band.reshape(n, W, n).sum(axis=(0, 2))
    return out


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)

    print("reading roads...")
    g = gpd.read_file(a.gpkg, layer="roads")
    g = g[g["highway"].isin(WEIGHTS.keys())].copy()
    if g.crs is None:
        g.set_crs(DST_CRS, inplace=True)
    elif g.crs.to_epsg() != 4326:
        g = g.to_crs(DST_CRS)
    print(f"  {len(g)} major road segments")

    grid = np.zeros((H, W), dtype="float32")
    for cls, w in WEIGHTS.items():
        sub = g[g["highway"] == cls]
        if len(sub) == 0:
            continue
        burned = rasterize(
            ((geom, 1) for geom in sub.geometry if geom is not None),
            out_shape=(fH, fW), transform=FINE_T,
            fill=0, all_touched=True, dtype="uint8",
        )
        grid += block_sum(burned.astype("float32"), FINE) * w
        del burned
        gc.collect()
        print(f"  done {cls} (weight {w})")

    # force a clean contiguous float32 array (this is the fix for the double free)
    grid = np.ascontiguousarray(grid, dtype="float32")
    print(f"grid stats: nonzero={int((grid > 0).sum())}, "
          f"max={float(grid.max()):.1f}, shape={grid.shape}, "
          f"contiguous={grid.flags['C_CONTIGUOUS']}")

    # safety net: numpy save (does not touch GDAL)
    np.save(os.path.join(a.out_dir, "v21_005_road_density.npy"), grid)
    print("saved .npy ok")

    out = os.path.join(a.out_dir, "v21_005_road_density.tif")
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32",
                crs=DST_CRS, transform=DST_T, compress="deflate")
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(grid, 1)
        dst.set_band_description(1, "road_density")
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpkg", default="./osm/roads_cn.gpkg")
    ap.add_argument("--out_dir", default="./features_005")
    main(ap.parse_args())
