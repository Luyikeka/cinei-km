"""
Merge all CINEI v2.1 features into one flat training table.

Reads three aligned npy stacks (all on the 1000x1600, origin 70/60, 0.05 deg
grid) and writes a single parquet: one row per 0.05 deg cell, columns lon, lat,
then 43 feature columns. No rasterio writes (avoids the GeoTIFF close crash).

  old : cinei_v21_oldfeatures_005.npy   (23 bands) + _bands.txt
  new : cinei_v21_newfeatures_005.npy   (19 bands) + _bands.txt
  road: v21_005_road_density.npy        (1 band)

Run (geo_io or cinei_v21 env; only needs numpy + pandas + pyarrow):
    python cinei_v21_merge_table.py --dir ./features_005
"""

import os, argparse
import numpy as np
import pandas as pd

LON0, LAT0, RES, W, H = 70.0, 60.0, 0.05, 1600, 1000


def load_stack(d, npy, txt):
    arr = np.load(os.path.join(d, npy))
    names = open(os.path.join(d, txt)).read().strip().split("\n")
    assert arr.shape[0] == len(names), f"{npy}: {arr.shape[0]} bands vs {len(names)} names"
    return arr, names


def main(a):
    d = a.dir
    cols = {}

    # coordinates (cell centres)
    lon = LON0 + (np.arange(W) + 0.5) * RES
    lat = LAT0 - (np.arange(H) + 0.5) * RES
    LON, LAT = np.meshgrid(lon, lat)
    cols["lon"] = LON.ravel().astype("float32")
    cols["lat"] = LAT.ravel().astype("float32")

    # old features (prefix to avoid name clashes, e.g. nightlight appears in both)
    old, old_names = load_stack(d, "cinei_v21_oldfeatures_005.npy",
                                "cinei_v21_oldfeatures_005_bands.txt")
    for i, n in enumerate(old_names):
        cols[f"old_{n}"] = old[i].ravel()

    # new features
    new, new_names = load_stack(d, "cinei_v21_newfeatures_005.npy",
                                "cinei_v21_newfeatures_005_bands.txt")
    for i, n in enumerate(new_names):
        cols[f"new_{n}"] = new[i].ravel()

    # road
    road = np.load(os.path.join(d, "v21_005_road_density.npy"))
    cols["new_road_density"] = road.ravel()

    df = pd.DataFrame(cols)
    n_feat = df.shape[1] - 2
    print(f"table: {df.shape[0]} rows, {df.shape[1]} cols ({n_feat} features + lon/lat)")
    print("feature columns:")
    for c in df.columns:
        if c in ("lon", "lat"):
            continue
        print(f"  {c}")

    out = os.path.join(d, "cinei_v21_features_all_005.parquet")
    df.to_parquet(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./features_005")
    main(ap.parse_args())
