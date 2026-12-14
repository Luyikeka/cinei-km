"""
CINEI v2.1 plan Y local regridding, v2 (robust).

Same outputs as v1 but hardened against the malloc/double-free crashes seen on
Levante:
  - every array forced contiguous float32 before any C-level call,
  - texture computed with an explicit contiguous copy,
  - distance transform wrapped so a failure does not kill the whole run,
  - per-feature .npy saved as a safety net before the GeoTIFF write,
  - tiny negative density residuals clipped to 0,
  - existing output files removed before writing (avoids the
    "TIFFReadDirectory failed" from a half-written residual).

Run (geo_io env):
    python cinei_v21_regrid_local_v2.py \
        --gee_dir ./gee_exports --plants124 ./china_coalplants_124.csv \
        --out_dir ./features_005
"""

import os, glob, argparse
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from scipy.ndimage import uniform_filter, distance_transform_edt

LON0, LAT0, RES = 70.0, 60.0, 0.05
W, H = 1600, 1000
DST_T = from_origin(LON0, LAT0, RES, RES)
DST_CRS = "EPSG:4326"


def C(a):
    return np.ascontiguousarray(a, dtype="float32")


def regrid(path, band=1, resampling=Resampling.average):
    with rasterio.open(path) as src:
        dst = np.full((H, W), np.nan, dtype="float32")
        reproject(
            source=rasterio.band(src, band), destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=DST_T, dst_crs=DST_CRS, resampling=resampling,
        )
    return C(dst)


def find(gee_dir, prefix, ext="tif"):
    hits = glob.glob(os.path.join(gee_dir, prefix + f"*.{ext}"))
    if not hits:
        raise FileNotFoundError(f"no {prefix}*.{ext} in {gee_dir}")
    return sorted(hits)[0]


def texture(arr, base):
    out = {}
    a = C(np.nan_to_num(arr, nan=0.0))
    for w in (3, 5, 9):
        m = C(uniform_filter(a, size=w, mode="nearest"))
        m2 = C(uniform_filter(a * a, size=w, mode="nearest"))
        out[f"{base}_mean{w}"] = m
        out[f"{base}_std{w}"] = C(np.sqrt(np.clip(m2 - m * m, 0, None)))
    return out


def bin_points(df, val_col=None, coal=False):
    df = df.rename(columns={"longitude": "lon", "latitude": "lat"})
    col = ((df["lon"].values - LON0) / RES).astype(int)
    row = ((LAT0 - df["lat"].values) / RES).astype(int)
    ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    col, row = col[ok], row[ok]
    grid = np.zeros((H, W), dtype="float32")
    if coal:
        vals = (df["fuel1"].astype(str).str.lower().eq("coal").values[ok]).astype("float32")
    elif val_col is not None:
        vals = pd.to_numeric(df[val_col], errors="coerce").fillna(0).values[ok].astype("float32")
    else:
        vals = np.ones(ok.sum(), dtype="float32")
    np.add.at(grid, (row, col), vals)
    return C(grid)


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    feats = {}

    print("regridding rasters...")
    feats["ntl_blackmarble"] = regrid(find(a.gee_dir, "v21_005_ntl_blackmarble"))
    feats["ghs_built_v"]     = C(np.clip(regrid(find(a.gee_dir, "v21_005_ghs_built_v")), 0, None))
    feats["ghs_pop"]         = C(np.clip(regrid(find(a.gee_dir, "v21_005_ghs_pop")), 0, None))
    sea_frac                 = regrid(find(a.gee_dir, "v21_005_sea"))
    feats["sea_frac"]        = sea_frac
    dw_path = find(a.gee_dir, "v21_005_dw_classes")
    for i, nm in enumerate(["dw_crops", "dw_trees", "dw_grass", "dw_bare"], start=1):
        feats[nm] = regrid(dw_path, band=i)
    print("  rasters done")

    print("texture...")
    feats.update(texture(feats["ntl_blackmarble"], "ntl"))

    print("coast distance...")
    try:
        sea_mask = np.nan_to_num(sea_frac, nan=0.0) > 0.5
        cell_km = RES * 111.32
        feats["dist_coast_km"] = C(distance_transform_edt(~sea_mask) * cell_km)
    except Exception as e:
        print("  distance_transform_edt failed, filling zeros:", e)
        feats["dist_coast_km"] = np.zeros((H, W), dtype="float32")

    print("point sources...")
    gppd = pd.read_csv(find(a.gee_dir, "v21_005_gppd_points", ext="csv"))
    feats["pp_capacity_mw"] = bin_points(gppd, val_col="capacitymw")
    feats["pp_count"]       = bin_points(gppd)
    feats["pp_fuel_coal"]   = C((bin_points(gppd, coal=True) > 0).astype("float32"))
    p124 = pd.read_csv(a.plants124)
    feats["pp_nox_emis"]    = bin_points(p124, val_col="nox")

    names = list(feats.keys())
    stack = C(np.stack([feats[n] for n in names], axis=0))

    # safety net
    np.save(os.path.join(a.out_dir, "cinei_v21_newfeatures_005.npy"), stack)
    with open(os.path.join(a.out_dir, "cinei_v21_newfeatures_005_bands.txt"), "w") as fh:
        fh.write("\n".join(names))
    print("saved .npy + band list")

    tif = os.path.join(a.out_dir, "cinei_v21_newfeatures_005.tif")
    if os.path.exists(tif):
        os.remove(tif)
    prof = dict(driver="GTiff", height=H, width=W, count=len(names),
                dtype="float32", crs=DST_CRS, transform=DST_T, compress="deflate")
    with rasterio.open(tif, "w", **prof) as dst:
        dst.write(stack)
        for i, n in enumerate(names, start=1):
            dst.set_band_description(i, n)
    print(f"wrote {tif}")

    lon = LON0 + (np.arange(W) + 0.5) * RES
    lat = LAT0 - (np.arange(H) + 0.5) * RES
    LON, LAT = np.meshgrid(lon, lat)
    tab = {"lon": LON.ravel().astype("float32"), "lat": LAT.ravel().astype("float32")}
    for n in names:
        tab[n] = feats[n].ravel()
    pq = os.path.join(a.out_dir, "cinei_v21_newfeatures_005.parquet")
    if os.path.exists(pq):
        os.remove(pq)
    pd.DataFrame(tab).to_parquet(pq)
    print(f"wrote {pq}")
    print(f"bands ({len(names)}): {names}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gee_dir", default="./gee_exports")
    ap.add_argument("--plants124", default="./china_coalplants_124.csv")
    ap.add_argument("--out_dir", default="./features_005")
    main(ap.parse_args())
