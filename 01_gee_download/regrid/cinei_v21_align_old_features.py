"""
Align the existing proxy features (global, 7202x3602, origin -180.0185/90.034)
to the canonical CINEI v2.1 China grid (1600x1000, origin 70/60), so they can be
stacked with the new features.

Reprojects each old GeoTIFF to [0.05,0,70,0,-0.05,60], writes a multiband tif
band by band (avoids the multiband-write crash) plus a .npy safety net and a
flat parquet aligned with the new-feature table.

Run (geo_io env):
    python cinei_v21_align_old_features.py \
        --proxy_dir ./static/proxy --out_dir ./features_005
"""

import os, glob, argparse
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling

LON0, LAT0, RES = 70.0, 60.0, 0.05
W, H = 1600, 1000
DST_T = from_origin(LON0, LAT0, RES, RES)
DST_CRS = "EPSG:4326"


def C(a):
    return np.ascontiguousarray(a, dtype="float32")


def regrid(path, resampling=Resampling.average):
    with rasterio.open(path) as src:
        dst = np.full((H, W), np.nan, dtype="float32")
        reproject(
            source=rasterio.band(src, 1), destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=DST_T, dst_crs=DST_CRS, resampling=resampling,
        )
    return C(dst)


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.proxy_dir, "*_005deg.tif")))
    print(f"{len(files)} old proxy features")

    feats, names = [], []
    for f in files:
        # short clean name: strip _005deg.tif and any year token kept as-is
        nm = os.path.basename(f).replace("_005deg.tif", "")
        d = regrid(f)
        feats.append(d)
        names.append(nm)
        print(f"  aligned {nm}  (min {np.nanmin(d):.3g}, max {np.nanmax(d):.3g})")

    stack = C(np.stack(feats, axis=0))
    np.save(os.path.join(a.out_dir, "cinei_v21_oldfeatures_005.npy"), stack)
    with open(os.path.join(a.out_dir, "cinei_v21_oldfeatures_005_bands.txt"), "w") as fh:
        fh.write("\n".join(names))
    print("saved .npy + band list")

    tif = os.path.join(a.out_dir, "cinei_v21_oldfeatures_005.tif")
    if os.path.exists(tif):
        os.remove(tif)
    prof = dict(driver="GTiff", height=H, width=W, count=len(names),
                dtype="float32", crs=DST_CRS, transform=DST_T, compress="deflate")
    with rasterio.open(tif, "w", **prof) as dst:
        for i, n in enumerate(names):
            dst.write(C(stack[i]), i + 1)
            dst.set_band_description(i + 1, n)
            print(f"  wrote band {i+1} {n}")
    print(f"wrote {tif}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy_dir", default="./static/proxy")
    ap.add_argument("--out_dir", default="./features_005")
    main(ap.parse_args())
