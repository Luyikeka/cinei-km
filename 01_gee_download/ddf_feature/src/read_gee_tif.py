#!/usr/bin/env python
"""Gate-1 a GEE GeoTIFF export and cache it as npz for the cinei_v21 side.

Runs in geo_io: rasterio is BROKEN in cinei_v21 (double-free), and geo_io has no
xarray, so the GeoTIFF is read here and handed on as a plain npz.

  conda activate ${HOME}/.conda/envs/geo_io
  python src/read_gee_tif.py --tif data/gee/chn_ddf_no2_201907_005deg.tif --gate1
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(CINEI_WORK + "/cinei_v2.1/ddf_feature")
CACHE = ROOT / "outputs/gee_npz"
NODATA = -9999.0

# features_005 reference grid (CLAUDE.md validation gate 1)
F_LON0, F_LAT0, F_RES, FW, FH = 70.0, 60.0, 0.05, 1600, 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", required=True)
    ap.add_argument("--gate1", action="store_true")
    args = ap.parse_args()

    tif = Path(args.tif)
    CACHE.mkdir(parents=True, exist_ok=True)

    with rasterio.open(tif) as src:
        nband = src.count
        arr = src.read().astype(np.float64)          # (band, lat, lon)
        t = src.transform
        w, h = src.width, src.height
        crs = src.crs
        descr = list(src.descriptions)
    arr[arr == NODATA] = np.nan

    # Multi-band daily export: bands are named YYYYMMDD. Single-band monthly
    # export: collapse to 2D so the existing loaders keep working.
    days = [d for d in descr if d and d.isdigit() and len(d) == 8]
    daily = len(days) == nband and nband > 1
    if not daily:
        arr = arr[0]

    # Cell centers.
    lon = t.c + (np.arange(w) + 0.5) * t.a
    lat = t.f + (np.arange(h) + 0.5) * t.e        # t.e is negative

    if args.gate1:
        print(f"{'=' * 66}\nGATE 1: {tif.name}\n{'=' * 66}")
        print(f"crs        : {crs}")
        print(f"bands      : {nband}"
              + (f"  DAILY, {days[0]}..{days[-1]}" if daily else "  (single, monthly mean)"))
        print(f"shape      : {h} x {w}  (lat x lon)")
        print(f"transform  : origin=({t.c}, {t.f})  res=({t.a}, {t.e})")
        print(f"lon centers: {lon[0]:.4f} .. {lon[-1]:.4f}")
        print(f"lat centers: {lat[0]:.4f} .. {lat[-1]:.4f}")

        # Is this the same 0.05 lattice as features_005? features_005 cell
        # centers are F_LON0 + (k + 0.5) * F_RES, i.e. ...70.025, 70.075...
        # The GEE export uses the global-aligned origin (-180.05, 90.05), so its
        # centers are ...69.975, 70.025... Same lattice, offset only in extent.
        off_lon = ((lon[0] - (F_LON0 + 0.5 * F_RES)) / F_RES) % 1.0
        off_lat = (((F_LAT0 - 0.5 * F_RES) - lat[0]) / F_RES) % 1.0
        aligned = (min(off_lon, 1 - off_lon) < 1e-6
                   and min(off_lat, 1 - off_lat) < 1e-6)
        print(f"resolution : {abs(t.a):.4f} deg  "
              f"(expected {F_RES}) -> {'OK' if abs(abs(t.a) - F_RES) < 1e-9 else 'MISMATCH'}")
        print(f"lattice    : phase offset vs features_005 = "
              f"({off_lon:.6f}, {off_lat:.6f}) cells -> "
              f"{'ALIGNED' if aligned else 'MISALIGNED'}")

        fin = np.isfinite(arr)
        print(f"\nvalid cells: {fin.sum():,} / {arr.size:,} "
              f"({100 * fin.mean():.1f}%)")
        print(f"value range: {np.nanmin(arr):.4e} .. {np.nanmax(arr):.4e}")
        print(f"mean       : {np.nanmean(arr):.4e}")
        pct = np.nanpercentile(arr, [1, 25, 50, 75, 99])
        print("percentiles 1/25/50/75/99: "
              + " ".join(f"{p:.4e}" for p in pct))

        if daily:
            # Per-day coverage: cloud and swath gaps mean no day is complete.
            # This is what the per-cell valid-day tracking on the Levante side
            # has to cope with, so report it here.
            per_day = np.isfinite(arr).mean(axis=(1, 2)) * 100
            per_cell = np.isfinite(arr).sum(axis=0)
            print(f"\nper-DAY coverage : min {per_day.min():.1f}%  "
                  f"median {np.median(per_day):.1f}%  max {per_day.max():.1f}%")
            print(f"per-CELL valid days: min {per_cell.min()}  "
                  f"median {int(np.median(per_cell))}  max {per_cell.max()}"
                  f"  (of {nband})")
            print(f"cells with >= 5 valid days: "
                  f"{100 * (per_cell >= 5).mean():.1f}%")

        # Cross-check against the server-side probe done before resubmission:
        # YRD (118-122E, 30-33N) January median was 1.86e-4 mol/m2. Report the
        # same box for this month.
        ji = (lat <= 33.0) & (lat >= 30.0)
        ii = (lon >= 118.0) & (lon <= 122.0)
        yrd = arr[..., ji, :][..., ii]
        print(f"\nYRD box (118-122E, 30-33N): median={np.nanmedian(yrd):.4e} "
              f"mol/m2  (n={np.isfinite(yrd).sum():,})")
        print("  reference: server-side 2019-01 median was 1.86e-04 mol/m2; "
              "summer is expected LOWER (shorter NO2 lifetime, more mixing).")
        mag_ok = 1e-6 < np.nanmedian(yrd) < 1e-3
        print(f"  units sanity (1e-6 < median < 1e-3 mol/m2): "
              f"{'PASS' if mag_ok else 'FAIL'}")

    out = CACHE / (tif.stem + ".npz")
    payload = dict(data=arr.astype(np.float32), lon=lon, lat=lat)
    if daily:
        payload["days"] = np.array(days)
    np.savez_compressed(out, **payload)
    print(f"\ncached -> {out}")


if __name__ == "__main__":
    main()
