#!/usr/bin/env python
"""
VOC line, ICON interface: fetch a GEOS-CF 3D window (all 36 levels)
====================================================================
Caches, for a run of days, the hourly China-box fields the ICON boundary
writer (voc/src/geoscf_to_icon_bc.py) needs, one NetCDF per day:

  c2h6, c3h8, acet  [mol mol-1, dry air]  chm_tavg_1hr_g1440x721_v36
  oh_mmr            [kg kg-1, total air]  chm_tavg_1hr_g1440x721_v36
  t [K], delp [Pa], q [kg kg-1]           met_tavg_1hr_g1440x721_v36
  ps [Pa], phis [m2 s-2]                  met_tavg_1hr_g1440x721_v36

all on GEOS model levels 37..72 (the collection's full extent; 72 is the
surface layer). delp and phis are pulled in addition to the requested t and
ps because level pressures come from ps and the layer thicknesses, and
absolute heights need the surface geopotential; both are cheap.

The network path is the fetch stage's own: Remote (validated, re-openable
OPeNDAP handle), retry_load (backoff and reopen) and time_axis (arithmetic
hourly axis) are imported from voc/src/fetch_geoscf_month.py unchanged; the
3D met collection is registered in its REQUIRED table here.

Idempotent per day: a day file with 24 hours, all variables and the right
box is left alone unless --force. About 1 GB per day as float32 zlib.

Usage (through voc/slurm/geoscf_window.sh, not on the login node):
  python voc/src/fetch_geoscf_window.py --start 2021-07-14 --end 2021-07-22
Tiny check: --hours 1 --cache-dir <scratch> pulls one hour of one day.

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_geoscf_month as F                                            # noqa: E402

CHM = "chm_tavg_1hr_g1440x721_v36"
MET3D = "met_tavg_1hr_g1440x721_v36"
F.REQUIRED[MET3D] = ("t", "delp", "q", "ps", "phis")
CHM_VARS = ("c2h6", "c3h8", "acet", "oh_mmr")
MET_3D = ("t", "delp", "q")
MET_2D = ("ps", "phis")
CACHE_DIR = CINEI_WORK + "/voc_data/geoscf_3d"
UNITS = {"c2h6": "mol mol-1", "c3h8": "mol mol-1", "acet": "mol mol-1",
         "oh_mmr": "kg kg-1", "t": "K", "delp": "Pa", "q": "kg kg-1", "ps": "Pa", "phis": "m2 s-2"}
LONG = {"c2h6": "ethane volume mixing ratio, dry air",
        "c3h8": "propane volume mixing ratio, dry air",
        "acet": "acetone volume mixing ratio, dry air",
        "oh_mmr": "hydroxyl radical mass mixing ratio, total air",
        "t": "air temperature", "delp": "pressure thickness of the layer", "q": "specific humidity",
        "ps": "surface pressure", "phis": "surface geopotential"}


def day_path(cache_dir, day):
    return os.path.join(cache_dir, f"{day:%Y%m%d}.nc")


def day_ok(path, nlat, nlon, nhours=24, extra=()):
    """A cached day is usable only if it holds every variable the caller wants.

    `extra` lets a caller ask for chm variables beyond the default four without
    invalidating the days already cached for the boundary work: the default set
    is unchanged, so an old file stays valid for an old request and is refetched
    only for a request that needs more.
    """
    if not os.path.exists(path):
        return False
    try:
        with xr.open_dataset(path) as ds:
            return (ds.sizes.get("time") == nhours and ds.sizes.get("lev") == 36
                    and ds.sizes.get("lat") == nlat and ds.sizes.get("lon") == nlon
                    and all(v in ds for v in tuple(CHM_VARS) + tuple(extra) + MET_3D + MET_2D))
    except Exception:                                                     # noqa: BLE001
        return False


def slab_ok(arr, name):
    """Reject a slab the DAP client returned truncated. The netCDF DAP client
    can answer a short DATADDS packet with a message on stderr and NO
    exception, handing back a zero-filled array: job 27423901 cached
    oh_mmr = 0 for all 24 hours of 2021-07-19 that way. A real hourly slab
    has no NaN and no all-zero level (3D) or all-zero field (2D)."""
    if np.isnan(arr).any():
        return False, "NaN present"
    if arr.ndim == 4:
        zero_levels = int((arr == 0).all(axis=(2, 3)).sum())
        if zero_levels:
            return False, f"{zero_levels} all-zero hour-levels"
    else:
        if (arr == 0).all(axis=(1, 2)).any():
            return False, "all-zero hour"
    return True, ""


def checked_load(build, what, remote):
    """retry_load plus slab validation; an invalid slab is retried like a failure."""
    for a in range(1, F.N_RETRY + 1):
        arr = F.retry_load(build, what, remote).values.astype(np.float32)
        ok, why = slab_ok(arr, what)
        if ok:
            return arr
        wait = min(F.BACKOFF * 2 ** (a - 1), F.BACKOFF_MAX)
        print(f"  {what}: truncated response ({why}); retry {a}/{F.N_RETRY - 1} in {wait:.0f}s", flush=True)
        if a == F.N_RETRY:
            raise RuntimeError(f"{what}: slab still invalid after {F.N_RETRY} attempts ({why})")
        time.sleep(wait)
        if a >= 2:
            remote.reopen()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="last day inclusive, YYYY-MM-DD")
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--hours", type=int, default=24, help="hours per day to pull (tiny check only)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--extra-chm", default="",
                    help="comma list of further chm_tavg variables to cache, e.g. co,ch4 "
                         "for the chem-init file (TRCO and TRCH4 under iart_init_gas=4)")
    ap.add_argument("--bbox", default=None, metavar="LON_W,LAT_S,LON_E,LAT_N",
                    help="source box in degrees. Default is the module box, "
                         f"{F.LON_W}-{F.LON_E}E, {F.LAT_S}-{F.LAT_N}N, which is sized "
                         "for the 5 km zonda domain. A COARSER LAM can stick out of it: "
                         "the r03b05 grid reaches 14.415 to 55.450 N, so 96 of its 5,988 "
                         "boundary-strip cells fall outside the default box and remap to "
                         "NaN. Widen the box AND give a different --cache-dir, since the "
                         "cache is keyed on the day alone and would otherwise be "
                         "overwritten with a differently shaped file.")
    args = ap.parse_args()
    extra = tuple(v for v in args.extra_chm.split(",") if v)
    if args.bbox:
        try:
            lon_w, lat_s, lon_e, lat_n = (float(x) for x in args.bbox.split(","))
        except ValueError:
            raise SystemExit(f"FATAL: --bbox wants LON_W,LAT_S,LON_E,LAT_N, got {args.bbox!r}")
        if not (lon_w < lon_e and lat_s < lat_n):
            raise SystemExit(f"FATAL: --bbox is not west,south,east,north: {args.bbox!r}")
    else:
        lon_w, lat_s, lon_e, lat_n = F.LON_W, F.LAT_S, F.LON_E, F.LAT_N
    box_str = f"{lon_w}-{lon_e}E, {lat_s}-{lat_n}N at 0.25 deg"
    print(f"source box: {box_str}"
          f"{'  (module default)' if not args.bbox else '  (--bbox override)'}", flush=True)
    days = pd.date_range(args.start, args.end, freq="D")
    os.makedirs(args.cache_dir, exist_ok=True)
    nlat = int(round((lat_n - lat_s) / 0.25)) + 1
    nlon = int(round((lon_e - lon_w) / 0.25)) + 1
    todo = [d for d in days
            if args.force or not day_ok(day_path(args.cache_dir, d), nlat, nlon, args.hours, extra)]
    print(f"window {days[0]:%Y-%m-%d}..{days[-1]:%Y-%m-%d}: {len(days)} days, {len(todo)} to fetch", flush=True)
    if not todo:
        return 0

    chm, met = F.Remote(F.BASE + CHM), F.Remote(F.BASE + MET3D)
    tc, tm = F.time_axis(chm.ds), F.time_axis(met.ds)
    lev_c = [float(v) for v in chm.ds.lev.values]
    lev_m = [float(v) for v in met.ds.lev.values]
    assert lev_c == lev_m and lev_c[0] == 37.0 and lev_c[-1] == 72.0, (lev_c[:2], lev_m[:2])
    sl = dict(lat=slice(lat_s, lat_n), lon=slice(lon_w, lon_e))
    lat_s = met.ds.lat.sel(lat=sl["lat"]).values
    lon_s = met.ds.lon.sel(lon=sl["lon"]).values
    assert lat_s.size == nlat and lon_s.size == nlon
    print(f"  box {lat_s.size} x {lon_s.size} at 0.25 deg, levels {lev_c[0]:.0f}..{lev_c[-1]:.0f}", flush=True)

    for d in todo:
        t0 = time.time()
        want = pd.date_range(d + pd.Timedelta(minutes=30), periods=args.hours, freq="h")
        ic, im = np.flatnonzero(tc.isin(want)), np.flatnonzero(tm.isin(want))
        assert ic.size == args.hours and im.size == args.hours, (d, ic.size, im.size)
        c0, c1, m0, m1 = int(ic[0]), int(ic[-1]) + 1, int(im[0]), int(im[-1]) + 1
        data = {}
        for v in tuple(CHM_VARS) + extra:
            data[v] = checked_load(lambda v=v: chm.ds[v].isel(time=slice(c0, c1)).sel(**sl),
                                   f"{v} {d:%Y-%m-%d}", chm)
        for v in MET_3D:
            data[v] = checked_load(lambda v=v: met.ds[v].isel(time=slice(m0, m1)).sel(**sl),
                                   f"{v} {d:%Y-%m-%d}", met)
        for v in MET_2D:
            data[v] = checked_load(lambda v=v: met.ds[v].isel(time=slice(m0, m1)).sel(**sl),
                                   f"{v} {d:%Y-%m-%d}", met)
        ds = xr.Dataset(
            {**{v: (("time", "lev", "lat", "lon"), data[v]) for v in tuple(CHM_VARS) + extra + MET_3D},
             **{v: (("time", "lat", "lon"), data[v]) for v in MET_2D}},
            coords={"time": want, "lev": np.array(lev_c, dtype=np.float32), "lat": lat_s, "lon": lon_s})
        for v in ds.data_vars:
            ds[v].attrs = {"units": UNITS.get(v, "mol mol-1"),
                           "long_name": LONG.get(v, f"{v}, GEOS-CF chm_tavg")}
        ds["lev"].attrs = {"long_name": "GEOS model level number, 72 = surface layer", "positive": "down"}
        ds["lat"].attrs = {"units": "degrees_north"}
        ds["lon"].attrs = {"units": "degrees_east"}
        ds.attrs = {"title": f"GEOS-CF 3D China-box window day {d:%Y-%m-%d}",
                    "domain": box_str,
                    "bbox_lon_w": lon_w, "bbox_lat_s": lat_s,
                    "bbox_lon_e": lon_e, "bbox_lat_n": lat_n,
                    "bbox_source": "--bbox" if args.bbox else "module default",
                    "source_chm": F.BASE + CHM, "source_met": F.BASE + MET3D,
                    "levels": "GEOS-CF collection extent, model levels 37..72 (36 of 72)",
                    "time_note": "hourly time-averaged, stamped at HH:30; axis rebuilt arithmetically",
                    "created": pd.Timestamp.now("UTC").isoformat()}
        path = day_path(args.cache_dir, d)
        ds.to_netcdf(path + ".tmp", encoding={v: {"zlib": True, "complevel": 4, "dtype": "float32"}
                                              for v in ds.data_vars})
        os.replace(path + ".tmp", path)
        print(f"  {d:%Y-%m-%d}: {args.hours} h, {os.path.getsize(path) / 1e6:.0f} MB, "
              f"{time.time() - t0:.0f} s", flush=True)
    chm.close()
    met.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
