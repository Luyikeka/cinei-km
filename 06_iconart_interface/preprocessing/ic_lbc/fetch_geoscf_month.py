#!/usr/bin/env python
"""
VOC line, P1 stage 1 of 2: fetch one month of GEOS-CF surface fields
=====================================================================
Pulls the hourly China-box fields the lifetime calculation needs and writes
them to a local cache. THIS IS THE ONLY STAGE THAT TOUCHES THE NETWORK;
voc/src/tau_from_geoscf.py then computes tau from the cache alone.

Why the split. A month is a few hundred MB over NCCS OPeNDAP and the server
throws intermittent 504s and DAP2 faults: run 27379567 died 20 minutes in
when one handle went bad, losing all the data already pulled. Caching means a
failed compute costs seconds, a failed fetch is resumable by rerun, and the
60-month array never re-pulls a month it already has.

Variables, all on the GEOS model surface layer (level 72):
  oh_mmr [kg kg-1]  chm_tavg_1hr_g1440x721_v36, lev index -1
  t      [K]        met_tavg_1hr_g1440x721_x1,  lev singleton
  ps     [Pa]       met_tavg_1hr_g1440x721_x1
Stored as float32 (the wire dtype) so the compute stage sees byte-identical
values to a direct pull; zlib level 4; about 300-400 MB per month.

The file also carries, as attributes, everything the compute stage needs for
its gate but cannot look up offline: the collection URLs, the OH collection's
start date, the vertical level labels, and the empirical surface-level point
check (T, mid-layer height, surface and layer pressure, OH at the surface and
top levels).

Every OPeNDAP open is VALIDATED before it is accepted: the time variable must
exist and carry units, the collection's own variables must be present, and the
time axis must be uniform hourly and long enough. NCCS returns 504s as HTML
that the DAP client parses without raising, so an unvalidated open can hand
back garbage that fails much later with an unrelated error. A validation
failure is retryable, so the backoff and reopen path engages.

Idempotent: an existing file that passes the row/column/hour count check is
left alone unless --force. A file that fails the check is refetched.

Usage:
  python voc/src/fetch_geoscf_month.py --year 2020 --month 7
Submit through voc/slurm/tau_month.sh, not on the login node.

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
import json
import os
import time

import cftime
import numpy as np
import pandas as pd
import xarray as xr

BASE = "https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/assim/"
CHM_OH = "chm_tavg_1hr_g1440x721_v36"      # oh_mmr, levels 37..72
MET = "met_tavg_1hr_g1440x721_x1"          # t, ps, zl at level 72

LON_W, LAT_S, LON_E, LAT_N = 70.0, 15.0, 140.0, 55.0
CACHE_DIR = CINEI_WORK + "/voc_data/geoscf"

KB = 1.380649e-23        # J K-1
G0 = 9.80665             # m s-2
R_DRY = 287.058          # J kg-1 K-1
SURFACE_LEVEL = 72.0     # GEOS model level number of the lowest layer
N_RETRY, BACKOFF, BACKOFF_MAX = 8, 20.0, 300.0

VARS = ("oh_mmr", "t", "ps")

# Variables each collection must expose, and the smallest credible time axis.
# A 504 HTML error page parses into a degenerate "dataset" without raising, so
# every open is validated before it is accepted (see validator()).
REQUIRED = {CHM_OH: ("oh_mmr",), MET: ("t", "ps", "zl")}
MIN_HOURS = 24 * 365


def validator(url):
    """Return a validate(ds) that raises on anything that is not a real,
    complete collection. Raising inside open_remote's try block makes the
    failure RETRYABLE, so the backoff and reopen path engages instead of the
    garbage propagating to time_axis.

    Why: element 5 of array 27382602 died on KeyError 'units' in time_axis
    after NCCS returned "504 Gateway Time-out" as HTML. The DAP client
    accepted the page, xarray handed back an object with a time variable and
    no attributes, and nothing retried because nothing had raised.
    """
    label = url.rsplit("/", 1)[-1]
    required = REQUIRED.get(label, ())

    def validate(ds):
        if "time" not in ds.variables:
            raise RuntimeError(f"{label}: response has no time variable "
                               f"(almost certainly an HTTP error page)")
        if "units" not in ds.time.attrs:
            raise RuntimeError(f"{label}: time carries no units attribute "
                               f"(almost certainly an HTTP error page)")
        missing = [v for v in required if v not in ds.data_vars]
        if missing:
            raise RuntimeError(f"{label}: required variables absent: {missing}")
        n = int(ds.sizes.get("time", 0))
        if n < MIN_HOURS:
            raise RuntimeError(f"{label}: time axis has {n} steps, fewer than "
                               f"the {MIN_HOURS} a real collection carries")
        raw = np.asarray(ds.time.values, dtype=np.float64)
        span = (raw[-1] - raw[0]) / (1.0 / 24.0)
        if abs(span - round(span)) > 1e-3 or round(span) + 1 != n:
            raise RuntimeError(f"{label}: time axis is not uniform hourly "
                               f"(span {span:.4f} steps, n {n})")
    return validate


class Remote:
    """A re-openable OPeNDAP dataset.

    NCCS throws intermittent 504s and "Malformed or inaccessible DAP2
    DATADDS" mid-session. Retrying the SAME handle does not help once it has
    gone bad: run 27379567 failed on 2020-07-12 after five consecutive
    failures over 300 s on one handle, while an earlier read in the same run
    recovered on its first retry. So after the second failure the dataset is
    closed and reopened before the next attempt."""

    def __init__(self, url, validate=None):
        self.url = url
        self.validate = validate if validate is not None else validator(url)
        self.ds = open_remote(url, self.validate)

    def reopen(self):
        try:
            self.ds.close()
        except Exception:                                          # noqa: BLE001
            pass
        self.ds = open_remote(self.url, self.validate)

    def close(self):
        try:
            self.ds.close()
        except Exception:                                          # noqa: BLE001
            pass


def open_remote(url, validate=None):
    """Open and VALIDATE; an invalid response is retried like a hard failure."""
    if validate is None:
        validate = validator(url)
    for a in range(1, N_RETRY + 1):
        ds = None
        try:
            ds = xr.open_dataset(url, decode_times=False)
            validate(ds)
            return ds
        except Exception as exc:                                   # noqa: BLE001
            if ds is not None:
                try:
                    ds.close()
                except Exception:                                  # noqa: BLE001
                    pass
            if a == N_RETRY:
                raise
            wait = min(BACKOFF * 2 ** (a - 1), BACKOFF_MAX)
            print(f"  open failed ({type(exc).__name__}: {exc}); "
                  f"retry {a}/{N_RETRY - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)


def time_axis(ds):
    """Rebuild the hourly axis arithmetically. The server's own time values
    are partly corrupt (isolated multi-million-day spikes) and the units
    'days since 1-1-1' force cftime; the stamps also carry microsecond float
    error, so a naive minute == 30 test drops half the records. Verbatim
    from ddf_feature/src/fetch_geoscf_opendap.py."""
    raw = np.asarray(ds.time.values, dtype=np.float64)
    n = raw.size
    span = (raw[-1] - raw[0]) / (1.0 / 24.0)
    if abs(span - round(span)) > 1e-3 or round(span) + 1 != n:
        raise RuntimeError(f"time axis not uniform hourly: span {span}, n {n}")
    base = cftime.num2date(raw[0], ds.time.attrs["units"], calendar="standard")
    base = pd.Timestamp(base.isoformat()).round("1min")
    return pd.DatetimeIndex(base + pd.to_timedelta(np.arange(n), unit="h"))


def retry_load(build, what, remote=None):
    """`build` is a callable returning the DataArray to load, re-evaluated on
    every attempt so it picks up a reopened handle."""
    for a in range(1, N_RETRY + 1):
        try:
            return build().load()
        except Exception as exc:                                   # noqa: BLE001
            if a == N_RETRY:
                raise
            wait = min(BACKOFF * 2 ** (a - 1), BACKOFF_MAX)
            print(f"  {what} read failed ({type(exc).__name__}: {exc}); "
                  f"retry {a}/{N_RETRY - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)
            if remote is not None and a >= 2:
                print(f"  reopening {remote.url}", flush=True)
                try:
                    remote.reopen()
                except Exception as exc2:                          # noqa: BLE001
                    print(f"  reopen failed ({exc2}); continuing", flush=True)


def met_oh(chm, it, lev, sel):
    return chm.ds["oh_mmr"].isel(time=it, lev=lev).sel(**sel)


def verify_level(chm, met, tc, tm, when):
    """Empirical surface check at one grid point and one hour."""
    lat0, lon0 = 39.9, 116.4                        # Beijing
    ic, im = int(np.flatnonzero(tc == when)[0]), int(np.flatnonzero(tm == when)[0])
    sel = dict(lat=lat0, lon=lon0, method="nearest")
    T = float(retry_load(lambda: met.ds["t"].isel(time=im, lev=0).sel(**sel),
                         "t point", met))
    ps = float(retry_load(lambda: met.ds["ps"].isel(time=im).sel(**sel),
                          "ps point", met))
    zl = float(retry_load(lambda: met.ds["zl"].isel(time=im, lev=0).sel(**sel),
                          "zl point", met))
    oh_s = float(retry_load(lambda: met_oh(chm, ic, -1, sel), "oh sfc", chm))
    oh_t = float(retry_load(lambda: met_oh(chm, ic, 0, sel), "oh top", chm))
    p_lev = ps * np.exp(-G0 * zl / (R_DRY * T))     # hydrostatic, layer mid
    print(f"\n--- level check at {lat0}N {lon0}E, {when} UTC")
    print(f"  chm lev labels: first {float(chm.ds.lev.values[0]):.0f}, "
          f"last {float(chm.ds.lev.values[-1]):.0f}   met lev: "
          f"{[float(v) for v in met.ds.lev.values]}")
    print(f"  T          = {T:.1f} K          (surface-like: 250-320 K)")
    print(f"  zl         = {zl:.1f} m         (lowest layer mid-height ~60 m)")
    print(f"  ps         = {ps / 100:.1f} hPa")
    print(f"  p(layer)   = {p_lev / 100:.1f} hPa  (surface-like, not upper-air)")
    print(f"  oh_mmr lev -1 (label {float(chm.ds.lev.values[-1]):.0f}) = {oh_s:.3e} kg/kg")
    print(f"  oh_mmr lev  0 (label {float(chm.ds.lev.values[0]):.0f}) = {oh_t:.3e} kg/kg")
    return {"lat": lat0, "lon": lon0, "time_utc": str(when),
            "T_K": T, "zl_m": zl, "ps_hPa": ps / 100.0,
            "layer_pressure_hPa": p_lev / 100.0,
            "oh_mmr_surface_level": oh_s, "oh_mmr_top_level": oh_t,
            "chm_lev_last": float(chm.ds.lev.values[-1]),
            "met_lev": [float(v) for v in met.ds.lev.values]}


def cache_path(cache_dir, tag):
    return os.path.join(cache_dir, f"{tag}.nc")


def cache_ok(path, y, m, nlat, nlon, verbose=True):
    """Row / column / hour count check on an existing cache file."""
    ndays = pd.Period(f"{y}-{m:02d}").days_in_month
    want_hours = 24 * ndays
    try:
        with xr.open_dataset(path) as ds:
            missing = [v for v in VARS if v not in ds.variables]
            if missing:
                raise ValueError(f"missing variables {missing}")
            got = (ds.sizes.get("time"), ds.sizes.get("lat"), ds.sizes.get("lon"))
            if got != (want_hours, nlat, nlon):
                raise ValueError(f"shape {got}, expected "
                                 f"{(want_hours, nlat, nlon)}")
            t = pd.DatetimeIndex(ds.time.values)
            expect = pd.date_range(pd.Timestamp(y, m, 1, 0, 30),
                                   periods=want_hours, freq="h")
            if not t.equals(expect):
                raise ValueError("time axis does not match the expected "
                                 "hourly HH:30 stamps")
            for a in ("source_oh", "source_met", "oh_collection_start"):
                if a not in ds.attrs:
                    raise ValueError(f"missing attribute {a}")
    except Exception as exc:                                       # noqa: BLE001
        if verbose:
            print(f"  existing cache rejected: {exc}", flush=True)
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--month", type=int, required=True)
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--force", action="store_true",
                    help="refetch even if a valid cache file exists")
    args = ap.parse_args()
    y, m = args.year, args.month
    tag = f"{y}{m:02d}"
    os.makedirs(args.cache_dir, exist_ok=True)
    path = cache_path(args.cache_dir, tag)

    # Cheap check first: if the file is already right, do not open the network.
    if os.path.exists(path) and not args.force:
        # nlat/nlon for the box are fixed by the 0.25 deg grid
        nlat = int(round((LAT_N - LAT_S) / 0.25)) + 1
        nlon = int(round((LON_E - LON_W) / 0.25)) + 1
        if cache_ok(path, y, m, nlat, nlon):
            mb = os.path.getsize(path) / 1e6
            print(f"{tag}: cache present and valid ({mb:.0f} MB), SKIP")
            return 0
        print(f"{tag}: cache present but invalid, refetching", flush=True)

    print(f"opening {CHM_OH} and {MET}", flush=True)
    chm, met = Remote(BASE + CHM_OH), Remote(BASE + MET)
    tc, tm = time_axis(chm.ds), time_axis(met.ds)
    print(f"  chm_v36 axis {tc[0]} .. {tc[-1]}  (n={tc.size}, "
          f"lev={chm.ds.sizes['lev']})")
    print(f"  met axis     {tm[0]} .. {tm[-1]}  (n={tm.size}, "
          f"lev={met.ds.sizes['lev']})")

    assert float(chm.ds.lev.values[-1]) == SURFACE_LEVEL, (
        f"chm lev[-1] is {chm.ds.lev.values[-1]}, expected the surface level "
        f"{SURFACE_LEVEL}")
    assert [float(v) for v in met.ds.lev.values] == [SURFACE_LEVEL], (
        f"met lev is {met.ds.lev.values}, expected [{SURFACE_LEVEL}]")

    month_start = pd.Timestamp(y, m, 1)
    if month_start < tc[0].normalize() or month_start > tc[-1]:
        raise SystemExit(
            f"FATAL: {tag} is outside the OH collection axis "
            f"({tc[0]} .. {tc[-1]}). GEOS-CF OH starts 2020-01; 2019 must NOT "
            f"be back-filled from another year.")

    ndays = pd.Period(f"{y}-{m:02d}").days_in_month
    lat_s = met.ds.lat.sel(lat=slice(LAT_S, LAT_N)).values
    lon_s = met.ds.lon.sel(lon=slice(LON_W, LON_E)).values
    print(f"  source grid {lat_s.size} x {lon_s.size} at 0.25 deg", flush=True)

    level_info = verify_level(chm, met, tc, tm, pd.Timestamp(y, m, 15, 5, 30))

    sl = dict(lat=slice(LAT_S, LAT_N), lon=slice(LON_W, LON_E))
    oh_days, t_days, p_days = [], [], []
    for d in range(1, ndays + 1):
        want = pd.date_range(pd.Timestamp(y, m, d, 0, 30), periods=24, freq="h")
        ic = np.flatnonzero(tc.isin(want))
        im = np.flatnonzero(tm.isin(want))
        assert ic.size == 24 and im.size == 24, (
            f"{y}-{m:02d}-{d:02d}: {ic.size} OH and {im.size} met records, "
            f"expected 24 each")
        c0, c1 = int(ic[0]), int(ic[-1]) + 1
        m0, m1 = int(im[0]), int(im[-1]) + 1
        oh_days.append(retry_load(
            lambda: chm.ds["oh_mmr"].isel(time=slice(c0, c1), lev=-1).sel(**sl),
            f"oh {d}", chm).values.astype(np.float32))
        t_days.append(retry_load(
            lambda: met.ds["t"].isel(time=slice(m0, m1), lev=0).sel(**sl),
            f"t {d}", met).values.astype(np.float32))
        p_days.append(retry_load(
            lambda: met.ds["ps"].isel(time=slice(m0, m1)).sel(**sl),
            f"ps {d}", met).values.astype(np.float32))
        print(f"  {y}-{m:02d}-{d:02d} fetched", flush=True)

    times = pd.date_range(pd.Timestamp(y, m, 1, 0, 30), periods=24 * ndays,
                          freq="h")
    ds = xr.Dataset(
        {"oh_mmr": (("time", "lat", "lon"), np.concatenate(oh_days)),
         "t": (("time", "lat", "lon"), np.concatenate(t_days)),
         "ps": (("time", "lat", "lon"), np.concatenate(p_days))},
        coords={"time": times, "lat": lat_s, "lon": lon_s})
    ds["oh_mmr"].attrs = {"units": "kg kg-1", "long_name": "hydroxyl radical "
                          "mass mixing ratio, GEOS model level 72"}
    ds["t"].attrs = {"units": "K", "long_name": "air temperature, level 72"}
    ds["ps"].attrs = {"units": "Pa", "long_name": "surface pressure"}
    ds["lat"].attrs = {"units": "degrees_north"}
    ds["lon"].attrs = {"units": "degrees_east"}
    ds.attrs = {
        "title": f"GEOS-CF surface fields for the VOC lifetime chain, {tag}",
        "month": tag,
        "domain": f"{LON_W}-{LON_E}E, {LAT_S}-{LAT_N}N at 0.25 deg",
        "source_oh": BASE + CHM_OH,
        "source_met": BASE + MET,
        "oh_collection_start": str(tc[0]),
        "met_collection_start": str(tm[0]),
        "chm_lev_last": float(chm.ds.lev.values[-1]),
        "met_lev": json.dumps([float(v) for v in met.ds.lev.values]),
        "surface_level": SURFACE_LEVEL,
        "time_note": "hourly time-averaged, stamped at the averaging-hour "
                     "mid-point (HH:30); axis rebuilt arithmetically because "
                     "the server's own time values are partly corrupt",
        "level_point_check_json": json.dumps(level_info),
        "created": pd.Timestamp.now("UTC").isoformat(),
    }
    tmp = path + ".tmp"
    ds.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4,
                                    "dtype": "float32"} for v in VARS})
    os.replace(tmp, path)
    mb = os.path.getsize(path) / 1e6
    print(f"{tag}: wrote {path} ({mb:.0f} MB, {ds.sizes['time']} hours, "
          f"{ds.sizes['lat']} x {ds.sizes['lon']})")
    chm.close()
    met.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
