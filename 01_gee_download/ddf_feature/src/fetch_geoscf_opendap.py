#!/usr/bin/env python
"""Fetch GEOS-CF surface NO and NO2 from the NCCS OPeNDAP server.

Why not GEE: the Earth Engine collection NASA/GEOS-CF/v1/rpl/htf carries NO2 but
has NO 'NO' band (available: CO, NO2, O3, PM25_RH35_GCC, PM25_RH35_GOCART, Q,
RH, SLP, SO2, T, U, V). The DDf ratio f = NOx/NO2 = (NO + NO2)/NO2 therefore
cannot be built from htf at all. The NCCS OPeNDAP aggregation exposes the full
chemistry collection used by Chen et al. (2026), including 'no', so we pull both
species from there for temporal consistency (same collection, same timestamps).
The 72 completed GEE geoscf_no2 exports are retained as a cross-validation set.

Collection: chm_tavg_1hr_g1440x721_v1 (GEOS-CF assim, hourly time-averaged,
lowest model layer, volume mixing ratio mol/mol, 0.25 deg global, 1440x721).
Hourly tavg records are stamped at the mid-point (:30), so the 05:30Z record is
the 05:00-06:00Z mean. That is the TROPOMI overpass window over China and the
same window used for the ERA5 winds (selhour 5,6).

Output: one NetCDF per month in data/geoscf/, variables no + no2 on the China
domain (70-140E, 15-55N), one time step per day at 05:30Z.

Usage:
  python src/fetch_geoscf_opendap.py --year 2019 --month 7          # one month
  python src/fetch_geoscf_opendap.py --start 201901 --end 202412    # full range
  python src/fetch_geoscf_opendap.py --year 2019 --month 7 --gate1  # + gate-1 report
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
import sys
import time
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(CINEI_WORK + "/cinei_v2.1/ddf_feature")
OUT_DIR = ROOT / "data/geoscf"

# MUST be https. The http:80 endpoint 301-redirects to https, and the netCDF-C
# DAP2 client does not follow the redirect: it parses the HTML redirect page as
# a DAP response and dies with "Malformed or inaccessible DAP2 DATADDS".
URL = ("https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/assim/"
       "chm_tavg_1hr_g1440x721_v1")

# China domain, matching the ERA5 wind domain (china025 grid).
LON0, LON1 = 70.0, 140.0
LAT0, LAT1 = 15.0, 55.0

VARS = ["no", "no2"]
OVERPASS_HOUR, OVERPASS_MINUTE = 5, 30   # tavg stamp for the 05-06 UTC mean

N_RETRY = 5
BACKOFF = 20.0     # seconds; doubles per attempt (OPeNDAP servers throttle)


def open_remote():
    """Open the aggregated OPeNDAP endpoint, with retries.

    decode_times=False is deliberate: the server's time coordinate is partly
    corrupt and cannot be decoded (see build_time_axis)."""
    for attempt in range(1, N_RETRY + 1):
        try:
            return xr.open_dataset(URL, decode_times=False)
        except Exception as exc:                                  # noqa: BLE001
            if attempt == N_RETRY:
                raise
            wait = BACKOFF * 2 ** (attempt - 1)
            print(f"  open failed ({type(exc).__name__}: {exc}); "
                  f"retry {attempt}/{N_RETRY - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


HOUR = 1.0 / 24.0        # collection step, in days


def build_time_axis(ds_raw):
    """Reconstruct the time axis. Do NOT trust the one the server sends.

    The GrADS aggregation's time coordinate is partly corrupt: of the 70163
    spacings, 70131 are exactly 1/24 day but ~16 isolated entries spike far away
    and immediately come back (the worst jumps +10,285,961 days, which decodes
    to the year 30180 and overflows datetime64). Two further traps: the units
    are 'days since 1-1-1', before the Gregorian reform, so xarray hands back
    cftime objects rather than datetime64; and the decode carries microsecond
    float error, so nominal :30 stamps arrive as a mix of HH:30:00.000003 and
    HH:29:59.999997 (a naive minute == 30 test drops half the records).

    The axis is nonetheless self-consistent end to end:
        (t[-1] - t[0]) / (1/24) + 1 == n_time     exactly
    i.e. the collection really is uniform hourly with no gaps, and only the
    individual coordinate values are damaged. So we rebuild the axis
    arithmetically from t[0] and assert that identity. The data arrays
    themselves are indexed positionally and are unaffected.

    Returns (DatetimeIndex, n_corrupt).
    """
    raw = np.asarray(ds_raw.time.values, dtype=np.float64)
    n = raw.size
    span = (raw[-1] - raw[0]) / HOUR
    if abs(span - round(span)) > 1e-3 or round(span) + 1 != n:
        raise RuntimeError(
            f"time axis is not uniform hourly: span={span:.4f} steps, n={n}. "
            "Reconstruction is unsafe; inspect the collection by hand.")

    recon = raw[0] + np.arange(n) * HOUR
    n_corrupt = int((np.abs(recon - raw) > 1e-6).sum())

    units = ds_raw.time.attrs["units"]
    base = cftime.num2date(raw[0], units, calendar="standard")
    base = pd.Timestamp(base.isoformat()).round("1min")   # 2018-01-01 00:30
    idx = base + pd.to_timedelta(np.arange(n), unit="h")
    return pd.DatetimeIndex(idx), n_corrupt


def month_time_index(times, year, month):
    """Indices of the daily 05:30Z records inside the given month.

    `times` is the RECONSTRUCTED axis from build_time_axis, not ds.time."""
    sel = ((times.year == year) & (times.month == month)
           & (times.hour == OVERPASS_HOUR) & (times.minute == OVERPASS_MINUTE))
    return np.flatnonzero(sel)


def fetch_month(ds, times, year, month, out_path):
    """Subset one month and write it. Retries the network read only."""
    idx = month_time_index(times, year, month)
    if len(idx) == 0:
        print(f"  {year}-{month:02d}: no 05:30Z records, SKIP", flush=True)
        return None

    # Records are hourly, so the daily 05:30Z stamps are evenly spaced by 24.
    # A strided slice is a native OPeNDAP hyperslab (one request, no fancy
    # indexing round-trips); fall back to a plain index list if the assumption
    # ever breaks (missing hours in the archive).
    steps = np.unique(np.diff(idx))
    if len(idx) > 1 and len(steps) == 1 and steps[0] == 24:
        tsel = slice(int(idx[0]), int(idx[-1]) + 1, 24)
    else:
        print(f"  {year}-{month:02d}: irregular time stride {steps}, "
              f"using index list", flush=True)
        tsel = list(map(int, idx))

    sub = ds[VARS].isel(time=tsel).sel(
        lon=slice(LON0, LON1), lat=slice(LAT0, LAT1))
    # The collection carries a singleton 'lev' (the lowest model layer); drop it
    # so the output is (time, lat, lon).
    if "lev" in sub.dims:
        sub = sub.squeeze("lev", drop=True)

    for attempt in range(1, N_RETRY + 1):
        try:
            t0 = time.time()
            sub = sub.load()
            break
        except Exception as exc:                                  # noqa: BLE001
            if attempt == N_RETRY:
                raise
            wait = BACKOFF * 2 ** (attempt - 1)
            print(f"  {year}-{month:02d} read failed "
                  f"({type(exc).__name__}: {exc}); "
                  f"retry {attempt}/{N_RETRY - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)

    # Stamp the reconstructed times (the server's own values are unusable).
    sub = sub.assign_coords(time=times[idx])

    for v in VARS:
        sub[v] = sub[v].astype(np.float32)
        sub[v].attrs.setdefault("units", "mol mol-1")
    sub.attrs["source"] = URL
    sub.attrs["collection"] = "GEOS-CF assim chm_tavg_1hr_g1440x721_v1"
    sub.attrs["note"] = ("daily 05:30Z records = 05-06 UTC hourly mean, "
                         "TROPOMI overpass window over China; "
                         "lowest model layer VMR")

    enc = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in VARS}
    tmp = out_path.with_suffix(".tmp.nc")
    sub.to_netcdf(tmp, encoding=enc)
    tmp.replace(out_path)
    mb = out_path.stat().st_size / 1e6
    print(f"  {year}-{month:02d}: {sub.sizes['time']} days, "
          f"{mb:.1f} MB, {time.time() - t0:.0f}s -> {out_path.name}", flush=True)
    return sub


def gate1(sub, year, month):
    """Validation gate 1: grid, units, value ranges, f sanity."""
    print(f"\n{'=' * 64}\nGATE 1: GEOS-CF {year}-{month:02d}\n{'=' * 64}")
    lon, lat = sub.lon.values, sub.lat.values
    print(f"shape      : {dict(sub.sizes)}")
    print(f"lon        : {lon[0]:.3f} .. {lon[-1]:.3f}  "
          f"res={np.diff(lon).mean():.4f}  n={lon.size}")
    print(f"lat        : {lat[0]:.3f} .. {lat[-1]:.3f}  "
          f"res={np.diff(lat).mean():.4f}  n={lat.size}")
    t = pd.DatetimeIndex(sub.time.values)
    hhmm = sorted({f"{h:02d}:{m:02d}" for h, m in zip(t.hour, t.minute)})
    print(f"timestamps : {t[0]} .. {t[-1]}  n={t.size}  unique HH:MM={hhmm}")

    for v in VARS:
        a = sub[v].values
        finite = np.isfinite(a)
        print(f"{v:<10s} : units={sub[v].attrs.get('units')!r}  "
              f"min={np.nanmin(a):.3e}  max={np.nanmax(a):.3e}  "
              f"mean={np.nanmean(a):.3e}  finite={finite.mean() * 100:.1f}%")

    no, no2 = sub["no"].values, sub["no2"].values
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (no + no2) / no2
    f = np.where(np.isfinite(f), f, np.nan)
    qs = np.nanpercentile(f, [1, 25, 50, 75, 99])
    print(f"\nf = (no+no2)/no2  (dimensionless, expect ~1.1-2.0 near sources)")
    print(f"  all cells : min={np.nanmin(f):.3f} max={np.nanmax(f):.3f} "
          f"median={qs[2]:.3f}")
    print(f"  pct 1/25/50/75/99: " + " ".join(f"{q:.3f}" for q in qs))

    # "Near sources" = polluted cells, taken as the top 1% of NO2 in the month.
    no2_m = np.nanmean(no2, axis=0)
    f_m = np.nanmean(f, axis=0)
    thr = np.nanpercentile(no2_m, 99)
    hot = no2_m >= thr
    print(f"  polluted cells (top 1% NO2, n={hot.sum()}): "
          f"f median={np.nanmedian(f_m[hot]):.3f}  "
          f"range={np.nanmin(f_m[hot]):.3f}-{np.nanmax(f_m[hot]):.3f}")
    ok = 1.0 < np.nanmedian(f_m[hot]) < 3.0
    print(f"\nf sanity (1.0 < median_f_polluted < 3.0): "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int)
    ap.add_argument("--month", type=int)
    ap.add_argument("--start", type=str, help="YYYYMM")
    ap.add_argument("--end", type=str, help="YYYYMM")
    ap.add_argument("--gate1", action="store_true",
                    help="print the gate-1 report for the last month fetched")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.year and args.month:
        months = [(args.year, args.month)]
    elif args.start and args.end:
        rng = pd.period_range(args.start, args.end, freq="M")
        months = [(p.year, p.month) for p in rng]
    else:
        ap.error("give --year/--month or --start/--end")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"opening {URL}", flush=True)
    ds = open_remote()
    times, n_corrupt = build_time_axis(ds)
    print(f"  variables: {len(ds.data_vars)}  "
          f"time: {times[0]} .. {times[-1]} (n={times.size})", flush=True)
    print(f"  time axis rebuilt as uniform hourly; "
          f"{n_corrupt} corrupt server values discarded", flush=True)
    missing = [v for v in VARS if v not in ds.data_vars]
    if missing:
        sys.exit(f"FATAL: variables absent from the collection: {missing}")

    print(f"\nfetching {len(months)} month(s) -> {OUT_DIR}", flush=True)
    last = None
    for year, month in months:
        out = OUT_DIR / f"geoscf_no_no2_{year}{month:02d}.nc"
        if out.exists() and not args.overwrite:
            print(f"  {year}-{month:02d}: exists, SKIP", flush=True)
            continue
        last = fetch_month(ds, times, year, month, out) or last

    if args.gate1 and last is not None:
        gate1(last, months[-1][0], months[-1][1])
    ds.close()


if __name__ == "__main__":
    main()
