#!/usr/bin/env python
"""Task 3 step 5: GEOS-CF h2o2, hno3, pan, n2o5 for the S8 IC/LBC.

Same box, levels and hourly time stamps as the existing cache
${CINEI_WORK}/voc_data/geoscf_3d_hox (chm_tavg_1hr_g1440x721_v36,
70-140E, 15-55N at 0.25 deg, GEOS levels 37..72, HH:30). Only the four
species are fetched: t, delp, q, ps and phis are already in that cache for
the same days and are not pulled again (they would triple the volume).

The network layer (Remote, retry_load, time_axis) and the truncated-slab
check are imported read-only from icon-sens/voc/src, as in
fetch_geoscf_window.py. One file per day: <cache>/<YYYYMMDD>.nc.

Usage: fetch_geoscf_s8_extra.py --day 2021-01-17 [--hours 24] [--cache-dir DIR]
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

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import fetch_geoscf_month as F                                            # noqa: E402
import fetch_geoscf_window as W                                           # noqa: E402

SPECIES = ('h2o2', 'hno3', 'pan', 'n2o5')
CACHE_DIR = CINEI_WORK + '/s8_icon/inputs/geoscf_extra'
REF = CINEI_WORK + '/voc_data/geoscf_3d_hox'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day', required=True, help='YYYY-MM-DD')
    ap.add_argument('--hours', type=int, default=24)
    ap.add_argument('--cache-dir', default=CACHE_DIR)
    # 2026-12-13 (overnight_week_s8.md): hox cache that gives the reference box, levels and stamps of the day (default unchanged)
    ap.add_argument('--hox-dir', default=REF)
    args = ap.parse_args()
    d = pd.Timestamp(args.day)
    os.makedirs(args.cache_dir, exist_ok=True)
    path = os.path.join(args.cache_dir, f'{d:%Y%m%d}.nc')

    # box and level axis taken from the existing cache file of the same day
    with xr.open_dataset(os.path.join(args.hox_dir, f'{d:%Y%m%d}.nc')) as ref:
        lat_ref, lon_ref, lev_ref = ref.lat.values, ref.lon.values, ref.lev.values
        t_ref = pd.DatetimeIndex(ref.time.values[:args.hours])
    chm = F.Remote(F.BASE + W.CHM)
    tc = F.time_axis(chm.ds)
    assert [float(v) for v in chm.ds.lev.values] == [float(v) for v in lev_ref]
    want = pd.date_range(d + pd.Timedelta(minutes=30), periods=args.hours, freq='h')
    assert (want == t_ref).all(), (want[:2], t_ref[:2])
    ic = np.flatnonzero(tc.isin(want))
    assert ic.size == args.hours, ic.size
    c0, c1 = int(ic[0]), int(ic[-1]) + 1
    sl = dict(lat=slice(float(lat_ref[0]), float(lat_ref[-1])), lon=slice(float(lon_ref[0]), float(lon_ref[-1])))
    assert np.array_equal(chm.ds.lat.sel(lat=sl['lat']).values, lat_ref)
    assert np.array_equal(chm.ds.lon.sel(lon=sl['lon']).values, lon_ref)

    t0 = time.time()
    data = {v: W.checked_load(lambda v=v: chm.ds[v].isel(time=slice(c0, c1)).sel(**sl), f'{v} {d:%Y-%m-%d}', chm)
            for v in SPECIES}
    chm.close()
    ds = xr.Dataset({v: (('time', 'lev', 'lat', 'lon'), data[v]) for v in SPECIES},
                    coords={'time': want, 'lev': lev_ref.astype(np.float32), 'lat': lat_ref, 'lon': lon_ref})
    for v in SPECIES:
        ds[v].attrs = {'units': 'mol mol-1', 'long_name': f'{v} volume mixing ratio, dry air (GEOS-CF chm_tavg)'}
    ds.attrs = {'title': f'GEOS-CF 3D China-box window day {d:%Y-%m-%d}, S8 extra species',
                'source_chm': F.BASE + W.CHM, 'box_and_levels': f'identical to {REF}',
                'time_note': 'hourly time-averaged, stamped at HH:30', 'created': pd.Timestamp.now('UTC').isoformat(),
                'script': os.path.abspath(__file__)}
    ds.to_netcdf(path + '.tmp', encoding={v: {'zlib': True, 'complevel': 4, 'dtype': 'float32'} for v in SPECIES})
    os.replace(path + '.tmp', path)
    print(f'{d:%Y-%m-%d}: {args.hours} h, {os.path.getsize(path) / 1e6:.0f} MB, {time.time() - t0:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
