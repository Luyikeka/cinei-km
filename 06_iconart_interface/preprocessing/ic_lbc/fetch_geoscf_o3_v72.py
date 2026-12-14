#!/usr/bin/env python
"""Task 3: GEOS-CF O3 on all 72 levels, to extend the S8 chem-init and LBC O3
from the 36-level cache top (GEOS level 37, 78.5 hPa) to the 23 km ICON top.

O3 from chm_inst_1hr_g1440x721_v72 (instantaneous, HH:00), same box as
voc_data/geoscf_3d_hox (70-140E, 15-55N, 161 x 281). One file per day,
<cache>/o3v72_<YYYYMMDD>.nc. With --met, also delp, ps, t and q of the first hour
from met_inst_1hr_g1440x721_v72 (level pressures, checked against the GEOS-5
hyai/hybi table; t and q above level 37 for the chem-init geopotential).

Network layer imported read-only from icon-sens/voc/src, as in
fetch_geoscf_s8_extra.py.

Usage: fetch_geoscf_o3_v72.py --day 2021-01-17 [--hours 24] [--met]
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

CHM72 = 'chm_inst_1hr_g1440x721_v72'
MET72 = 'met_inst_1hr_g1440x721_v72'
CACHE_DIR = CINEI_WORK + '/s8_icon/inputs/geoscf_o3v72'
REF = CINEI_WORK + '/voc_data/geoscf_3d_hox/20210117.nc'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day', required=True, help='YYYY-MM-DD')
    ap.add_argument('--hours', type=int, default=24)
    ap.add_argument('--cache-dir', default=CACHE_DIR)
    ap.add_argument('--met', action='store_true', help='also delp, ps, t, q of the first hour')
    args = ap.parse_args()
    d = pd.Timestamp(args.day)
    os.makedirs(args.cache_dir, exist_ok=True)
    with xr.open_dataset(REF) as ref:
        lat_ref, lon_ref = ref.lat.values, ref.lon.values
    sl = dict(lat=slice(float(lat_ref[0]), float(lat_ref[-1])), lon=slice(float(lon_ref[0]), float(lon_ref[-1])))
    want = pd.date_range(d, periods=args.hours, freq='h')                # instantaneous, HH:00

    t0 = time.time()
    chm = F.Remote(F.BASE + CHM72)
    tc = F.time_axis(chm.ds)
    ic = np.flatnonzero(tc.isin(want))
    assert ic.size == args.hours, (ic.size, tc[:3])
    lev = chm.ds.lev.values
    assert lev.size == 72 and float(lev[0]) == 1.0 and float(lev[-1]) == 72.0, lev[:3]
    assert np.array_equal(chm.ds.lat.sel(lat=sl['lat']).values, lat_ref)
    assert np.array_equal(chm.ds.lon.sel(lon=sl['lon']).values, lon_ref)
    c0, c1 = int(ic[0]), int(ic[-1]) + 1
    o3 = W.checked_load(lambda: chm.ds['o3'].isel(time=slice(c0, c1)).sel(**sl), f'o3 {d:%Y-%m-%d}', chm)
    chm.close()
    ds = xr.Dataset({'o3': (('time', 'lev', 'lat', 'lon'), o3)},
                    coords={'time': want, 'lev': lev.astype(np.float32), 'lat': lat_ref, 'lon': lon_ref})
    ds['o3'].attrs = {'units': 'mol mol-1', 'long_name': 'ozone volume mixing ratio, dry air (GEOS-CF chm_inst v72)'}
    enc = {'o3': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    if args.met:
        met = F.Remote(F.BASE + MET72)
        tm = F.time_axis(met.ds)
        im = int(np.flatnonzero(tm.isin(want[:1]))[0])
        for v in ('delp', 'ps', 't', 'q'):
            a = W.checked_load(lambda v=v: met.ds[v].isel(time=slice(im, im + 1)).sel(**sl), f'{v} {d:%Y-%m-%d}', met)
            dims = ('time1', 'lev', 'lat', 'lon') if a.ndim == 4 else ('time1', 'lat', 'lon')
            ds[v] = (dims, a)
            ds[v].attrs = {'units': {'t': 'K', 'q': 'kg kg-1'}.get(v, 'Pa'), 'note': f'{MET72}, first hour only ({want[0]})'}
            enc[v] = {'zlib': True, 'complevel': 4, 'dtype': 'float32'}
        met.close()
    ds.attrs = {'title': f'GEOS-CF O3, 72 levels, China box, day {d:%Y-%m-%d}',
                'source_chm': F.BASE + CHM72, 'box': f'identical to {REF}',
                'time_note': 'instantaneous, HH:00', 'created': pd.Timestamp.now('UTC').isoformat(),
                'script': os.path.abspath(__file__)}
    path = os.path.join(args.cache_dir, f'o3v72_{d:%Y%m%d}.nc')
    ds.to_netcdf(path + '.tmp', encoding=enc)
    os.replace(path + '.tmp', path)
    print(f'{d:%Y-%m-%d}: {args.hours} h, {os.path.getsize(path) / 1e6:.0f} MB, {time.time() - t0:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
