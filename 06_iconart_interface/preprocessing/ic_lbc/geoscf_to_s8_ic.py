#!/usr/bin/env python3
"""GEOS-CF chem-init file for the S8 MECCA tracers (iart_init_gas = 4, cart_cheminit_type = 'EMAC').

Same method as icon-sens/voc/src/geoscf_to_icon_ic.py (imported read-only, helpers reused): the two GEOS-CF
hourly records around the stamp are averaged, remapped with CDO gencon onto the ICON cells, kept on the
GEOS-5 hybrid levels 37..72 with the verified hyai/hybi table; a mass-weighted domain-mean gate per field.
Differences: the S8 species (sums of GEOS-CF species for lumps), variable names = the XML init_name
(<species>full, KIT awk convention), weights and gate in s8_icon. All fields mol/mol (vmr), as ART expects.

Task 3 (--top72): adds H2O2, HNO3, PAN, N2O5 (inputs/geoscf_extra, same box/levels/stamps as the hox
cache) and extends the file from GEOS levels 37..72 to 1..72, so that the chem-init reaches above the 23 km
ICON top: O3 on all 72 levels from chm_inst_1hr v72 at the stamp (inputs/geoscf_o3v72), T, Q, delp above
level 37 from met_inst_1hr v72 at the stamp; every other species above level 37 repeats its level-37 value,
which is what ART's vertical interpolation did above the old file top anyway (lextrap = .FALSE.).
Gate tolerance 0.2 % (TOL_S8), tighter than the imported 1 %.

Usage: geoscf_to_s8_ic.py --stamp 2021-01-18T00:00 --out <file> [--top72]
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse, json, os, re, shutil, sys, time
sys.dont_write_bytecode = True            # never write __pycache__ into icon-sens
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from geoscf_to_icon_bc import CDO, TOL_GATE, coverage_from_weights, griddes_for, mass_mean, run  # noqa: E402
from geoscf_to_icon_ic import geos5_interfaces, verify_coefficients, DELP_TOL  # noqa: E402

CACHE = CINEI_WORK + '/voc_data/geoscf_3d_hox'
EXTRA = CINEI_WORK + '/s8_icon/inputs/geoscf_extra'      # h2o2, hno3, pan, n2o5 (Task 3)
O3V72 = CINEI_WORK + '/s8_icon/inputs/geoscf_o3v72'      # o3 on 72 levels; delp, ps, t, q at 18T00
TOL_S8 = 0.002
INIT_NEW = ('H2O2', 'HNO3', 'PAN', 'N2O5')                        # init_mode 1 in xml/mecca_tracers_S8_lbc.xml
GRID = CINEI_WORK + '/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01/china_lam_cinei_r03b05_DOM01.nc'
GRIDDES = CINEI_WORK + '/icon-sens/inputs/weights/griddes_CHINA05.txt'
WDIR = CINEI_WORK + '/s8_icon/run/inputs'
PARAMS = CINEI_WORK + '/s8_icon/mech/s8_tracer_params.txt'
M_AIR, M_H2O = 28.9644, 18.0153
# S8 species -> list of (GEOS-CF variable, factor); vmr unless noted
S8_FROM_GEOSCF = {
    'O3': [('o3', 1.)], 'NO': [('no', 1.)], 'NO2': [('no2', 1.)], 'CO': [('co', 1.)], 'CH4': [('ch4', 1.)],
    'HCHO': [('hcho', 1.)], 'CH3CHO': [('ald2', 1.), ('rcho', 1.)], 'C5H8': [('isop', 1.)],
    'LALK': [('c3h8', 1.), ('alk4', 1.)], 'LOLE': [('prpe', 1.)], 'LKET': [('mek', 1.)], 'HONO': [('hno2', 1.)],
    'H2O': [('q', M_AIR / M_H2O)],        # specific humidity -> vmr (q/(1-q) neglected, < 2 %)
}
S8_NEW = {'H2O2': [('h2o2', 1.)], 'HNO3': [('hno3', 1.)], 'PAN': [('pan', 1.)], 'N2O5': [('n2o5', 1.)]}


def extend_top72(src, s8, stamp, used):
    """Task 3: GEOS levels 1..36 on top of the 37..72 cache record.

    O3 on all 72 levels from chm_inst v72 at the stamp; T, Q, delp of levels 1..36 from met_inst v72 at the
    stamp (pure pressure levels, so delp does not depend on ps); every other species above level 37 repeats
    its level-37 value."""
    with xr.open_dataset(os.path.join(O3V72, f'o3v72_{stamp:%Y%m%d}.nc')) as v:
        assert pd.Timestamp(v.time.values[0]) == stamp and 'delp' in v, (v.time.values[0], stamp)
        assert np.array_equal(v.lat.values, src.lat.values) and np.array_equal(v.lon.values, src.lon.values)
        o3 = v['o3'].isel(time=0).values.astype(np.float64)
        top = {k: v[k].isel(time1=0, lev=slice(0, 36)).values.astype(np.float64) for k in ('delp', 't', 'q')}
    lev = np.arange(1, 73, dtype=np.float64)
    out = {}
    for k in ('delp', 't', 'q'):
        out[k] = (('lev', 'lat', 'lon'), np.concatenate([top[k], src[k].values.astype(np.float64)], 0))
    src2 = xr.Dataset({**out, 'ps': (('lat', 'lon'), src['ps'].values.astype(np.float64))},
                      coords={'lev': lev, 'lat': src.lat.values, 'lon': src.lon.values})
    s8n = {}
    for sp, a in s8.items():
        if sp == 'O3':
            s8n[sp] = o3
        elif sp == 'H2O':
            s8n[sp] = src2['q'].values * M_AIR / M_H2O
        else:
            s8n[sp] = np.concatenate([np.repeat(a[:1], 36, 0), a], 0)
    return src2, s8n, lev, used + [f'O3 (72 levels), T, Q, delp above level 37: chm/met_inst v72 at {stamp}']


def main():
    global CACHE, EXTRA, O3V72
    ap = argparse.ArgumentParser()
    ap.add_argument('--stamp', default='2021-01-18T00:00')
    ap.add_argument('--out', required=True)
    ap.add_argument('--nthreads', type=int, default=4)
    ap.add_argument('--top72', action='store_true', help='Task 3: new species and GEOS levels 1..72')
    # 5 km (S8_5KM_LBCFIX_48H): target grid overrides; the defaults are the R03B05 values used at 50 km
    ap.add_argument('--grid-nc', default=GRID, help='ICON grid file of the target cells (uuidOfHGrid)')
    ap.add_argument('--griddes', default=GRIDDES, help='CDO grid description of the target cells')
    ap.add_argument('--wdir', default=WDIR, help='directory for the remap weights and temporary files')
    ap.add_argument('--label', default='r03b05', help='grid label in the weights file name and the title')
    # 2026-12-13 (overnight_week_s8.md): cache directories, defaults = the original caches
    ap.add_argument('--cache', default=CACHE, help='hox cache directory (<YYYYMMDD>.nc)')
    ap.add_argument('--extra', default=EXTRA, help='cache of h2o2, hno3, pan, n2o5')
    ap.add_argument('--o3v72', default=O3V72, help='cache of o3 on 72 levels (o3v72_<YYYYMMDD>.nc)')
    args = ap.parse_args()
    CACHE, EXTRA, O3V72 = args.cache, args.extra, args.o3v72
    if args.top72:
        S8_FROM_GEOSCF.update(S8_NEW)
    t0 = time.time()
    init1 = [l.split('|')[0] for l in open(PARAMS) if l.split('|')[5] == '1']
    if args.top72:
        init1 += list(INIT_NEW)
    assert sorted(init1) == sorted(S8_FROM_GEOSCF), (init1, list(S8_FROM_GEOSCF))
    stamp = pd.Timestamp(args.stamp)
    tmp = os.path.join(args.wdir, f'tmp_{stamp:%Y%m%dT%H%M}')
    os.makedirs(tmp, exist_ok=True)
    griddes, _ = griddes_for(args.griddes)
    gnc = xr.open_dataset(args.grid_nc)
    uuid, ncell = gnc.attrs.get('uuidOfHGrid', ''), int(gnc.sizes['cell'])
    gnc.close()
    recs = []
    for t in (stamp - pd.Timedelta(hours=1), stamp):
        p = os.path.join(CACHE, f'{t:%Y%m%d}.nc')
        if os.path.exists(p):
            d = xr.open_dataset(p)
            want = t + pd.Timedelta(minutes=30)
            if want in pd.DatetimeIndex(d.time.values):
                r = d.sel(time=want)
                if args.top72:
                    with xr.open_dataset(os.path.join(EXTRA, f'{t:%Y%m%d}.nc')) as e:
                        r = xr.merge([r, e.sel(time=want).load()], join='exact')
                recs.append(r)
    assert recs, f'no cached GEOS-CF record for {stamp}'
    src = xr.concat(recs, dim='time', data_vars='all').mean('time', keep_attrs=True) if len(recs) > 1 else recs[0]
    used = [str(pd.Timestamp(r.time.values)) for r in recs]
    lev = src['lev'].values
    s8 = {}
    for sp, terms in S8_FROM_GEOSCF.items():
        s8[sp] = sum(f * src[v].values.astype(np.float64) for v, f in terms)
    if args.top72:
        src, s8, lev, used = extend_top72(src, s8, stamp, used)
    hyai, hybi = geos5_interfaces(lev)
    emax, emean = verify_coefficients(hyai, hybi, src['delp'].values.astype(np.float64), src['ps'].values.astype(np.float64))
    assert emax <= DELP_TOL, emax
    dv = {'T': (('lev', 'lat', 'lon'), src['t'].values.astype(np.float32)),
          'Q': (('lev', 'lat', 'lon'), src['q'].values.astype(np.float32)),
          'PS': (('lat', 'lon'), src['ps'].values.astype(np.float32)),
          'delp': (('lev', 'lat', 'lon'), src['delp'].values.astype(np.float32))}
    for sp, a in s8.items():
        dv[f'{sp}full'] = (('lev', 'lat', 'lon'), a.astype(np.float32))
    ll = xr.Dataset(dv, coords={'lev': lev.astype(np.float32), 'lat': src['lat'].values, 'lon': src['lon'].values})
    ll['lev'].attrs = {'positive': 'down'}
    ll['lat'].attrs = {'units': 'degrees_north'}
    ll['lon'].attrs = {'units': 'degrees_east'}
    sp_nc, dp_nc = os.path.join(tmp, 'src.nc'), os.path.join(tmp, 'dst.nc')
    ll.to_netcdf(sp_nc)
    nlat, nlon = ll.sizes['lat'], ll.sizes['lon']
    wpath = os.path.join(args.wdir, f'weights_gencon_{nlat}x{nlon}_hox_to_{ncell}_{args.label}.nc')
    if not os.path.exists(wpath):
        run([CDO, '-P', str(args.nthreads), f'gencon,{griddes}', sp_nc, wpath])
    cov, a_src, a_dst = coverage_from_weights(wpath, nlat * nlon, ncell)
    run([CDO, '-f', 'nc4', '-P', str(args.nthreads), f'remap,{griddes},{wpath}', sp_nc, dp_nc])
    dst = xr.open_dataset(dp_nc, decode_times=False).load()
    cdim = [c for c in dst['T'].dims if c != 'lev'][0]
    # The hox cache box (70-140E, 15-55N) misses 96 of the 9316 LAM cells (edge rows, inside the
    # boundary zone, where chemistry is not computed). The gate uses the covered cells; then those
    # cells take the value of the nearest covered cell.
    bad = ~np.isfinite(dst['PS'].values)
    from scipy.spatial import cKDTree
    lat, lon = dst['clat'].values, dst['clon'].values
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    near = np.where(~bad)[0][cKDTree(xyz[~bad]).query(xyz[bad])[1]]
    n_filled = int(bad.sum())
    print(f'cells outside the GEOS-CF box: {n_filled}, filled from the nearest covered cell', flush=True)
    nl = lev.size
    m_src = (src['delp'].values.astype(np.float64) * (1 - src['q'].values.astype(np.float64))).reshape(nl, -1)
    m_dst = (dst['delp'].values.astype(np.float64) * (1 - dst['Q'].values.astype(np.float64))).reshape(nl, -1)
    hg = {}
    a_ok = np.where(bad, 0., a_dst)
    m_dst = np.nan_to_num(m_dst)
    for sp, a in s8.items():
        b = mass_mean(a.reshape(nl, -1), m_src, cov * a_src)
        c = mass_mean(np.nan_to_num(dst[f'{sp}full'].values.astype(np.float64)).reshape(nl, -1), m_dst, a_ok)
        hg[sp] = {'before': b, 'after': c, 'rel': c / b - 1, 'pass': bool(abs(c / b - 1) <= (TOL_S8 if args.top72 else TOL_GATE))}
    for v in ['T', 'Q', 'PS'] + [f'{sp}full' for sp in s8]:
        arr = dst[v].values
        arr[..., bad] = arr[..., near]
        assert np.isfinite(arr).all(), v
        dst[v].values = arr
    ok = all(v['pass'] for v in hg.values())
    ic = xr.Dataset(coords={'time': ('time', [float(stamp.hour)]), 'lev': ('lev', lev.astype(np.float64))})
    ic['time'].attrs = {'standard_name': 'time', 'units': f'hours since {stamp:%Y-%m-%d} 00:00:00',
                        'calendar': 'proleptic_gregorian', 'axis': 'T'}
    ic['lev'].attrs = {'standard_name': 'hybrid_sigma_pressure', 'long_name': f'GEOS-5 model level at layer midpoints ({int(lev[0])}..72)',
                       'formula': 'hyam hybm (mlev=hyam+hybm*aps)', 'formula_terms': 'ap: hyam b: hybm ps: PS',
                       'units': 'level', 'positive': 'down'}
    for c in ('clon', 'clat'):
        ic[c] = ((cdim,), dst[c].values)
        ic[c].attrs = dict(dst[c].attrs)
        ic[c].attrs['bounds'] = f'{c}_bnds'
        ic[f'{c}_bnds'] = ((cdim, 'nv'), dst[f'{c}_bnds'].values)
    ic['hyai'] = (('nhyi',), hyai); ic['hyai'].attrs = {'units': 'Pa'}
    ic['hybi'] = (('nhyi',), hybi); ic['hybi'].attrs = {'units': '1'}
    ic['hyam'] = (('nhym',), 0.5 * (hyai[1:] + hyai[:-1])); ic['hyam'].attrs = {'units': 'Pa'}
    ic['hybm'] = (('nhym',), 0.5 * (hybi[1:] + hybi[:-1])); ic['hybm'].attrs = {'units': '1'}
    for name, attrs in (('T', {'standard_name': 'air_temperature', 'units': 'K'}),
                        ('Q', {'standard_name': 'specific_humidity', 'units': 'kg kg-1'})):
        ic[name] = (('time', 'lev', cdim), dst[name].values[None].astype(np.float32))
        ic[name].attrs = {**attrs, 'CDI_grid_type': 'unstructured'}
    ic['PS'] = (('time', cdim), dst['PS'].values[None].astype(np.float32))
    ic['PS'].attrs = {'standard_name': 'surface_air_pressure', 'units': 'Pa', 'CDI_grid_type': 'unstructured'}
    names = []
    for sp in s8:
        n = f'{sp}full'
        names.append(n)
        ic[n] = (('time', 'lev', cdim), dst[n].values[None].astype(np.float32))
        ic[n].attrs = {'units': 'mol mol-1', 'long_name': f'S8 {sp} from GEOS-CF ' + ' + '.join(f'{f:g}*{v}' if f != 1 else v for v, f in S8_FROM_GEOSCF[sp]),
                       'CDI_grid_type': 'unstructured', 'gate_rel': round(hg[sp]['rel'], 7)}
    ic.attrs = {'Conventions': 'CF-1.6', 'uuidOfHGrid': uuid,
                'title': f'GEOS-CF chem-init for S8 MECCA tracers, {stamp:%Y-%m-%dT%H:%M}Z, {args.label.upper()} China LAM',
                'cart_cheminit_type': 'EMAC (press = hyai + hybi * PS, hyai in Pa)', 'source_records': ', '.join(used),
                'source': f'{CACHE} (GEOS-CF chm/met tavg 1 h)', 'generator': 's8_icon/scripts/geoscf_to_s8_ic.py',
                'gate': json.dumps({k: round(v['rel'], 7) for k, v in hg.items()}),
                'filled_cells': f'{n_filled} cells outside the GEOS-CF box (70-140E, 15-55N) filled from the nearest covered cell'}
    if os.path.exists(args.out):
        os.remove(args.out)
    ic.to_netcdf(args.out, engine='netcdf4', encoding={v: {'zlib': True, 'complevel': 4} for v in ('T', 'Q', 'PS', *names)})
    dst.close()
    shutil.rmtree(tmp, ignore_errors=True)
    for k, v in hg.items():
        print(f"  {k:8s} before {v['before']:.4e} after {v['after']:.4e} rel {v['rel']:+.2e} {'PASS' if v['pass'] else 'FAIL'}")
    print(f'wrote {args.out}; coefficient check max {emax:.3f} Pa; GATE {"PASS" if ok else "FAIL"}; {time.time() - t0:.0f} s')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
