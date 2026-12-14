#!/usr/bin/env python3
"""Task 3: MECCA lateral boundary files for S8 from GEOS-CF (kg/kg, full tracer names).

For every 3-hourly forcing stamp this script copies the ERA5 forcing file
(era5_china/latbc_r03b05/forcing_ML_<stamp>_lbc.nc, 5,988 strip cells, 137
levels) into OUT and appends one variable per S8 tracer with a GEOS-CF
counterpart, named after the ICON tracer (`O3_full`, `NO_full`, ...) and
holding the MASS mixing ratio in kg/kg as ART defines it for MECCA tracers:
mmr = vmr * mol_weight / amd (amd = 28.970 g/mol, mol_weight from
xml/mecca_tracers_S8_lbc.xml; ART converts back with POST_OP_SCALE =
amd/1000/mol_weight, REPORT section 5). ICON's latbc path reads the variable
straight into the tracer (no unit conversion, mo_async_latbc_utils.f90).

Source per stamp HH:00:
  - hox + extra caches (tavg, HH:30): the records HH-1:30 and HH:30 averaged,
    as in geoscf_to_s8_ic.py; GEOS levels 37..72;
  - O3 on all 72 levels from chm_inst v72 at HH:00 (inputs/geoscf_o3v72);
  - every other species above level 37 repeats its level-37 value;
  - H2O_full is NOT from GEOS-CF: it is the forcing file's own QV
    (vmr = QV * M_air/M_H2O, as the chem-init does with GEOS q), so the MECCA
    water at the boundary matches the boundary humidity ICON uses.
Steps: CDO gencon remap of the 72-level fields (and ps) onto the strip,
linear-in-ln(p) interpolation from the GEOS mid-level pressures
(hyam + hybm * ps, GEOS-5 table) onto the ERA5 mid-level pressures
(hyam + hybm * exp(LNPS) of the forcing file), clamped at both ends.

Gates (any failure: exit 1; written to OUT/gate_lbc.json):
  1. units round trip: the appended variable read back from the merged file,
     times amd/mol_weight, equals the interpolated GEOS-CF vmr within 0.2 %
     (max over all points with vmr > 1e-15);
  2. horizontal remap: mass-weighted strip mean after the remap within 0.5 % (0.2 % until 2026-12-13)
     of the coverage-weighted source mean, per species and stamp, on GEOS
     levels (as the chem-init gate);
  3. no name clash: no tracer name of the run (MECCA full names and NOX_TOT)
     is a case-insensitive prefix of any other variable in the merged file;
  4. reported, not gated: column mass below the GEOS level-37 top before and
     after the vertical interpolation.

Usage: geoscf_to_s8_lbc.py --out-dir DIR [--start 2021-01-18T00 --end 2021-01-21T00]
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse, json, os, re, shutil, sys, time
sys.dont_write_bytecode = True            # never write __pycache__ into icon-sens
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from geoscf_to_icon_bc import CDO, coverage_from_weights, mass_mean, run          # noqa: E402
from geoscf_bc_vertical import interp_logp                                        # noqa: E402
from geoscf_to_icon_ic import geos5_interfaces                                    # noqa: E402

CACHE = CINEI_WORK + '/voc_data/geoscf_3d_hox'
EXTRA = CINEI_WORK + '/s8_icon/inputs/geoscf_extra'
O3V72 = CINEI_WORK + '/s8_icon/inputs/geoscf_o3v72'
FORCING = CINEI_WORK + '/era5_china/latbc_r03b05'
GRIDDES = CINEI_WORK + '/icon-sens/inputs/weights/griddes_LATBC05.txt'
STRIP_NC = (CINEI_WORK + '/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01/'
            'china_lam_cinei_r03b05_DOM01_latbc.grid.nc')
XML = CINEI_WORK + '/s8_icon/xml/mecca_tracers_S8_lbc.xml'
WDIR = CINEI_WORK + '/s8_icon/run/inputs'
AMD = 28.970                     # g/mol, mo_physical_constants amd (ART's conversion)
M_AIR, M_H2O = 28.9644, 18.0153  # as geoscf_to_s8_ic.py (q -> vmr)
TOL = 0.002           # units round trip
# Horizontal-remap check: internal check, accepted at 0.5 % by the user on 2026-11-16 (REPORT 11.3) and again on 2026-12-13
# for the week files; it was 0.2 % (= TOL) before 2026-12-13, which NO exceeds at 50 km through plume smoothing.
TOL_REMAP = 0.005
# S8 species -> GEOS-CF terms (vmr); H2O from the forcing QV (see above)
S8_FROM_GEOSCF = {
    'O3': [('o3', 1.)], 'NO': [('no', 1.)], 'NO2': [('no2', 1.)], 'CO': [('co', 1.)], 'CH4': [('ch4', 1.)],
    'HCHO': [('hcho', 1.)], 'CH3CHO': [('ald2', 1.), ('rcho', 1.)], 'C5H8': [('isop', 1.)],
    'LALK': [('c3h8', 1.), ('alk4', 1.)], 'LOLE': [('prpe', 1.)], 'LKET': [('mek', 1.)], 'HONO': [('hno2', 1.)],
    'H2O2': [('h2o2', 1.)], 'HNO3': [('hno3', 1.)], 'PAN': [('pan', 1.)], 'N2O5': [('n2o5', 1.)],
}


def xml_species():
    """mol_weight [g/mol] of the tracers with latbc = file, and all tracer names of the run."""
    t = open(XML).read()
    mw, names = {}, []
    for m in re.finditer(r'<meccatracer id="(\w+)"(.*?)</meccatracer>', t, re.S):
        names.append(f'{m.group(1)}_full')
        if '<latbc type="char">file</latbc>' in m.group(2):
            mw[m.group(1)] = 1000. * float(re.search(r'<mol_weight type="real">\s*([^<]+?)\s*</mol_weight>', m.group(2))[1])
    return mw, names + ['NOX_TOT']


def source(stamp):
    """GEOS-CF fields for the stamp on GEOS levels 1..72 (lev, lat, lon): ps, vmr per S8 species."""
    recs = []
    for t in (stamp - pd.Timedelta(hours=1), stamp):
        want = t + pd.Timedelta(minutes=30)
        p = os.path.join(CACHE, f'{t:%Y%m%d}.nc')
        if not os.path.exists(p):
            continue
        with xr.open_dataset(p) as d:
            if want not in pd.DatetimeIndex(d.time.values):
                continue
            r = d[['ps'] + sorted({v for sp, tt in S8_FROM_GEOSCF.items() if sp != 'O3' for v, _ in tt if v not in ('h2o2', 'hno3', 'pan', 'n2o5')})].sel(time=want).load()
        with xr.open_dataset(os.path.join(EXTRA, f'{t:%Y%m%d}.nc')) as e:
            r = xr.merge([r, e.sel(time=want).load()], join='exact', compat='no_conflicts')
        recs.append(r)
    assert recs, stamp
    src = xr.concat(recs, dim='time').mean('time') if len(recs) > 1 else recs[0]
    with xr.open_dataset(os.path.join(O3V72, f'o3v72_{stamp:%Y%m%d}.nc')) as v:
        o3 = v['o3'].sel(time=stamp).values.astype(np.float64)
        assert np.array_equal(v.lat.values, src.lat.values) and np.array_equal(v.lon.values, src.lon.values)
    vmr = {}
    for sp, terms in S8_FROM_GEOSCF.items():
        if sp == 'O3':
            vmr[sp] = o3
            continue
        a = sum(f * src[v].values.astype(np.float64) for v, f in terms)          # levels 37..72
        vmr[sp] = np.concatenate([np.repeat(a[:1], 36, 0), a], 0)
    return src['ps'].values.astype(np.float64), vmr, src.lat.values, src.lon.values, len(recs)


def main():
    global FORCING, CACHE, EXTRA, O3V72
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--start', default='2021-01-18T00')
    ap.add_argument('--end', default='2021-01-21T00')
    ap.add_argument('--nthreads', type=int, default=4)
    # 5 km (S8_5KM_LBCFIX_48H): boundary-grid overrides; the defaults are the R03B05 values used at 50 km
    ap.add_argument('--forcing', default=FORCING, help='directory of the ERA5 forcing_ML_<stamp>_lbc.nc files to copy')
    ap.add_argument('--griddes', default=GRIDDES, help='CDO grid description of the boundary strip cells')
    ap.add_argument('--strip-nc', default=STRIP_NC, help='ICON boundary grid file (uuidOfHGrid)')
    ap.add_argument('--wdir', default=WDIR, help='directory for the remap weights')
    ap.add_argument('--label', default='latbc_r03b05', help='grid label in the weights file name')
    # 2026-12-13 (overnight_week_s8.md): cache directories, defaults = the original caches
    ap.add_argument('--cache', default=CACHE, help='hox cache directory (<YYYYMMDD>.nc)')
    ap.add_argument('--extra', default=EXTRA, help='cache of h2o2, hno3, pan, n2o5')
    ap.add_argument('--o3v72', default=O3V72, help='cache of o3 on 72 levels (o3v72_<YYYYMMDD>.nc)')
    args = ap.parse_args()
    CACHE, EXTRA, O3V72 = args.cache, args.extra, args.o3v72
    FORCING = args.forcing
    t0 = time.time()
    mw, run_names = xml_species()
    assert sorted(mw) == sorted(list(S8_FROM_GEOSCF) + ['H2O']), (sorted(mw), sorted(S8_FROM_GEOSCF))
    os.makedirs(args.out_dir, exist_ok=True)
    tmp = os.path.join(args.out_dir, 'tmp')
    os.makedirs(tmp, exist_ok=True)
    hyai, hybi = geos5_interfaces(np.arange(1, 73))
    with xr.open_dataset(args.strip_nc) as g:
        uuid_strip, ncell = g.attrs['uuidOfHGrid'], int(g.sizes['cell'])
    stamps = pd.date_range(args.start, args.end, freq='3h')
    gate = {'tolerance': TOL, 'tolerance_remap': TOL_REMAP, 'stamps': {}}
    ok = True
    for stamp in stamps:
        ps, vmr, lat, lon, nrec = source(stamp)
        # 1) horizontal: one file with ps and every species on 72 levels -> strip (gencon)
        dv = {'ps': (('lat', 'lon'), ps.astype(np.float32))}
        for sp, a in vmr.items():
            dv[sp] = (('lev', 'lat', 'lon'), a.astype(np.float32))
        ll = xr.Dataset(dv, coords={'lev': np.arange(1, 73, dtype=np.float32), 'lat': lat, 'lon': lon})
        ll['lat'].attrs = {'units': 'degrees_north'}
        ll['lon'].attrs = {'units': 'degrees_east'}
        sp_nc, dp_nc = os.path.join(tmp, 'src.nc'), os.path.join(tmp, 'dst.nc')
        ll.to_netcdf(sp_nc)
        wpath = os.path.join(args.wdir, f'weights_gencon_{lat.size}x{lon.size}_hox_to_{ncell}_{args.label}.nc')
        if not os.path.exists(wpath):
            run([CDO, '-P', str(args.nthreads), f'gencon,{args.griddes}', sp_nc, wpath])
        cov, a_src, a_dst = coverage_from_weights(wpath, lat.size * lon.size, ncell)
        run([CDO, '-f', 'nc4', '-P', str(args.nthreads), f'remap,{args.griddes},{wpath}', sp_nc, dp_nc])
        dst = xr.open_dataset(dp_nc, decode_times=False).load()
        ps_d = dst['ps'].values.astype(np.float64)
        good = np.isfinite(ps_d)
        # strip cells outside the GEOS-CF box (south edge): nearest covered strip cell
        from scipy.spatial import cKDTree
        clat, clon = dst['clat'].values, dst['clon'].values
        xyz = np.c_[np.cos(clat) * np.cos(clon), np.cos(clat) * np.sin(clon), np.sin(clat)]
        near = np.where(good)[0][cKDTree(xyz[good]).query(xyz[~good])[1]]
        g_st = {'records': nrec, 'filled_cells': int((~good).sum()), 'species': {}}
        dpg = np.diff(hyai)[:, None] + np.diff(hybi)[:, None] * ps_d[None]           # GEOS layer dp on strip
        dps = (np.diff(hyai)[:, None, None] + np.diff(hybi)[:, None, None] * ps[None]).reshape(72, -1)
        a_ok = np.where(good, a_dst, 0.)
        for sp in vmr:
            b = mass_mean(vmr[sp].reshape(72, -1), dps, cov * a_src)
            c = mass_mean(np.nan_to_num(dst[sp].values.astype(np.float64)), np.nan_to_num(dpg), a_ok)
            g_st['species'][sp] = {'remap_rel': c / b - 1}
        ps_d[~good] = ps_d[near]
        # 2) vertical: GEOS mid pressures -> ERA5 mid pressures of the forcing file
        f_src = os.path.join(FORCING, f'forcing_ML_{stamp:%Y%m%dT%H}0000Z_lbc.nc')
        f_dst = os.path.join(args.out_dir, os.path.basename(f_src))
        with nc.Dataset(f_src) as fs:
            assert fs.uuidOfHGrid == uuid_strip, (fs.uuidOfHGrid, uuid_strip)
            assert np.allclose(fs['clat'][:], clat) and np.allclose(fs['clon'][:], clon)
            ps_e = np.exp(fs['LNPS'][0, 0, :].astype(np.float64))
            pm_e = fs['hyam'][:].astype(np.float64)[:, None] + fs['hybm'][:].astype(np.float64)[:, None] * ps_e[None]
            pi_e = fs['hyai'][:].astype(np.float64)[:, None] + fs['hybi'][:].astype(np.float64)[:, None] * ps_e[None]
            qv = fs['QV'][0].astype(np.float64)
            tattrs = {a: fs['T'].getncattr(a) for a in ('CDI_grid_type', 'coordinates')}
        pi_g = hyai[:, None] + hybi[:, None] * ps_d[None]
        pm_g = 0.5 * (pi_g[1:] + pi_g[:-1])
        out = {}
        for sp in vmr:
            a = dst[sp].values.astype(np.float64)
            a[:, ~good] = a[:, near]
            out[sp] = interp_logp(pm_g, a, pm_e)
            # column mass below the level-37 top interface, before / after (reported)
            ptop = pi_g[36]
            m_b = (a[36:] * np.diff(pi_g[36:], axis=0)).sum(0)
            dpe = np.clip(np.minimum(pi_e[1:], ps_e) - np.maximum(pi_e[:-1], ptop), 0, None)
            m_a = (out[sp] * dpe).sum(0)
            g_st['species'][sp]['column_rel'] = float((m_a * a_dst).sum() / (m_b * a_dst).sum() - 1)
        out['H2O'] = qv * M_AIR / M_H2O
        # 3) merge into a copy of the forcing file
        shutil.copyfile(f_src, f_dst)
        with nc.Dataset(f_dst, 'a') as fd:
            for sp, v in out.items():
                name = f'{sp}_full'
                x = fd.createVariable(name, 'f4', ('time', 'lev', 'cell'))
                x.setncatts({'long_name': f'S8 {sp} mass mixing ratio (MECCA convention vmr*mol_weight/amd)',
                             'units': 'kg kg-1', 'mol_weight_g_mol': mw[sp], **tattrs,
                             'source': 'ERA5 QV of this file' if sp == 'H2O' else 'GEOS-CF, ' + ' + '.join(t for t, _ in S8_FROM_GEOSCF[sp])})
                x[0] = (v * mw[sp] / AMD).astype(np.float32)
            fd.setncattr('s8_lbc', f'S8 MECCA tracers appended by s8_icon/scripts/geoscf_to_s8_lbc.py, {pd.Timestamp.now("UTC"):%Y-%m-%dT%H:%MZ}')
        # gates 1 and 3 on the merged file
        with nc.Dataset(f_dst) as fd:
            allv = [v.lower() for v in fd.variables]
            for sp, v in out.items():
                back = fd[f'{sp}_full'][0].astype(np.float64) * AMD / mw[sp]
                m = v > 1e-15
                rt = float(np.max(np.abs(back[m] / v[m] - 1))) if m.any() else 0.
                g_st['species'].setdefault(sp, {})['roundtrip_max_rel'] = rt
        clash = [(t, v) for t in run_names for v in allv if v != t.lower() and v.startswith(t.lower())]
        g_st['prefix_clash'] = clash
        st_ok = not clash
        for sp, r in g_st['species'].items():
            r['pass'] = bool(r['roundtrip_max_rel'] <= TOL and abs(r.get('remap_rel', 0.)) <= TOL_REMAP)
            st_ok &= r['pass']
        g_st['pass'] = bool(st_ok)
        ok &= st_ok
        gate['stamps'][f'{stamp:%Y-%m-%dT%H}'] = g_st
        worst = max(abs(r.get('remap_rel', 0.)) for r in g_st['species'].values())
        wrt = max(r['roundtrip_max_rel'] for r in g_st['species'].values())
        wcol = max(abs(r.get('column_rel', 0.)) for r in g_st['species'].values())
        print(f'{stamp:%Y-%m-%dT%H}: records {nrec}, filled {g_st["filled_cells"]}, remap max {worst:.1e}, '
              f'round trip max {wrt:.1e}, column below L37 max {wcol:.1e}, clashes {len(clash)} '
              f'{"PASS" if st_ok else "FAIL"}', flush=True)
        dst.close()
    shutil.rmtree(tmp, ignore_errors=True)
    gate['pass'] = bool(ok)
    json.dump(gate, open(os.path.join(args.out_dir, 'gate_lbc.json'), 'w'), indent=1)
    print(f'{len(stamps)} files in {args.out_dir}; GATE {"PASS" if ok else "FAIL"}; {time.time() - t0:.0f} s')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
