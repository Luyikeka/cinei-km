#!/usr/bin/env python3
"""overnight_week_s8.md: MERRA-2 species AOD550 for the week 17 Jan 00 UTC - 25 Jan 00 UTC 2021 on r03b05 or r02b09.
Same method as scripts/merra2_to_r03b05.py (cdo mergetime | selname | remapcon onto the ICON grid file), with the ten daily
subsets 16-25 Jan: merra2/raw (17-21 Jan, unchanged) and merra2/raw_week (16, 22-25 Jan). Nothing existing is rewritten.
Output (refuses to overwrite):
  merra2/<grid>/merra2_aod550_<grid>_20210116-25.nc        240 hourly means, time = hours since 2021-01-16 00 UTC (HH:30),
                                                            global attribute ref_date = 20210116
  --segments: merra2/<grid>/week_segments/merra2_aod550_<grid>_seg<NN>_<start>.nc for the sixteen 12 h restart segments
              of the 5 km run: the 16 records from 1.5 h before the segment start to 1.5 h after its end (the 48 h run's
              file had 51 records; the reader keeps the whole file on every rank and stops if the model time is outside it).
Checks: finite, non-negative; records 17 Jan 00:30 - 21 Jan 23:30 bitwise identical to the existing 17-21 file of the grid;
every segment file bitwise identical to the week file at its records.
Usage: merra2_week.py --grid r03b05|r02b09 [--segments]"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_SCRATCH = _os.environ.get("CINEI_SCRATCH", "/path/to/cinei_scratch")
import argparse, datetime as dt, glob, os, subprocess
import numpy as np, netCDF4 as nc

S8 = CINEI_WORK + '/s8_icon'
VARS = ['BCEXTTAU', 'OCEXTTAU', 'SUEXTTAU', 'DUEXTTAU', 'SSEXTTAU', 'TOTEXTTAU']
Z = CINEI_WORK + '/grids'
GRIDS = {'r03b05': (f'{Z}/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01/china_lam_cinei_r03b05_DOM01.nc', 9316),
         'r02b09': (f'{Z}/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01/china_lam_cinei_r02b09_DOM01.nc', 1008236)}
REF = dt.datetime(2021, 1, 16)
T0 = dt.datetime(2021, 1, 17)


def write(path, th, data, gn, gridf, note):
    assert not os.path.exists(path), path
    w = nc.Dataset(path, 'w')
    w.createDimension('time', th.size); w.createDimension('cell', data[VARS[0]].shape[1])
    tv = w.createVariable('time', 'f8', ('time',)); tv[:] = th
    tv.units = 'hours since 2021-01-16 00:00:00'; tv.long_name = 'centre of the MERRA-2 hourly mean (HH:30 UTC)'
    for v in VARS:
        x = w.createVariable(v, 'f4', ('time', 'cell'), zlib=True); x[:] = data[v]
        x.units = '1'; x.long_name = f'MERRA-2 M2T1NXAER {v} (AOD 550 nm), first-order conservative remap (cdo remapcon) to {gn}'
    w.setncatts({'ref_date': np.int32(20210116), 'grid': gridf, 'number_of_cells': np.int32(data[VARS[0]].shape[1]),
                 'source': 'MERRA-2 M2T1NXAER V5.12.4 (GMAO 2015, DOI 10.5067/KLICLTZ8EM9D), subsets in merra2/raw (MANIFEST.txt) and merra2/raw_week (MANIFEST_week.txt)',
                 'method': f'cdo mergetime; cdo remapcon,<{gn} grid file>', 'script': 'week/scripts/merra2_week.py', 'note': note})
    w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', choices=sorted(GRIDS), required=True)
    ap.add_argument('--segments', action='store_true')
    a = ap.parse_args()
    gridf, ncell = GRIDS[a.grid]
    out = f'{S8}/merra2/{a.grid}'
    week = f'{out}/merra2_aod550_{a.grid}_20210116-25.nc'
    fs = sorted(glob.glob(f'{S8}/merra2/raw/MERRA2_400.tavg1_2d_aer_Nx.*.subset.nc4') + glob.glob(f'{S8}/merra2/raw_week/MERRA2_400.tavg1_2d_aer_Nx.*.subset.nc4'),
                key=os.path.basename)
    assert [os.path.basename(f).split('.')[2] for f in fs] == [f'202101{d}' for d in range(16, 26)], fs
    tmp = os.environ.get('TMPDIR', CINEI_SCRATCH + '/tmp')
    tmp1, tmp2 = f'{tmp}/m2week_{a.grid}_merged.nc', f'{tmp}/m2week_{a.grid}_remapcon.nc'
    subprocess.run(['cdo', '-O', '-f', 'nc4', 'mergetime'] + fs + [tmp1], check=True)
    subprocess.run(['cdo', '-O', '-f', 'nc4', f'remapcon,{gridf}', f'-selname,{",".join(VARS)}', tmp1, tmp2], check=True)
    d = nc.Dataset(tmp2)
    t = nc.num2date(d['time'][:], d['time'].units, only_use_cftime_datetimes=False)
    th = np.array([(x - REF).total_seconds() / 3600. for x in t])
    assert th.size == 240 and abs(th[0] - 0.5) < 1e-6 and np.allclose(np.diff(th), 1.)
    data = {v: np.asarray(d[v][:], np.float32) for v in VARS}
    assert data['TOTEXTTAU'].shape[1] == ncell and all(np.isfinite(x).all() and (x >= 0).all() for x in data.values())
    write(week, th, data, a.grid, gridf, 'whole week')
    print(f'wrote {week}: {th.size} times x {ncell} cells; max |sum(species) - TOTEXTTAU| = {np.abs(sum(data[v] for v in VARS[:5]) - data["TOTEXTTAU"]).max():.2e}')
    old = nc.Dataset(f'{out}/merra2_aod550_{a.grid}_20210117-21.nc')
    assert int(old.ref_date) == 20210117 and len(old['time']) == 120
    k = np.flatnonzero((th > 24) & (th < 144))
    assert np.allclose(th[k] - 24, old['time'][:])
    same = all(np.array_equal(data[v][k], np.asarray(old[v][:], np.float32)) for v in VARS)
    print(f'records 17 Jan 00:30 - 21 Jan 23:30 bitwise identical to the existing 17-21 file: {same}')
    assert same
    if a.segments:
        os.makedirs(f'{out}/week_segments', exist_ok=True)
        for n in range(16):
            s = 24. + 12 * n                                  # segment start, hours since 16 Jan 00 UTC
            kk = np.flatnonzero((th >= s - 1.5) & (th <= s + 12 + 1.5))
            assert kk.size == 16 and th[kk[0]] <= s - 0.5 and th[kk[-1]] >= s + 12.5
            p = f'{out}/week_segments/merra2_aod550_{a.grid}_seg{n + 1:02d}_{T0 + dt.timedelta(hours=12 * n):%Y%m%dT%H}.nc'
            write(p, th[kk], {v: data[v][kk] for v in VARS}, a.grid, gridf, f'segment {n + 1}: model time {s - 24:.0f}-{s - 12:.0f} h after 2021-01-17 00 UTC')
            c = nc.Dataset(p)
            assert all(np.array_equal(np.asarray(c[v][:]), data[v][kk]) for v in VARS) and int(c.ref_date) == 20210116
            print(f'  {os.path.basename(p)}: {kk.size} records, {th[kk[0]]:.1f}-{th[kk[-1]]:.1f} h, {os.path.getsize(p) / 1e6:.0f} MB, identical to the week file')
    os.remove(tmp1); os.remove(tmp2)


if __name__ == '__main__':
    main()
