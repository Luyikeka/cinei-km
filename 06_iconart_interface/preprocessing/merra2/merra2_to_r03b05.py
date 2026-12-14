#!/usr/bin/env python3
"""Patch 09 input (REPORT 19.4): MERRA-2 M2T1NXAER species AOD550 -> r03b05 cells, conservative remap.

cdo mergetime (5 daily subsets) | selname BC/OC/SU/DU/SS/TOTEXTTAU | remapcon onto the r03b05 grid file,
then rewritten as merra2/r03b05/merra2_aod550_r03b05_20210117-21.nc:
  dims cell (9316, grid-file order = ICON global index - 1), time (120)
  time [hours since 2021-01-17T00:00Z] = centres of the hourly means (HH:30)
  BCEXTTAU, OCEXTTAU, SUEXTTAU, DUEXTTAU, SSEXTTAU, TOTEXTTAU (time, cell), float32
  global attribute ref_date = 20210117
Checks: species sum vs TOTEXTTAU, region means vs the bilinear evaluation (19.2), value at cell 5474 at 19 Jan 04 UTC.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
import glob
import os
import subprocess
import sys
import numpy as np
import netCDF4 as nc
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '07_evaluation', 'cnemc'))
import analyse_part2 as A
import cnemc_compare as C

S8 = CINEI_WORK + '/s8_icon'
OUT = f'{S8}/merra2/r03b05'
VARS = ['BCEXTTAU', 'OCEXTTAU', 'SUEXTTAU', 'DUEXTTAU', 'SSEXTTAU', 'TOTEXTTAU']
# --grid (2026-12-09, S8_5KM_M2AER_48H): target grid; the default r03b05 is the original behaviour.
# name: (grid file, number of cells, 0-based NCP diagnostic cell)
GRIDS = {'r03b05': (A.GRID, 9316, 5473),
         'r02b09': (CINEI_WORK + '/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01/'
                    'china_lam_cinei_r02b09_DOM01.nc', 1008236, 410479)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', choices=sorted(GRIDS), default='r03b05')
    GN = ap.parse_args().grid
    GRIDF, NCELL, c = GRIDS[GN]
    OUT = f'{S8}/merra2/{GN}'
    os.makedirs(OUT, exist_ok=True)
    fs = sorted(glob.glob(f'{S8}/merra2/raw/MERRA2_400.tavg1_2d_aer_Nx.*.subset.nc4'))
    assert len(fs) == 5
    tmp1, tmp2 = f'{OUT}/tmp_merged.nc', f'{OUT}/tmp_remapcon.nc'
    subprocess.run(['cdo', '-O', '-f', 'nc4', 'mergetime'] + fs + [tmp1], check=True)
    subprocess.run(['cdo', '-O', '-f', 'nc4', f'remapcon,{GRIDF}', f'-selname,{",".join(VARS)}', tmp1, tmp2], check=True)
    d = nc.Dataset(tmp2)
    t = nc.num2date(d['time'][:], d['time'].units, only_use_cftime_datetimes=False)
    import datetime as dt
    th = np.array([(x - dt.datetime(2021, 1, 17)).total_seconds() / 3600. for x in t])
    assert th.size == 120 and abs(th[0] - 0.5) < 1e-6 and np.allclose(np.diff(th), 1.)
    data = {v: np.asarray(d[v][:], np.float32) for v in VARS}
    ncell = data['TOTEXTTAU'].shape[1]
    assert ncell == NCELL and all(np.isfinite(x).all() for x in data.values())
    f = f'{OUT}/merra2_aod550_{GN}_20210117-21.nc'
    w = nc.Dataset(f, 'w')
    w.createDimension('time', th.size)
    w.createDimension('cell', ncell)
    tv = w.createVariable('time', 'f8', ('time',))
    tv[:] = th
    tv.units = 'hours since 2021-01-17 00:00:00'
    tv.long_name = 'centre of the MERRA-2 hourly mean (HH:30 UTC)'
    for v in VARS:
        x = w.createVariable(v, 'f4', ('time', 'cell'), zlib=True)
        x[:] = data[v]
        x.units = '1'
        x.long_name = f'MERRA-2 M2T1NXAER {v} (AOD 550 nm), first-order conservative remap (cdo remapcon) to {GN}'
    w.setncatts({'ref_date': np.int32(20210117), 'grid': GRIDF, 'number_of_cells': np.int32(ncell),
                 'source': 'MERRA-2 M2T1NXAER V5.12.4 (GMAO 2015, DOI 10.5067/KLICLTZ8EM9D), subsets in merra2/raw (MANIFEST.txt)',
                 'method': f'cdo mergetime; cdo remapcon,<{GN} grid file>', 'script': 'scripts/merra2_to_r03b05.py'})
    w.close()
    os.remove(tmp1)
    os.remove(tmp2)
    # checks
    sp = sum(data[v] for v in VARS[:5])
    print(f'wrote {f}: {th.size} times x {ncell} cells; max |sum(species) - TOTEXTTAU| = {np.abs(sp - data["TOTEXTTAU"]).max():.2e}')
    g = nc.Dataset(GRIDF)
    lat, lon, ctrl = np.degrees(g['clat'][:]), np.degrees(g['clon'][:]), g['refin_c_ctrl'][:]
    keep = (ctrl == 0) | (ctrl > 12)
    k = [i for i, h in enumerate(th) if h in (51.5, 52.5)]          # 19 Jan 03:30 and 04:30
    tot = data['TOTEXTTAU'][k].mean(0)
    for name, box in C.REGIONS.items():
        mk = keep.copy() if box is None else keep & (lon >= box[0]) & (lon <= box[1]) & (lat >= box[2]) & (lat <= box[3])
        print(f'   19 Jan 04 UTC {name:14s} conservative mean AOD550 {tot[mk].mean():.3f} (bilinear evaluation in 19.2 for comparison)')
    print(f'   cell {c} (global {c + 1}) 19 Jan 04 UTC: ' + ', '.join(f'{v} {data[v][k, c].mean():.4f}' for v in VARS)
          + ' (bilinear in 19.2: total 0.452)')
    print(f'   cell {c}: hourly TOTEXTTAU 18T23:30..20T00:30 for the dry-run check: '
          + ' '.join(f'{h:.1f}:{data["TOTEXTTAU"][i, c]:.4f}' for i, h in enumerate(th) if 23 <= h <= 25))


if __name__ == '__main__':
    main()
