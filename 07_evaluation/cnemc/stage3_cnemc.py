#!/usr/bin/env python3
"""Stage 3 (overnight_5km_s8.md): CNEMC quick check of S8_5KM_LBCFIX_48H on day 2 (h24-47 = 2021-01-19 00..23 UTC),
with the method of the 50 km comparison (s8_icon/scripts/cnemc_compare.py, REPORT section 15):
  O3, NO2, CO, Ox = O3 + NO2; obs QC'd (qc flag 0), time axis UTC; >= 75 % day-2 completeness per species and station;
  station -> containing triangle (here R02B09, written to inputs/cnemc_station_cells_r02b09.nc); cells with
  refin_c_ctrl 1-12 dropped; stations averaged per cell and hour; metrics over cell-hours:
  NMB = sum(M - O) / sum(O); r_t = correlation of the regional-mean diurnal cycles; r_pooled over all cell-hours.
Regions: all (domain), NCP, YRD, PRD (boxes of cnemc_compare.py).
Table A: 5 km, next to the 50 km S8_LBCFIX_48H numbers of figures/p3_cnemc_metrics.json (50 km cells).
Table B (like for like): both runs at the same stations and hours (station-hours, no cell averaging; stations kept
  on both grids).
Usage: stage3_cnemc.py <dir with the 5 km sfc files> [expname]"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_SCRATCH = _os.environ.get("CINEI_SCRATCH", "/path/to/cinei_scratch")
import glob, json, sys
import numpy as np, netCDF4 as nc
from scipy.spatial import cKDTree

D5 = CINEI_WORK + '/s8_icon/S8_5KM_LBCFIX_48H'
OBS = CINEI_WORK + '/obs/cnemc/processed/cnemc_2021-01.nc'
G5 = CINEI_WORK + '/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01/china_lam_cinei_r02b09_DOM01.nc'
G50 = CINEI_WORK + '/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01/china_lam_cinei_r03b05_DOM01.nc'
F50 = CINEI_SCRATCH + '/s8_icon/S8_LBCFIX_48H/S8_LBCFIX_48H_20210119T000000Z.nc'
F50B = CINEI_WORK + '/s8_icon/output/S8_LBCFIX_48H/S8_LBCFIX_48H_20210119T000000Z.nc'
M50 = CINEI_WORK + '/s8_icon/figures/p3_cnemc_metrics.json'
REGIONS = {'all': None, 'NCP': (113., 120., 34., 41.), 'YRD': (118., 123., 29., 33.), 'PRD': (112., 115.5, 21.5, 24.)}
KEY50 = {'all': 'domain', 'NCP': 'NCP', 'YRD': 'YRD', 'PRD': 'PRD'}
SPECIES = [('O3', 'ppb'), ('NO2', 'ppb'), ('CO', 'ppm'), ('Ox', 'ppb')]
NH = 24


def xyz(lon, lat):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def station_cells(grid, slon, slat):
    """containing triangle (0-based, -1 outside), as cnemc_compare.station_cells"""
    g = nc.Dataset(grid)
    clon, clat = np.asarray(g['clon'][:]), np.asarray(g['clat'][:])
    V = xyz(np.asarray(g['vlon'][:]), np.asarray(g['vlat'][:]))
    voc = np.asarray(g['vertex_of_cell'][:]) - 1
    a, b, c = V[voc[0]], V[voc[1]], V[voc[2]]
    P = xyz(np.radians(slon), np.radians(slat))
    _, cand = cKDTree(xyz(clon, clat)).query(P, k=8)
    cell = np.full(slon.size, -1)
    for s in range(slon.size):
        for k in cand[s]:
            e = [np.dot(P[s], np.cross(a[k], b[k])), np.dot(P[s], np.cross(b[k], c[k])), np.dot(P[s], np.cross(c[k], a[k]))]
            if min(e) >= 0 or max(e) <= 0:
                cell[s] = k
                break
    return cell, np.degrees(clon), np.degrees(clat), np.asarray(g['refin_c_ctrl'][:])


def metrics(M, O):
    """M, O: (hour, unit) with NaN where the observation is missing"""
    valid = np.isfinite(O)
    if not valid.any():
        return None
    dlt = (M - O)[valid]
    with np.errstate(all='ignore'):
        om = np.nanmean(O, 1)
    mm = np.array([np.mean(M[h, valid[h]]) if valid[h].any() else np.nan for h in range(M.shape[0])])
    ok = np.isfinite(om) & np.isfinite(mm)
    return dict(n=int(valid.sum()), obs=float(np.nanmean(O)), mod=float(np.mean(M[valid])), NMB=float(dlt.sum() / O[valid].sum()),
                r_t=float(np.corrcoef(mm[ok], om[ok])[0, 1]) if ok.sum() > 2 else float('nan'), r_p=float(np.corrcoef(M[valid], O[valid])[0, 1]))


def main():
    src = sys.argv[1]; exp = sys.argv[2] if len(sys.argv) > 2 else 'S8_5KM_LBCFIX_48H'
    o = nc.Dataset(OBS)
    assert 'UTC' in o['time'].long_name
    t = nc.num2date(o['time'][:], o['time'].units, only_use_cftime_datetimes=False)
    t0 = [i for i, x in enumerate(t) if (x.year, x.month, x.day, x.hour) == (2021, 1, 19, 0)][0]
    tw = slice(t0, t0 + NH)
    slat, slon = np.ma.filled(o['lat'][:], np.nan).astype(float), np.ma.filled(o['lon'][:], np.nan).astype(float)
    okp = np.isfinite(slat) & np.isfinite(slon)
    cell5 = np.full(slat.size, -1); cell50 = np.full(slat.size, -1)
    c5, lon5, lat5, rc5 = station_cells(G5, slon[okp], slat[okp]); cell5[okp] = c5
    c50, lon50, lat50, rc50 = station_cells(G50, slon[okp], slat[okp]); cell50[okp] = c50
    sc5 = np.where(cell5 >= 0, rc5[np.maximum(cell5, 0)], -1); sc50 = np.where(cell50 >= 0, rc50[np.maximum(cell50, 0)], -1)
    with nc.Dataset(f'{D5}/inputs/cnemc_station_cells_r02b09.nc', 'w') as w:
        w.createDimension('station', slat.size)
        for name, arr, dt, att in (('station', np.asarray(o['station'][:]), str, {}), ('lat', slat, 'f8', {'units': 'degrees_north'}),
                                   ('lon', slon, 'f8', {'units': 'degrees_east'}),
                                   ('cell', cell5, 'i4', {'long_name': 'containing r02b09 cell, 0-based (-1: outside domain)'}),
                                   ('refin_c_ctrl', sc5, 'i4', {'long_name': 'refin_c_ctrl of that cell (-1: outside)'})):
            v = w.createVariable(name, dt, ('station',)); v[:] = arr; v.setncatts(att)
        w.setncatts({'grid': G5, 'source': OBS, 'method': 'point in spherical triangle (vertex_of_cell, vlon, vlat)',
                     'script': 'S8_5KM_LBCFIX_48H/scripts/stage3_cnemc.py'})
    obs = {}
    for sp, var in (('O3', 'o3'), ('NO2', 'no2'), ('CO', 'co')):
        x = np.ma.filled(o[var][:, tw], np.nan).astype(float)
        obs[sp] = np.where(np.asarray(o[f'qc_{var}'][:, tw]) == 0, x, np.nan)
    keep = {sp: np.isfinite(obs[sp]).sum(1) >= 0.75 * NH for sp in obs}
    obs['Ox'] = obs['O3'] + obs['NO2']; keep['Ox'] = keep['O3'] & keep['NO2']
    use5 = (cell5 >= 0) & ((sc5 == 0) | (sc5 > 12)); use50 = (cell50 >= 0) & ((sc50 == 0) | (sc50 > 12))
    # 5 km model, day 2, lowest level
    files = sorted(glob.glob(f'{src}/{exp}_sfc_20210119T*.nc'))
    m5 = {}
    for sp, f in (('O3', 1e9), ('NO2', 1e9), ('CO', 1e6)):
        a, tt = [], []
        for fn in files:
            d = nc.Dataset(fn)
            for k in range(len(d['time'])):
                if abs(float(d['time'][k]) - 20210120.) < 1e-6:
                    continue
                a.append(np.asarray(d[f'{sp}_full'][k], float).ravel() * f); tt.append(float(d['time'][k]))
        assert len(a) == NH and abs(tt[0] - 20210119.) < 1e-6 and abs(tt[-1] - (20210119. + 23. / 24.)) < 1e-4, (len(a), tt[:1], tt[-1:])
        m5[sp] = np.array(a)
    m5['Ox'] = m5['O3'] + m5['NO2']
    f50 = F50 if glob.glob(F50) else F50B
    d50 = nc.Dataset(f50)
    m50 = {sp: np.asarray(d50[f'{sp}_full'][:, -1, :], float) * f for sp, f in (('O3', 1e9), ('NO2', 1e9), ('CO', 1e6))}
    m50['Ox'] = m50['O3'] + m50['NO2']
    ref = json.load(open(M50))['metrics']
    L = [f'Stage 3: CNEMC day 2 (2021-01-19 00-23 UTC, h24-47), {exp} (5 km) vs S8_LBCFIX_48H (50 km)',
         f'stations: {slat.size} in file, {int((cell5 >= 0).sum())} inside the 5 km domain, {int(((sc5 >= 1) & (sc5 <= 12)).sum())} in refin_c_ctrl 1-12 (dropped)',
         '', 'Table A: same method on each grid (stations averaged per cell and hour; metrics over cell-hours). 50 km: figures/p3_cnemc_metrics.json',
         f'{"species":7s} {"region":6s} | {"cells":>5s} {"obs":>7s} {"5 km":>7s} {"NMB":>6s} {"r_t":>5s} {"r_pool":>6s} | {"cells":>5s} {"obs":>7s} {"50 km":>7s} {"NMB":>6s} {"r_t":>5s} {"r_pool":>6s}']
    res = {'A': {}, 'B': {}}
    for sp, unit in SPECIES:
        s = np.where(keep[sp] & use5)[0]
        cs = np.unique(cell5[s])
        O = np.full((cs.size, NH), np.nan)
        for n, c in enumerate(cs):
            with np.errstate(all='ignore'):
                O[n] = np.nanmean(obs[sp][s[cell5[s] == c]], 0)
        for reg, box in REGIONS.items():
            m = np.ones(cs.size, bool) if box is None else (lon5[cs] >= box[0]) & (lon5[cs] <= box[1]) & (lat5[cs] >= box[2]) & (lat5[cs] <= box[3])
            k5 = metrics(m5[sp][:, cs[m]], O[m].T)
            r = ref.get(f'{KEY50[reg]}|{sp}', {}); k50 = r.get('S8_LBCFIX_48H')
            res['A'][f'{reg}|{sp}'] = {'5km': k5, '50km': k50, 'cells5': int(m.sum()), 'cells50': r.get('n_cells')}
            L.append(f'{sp + " " + unit:7s} {reg:6s} | {int(m.sum()):5d} {k5["obs"]:7.3g} {k5["mod"]:7.3g} {100 * k5["NMB"]:+5.0f}% {k5["r_t"]:5.2f} {k5["r_p"]:6.2f} | '
                     + (f'{r["n_cells"]:5d} {r["obs_mean"]:7.3g} {k50["model_mean"]:7.3g} {100 * k50["NMB"]:+5.0f}% {k50["r_t"]:5.2f} {k50["r_pooled"]:6.2f}' if k50 else 'n/a'))
    L += ['', 'Table B: like for like, the same stations and hours for both runs (station-hours; station kept on both grids)',
          f'{"species":7s} {"region":6s} | {"stn":>5s} {"obs":>7s} | {"5 km":>7s} {"NMB":>6s} {"r_t":>5s} {"r_pool":>6s} | {"50 km":>7s} {"NMB":>6s} {"r_t":>5s} {"r_pool":>6s}']
    for sp, unit in SPECIES:
        s = np.where(keep[sp] & use5 & use50)[0]
        for reg, box in REGIONS.items():
            m = np.ones(s.size, bool) if box is None else (slon[s] >= box[0]) & (slon[s] <= box[1]) & (slat[s] >= box[2]) & (slat[s] <= box[3])
            O = obs[sp][s[m]].T
            a, b = metrics(m5[sp][:, cell5[s[m]]], O), metrics(m50[sp][:, cell50[s[m]]], O)
            res['B'][f'{reg}|{sp}'] = {'5km': a, '50km': b, 'stations': int(m.sum())}
            L.append(f'{sp + " " + unit:7s} {reg:6s} | {int(m.sum()):5d} {a["obs"]:7.3g} | {a["mod"]:7.3g} {100 * a["NMB"]:+5.0f}% {a["r_t"]:5.2f} {a["r_p"]:6.2f} | '
                     f'{b["mod"]:7.3g} {100 * b["NMB"]:+5.0f}% {b["r_t"]:5.2f} {b["r_p"]:6.2f}')
    open(f'{D5}/figures/stage3_cnemc_tables.txt', 'w').write('\n'.join(L) + '\n')
    json.dump(res, open(f'{D5}/figures/stage3_cnemc_metrics.json', 'w'), indent=0)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
