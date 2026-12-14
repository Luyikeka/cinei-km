#!/usr/bin/env python3
"""Stage 2 of overnight_5km_depnox.md. Usage: stage2_analysis.py <dir with the 5 km DEPNOX sfc files> <expname> <out prefix>
Runs: 50 km base (S8_LBCFIX_48H), 50 km DEPNOX (S8_LBCFIX_DEPNOX_48H), 5 km R2 (S8_5KM_LBCFIX_48H_R2), 5 km DEPNOX.
Window h24-47 = 2021-01-19 00..23 UTC, lowest model level, instantaneous hourly output.
One station base set for all runs and both methods: CNEMC stations inside both grids and outside both relaxation
zones (refin_c_ctrl 0 or > 12), each sampled at its containing cell (cell tables of analysis/pathways/common.py).
Table 1a  cell-hour method (as the 50 km DEPNOX table / cnemc_compare.py): QC flag 0, >= 75 % valid hours per species
          and station, stations averaged per cell and hour on the run's grid, NMB = sum(M - O) / sum(O) over cell-hours,
          R = correlation of the regional-mean diurnal cycles.
Table 1b  station-median method of the diurnal figures (anim/scripts/fig_5km_vs_50km.py, re-implemented here, nothing
          imported from or written to anim): QC flag 0, >= 20 of 24 valid hours (Ox: both species valid), hourly median
          over the stations of the region, NMB = sum(med_M - med_O) / sum(med_O), R = corrcoef of the 24 medians.
Table 2   deposition effect (DEPNOX - base) at 5 km and 50 km: % change of the lowest-level mean, day (02-08 UTC =
          10-16 Beijing), night (14-20 UTC = 22-04 Beijing), 24 h; domain interior (all cells outside the relaxation
          zone, unweighted as in the 50 km DEPNOX table), China land cells (area-weighted, as analysis/pathways) and
          the cells of the Ox stations.
Table 3   Ox decomposition as analysis/pathways step 1 (means over the Ox stations): 5 km - 50 km for the DEPNOX pair
          and, for reference, the base pair."""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import glob, json, sys
import numpy as np, netCDF4 as nc
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C
import stage3_cnemc as S3

S8 = CINEI_WORK + '/s8_icon'
SRC5, EXP5, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
RUNS = {'50 base': ('50', f'{S8}/output/S8_LBCFIX_48H', 'S8_LBCFIX_48H'), '50 DEPNOX': ('50', f'{S8}/output/S8_LBCFIX_DEPNOX_48H', 'S8_LBCFIX_DEPNOX_48H'),
        '5 base': ('5', f'{S8}/output/S8_5KM_LBCFIX_48H_R2', 'S8_5KM_LBCFIX_48H_R2'), '5 DEPNOX': ('5', SRC5, EXP5)}
REGIONS = {'all': None, 'NCP': (113., 120., 34., 41.), 'YRD': (118., 123., 29., 33.), 'PRD': (112., 115.5, 21.5, 24.),
           'Sichuan': (102.5, 107.5, 28.5, 32.5), 'all-Sich': 'excl'}
FIELDS = {'O3': 'O3_full', 'NO2': 'NO2_full', 'NO': 'NO_full', 'CO': 'CO_full', 'OH': 'OH_full', 'HNO3': 'HNO3_full', 'PAN': 'PAN_full'}
NH = 24
PERIODS = {'day': np.arange(2, 9), 'night': np.arange(14, 21), '24 h': np.arange(24)}
L = []


def P(s=''):
    L.append(s); print(s)


def inbox(lon, lat, box):
    if box is None:
        return np.ones(lon.size, bool)
    if box == 'excl':
        return ~inbox(lon, lat, REGIONS['Sichuan'])
    return (lon >= box[0]) & (lon <= box[1]) & (lat >= box[2]) & (lat <= box[3])


def load(kind, src, exp):
    """field -> (24, ncells) lowest level, ppb, 19 Jan 00..23 UTC; fields the run did not write are skipped"""
    out = {}
    if kind == '50':
        d = nc.Dataset(f'{src}/{exp}_20210119T000000Z.nc')
        tt = np.asarray(d['time'][:], float)
        assert tt.size == NH and abs(tt[0] - 20210119) < 1e-6 and abs(tt[-1] - (20210119 + 23 / 24)) < 1e-4, tt
        for k, v in FIELDS.items():
            if v in d.variables:
                out[k] = np.asarray(d[v][:, -1, :], float) * 1e9
    else:
        files = sorted(glob.glob(f'{src}/{exp}_sfc_20210119T*.nc'))
        d0 = nc.Dataset(files[0])
        for k, v in FIELDS.items():
            if v not in d0.variables:
                continue
            a, tt = [], []
            for fn in files:
                d = nc.Dataset(fn)
                for i in range(len(d['time'])):
                    if abs(float(d['time'][i]) - 20210120) < 1e-6:
                        continue
                    a.append(np.asarray(d[v][i], float).ravel() * 1e9); tt.append(float(d['time'][i]))
            assert len(a) == NH and abs(tt[0] - 20210119) < 1e-6 and abs(tt[-1] - (20210119 + 23 / 24)) < 1e-4, (k, len(a))
            out[k] = np.array(a)
    out['Ox'] = out['O3'] + out['NO2']
    return out


def main():
    res = {'cellhour': {}, 'median': {}, 'depo': {}, 'decomp': {}, 'verdict': {}}
    # ---- stations and observations
    o = nc.Dataset(C.OBS)
    assert 'UTC' in o['time'].long_name and 'hours since 2020-12-31 16:00:00' in o['time'].units
    t0 = int(np.where(np.asarray(o['time'][:]).astype(int) == 18 * 24 + 8)[0][0])          # 2021-01-19 00 UTC
    tw = slice(t0, t0 + NH)
    slon, slat = np.ma.filled(o['lon'][:], np.nan).astype(float), np.ma.filled(o['lat'][:], np.nan).astype(float)
    cell, base = {}, np.isfinite(slon) & np.isfinite(slat)
    for kind in ('50', '5'):
        c = nc.Dataset(C.CELLS[kind])
        cell[kind], r = np.ma.filled(c['cell'][:], -1), np.ma.filled(c['refin_c_ctrl'][:], -1)
        base &= (cell[kind] >= 0) & ((r == 0) | (r > C.RELAX))
    obs = {}
    for sp, var, f in (('O3', 'o3', 1.), ('NO2', 'no2', 1.), ('CO', 'co', 1000.)):                # processed file: ppb, CO in ppm
        x = np.ma.filled(o[var][:, tw], np.nan).astype(float) * f
        obs[sp] = np.where(np.asarray(o[f'qc_{var}'][:, tw]) == 0, x, np.nan)
    obs['Ox'] = obs['O3'] + obs['NO2']
    nval = {sp: np.isfinite(obs[sp]).sum(1) for sp in obs}
    grid = {k: C.grid(k) for k in ('50', '5')}                                                   # lon, lat, area, refin
    M = {r: load(*v) for r, v in RUNS.items()}
    P('Stage 2, S8_5KM_DEPNOX_48H. CNEMC, 2021-01-19 00-23 UTC (h24-47), lowest level. Runs: ' + '; '.join(f'{r} = {RUNS[r][2]}' for r in RUNS))
    P(f'DEPNOX = NO reac 0, NO2 reac 0.1 (base: 1, 1). Station base set (inside both grids, outside both relaxation zones): {int(base.sum())}')
    P('fields per run: ' + '; '.join(f'{r}: {" ".join(k for k in M[r])}' for r in RUNS))
    # ---- Table 1a
    P(); P('Table 1a: cell-hour method (>= 75 % valid hours; stations averaged per cell and hour on the run\'s grid). NMB % / R (diurnal cycle of the regional mean)')
    P(f'{"sp":4s} {"region":8s} | {"stn":>5s} {"cells50":>7s} {"cells5":>6s} {"obs":>6s} | ' + ' | '.join(f'{r:>12s}' for r in RUNS))
    for sp in ('O3', 'NO2', 'CO', 'Ox'):
        keep = base & ((nval['O3'] >= 0.75 * NH) & (nval['NO2'] >= 0.75 * NH) if sp == 'Ox' else nval[sp] >= 0.75 * NH)
        s = np.where(keep)[0]
        tab = {}
        for kind in ('50', '5'):
            cs = np.unique(cell[kind][s])
            O = np.full((cs.size, NH), np.nan)
            pos = np.searchsorted(cs, cell[kind][s])
            for n in range(cs.size):
                with np.errstate(all='ignore'):
                    O[n] = np.nanmean(obs[sp][s[pos == n]], 0)
            tab[kind] = (cs, O)
        for reg, box in REGIONS.items():
            row, ncell, ob = '', {}, None
            for r, (kind, _, _) in RUNS.items():
                cs, O = tab[kind]
                m = inbox(grid[kind][0][cs], grid[kind][1][cs], box)
                k = S3.metrics(M[r][sp][:, cs[m]], O[m].T); ncell[kind] = int(m.sum()); ob = k['obs'] if ob is None else ob
                res['cellhour'][f'{reg}|{sp}|{r}'] = dict(k, cells=int(m.sum()))
                row += f' | {100 * k["NMB"]:+6.1f} {k["r_t"]:5.2f}'
            P(f'{sp:4s} {reg:8s} | {int(inbox(slon[s], slat[s], box).sum()):5d} {ncell["50"]:7d} {ncell["5"]:6d} {ob:6.3g}' + row)
    # ---- Table 1b
    P(); P('Table 1b: station-median method of the diurnal figures (>= 20 of 24 valid hours; hourly median over stations). NMB % / R of the 24 medians')
    P(f'{"sp":4s} {"region":8s} | {"stn":>5s} | ' + ' | '.join(f'{r:>12s}' for r in RUNS))
    for sp in ('O3', 'NO2', 'CO', 'Ox'):
        s = np.where(base & (nval[sp] >= C.MIN_VALID))[0]
        for reg, box in REGIONS.items():
            m = inbox(slon[s], slat[s], box)
            om = np.nanmedian(obs[sp][s[m]], 0)
            row = f'{sp:4s} {reg:8s} | {int(m.sum()):5d}'
            for r, (kind, _, _) in RUNS.items():
                mm = np.median(M[r][sp][:, cell[kind][s[m]]], 1)
                k = dict(n=int(m.sum()), NMB=float((mm - om).sum() / om.sum()), R=float(np.corrcoef(mm, om)[0, 1]), mod=float(mm.mean()), obs=float(om.mean()))
                res['median'][f'{reg}|{sp}|{r}'] = k
                row += f' | {100 * k["NMB"]:+6.1f} {k["R"]:5.2f}'
            P(row)
    # ---- Table 2
    sox = np.where(base & (nval['Ox'] >= C.MIN_VALID))[0]
    P(); P('Table 2: deposition effect, DEPNOX relative to base, lowest-level means on 19 Jan: base -> DEPNOX [ppb] (% change). day = 02-08 UTC, night = 14-20 UTC.')
    P(f'interior = all cells outside the relaxation zone (unweighted; the 5 km interior is larger than the 50 km one because the zone is 12 cell rows on each grid);')
    P(f'China land = country code 156, FR_LAND >= 0.5, outside the relaxation zone, area-weighted; station cells = cells of the {sox.size} Ox stations (each cell once).')
    P('R2 (5 km base) wrote no HNO3 and no PAN, and S8_5KM_DEPNOX_48H has the R2 output list: these two cannot be given at 5 km (n/a).')
    samp = {}
    for kind in ('50', '5'):
        lon, lat, area, rc = grid[kind]
        inner = (rc == 0) | (rc > C.RELAX)
        land = C.china_land(kind)[0]
        stc = np.zeros(rc.size, bool); stc[np.unique(cell[kind][sox])] = True
        samp[kind] = {'interior': (inner, np.ones(rc.size)), 'China land': (land, area), 'station cells': (stc, np.ones(rc.size))}
    for nm in ('interior', 'China land', 'station cells'):
        for per, hs in PERIODS.items():
            for kind, a, b in (('5', '5 base', '5 DEPNOX'), ('50', '50 base', '50 DEPNOX')):
                msk, w = samp[kind][nm]
                row = f'{nm:13s} {per:5s} {kind + " km":5s} ({int(msk.sum()):7d} cells) |'
                for sp in ('NO', 'NO2', 'O3', 'Ox', 'OH', 'HNO3', 'PAN'):
                    if sp not in M[a] or sp not in M[b]:
                        row += f' {sp} n/a |'; continue
                    x = float((M[a][sp][hs][:, msk] * w[msk]).sum() / (w[msk].sum() * hs.size)); y = float((M[b][sp][hs][:, msk] * w[msk]).sum() / (w[msk].sum() * hs.size))
                    res['depo'][f'{nm}|{per}|{kind}|{sp}'] = (x, y)
                    row += f' {sp} {x:.3g}->{y:.3g} ({100 * (y / x - 1):+.1f} %) |'
                P(row.rstrip('|'))
    # ---- Table 3
    P(); P(f'Table 3: Ox decomposition, 5 km minus 50 km, means over the Ox stations ({sox.size}; analysis/pathways step 1). ppb; prod = dOx/dO3, part = -dNO2/dO3')
    P(f'{"pair":7s} {"window":8s} {"region":8s} | {"stn":>5s} {"O3 50km":>7s} {"NO2 50km":>8s} | {"dO3":>6s} {"dNO2":>6s} {"dOx":>6s} | {"prod":>5s} {"part":>5s}')
    for pair, a, b in (('DEPNOX', '50 DEPNOX', '5 DEPNOX'), ('base', '50 base', '5 base')):
        for wn, hs in (('daytime', PERIODS['day']), ('24 h', PERIODS['24 h'])):
            for reg, box in REGIONS.items():
                m = inbox(slon[sox], slat[sox], box)
                c50, c5 = cell['50'][sox[m]], cell['5'][sox[m]]
                o3a, no2a = M[a]['O3'][hs][:, c50].mean(), M[a]['NO2'][hs][:, c50].mean()
                d3, dn = M[b]['O3'][hs][:, c5].mean() - o3a, M[b]['NO2'][hs][:, c5].mean() - no2a
                res['decomp'][f'{pair}|{wn}|{reg}'] = dict(n=int(m.sum()), O3_50=float(o3a), NO2_50=float(no2a), dO3=float(d3), dNO2=float(dn), dOx=float(d3 + dn),
                                                           prod=float((d3 + dn) / d3), part=float(-dn / d3))
                P(f'{pair:7s} {wn:8s} {reg:8s} | {int(m.sum()):5d} {o3a:7.2f} {no2a:8.2f} | {d3:+6.2f} {dn:+6.2f} {d3 + dn:+6.2f} | {(d3 + dn) / d3:+5.2f} {-dn / d3:+5.2f}')
    # ---- verdicts (rules fixed in NOTES.md before the run)
    P(); P('Verdicts (rules of NOTES.md, fixed before the run)')
    n = {sp: {r: 100 * res['median'][f'all-Sich|{sp}|{r}']['NMB'] for r in RUNS} for sp in ('O3', 'NO2')}
    imp = {sp: abs(n[sp]['50 DEPNOX']) - abs(n[sp]['5 DEPNOX']) for sp in n}
    ha = 'supported' if min(imp.values()) >= 5 else 'not supported'
    P(f'Ha (station-median NMB, all excl. Sichuan): O3 50 km DEPNOX {n["O3"]["50 DEPNOX"]:+.1f} -> 5 km DEPNOX {n["O3"]["5 DEPNOX"]:+.1f} (|NMB| smaller by {imp["O3"]:+.1f} points); '
      f'NO2 {n["NO2"]["50 DEPNOX"]:+.1f} -> {n["NO2"]["5 DEPNOX"]:+.1f} ({imp["NO2"]:+.1f} points); threshold 5 points each -> {ha}')
    e = {k: 100 * (res['depo'][f'interior|24 h|{k}|NO2'][1] / res['depo'][f'interior|24 h|{k}|NO2'][0] - 1) for k in ('5', '50')}
    hb = 'supported' if e['5'] >= e['50'] else 'not supported'
    P(f'Hb (NO2, DEPNOX - base, 24 h, domain interior): 5 km {e["5"]:+.1f} %, 50 km {e["50"]:+.1f} % -> {hb}')
    res['verdict'] = dict(Ha=ha, Hb=hb, nmb=n, improvement=imp, depo_no2=e)
    open(f'{OUT}_tables.txt', 'w').write('\n'.join(L) + '\n')
    json.dump(res, open(f'{OUT}_metrics.json', 'w'), indent=0)


if __name__ == '__main__':
    main()
