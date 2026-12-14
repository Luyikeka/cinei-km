#!/usr/bin/env python3
"""CNEMC comparison, exactly as pre-registered in REPORT section 15 (2026-11-17 16:32 CET).

Day 2 (2021-01-19T00Z..19T23Z), O3, NO2, CO, Ox = O3 + NO2. Runs S8_LBCFIX_48H, S8_48H; GEOS-CF
(hox cache, level 72, tavg record ending at the hour) as reference. Stations -> containing r03b05
triangle; >= 75 % day-2 completeness per species; cells with refin_c_ctrl 1-12 dropped; stations
averaged per cell and hour. Outputs:
  inputs/cnemc_station_cells_r03b05.nc
  figures/p3_cnemc_metrics.json, p3_cnemc_tables.txt, p3_cnemc_diurnal.png, p3_cnemc_o3_aft_bias_map.png
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import datetime as _dt
import json
import sys
import numpy as np
import netCDF4 as nc
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import analyse_part2 as A

S8 = CINEI_WORK + '/s8_icon'
OBS = CINEI_WORK + '/obs/cnemc/processed/cnemc_2021-01.nc'
HOX = CINEI_WORK + '/voc_data/geoscf_3d_hox/{}.nc'
RUNS = ['S8_LBCFIX_48H', 'S8_48H', 'GEOS-CF']
TAG = 'p3_cnemc'          # output prefix; argv: RUN,RUN,...,GEOS-CF TAG [START HOURS] (REPORT 18.5: same design, other runs)
REGIONS = {'domain': None, 'NCP': (113., 120., 34., 41.), 'YRD': (118., 123., 29., 33.),
           'PRD': (112., 115.5, 21.5, 24.), 'Sichuan Basin': (102.5, 107.5, 28.5, 32.5)}
SPECIES = [('O3', 'ppb'), ('NO2', 'ppb'), ('CO', 'ppm'), ('Ox', 'ppb')]
NH = 24
START = _dt.datetime(2021, 1, 19, 0)   # first hour of the window; argv 3 (YYYY-MM-DDTHH) and 4 (hours) change it
SLOT = {'S8_LBCFIX_48H': '#2a78d6', 'S8_48H': '#eb6834', 'GEOS-CF': '#1baf7a',
        'S8_AERCLIM_48H': '#eda100', 'S8_AERX_48H': '#e87ba4'}
INK, INK2, GRID, SURF = '#1f1f1e', '#5f5e5a', '#e4e3df', '#fcfcfb'


def xyz(lon, lat):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def station_cells(slon, slat):
    """Containing triangle (0-based cell index, -1 if outside), by the sign of the three edge planes."""
    g = nc.Dataset(A.GRID)
    clon, clat = g['clon'][:], g['clat'][:]
    vlon, vlat = g['vlon'][:], g['vlat'][:]
    voc = g['vertex_of_cell'][:] - 1                                   # (3, ncell)
    assert g['vlon'].units == 'radian'
    V = xyz(vlon, vlat)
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
    return cell


def main():
    lat, lon, ctrl = A.grid()
    o = nc.Dataset(OBS)
    t = nc.num2date(o['time'][:], o['time'].units, only_use_cftime_datetimes=False)
    t0 = [i for i, x in enumerate(t) if (x.year, x.month, x.day, x.hour) == (START.year, START.month, START.day, START.hour)][0]
    tw = slice(t0, t0 + NH)
    end = START + _dt.timedelta(hours=NH - 1)
    assert end.date() == START.date(), 'the window must lie within one daily output file'
    assert (t[t0 + NH - 1].day, t[t0 + NH - 1].hour) == (end.day, end.hour)
    h0 = START.hour
    slat, slon = np.ma.filled(o['lat'][:], np.nan).astype(float), np.ma.filled(o['lon'][:], np.nan).astype(float)
    sid = np.asarray(o['station'][:])
    ok_pos = np.isfinite(slat) & np.isfinite(slon)
    cell = np.full(slat.size, -1)
    cell[ok_pos] = station_cells(slon[ok_pos], slat[ok_pos])
    sctrl = np.where(cell >= 0, ctrl[np.maximum(cell, 0)], -1)
    # station-to-cell file
    w = nc.Dataset(f'{S8}/inputs/cnemc_station_cells_r03b05.nc', 'w')
    w.createDimension('station', slat.size)
    for name, arr, dt, att in (('station', sid, str, {}), ('lat', slat, 'f8', {'units': 'degrees_north'}),
                               ('lon', slon, 'f8', {'units': 'degrees_east'}),
                               ('cell', cell, 'i4', {'long_name': 'containing r03b05 cell, 0-based (-1: outside domain)'}),
                               ('refin_c_ctrl', sctrl, 'i4', {'long_name': 'refin_c_ctrl of that cell (-1: outside)'})):
        v = w.createVariable(name, dt, ('station',))
        v[:] = arr
        v.setncatts(att)
    w.setncatts({'grid': A.GRID, 'source': OBS, 'method': 'point in spherical triangle (vertex_of_cell, vlon, vlat)',
                 'script': 'scripts/cnemc_compare.py'})
    w.close()

    # observations, day 2, QC'd; per-species completeness >= 75 %
    obs = {}
    for sp, var in (('O3', 'o3'), ('NO2', 'no2'), ('CO', 'co')):
        x = np.ma.filled(o[var][:, tw], np.nan).astype(float)
        q = np.asarray(o[f'qc_{var}'][:, tw])
        obs[sp] = np.where(q == 0, x, np.nan)
    keep = {sp: (np.isfinite(obs[sp]).sum(1) >= 0.75 * NH) for sp in obs}
    obs['Ox'] = obs['O3'] + obs['NO2']
    keep['Ox'] = keep['O3'] & keep['NO2']
    use_cell = (cell >= 0) & ((sctrl == 0) | (sctrl > 12))
    mapping = {'stations_total': int(slat.size), 'with_position': int(ok_pos.sum()), 'inside_domain': int((cell >= 0).sum()),
               'in_relaxation_zone_dropped': int(((sctrl >= 1) & (sctrl <= 12)).sum()), 'kept_cells_region': {}}
    # per cell and hour
    cells_sp, obs_c = {}, {}
    for sp in obs:
        s = np.where(keep[sp] & use_cell)[0]
        cs = np.unique(cell[s])
        arr = np.full((cs.size, NH), np.nan)
        for n, c in enumerate(cs):
            with np.errstate(all='ignore'):
                arr[n] = np.nanmean(obs[sp][s[cell[s] == c]], 0)
        cells_sp[sp], obs_c[sp] = cs, arr
        mapping[f'{sp}_stations_kept'] = int(s.size)
        mapping[f'{sp}_cells'] = int(cs.size)

    # models at the cells, day-2 hours
    allc = np.unique(np.concatenate(list(cells_sp.values())))
    pos = {c: k for k, c in enumerate(allc)}
    mod = {}
    for run in [r for r in RUNS if r != 'GEOS-CF']:
        f = [x for x in A.files(run) if f'{START:%Y%m%d}T000000Z' in x][0]
        d = nc.Dataset(f)
        tt = d['time'][h0:h0 + NH]
        day = float(f'{START:%Y%m%d}')
        assert tt.size == NH and abs(tt[0] - (day + h0 / 24.)) < 1e-4 and abs(tt[-1] - (day + (h0 + NH - 1) / 24.)) < 1e-4
        k = -1
        mod[run] = {'O3': np.asarray(d['O3_full'][h0:h0 + NH, k, allc], float) * 1e9,
                    'NO2': np.asarray(d['NO2_full'][h0:h0 + NH, k, allc], float) * 1e9,
                    'CO': np.asarray(d['CO_full'][h0:h0 + NH, k, allc], float) * 1e6}
        d.close()
    # hour ending at H: record stamped H-0:30, i.e. record (H - 1 h).hour of the file of the day of H - 1 h
    recs = [START + _dt.timedelta(hours=h - 1) for h in range(NH)]
    gf = {}
    for r in recs:
        if f'{r:%Y%m%d}' not in gf:
            gf[f'{r:%Y%m%d}'] = nc.Dataset(HOX.format(f'{r:%Y%m%d}'))
            gx = gf[f'{r:%Y%m%d}']
            assert gx['time'].units == f'hours since {r:%Y-%m-%d} 00:30:00' and int(gx['time'][23]) == 23 and float(gx['lev'][-1]) == 72.
    g19 = gf[f'{recs[-1]:%Y%m%d}']
    glat, glon = g19['lat'][:], g19['lon'][:]
    gj = np.rint((lat[allc] - glat[0]) / (glat[1] - glat[0])).astype(int)
    gi = np.rint((lon[allc] - glon[0]) / (glon[1] - glon[0])).astype(int)
    assert np.all(np.abs(glat[gj] - lat[allc]) <= .125 + 1e-6) and np.all(np.abs(glon[gi] - lon[allc]) <= .125 + 1e-6)
    mod['GEOS-CF'] = {}
    for sp, var, sc in (('O3', 'o3', 1e9), ('NO2', 'no2', 1e9), ('CO', 'co', 1e6)):
        assert g19[var].units == 'mol mol-1'
        # hour ending at H: record stamped H-0:30 -> H=00Z is 18T23:30, H=1..23 are 19T00:30..22:30
        a = np.stack([np.asarray(gf[f'{r:%Y%m%d}'][var][r.hour, -1], float) for r in recs], 0)
        mod['GEOS-CF'][sp] = a[:, gj, gi] * sc
    for run in RUNS:
        mod[run]['Ox'] = mod[run]['O3'] + mod[run]['NO2']

    # metrics
    res = {'mapping': mapping, 'metrics': {}, 'diurnal': {}, 'o3_afternoon': {}}
    aft = np.array([h for h in range(NH) if 4 <= h0 + h <= 7])          # 04-07 UTC = 12-15 LST
    for sp, unit in SPECIES:
        cs = cells_sp[sp]
        ix = np.array([pos[c] for c in cs])
        for reg, box in REGIONS.items():
            m = np.ones(cs.size, bool) if box is None else \
                (lon[cs] >= box[0]) & (lon[cs] <= box[1]) & (lat[cs] >= box[2]) & (lat[cs] <= box[3])
            mapping['kept_cells_region'].setdefault(reg, {})[sp] = int(m.sum())
            O = obs_c[sp][m].T                                             # (hour, cell)
            valid = np.isfinite(O)
            key = f'{reg}|{sp}'
            res['metrics'][key] = {'n_cells': int(m.sum()), 'n_cell_hours': int(valid.sum()), 'obs_mean': float(np.nanmean(O)) if valid.any() else None}
            with np.errstate(all='ignore'):
                omean = np.nanmean(O, 1)
            res['diurnal'][key] = {'obs': omean.tolist()}
            for run in RUNS:
                M = mod[run][sp][:, ix[m]]
                if not valid.any():
                    res['metrics'][key][run] = None
                    continue
                dlt = (M - O)[valid]
                mmean = np.array([np.mean(M[h, valid[h]]) if valid[h].any() else np.nan for h in range(NH)])
                ok = np.isfinite(omean) & np.isfinite(mmean)
                r_t = float(np.corrcoef(mmean[ok], omean[ok])[0, 1]) if ok.sum() > 2 else None
                r_p = float(np.corrcoef(M[valid], O[valid])[0, 1])
                res['metrics'][key][run] = {'model_mean': float(np.mean(M[valid])), 'MB': float(dlt.mean()),
                                            'NMB': float(dlt.sum() / O[valid].sum()), 'RMSE': float(np.sqrt(np.mean(dlt ** 2))),
                                            'r_t': r_t, 'r_pooled': r_p}
                res['diurnal'][key][run] = mmean.tolist()
                if sp == 'O3':
                    va = valid[aft]
                    res['o3_afternoon'].setdefault(reg, {'obs': float(np.mean(O[aft][va])) if va.any() else None})
                    res['o3_afternoon'][reg][run] = float(np.mean(M[aft][va])) if va.any() else None
            g, s = res['metrics'][key].get('GEOS-CF'), res['metrics'][key].get('S8_LBCFIX_48H')
            if g and s:
                dn = abs(s['NMB']) - abs(g['NMB'])
                res['metrics'][key]['class_NMB'] = 'closer' if dn < -0.05 else ('further' if dn > 0.05 else 'same')
                if s['r_t'] is not None and g['r_t'] is not None:
                    dr = s['r_t'] - g['r_t']
                    res['metrics'][key]['class_r_t'] = 'closer' if dr > 0.05 else ('further' if dr < -0.05 else 'same')
            for run in [r for r in RUNS if r not in ('GEOS-CF', 'S8_LBCFIX_48H')]:     # same rule, other runs
                s2 = res['metrics'][key].get(run)
                if g and s2:
                    dn = abs(s2['NMB']) - abs(g['NMB'])
                    c1 = 'closer' if dn < -0.05 else ('further' if dn > 0.05 else 'same')
                    c2 = '-'
                    if s2['r_t'] is not None and g['r_t'] is not None:
                        dr = s2['r_t'] - g['r_t']
                        c2 = 'closer' if dr > 0.05 else ('further' if dr < -0.05 else 'same')
                    res['metrics'][key][f'class_{run}'] = [c1, c2]
    # afternoon O3 bias per cell (for the map)
    cs = cells_sp['O3']
    ix = np.array([pos[c] for c in cs])
    with np.errstate(all='ignore'):
        oa = np.nanmean(obs_c['O3'][:, aft], 1)
    res['o3_aft_cells'] = {'cell': cs.tolist(), 'obs': oa.tolist(),
                           **{run: np.nanmean(np.where(np.isfinite(obs_c['O3'][:, aft]).T, mod[run]['O3'][aft][:, ix], np.nan), 0).tolist()
                              for run in RUNS}}
    json.dump(res, open(f'{A.FIG}/{TAG}_metrics.json', 'w'), indent=0)

    # tables
    L = [f"stations: {mapping['stations_total']} in file, {mapping['inside_domain']} inside the domain, "
         f"{mapping['in_relaxation_zone_dropped']} in the relaxation zone (dropped)"]
    for sp, _ in SPECIES:
        L.append(f"  {sp}: {mapping[sp + '_stations_kept']} stations kept (>= 75 % on day 2), {mapping[sp + '_cells']} cells")
    for sp, unit in SPECIES:
        L.append(f'\n== {sp} [{unit}], day 2, cell-hours')
        L.append(f"{'region':14s} {'cells':>5s} {'obs':>7s} | " + ' | '.join(f'{r[:9]:>9s} mean    MB    NMB  RMSE   r_t  r_pool' for r in RUNS) + ' | NMB / r_t vs GCF')
        for reg in REGIONS:
            k = res['metrics'][f'{reg}|{sp}']
            if not k.get('GEOS-CF'):
                L.append(f'{reg:14s} {k["n_cells"]:5d}   (no valid cell-hours)')
                continue
            row = f"{reg:14s} {k['n_cells']:5d} {k['obs_mean']:7.3g} | "
            row += ' | '.join(f"{k[r]['model_mean']:14.3g} {k[r]['MB']:+6.3g} {100 * k[r]['NMB']:+5.0f}% {k[r]['RMSE']:5.3g} "
                              f"{(k[r]['r_t'] if k[r]['r_t'] is not None else np.nan):5.2f} {k[r]['r_pooled']:6.2f}" for r in RUNS)
            row += f" | {k.get('class_NMB', '-')} / {k.get('class_r_t', '-')}"
            row += ''.join(f" | {r}: {k[f'class_{r}'][0]} / {k[f'class_{r}'][1]}" for r in RUNS if f'class_{r}' in k)
            L.append(row)
    L.append('\n== O3 day-2 afternoon (12-15 LST) mean [ppb]')
    for reg, v in res['o3_afternoon'].items():
        L.append(f"{reg:14s} obs {v['obs']:6.1f}  " + '  '.join(f"{r} {v[r]:6.1f} ({v[r] - v['obs']:+5.1f})" for r in RUNS))
    open(f'{A.FIG}/{TAG}_tables.txt', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    figures(res, lat, lon, ctrl)


def figures(res, lat, lon, ctrl):
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                         'text.color': INK, 'axes.facecolor': SURF, 'figure.facecolor': SURF})
    hh = np.arange(NH) + START.hour
    lst = (hh + 8) % 24 + np.where(hh + 8 >= 24, 24, 0)       # 8 ... 31
    fig, axs = plt.subplots(len(SPECIES), len(REGIONS), figsize=(16, 11), sharex=True)
    for i, (sp, unit) in enumerate(SPECIES):
        for j, reg in enumerate(REGIONS):
            ax = axs[i, j]
            dd = res['diurnal'][f'{reg}|{sp}']
            for run in RUNS:
                if run in dd:
                    ax.plot(lst, dd[run], color=SLOT.get(run, '#7a5cc4'), lw=2, label=run)   # runs without an assigned colour share one
            ax.plot(lst, dd['obs'], 'o-', color=INK, lw=1.2, ms=4, mec=SURF, label='CNEMC', zorder=5)
            n = res['metrics'][f'{reg}|{sp}']['n_cells']
            ax.set_title(f'{reg}: {sp} [{unit}]  ({n} cells)', fontsize=9, loc='left')
            ax.set_ylim(0, None)
            ax.grid(color=GRID, lw=.7)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            if i == len(SPECIES) - 1:
                ax.set_xticks([8, 12, 16, 20, 24, 28], ['08', '12', '16', '20', '00', '04'])
                ax.set_xlabel('LST, 19-20 Jan 2021')
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper right', ncol=4, fontsize=9, frameon=False)
    fig.suptitle('Day 2, region-mean hourly series at CNEMC cells (one value per cell and hour)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(f'{A.FIG}/{TAG}_diurnal.png', dpi=120)

    # afternoon O3 bias map on the native triangles
    g = nc.Dataset(A.GRID)
    vlon, vlat = np.degrees(g['vlon'][:]), np.degrees(g['vlat'][:])
    voc = (g['vertex_of_cell'][:] - 1).T
    c = res['o3_aft_cells']
    cs, ob = np.array(c['cell']), np.array(c['obs'])
    cmap = LinearSegmentedColormap.from_list('div', ['#184f95', '#6da7ec', '#d9d8d4', '#f0a07a', '#a33a12'])
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, run in zip(axs, (RUNS[0], 'GEOS-CF')):
        allt = mtri.Triangulation(vlon, vlat, voc)
        ax.tripcolor(allt, facecolors=np.where((ctrl >= 1) & (ctrl <= 12), 0.9, 1.0), cmap='Greys_r', vmin=0, vmax=1,
                     edgecolors='none')
        b = np.array(c[run]) - ob
        ok = np.isfinite(b)
        tri = mtri.Triangulation(vlon, vlat, voc[cs[ok]])
        pc = ax.tripcolor(tri, facecolors=b[ok], cmap=cmap, vmin=-30, vmax=30, edgecolors='none')
        for reg, box in REGIONS.items():
            if box:
                ax.plot([box[0], box[1], box[1], box[0], box[0]], [box[2], box[2], box[3], box[3], box[2]], '-', color=INK, lw=.8)
                ax.text(box[0], box[3] + .3, reg, fontsize=7, color=INK)
        ax.set_xlim(lon.min() - 1, lon.max() + 1)
        ax.set_ylim(lat.min() - 1, lat.max() + 1)
        ax.set_aspect(1.2)
        mb = np.mean(b[ok])
        ax.set_title(f'{run} − CNEMC: O$_3$, day-2 12–15 LST [ppb]\n{ok.sum()} cells, mean {mb:+.1f} ppb; light grey: relaxation zone', fontsize=9, loc='left')
    fig.colorbar(pc, ax=axs, shrink=.8, label='O$_3$ bias [ppb]', extend='both')
    fig.savefig(f'{A.FIG}/{TAG}_o3_aft_bias_map.png', dpi=120, bbox_inches='tight')


if __name__ == '__main__':
    if len(sys.argv) > 2:
        RUNS, TAG = sys.argv[1].split(','), sys.argv[2]
    if len(sys.argv) > 4:
        START, NH = _dt.datetime.strptime(sys.argv[3], '%Y-%m-%dT%H'), int(sys.argv[4])
    main()
