#!/usr/bin/env python3
"""Phase C of overnight_week_s8.md: one-week S8 runs against CNEMC, 18-24 Jan 2021 (17 Jan = spin-up, excluded).
Usage: week_analysis.py <out prefix> [--with5km]
Runs (50 km, scratch or the /work copy, whichever exists): BASE (reac NO 1, NO2 1; no aerosol), DEPNOX (Wesely NO 0, NO2 0.1),
DEPNOX_M2AER (Wesely + MERRA-2 in Cloud-J), M2AER (original deposition + MERRA-2; added so that additivity can be tested);
with --with5km also S8_5KM_WEEK_DEPNOX_M2AER.
Station base set: CNEMC stations inside both grids and outside both relaxation zones (as the 19 Jan analyses), each sampled
at its containing cell; QC flag 0; UTC stamps, instantaneous model output at the lowest level.
Methods (both, as in S8_5KM_DEPNOX_48H/scripts/stage2_analysis.py):
  station-median  per day: stations with >= 20 of 24 valid hours (Ox: both species); week: >= 140 of 168. Hourly median over
                  the stations of a region; NMB = sum(med_M - med_O) / sum(med_O); R = correlation of the hourly medians.
  cell-hour       per day: >= 75 % valid hours; week: >= 75 % of 168. Stations averaged per cell and hour on the run's grid;
                  NMB = sum(M - O) / sum(O) over cell-hours.
Sections: 1 week NMB (both methods); 2 day-by-day NMB (station median); 3 diurnal figure (station median, mean over the 7
days by UTC hour); 4 deposition effect, aerosol effect and additivity at 50 km; 5 5 km against 50 km (DEPNOX_M2AER);
6 HNO3 and PAN, BASE -> DEPNOX at 50 km; pre-registered checks Hc, Hd, He.
Spin-up note: 19 Jan is day 3 of these runs (two days after the start) but day 2 of the 48 h runs (one day), so part of
any difference from the 48 h results comes from the spin-up length."""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_SCRATCH = _os.environ.get("CINEI_SCRATCH", "/path/to/cinei_scratch")
import glob, json, os, sys
import numpy as np, netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import common as C
import stage3_cnemc as S3

S8 = CINEI_WORK + '/s8_icon'
OUT = sys.argv[1]
WITH5 = '--with5km' in sys.argv
DAYS = [20210118 + i for i in range(7)]
NH = 24 * len(DAYS)
RUNS = {'BASE': ('50', 'S8_50KM_WEEK_BASE'), 'DEPNOX': ('50', 'S8_50KM_WEEK_DEPNOX'), 'M2AER': ('50', 'S8_50KM_WEEK_M2AER'),
        'DEPNOX_M2AER': ('50', 'S8_50KM_WEEK_DEPNOX_M2AER'), '5km DEPNOX_M2AER': ('5', 'S8_5KM_WEEK_DEPNOX_M2AER')}
COLOUR = {'BASE': '#2a78d6', 'DEPNOX': '#eb6834', 'M2AER': '#9a9a9a', 'DEPNOX_M2AER': '#008300', '5km DEPNOX_M2AER': '#7d4fd0'}
REGIONS = {'all': None, 'NCP': (113., 120., 34., 41.), 'YRD': (118., 123., 29., 33.), 'PRD': (112., 115.5, 21.5, 24.),
           'Sichuan': (102.5, 107.5, 28.5, 32.5), 'all-Sich': 'excl'}
SPEC = ('O3', 'NO2', 'Ox', 'CO')
FIELDS = {'O3': 'O3_full', 'NO2': 'NO2_full', 'NO': 'NO_full', 'CO': 'CO_full', 'HNO3': 'HNO3_full', 'PAN': 'PAN_full', 'OH': 'OH_full'}
L = []


def P(s=''):
    L.append(s); print(s, flush=True)


def inbox(lon, lat, box):
    if box is None:
        return np.ones(lon.size, bool)
    if box == 'excl':
        return ~inbox(lon, lat, REGIONS['Sichuan'])
    return (lon >= box[0]) & (lon <= box[1]) & (lat >= box[2]) & (lat <= box[3])


def rundir(exp):
    for d in (f'{S8}/output/{exp}', CINEI_SCRATCH + f'/s8_icon/{exp}'):
        if glob.glob(f'{d}/{exp}_*20210124T*.nc'):
            return d
    return None


def load(kind, d, exp, cells, masks):
    """station sampling: field -> (168, ncells_sel) ppb; area means: field -> {mask name: (168,)} ppb"""
    st = {k: np.full((NH, cells.size), np.nan, np.float32) for k in FIELDS}
    am = {k: {m: np.full(NH, np.nan) for m in masks} for k in FIELDS}
    for n, day in enumerate(DAYS):
        if kind == '50':
            x = nc.Dataset(f'{d}/{exp}_{day}T000000Z.nc')
            tt = np.asarray(x['time'][:], float)
            assert tt.size == 24 and abs(tt[0] - day) < 1e-6 and abs(tt[-1] - (day + 23 / 24)) < 1e-4, (exp, day, tt[:2])
            for k, v in FIELDS.items():
                a = np.asarray(x[v][:, -1, :], float) * 1e9
                st[k][24 * n:24 * n + 24] = a[:, cells]
                for m, (msk, w) in masks.items():
                    am[k][m][24 * n:24 * n + 24] = (a[:, msk] * w[msk]).sum(1) / w[msk].sum()
        else:
            for f in sorted(glob.glob(f'{d}/{exp}_sfc_{day}T*.nc')):
                x = nc.Dataset(f)
                for i, t in enumerate(np.asarray(x['time'][:], float)):
                    h = int(round((t - day) * 24))
                    if h >= 24:
                        continue
                    for k, v in FIELDS.items():
                        a = np.asarray(x[v][i], float).ravel() * 1e9
                        st[k][24 * n + h] = a[cells]
                        for m, (msk, w) in masks.items():
                            am[k][m][24 * n + h] = (a[msk] * w[msk]).sum() / w[msk].sum()
    assert all(np.isfinite(v).all() for v in st.values()), exp
    st['Ox'] = st['O3'] + st['NO2']
    for m in masks:
        am.setdefault('Ox', {})[m] = am['O3'][m] + am['NO2'][m]
    return st, am


def med_stats(M, O):
    """M, O: (hours, stations). NMB and R of the hourly station medians."""
    with np.errstate(all='ignore'):
        om = np.nanmedian(O, 1)
    mm = np.median(M, 1)
    ok = np.isfinite(om)                       # hours without any valid observation (network gaps) are left out
    return dict(NMB=float((mm[ok] - om[ok]).sum() / om[ok].sum()), R=float(np.corrcoef(mm[ok], om[ok])[0, 1]), n=int(O.shape[1]), obs=float(om[ok].mean()),
                mod=float(mm[ok].mean()), hours=int(ok.sum()))


def main():
    res = {'week': {}, 'daily': {}, 'effects': {}, 'hno3pan': {}, 'checks': {}}
    runs = {r: (k, rundir(e), e) for r, (k, e) in RUNS.items() if (k == '50' or WITH5) and rundir(e)}
    P(f'Week analysis, 18-24 Jan 2021 (17 Jan spin-up excluded). Runs found: ' + '; '.join(f'{r} = {e} ({d})' for r, (k, d, e) in runs.items()))
    P('Spin-up note: 19 Jan is day 3 of these runs but day 2 of the 48 h runs; part of any difference from the 48 h results comes from that.')
    # ---- stations, observations
    o = nc.Dataset(C.OBS)
    assert 'UTC' in o['time'].long_name and 'hours since 2020-12-31 16:00:00' in o['time'].units
    t0 = int(np.where(np.asarray(o['time'][:]).astype(int) == 17 * 24 + 8)[0][0])          # 2021-01-18 00 UTC
    tw = slice(t0, t0 + NH)
    slon, slat = np.ma.filled(o['lon'][:], np.nan).astype(float), np.ma.filled(o['lat'][:], np.nan).astype(float)
    cell, base = {}, np.isfinite(slon) & np.isfinite(slat)
    for kind in ('50', '5'):
        c = nc.Dataset(C.CELLS[kind])
        cell[kind], r = np.ma.filled(c['cell'][:], -1), np.ma.filled(c['refin_c_ctrl'][:], -1)
        base &= (cell[kind] >= 0) & ((r == 0) | (r > C.RELAX))
    sidx = np.where(base)[0]
    obs = {}
    for sp, var, f in (('O3', 'o3', 1.), ('NO2', 'no2', 1.), ('CO', 'co', 1000.)):
        x = np.ma.filled(o[var][sidx, tw], np.nan).astype(float) * f
        obs[sp] = np.where(np.asarray(o[f'qc_{var}'][sidx, tw]) == 0, x, np.nan).T               # (168, stations)
    obs['Ox'] = obs['O3'] + obs['NO2']
    lon, lat = slon[sidx], slat[sidx]
    P(f'station base set: {sidx.size}; valid obs fraction 18-24 Jan: ' + ', '.join(f'{sp} {np.isfinite(obs[sp]).mean():.2f}' for sp in SPEC))
    grid = {k: C.grid(k) for k in ('50', '5')}
    masks = {}
    for kind in ('50', '5'):
        glon, glat, area, rc = grid[kind]
        masks[kind] = {'interior': ((rc == 0) | (rc > C.RELAX), np.ones(rc.size)), 'China land': (C.china_land(kind)[0], area)}
    M, A = {}, {}
    for r, (kind, d, e) in runs.items():
        M[r], A[r] = load(kind, d, e, cell[kind][sidx], masks[kind])
        P(f'loaded {r}')
    rl = list(runs)

    def stats(sp, hsel, reg, method):
        O = obs[sp][hsel]
        nv = np.isfinite(O).sum(0)
        box = REGIONS[reg]
        if method == 'median':
            keep = (nv >= round(20 / 24 * O.shape[0])) & inbox(lon, lat, box)
            if keep.sum() < 3:
                return {r: None for r in rl}
            return {r: med_stats(M[r][sp][hsel][:, keep], O[:, keep]) for r in rl}
        keep = nv >= 0.75 * O.shape[0]
        out = {}
        for r in rl:
            kind = runs[r][0]
            cs = cell[kind][sidx][keep]
            u, inv = np.unique(cs, return_inverse=True)
            m = inbox(grid[kind][0][u], grid[kind][1][u], box)
            if m.sum() < 2:
                out[r] = None; continue
            Oc = np.full((O.shape[0], u.size), np.nan)
            cnt = np.zeros((O.shape[0], u.size)); sm = np.zeros((O.shape[0], u.size))
            ok = np.isfinite(O[:, keep])
            np.add.at(sm, (np.repeat(np.arange(O.shape[0]), ok.sum(1)), inv[np.where(ok)[1]]), O[:, keep][ok])
            np.add.at(cnt, (np.repeat(np.arange(O.shape[0]), ok.sum(1)), inv[np.where(ok)[1]]), 1.)
            Oc[cnt > 0] = sm[cnt > 0] / cnt[cnt > 0]
            first = np.zeros(u.size, int); first[inv] = np.arange(cs.size)        # one station of each cell: its model value is the cell value
            Mc = M[r][sp][hsel][:, keep][:, first]
            k = S3.metrics(Mc[:, m], Oc[:, m])
            out[r] = dict(NMB=k['NMB'], R=k['r_t'], n=int(m.sum()), obs=k['obs'], mod=k['mod'])
        return out

    allh = np.arange(NH)
    # ---- 1 week NMB
    for method, title in (('median', 'station-median method'), ('cellhour', 'cell-hour method')):
        P(); P(f'1. NMB % / R, 18-24 Jan as a whole, {title}')
        P(f'{"sp":4s} {"region":8s} | {"n":>5s} | ' + ' | '.join(f'{r:>17s}' for r in rl))
        for sp in SPEC:
            for reg in REGIONS:
                s = stats(sp, allh, reg, method)
                res['week'][f'{method}|{sp}|{reg}'] = s
                n0 = next((v['n'] for v in s.values() if v), 0)
                P(f'{sp:4s} {reg:8s} | {n0:5d} | ' + ' | '.join(f'{100 * s[r]["NMB"]:+9.1f} {s[r]["R"]:6.2f}' if s[r] else f'{"n/a":>17s}' for r in rl))
    # ---- 2 day by day
    P(); P('2. Day-by-day NMB % (station-median method; per day: stations with >= 20 of 24 valid hours)')
    for sp in SPEC:
        for reg in REGIONS:
            P(f'{sp} {reg}: ' + ' '.join(f'{str(d)[4:]:>8s}' for d in DAYS) + '     week')
            day = [stats(sp, np.arange(24 * n, 24 * n + 24), reg, 'median') for n in range(len(DAYS))]
            for r in rl:
                v = [100 * s[r]['NMB'] if s[r] else np.nan for s in day]
                res['daily'][f'{sp}|{reg}|{r}'] = v
                wk = res['week'][f'median|{sp}|{reg}'][r]
                P(f'   {r:17s} ' + ' '.join(f'{x:+8.1f}' for x in v) + (f' {100 * wk["NMB"]:+8.1f}' if wk else ''))
    for sp in ('O3', 'NO2'):
        for reg in ('NCP',):
            day = [stats(sp, np.arange(24 * n, 24 * n + 24), reg, 'cellhour') for n in range(len(DAYS))]
            for r in rl:
                res['daily'][f'cellhour|{sp}|{reg}|{r}'] = [100 * s[r]['NMB'] if s[r] else np.nan for s in day]
            P(f'{sp} {reg}, cell-hour method: ' + '; '.join(f'{r} ' + ' '.join(f'{x:+.1f}' for x in res['daily'][f'cellhour|{sp}|{reg}|{r}']) for r in rl))
    # ---- 3 diurnal figure
    fonts = sorted(glob.glob(os.path.expanduser('~/.fonts/LiberationSans-*.ttf')))
    for f in fonts:
        font_manager.fontManager.addfont(f)
    if fonts:
        matplotlib.rcParams['font.family'] = 'Liberation Sans'
    regs = ['all-Sich', 'NCP', 'YRD', 'PRD', 'Sichuan']
    fig, axs = plt.subplots(3, 5, figsize=(17, 9.2), sharex=True)
    for i, sp in enumerate(('O3', 'NO2', 'CO')):
        O = obs[sp]
        keepw = np.isfinite(O).sum(0) >= 140
        for j, reg in enumerate(regs):
            ax = axs[i, j]
            k = keepw & inbox(lon, lat, REGIONS[reg])
            with np.errstate(all='ignore'):                    # one hour (20 Jan 10 UTC) has no observation at all
                om = np.nanmedian(O[:, k], 1).reshape(7, 24)
                q = np.nanmean(np.nanpercentile(O[:, k], [25, 75], axis=1).reshape(2, 7, 24), 1)
            ax.fill_between(range(24), q[0], q[1], color='#c8c8c8', lw=0, zorder=1)
            ax.plot(range(24), np.nanmean(om, 0), color='#3a3a3a', lw=2.2, zorder=5, label='CNEMC median')
            for r in rl:
                ax.plot(range(24), np.median(M[r][sp][:, k], 1).reshape(7, 24).mean(0), color=COLOUR[r], lw=1.9, zorder=4, label=r)
            ax.set_xlim(0, 23); ax.set_xticks([0, 6, 12, 18]); ax.grid(color='#e6e6e6', lw=0.6)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=9, colors='#555555')
            if i == 0:
                ax.set_title(f'{ {"all-Sich": "All excl. Sichuan"}.get(reg, reg)} (n = {int(k.sum())})', fontsize=11, weight='bold', loc='left', color='#222222')
            if j == 0:
                ax.set_ylabel(f'{sp} [ppb]', fontsize=10.5, color='#222222')
            if i == 2:
                ax.set_xlabel('hour (UTC)', fontsize=10, color='#222222')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(l), frameon=False, fontsize=10)
    fig.suptitle('S8 one-week runs against CNEMC: station-median diurnal cycle, mean over 18-24 Jan 2021 (grey: 25-75 % of the observations)',
                 x=0.01, ha='left', fontsize=13, weight='bold', color='#222222')
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(f'{OUT}_diurnal.png', dpi=150, facecolor='white'); plt.close(fig)
    P(); P(f'3. diurnal figure: {OUT}_diurnal.png')
    # ---- 4 effects and additivity (50 km)
    wk = lambda sp, reg, r, method='median': 100 * res['week'][f'{method}|{sp}|{reg}'][r]['NMB']
    if all(r in runs for r in ('BASE', 'DEPNOX', 'DEPNOX_M2AER')):
        P(); P('4. 50 km: deposition effect (DEPNOX - BASE), aerosol effect (DEPNOX_M2AER - DEPNOX), week NMB points; lowest-level means in ppb')
        have4 = 'M2AER' in runs
        for method in ('median', 'cellhour'):
            P(f'   {method}: {"sp":4s} {"region":8s} | {"BASE":>7s} {"dep":>7s} {"aer|dep":>8s}' + (f' {"aer":>7s} | {"combined":>8s} {"sum":>7s} {"diff":>6s}' if have4 else ''))
            for sp in ('O3', 'NO2', 'Ox'):
                for reg in REGIONS:
                    b, dep, aerd = wk(sp, reg, 'BASE', method), wk(sp, reg, 'DEPNOX', method) - wk(sp, reg, 'BASE', method), wk(sp, reg, 'DEPNOX_M2AER', method) - wk(sp, reg, 'DEPNOX', method)
                    e = dict(base=b, dep=dep, aer_on_dep=aerd)
                    row = f'   {method}: {sp:4s} {reg:8s} | {b:+7.1f} {dep:+7.1f} {aerd:+8.1f}'
                    if have4:
                        aer = wk(sp, reg, 'M2AER', method) - b
                        comb = wk(sp, reg, 'DEPNOX_M2AER', method) - b
                        e.update(aer=aer, combined=comb, sum=dep + aer, diff=comb - dep - aer)
                        row += f' {aer:+7.1f} | {comb:+8.1f} {dep + aer:+7.1f} {comb - dep - aer:+6.1f}'
                    res['effects'][f'{method}|{sp}|{reg}'] = e
                    P(row)
        if not have4:
            P('   (no run with the original deposition and MERRA-2: the sum of single effects cannot be formed)')
        for m in ('China land', 'interior'):
            for per, hs in (('day 02-08 UTC', np.concatenate([24 * n + np.arange(2, 9) for n in range(7)])), ('night 14-20 UTC', np.concatenate([24 * n + np.arange(14, 21) for n in range(7)])), ('all hours', allh)):
                row = f'   {m:10s} {per:15s}:'
                for sp in ('NO', 'NO2', 'O3', 'Ox', 'OH'):
                    b, dp, da = A['BASE'][sp][m][hs].mean() if sp != 'Ox' else A['BASE']['Ox'][m][hs].mean(), A['DEPNOX'][sp][m][hs].mean(), A['DEPNOX_M2AER'][sp][m][hs].mean()
                    res['effects'][f'means|{m}|{per}|{sp}'] = (float(b), float(dp), float(da))
                    row += f' {sp} {b:.3g} dep {100 * (dp / b - 1):+.1f} % aer {100 * (da / dp - 1):+.1f} % |'
                P(row.rstrip('|'))
        # ---- 6 HNO3, PAN
        P(); P('6. HNO3 and PAN at 50 km, BASE -> DEPNOX, lowest-level mean [ppb] (% change)')
        for m in ('China land', 'interior'):
            for sp in ('HNO3', 'PAN'):
                dd = [(A['BASE'][sp][m][24 * n:24 * n + 24].mean(), A['DEPNOX'][sp][m][24 * n:24 * n + 24].mean()) for n in range(7)]
                b, d = A['BASE'][sp][m].mean(), A['DEPNOX'][sp][m].mean()
                res['hno3pan'][f'{m}|{sp}'] = dict(daily=[(float(x), float(y)) for x, y in dd], week=(float(b), float(d)))
                P(f'   {m:10s} {sp:4s}: week {b:.3g} -> {d:.3g} ({100 * (d / b - 1):+.1f} %); per day ' + ' '.join(f'{100 * (y / x - 1):+.1f}' for x, y in dd))
    # ---- 5 5 km vs 50 km
    k5 = '5km DEPNOX_M2AER'
    if k5 in runs and 'DEPNOX_M2AER' in runs:
        P(); P('5. 5 km against 50 km, both DEPNOX + MERRA-2: week NMB % (station median | cell-hour)')
        for sp in SPEC:
            for reg in REGIONS:
                P(f'   {sp:4s} {reg:8s} | 50 km {wk(sp, reg, "DEPNOX_M2AER"):+7.1f} | {wk(sp, reg, "DEPNOX_M2AER", "cellhour"):+7.1f}   5 km {wk(sp, reg, k5):+7.1f} | {wk(sp, reg, k5, "cellhour"):+7.1f}')
        for m in ('China land', 'interior'):
            P(f'   {m} week means [ppb], 50 km / 5 km: ' + '; '.join(f'{sp} {A["DEPNOX_M2AER"][sp][m].mean():.3g} / {A[k5][sp][m].mean():.3g}' for sp in ('O3', 'NO2', 'NO', 'CO', 'HNO3', 'PAN')))
    # ---- checks
    P(); P('Pre-registered checks')
    if k5 in runs:
        o3, no2 = res['daily'][f'O3|NCP|{k5}'][1], res['daily'][f'NO2|NCP|{k5}'][1]
        hc = 'supported' if abs(o3 - (-15)) <= 5 and abs(no2 - 18) <= 5 else 'not supported'
        P(f'Hc (19 Jan, 5 km DEPNOX + MERRA-2, NCP, station median): O3 NMB {o3:+.1f} % (predicted about -15), NO2 NMB {no2:+.1f} % (predicted about +18); within 5 points each -> {hc}.')
        P('   Caveat: 19 Jan has two days of spin-up here against one in the 48 h runs that gave the prediction, so part of the difference is spin-up length, not non-additivity.')
        d = res['daily'][f'NO2|NCP|{k5}']
        npos = int(sum(x > 0 for x in d))
        hd = 'supported' if npos >= 5 else 'not supported'
        P(f'Hd (5 km, NCP NO2 NMB positive on >= 5 of 7 days, station median): ' + ' '.join(f'{x:+.1f}' for x in d) + f' -> positive on {npos} days -> {hd}. '
          f'(cell-hour: ' + ' '.join(f'{x:+.1f}' for x in res['daily'][f'cellhour|NO2|NCP|{k5}']) + ')')
        res['checks'].update(Hc=dict(verdict=hc, o3=o3, no2=no2), Hd=dict(verdict=hd, days_positive=npos, daily=d))
    else:
        P('Hc, Hd: need the 5 km run (not in this call).')
    if 'BASE' in runs and 'DEPNOX' in runs:
        rows, good = [], True
        for reg in ('NCP', 'YRD', 'PRD', 'all-Sich'):
            for method in ('median', 'cellhour'):
                b, d = wk('NO2', reg, 'BASE', method), wk('NO2', reg, 'DEPNOX', method)
                good &= abs(d) < abs(b)
                rows.append(f'{reg} {method} {b:+.1f} -> {d:+.1f}')
        he = 'supported' if good else 'not supported'
        P(f'He (50 km, DEPNOX reduces |NMB| of NO2 over 18-24 Jan in NCP, YRD, PRD, all excl. Sichuan, both methods): ' + '; '.join(rows) + f' -> {he}')
        res['checks']['He'] = dict(verdict=he, rows=rows)
    open(f'{OUT}_tables.txt', 'w').write('\n'.join(L) + '\n')
    json.dump(res, open(f'{OUT}_metrics.json', 'w'), indent=0, default=lambda x: None)


if __name__ == '__main__':
    main()
