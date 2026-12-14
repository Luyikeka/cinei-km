#!/usr/bin/env python3
"""Part 2 analysis.

  analyse_part2.py task1 RUN_S8 RUN_NOBZJ     S8 vs S8_nobzj: hourly box means, day-2 afternoon, O3 maps
  analyse_part2.py task2 RUN_S8 RUN_J         pick columns, write JVAL inputs, compare with Cloud-J
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_SCRATCH = _os.environ.get("CINEI_SCRATCH", "/path/to/cinei_scratch")
import glob, json, os, subprocess, sys, datetime as dt
import numpy as np
import netCDF4 as nc

GRID = CINEI_WORK + '/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01/china_lam_cinei_r03b05_DOM01.nc'
FIG = CINEI_WORK + '/s8_icon/figures'
JC = CINEI_WORK + '/s8_icon/jcheck'
O3CLIM = ('/pool/data/ICON/grids/public/mpim/independent/ozone_cmip6_forcing/UReading-CCMI-1-0/atmos/mon/vmro3/gn/'
          'v20160711/vmro3_input4MIPs_ozone_CMIP_UReading-CCMI-1-0_gn_200001-201412.nc')
M_AIR, NA, G, DU = 28.9644e-3, 6.02214076e23, 9.80665, 2.6867e16
BOXES = {'east China': (110., 122., 25., 40.), 'NCP': (113., 120., 34., 41.)}
SPEC = [('OH', None, 'OH [10$^6$ cm$^{-3}$]'), ('HO2', 1e12, 'HO$_2$ [ppt]'), ('O3', 1e9, 'O$_3$ [ppb]'),
        ('NO', 1e9, 'NO [ppb]'), ('NO2', 1e9, 'NO$_2$ [ppb]'), ('HCHO', 1e9, 'HCHO [ppb]'),
        ('PAN', 1e9, 'PAN [ppb]'), ('HNO3', 1e9, 'HNO$_3$ [ppb]')]


def grid():
    g = nc.Dataset(GRID)
    return np.degrees(g['clat'][:]), np.degrees(g['clon'][:]), g['refin_c_ctrl'][:]


def files(run):
    return sorted(glob.glob(CINEI_SCRATCH + f'/s8_icon/{run}/{run}_2021*.nc'))


def stack(run, var, lev=-1):
    out = []
    for f in files(run):
        d = nc.Dataset(f)
        a = d[var]
        out.append(np.asarray(a[:, lev] if (lev is not None and a.ndim == 3) else a[:], np.float64))
        d.close()
    a = np.concatenate(out, 0)
    return a


def times(run):
    t = []
    for f in files(run):
        d = nc.Dataset(f)
        for x in d['time'][:]:
            day = int(x)
            t.append(dt.datetime.strptime(str(day), '%Y%m%d') + dt.timedelta(seconds=round((x - day) * 86400)))
        d.close()
    return t


def surf(run, sp, scale, cair):
    a = stack(run, f'{sp}_full')
    return a * cair / 1e6 if scale is None else a * scale


def task1(r8, rn, tag='t1', label='S8_nobzj', key='nobzj'):
    # tag/label/key: the same comparison for later runs (step 4: tag t4, label S8_O3TOP80)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lat, lon, ctrl = grid()
    t = times(r8)
    assert t == times(rn), 'time axes differ'
    hrs = np.array([(x - t[0]).total_seconds() / 3600 for x in t])
    lst = hrs + 8
    cair = {r: stack(r, 'rho') / M_AIR * NA * 1e-6 for r in (r8, rn)}
    inner = (ctrl <= 0) | (ctrl > 4)
    res = {'lst_h': lst.tolist()}
    aft = (lst >= 36) & (lst <= 39)                  # day 2, 12-15 LST
    aft1 = (lst >= 12) & (lst <= 15)                 # day 1, 12-15 LST
    table = []
    fig, axs = plt.subplots(len(BOXES), len(SPEC), figsize=(22, 6.5), sharex=True)
    for bi, (bname, (x0, x1, y0, y1)) in enumerate(BOXES.items()):
        m = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1) & inner
        res[bname] = {'n_cells': int(m.sum())}
        for si, (sp, sc, lab) in enumerate(SPEC):
            s8 = np.nanmean(surf(r8, sp, sc, cair[r8])[:, m], 1)
            sn = np.nanmean(surf(rn, sp, sc, cair[rn])[:, m], 1)
            res[bname][sp] = {'S8': s8.tolist(), key: sn.tolist()}
            a8, an = s8[aft].mean(), sn[aft].mean()
            table.append(dict(box=bname, species=sp, S8_day1_aft=s8[aft1].mean(), S8_day2_aft=a8,
                              nobzj_day1_aft=sn[aft1].mean(), nobzj_day2_aft=an, rel_change=an / a8 - 1))
            ax = axs[bi, si]
            ax.plot(lst, s8, 'k-', lw=1.5, label='S8')
            ax.plot(lst, sn, '-', color='tab:orange', lw=1.5, label=label)
            ax.axvspan(36, 39, color='0.9')
            ax.set_title(f'{bname}: {lab}', fontsize=9)
            ax.grid(alpha=.3)
            if bi == len(BOXES) - 1:
                ax.set_xlabel('hours since 18 Jan 00 LST')
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f'S8 vs {label}, lowest level, box means; grey: day-2 12-15 LST')
    fig.tight_layout()
    fig.savefig(f'{FIG}/p2_{tag}_cycles.png', dpi=110)
    json.dump(res, open(f'{FIG}/p2_{tag}_cycles.json', 'w'))
    print(f"{'box':10s} {'sp':5s} {'S8 d1':>9s} {'S8 d2':>9s} {key[:5] + ' d1':>9s} {key[:5] + ' d2':>9s} {'d2 change':>9s}")
    for r in table:
        print(f"{r['box']:10s} {r['species']:5s} {r['S8_day1_aft']:9.3g} {r['S8_day2_aft']:9.3g} "
              f"{r['nobzj_day1_aft']:9.3g} {r['nobzj_day2_aft']:9.3g} {100 * r['rel_change']:+8.1f}%")
    json.dump(table, open(f'{FIG}/p2_{tag}_afternoon.json', 'w'), indent=0)
    # day-2 noon O3 maps
    i = int(np.argmin(np.abs(hrs - 28)))
    o8 = stack(r8, 'O3_full')[i] * 1e9
    on = stack(rn, 'O3_full')[i] * 1e9
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for k, (a, title, cm, lim) in enumerate(((o8, 'S8', 'viridis', (0, 100)), (on, label, 'viridis', (0, 100)),
                                             (on - o8, f'{label} $-$ S8', 'RdBu_r', (-25, 25)))):
        s = ax[k].scatter(lon[inner], lat[inner], c=a[inner], s=6, cmap=cm, vmin=lim[0], vmax=lim[1], marker='h', linewidths=0)
        plt.colorbar(s, ax=ax[k], shrink=.85, label='ppb')
        ax[k].set_title(f'O$_3$ {title}, {t[i]:%Y-%m-%d %H} UTC (12 LST), lowest level')
        for (x0, x1, y0, y1) in BOXES.values():
            ax[k].plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], 'k-', lw=.7)
    fig.tight_layout()
    fig.savefig(f'{FIG}/p2_{tag}_o3_noon_day2.png', dpi=110)


# ---------------------------------------------------------------------------------------------
def o3_clim_column_above(lat0, lon0, p_top_pa):
    """CMIP6 UReading-CCMI January 2010-2014 mean: O3 column [DU] above p_top and total."""
    d = nc.Dataset(O3CLIM)
    la, lo, pl = d['lat'][:], d['lon'][:], d['plev'][:] * 100.
    j, i = int(np.argmin(np.abs(la - lat0))), int(np.argmin(np.abs(lo - (lon0 % 360))))
    tt = [k for k in range(d.dimensions['time'].size) if k % 12 == 0 and k >= 120]   # Januaries 2010-2014
    v = np.mean([d['vmro3'][k, :, j, i] for k in tt], 0)
    order = np.argsort(pl)                     # top -> bottom
    pl, v = pl[order], v[order]
    pe = np.concatenate([[0.], 0.5 * (pl[1:] + pl[:-1]), [pl[-1]]])
    col = v * np.diff(pe) / G / M_AIR * NA / 1e4 / DU          # DU per layer
    above = col[pe[1:] <= p_top_pa].sum()
    # partial layer
    k = np.where((pe[:-1] < p_top_pa) & (pe[1:] > p_top_pa))[0]
    if k.size:
        k = k[0]
        above += col[k] * (p_top_pa - pe[k]) / (pe[k + 1] - pe[k])
    return float(above), float(col.sum()), float(la[j]), float(lo[i])


def rh_from(q, t, p):
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    e = q * p / (0.622 + 0.378 * q)
    return np.clip(100 * e / es, 0, 100)


def task2(r8, rj, tag='t2', ncp_cell=None):
    # tag t4: rj is a patch-07 run, so Cloud-J's column is case B (model O3 + climatology above the top);
    # case C also replaces the model O3 above the chem-init top (78.5 hPa, copied 85 hPa values) by climatology.
    lat, lon, ctrl = grid()
    t = times(rj)
    hrs = np.array([(x - t[0]).total_seconds() / 3600 for x in t])
    i = int(np.argmin(np.abs(hrs - 28)))       # day 2, 04 UTC = 12 LST in east China
    d = [nc.Dataset(f) for f in files(rj)]
    # time index i in the concatenated axis -> file/record
    nrec = [x.dimensions['time'].size for x in d]
    fi = int(np.searchsorted(np.cumsum(nrec), i, side='right'))
    ri = i - int(np.sum(nrec[:fi]))
    D = d[fi]
    cair8 = stack(r8, 'rho')[i] / M_AIR * NA * 1e-6
    oh8 = stack(r8, 'OH_full')[i] * cair8
    inner = (ctrl <= 0) | (ctrl > 4)
    se = inner & (lat < 22) & (lon > 125)
    c_se = int(np.where(se)[0][np.argmax(oh8[se])])
    ncp = inner & (lon >= 113) & (lon <= 120) & (lat >= 34) & (lat <= 41)
    # NCP column: the cell nearest the NCP box centre with low cloud
    clc = np.asarray(D['clc'][ri], float)
    cand = np.where(ncp)[0]
    c_ncp = int(cand[np.argmin(np.hypot(lat[cand] - 37.5, lon[cand] - 116.5) + 10 * clc[:, cand].max(0))])
    if ncp_cell is not None:                   # fixed cell, to compare runs whose clouds differ
        c_ncp = int(ncp_cell)
    z_ifc = np.asarray(d[0]['z_ifc'][:], float)
    zf = 0.5 * (z_ifc[:-1] + z_ifc[1:])
    out = {}
    for name, c in (('SE marine edge', c_se), ('NCP', c_ncp)):
        p = np.asarray(D['pres'][ri, :, c], float)
        T = np.asarray(D['temp'][ri, :, c], float)
        q = np.asarray(D['qv'][ri, :, c], float)
        cl = np.asarray(D['clc'][ri, :, c], float) / (100. if np.nanmax(D['clc'][ri, :, c]) > 1.5 else 1.)
        qc = np.asarray(D['qc'][ri, :, c], float)
        rho = np.asarray(D['rho'][ri, :, c], float)
        dz = z_ifc[:-1, c] - z_ifc[1:, c]
        clp = qc * rho * dz * 1e3                          # g m-2 per layer (grid mean)
        o3 = np.asarray(D['O3_full'][ri, :, c], float)
        jo1d = np.asarray(D['photo4'][ri, :, c], float)
        jno2 = np.asarray(D['photo9'][ri, :, c], float)
        o3col = np.asarray(D['art_full_chemistry_o3_col'][ri, :, c], float)
        cosz = float(D['cosmu0'][ri, c])
        alb = float(D['albdif'][ri, c]) / 100.             # albdif is in % (Cloud-J REFLB gets the fraction)
        nl = p.size
        # O3 layer columns on ICON levels (as Cloud-J: vmr * air column)
        pe = np.concatenate([[max(p[0] - (p[1] - p[0]) / 2, 1.)], 0.5 * (p[1:] + p[:-1]), [p[-1] + (p[-1] - p[-2]) / 2]])
        lay = o3 * np.diff(pe) / G / M_AIR * NA / 1e4      # molec cm-2
        ptop = pe[0]
        above_clim, total_clim, la_c, lo_c = o3_clim_column_above(lat[c], lon[c], ptop)
        icon_col = lay.sum() / DU
        cj_top = lay[0] / DU                                # Cloud-J's extra top layer = top model layer amount
        res = {'cell': c, 'lat': float(lat[c]), 'lon': float(lon[c]), 'time': str(t[i]), 'cossza': cosz,
               'sza_deg': float(np.degrees(np.arccos(min(cosz, 1)))), 'albedo': alb,
               'icon_top_pa': float(ptop), 'O3_col_icon_levels_DU': float(icon_col),
               'O3_col_cloudj_DU': float(icon_col + cj_top),
               'art_o3_col_output_surface_DU': float(o3col[-1]),
               'O3_clim_above_icon_top_DU': above_clim, 'O3_clim_total_DU': total_clim,
               'clim_gridpoint': [la_c, lo_c], 'max_clc': float(cl.max()), 'clp_total_g_m2': float(clp.sum())}
        P_CI = 7851.231                                    # chem-init top interface [Pa] (hyai[0])
        keep = pe[:-1] >= P_CI                              # layers entirely below the chem-init top
        above_ci = o3_clim_column_above(lat[c], lon[c], pe[:-1][keep][0])[0]
        res['O3_clim_above_cheminit_top_DU'] = above_ci
        res['O3_model_between_top_and_cheminit_top_DU'] = float(lay[~keep].sum() / DU)
        cases = (('A_icon_column', cj_top * DU, lay), ('B_realistic_column', above_clim * DU, lay),
                 ('C_clim_above_cheminit_top', above_ci * DU, np.where(keep, lay, 0.)))
        for case, extra, lay_c in cases:
            v3 = np.concatenate([[extra], extra + np.cumsum(lay_c)])
            rh = rh_from(q, T, p)
            inp = f'{JC}/col_{tag}_{name.split()[0]}_{case}.in'
            with open(inp, 'w') as fh:
                fh.write(f'{nl} {cosz:.6f} {alb:.4f} {0.0 if name.startswith("SE") else 1.0}\n')
                fh.write(' '.join(f'{x:.5e}' for x in v3) + '\n')
                for k in range(nl):
                    fh.write(f'{p[k]:.2f} {T[k]:.2f} {rh[k]:.2f} {cl[k]:.4f} {clp[k]:.4f} {o3[k]:.4e}\n')
            r = subprocess.run([f'{JC}/jval_column'], stdin=open(inp), capture_output=True, text=True, check=True)
            jv = np.array([[float(x) for x in l.split()[2:]] for l in r.stdout.strip().splitlines()])
            res[case] = {'jval_O1D': jv[:, 0].tolist(), 'jval_NO2': jv[:, 1].tolist()}
        res['cloudj_O1D'] = jo1d.tolist()
        res['cloudj_NO2'] = jno2.tolist()
        res['z_km'] = (zf[:, c] / 1e3).tolist()
        res['z_sfc_km'] = float(z_ifc[-1, c] / 1e3)
        out[name] = res
        # print the comparison at surface, 2, 5, 10 km above ground
        zag = zf[:, c] - z_ifc[-1, c]
        print(f"\n== {name}: cell {c} ({lat[c]:.2f}N {lon[c]:.2f}E), {t[i]} UTC, SZA {res['sza_deg']:.1f}, albedo {alb:.3f}, "
              f"max cloud fraction {cl.max():.2f}, LWP {clp.sum():.1f} g/m2")
        print(f"   O3 column: Cloud-J {res['O3_col_cloudj_DU']:.0f} DU (ICON levels {icon_col:.0f}, top {ptop/100:.1f} hPa); "
              f"CMIP6 Jan clim total {total_clim:.0f} DU, above ICON top {above_clim:.0f} DU; ART o3_col output {o3col[-1]:.0f}")
        print(f"   above the chem-init top (78.5 hPa): model O3 between it and the ICON top "
              f"{res['O3_model_between_top_and_cheminit_top_DU']:.0f} DU; climatology above it {res['O3_clim_above_cheminit_top_DU']:.0f} DU")
        print(f"   {'height':>8s} {'J(O1D) CloudJ':>13s} {'JVAL A':>9s} {'JVAL B':>9s} {'CJ/A':>6s} {'CJ/B':>6s} | "
              f"{'J(NO2) CloudJ':>13s} {'JVAL A':>9s} {'JVAL B':>9s} {'CJ/A':>6s} {'CJ/B':>6s} | {'JVAL C O1D':>10s} {'CJ/C':>6s} {'C NO2':>9s} {'CJ/C':>6s}")
        for h in (0., 2., 5., 10.):
            k = int(np.argmin(np.abs(zag / 1e3 - h))) if h > 0 else nl - 2   # surface: lowest Cloud-J level (nlev-1)
            a, b, cc = res['A_icon_column'], res['B_realistic_column'], res['C_clim_above_cheminit_top']
            print(f"   {zag[k]/1e3:6.2f}km {jo1d[k]:13.3e} {a['jval_O1D'][k]:9.3e} {b['jval_O1D'][k]:9.3e} "
                  f"{jo1d[k]/a['jval_O1D'][k]:6.2f} {jo1d[k]/b['jval_O1D'][k]:6.2f} | {jno2[k]:13.3e} {a['jval_NO2'][k]:9.3e} "
                  f"{b['jval_NO2'][k]:9.3e} {jno2[k]/a['jval_NO2'][k]:6.2f} {jno2[k]/b['jval_NO2'][k]:6.2f} | "
                  f"{cc['jval_O1D'][k]:10.3e} {jo1d[k]/cc['jval_O1D'][k]:6.2f} {cc['jval_NO2'][k]:9.3e} {jno2[k]/cc['jval_NO2'][k]:6.2f}")
    json.dump(out, open(f'{FIG}/p2_{tag}_columns.json', 'w'), indent=0)
    # profiles: Cloud-J vs JVAL (A: column Cloud-J saw, B: + climatological O3 above the ICON top)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
    for m, (name, res) in enumerate(out.items()):
        z = np.array(res['z_km']) - res['z_sfc_km']
        for n, (sp, lab) in enumerate((('O1D', 'J(O$^1$D)'), ('NO2', 'J(NO$_2$)'))):
            a = ax[2 * m + n]
            a.semilogx(res[f'cloudj_{sp}'][:-1], z[:-1], 'k', label='Cloud-J (ICON)')
            a.semilogx(res['A_icon_column'][f'jval_{sp}'], z, 'C0--', label='JVAL A: column Cloud-J saw')
            a.semilogx(res['B_realistic_column'][f'jval_{sp}'], z, 'C1', label='JVAL B: + clim. O$_3$ above top')
            if tag != 't2':
                a.semilogx(res['C_clim_above_cheminit_top'][f'jval_{sp}'], z, 'C2:', label='JVAL C: clim. O$_3$ above 78.5 hPa')
            a.set_title(f'{name}: {lab} [s$^{{-1}}$]')
            a.set_xlim(left=1e-6 if sp == 'O1D' else 1e-3)
            a.grid(alpha=.3)
    ax[0].set_ylabel('height above ground [km]')
    ax[0].legend(fontsize=8)
    fig.suptitle(f'{rj}, day-2 local noon (2021-01-19 04 UTC); Cloud-J has no aerosol; ICON top {z_ifc[0].max()/1e3:.2f} km')
    fig.tight_layout()
    fig.savefig(f'{FIG}/p2_{tag}_profiles.png', dpi=110)


def task_w1(run='W1_50KM_CINEIUP', rj='S8_NOBZJ_48H'):
    """W1 (80 levels, 23 km top, irad_o3 = 10): how much too high was Cloud-J J(O1D)?
    W1 output has no Cloud-J rates, clouds or the GEMS ozone Cloud-J read, so this is JVAL only,
    clear sky: (A) CMIP6 Jan O3 on the W1 levels + Cloud-J's copied top layer, (B) the same + the
    CMIP6 column above 23 km. A/B is the factor from the missing overhead ozone alone.
    W1_50KM covers day 1 only: 2021-01-18 04 UTC (12 LST), same cells as task2."""
    f = CINEI_SCRATCH + f'/icon-sens/{run}/{run}_20210118T000000Z.nc'
    d = nc.Dataset(f)
    ri = 4
    assert abs(float(d['time'][ri]) - 20210118.1667) < 1e-3
    s = nc.Dataset(files(rj)[0])                     # cosmu0, albdif at the same time and cells (same grid, date)
    lat, lon, _ = grid()
    c8 = nc.Dataset(O3CLIM)
    la8, lo8, pl8 = c8['lat'][:], c8['lon'][:], c8['plev'][:] * 100.
    tt = [k for k in range(c8.dimensions['time'].size) if k % 12 == 0 and k >= 120]
    out = {}
    for name, c in (('SE marine edge', 2451), ('NCP', 5473)):
        z = np.asarray(d['z_ifc'][:, c], float)
        T = np.asarray(d['temp'][ri, :, c], float)
        q = np.asarray(d['qv'][ri, :, c], float)
        rho = np.asarray(d['rho'][ri, :, c], float)
        p = rho * 287.04 * T * (1 + 0.608 * q)
        j, i = int(np.argmin(abs(la8 - lat[c]))), int(np.argmin(abs(lo8 - lon[c] % 360)))
        prof = np.mean([c8['vmro3'][k, :, j, i] for k in tt], 0)
        o = np.argsort(pl8)
        o3 = np.interp(np.log(p), np.log(pl8[o]), prof[o])
        pe = np.concatenate([[p[0] * np.sqrt(p[0] / p[1])], 0.5 * (p[1:] + p[:-1]), [p[-1] + (p[-1] - p[-2]) / 2]])
        lay = o3 * np.diff(pe) / G / M_AIR * NA / 1e4
        above = o3_clim_column_above(lat[c], lon[c], pe[0])[0]
        cosz, alb = float(s['cosmu0'][ri, c]), float(s['albdif'][ri, c]) / 100.
        rh = rh_from(q, T, p)
        res = {'cell': c, 'ptop_hPa': pe[0] / 100, 'O3_levels_DU': float(lay.sum() / DU), 'O3_above_top_DU': above,
               'sza_deg': float(np.degrees(np.arccos(cosz)))}
        for case, extra in (('A', lay[0]), ('B', above * DU)):
            v3 = np.concatenate([[extra], extra + np.cumsum(lay)])
            inp = f'{JC}/col_w1_{name.split()[0]}_{case}.in'
            with open(inp, 'w') as fh:
                fh.write(f'{p.size} {cosz:.6f} {alb:.4f} {0.0 if name.startswith("SE") else 1.0}\n')
                fh.write(' '.join(f'{x:.5e}' for x in v3) + '\n')
                for k in range(p.size):
                    fh.write(f'{p[k]:.2f} {T[k]:.2f} {rh[k]:.2f} 0.0000 0.0000 {o3[k]:.4e}\n')
            r = subprocess.run([f'{JC}/jval_column'], stdin=open(inp), capture_output=True, text=True, check=True)
            jv = np.array([[float(x) for x in l.split()[2:]] for l in r.stdout.strip().splitlines()])
            res[case] = {'O1D': jv[:, 0].tolist(), 'NO2': jv[:, 1].tolist()}
        zag = 0.5 * (z[:-1] + z[1:]) - z[-1]
        print(f"\n== W1 {name}: cell {c}, 2021-01-18 04 UTC, SZA {res['sza_deg']:.1f}, albedo {alb:.3f}, clear sky; "
              f"top {pe[0]/100:.1f} hPa; O3 on levels {res['O3_levels_DU']:.0f} DU, missing above 23 km {above:.0f} DU")
        print(f"   {'height':>8s} {'J(O1D) A':>10s} {'J(O1D) B':>10s} {'A/B':>6s} | {'J(NO2) A/B':>10s}")
        for h in (0., 2., 5., 10.):
            k = int(np.argmin(np.abs(zag / 1e3 - h))) if h > 0 else p.size - 1
            print(f"   {zag[k]/1e3:6.2f}km {res['A']['O1D'][k]:10.3e} {res['B']['O1D'][k]:10.3e} "
                  f"{res['A']['O1D'][k]/res['B']['O1D'][k]:6.2f} | {res['A']['NO2'][k]/res['B']['NO2'][k]:10.3f}")
        out[name] = res
    json.dump(out, open(f'{FIG}/p2_w1_columns.json', 'w'), indent=0)


def task_lbc(r_old='S8_O3TOP80_48H', r_new='S8_LBC80_48H', tag='t5', lbcdir=CINEI_WORK + '/s8_icon/run/inputs/latbc_s8lbc'):
    """Task 3: do boundary cells follow GEOS-CF in time, and interior HNO3 over 48 h.
    Boundary: the outermost row (refin_c_ctrl = 1, 519 cells), lowest level, against the LBC files'
    lowest ERA5 level (vmr = mmr * amd / mol_weight), 3-hourly, linear in time."""
    import re
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lat, lon, ctrl = grid()
    strip = nc.Dataset(CINEI_WORK + '/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/'
                       'data/DOM01/china_lam_cinei_r03b05_DOM01_latbc.grid.nc')
    gi = strip['global_cell_index'][:] - 1
    row1 = ctrl[gi] == 1
    cells = gi[row1]
    xml = open(CINEI_WORK + '/s8_icon/xml/mecca_tracers_S8_lbc.xml').read()
    mw = {m.group(1): 1000. * float(re.search(r'<mol_weight type="real">\s*([^<]+?)\s*</mol_weight>', m.group(2))[1])
          for m in re.finditer(r'<meccatracer id="(\w+)"(.*?)</meccatracer>', xml, re.S)}
    t = times(r_new)
    assert t == times(r_old)
    hrs = np.array([(x - t[0]).total_seconds() / 3600 for x in t])
    lbc_files = sorted(glob.glob(f'{lbcdir}/forcing_ML_*_lbc.nc'))
    lbc_h = np.array([(dt.datetime.strptime(os.path.basename(f)[11:26], '%Y%m%dT%H%M%S') - t[0]).total_seconds() / 3600
                      for f in lbc_files])
    SP = [('O3', 1e9), ('CO', 1e9), ('NO2', 1e9), ('HNO3', 1e9), ('PAN', 1e9), ('H2O2', 1e9)]
    res = {'hours': hrs.tolist(), 'lbc_hours': lbc_h.tolist(), 'n_row1_cells': int(cells.size), 'boundary': {}}
    fig, axs = plt.subplots(2, len(SP), figsize=(4 * len(SP), 7))
    for k, (sp, sc) in enumerate(SP):
        lb = []
        for f in lbc_files:
            with nc.Dataset(f) as d:
                lb.append(float(np.mean(d[f'{sp}_full'][0, -1, :][row1])) * AMD_ART / mw[sp] * sc)
        lb = np.array(lb)
        lbi = np.interp(hrs, lbc_h, lb)
        new = np.nanmean(stack(r_new, f'{sp}_full')[:, cells], 1) * sc
        old = np.nanmean(stack(r_old, f'{sp}_full')[:, cells], 1) * sc
        res['boundary'][sp] = {'lbc': lb.tolist(), 'new': new.tolist(), 'old': old.tolist(),
                               'mean_abs_rel_dev_new': float(np.mean(np.abs(new - lbi)) / np.mean(lbi)),
                               'mean_abs_rel_dev_old': float(np.mean(np.abs(old - lbi)) / np.mean(lbi)),
                               'lbc_range': [float(lb.min()), float(lb.max())]}
        ax = axs[0, k]
        ax.plot(lbc_h + 8, lb, 'ko', ms=4, label='LBC file (GEOS-CF)')
        ax.plot(hrs + 8, new, '-', color='tab:blue', label=r_new)
        ax.plot(hrs + 8, old, '-', color='tab:orange', label=r_old)
        ax.set_title(f'boundary row 1: {sp} [ppb]', fontsize=9)
        ax.grid(alpha=.3)
    axs[0, 0].legend(fontsize=7)
    # interior HNO3 (refin_c_ctrl = 0) and the east China box, lowest level
    inner0 = ctrl == 0
    x0, x1, y0, y1 = BOXES['east China']
    box = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1) & ((ctrl <= 0) | (ctrl > 4))
    res['interior'] = {}
    for k, (sp, sc) in enumerate(SP):
        a_new, a_old = stack(r_new, f'{sp}_full') * sc, stack(r_old, f'{sp}_full') * sc
        res['interior'][sp] = {r: {'interior': np.nanmean(a[:, inner0], 1).tolist(), 'east_china': np.nanmean(a[:, box], 1).tolist()}
                               for r, a in ((r_new, a_new), (r_old, a_old))}
        ax = axs[1, k]
        for r, c in ((r_new, 'tab:blue'), (r_old, 'tab:orange')):
            ax.plot(hrs + 8, res['interior'][sp][r]['interior'], '-', color=c, label=f'{r} interior')
            ax.plot(hrs + 8, res['interior'][sp][r]['east_china'], '--', color=c, label=f'{r} east China')
        ax.set_title(f'interior (ctrl 0) and east China: {sp} [ppb]', fontsize=9)
        ax.set_xlabel('hours since 18 Jan 00 LST')
        ax.grid(alpha=.3)
    axs[1, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{FIG}/p2_{tag}_boundary_interior.png', dpi=100)
    json.dump(res, open(f'{FIG}/p2_{tag}_boundary_interior.json', 'w'))
    print(f'boundary row 1 ({cells.size} cells), lowest level: mean |model - LBC| / mean LBC')
    for sp, r in res['boundary'].items():
        print(f"  {sp:5s} new {100 * r['mean_abs_rel_dev_new']:6.1f} %   old {100 * r['mean_abs_rel_dev_old']:6.1f} %   "
              f"LBC range {r['lbc_range'][0]:.3g}-{r['lbc_range'][1]:.3g} ppb")
    print('interior (ctrl 0) lowest level, start / 24 h / 48 h [ppb]')
    for sp in res['interior']:
        for r in (r_new, r_old):
            a = res['interior'][sp][r]['interior']
            print(f"  {sp:5s} {r:16s} {a[0]:7.3g} {a[min(24, len(a) - 1)]:7.3g} {a[-1]:7.3g}")


AMD_ART = 28.970


if __name__ == '__main__':
    {'task1': task1, 'task2': task2, 'w1': task_w1, 'lbc': task_lbc}[sys.argv[1]](*sys.argv[2:])
