"""Shared definitions for the pathway test (s8_icon/analysis/pathways). Read-only on all run output.

Window: h24-h47 = 2021-01-19 00..23 UTC (instantaneous hourly output, lowest model level).
Daytime = 10-16 Beijing time = stamps 02..08 UTC (h26..h32, 7 stamps). 24 h = h24..h47.
Station set = that of the diurnal figures (anim/scripts/fig_diurnal_s8_50km.py, fig_5km_vs_50km.py): CNEMC QC flag 0,
  Ox (O3 and NO2 both valid) in >= 20 of the 24 hours, outside the 50 km and the 5 km relaxation zones
  (refin_c_ctrl 0 or > 12); each station sampled at its containing cell. Region means are means over stations
  (the figures use medians; means are used here because the Ox decomposition is additive only for means).
China land cells = country code 156 in the OEM file of the grid, FR_LAND >= 0.5, outside the relaxation zone;
  area-weighted means.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import glob
import numpy as np
import netCDF4 as nc

S8 = CINEI_WORK + '/s8_icon'
PW = f'{S8}/analysis/pathways'
OUT = f'{S8}/output'
RUN50 = {'none': 'S8_LBCFIX_48H', 'm2': 'S8_M2AER_48H', 'tegen': 'S8_AERX_48H'}
RUN5 = 'S8_5KM_LBCFIX_48H_R2'
LABEL = {'m2': 'MERRA-2 − none', 'tegen': 'Tegen ×2.86 − none', 'res': '5 km − 50 km'}
ZD = CINEI_WORK + '/grids'
GRID = {'50': f'{ZD}/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01/china_lam_cinei_r03b05_DOM01.nc',
        '5': f'{ZD}/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01/china_lam_cinei_r02b09_DOM01.nc'}
EXTPAR = {k: v.replace('.nc', '_external_parameter.nc') for k, v in GRID.items()}
OEM = {'50': f'{S8}/run/inputs/S8_OEM_MEIC2021_CINEI_R03B05.nc', '5': f'{S8}/S8_5KM_LBCFIX_48H/inputs/S8_OEM_MEIC2021_CINEI_R02B09.nc'}
CELLS = {'50': f'{S8}/inputs/cnemc_station_cells_r03b05.nc', '5': f'{S8}/S8_5KM_LBCFIX_48H/inputs/cnemc_station_cells_r02b09.nc'}
OBS = CINEI_WORK + '/obs/cnemc/processed/cnemc_2021-01.nc'
REGIONS = {'NCP': (113., 120., 34., 41.), 'YRD': (118., 123., 29., 33.), 'PRD': (112., 115.5, 21.5, 24.),
           'Sichuan': (102.5, 107.5, 28.5, 32.5), 'All excl. Sichuan': None}
SICHUAN = REGIONS['Sichuan']
HOURS = np.arange(24)                      # index into the day-2 file; UTC hour = index
DAY = np.arange(2, 9)                      # 02..08 UTC = 10..16 Beijing time
WINDOWS = {'daytime': DAY, '24 h': HOURS}
RELAX = 12
MIN_VALID = 20
RO2 = ['CH3O2', 'CH3CO3', 'LALKO2', 'LOLEO2', 'LAROO2', 'LKETO2', 'LMVKO2', 'ISOPO2', 'STYRENO2']


def in_box(lon, lat, box):
    return (lon >= box[0]) & (lon <= box[1]) & (lat >= box[2]) & (lat <= box[3])


def region_mask(lon, lat, reg):
    if REGIONS[reg] is None:
        return ~in_box(lon, lat, SICHUAN)
    return in_box(lon, lat, REGIONS[reg])


def stations():
    """Ox station set of the diurnal figures: dict with lon, lat, cell50, cell5 (0-based)."""
    o = nc.Dataset(OBS)
    assert 'UTC' in o['time'].long_name and 'hours since 2020-12-31 16:00:00' in o['time'].units
    t = np.asarray(o['time'][:]).astype(int)
    t0 = int(np.where(t == (18 * 24 + 8))[0][0])                       # 2021-01-19 00 UTC
    lon, lat = np.ma.filled(o['lon'][:], np.nan).astype(float), np.ma.filled(o['lat'][:], np.nan).astype(float)
    c50, c5 = nc.Dataset(CELLS['50']), nc.Dataset(CELLS['5'])
    cell50, r50 = np.ma.filled(c50['cell'][:], -1), np.ma.filled(c50['refin_c_ctrl'][:], -1)
    cell5, r5 = np.ma.filled(c5['cell'][:], -1), np.ma.filled(c5['refin_c_ctrl'][:], -1)
    ok = {}
    for v in ('o3', 'no2'):
        x = np.ma.filled(o[v][:, t0:t0 + 24], np.nan).astype(float)
        ok[v] = np.isfinite(x) & (np.asarray(o[f'qc_{v}'][:, t0:t0 + 24]) == 0)
    keep = ((ok['o3'] & ok['no2']).sum(1) >= MIN_VALID) & np.isfinite(lon) & (cell50 >= 0) & ((r50 == 0) | (r50 > RELAX)) \
        & (cell5 >= 0) & ((r5 == 0) | (r5 > RELAX))
    i = np.where(keep)[0]
    return dict(idx=i, lon=lon[i], lat=lat[i], cell50=cell50[i], cell5=cell5[i])


def grid(res):
    g = nc.Dataset(GRID[res])
    lon, lat = np.degrees(np.asarray(g['clon'][:])), np.degrees(np.asarray(g['clat'][:]))
    return lon, lat, np.asarray(g['cell_area'][:], float), np.asarray(g['refin_c_ctrl'][:])


def china_land(res):
    lon, lat, area, rc = grid(res)
    cid = np.asarray(nc.Dataset(OEM[res])['country_ids'][:]).astype(int)
    e = nc.Dataset(EXTPAR[res])
    fl = np.asarray(e['FR_LAND'][:], float).ravel()
    m = (cid == 156) & (fl >= 0.5) & ((rc == 0) | (rc > RELAX))
    return m, lon, lat, area


def load50(run, variables):
    """{var: (24, ncell)} lowest-level values of the day-2 file of a 50 km run (mol/mol, 1/s, K, Pa ...)."""
    d = nc.Dataset(f'{OUT}/{RUN50[run]}/{RUN50[run]}_20210119T000000Z.nc')
    tt = np.asarray(d['time'][:], float)
    assert tt.size == 24 and abs(tt[0] - 20210119.) < 1e-6 and abs(tt[-1] - (20210119. + 23 / 24.)) < 1e-4
    out = {}
    for v in variables:
        a = d[v]
        out[v] = np.asarray(a[:, -1, :] if a.ndim == 3 else a[:], float)
    return out


def load5(variables):
    """{var: (24, ncell)} lowest-level values of the 5 km run on day 2."""
    out = {v: [] for v in variables}
    tt = []
    for f in sorted(glob.glob(f'{OUT}/{RUN5}/{RUN5}_sfc_20210119T*.nc')):
        d = nc.Dataset(f)
        for k in range(len(d['time'])):
            tt.append(float(d['time'][k]))
            for v in variables:
                out[v].append(np.asarray(d[v][k], float).ravel())
    assert len(tt) == 24 and abs(tt[0] - 20210119.) < 1e-6 and abs(tt[-1] - (20210119. + 23 / 24.)) < 1e-4, (len(tt), tt[:1], tt[-1:])
    return {v: np.array(a) for v, a in out.items()}


def cosz(lat, lon, hour_utc, doy=19):
    """astronomical cosine of the solar zenith angle (Spencer 1971), hour_utc may be an array"""
    gm = 2 * np.pi / 365 * (doy - 1 + (hour_utc - 12) / 24)
    dec = (0.006918 - 0.399912 * np.cos(gm) + 0.070257 * np.sin(gm) - 0.006758 * np.cos(2 * gm) + 0.000907 * np.sin(2 * gm)
           - 0.002697 * np.cos(3 * gm) + 0.00148 * np.sin(3 * gm))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(gm) - 0.032077 * np.sin(gm) - 0.014615 * np.cos(2 * gm) - 0.040849 * np.sin(2 * gm))
    ha = np.radians((hour_utc * 60 + eot + 4 * lon) / 4 - 180)
    return np.sin(np.radians(lat)) * np.sin(dec) + np.cos(np.radians(lat)) * np.cos(dec) * np.cos(ha)
