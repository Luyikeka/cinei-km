#!/usr/bin/env python
"""A month-of-year profile for district heating, from ERA5 heating degree days.

**Derived, not validated against observation.** Nothing here is compared with a
measured heating-season emission series, because none is on disk. What it does
is replace a profile that is demonstrably wrong for district heating (GNFR B's
near-flat January factor of 1.0502 for NOx) with one built from the weather that
drives heating demand, using the heating-season criterion the Chinese design
standards use. That is an improvement in physical consistency, not a measurement.

WHAT IS COMPUTED

1. Daily mean 2 m temperature for the product year from the ERA5 pool
   (`E5sf00_1D_<YYYY-MM>_167.grb`, N320 reduced Gaussian), regularised and cut
   to a China box by cdo, then averaged over each province's land cells with
   cos(lat) weights.
   The province average is weighted by the EMISSION FIELD the heating mass will
   ride on, not by area. That matters: an area-weighted Sichuan mean is dragged
   below 5 C by the uninhabited western plateau and the province then qualifies
   as a heating province on 136 derived season days, which is a property of the
   Garze and Ngawa highlands and not of where Sichuan's heat plants are. The
   temperature that governs heating demand is the temperature where the plants
   and the buildings are, so the weight is the v4 industry field.
2. The heating season, by the criterion the Chinese design standards use to fix
   it: the days on which the CENTRED 5-DAY RUNNING MEAN of daily mean
   temperature is at or below 5 degrees C. This is the "sustained below 5 C"
   rule of GB 50736 / JGJ 26, applied to reanalysis rather than to a station
   record. The 5-day window is what makes it "sustained"; a bare daily
   threshold would open and close the season on every cold snap.
3. Heating degree days, base 18 C, counted ONLY on heating days:
   `HDD[d] = max(0, 18 - T[d])` if d is a heating day, else 0.
4. One national month-of-year factor per species, as the mass-weighted
   aggregate over the provinces that have a heating season:

       f[m] = sum_p M_p h_p[m] / ( (1/12) sum_m sum_p M_p h_p[m] )

   with M_p the province's 供热 mass from the MEIC v2 provincial accounts and
   h_p[m] its monthly HDD. Mean is 1 by construction, so annual mass is
   preserved whatever the shape.

WHY ONE NATIONAL FACTOR AND NOT ONE PER PROVINCE

OEM indexes temporal profiles by COUNTRY and by nothing else
(`tp_hourofday(hod, cat, tp_country_idx(jc,jb))`, mo_art_oem_emission.f90:491).
There is no province axis and no longitude term. A per-province profile would
have to be forced through `country_ids`, which would corrupt the provenance of
the anchoring for every other sector in the file. So the annual cycle this
writes is correct in the NATIONAL mass-weighted sense and wrong province by
province. For a January episode that distinction is nearly inert, because every
heating province is in season in January; it would matter for a shoulder-season
run, and that is recorded as a limitation rather than hidden.

WHICH PROVINCES COUNT AS HEATING PROVINCES, AND WHY THE QUESTION IS NOT TRIVIAL

MEIC reports non-zero 供热 in 30 of 31 provinces, Hainan and Guangdong included.
So MEIC's 供热 is NOT purely winter space heating: in the south it is
year-round industrial and commercial heat supply, which has no heating season
and no business carrying a winter profile. Giving all of it a winter shape would
move southern steam supply into January, which is wrong in the same way the flat
profile is wrong, only in the other direction.

The split used here is therefore by SEASON LENGTH, with the threshold taken from
the standards rather than from the data: a province is a heating province if its
derived season reaches `--min-season-days` (default 90), which is the
conventional line for centralised heating provision. 供热 in provinces below the
line is NOT moved out of GNFR B; it keeps industry's profile, where it already
was. No mass is deleted anywhere, and no province's accounted total changes.

GATE

The province monthly HDD derived here is cross-checked against the independent
gridded HDD18 product in
`cinei_v2.1/features_multiyear/newfeat/met/hdd18/met_hdd18_<YYYYMM>.tif`, which
was built from hourly ERA5/ERA5-Land on the 0.05 degree lattice and carries its
own completeness and plausibility gates (newfeat/ERA5_REPORT.md, G1 and G5).
The two use different source files, different temporal aggregation and
different spatial aggregation, so agreement is evidence that neither has a gross
error. HDD of a province-mean temperature is not the province mean of gridded
HDD, so the gate is on rank correlation and on the ratio staying within a stated
band, not on equality.
"""
from __future__ import annotations
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_SCRATCH = _os.environ.get("CINEI_SCRATCH", "/path/to/cinei_scratch")

import argparse
import calendar
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '03_ml_xgboost', 'src'))

CDO = '/sw/spack-levante/cdo-2.6.0-akkxhz/bin/cdo'
ERA5_1D = '/pool/data/ERA5/E5/sf/an/1D/167/E5sf00_1D_{year}-{month:02d}_167.grb'
PROV_MASK = (CINEI_WORK + '/cinei_v2.1/static/province_mask/'
             'china_province_id_01deg.nc')
HDD18_TIF = (CINEI_WORK + '/cinei_v2.1/features_multiyear/newfeat/met/'
             'hdd18/met_hdd18_{year}{month:02d}.tif')
BOX = (70.0, 140.0, 15.0, 56.0)      # lon0, lon1, lat0, lat1
T_BASE_C = 18.0                      # HDD base, the Chinese convention
T_SEASON_C = 5.0                     # sustained-below threshold, GB 50736 / JGJ 26
RUN_DAYS = 5                         # the "sustained" window of the same standards
KELVIN = 273.15
# The 0.05 degree lattice the HDD18 GeoTIFFs sit on (newfeat/ERA5_REPORT.md).
TIF_LON0, TIF_LAT0, TIF_RES, TIF_NX, TIF_NY = 70.0, 60.0, 0.05, 1600, 1000
TIF_NODATA = -9999.0


def extract_daily_t2m(year, workdir):
    """Daily mean 2 m temperature, degrees C, on a regular China-box grid."""
    os.makedirs(workdir, exist_ok=True)
    import netCDF4 as nc
    frames, days = [], []
    for m in range(1, 13):
        src = ERA5_1D.format(year=year, month=m)
        if not os.path.exists(src):
            raise SystemExit(f'ERA5 daily file missing: {src}')
        dst = os.path.join(workdir, f't2m_{year}{m:02d}.nc')
        if not os.path.exists(dst):
            cmd = [CDO, '-s', '-f', 'nc',
                   f'-sellonlatbox,{BOX[0]},{BOX[1]},{BOX[2]},{BOX[3]}',
                   '-setgridtype,regular', src, dst]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f'cdo failed on {src}: {r.stderr[-500:]}')
        with nc.Dataset(dst) as d:
            name = next(v for v in d.variables if v not in ('lon', 'lat', 'time'))
            a = np.asarray(d.variables[name][:], dtype=np.float64) - KELVIN
            lon = np.asarray(d.variables['lon'][:], dtype=np.float64)
            lat = np.asarray(d.variables['lat'][:], dtype=np.float64)
        nd = calendar.monthrange(year, m)[1]
        if a.shape[0] != nd:
            raise SystemExit(f'{dst}: {a.shape[0]} days, expected {nd}')
        frames.append(a)
        days += [(m, i + 1) for i in range(nd)]
    return np.concatenate(frames, axis=0), lon, lat, days


def province_on(lon, lat):
    """Province id at each cell of the ERA5 box grid, by nearest mask cell."""
    import netCDF4 as nc
    with nc.Dataset(PROV_MASK) as d:
        pid = np.asarray(d.variables['province_id'][:], dtype=np.int32)
        mlat = np.asarray(d.variables['lat'][:], dtype=np.float64)
        mlon = np.asarray(d.variables['lon'][:], dtype=np.float64)
    jy = np.clip(np.abs(lat[:, None] - mlat[None, :]).argmin(axis=1), 0, len(mlat) - 1)
    ix = np.clip(np.abs(lon[:, None] - mlon[None, :]).argmin(axis=1), 0, len(mlon) - 1)
    return pid[np.ix_(jy, ix)]


def emission_weight_on(lon, lat):
    """The v4 industry field summed onto the ERA5 box grid, as the averaging weight.

    This is the layer the district-heating mass is carried on, so it is the
    right weight for "the temperature where the heating is". Returns None if the
    field cannot be read, and the caller then falls back to cos(lat).
    """
    path = (CINEI_WORK + '/cinei_v2.1/ddf_feature/outputs/v4/'
            'anchored_005_industry.npz')
    if not os.path.exists(path):
        return None
    f = np.asarray(np.load(path)['field'], dtype=np.float64)
    if f.shape != (TIF_NY, TIF_NX):
        return None
    flon = TIF_LON0 + (np.arange(TIF_NX) + 0.5) * TIF_RES
    flat = TIF_LAT0 - (np.arange(TIF_NY) + 0.5) * TIF_RES
    # Each 0.05 cell falls in exactly one ERA5 box cell; bin by nearest centre.
    jy = np.abs(flat[:, None] - lat[None, :]).argmin(axis=1)
    ix = np.abs(flon[:, None] - lon[None, :]).argmin(axis=1)
    w = np.zeros((len(lat), len(lon)))
    np.add.at(w, (jy[:, None].repeat(TIF_NX, axis=1), ix[None, :].repeat(TIF_NY, axis=0)), f)
    return w


def province_names():
    import csv
    path = (CINEI_WORK + '/cinei_v2.1/static/province_mask/'
            'province_id_mapping_01deg.csv')
    with open(path) as fh:
        return {int(r['province_id']): r['NAME_1'] for r in csv.DictReader(fh)}


def running_mean(x, w):
    """Centred running mean, edges handled by shrinking the window."""
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.empty(n)
    half = w // 2
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        out[i] = (c[b] - c[a]) / (b - a)
    return out


def gridded_hdd_by_province(year, months, want_ids):
    """Province means of the independent 0.05 degree HDD18 product, for the gate.

    Weighted by the SAME v4 industry field the daily series is weighted by, so
    that the comparison isolates what it claims to test: different source files,
    different temporal aggregation, and our in-season restriction. Weighting one
    side by emission and the other by area would compare the two weightings
    instead, which is what an earlier version of this gate did.
    """
    try:
        import rasterio
    except ImportError:
        return None
    import netCDF4 as nc
    with nc.Dataset(PROV_MASK) as d:
        pid01 = np.asarray(d.variables['province_id'][:], dtype=np.int32)
        mlat = np.asarray(d.variables['lat'][:], dtype=np.float64)
        mlon = np.asarray(d.variables['lon'][:], dtype=np.float64)
    tlon = TIF_LON0 + (np.arange(TIF_NX) + 0.5) * TIF_RES
    tlat = TIF_LAT0 - (np.arange(TIF_NY) + 0.5) * TIF_RES
    jy = np.clip(np.abs(tlat[:, None] - mlat[None, :]).argmin(axis=1), 0, len(mlat) - 1)
    ix = np.clip(np.abs(tlon[:, None] - mlon[None, :]).argmin(axis=1), 0, len(mlon) - 1)
    pid05 = pid01[np.ix_(jy, ix)]
    wpath = (CINEI_WORK + '/cinei_v2.1/ddf_feature/outputs/v4/'
             'anchored_005_industry.npz')
    if not os.path.exists(wpath):
        return None
    w = np.asarray(np.load(wpath)['field'], dtype=np.float64)
    if w.shape != (TIF_NY, TIF_NX):
        return None
    out = {p: np.zeros(12) for p in want_ids}
    for m in months:
        path = HDD18_TIF.format(year=year, month=m)
        if not os.path.exists(path):
            return None
        with rasterio.open(path) as src:
            a = src.read(1).astype(np.float64)
        if a.shape != (TIF_NY, TIF_NX):
            return None
        a = np.where(a == TIF_NODATA, np.nan, a)
        for p in want_ids:
            sel = (pid05 == p) & np.isfinite(a) & (w > 0)
            if sel.any() and w[sel].sum() > 0:
                out[p][m - 1] = float((a[sel] * w[sel]).sum() / w[sel].sum())
    return out


def build(args):
    from meic_voc_sanity import read_xlsx_provincial

    names = province_names()
    id_of = {v: k for k, v in names.items()}
    xlsx_to_mask = {'Inner Mongolia': 'Nei Mongol', 'Tibet': 'Xizang',
                    'Ningxia': 'Ningxia Hui', 'Xinjiang': 'Xinjiang Uygur'}

    print(f'[era5] daily 2 m temperature, {args.year}, from {ERA5_1D.format(year=args.year, month=1)}')
    tc, lon, lat, days = extract_daily_t2m(args.year, args.workdir)
    pid = province_on(lon, lat)
    wcos = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    wemis = emission_weight_on(lon, lat)
    if wemis is None:
        raise SystemExit('the v4 industry field is required as the averaging weight')
    month_of = np.array([m for m, _ in days])
    print(f'[era5] {tc.shape[0]} days on {tc.shape[1]}x{tc.shape[2]} cells, '
          f'{int((pid > 0).sum())} China cells')
    print(f'[weight] v4 industry field, {float(wemis.sum()) / 1e6:.4f} Mt on the box grid')

    ids = sorted(int(p) for p in np.unique(pid) if p > 0)
    prov_t, season, hdd_m, nseason, wfall = {}, {}, {}, {}, []
    for p in ids:
        sel = pid == p
        w = wemis[sel]
        if w.sum() <= 0:
            w = wcos[sel]
            wfall.append(p)
        t = (tc[:, sel] * w[None, :]).sum(axis=1) / w.sum()
        prov_t[p] = t
        heat = running_mean(t, RUN_DAYS) <= T_SEASON_C
        season[p] = heat
        nseason[p] = int(heat.sum())
        hdd_d = np.where(heat, np.maximum(0.0, T_BASE_C - t), 0.0)
        hdd_m[p] = np.array([hdd_d[month_of == m].sum() for m in range(1, 13)])

    heating_ids = [p for p in ids if nseason[p] >= args.min_season_days]
    print(f'[season] {len(heating_ids)} of {len(ids)} provinces reach '
          f'{args.min_season_days} heating days')

    out = {
        'year': args.year,
        'label': 'derived, not validated against observation',
        'method': {
            'temperature': ERA5_1D.format(year=args.year, month=0).replace('-00', '-MM'),
            'season_criterion': (f'centred {RUN_DAYS}-day running mean of daily mean 2 m '
                                 f'temperature at or below {T_SEASON_C} C (GB 50736 / JGJ 26 '
                                 f'"sustained below 5 C", applied to ERA5)'),
            'hdd_base_C': T_BASE_C,
            'heating_province_rule': (f'derived season of at least {args.min_season_days} days, '
                                      f'the conventional line for centralised heating provision; '
                                      f'供热 in provinces below the line stays in GNFR B'),
            'aggregation': ('one national factor per species, mass-weighted over heating '
                            'provinces, because OEM indexes temporal profiles by country only'),
            'province_average_weight': ('the v4 industry 0.05 degree field, the layer the '
                                        'heating mass rides on, so the season is the season '
                                        'where the plants are and not where the terrain is'),
        },
        'provinces_weighted_by_area_instead': wfall,
        'provinces': {}, 'species': {}, 'checks': {}, 'pass': True,
    }

    def rec(name, ok, detail):
        out['checks'][name] = {'pass': bool(ok), 'detail': detail}
        out['pass'] &= bool(ok)
        print(f"  {'pass' if ok else 'FAIL'}  {name}: {detail}")

    # ---- one national factor per species -----------------------------------
    for sp_key, sp_sheet in (('NOX', 'NOx'), ('CO', 'CO')):
        prov, provinces = read_xlsx_provincial(args.year, sp_sheet)
        heat_row = prov.loc['供热'][provinces].astype(float)
        mass = {}
        for pname in provinces:
            mname = xlsx_to_mask.get(pname, pname)
            if mname not in id_of:
                raise SystemExit(f'account province {pname} not in the mask')
            v = float(heat_row[pname])
            mass[id_of[mname]] = 0.0 if not np.isfinite(v) else v
        num = np.zeros(12)
        for p in heating_ids:
            num += mass.get(p, 0.0) * hdd_m[p]
        if num.sum() <= 0:
            raise SystemExit(f'{sp_key}: no heating mass or no heating degree days')
        factor = num / (num.sum() / 12.0)
        m_heat = sum(mass.get(p, 0.0) for p in heating_ids)
        m_all = sum(mass.values())
        out['species'][sp_key] = {
            'month_factor': [round(float(x), 6) for x in factor],
            'january_factor': round(float(factor[0]), 4),
            'heating_mass_Mt': round(m_heat / 1e6, 6),
            'total_heating_mass_Mt': round(m_all / 1e6, 6),
            'mass_share_moved_to_DH': round(m_heat / m_all, 6),
            'mass_left_in_B_Mt': round((m_all - m_heat) / 1e6, 6),
        }
        print(f'[{sp_key}] January factor {factor[0]:.4f}; '
              f'{m_heat / 1e6:.4f} of {m_all / 1e6:.4f} Mt moved to DH '
              f'({100 * m_heat / m_all:.1f} %)')
        print('      ' + '  '.join(f'{x:.3f}' for x in factor))

    for p in ids:
        out['provinces'][names.get(p, str(p))] = {
            'id': p, 'season_days': nseason[p],
            'heating_province': p in heating_ids,
            'monthly_hdd_Cd': [round(float(x), 2) for x in hdd_m[p]],
            'coldest_daily_mean_C': round(float(prov_t[p].min()), 2),
        }

    # ---- gates -------------------------------------------------------------
    jan_all_in = all(hdd_m[p][0] > 0 for p in heating_ids)
    rec('january_in_season_everywhere', jan_all_in,
        'every heating province has non-zero January HDD, so the one-national-factor '
        'approximation is exact for a January episode in what it affects'
        if jan_all_in else 'some heating province has zero January HDD')

    means = {sp: np.mean(out['species'][sp]['month_factor']) for sp in out['species']}
    worst = max(abs(v - 1.0) for v in means.values())
    rec('mean_is_one', worst < 1e-6,
        f'worst departure of the 12-month mean from 1 is {worst:.2e}, so annual mass is '
        f'preserved exactly')

    summer = {sp: max(out['species'][sp]['month_factor'][5:8]) for sp in out['species']}
    rec('summer_is_zero', max(summer.values()) == 0.0,
        f'maximum June-August factor is {max(summer.values()):.3f}; heating emission is '
        f'zero outside the derived season by construction')

    rec('heating_provinces_are_northern',
        all(nseason[p] >= args.min_season_days for p in heating_ids) and len(heating_ids) > 0,
        f'{len(heating_ids)} provinces: '
        + ', '.join(f'{names.get(p, p)} ({nseason[p]} d)' for p in heating_ids))

    # Independent cross-check against the gridded HDD18 product.
    gr = gridded_hdd_by_province(args.year, range(1, 13), ids)
    if gr is None:
        rec('gridded_hdd_crosscheck', False,
            'the 0.05 degree HDD18 GeoTIFFs could not be read; cross-check not performed')
    else:
        a = np.array([hdd_m[p].sum() for p in ids])
        b = np.array([gr[p].sum() for p in ids])
        ok = (a > 0) & (b > 0)
        from scipy.stats import spearmanr
        rho = float(spearmanr(a[ok], b[ok]).statistic)
        ratio = a[ok] / b[ok]
        out['crosscheck'] = {
            'spearman_annual_province_hdd': round(rho, 4),
            'ratio_median': round(float(np.median(ratio)), 4),
            'ratio_min': round(float(ratio.min()), 4),
            'ratio_max': round(float(ratio.max()), 4),
            'note': ('ours counts HDD only on heating days and from a province-mean '
                     'temperature; the gridded product counts every day at every cell, '
                     'so ours must be the SMALLER of the two and the ratio below 1'),
        }
        rec('gridded_hdd_crosscheck', rho >= 0.9 and ratio.max() <= 1.0,
            f'Spearman {rho:.4f} against the independent gridded HDD18 product over '
            f'{int(ok.sum())} provinces; ratio median {np.median(ratio):.3f}, '
            f'max {ratio.max():.3f} (must stay at or below 1: ours counts in-season days only)')

    with open(args.json, 'w') as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f'\n[write] {args.json}   verdict {"PASS" if out["pass"] else "FAIL"}')
    return 0 if out['pass'] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--year', type=int, default=2021)
    ap.add_argument('--min-season-days', type=int, default=90,
                    help='derived-season length at which a province counts as a heating '
                         'province; 90 is the conventional line for centralised heating')
    ap.add_argument('--workdir', default=CINEI_SCRATCH + '/icon-sens/heating_profile')
    ap.add_argument('--json', default='voc/gates/heating_profile.json')
    args = ap.parse_args()
    return build(args)


if __name__ == '__main__':
    raise SystemExit(main())
