#!/usr/bin/env python
"""Split district heating out of industry, in the finished 0.05 degree products.

WHY THIS IS A POST-PROCESSING STEP AND NOT A CHANGE TO THE TWO BUILDERS

Both products already close on the MEIC v2 2021 provincial accounts at ratio
1.0000 per province-sector, and 供热 is a SUBSECTOR ROW of those same accounts.
So the split can be done exactly, after the fact, by moving a per-province
fraction of the industry field into a new field:

    frac_p   = heat_p / (provincial total of the industry field)
    DH_p     = B_p * frac_p
    B_p      = B_p * (1 - frac_p)

That construction has three properties worth having, none of which a rewrite of
`p2_nox_meic2021.py` and `p2_co_product.py` would give more cheaply:

  * the provincial total of DH equals the accounts' 供热 row EXACTLY, by
    construction rather than by a second anchoring pass;
  * B + DH is unchanged cell by cell, so the provincial closure, the mass
    conservation between 0.1 and 0.05, and every number already gated on the
    two products survive untouched;
  * neither builder's logic is modified, so nothing that EMIS72 read can move.

WHICH PROVINCES ARE SPLIT, AND THE FINDING BEHIND IT

MEIC reports non-zero 供热 in 30 of 31 provinces, Hainan and Guangdong included.
MEIC's 供热 is therefore NOT purely winter space heating: outside the heating
zone it is year-round industrial and commercial heat supply, which has no
heating season. Carrying all of it on a winter profile would be wrong in the
opposite direction from the near-flat profile it replaces.

So only the provinces that `heating_profile.py` found to have a real heating
season are split. Their 供热 moves to GNFR DH and takes the HDD-derived winter
profile. Everywhere else 供热 stays in GNFR B on industry's profile, which is
where it already was. **No mass is deleted and no province's accounted total
changes.** The share actually moved is recorded in the gate.

THE SPATIAL FIELD IS INDUSTRY'S, DELIBERATELY

Heating keeps industry's within-province distribution. Giving it its own weight
layer, population-weighted or heating-network-weighted, is a second change with
its own evidence burden and no truth set to validate it; the point of this one
is the TIME profile. Carrying the same spatial shape makes the change
single-factor and readable.
"""
from __future__ import annotations
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")

import argparse
import json
import os
import sys

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '03_ml_xgboost', 'src'))

PRODUCTS = {
    'NOX': {
        'src': CINEI_WORK + '/voc_data/products/NOX_meic2021_005deg_v4shape.nc',
        'dst': CINEI_WORK + '/voc_data/products/NOX_meic2021_dh_005deg_v4shape.nc',
        'industry_var': 'NOx_B', 'dh_var': 'NOx_DH', 'sheet': 'NOx',
        'total_var': 'NOx_anchored_total',
    },
    'CO': {
        'src': CINEI_WORK + '/voc_data/products/CO_cinei_005deg_2021_v4.nc',
        'dst': CINEI_WORK + '/voc_data/products/CO_cinei_005deg_2021_v4_dh.nc',
        'industry_var': 'CO_INDUSTRY', 'dh_var': 'CO_DISTRICTHEATING', 'sheet': 'CO',
        'total_var': 'CO_anchored_total',
    },
}
YEAR = 2021
XLSX_TO_MASK = {'Inner Mongolia': 'Nei Mongol', 'Tibet': 'Xizang',
                'Ningxia': 'Ningxia Hui', 'Xinjiang': 'Xinjiang Uygur'}
TOL = 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--heating-json', default='voc/gates/heating_profile.json')
    ap.add_argument('--gate', default='voc/gates/district_heating_split.json')
    ap.add_argument('--species', default='NOX,CO')
    args = ap.parse_args()

    from meic_voc_sanity import read_xlsx_provincial
    from heating_profile import province_names

    with open(args.heating_json) as fh:
        hp = json.load(fh)
    if not hp.get('pass'):
        raise SystemExit(f'{args.heating_json} did not pass; refusing to split')
    heating_names = [k for k, v in hp['provinces'].items() if v['heating_province']]
    names = province_names()
    id_of = {v: k for k, v in names.items()}
    heating_ids = {id_of[n] for n in heating_names if n in id_of}
    print(f'[season] {len(heating_ids)} heating provinces: {sorted(heating_names)}')

    g = {'heating_profile': args.heating_json,
         'heating_provinces': sorted(heating_names),
         'rule': ('供热 moves to GNFR DH only in provinces with a derived heating season; '
                  'elsewhere it stays in GNFR B, where it already was'),
         'species': {}, 'checks': {}, 'pass': True}

    def rec(name, ok, detail):
        g['checks'][name] = {'pass': bool(ok), 'detail': detail}
        g['pass'] &= bool(ok)
        print(f"  {'pass' if ok else 'FAIL'}  {name}: {detail}")

    for sp in args.species.split(','):
        cfg = PRODUCTS[sp]
        print(f'\n=== {sp}: {os.path.basename(cfg["src"])}')
        ds = xr.open_dataset(cfg['src'])
        ind = np.asarray(ds[cfg['industry_var']].values, dtype=np.float64)
        pid = np.asarray(ds['province_id'].values, dtype=np.int32)

        prov, provinces = read_xlsx_provincial(YEAR, cfg['sheet'])
        row = prov.loc['供热'][provinces].astype(float)
        heat = {}
        for pname in provinces:
            mname = XLSX_TO_MASK.get(pname, pname)
            v = float(row[pname])
            heat[id_of[mname]] = 0.0 if not np.isfinite(v) else v

        dh = np.zeros_like(ind)
        newind = ind.copy()
        moved, short = 0.0, []
        per_prov = {}
        for p in sorted(heating_ids):
            m = heat.get(p, 0.0)
            if m <= 0:
                continue
            sel = pid == p
            tot = float(ind[sel].sum())
            if tot <= 0:
                short.append(names.get(p, str(p)))
                continue
            frac = m / tot
            if frac > 1.0:
                short.append(names.get(p, str(p)))
                continue
            dh[sel] = ind[sel] * frac
            newind[sel] = ind[sel] * (1.0 - frac)
            moved += m
            per_prov[names.get(p, str(p))] = {
                'heating_t': round(m, 3), 'industry_field_t': round(tot, 3),
                'fraction_moved': round(frac, 6)}

        all_heat = sum(heat.values())
        g['species'][sp] = {
            'source': cfg['src'], 'product': cfg['dst'],
            'industry_var': cfg['industry_var'], 'dh_var': cfg['dh_var'],
            'moved_Mt': round(moved / 1e6, 6),
            'total_heating_account_Mt': round(all_heat / 1e6, 6),
            'share_moved': round(moved / all_heat, 6),
            'left_in_B_Mt': round((all_heat - moved) / 1e6, 6),
            'industry_before_Mt': round(float(ind.sum()) / 1e6, 6),
            'industry_after_Mt': round(float(newind.sum()) / 1e6, 6),
            'dh_Mt': round(float(dh.sum()) / 1e6, 6),
            'per_province': per_prov,
        }
        print(f'  moved {moved / 1e6:.4f} of {all_heat / 1e6:.4f} Mt 供热 to DH '
              f'({100 * moved / all_heat:.1f} %); industry '
              f'{ind.sum() / 1e6:.4f} -> {newind.sum() / 1e6:.4f} Mt')

        rec(f'{sp}_no_province_short', not short,
            'every heating province had enough industry mass to carry its 供热'
            if not short else f'industry field too small in {short}')
        resid = float(np.abs(newind + dh - ind).max())
        rec(f'{sp}_sum_unchanged', resid <= TOL * max(1.0, float(ind.max())),
            f'max |B_new + DH - B_old| = {resid:.3e} t per cell, so the split moved no '
            f'mass between cells and changed no provincial total')
        worst = 0.0
        for p in sorted(heating_ids):
            m = heat.get(p, 0.0)
            if m <= 0 or names.get(p, str(p)) not in per_prov:
                continue
            got = float(dh[pid == p].sum())
            worst = max(worst, abs(got / m - 1.0))
        rec(f'{sp}_dh_closes_on_accounts', worst <= 1e-9,
            f'worst province relative difference between the DH field and the accounts 供热 '
            f'row is {worst:.2e}, i.e. ratio 1.0000 per province')
        rec(f'{sp}_no_negative', float(newind.min()) >= 0.0 and float(dh.min()) >= 0.0,
            f'minimum industry {newind.min():.3e}, minimum DH {dh.min():.3e}')
        out_of_china = float(dh[pid == 0].sum())
        rec(f'{sp}_china_only', out_of_china == 0.0,
            f'{out_of_china:.3e} t of DH outside the province mask')

        ds[cfg['industry_var']].values = newind.astype(np.float32)
        a = dict(ds[cfg['industry_var']].attrs)
        a['district_heating'] = (f'供热 REMOVED to {cfg["dh_var"]} in the {len(per_prov)} '
                                 f'provinces with a derived heating season; 供热 in the other '
                                 f'provinces REMAINS here, because MEIC reports it in 30 of 31 '
                                 f'provinces and outside the heating zone it is year-round '
                                 f'industrial heat supply with no season')
        ds[cfg['industry_var']].attrs = a
        ds[cfg['dh_var']] = (('lat', 'lon'), dh.astype(np.float32))
        ds[cfg['dh_var']].attrs = {
            'units': 't yr-1 cell-1',
            'long_name': f'{sp} emissions, district heating (供热), GNFR DH',
            'gnfr': 'DH',
            'anchoring': (f'the 供热 row of the MEIC v2 {YEAR} provincial accounts, exactly, '
                          f'ratio 1.0000 per province'),
            'spatial_shape': (f'{cfg["industry_var"]}, deliberately: heating keeps industry\'s '
                              f'within-province distribution so that the change is the TIME '
                              f'profile alone'),
            'temporal_profile': ('GNFR_DH_*, heating degree days within the derived heating '
                                 'season; see voc/gates/heating_profile.json. DERIVED, NOT '
                                 'VALIDATED AGAINST OBSERVATION'),
            'provinces': ', '.join(sorted(per_prov)),
        }
        ds.attrs['district_heating_split'] = (
            f'供热 split out of {cfg["industry_var"]} into {cfg["dh_var"]} for the '
            f'{len(per_prov)} provinces with a derived heating season, '
            f'{moved / 1e6:.4f} of {all_heat / 1e6:.4f} Mt. B + DH is unchanged cell by cell.')
        os.makedirs(os.path.dirname(cfg['dst']), exist_ok=True)
        if os.path.exists(cfg['dst']):
            os.remove(cfg['dst'])
        ds.to_netcdf(cfg['dst'])
        ds.close()
        print(f'  [write] {cfg["dst"]}')

    with open(args.gate, 'w') as fh:
        json.dump(g, fh, indent=1, ensure_ascii=False)
    print(f'\n[gate] {args.gate}   verdict {"PASS" if g["pass"] else "FAIL"}')
    return 0 if g['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
