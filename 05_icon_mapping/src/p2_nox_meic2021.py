#!/usr/bin/env python
"""NOx at 0.05 degrees anchored on the MEIC v2 2021 provincial accounts.

**Prepared for a future run, not used by EMIS72.** Its purpose is to put NOx on
the same inventory and the same year as CO and the three VOC species, which are
all anchored to the MEIC v2 2021 provincial accounts. The NOx input EMIS72 uses
is the v4 primary product, anchored to CINEI v1.1 2020, because that is the only
year CINEI v1.1 reaches.

**Why this does not simply use the v4 accounts sensitivity variant.** That
variant exists (`anchored_005_*__sensitivity_meic_accounts.npz`, four sectors,
14.9527 Mt/yr) but it **omits district heating entirely**. Its own note in
`v4_00_grids.py` says so: "adding 供热 would inflate energy to 5.9 Tg and
silently redefine the sector. Where the gridded product puts heating is not
documented, so this variant leaves 供热 UNASSIGNED rather than guessing." The
omission is exactly 2.5991 Mt/yr, which is **14.8 percent of China's 2021 NOx**,
and it is winter-concentrated and northern, so for a January North China Plain
episode it is the worst possible thing to drop.

So this script re-anchors instead, following the ruling already applied to CO and
the VOC species: **district heating is folded into industry.** The result closes
on the full MEIC 2021 national total of 17.5518 Mt/yr rather than 14.9527.

**Shape from v4, magnitude from MEIC.** The spatial field is the v4 primary
anchored product, which is the XGBoost downscaling of CINEI v1.1 masked to China
and dasymetrically split to 0.05 degrees. Only its provincial MAGNITUDE is
replaced, per province and per sector, so the v4 downscaling is preserved and
the year and inventory of the totals change. This is the same recipe as the CO
product: shape from the best available field, magnitude from the 2021 accounts.

**Sectors with no MEIC anchor.** MEIC reports zero NOx for fertiliser and
livestock, and has no shipping subsector at all. Agriculture and shipping are
therefore written UNANCHORED, carrying their v4 primary values, exactly as the
CO and NMVOC products write biomass and shipping unanchored. They are labelled
as such in the file.

Runs through sbatch: it reads six 0.05 degree fields and the province mask.
Read-only on every input.
"""
# Source of the MEIC totals: MEIC v2 provincial accounts and MEIC gridded product, Tsinghua University, http://meicmodel.org.cn (Li et al., 2017, Natl. Sci. Rev., 4, 834-866; Zheng et al., 2018, Atmos. Chem. Phys., 18, 14095-14111).
from __future__ import annotations
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")

import argparse
import json
import os
import sys  # noqa: F401  (used by sys.exit and sys.path)

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '03_ml_xgboost', 'src'))
from v4.v4_common import (assert_grid_contract, axes05, cell_area_05,          # noqa: E402
                          province_01, province_05)
from p2_ablation import PROVINCE_REMAP, province_names                         # noqa: E402
from meic_voc_sanity import read_xlsx_provincial                               # noqa: E402

V4 = CINEI_WORK + '/cinei_v2.1/ddf_feature/outputs/v4'
YEAR = 2021
UNITS = 't yr-1 cell-1'
SEC_PER_YEAR = 365.25 * 86400.0
T_TO_KG = 1000.0
TOL = 1e-4

# v4 sector -> (GNFR, the MEIC-22 subsectors that anchor it). District heating,
# 供热, is inside industry, per the ruling of 2026-10-11 that put it in GNFR B
# for CO and the VOC species. The v4 accounts variant leaves it unassigned and
# that is the 2.5991 Mt/yr this product recovers.
# Source of the MEIC totals: MEIC v2 provincial accounts and MEIC gridded product, Tsinghua University, http://meicmodel.org.cn (Li et al., 2017, Natl. Sci. Rev., 4, 834-866; Zheng et al., 2018, Atmos. Chem. Phys., 18, 14095-14111).
ANCHORED = {
    'energy':         ('A', ['电力']),
    'industry':       ('B', ['供热', '工业锅炉', '水泥', '焦化', '钢铁', '石化化工',
                             '油气储运', '工业涂装', '印刷印染', '建筑涂料', '其他工业行业']),
    'residential':    ('C', ['民用燃煤', '民用生物质燃烧', '民用化学品使用', '其他民用源']),
    'transportation': ('F', ['汽油车', '柴油车', '摩托车', '非道路移动源']),
}
# No MEIC anchor exists for these: fertiliser and livestock NOx are zero in MEIC
# and there is no shipping subsector. Written unanchored, as CO and NMVOC write
# biomass and shipping.
UNANCHORED = {'agriculture': 'K', 'shipping': 'G'}
XLSX_TO_MASK = {'Inner Mongolia': 'Nei Mongol', 'Tibet': 'Xizang',
                'Ningxia': 'Ningxia Hui', 'Xinjiang': 'Xinjiang Uygur'}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=CINEI_WORK + '/voc_data/products/'
                                     'NOX_meic2021_005deg_v4shape.nc')
    ap.add_argument('--gate', default='voc/gates/nox_meic2021.json')
    args = ap.parse_args()
    g = {'out': args.out, 'anchor_year': YEAR, 'checks': {}, 'pass': True}

    def rec(name, ok, detail):
        g['checks'][name] = {'pass': bool(ok), 'detail': detail}
        g['pass'] &= bool(ok)
        print(f"  {'pass' if ok else 'FAIL'}  {name}: {detail}")

    assert_grid_contract()
    pid01 = province_01()
    pid05 = province_05(pid01)
    unit05 = pid05.copy()
    for src, dst in PROVINCE_REMAP.items():
        unit05[pid05 == src] = dst
    names = province_names()
    id_of = {v: k for k, v in names.items()}

    prov, provinces = read_xlsx_provincial(YEAR, 'NOx')
    acct = {}
    for sec, (_gl, subs) in ANCHORED.items():
        per = {}
        for pname in provinces:
            mname = XLSX_TO_MASK.get(pname, pname)
            if mname not in id_of:
                raise SystemExit(f'account province {pname} not in the mask')
            per[id_of[mname]] = float(prov.loc[subs][pname].sum(skipna=True))
        acct[sec] = per
    nat_acct = {s: sum(v.values()) for s, v in acct.items()}
    print('MEIC v2 2021 provincial NOx accounts, grouped with heating inside industry:')
    for s, v in nat_acct.items():
        print(f'  {s:<16}{v / 1e6:>9.4f} Mt')
    print(f'  {"sum":<16}{sum(nat_acct.values()) / 1e6:>9.4f} Mt')
    heat = float(prov.loc[['供热']].sum(skipna=True).sum())
    g['district_heating_recovered_Mt'] = round(heat / 1e6, 6)
    g['meic_2021_national_Mt'] = round(float(prov[provinces].sum().sum()) / 1e6, 6)

    # ---- re-anchor the v4 primary shape, per province and per sector --------
    fields, facts = {}, {}
    units_in_mask = sorted(int(p) for p in np.unique(unit05) if p > 0)
    for sec, (gl, _subs) in ANCHORED.items():
        shape = np.asarray(np.load(f'{V4}/anchored_005_{sec}.npz')['field'], dtype=np.float64)
        out = np.zeros_like(shape)
        closure, zero_acct, uniform = {}, [], []
        for p in units_in_mask:
            sel = unit05 == p
            T = acct[sec].get(p, 0.0)
            s = float(shape[sel].sum())
            if T <= 0:
                if s > 0:
                    zero_acct.append(p)
                continue
            if s > 0:
                out[sel] = shape[sel] * (T / s)
            else:
                n = int(sel.sum())
                out[sel] = T / n
                uniform.append(p)
            closure[p] = float(out[sel].sum()) / T - 1
        fields[gl] = out
        facts[sec] = {'gnfr': gl, 'account_Mt': nat_acct[sec] / 1e6,
                      'product_Mt': float(out.sum()) / 1e6,
                      'v4_primary_Mt': float(shape.sum()) / 1e6,
                      'rel_diff': float(out.sum()) / nat_acct[sec] - 1,
                      'max_abs_province_rel_diff': max((abs(v) for v in closure.values()),
                                                       default=0.0),
                      'provinces_with_zero_account': zero_acct,
                      'provinces_filled_uniformly': uniform}
        print(f'  anchor {sec:<16} account {nat_acct[sec] / 1e6:7.4f} Mt  product '
              f'{out.sum() / 1e6:7.4f} Mt  rel {facts[sec]["rel_diff"]:+.2e}  '
              f'max prov {facts[sec]["max_abs_province_rel_diff"]:.1e}  '
              f'(v4 primary was {shape.sum() / 1e6:.4f})')
    for sec, gl in UNANCHORED.items():
        shape = np.asarray(np.load(f'{V4}/anchored_005_{sec}.npz')['field'], dtype=np.float64)
        fields[gl] = shape
        facts[sec] = {'gnfr': gl, 'anchored': False,
                      'product_Mt': float(shape.sum()) / 1e6,
                      'note': 'no MEIC anchor exists; carries its v4 primary CINEI v1.1 2020 value'}
        print(f'  unanch {sec:<16} {shape.sum() / 1e6:7.4f} Mt, v4 primary value, GNFR {gl}')

    worst = max(abs(facts[s]['rel_diff']) for s in ANCHORED)
    rec('closure_national', worst <= TOL,
        f'worst sector relative difference {worst:.2e} against the 2021 accounts')
    worstp = max(facts[s]['max_abs_province_rel_diff'] for s in ANCHORED)
    rec('closure_provincial', worstp <= 1e-9,
        f'worst province relative difference {worstp:.2e}, i.e. ratio 1.0000 per '
        f'province-sector')
    # The v4 accounts variant's industry total, which excludes heating, is
    # recomputed here rather than quoted, so the comparison cannot go stale.
    v4_ind = float(prov.loc[[s for s in ANCHORED['industry'][1] if s != '供热']]
                   .sum(skipna=True).sum())
    rec('district_heating_included', abs(nat_acct['industry'] - v4_ind - heat) < 1.0,
        f'industry carries {nat_acct["industry"] / 1e6:.4f} Mt, of which {heat / 1e6:.4f} Mt is '
        f'district heating. Without it industry would be {v4_ind / 1e6:.4f} Mt, which is what '
        f'the v4 accounts sensitivity variant uses; the omission is '
        f'{100 * heat / g["meic_2021_national_Mt"] / 1e6:.1f} percent of China 2021 NOx')
    anch_tot = sum(facts[s]['product_Mt'] for s in ANCHORED)
    rec('matches_meic_national', abs(anch_tot / (g['meic_2021_national_Mt']) - 1) <= TOL,
        f'the four anchored sectors sum to {anch_tot:.4f} Mt against MEIC 2021 national '
        f'{g["meic_2021_national_Mt"]:.4f} Mt; agriculture is zero in MEIC so the two agree')
    allneg = min(float(fields[gl].min()) for gl in fields)
    rec('no_negative', allneg >= 0.0, f'minimum {allneg:.3e}')
    out_of_china = sum(float(fields[gl][pid05 == 0].sum()) for gl in fields)
    rec('china_only', out_of_china == 0.0,
        f'{out_of_china:.3e} t outside the province mask; this product is China-only, '
        f'consistently with the CO and NMVOC products')

    # ---- write -------------------------------------------------------------
    lon, lat = axes05()
    area = cell_area_05()
    ds = xr.Dataset(coords={'lat': lat, 'lon': lon})
    ds['lat'].attrs = {'units': 'degrees_north'}
    ds['lon'].attrs = {'units': 'degrees_east'}
    for gl in sorted(fields):
        ds[f'NOx_{gl}'] = (('lat', 'lon'), fields[gl].astype(np.float32))
        sec = next(s for s in facts if facts[s]['gnfr'] == gl)
        at = {'units': UNITS, 'long_name': f'anthropogenic NOx as NO2, GNFR {gl}',
              'v4_sector': sec,
              'shape_source': f'{V4}/anchored_005_{sec}.npz, the v4 primary anchored field '
                              f'(XGBoost downscaling of CINEI v1.1, China-masked)'}
        if sec in ANCHORED:
            at['anchoring'] = (f'provincial shape-normalisation to the {YEAR} MEIC v2 provincial '
                               f'NOx accounts, ratio 1.0000 per province-sector')
            at['subsectors'] = ', '.join(ANCHORED[sec][1])
            if sec == 'industry':
                # Source of the MEIC totals: MEIC v2 provincial accounts and MEIC gridded product, Tsinghua University, http://meicmodel.org.cn (Li et al., 2017, Natl. Sci. Rev., 4, 834-866; Zheng et al., 2018, Atmos. Chem. Phys., 18, 14095-14111).
                at['district_heating'] = ('供热 is INCLUDED here, 2.5991 Mt/yr. The v4 accounts '
                                          'sensitivity variant leaves it unassigned, which drops '
                                          '14.8 percent of China 2021 NOx and is winter-'
                                          'concentrated and northern.')
        else:
            at['anchoring'] = ('NOT ANCHORED: MEIC reports zero NOx for fertiliser and livestock '
                               'and has no shipping subsector. Carries the v4 primary CINEI v1.1 '
                               '2020 value, as the CO and NMVOC products carry biomass and '
                               'shipping unanchored.')
        ds[f'NOx_{gl}'].attrs = at
    tot = sum(fields[ANCHORED[s][0]] for s in ANCHORED)
    ds['NOx_anchored_total'] = (('lat', 'lon'), tot.astype(np.float32))
    ds['NOx_anchored_total'].attrs = {'units': UNITS, 'excludes': 'GNFR G and K'}
    ds['NOx_anchored_total_flux'] = (('lat', 'lon'),
                                     (tot * T_TO_KG / area / SEC_PER_YEAR).astype(np.float32))
    ds['NOx_anchored_total_flux'].attrs = {'units': 'kg m-2 s-1'}
    ds['cell_area'] = (('lat', 'lon'), area.astype(np.float32))
    ds['province_id'] = (('lat', 'lon'), pid05.astype(np.int16))
    ds.attrs = {
        'title': f'NOx as NO2, 0.05 deg, v4 shape anchored on the MEIC v2 {YEAR} provincial '
                 f'accounts',
        'status': 'PREPARED FOR A FUTURE RUN, NOT USED BY EMIS72',
        'purpose': 'put NOx on the same inventory and year as CO and the three VOC species, '
                   'all of which are anchored to the MEIC v2 2021 provincial accounts',
        'shape_source': 'v4 primary anchored fields, XGBoost downscaling of CINEI v1.1 2020, '
                        'China-masked',
        'anchor_source': CINEI_EMISSION_DATA + f'/meic/v2_csv/{YEAR}.xlsx, sheet NOx, '
                         f'Annual total rows, tons',
        # Source of the MEIC totals: MEIC v2 provincial accounts and MEIC gridded product, Tsinghua University, http://meicmodel.org.cn (Li et al., 2017, Natl. Sci. Rev., 4, 834-866; Zheng et al., 2018, Atmos. Chem. Phys., 18, 14095-14111).
        'district_heating': 'INCLUDED in GNFR B, 2.5991 Mt/yr. The v4 accounts sensitivity '
                            'variant omits it; see the module docstring.',
        'unanchored_gnfr': 'G shipping and K agriculture: no MEIC subsector exists',
        'china_only': 'yes, consistently with the CO and NMVOC products',
        'generator': 'icon-sens/voc/src/p2_nox_meic2021.py',
        'Conventions': 'CF-1.8',
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ds.to_netcdf(args.out, encoding={v: {'zlib': True, 'complevel': 4} for v in ds.data_vars})
    ds.close()
    print(f'\n[write] {args.out}')
    g['sectors'] = facts
    g['anchored_total_Mt'] = round(anch_tot, 6)
    g['grand_total_Mt'] = round(anch_tot + sum(facts[s]['product_Mt'] for s in UNANCHORED), 6)
    os.makedirs(os.path.dirname(args.gate) or '.', exist_ok=True)
    with open(args.gate, 'w') as f:
        json.dump(g, f, indent=1, ensure_ascii=False)
    print(f"  NOX MEIC2021 GATE: {'PASS' if g['pass'] else 'FAIL'} -> {args.gate}")
    return 0 if g['pass'] else 2


if __name__ == '__main__':
    sys.exit(main())
