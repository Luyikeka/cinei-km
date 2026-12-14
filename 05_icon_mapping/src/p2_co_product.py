#!/usr/bin/env python
"""Anchored CO product at 0.05 degrees for 2021, through the v4 serve path.

Same machinery as the NMVOC product (`p2_v4_product.py`) with one deliberate
omission and one substitution.

**No XGBoost.** The NMVOC path trains a gradient-boosted model to downscale the
MEIC 0.1 degree shape before splitting. There is no CO model and none is built:
the ruling of 2026-10-11 is "no new XGBoost model, no CO-specific DDf". So the
0.1 degree shape is the MEIC gridded CO field itself, and the only downscaling
is the within-cell split by the v4 weight layers, which is shared with NOx and
NMVOC and is species-independent by construction. The consequence is stated in
the product metadata: **the CO field has no learned sub-0.1-degree structure of
its own**, where the NMVOC field does.

**MEIC CO, not MEIC NMVOC.** The shape comes from `CO_0.1x0.1.nc`, summed over
its twelve months, so it is CO's own spatial distribution and not a proxy taken
from another species.

Everything else is the shared path: the same China and province masks, the same
weight chains with the same fallback census, the same provincial anchoring to
ratio 1.0000 per province-sector, the same `t yr-1 cell-1` units, the same
treatment of BIOMASS and SHIPPING as written-but-unanchored, and the same
`weight_validation` attributes. Two CO-specific caveats are added to sectors F
and B where the shared weight layer is known to be a worse proxy for CO than it
is for NOx.

Reads ~150 MB of gridded input and the 0.05 degree feature layers, so it runs
through sbatch (CLAUDE.md hard rule 1). Read-only on every input.
"""
from __future__ import annotations
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")

import argparse
import json
import os
import sys
import time

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '03_ml_xgboost', 'src'))
from v4.v4_common import (H1, W1, H5, W5, assert_grid_contract, axes05,      # noqa: E402
                          cell_area_05, province_01, province_05, to01)
from p2_ablation import PROVINCE_REMAP, province_names                       # noqa: E402
from p2_v4_product import (GROUPS, SECTORS, UNANCHORED, accounts_for, anchor,  # noqa: E402
                           split_05, SEC_PER_YEAR, T_TO_KG, TOL_NATIONAL, UNITS)

MEIC_CO = CINEI_EMISSION_DATA + '/meic/MEIC0.1/CO_0.1x0.1.nc'
MEIC_YEAR = 2017
YEAR = 2021

# Sector-specific caveats for CO. The weight layers were chosen for NOx and
# validated only for sector A; for CO two of them are demonstrably worse proxies
# than they are for NOx, and saying so in the file is cheaper than discovering
# it from a map later.
CO_CAVEAT = {
    'TRANSPORTATION':
        'CO-SPECIFIC CAVEAT: the road-density weight layer reflects the road network, which is '
        'dominated by diesel freight corridors, while CO from transport is dominated by '
        'cold-start and low-load GASOLINE vehicles in urban cores. The weight layer therefore '
        'spreads CO along intercity corridors where it should concentrate in cities. For NOx the '
        'same layer is roughly right, because diesel is the NOx source. Not quantified.',
    'INDUSTRY':
        'CO-SPECIFIC CAVEAT: the second rung of this weight chain is night-time lights '
        '(BlackMarble), chosen as an economic-activity proxy. CO from industry is dominated by '
        # Source of the MEIC totals: MEIC v2 provincial accounts and MEIC gridded product, Tsinghua University, http://meicmodel.org.cn (Li et al., 2017, Natl. Sci. Rev., 4, 834-866; Zheng et al., 2018, Atmos. Chem. Phys., 18, 14095-14111).
        'iron and steel (15.2 of 40.4 Mt in the 2021 accounts) and coking, which are not '
        'necessarily the brightest industrial sites at night and may be sited away from the lit '
        'urban core. Not quantified.',
}


def meic_co_01(pid01):
    """MEIC 2017 gridded CO, annual tons per 0.1 cell, masked to China.

    Returned as (H1, W1) per sector plus the flattened China-masked totals that
    the unanchored sectors are scaled to. Masking happens HERE, before the split
    and before anchoring, matching the NMVOC path.
    """
    ds = xr.open_dataset(MEIC_CO, mask_and_scale=False)
    lat = ds.lat.values.astype(float)
    descending = lat[1] < lat[0]
    inside = pid01 > 0
    preds, grid_totals, raw = {}, {}, {}
    for sec in SECTORS:
        v = ds[f'CO_{sec}'].values.astype(np.float64)
        a = np.nan_to_num(v, nan=0.0).sum(axis=0)
        a = a if descending else a[::-1, :]
        assert a.shape == (H1, W1), f'CO_{sec}: got {a.shape}, expected {(H1, W1)}'
        raw[sec] = float(a.sum())
        preds[sec] = np.where(inside, a, 0.0)
        grid_totals[sec] = float(preds[sec].sum())
    ds.close()
    print(f'[shape] MEIC {MEIC_YEAR} gridded CO, {len(SECTORS)} sectors, '
          f'lat {"descending" if descending else "ascending, flipped"}')
    for sec in SECTORS:
        kept = 100 * grid_totals[sec] / raw[sec] if raw[sec] > 0 else float("nan")
        print(f'  {sec:<16} global {raw[sec] / 1e6:8.4f} Mt  inside the China mask '
              f'{grid_totals[sec] / 1e6:8.4f} Mt  ({kept:5.1f} %)')
    return preds, grid_totals, raw


def write_product(path, anch, census, facts, accounts, grid_raw, pid05, dry):
    lon, lat = axes05()
    area = cell_area_05()
    ds = xr.Dataset(coords={'lat': lat, 'lon': lon})
    ds['lat'].attrs = {'units': 'degrees_north', 'standard_name': 'latitude'}
    ds['lon'].attrs = {'units': 'degrees_east', 'standard_name': 'longitude'}
    anchored_secs = [s for g in GROUPS for s in GROUPS[g]]
    for sec in SECTORS:
        f = anch[sec]
        is_anch = sec in anchored_secs
        ds[f'CO_{sec}'] = (('lat', 'lon'), f.astype(np.float32))
        at = dict(
            long_name=f'anthropogenic CO emissions, MEIC gridded sector {sec}',
            units=UNITS,
            shape_source=f'{MEIC_CO}, 12 months summed, product year label {YEAR}',
            shape_year=MEIC_YEAR,
            downscaling='within-0.1-cell split by the v4 weight chain only; NO statistical '
                        'downscaling of the 0.1 degree field itself, so this product has no '
                        'learned sub-0.1-degree structure (unlike the NMVOC product)',
            weight_chain=', '.join(census[sec]['weight_chain']),
            uniform_mass_fraction=census[sec]['uniform_mass_fraction'],
            weight_validation='NOT VALIDATED for CO: the weight layers were selected on NOx '
                              'evidence and only sector A has a point-source truth set (v4 test '
                              '6b). A high informed fraction claims proxy COVERAGE, not accuracy.',
        )
        if is_anch:
            at['anchoring'] = (f'provincial shape-normalisation to the {YEAR} MEIC provincial CO '
                               f'accounts, sheet CO of ${CINEI_EMISSION_DATA}/meic/v2_csv/{YEAR}.xlsx, '
                               f'via the sector crosswalk of voc/notes/p2_evaluation_protocol.md '
                               f'section 7; ratio 1.0000 per province-sector by construction')
        else:
            at['anchoring'] = ('NOT ANCHORED: MEIC provincial accounts have no subsector for this '
                               'sector, so it is scaled to the MEIC 0.1 degree China-mask total '
                               'and written for completeness. Reported, not anchored, not scored, '
                               'exactly as the NMVOC product treats it.')
        if sec in CO_CAVEAT:
            at['caveat_co'] = CO_CAVEAT[sec]
        ds[f'CO_{sec}'].attrs = at

    tot = sum(anch[s] for s in anchored_secs)
    ds['CO_anchored_total'] = (('lat', 'lon'), tot.astype(np.float32))
    ds['CO_anchored_total'].attrs = dict(
        long_name='CO, sum of the account-anchored sectors only', units=UNITS,
        excludes=', '.join(UNANCHORED))
    flux = tot * T_TO_KG / area / SEC_PER_YEAR
    ds['CO_anchored_total_flux'] = (('lat', 'lon'), flux.astype(np.float32))
    ds['CO_anchored_total_flux'].attrs = dict(
        long_name='CO emission flux, account-anchored sectors', units='kg m-2 s-1')
    ds['cell_area'] = (('lat', 'lon'), area.astype(np.float32))
    ds['cell_area'].attrs = dict(long_name='spherical cell area', units='m2')
    ds['province_id'] = (('lat', 'lon'), pid05.astype(np.int16))
    ds['province_id'].attrs = dict(long_name='province mask unit id, 0 outside China')

    ds.attrs = dict(
        title=f'CINEI VOC line, anthropogenic CO 0.05 deg, product year {YEAR} (v4 serve path)',
        summary='MEIC 0.1 degree gridded CO shape, masked to China, split within each 0.1 cell '
                'by the shared v4 weight layers, then shape-normalised per province and sector '
                f'to the {YEAR} MEIC provincial CO accounts.',
        anchor_source=CINEI_EMISSION_DATA + f'/meic/v2_csv/{YEAR}.xlsx, sheet CO, '
                      f'Annual total rows, tons',
        anchor_year=YEAR,
        shape_source=MEIC_CO,
        shape_year=MEIC_YEAR,
        shape_year_evidence='the annual sums of NOx_0.1x0.1.nc in the same directory are '
                            'bit-identical, sector by sector, to NOx_annual_2017_0.1deg.nc, '
                            'which names its year',
        year_mismatch_note=f'the SHAPE is {MEIC_YEAR} and the MAGNITUDE is {YEAR}. Only the '
                           f'normalised shape is taken from the gridded file, so its 28 percent '
                           f'all-sector offset against the {YEAR} accounts does not propagate: '
                           f'the provincial totals are exactly the {YEAR} accounts, to 1e-16.',
        no_xgboost='DELIBERATE: no CO statistical model and no CO-specific DDf were built, per '
                   'the ruling of 2026-10-11. The 0.1 degree field is MEIC as published.',
        provenance_note='total mass CO, a single species; no speciation step applies',
        generator='icon-sens/voc/src/p2_co_product.py',
        dry_run='yes' if dry else 'no',
        Conventions='CF-1.8',
    )
    enc = {v: {'zlib': True, 'complevel': 4} for v in ds.data_vars}
    ds.to_netcdf(path, encoding=enc)
    ds.close()
    print(f'[write] {path}')
    return path


def gate_product(path, accounts, facts, census, grid_raw, pid05):
    """Closure gate: the product must reproduce the accounts, nationally and per province."""
    g = {'path': path, 'anchor_year': YEAR, 'shape_year': MEIC_YEAR,
         'checks': {}, 'pass': True}
    ds = xr.open_dataset(path)

    def rec(name, passed, detail):
        g['checks'][name] = {'pass': bool(passed), 'detail': detail}
        g['pass'] &= bool(passed)
        print(f"  {'pass' if passed else 'FAIL'}  {name}: {detail}")

    for grp, secs in GROUPS.items():
        f = facts['groups'][grp]
        rec(f'closure_national_{grp}',
            abs(f['rel_diff']) <= TOL_NATIONAL,
            f"account {f['account_t'] / 1e6:.4f} Mt, product {f['product_t'] / 1e6:.4f} Mt, "
            f"relative {f['rel_diff']:+.3e} (tolerance {TOL_NATIONAL:g})")
        rec(f'closure_provincial_{grp}',
            f['max_abs_province_rel_diff'] <= 1e-9,
            f"worst province relative difference {f['max_abs_province_rel_diff']:.2e}, "
            f"i.e. ratio 1.0000 per province-sector")
    rec('split_conservative_after_anchoring', facts['split_conservative_after_anchoring'],
        'aggregating the anchored 0.05 field back to 0.1 reproduces the input shape '
        'per province, so the split moved mass only within parent cells')
    rec('no_mask_unit_without_account', not facts['units_in_mask_without_account'],
        f"mask units lacking an account: {facts['units_in_mask_without_account'] or 'none'}")

    tot = ds['CO_anchored_total'].values.astype(np.float64)
    rec('no_negative', float(tot.min()) >= 0.0, f'minimum anchored total {float(tot.min()):.3e} t')
    rec('zero_outside_china', float(tot[ds['province_id'].values == 0].sum()) == 0.0,
        'every cell outside the province mask is exactly zero')
    nat = float(tot.sum())
    acct = sum(sum(accounts[grp].values()) for grp in GROUPS)
    rec('national_total_matches_accounts', abs(nat / acct - 1) <= TOL_NATIONAL,
        f'product {nat / 1e6:.4f} Mt against accounts {acct / 1e6:.4f} Mt, '
        f'relative {nat / acct - 1:+.3e}')

    flux = ds['CO_anchored_total_flux'].values.astype(np.float64)
    area = ds['cell_area'].values.astype(np.float64)
    back = float((flux * area * SEC_PER_YEAR / T_TO_KG).sum())
    rec('flux_roundtrip', abs(back / nat - 1) <= 1e-5,
        f'flux x area x year reproduces {back / 1e6:.4f} Mt against {nat / 1e6:.4f} Mt, '
        f'relative {back / nat - 1:+.2e}')

    g['unanchored'] = facts['unanchored']
    g['uniform_mass_fraction'] = {s: census[s]['uniform_mass_fraction'] for s in SECTORS}
    g['grid_global_vs_masked_Mt'] = {s: round(grid_raw[s] / 1e6, 6) for s in SECTORS}
    ds.close()
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--product-dir', default=CINEI_WORK + '/voc_data/products')
    ap.add_argument('--gate-dir', default='voc/gates')
    ap.add_argument('--dry-run', action='store_true',
                    help='write to a _dryrun name; the computation is identical, since '
                         'there is no model to shorten')
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.product_dir, exist_ok=True)
    os.makedirs(args.gate_dir, exist_ok=True)
    print(f'CO product, anchor year {YEAR}, shape year {MEIC_YEAR}, dry_run={args.dry_run}')

    assert_grid_contract()
    pid01 = province_01()
    pid05 = province_05(pid01)
    names = province_names()

    preds, grid_totals, grid_raw = meic_co_01(pid01)
    fields, census = split_05(preds)
    accounts = accounts_for(YEAR, names, species='CO')
    anch, facts = anchor(fields, preds, accounts, pid05, pid01, grid_totals)

    tag = f'CO_cinei_005deg_{YEAR}_v4' + ('_dryrun' if args.dry_run else '') + '.nc'
    path = os.path.join(args.product_dir, tag)
    write_product(path, anch, census, facts, accounts, grid_raw, pid05, args.dry_run)
    gate = gate_product(path, accounts, facts, census, grid_raw, pid05)
    gp = os.path.join(args.gate_dir, 'co_v4_2021' + ('_dryrun' if args.dry_run else '') + '.json')
    with open(gp, 'w') as f:
        json.dump(gate, f, indent=1, ensure_ascii=False)
    print(f"\n  CO PRODUCT GATE: {'PASS' if gate['pass'] else 'FAIL'} -> {gp}")
    print(f'  TOTAL {time.time() - t0:.0f}s')
    return 0 if gate['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
