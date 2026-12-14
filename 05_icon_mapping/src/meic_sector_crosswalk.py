"""
VOC line, P2 anchoring: sector crosswalk, gridded target vs provincial accounts
==============================================================================
The MEIC 0.1 deg gridded VOC target (${CINEI_EMISSION_DATA}/meic/MEIC0.1/
VOC_0.1x0.1.nc) carries eight sector variables, among them SOLVENT, BIOMASS
and SHIPPING. The MEIC provincial accounts (v2_csv/<year>.xlsx, sheet VOC)
carry 22 subsectors that the 'Definition of Sectors' sheet maps onto five
sectors, none of them a solvent sector. Anchoring (v4 pillar ii) needs one
provincial total per gridded sector group, so the two sector systems must be
crosswalked, and the crosswalk must be verified, not trusted.

Crosswalk used for anchoring (written into voc/notes/p2_evaluation_protocol.md
as the dated addendum of 2026-09-12):

  POWER              <- Power
  INDUSTRY+SOLVENT   <- the 11 MEIC-22 industry subsectors (Heating ...
                        Other industries), anchored as ONE group, exactly as
                        the NOx line does (ddf_feature/src/ablation_ddf.py,
                        SECTOR_MAP 'industry': ['INDUSTRY', 'SOLVENT'])
  RESIDENTIAL        <- the 4 residential subsectors, including Domestic
                        solvent use
  TRANSPORTATION     <- the 4 transportation subsectors
  AGRICULTURE        <- Fertilizer, Livestock (zero for VOC in both sources)
  BIOMASS            no account subsector: its monthly cycle peaks in April
                     and October (open burning), so it is NOT residential
                     biofuel; reported, not anchored, not scored
  SHIPPING           no account subsector (Off-road mobile source stays in
                     TRANSPORTATION); reported, not anchored, not scored

Three checks, all on 2021:
  1. every account subsector is used exactly once;
  2. per province, the crosswalked group totals sum to the account's own
     all-sector row, and nationally each group reproduces the national CSV;
  3. the gridded national total per group is compared to the crosswalked
     account total, as a raw ratio and as a share of the anchorable mass.
     The grid is an older inventory version (file created 2022-09-19, no
     year attribute), so the raw ratio is a version diagnostic; the share
     is the crosswalk test. Tolerances are stated in the constants below.

Writes voc/gates/meic_sector_crosswalk_2021.json. Nothing else is written.

Author: Yijuan Zhang, 2026
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meic_voc_sanity import (CSV, GRID, SUB2SEC, SUB_EN, TOTAL_ROW, XLSX,   # noqa: E402
                             read_csv_national, read_xlsx_provincial)

YEAR = 2021
GATE = 'voc/gates/meic_sector_crosswalk_2021.json'

CROSSWALK = {
    'POWER': ['电力'],
    'INDUSTRY+SOLVENT': ['供热', '工业锅炉', '水泥', '焦化', '钢铁', '石化化工', '油气储运',
                         '工业涂装', '印刷印染', '建筑涂料', '其他工业行业'],
    'RESIDENTIAL': ['民用燃煤', '民用生物质燃烧', '民用化学品使用', '其他民用源'],
    'TRANSPORTATION': ['汽油车', '柴油车', '摩托车', '非道路移动源'],
    'AGRICULTURE': ['化肥施用', '畜牧养殖'],
}
GRID_VARS = {
    'POWER': ['VOC_POWER'],
    'INDUSTRY+SOLVENT': ['VOC_INDUSTRY', 'VOC_SOLVENT'],
    'RESIDENTIAL': ['VOC_RESIDENTIAL'],
    'TRANSPORTATION': ['VOC_TRANSPORTATION'],
    'AGRICULTURE': ['VOC_AGRICULTURE'],
}
UNANCHORED = {
    'VOC_BIOMASS': 'open biomass burning (monthly cycle peaks April and October); '
                   'no account subsector; reported, not anchored, not scored',
    'VOC_SHIPPING': 'no account subsector (Off-road mobile source stays in '
                    'TRANSPORTATION); reported, not anchored, not scored',
}
# anchorable groups with non-zero mass, used for the share comparison
SHARE_GROUPS = ('POWER', 'INDUSTRY+SOLVENT', 'RESIDENTIAL', 'TRANSPORTATION')

TOL_PROVINCE_TON = 1.0        # crosswalked sum vs account all-sector row, per province
TOL_NATIONAL_REL = 1e-4       # crosswalked national vs CSV, per group
TOL_RATIO = (0.70, 1.30)      # grid / account, raw (version diagnostic; NOx line saw 0.76)
TOL_SHARE_PP = 5.0            # |share_grid - share_account| in percentage points


def read_xlsx_total_row(year):
    """The account's own all-sector row per province (tons/yr), 2021+ sheets only."""
    raw = pd.read_excel(XLSX.format(year=year), sheet_name='VOC', header=None)
    hdr = raw.iloc[0].tolist()
    body = raw.iloc[1:].copy()
    body.columns = hdr
    body = body[body['month'].astype(str).str.strip() == 'Annual total']
    body = body.set_index('sector')
    body.index = [str(s).strip() for s in body.index]
    provinces = [c for c in hdr[3:]]
    return body.loc[TOTAL_ROW, provinces].apply(pd.to_numeric, errors='coerce')


def main():
    gate = {'year': YEAR, 'grid': GRID, 'accounts': XLSX.format(year=YEAR), 'csv': CSV,
            'crosswalk': {g: [SUB_EN[s] for s in subs] for g, subs in CROSSWALK.items()},
            'grid_vars': GRID_VARS, 'unanchored': UNANCHORED,
            'tolerances': {'province_ton': TOL_PROVINCE_TON, 'national_rel': TOL_NATIONAL_REL,
                           'ratio': list(TOL_RATIO), 'share_pp': TOL_SHARE_PP},
            'checks': {}}
    ok = True

    # 1. coverage: every subsector once, and nothing outside the account
    prov, provinces = read_xlsx_provincial(YEAR)
    used = [s for subs in CROSSWALK.values() for s in subs]
    c1 = {'n_used': len(used), 'n_unique': len(set(used)),
          'in_accounts_not_crosswalk': sorted(set(prov.index) - set(used)),
          'in_crosswalk_not_accounts': sorted(set(used) - set(prov.index)),
          'consistent_with_definition_sheet': all(SUB2SEC[s] == g.split('+')[0].lower()
                                                  for g, subs in CROSSWALK.items() for s in subs)}
    c1['pass'] = (c1['n_used'] == c1['n_unique'] == 22 and not c1['in_accounts_not_crosswalk']
                  and not c1['in_crosswalk_not_accounts'] and c1['consistent_with_definition_sheet'])
    gate['checks']['coverage'] = c1
    ok &= c1['pass']

    # 2. provincial and national closure
    group_prov = pd.DataFrame({g: prov.loc[subs].sum(axis=0, skipna=True)
                               for g, subs in CROSSWALK.items()})         # tons, index = province
    total_row = read_xlsx_total_row(YEAR)
    diff = (group_prov.sum(axis=1) - total_row).abs()
    nat = read_csv_national()
    nat_group = {}
    for g, subs in CROSSWALK.items():
        acct_mt = float(group_prov[g].sum()) / 1e6
        csv_mt = float(nat.loc[YEAR, subs].sum())
        rel = (acct_mt - csv_mt) / csv_mt if csv_mt > 0 else 0.0
        nat_group[g] = {'crosswalked_Mt': round(acct_mt, 6), 'csv_Mt': round(csv_mt, 6),
                        'rel_diff': float(rel), 'pass': bool(abs(rel) <= TOL_NATIONAL_REL)}
    c2 = {'n_provinces': len(provinces),
          'max_abs_diff_vs_account_total_row_ton': float(diff.max()),
          'worst_province': str(diff.idxmax()),
          'province_pass': bool((diff <= TOL_PROVINCE_TON).all()),
          'national_by_group': nat_group,
          'national_pass': all(v['pass'] for v in nat_group.values())}
    c2['pass'] = c2['province_pass'] and c2['national_pass']
    gate['checks']['closure'] = c2
    ok &= c2['pass']

    # 3. gridded national totals per group
    ds = xr.open_dataset(GRID)
    grid_var_mt = {v: float(ds[v].sum()) / 1e6 for v in ds.data_vars if ds[v].ndim == 3}
    grid_month = {v: [round(float(x), 4) for x in
                      (ds[v].sum(("lat", "lon")).values / max(float(ds[v].sum()), 1e-30) * 100)]
                  for v in ('VOC_BIOMASS', 'VOC_RESIDENTIAL')}
    grid_group = {g: sum(grid_var_mt[v] for v in vs) for g, vs in GRID_VARS.items()}
    acct_share_den = sum(nat_group[g]['crosswalked_Mt'] for g in SHARE_GROUPS)
    grid_share_den = sum(grid_group[g] for g in SHARE_GROUPS)
    rows = {}
    for g in CROSSWALK:
        a = nat_group[g]['crosswalked_Mt']
        gm = grid_group[g]
        ratio = gm / a if a > 0 else None
        sa = 100 * a / acct_share_den if g in SHARE_GROUPS else None
        sg = 100 * gm / grid_share_den if g in SHARE_GROUPS else None
        rows[g] = {'account_Mt': round(a, 4), 'grid_Mt': round(gm, 4),
                   'grid_over_account': None if ratio is None else round(ratio, 4),
                   'ratio_pass': None if ratio is None else bool(TOL_RATIO[0] <= ratio <= TOL_RATIO[1]),
                   'share_account_pct': None if sa is None else round(sa, 2),
                   'share_grid_pct': None if sg is None else round(sg, 2),
                   'share_diff_pp': None if sa is None else round(sg - sa, 2),
                   'share_pass': None if sa is None else bool(abs(sg - sa) <= TOL_SHARE_PP)}
    c3 = {'grid_var_Mt': {k: round(v, 4) for k, v in grid_var_mt.items()},
          'grid_all_var_Mt': round(sum(grid_var_mt.values()), 4),
          'grid_anchorable_Mt': round(grid_share_den, 4),
          'account_anchorable_Mt': round(acct_share_den, 4),
          'grid_over_account_anchorable': round(grid_share_den / acct_share_den, 4),
          'by_group': rows,
          'monthly_share_pct': grid_month,
          'solvent_split_diagnostic': {
              'grid_SOLVENT_over_INDUSTRY+SOLVENT': round(
                  grid_var_mt['VOC_SOLVENT'] / grid_group['INDUSTRY+SOLVENT'], 4),
              'account_paint+printing_over_industry': round(
                  float(nat.loc[YEAR, ['工业涂装', '建筑涂料', '印刷印染']].sum())
                  / nat_group['INDUSTRY+SOLVENT']['csv_Mt'], 4),
              'note': 'diagnostic only; the split is NOT used, the group is anchored as one'},
          'share_pass': all(r['share_pass'] for g, r in rows.items() if g in SHARE_GROUPS),
          'ratio_pass': all(r['ratio_pass'] for g, r in rows.items() if g in SHARE_GROUPS)}
    c3['pass'] = c3['share_pass']      # ratio is a version diagnostic, reported not gated
    gate['checks']['grid_vs_account'] = c3
    ok &= c3['pass']

    gate['pass'] = bool(ok)
    os.makedirs(os.path.dirname(GATE), exist_ok=True)
    with open(GATE, 'w') as f:
        json.dump(gate, f, indent=1, ensure_ascii=False)

    print(f'coverage: {"PASS" if c1["pass"] else "FAIL"}  ({c1["n_unique"]} subsectors once each)')
    print(f'closure:  {"PASS" if c2["pass"] else "FAIL"}  province max |diff| '
          f'{c2["max_abs_diff_vs_account_total_row_ton"]:.3g} t ({c2["worst_province"]}); '
          f'national max rel {max(abs(v["rel_diff"]) for v in nat_group.values()):.2e}')
    print(f'{"group":18s} {"n_sub":>5s} {"acct Mt":>9s} {"grid Mt":>9s} {"grid/acct":>9s} '
          f'{"sh acct%":>9s} {"sh grid%":>9s} {"d pp":>6s}  ratio share')
    for g, r in rows.items():
        f = lambda x, w: (f'{x:{w}.4f}' if x is not None else ' ' * (w - 1) + '-')
        print(f'{g:18s} {len(CROSSWALK[g]):5d} {r["account_Mt"]:9.4f} {r["grid_Mt"]:9.4f} '
              f'{f(r["grid_over_account"], 9)} {f(r["share_account_pct"], 9)} '
              f'{f(r["share_grid_pct"], 9)} {f(r["share_diff_pp"], 6)}  '
              f'{str(r["ratio_pass"]):5s} {str(r["share_pass"])}')
    for v, why in UNANCHORED.items():
        print(f'{v:18s} {"-":>5s} {"-":>9s} {grid_var_mt[v]:9.4f}   unanchored')
    print(f'anchorable total: account {acct_share_den:.4f} Mt, grid {grid_share_den:.4f} Mt, '
          f'ratio {grid_share_den / acct_share_den:.4f}')
    print(f'GATE {"PASS" if ok else "FAIL"} -> {GATE}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
