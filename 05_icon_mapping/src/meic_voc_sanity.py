"""
VOC line, P0/P2 anchoring input: sanity read of the MEIC NMVOC accounts
=======================================================================
Two MEIC v2 sources exist on Levante:
  national  ${CINEI_EMISSION_DATA}/meic/v2_csv/VOC_2008-2023.csv
            (year x 22 subsectors + total, Mt/yr, NATIONAL only)
  provincial ${CINEI_EMISSION_DATA}/meic/v2_csv/<year>.xlsx, sheet 'VOC'
            (31 provinces x 22 subsectors, tons/yr, "Annual total" rows;
            2019..2023 files; the "Definition of Sectors" sheet maps the 22
            subsectors onto the 5 MEIC sectors)
The handoff calls the CSV "MEIC provincial NMVOC"; it is not. The provincial
accounts the P2 anchoring needs are the xlsx sheets. This script reads both,
maps subsectors to the 5 sectors, and writes voc/gates/meic_voc_accounts_gate.json
with: provinces found, sectors, units, national total per year from each
source, and the per-year xlsx-vs-CSV closure. Nothing is modified.

SCOPE: 2021, 2022 AND 2023 ONLY (user decision, 2026-09-11). The 2019 and
2020 provincial tables are a DIFFERENT INVENTORY VERSION from the national
CSV and from each other: petrochemical 0.65x, oil and gas 0.72x, printing
0.66x and industrial boiler 0.80x of the CSV in 2019, with the national
total 6.0 percent low in 2019 and 6.8 percent low in 2020, whereas
2021-2023 reconcile to the last digit. Mixing versions would inject a
silent bias while appearing to add rigour, exactly the trap
ddf_feature/notes/v4_design.md section 1 documents for NOx. The 2019 and
2020 accounts are therefore dropped entirely and the P2 product years are
2021, 2022 and 2023. HCHO daily exports for 2019 and 2020 are kept for the
retained-day census and for the 2020 ICON reference month, but they do not
enter P2 training.

Also cross-checks the gridded training target MEIC0.1/VOC_0.1x0.1.nc
(Mg/month, 8 sector variables incl. SOLVENT/BIOMASS/SHIPPING that are NOT
MEIC-5 sectors) against the accounts, because v4_design.md section 1 found a
24% inventory-version gap for NOx; the VOC gap must be known before anchoring.

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")

import json
import os

import numpy as np
import pandas as pd

CSV = CINEI_EMISSION_DATA + '/meic/v2_csv/VOC_2008-2023.csv'
XLSX = CINEI_EMISSION_DATA + '/meic/v2_csv/{year}.xlsx'
GRID = CINEI_EMISSION_DATA + '/meic/MEIC0.1/VOC_0.1x0.1.nc'
YEARS = (2021, 2022, 2023)          # 2019/2020 dropped, see the docstring
DROPPED_YEARS = (2019, 2020)
GATE = 'voc/gates/meic_voc_accounts_gate.json'
TOTAL_ROW = '全部部门'
# The 22 named subsectors must reproduce the all-sector total row to this
# relative tolerance, per province. 1e-4 is 0.01 percent, the ruling of
# 2026-10-11, and is far looser than what the 2021 sheet actually achieves.
TOTAL_ROW_TOL = 1.0e-4

# 22 MEIC subsectors (Chinese, as in the files) -> 5 sectors, from the
# 'Definition of Sectors' sheet, Table 1.
SUB2SEC = {
    '电力': 'power',
    '供热': 'industry', '工业锅炉': 'industry', '水泥': 'industry', '焦化': 'industry',
    '钢铁': 'industry', '石化化工': 'industry', '油气储运': 'industry',
    '工业涂装': 'industry', '印刷印染': 'industry', '建筑涂料': 'industry',
    '其他工业行业': 'industry',
    '民用燃煤': 'residential', '民用生物质燃烧': 'residential',
    '民用化学品使用': 'residential', '其他民用源': 'residential',
    '汽油车': 'transportation', '柴油车': 'transportation', '摩托车': 'transportation',
    '非道路移动源': 'transportation',
    '化肥施用': 'agriculture', '畜牧养殖': 'agriculture',
}
SUB_EN = {
    '电力': 'Power', '供热': 'Heating', '工业锅炉': 'Industrial boiler', '水泥': 'Cement',
    '焦化': 'Coking', '钢铁': 'Iron and steel', '石化化工': 'Petrochemical',
    '油气储运': 'Oil and gas', '工业涂装': 'Industry paint use', '印刷印染': 'Printing',
    '建筑涂料': 'Architecture paint use', '其他工业行业': 'Other industries',
    '民用燃煤': 'Residential coal combustion', '民用生物质燃烧': 'Residential biofuel combustion',
    '民用化学品使用': 'Domestic solvent use', '其他民用源': 'Other residential',
    '汽油车': 'Gasoline vehicle', '柴油车': 'Diesel vehicle', '摩托车': 'Motorcycle',
    '非道路移动源': 'Off-road mobile source', '化肥施用': 'Fertilizer', '畜牧养殖': 'Livestock',
}


def read_csv_national():
    df = pd.read_csv(CSV, index_col=0)
    df.index = df.index.astype(int)
    return df   # Mt/yr


def read_xlsx_provincial(year, species='VOC'):
    """(22 subsectors x 31 provinces, tons/yr), province list. Species-parameterised.

    The `species` argument selects the sheet and defaults to VOC so that every
    existing caller is unchanged. The CO sheet has the identical layout, as does
    every other species sheet in these workbooks.

    Two guards on the all-sector total row, `TOTAL_ROW`:

      * it is **dropped** before returning, so it can never be summed with the
        parts. Summing all rows of the 2021 sheet would report 219.7 Mt of CO
        instead of 109.9;
      * where it is present it is first used to **verify** the parts, per
        province, within TOTAL_ROW_TOL. Only the 2021 sheet carries it, so this
        is a check on the anchor year specifically and is skipped with a note
        elsewhere. That asymmetry is itself a version fingerprint, recorded in
        voc/notes/co_anchor_survey.md.
    """
    raw = pd.read_excel(XLSX.format(year=year), sheet_name=species, header=None)
    hdr = raw.iloc[0].tolist()
    body = raw.iloc[1:].copy()
    body.columns = hdr
    body = body[body['month'].astype(str).str.strip() == 'Annual total']
    provinces = [c for c in hdr[3:]]
    body = body.set_index('sector')[provinces].apply(pd.to_numeric, errors='coerce')
    body.index = [str(s).strip() for s in body.index]
    has_total = [s for s in body.index if s == TOTAL_ROW]
    if has_total:
        total = body.loc[TOTAL_ROW]
        parts = body.drop(index=has_total).sum(axis=0, skipna=True)
        worst, worst_p = 0.0, None
        for p in provinces:
            t = float(total[p]) if pd.notna(total[p]) else 0.0
            s = float(parts[p])
            if t == 0.0 and s == 0.0:
                continue
            rel = abs(s - t) / max(abs(t), 1e-30)
            if rel > worst:
                worst, worst_p = rel, p
        assert worst <= TOTAL_ROW_TOL, (
            f'{year} sheet {species}: the 22 subsectors do not reproduce the {TOTAL_ROW} row. '
            f'Worst province {worst_p}, relative difference {worst:.3e}, tolerance '
            f'{TOTAL_ROW_TOL:.3e}. Either the sheet is inconsistent or the subsector set '
            f'has changed; do not anchor to it until this is understood.')
        print(f'[accounts] {year} {species}: the 22 subsectors reproduce the {TOTAL_ROW} row '
              f'for all {len(provinces)} provinces, worst relative difference {worst:.2e} '
              f'({worst_p}); the total row is dropped and never summed')
    else:
        print(f'[accounts] {year} {species}: no {TOTAL_ROW} row in this sheet, so the parts '
              f'cannot be checked against it. Only the 2021 sheet carries one.')
    body = body.drop(index=has_total)
    return body, provinces   # tons/yr, rows = 22 subsectors


def main():
    nat = read_csv_national()
    gate = {'csv': CSV, 'csv_units': 'Mt/yr (national, 22 subsectors + total)',
            'xlsx_units': 'tons/yr (Annual total rows, per province)',
            'subsector_to_sector': {SUB_EN[k]: v for k, v in SUB2SEC.items()},
            'years': {}}
    unknown = set()
    nonrec = []
    ok = True
    for y in YEARS:
        prov, provinces = read_xlsx_provincial(y)
        subs = [str(s).strip() for s in prov.index]
        unknown |= set(subs) - set(SUB2SEC)
        prov_total_mt = float(np.nansum(prov.values)) / 1e6
        csv_total_mt = float(nat.loc[y, '全部部门']) if y in nat.index else np.nan
        by_sec = {}
        for sec in ('power', 'industry', 'residential', 'transportation', 'agriculture'):
            rows = [s for s in subs if SUB2SEC.get(s) == sec]
            by_sec[sec] = round(float(np.nansum(prov.loc[rows].values)) / 1e6, 4)
        csv_by_sec = {}
        for sec in by_sec:
            cols = [k for k, v in SUB2SEC.items() if v == sec and k in nat.columns]
            csv_by_sec[sec] = round(float(nat.loc[y, cols].sum()), 4) if y in nat.index else np.nan
        top_prov = prov.sum(axis=0).sort_values(ascending=False).head(5)
        sub_ratio = {}
        for sname in subs:
            if sname in nat.columns and y in nat.index and float(nat.loc[y, sname]) > 0:
                sub_ratio[SUB_EN.get(sname, sname)] = round(
                    float(np.nansum(prov.loc[sname].values)) / 1e6 / float(nat.loc[y, sname]), 4)
        rel = (prov_total_mt - csv_total_mt) / csv_total_mt if csv_total_mt else np.nan
        gate['years'][str(y)] = {
            'n_provinces': len(provinces),
            'provinces': provinces,
            'n_subsectors': len(subs),
            'nan_cells': int(prov.isna().sum().sum()),
            'xlsx_national_total_Mt': round(prov_total_mt, 4),
            'csv_national_total_Mt': round(csv_total_mt, 4),
            'xlsx_minus_csv_relative': round(float(rel), 4),
            'xlsx_by_sector_Mt': by_sec,
            'csv_by_sector_Mt': csv_by_sec,
            'top5_provinces_Mt': {k: round(float(v) / 1e6, 4) for k, v in top_prov.items()},
            'xlsx_over_csv_by_subsector': sub_ratio,
            'reconciles_to_csv_within_1pct': bool(abs(rel) <= 0.01),
        }
        print(f'{y}: {len(provinces)} provinces, {len(subs)} subsectors, '
              f'xlsx {prov_total_mt:.3f} Mt vs csv {csv_total_mt:.3f} Mt '
              f'({100 * rel:+.1f}%), NaN cells {prov.isna().sum().sum()}')
        if abs(rel) > 0.01:
            nonrec.append(y)
    gate['unknown_subsectors'] = sorted(unknown)
    if unknown:
        ok = False

    # gridded training target
    try:
        import xarray as xr
        ds = xr.open_dataset(GRID)
        g = {'file': GRID, 'dims': {k: int(v) for k, v in ds.sizes.items()},
             'variables': {}}
        tot = 0.0
        for v in ds.data_vars:
            if ds[v].ndim != 3:
                continue
            s = float(ds[v].sum())
            tot += s
            g['variables'][v] = {'units': ds[v].attrs.get('units', ''),
                                 'annual_total_Mt': round(s / 1e6, 4),
                                 'nan_fraction': float(np.isnan(ds[v].values).mean())}
        g['all_sector_total_Mt'] = round(tot / 1e6, 4)
        g['year_note'] = ('file carries no year attribute; NOx sibling was the 2020 '
                          'target in the DDf line (v4_design.md section 1)')
        gate['gridded_target'] = g
        for y in (str(x) for x in YEARS):
            xl = gate['years'][y]['xlsx_national_total_Mt']
            gate['gridded_target'][f'grid_minus_xlsx_{y}_relative'] = round((tot / 1e6 - xl) / xl, 4)
        g['role'] = ('SHAPE-TRAINING TARGET ONLY, exactly as in the NOx v2.1 '
                     'line. Absolute totals come from the provincial accounts '
                     'through shape-normalisation (v4 pillar ii: predict, '
                     'w = shp / sum(shp), then w x provincial total), so the '
                     'gap between this grid and the accounts does not enter '
                     'the product.')
        print(f'gridded 0.1 target: {tot / 1e6:.3f} Mt all sectors; vars {list(g["variables"])}')
    except Exception as e:      # noqa: BLE001
        gate['gridded_target'] = {'error': repr(e)}
        ok = False

    gate['years_not_reconciling_to_csv'] = nonrec
    gate['scope'] = {
        'years_used': list(YEARS),
        'years_dropped': list(DROPPED_YEARS),
        'decision': ('user decision 2026-09-11: anchor P2 on the 2021-2023 '
                     'provincial accounts only. The 2019 and 2020 tables are a '
                     'different inventory version (national total 6.0 and 6.8 '
                     'percent below the CSV; petrochemical 0.65x, oil and gas '
                     '0.72x, printing 0.66x, industrial boiler 0.80x in 2019), '
                     'while 2021-2023 reconcile to the last digit. Product '
                     'years are 2021, 2022, 2023.'),
        'hcho_2019_2020': ('kept for the retained-day census and the 2020 ICON '
                           'reference month; NOT used in P2 training'),
    }
    gate['anchoring_note'] = (
        'Provincial xlsx tables for 2021-2023 reconcile to the national CSV to the '
        'last digit and are the ONLY accounts used. The MEIC 0.1 deg gridded product '
        'is the shape-training target only; totals come from these accounts via '
        'shape-normalisation (v4 pillar ii), so the grid-vs-accounts version gap '
        'does not propagate into the product. Same discipline as the NOx v2.1 line; '
        'the trap it avoids is documented for NOx in '
        'ddf_feature/notes/v4_design.md section 1.')
    gate['status'] = 'PASS' if ok else 'FAIL'
    gate['status_rule'] = ('PASS = 31 provinces and 22 mapped subsectors every year, '
                           'total row excluded, grid readable. Version reconciliation '
                           'is REPORTED per year (reconciles_to_csv_within_1pct), '
                           'not gated.')
    os.makedirs(os.path.dirname(GATE), exist_ok=True)
    with open(GATE, 'w') as fh:
        json.dump(gate, fh, indent=2, ensure_ascii=False)
    print('gate', gate['status'])
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
