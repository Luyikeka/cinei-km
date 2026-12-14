#!/usr/bin/env python
"""
VOC line, P2 stage 4: anchored v4 NMVOC products for 2021-2023 from B0,
plus the pre-registered B0 diagnostics
========================================================================
Serve path mirrored from the NOx v4 stages 10/20/30/40/50/99
(${CINEI_WORK}/cinei_v2.1/ddf_feature/src/v4/), whose grid, mask,
weight and IO contract is imported, not re-derived:

  10  predict at 0.1 deg, China mask BEFORE inference (pillar i), B0 feature
      set: the 43 CINEI v2.1 features block-meaned (mean01, as v4 stage 10)
      plus latitude and longitude, XGBoost with the DDf parameters, seed 42,
      trained on every China-mask 0.1 cell of the MEIC gridded target (the
      ablation scored the same feature set on target > 0 cells only; the
      product follows the v4 serve convention and says so in its attrs).
  20  within-cell 0.05 weight layers with the fallback chain and census.
      POWER uses pp_capacity then builtup (the NOx DDf rung is NOx-specific
      and is not used); SOLVENT uses the industry chain; BIOMASS the
      agriculture chain (cropland); the rest verbatim from v4_common.WEIGHTS.
  30  mass-conservative split 0.1 -> 0.05.
  40  provincial anchoring (pillar ii): w = shp / sum(shp) per province,
      times the crosswalked MEIC provincial account of the product year
      (voc/notes/p2_evaluation_protocol.md section 7). INDUSTRY and SOLVENT
      are anchored as ONE group; each keeps its own predicted shape. Hong
      Kong and Macau (mask ids 13, 20) have no account and are anchored
      together with Guangdong (id 6), as the folds do. A province with a
      non-zero account and zero predicted mass is filled uniformly and
      counted in the gate. BIOMASS and SHIPPING have no account: they are
      carried UNANCHORED, scaled once nationally to the MEIC grid's own
      China-mask total, and labelled as such.
  50  NetCDF with generated units metadata (pillar iii): per-cell mass
      t yr-1 cell-1, a flux variable that is actually divided by area and
      seconds, cell area, province id.
  99  gate JSON: national totals reconcile to the accounts to 1e-4 (0.01
      percent), per-province closure, zero mass outside the mask, split
      conservation, finite and non-negative, flux label honest.

Diagnostics (protocol sections 2 and 6, on B0):
  isoprene check: Spearman of the 0.1 deg hcho_JJA composite (DDf loader,
      as in the ablation) with new_dw_trees and old_MODIS_NDVI_mean_2020
      over China-mask cells where all three are finite, per product year;
  POWER coal plants: 15 km disc sums of the anchored NMVOC_POWER field at
      0.05 and 0.1 deg around the 124 coal plants, Spearman against the
      Chen 2019/2024 mean NOx and against the Beirle catalogue (positive in
      both), plant share of the national sector total, per product year.
      The protocol names no VOC per-plant reference; the two NOx references
      of the NOx line are used and labelled.

Dry run: --dry-run trains with a few trees and writes everything to the
given scratch directories, so every function is entered once on the login
node. The full run goes through sbatch (voc/slurm/p2_v4_product.sh).

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '03_ml_xgboost', 'src'))
from v4.v4_common import (H1, W1, H5, W5, FEAT_PARQUET, PLANTS, WEIGHTS,     # noqa: E402
                          assert_grid_contract, axes01, axes05, cell_area_05,
                          feature_05, mean01, province_01, province_05, to01, blocks)
from v4.v4_20_weights import build_weights, normalize_within_parent          # noqa: E402
from p2_ablation import (XGB_PARAMS, SCORED, REPORT_ONLY, PROVINCE_REMAP,   # noqa: E402
                         build_targets, build_hcho_features, downscale_block_mean,
                         feat_grid_axes, province_names)
from meic_voc_sanity import read_xlsx_provincial                             # noqa: E402
from meic_sector_crosswalk import CROSSWALK                                  # noqa: E402

SECTORS = SCORED + REPORT_ONLY
GROUPS = {'POWER': ['POWER'], 'INDUSTRY+SOLVENT': ['INDUSTRY', 'SOLVENT'],
          'RESIDENTIAL': ['RESIDENTIAL'], 'TRANSPORTATION': ['TRANSPORTATION']}
UNANCHORED = ['BIOMASS', 'SHIPPING']
WEIGHT_CHAINS = {
    'POWER': ['new_pp_capacity_mw', 'old_WorldCover_builtup_2021'],
    'INDUSTRY': WEIGHTS['industry'], 'SOLVENT': WEIGHTS['industry'],
    'RESIDENTIAL': WEIGHTS['residential'], 'TRANSPORTATION': WEIGHTS['transportation'],
    'BIOMASS': WEIGHTS['agriculture'], 'SHIPPING': WEIGHTS['shipping'],
}
XLSX_TO_MASK = {'Inner Mongolia': 'Nei Mongol', 'Tibet': 'Xizang',
                'Ningxia': 'Ningxia Hui', 'Xinjiang': 'Xinjiang Uygur'}
YEARS = (2021, 2022, 2023)
UNITS = 't yr-1 cell-1'
SEC_PER_YEAR = 365.25 * 86400.0
T_TO_KG = 1000.0
TOL_NATIONAL = 1e-4
RADIUS_KM = 15.0
BEIRLE = CINEI_WORK + '/cinei_v2.1/ddf_feature/data/external/beirle2023/catalog_v2.0_total.csv'
MG_PER_YR_TO_KG_PER_S = 1000.0 / (365.25 * 86400.0)
MEIC_NC = CINEI_EMISSION_DATA + '/meic/MEIC0.1/VOC_0.1x0.1.nc'
DRY_TREES = 5


def haversine_km(lat0, lon0, lat, lon):
    p = np.pi / 180.0
    dlat = (lat - lat0) * p
    dlon = (lon - lon0) * p
    a = np.sin(dlat / 2) ** 2 + np.cos(lat0 * p) * np.cos(lat * p) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def disc_sum(field, lat_ax, lon_ax, plat, plon):
    dlat = RADIUS_KM / 111.0
    dlon = RADIUS_KM / (111.0 * np.cos(np.radians(plat)))
    jj = np.where(np.abs(lat_ax - plat) <= dlat)[0]
    ii = np.where(np.abs(lon_ax - plon) <= dlon)[0]
    if jj.size == 0 or ii.size == 0:
        return 0.0, 0
    LA, LO = np.meshgrid(lat_ax[jj], lon_ax[ii], indexing='ij')
    inside = haversine_km(plat, plon, LA, LO) <= RADIUS_KM
    return float(field[np.ix_(jj, ii)][inside].sum()), int(inside.sum())


def load_features(df):
    """B0 at 0.1 deg the v4 way (mean01 + lat/lon), and the two diagnostic columns the ablation way."""
    base = [c for c in df.columns if c not in ('lon', 'lat')]
    assert len(base) == 43, len(base)
    X = np.stack([mean01(df[c].values.astype(np.float64).reshape(H5, W5)).ravel() for c in base], 1)
    lon1, lat1 = axes01()
    LO, LA = np.meshgrid(lon1, lat1)
    X = np.column_stack([X, LA.ravel(), LO.ravel()]).astype(np.float32)
    diag = {c: downscale_block_mean(df[c].values.reshape(H5, W5)).ravel()
            for c in ('new_dw_trees', 'old_MODIS_NDVI_mean_2020')}
    return X, base + ['lat', 'lon'], diag


def predict_01(X, targets, pid01, n_estimators):
    m = (pid01 > 0).ravel()
    params = dict(XGB_PARAMS, n_estimators=n_estimators)
    preds, meta = {}, {}
    for sec in SECTORS:
        y = targets[sec]
        mdl = XGBRegressor(**params)
        mdl.fit(X[m], y[m], verbose=False)
        pred = np.zeros(H1 * W1)
        pred[m] = np.maximum(mdl.predict(X[m]), 0.0)
        pred = pred.reshape(H1, W1)
        assert np.all(np.isfinite(pred)) and pred[pid01 == 0].sum() == 0
        preds[sec] = pred
        meta[sec] = {'n_cells_trained': int(m.sum()), 'pred_total_raw_t': float(pred.sum()),
                     'grid_target_total_t': float(y[m].sum())}
        print(f'  predict {sec:<14s} pred {pred.sum() / 1e6:7.3f} Mt  target {y[m].sum() / 1e6:7.3f} Mt')
    return preds, meta


def split_05(preds):
    fields, census = {}, {}
    for sec, pred in preds.items():
        chain = []
        for nm in WEIGHT_CHAINS[sec]:
            wi, oki = normalize_within_parent(feature_05(nm))
            chain.append((nm, wi, oki))
        w05, cen = build_weights(chain, pred)
        field = (blocks(w05) * pred[:, :, None]).reshape(H1, W1, 2, 2).transpose(0, 2, 1, 3).reshape(H5, W5)
        assert np.allclose(to01(field), pred, rtol=1e-9, atol=1e-9), f'{sec}: split not conservative'
        fields[sec] = field
        census[sec] = {'weight_chain': WEIGHT_CHAINS[sec] + ['uniform'], 'census': cen,
                       'uniform_mass_fraction': float(cen['mass'].get('uniform', 0.0))}
        print(f'  split   {sec:<14s} uniform {100 * census[sec]["uniform_mass_fraction"]:5.1f}% of mass')
    return fields, census


def accounts_for(year, names, species='VOC'):
    """{group: {mask_unit_id: tons}} from the crosswalked provincial accounts of the year.

    `species` selects the workbook sheet and defaults to VOC, so existing callers
    are unchanged. The agriculture assertion holds for CO as well: MEIC puts no
    CO on fertiliser or livestock in any year.
    """
    prov, provinces = read_xlsx_provincial(year, species)
    id_of = {v: k for k, v in names.items()}
    out, unmatched = {g: {} for g in GROUPS}, []
    for pname in provinces:
        mname = XLSX_TO_MASK.get(pname, pname)
        if mname not in id_of:
            unmatched.append(pname)
            continue
        pid = id_of[mname]
        for g in GROUPS:
            out[g][pid] = float(prov.loc[CROSSWALK[g]][pname].sum(skipna=True))
    assert not unmatched, f'{year}: account provinces not in the mask: {unmatched}'
    assert len(out['POWER']) == 31, len(out['POWER'])
    agri = float(prov.loc[CROSSWALK['AGRICULTURE']].sum(skipna=True).sum())
    assert agri == 0.0, f'{year}: agriculture {species} account is {agri}, expected 0'
    return out


def anchor(fields, preds, accounts, pid05, pid01, grid_totals):
    """Stage 40. Returns anchored fields, per-year gate facts."""
    unit05 = pid05.copy()
    unit01 = pid01.copy()
    for src, dst in PROVINCE_REMAP.items():
        unit05[pid05 == src] = dst
        unit01[pid01 == src] = dst
    units_in_mask = sorted(int(p) for p in np.unique(unit05) if p > 0)
    anch = {sec: np.zeros((H5, W5)) for sec in SECTORS}
    facts = {'groups': {}, 'uniform_filled': [], 'zero_account_provinces': {},
             'units_in_mask_without_account': sorted(set(units_in_mask) - set(accounts['POWER'])),
             'accounts_without_mask_unit': sorted(set(accounts['POWER']) - set(units_in_mask))}
    assert not facts['units_in_mask_without_account'], facts['units_in_mask_without_account']
    for g, secs in GROUPS.items():
        closure = {}
        zero_acct = []
        for p, T in accounts[g].items():
            sel = unit05 == p
            s = sum(float(fields[sec][sel].sum()) for sec in secs)
            if T <= 0:
                if s > 0:
                    zero_acct.append(int(p))
                continue                        # field stays zero there
            if s > 0:
                f = T / s
                for sec in secs:
                    anch[sec][sel] = fields[sec][sel] * f
            else:
                n = int(sel.sum())
                for sec in secs:
                    anch[sec][sel] = T / len(secs) / n
                facts['uniform_filled'].append({'group': g, 'unit': int(p), 'account_t': T, 'n_cells': n})
            got = sum(float(anch[sec][sel].sum()) for sec in secs)
            closure[int(p)] = got / T - 1
        nat_acct = sum(accounts[g].values())
        nat_prod = sum(float(anch[sec].sum()) for sec in secs)
        facts['groups'][g] = {'account_t': nat_acct, 'product_t': nat_prod,
                              'rel_diff': nat_prod / nat_acct - 1,
                              'max_abs_province_rel_diff': max(abs(v) for v in closure.values()),
                              'pass': bool(abs(nat_prod / nat_acct - 1) <= TOL_NATIONAL)}
        facts['zero_account_provinces'][g] = zero_acct
        print(f'  anchor  {g:<17s} account {nat_acct / 1e6:8.4f} Mt  product {nat_prod / 1e6:8.4f} Mt  '
              f'rel {nat_prod / nat_acct - 1:+.2e}  max prov {facts["groups"][g]["max_abs_province_rel_diff"]:.1e}')
    facts['unanchored'] = {}
    for sec in UNANCHORED:
        s = float(fields[sec][pid05 > 0].sum())
        T = grid_totals[sec]
        anch[sec] = fields[sec] * (T / s) if s > 0 else fields[sec]
        facts['unanchored'][sec] = {'scaled_to': 'MEIC 0.1 deg grid China-mask total (not an account)',
                                    'grid_total_t': T, 'product_t': float(anch[sec].sum())}
        print(f'  unanch. {sec:<14s} grid {T / 1e6:8.4f} Mt  product {anch[sec].sum() / 1e6:8.4f} Mt')
    # split conservation after anchoring, per unit (v4 stage 99)
    cons = True
    for sec in SECTORS:
        agg = to01(anch[sec])
        for p in units_in_mask:
            sel = unit01 == p
            if preds[sec][sel].sum() <= 0:
                continue
            f = agg[sel].sum() / preds[sec][sel].sum()
            cons &= bool(np.allclose(agg[sel], preds[sec][sel] * f, rtol=1e-6, atol=1e-6))
    facts['split_conservative_after_anchoring'] = cons
    return anch, facts


def write_product(path, year, anch, census, facts, accounts, pred_meta, pid05, dry):
    lon, lat = axes05()
    area = cell_area_05()
    ds = xr.Dataset(coords=dict(lat=('lat', lat), lon=('lon', lon)))
    ds.lat.attrs = dict(units='degrees_north', long_name='latitude', axis='Y')
    ds.lon.attrs = dict(units='degrees_east', long_name='longitude', axis='X')
    totals = {}
    for sec in SECTORS:
        f = anch[sec]
        assert f[pid05 == 0].sum() == 0 and np.all(np.isfinite(f)) and np.all(f >= 0)
        grp = next((g for g, s in GROUPS.items() if sec in s), None)
        if grp is not None:
            T = sum(accounts[grp][p] for p in accounts[grp])
            got = sum(float(anch[s].sum()) for s in GROUPS[grp])
            assert abs(got / T - 1) <= TOL_NATIONAL, f'{sec}: {got} vs account {T}'
        cen = '; '.join(f'{k}={100 * v:.1f}% of mass' for k, v in census[sec]['census']['mass'].items() if v > 0.0005)
        ds[f'NMVOC_{sec}'] = (('lat', 'lon'), f.astype(np.float32))
        ds[f'NMVOC_{sec}'].attrs = dict(
            long_name=f'anthropogenic NMVOC emissions, MEIC gridded sector {sec}',
            units=UNITS, cell_methods='area: sum',
            national_total_t_per_yr=float(f.sum()),
            anchoring=(f'provincial shape-normalisation to the {year} MEIC provincial VOC accounts, '
                       f'crosswalk group {grp} (INDUSTRY and SOLVENT anchored as one group, '
                       f'each with its own predicted shape)' if grp else
                       'NOT ANCHORED: no provincial account exists for this sector; the predicted '
                       'shape is scaled once nationally to the MEIC 0.1 deg gridded total inside '
                       'the China mask (older inventory version, grid file created 2022-09-19)'),
            downscaling='predicted at 0.1 deg under the China mask, split to 0.05 deg by a within-cell '
                        'weight layer summing to 1 (mass-conservative by construction)',
            weight_chain=' -> '.join(census[sec]['weight_chain']),
            weight_fallthrough_census=cen,
            uniform_split_mass_fraction=census[sec]['uniform_mass_fraction'],
            weight_validation='NOT VALIDATED: no VOC point-source truth set; the weight layer is a '
                              'plausible proxy, treat 0.05 detail within a 0.1 cell as a hypothesis',
            model='B0: CINEI v2.1 43 features + lat/lon, XGBoost 200 trees depth 6 lr 0.1 seed 42, '
                  'trained on all China-mask 0.1 cells of the MEIC gridded target; '
                  'selected by the P2 ablation (voc/notes/p2_results.md)',
            oof_r2_b0=('see voc/outputs/p2_ablation/metrics_2021.json, config B0'),
        )
        totals[sec] = float(f.sum())
    anch_secs = [s for g in GROUPS.values() for s in g]
    tot = sum(anch[s] for s in anch_secs)
    flux = tot * T_TO_KG / area / SEC_PER_YEAR
    ds['NMVOC_anchored_total'] = (('lat', 'lon'), tot.astype(np.float32))
    ds['NMVOC_anchored_total'].attrs = dict(long_name='NMVOC, sum of the four account-anchored groups '
                                            '(POWER, INDUSTRY, SOLVENT, RESIDENTIAL, TRANSPORTATION)',
                                            units=UNITS, cell_methods='area: sum',
                                            national_total_t_per_yr=float(tot.sum()),
                                            excludes='BIOMASS and SHIPPING (unanchored)')
    ds['NMVOC_anchored_total_flux'] = (('lat', 'lon'), flux.astype(np.float32))
    ds['NMVOC_anchored_total_flux'].attrs = dict(
        long_name='NMVOC emission flux, account-anchored sectors', units='kg m-2 s-1',
        comment='DERIVED: per-cell mass (t yr-1 cell-1) x 1000 kg/t / cell area (m2, spherical) '
                '/ 31557600 s; the division was performed in the writer', cell_methods='area: mean')
    ds['cell_area'] = (('lat', 'lon'), area.astype(np.float32))
    ds['cell_area'].attrs = dict(long_name='spherical cell area', units='m2')
    ds['province_id'] = (('lat', 'lon'), pid05.astype(np.int16))
    ds['province_id'].attrs = dict(long_name='China province ID (cinei_v2.1 static mask, 2x2 replicated)',
                                   comment='0 = outside China; 13 Hong Kong and 20 Macau anchored with 6 Guangdong')
    ds.attrs = dict(
        title=f'CINEI VOC line, anthropogenic NMVOC 0.05 deg, product year {year} (v4 serve path)',
        product_year=int(year),
        summary='XGBoost downscaling (B0) of the MEIC 0.1 deg gridded NMVOC shape, masked before '
                'inference, split to 0.05 deg, shape-normalised per province to the MEIC provincial '
                'VOC accounts of the product year via the sector crosswalk of '
                'voc/notes/p2_evaluation_protocol.md section 7.',
        anchor_source=CINEI_EMISSION_DATA + f'/meic/v2_csv/{year}.xlsx, sheet VOC, Annual total rows, tons',
        shape_source=MEIC_NC,
        provenance_note='total mass NMVOC; ICON can carry only ethane, propane and acetone of it '
                        '(voc/outputs/art_slice_headline.json)',
        species_speciation='NOT applied here; P3 applies VOC_fractions per sector',
        mass_conservation='every 0.1 parent equals the sum of its four 0.05 children; every '
                          'anchored province equals its account total',
        sector_totals_t_per_yr=json.dumps(totals),
        uniform_filled_provinces=json.dumps(facts['uniform_filled']),
        dry_run=str(bool(dry)),
        conventions='CF-1.8',
    )
    if os.path.exists(path):
        os.remove(path)
    ds.to_netcdf(path, engine='netcdf4', encoding={v: dict(zlib=True, complevel=4) for v in ds.data_vars})
    return totals


def gate_product(path, year, accounts, facts, census, pred_meta, pid05, dry):
    ds = xr.open_dataset(path)
    area = cell_area_05()
    checks = {}
    for g, secs in GROUPS.items():
        T = sum(accounts[g].values())
        got = sum(float(ds[f'NMVOC_{s}'].values.astype(np.float64).sum()) for s in secs)
        checks[f'{g}: national total reconciles to the account'] = {
            'account_t': T, 'product_t': got, 'rel_diff': got / T - 1, 'tol': TOL_NATIONAL,
            'pass': bool(abs(got / T - 1) <= TOL_NATIONAL)}
    for sec in SECTORS:
        v = ds[f'NMVOC_{sec}'].values.astype(np.float64)
        checks[f'{sec}: zero mass outside China'] = {'outside_t': float(v[pid05 == 0].sum()),
                                                     'pass': bool(v[pid05 == 0].sum() == 0)}
        checks[f'{sec}: finite and non-negative'] = {'pass': bool(np.all(np.isfinite(v)) and np.all(v >= 0))}
    tot = ds['NMVOC_anchored_total'].values.astype(np.float64)
    flux = ds['NMVOC_anchored_total_flux'].values.astype(np.float64)
    reco = float((flux * area * SEC_PER_YEAR / T_TO_KG).sum())
    checks['flux label is honest'] = {'flux_integrated_t': reco, 'mass_t': float(tot.sum()),
                                      'pass': bool(abs(reco / tot.sum() - 1) < 1e-3)}
    checks['split conservative after anchoring'] = {'pass': bool(facts['split_conservative_after_anchoring'])}
    checks['every nonzero cell inside China'] = {'pass': bool(((tot > 0) & (pid05 == 0)).sum() == 0)}
    ok = all(c['pass'] for c in checks.values())
    gate = {'year': year, 'file': path, 'dry_run': bool(dry), 'pass': bool(ok), 'checks': checks,
            'per_group': facts['groups'], 'uniform_filled': facts['uniform_filled'],
            'zero_account_provinces': facts['zero_account_provinces'],
            'unanchored': facts['unanchored'],
            'accounts_without_mask_unit': facts['accounts_without_mask_unit'],
            'weight_census': {s: census[s] for s in SECTORS}, 'predict': pred_meta,
            'crosswalk': {g: CROSSWALK[g] for g in GROUPS}, 'hk_macau': 'anchored with Guangdong',
            'taiwan': 'not in the province mask, not in the accounts, not in the product',
            'units': UNITS, 'tolerance_national': TOL_NATIONAL}
    ds.close()
    return gate


def diagnostics(years, anchored, diag_cols, pid01, pid05, feat_lon, feat_lat):
    out = {'isoprene_check': {}, 'coal_plants': {},
           'note': 'protocol sections 2 and 6 on B0; the coal-plant references are the NOx line ones '
                   '(Chen 2019/2024 mean, Beirle 2023), no VOC per-plant reference exists'}
    m = (pid01 > 0).ravel()
    for y in years:
        hcho, _ = build_hcho_features(y, feat_lon, feat_lat)
        jja = hcho['hcho_JJA']
        res = {}
        for name, col in diag_cols.items():
            sel = m & np.isfinite(jja) & np.isfinite(col)
            r = stats.spearmanr(jja[sel], col[sel])
            res[name] = {'spearman': float(r.statistic), 'p': float(r.pvalue), 'n': int(sel.sum())}
        out['isoprene_check'][y] = res
        print(f'  isoprene {y}: ' + ', '.join(f'JJA vs {k} rho {v["spearman"]:+.3f} (n {v["n"]})' for k, v in res.items()))
    plants = pd.read_csv(PLANTS)
    be = pd.read_csv(BEIRLE, comment='#')
    lon5, lat5 = axes05()
    lon1, lat1 = axes01()
    for y in years:
        A05 = anchored[y]['POWER']
        A01 = to01(A05)
        natl = float(A05.sum())
        rows = []
        for _, p in plants.iterrows():
            c05, n05 = disc_sum(A05, lat5, lon5, p.latitude, p.longitude)
            c01, n01 = disc_sum(A01, lat1, lon1, p.latitude, p.longitude)
            db = haversine_km(p.latitude, p.longitude, be.lat.values, be.lon.values)
            rows.append(dict(name=p['name'], n05=n05, n01=n01, v05=c05, v01=c01,
                             chen_mean=0.5 * (float(p.e2019) + float(p.e2024)),
                             beirle=float(be.E.values[db <= RADIUS_KM].sum())))
        r = pd.DataFrame(rows)
        agree = {}
        for a, b in (('v05', 'chen_mean'), ('v01', 'chen_mean'), ('v05', 'beirle'), ('v01', 'beirle')):
            ok = (r[a] > 0) & (r[b] > 0)
            sr = stats.spearmanr(r[a][ok], r[b][ok])
            agree[f'{a}_vs_{b}'] = {'spearman': float(sr.statistic), 'p': float(sr.pvalue), 'n': int(ok.sum())}
        out['coal_plants'][y] = {'n_plants': int(len(r)), 'radius_km': RADIUS_KM,
                                 'national_power_t': natl,
                                 'plant_share_pct': {'res_005': 100 * float(r.v05.sum()) / natl,
                                                     'res_01': 100 * float(r.v01.sum()) / natl},
                                 'median_cells': {'res_005': float(r.n05.median()), 'res_01': float(r.n01.median())},
                                 'plants_with_zero_field_005': int((r.v05 == 0).sum()),
                                 'agreement': agree}
        print(f'  plants {y}: share 0.05 {out["coal_plants"][y]["plant_share_pct"]["res_005"]:.2f}%  ' +
              ' '.join(f'{k} {v["spearman"]:+.3f} (n {v["n"]})' for k, v in agree.items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', default='2021,2022,2023')
    ap.add_argument('--product-dir', default=CINEI_WORK + '/voc_data/products')
    ap.add_argument('--gate-dir', default='voc/gates')
    ap.add_argument('--diag-path', default='voc/outputs/p2_diagnostics.json')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--n-jobs', type=int, default=4)
    args = ap.parse_args()
    years = [int(y) for y in args.years.split(',')]
    t0 = time.time()
    os.makedirs(args.product_dir, exist_ok=True)
    os.makedirs(args.gate_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.diag_path) or '.', exist_ok=True)
    XGB_PARAMS['n_jobs'] = args.n_jobs
    n_trees = DRY_TREES if args.dry_run else XGB_PARAMS['n_estimators']
    print(f'P2 v4 product, years {years}, dry_run={args.dry_run}, trees {n_trees}')

    assert_grid_contract()
    df = pd.read_parquet(FEAT_PARQUET)
    X, feat_names, diag_cols = load_features(df)
    feat_lon, feat_lat = feat_grid_axes()
    del df
    pid01 = province_01()
    pid05 = province_05(pid01)
    targets = build_targets()
    grid_totals = {sec: float(targets[sec][(pid01 > 0).ravel()].sum()) for sec in UNANCHORED}
    names = province_names()

    preds, pred_meta = predict_01(X, targets, pid01, n_trees)
    fields, census = split_05(preds)

    anchored, gates = {}, {}
    for y in years:
        print(f'-- year {y}')
        accounts = accounts_for(y, names)
        anch, facts = anchor(fields, preds, accounts, pid05, pid01, grid_totals)
        tag = f'NMVOC_cinei_005deg_{y}_v4' + ('_dryrun' if args.dry_run else '') + '.nc'
        path = os.path.join(args.product_dir, tag)
        write_product(path, y, anch, census, facts, accounts, pred_meta, pid05, args.dry_run)
        gate = gate_product(path, y, accounts, facts, census, pred_meta, pid05, args.dry_run)
        gp = os.path.join(args.gate_dir, f'nmvoc_v4_{y}' + ('_dryrun' if args.dry_run else '') + '.json')
        with open(gp, 'w') as f:
            json.dump(gate, f, indent=1, ensure_ascii=False)
        print(f'  gate {y}: {"PASS" if gate["pass"] else "FAIL"} -> {gp}')
        anchored[y], gates[y] = anch, gate

    diag = diagnostics(years, anchored, diag_cols, pid01, pid05, feat_lon, feat_lat)
    diag['dry_run'] = bool(args.dry_run)
    with open(args.diag_path, 'w') as f:
        json.dump(diag, f, indent=1)
    print(f'ALL GATES {"PASS" if all(g["pass"] for g in gates.values()) else "FAIL"}  TOTAL {time.time() - t0:.0f}s')
    return 0 if all(g['pass'] for g in gates.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
