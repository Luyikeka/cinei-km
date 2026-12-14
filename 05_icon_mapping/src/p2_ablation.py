#!/usr/bin/env python
"""
VOC line, P2: HCHO ablation B0 to H5 against the MEIC 0.1 deg NMVOC target
=========================================================================
Implements voc/notes/p2_evaluation_protocol.md (pre-registered 2026-09-10,
addenda 2026-09-11 and 2026-09-12). Everything that decides comparability
with the NOx v2.1 line is copied verbatim from
${CINEI_WORK}/cinei_v2.1/ddf_feature/src/ablation_ddf.py: the 0.05 to
0.1 block mean, the provincial emission-balanced 5-fold GroupKFold, the
XGBoost parameters, seed 42, the HK/Macau to Guangdong remap, and the
lat/lon columns that the DDf control appends to the 43 features. Any change
to those invalidates the comparison against the 22/39/43-feature controls.

Configurations (protocol section 3 plus the season swap of section 4b):
  B0   43 features as shipped (+ lat, lon, as in every CINEI control)
  B1   B0 minus old_TROPOMI_HCHO_2020
  H1   B1 + hcho_DJF
  H1J  B1 + hcho_JJA                       (the JJA-only swap, section 4b)
  H2   B1 + hcho_DJF + hcho_JJA
  H3   H2 + hcho_MAM + hcho_SON
  H4   H3 + ndays_DJF/MAM/JJA/SON
  H5   H4 + bio_mask

Targets: one gridded variable each, POWER, INDUSTRY, SOLVENT, RESIDENTIAL,
TRANSPORTATION scored; BIOMASS and SHIPPING run and reported, never scored
(addendum 2026-09-12: INDUSTRY and SOLVENT are scored separately as shapes
and anchored jointly). Annual ton/yr per cell from Mg/month, extensive, as
the NOx line.

HCHO features: the seasonal composites of voc/src/hcho_seasonal_composite.py
sit on a 800 x 1400 sub-box (70-140E, 15-55N) of the 1000 x 1600 features
lattice (70-150E, 10-60N); they are embedded by coordinate (NaN outside)
and then block-meaned with the same NaN-aware downscale as every other
feature. Note that downscale_block_mean treats exact zero as invalid, so a
0.05 cell-season with ndays = 0 contributes nothing, which is the intended
"no information" reading.

bio_mask (H5): hcho_JJA at 0.1 deg regressed by OLS on old_MODIS_LST_winter
and new_dw_trees over China-mask cells; a cell is flagged (1) where the
residual exceeds BIO_MASK_SD residual standard deviations, else 0, NaN where
hcho_JJA is NaN. The protocol says "exceed the fit"; the one-sigma threshold
is this script's reading and is recorded in the output for review.

Metric: out-of-fold R2 per sector, mean, std and per-fold list. Decision
rule (protocol section 5), evaluated against B0 on the same folds:
  1. mean R2 gain > 2 x std of B0's fold R2;
  2. per-fold gain positive in at least 4 of 5 folds;
  3. provincial closure not degraded: closure is measured BEFORE anchoring as
     the median over provinces of |ln(sum OOF prediction / sum target)|;
     after shape-normalisation the provincial totals equal the accounts by
     construction, so the pre-anchoring ratio is the quantity that can
     degrade. This reading is recorded for review.
The secondary POWER metric (Spearman over the 124 coal plants, at 0.05 deg
on the anchored production field) is a separate step on the adopted
configuration and is NOT computed here.

Dry run: --dry-run subsamples DRY_N valid cells per sector and uses a few
trees, so that every function is entered once on the login node in seconds.
The fold assignment is computed on the full grid even in the dry run, so
the printed folds are the real ones. The full run goes through sbatch
(voc/slurm/p2_ablation.sh).

Outputs (--out-dir): metrics_<year>.json (per config and sector: R2 stats,
per-fold list, closure, delta vs B0, decision flags), folds_<year>.json
(per sector: provinces per fold with emission shares), importance_<year>.json,
bio_mask_<year>.json. Models are not saved by the ablation.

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
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

# ---- verbatim from ablation_ddf.py (paths and the A' control constants) -----
ROOT = CINEI_WORK + '/cinei_v2.1'
FEAT_PARQUET = f'{ROOT}/features_005/cinei_v21_features_all_005.parquet'
PROVINCE_NC = f'{ROOT}/static/province_mask/china_province_id_01deg.nc'
PROVINCE_NAMES = f'{ROOT}/static/province_mask/province_id_mapping_01deg.csv'
MEIC_NC = CINEI_EMISSION_DATA + '/meic/MEIC0.1/VOC_0.1x0.1.nc'
HCHO_NC = CINEI_WORK + '/voc_data/hcho_seasonal/hcho_seasonal_{year}_005deg.nc'

F_LON0, F_LAT0, F_RES, FW, FH = 70.0, 60.0, 0.05, 1600, 1000
T_W, T_H = 800, 500
BLOCK = 2
XGB_PARAMS = dict(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    tree_method='hist', n_jobs=-1, random_state=42,
)
N_FOLDS = 5
PROVINCE_REMAP = {20: 6, 13: 6}   # Macau, Hong Kong -> Guangdong
# ---- end verbatim -------------------------------------------------------------

SCORED = ['POWER', 'INDUSTRY', 'SOLVENT', 'RESIDENTIAL', 'TRANSPORTATION']
REPORT_ONLY = ['BIOMASS', 'SHIPPING']
ANNUAL_HCHO = 'old_TROPOMI_HCHO_2020'
SEASONS = ('DJF', 'MAM', 'JJA', 'SON')
BIO_MASK_SD = 1.0
DRY_N = 1500
DRY_TREES = 5

CONFIGS = {
    'B0':  ('B0', []),
    'B1':  ('B1', []),
    'H1':  ('B1', ['hcho_DJF']),
    'H1J': ('B1', ['hcho_JJA']),
    'H2':  ('B1', ['hcho_DJF', 'hcho_JJA']),
    'H3':  ('B1', ['hcho_DJF', 'hcho_JJA', 'hcho_MAM', 'hcho_SON']),
    'H4':  ('B1', ['hcho_DJF', 'hcho_JJA', 'hcho_MAM', 'hcho_SON',
                   'ndays_DJF', 'ndays_MAM', 'ndays_JJA', 'ndays_SON']),
    'H5':  ('B1', ['hcho_DJF', 'hcho_JJA', 'hcho_MAM', 'hcho_SON',
                   'ndays_DJF', 'ndays_MAM', 'ndays_JJA', 'ndays_SON', 'bio_mask']),
}


# ---- verbatim from ablation_ddf.py --------------------------------------------
def downscale_block_mean(arr_005):
    a = arr_005.reshape(FH // BLOCK, BLOCK, FW // BLOCK, BLOCK)
    valid = np.isfinite(a) & (a != 0)
    s = np.where(valid, a, 0.0).sum(axis=(1, 3))
    c = valid.sum(axis=(1, 3))
    out = np.full((T_H, T_W), np.nan, dtype=np.float32)
    nz = c > 0
    out[nz] = (s[nz] / c[nz]).astype(np.float32)
    return out


def load_province_flat():
    ds = xr.open_dataset(PROVINCE_NC, mask_and_scale=False)
    lat = ds.lat.values.astype(float)
    arr = ds['province_id'].values.astype(np.int32)
    ds.close()
    if lat[1] > lat[0]:
        arr = arr[::-1, :]
    return arr.flatten()


def assign_province_folds(province_grid, target_emission, n_folds=5):
    pg = province_grid.copy()
    for src, dst in PROVINCE_REMAP.items():
        pg[province_grid == src] = dst
    stats = {}
    for pid in sorted(np.unique(pg[pg > 0])):
        m = pg == pid
        stats[int(pid)] = (float(target_emission[m].sum()), int(m.sum()))
    order = sorted(stats, key=lambda p: -stats[p][0])
    fold_e = [0.0] * n_folds
    fold_p = [[] for _ in range(n_folds)]
    p2f = {}
    for pid in order:
        f = int(np.argmin(fold_e))
        fold_p[f].append(pid)
        fold_e[f] += stats[pid][0]
        p2f[pid] = f
    for src, dst in PROVINCE_REMAP.items():
        p2f[src] = p2f.get(dst, 0)
    return p2f


def build_base_features():
    df = pd.read_parquet(FEAT_PARQUET)
    feat_cols = [c for c in df.columns if c not in ('lon', 'lat')]
    cols = [downscale_block_mean(df[c].values.reshape(FH, FW)).flatten()
            for c in feat_cols]
    X = np.stack(cols, axis=1).astype(np.float32)
    return X, feat_cols


def add_latlon(X, names):
    lon = F_LON0 + (np.arange(T_W) + 0.5) * 0.1
    lat = F_LAT0 - (np.arange(T_H) + 0.5) * 0.1
    LON, LAT = np.meshgrid(lon, lat)
    X = np.concatenate([X, LAT.reshape(-1, 1), LON.reshape(-1, 1)],
                       axis=1).astype(np.float32)
    return X, names + ['latitude', 'longitude']


def feat_grid_axes():
    df = pd.read_parquet(FEAT_PARQUET, columns=['lon', 'lat'])
    lon2d = df.lon.values.reshape(FH, FW)
    lat2d = df.lat.values.reshape(FH, FW)
    return lon2d[0, :], lat2d[:, 0]          # feat_lon (asc), feat_lat (desc)
# ---- end verbatim -------------------------------------------------------------


def build_targets():
    """Annual ton/yr per 0.1 cell, one array per gridded variable, lat descending."""
    ds = xr.open_dataset(MEIC_NC, mask_and_scale=False)
    lat = ds.lat.values.astype(float)
    lat_descending = lat[1] < lat[0]
    targets = {}
    for sec in SCORED + REPORT_ONLY:
        v = ds[f'VOC_{sec}'].values.astype(np.float32)
        a = np.nan_to_num(v, nan=0.0).sum(axis=0)
        targets[sec] = (a if lat_descending else a[::-1, :]).flatten()
    ds.close()
    return targets


def build_hcho_features(year, feat_lon, feat_lat):
    """Seasonal composites embedded on the features lattice, then block-meaned."""
    ds = xr.open_dataset(HCHO_NC.format(year=year))
    assert int(ds.attrs.get('product_year', year)) == year, ds.attrs.get('product_year')
    out, meta = {}, {'file': HCHO_NC.format(year=year), 'embedded': {}}
    for s in SEASONS:
        for kind in ('hcho', 'ndays'):
            name = f'{kind}_{s}'
            da = ds[name].astype(np.float32)
            al = da.reindex(lat=feat_lat, lon=feat_lon, method='nearest',
                            tolerance=0.001, fill_value=np.nan)
            a005 = al.values.astype(np.float32)
            assert a005.shape == (FH, FW), a005.shape
            a01 = downscale_block_mean(a005).flatten()
            out[name] = a01
            meta['embedded'][name] = {
                'valid_005': int(np.isfinite(a005).sum()),
                'valid_01': int(np.isfinite(a01).sum()),
            }
    ds.close()
    return out, meta


def build_bio_mask(hcho_jja, X_base, base_names, province_flat):
    """OLS of hcho_JJA on LST_winter and dw_trees over China; flag residual > k sd."""
    lst = X_base[:, base_names.index('old_MODIS_LST_winter')]
    trees = X_base[:, base_names.index('new_dw_trees')]
    fit = np.isfinite(hcho_jja) & np.isfinite(lst) & np.isfinite(trees) & (province_flat > 0)
    A = np.column_stack([lst[fit], trees[fit], np.ones(fit.sum())]).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, hcho_jja[fit].astype(np.float64), rcond=None)
    resid = hcho_jja[fit] - A @ coef
    sd = float(resid.std())
    mask = np.full(hcho_jja.shape, np.nan, dtype=np.float32)
    mask[fit] = (resid > BIO_MASK_SD * sd).astype(np.float32)
    meta = {'regressors': ['old_MODIS_LST_winter', 'new_dw_trees', 'const'],
            'coef': [float(c) for c in coef], 'resid_sd': sd, 'threshold_sd': BIO_MASK_SD,
            'n_fit': int(fit.sum()), 'flagged_fraction': float(np.nanmean(mask[fit])),
            'r2_of_fit': float(1 - resid.var() / hcho_jja[fit].var())}
    return mask, meta


def province_names():
    df = pd.read_csv(PROVINCE_NAMES)
    return {int(r.province_id): str(r.NAME_1) for r in df.itertuples()}


def fold_report(p2f, province_flat, y, names):
    pg = province_flat.copy()
    for src, dst in PROVINCE_REMAP.items():
        pg[province_flat == src] = dst
    total = float(y[pg > 0].sum())
    folds = []
    for f in range(N_FOLDS):
        pids = sorted(p for p, ff in p2f.items() if ff == f and p not in PROVINCE_REMAP)
        rows = []
        for p in pids:
            e = float(y[pg == p].sum())
            rows.append({'id': p, 'name': names.get(p, str(p)),
                         'share_pct': round(100 * e / total, 2) if total > 0 else 0.0})
        rows.sort(key=lambda r: -r['share_pct'])
        folds.append({'fold': f, 'share_pct': round(sum(r['share_pct'] for r in rows), 2),
                      'n_cells': int(np.isin(pg, pids).sum() if pids else 0), 'provinces': rows})
    return folds


def closure_stats(y, oof, province_flat):
    """Pre-anchoring provincial closure: |ln(sum OOF pred / sum target)| per province."""
    pg = province_flat.copy()
    for src, dst in PROVINCE_REMAP.items():
        pg[province_flat == src] = dst
    ratios = {}
    for p in sorted(np.unique(pg[pg > 0])):
        m = pg == p
        ty, tp = float(y[m].sum()), float(oof[m].sum())
        if ty > 0:
            ratios[int(p)] = tp / ty if tp > 0 else np.nan
    r = np.array([v for v in ratios.values()])
    al = np.abs(np.log(r[np.isfinite(r) & (r > 0)]))
    return {'median_abslog': float(np.median(al)) if al.size else np.nan,
            'max_abslog': float(al.max()) if al.size else np.nan,
            'n_within_25pct': int((al <= np.log(1.25)).sum()),
            'n_provinces': int(len(ratios)),
            'ratio_by_province': {k: (None if not np.isfinite(v) else round(float(v), 4))
                                  for k, v in ratios.items()}}


def run_config(name, X, feat_names, targets, province_flat, sectors, args, names, folds_out):
    print(f"\n{'#' * 64}\n# CONFIG {name}  ({X.shape[1]} features)\n{'#' * 64}")
    params = dict(XGB_PARAMS, n_jobs=args.n_jobs)
    if args.dry_run:
        params['n_estimators'] = DRY_TREES
    metrics, importance = {}, {}
    for sec in sectors:
        y = targets[sec]
        valid = (y > 0) & (province_flat > 0)
        p2f = assign_province_folds(province_flat.reshape(T_H, T_W),
                                    y.reshape(T_H, T_W), N_FOLDS)
        if sec not in folds_out:
            folds_out[sec] = fold_report(p2f, province_flat, y, names)
        idx = np.flatnonzero(valid)
        if args.dry_run:
            rng = np.random.default_rng(42)
            idx = np.sort(rng.choice(idx, min(DRY_N, idx.size), replace=False))
        Xv, yv, pv = X[idx], y[idx], province_flat[idx]
        if len(yv) < 100:
            print(f'  {sec:<14s} skipped, {len(yv)} samples')
            continue
        groups = np.array([p2f[int(p)] for p in pv])
        cv = GroupKFold(n_splits=N_FOLDS)
        r2s, maes = [], []
        oof = np.zeros_like(yv)
        for tr, va in cv.split(Xv, yv, groups):
            m = XGBRegressor(**params)
            m.fit(Xv[tr], yv[tr], verbose=False)
            pred = np.maximum(m.predict(Xv[va]), 0)
            oof[va] = pred
            if len(va) < 2:          # only reachable in a dry-run subsample
                print(f'  {sec:<14s} fold with {len(va)} validation cell(s); R2 undefined')
            r2s.append(r2_score(yv[va], pred) if len(va) >= 2 else np.nan)
            maes.append(mean_absolute_error(yv[va], pred))
        r2m, r2sd = float(np.nanmean(r2s)), float(np.nanstd(r2s))
        oof_full = np.zeros_like(y)
        oof_full[idx] = oof
        y_sub = np.zeros_like(y)
        y_sub[idx] = yv
        clo = closure_stats(y_sub, oof_full, province_flat)
        print(f'  {sec:<14s} R2 {r2m:.4f} +/- {r2sd:.4f}  per-fold '
              f'[{", ".join(f"{r:.3f}" for r in r2s)}]  closure med|ln r| {clo["median_abslog"]:.3f}')

        model = XGBRegressor(**params)
        model.fit(Xv, yv, verbose=False)
        imp = model.feature_importances_
        importance[sec] = {feat_names[i]: float(imp[i]) for i in range(len(feat_names))}
        metrics[sec] = dict(
            sector=sec, config=name, scored=sec in SCORED,
            r2_mean=r2m, r2_std=r2sd, r2_per_fold=[float(r) for r in r2s],
            mae_mean=float(np.mean(maes)), n_samples=int(len(yv)),
            n_features=int(X.shape[1]), features=list(feat_names),
            closure=clo,
            cv_method='Provincial 5-fold (emission-balanced), verbatim ablation_ddf.py',
            target=f'MEIC 0.1deg VOC_{sec} annual ton/yr per cell',
        )
    return metrics, importance


def decide(all_metrics):
    """Protocol section 5 against B0, same folds. Adds delta and flags in place."""
    b0 = all_metrics.get('B0', {})
    for cfg, per_sec in all_metrics.items():
        for sec, m in per_sec.items():
            if sec not in b0:
                continue
            ref = b0[sec]
            d = np.array(m['r2_per_fold']) - np.array(ref['r2_per_fold'])
            m['delta_r2_mean_vs_B0'] = float(m['r2_mean'] - ref['r2_mean'])
            m['delta_r2_per_fold_vs_B0'] = [float(x) for x in d]
            c1 = m['delta_r2_mean_vs_B0'] > 2 * ref['r2_std']
            c2 = int((d > 0).sum()) >= 4
            c3 = m['closure']['median_abslog'] <= ref['closure']['median_abslog']
            m['rule'] = {'c1_gain_gt_2sd_B0': bool(c1), 'c2_pos_in_4of5_folds': bool(c2),
                         'c3_closure_not_degraded': bool(c3),
                         'adopted': bool(c1 and c2 and c3 and cfg != 'B0' and m['scored'])}


def print_summary(all_metrics, sectors):
    print(f"\n{'=' * 78}\nOOF R2 by config and sector (delta vs B0; * = all three rule criteria)\n{'=' * 78}")
    print(f"{'config':<6}" + ''.join(f'{s[:12]:>15}' for s in sectors))
    for cfg, per_sec in all_metrics.items():
        cells = []
        for s in sectors:
            m = per_sec.get(s)
            if m is None:
                cells.append(f'{"-":>14}')
                continue
            star = '*' if m.get('rule', {}).get('adopted') else ' '
            cells.append(f'{m["r2_mean"]:8.3f} {m.get("delta_r2_mean_vs_B0", 0):+6.3f}{star}'.rjust(15))
        print(f'{cfg:<6}' + ''.join(cells))


def print_folds(folds_out):
    for sec, folds in folds_out.items():
        print(f'\nfolds for {sec} (share of the sector grid total within the China mask):')
        for f in folds:
            provs = ', '.join(f'{r["name"]} {r["share_pct"]:.1f}' for r in f['provinces'])
            print(f'  fold {f["fold"]}  {f["share_pct"]:5.1f}%  {f["n_cells"]:6d} cells  {provs}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, default=2021, choices=(2021, 2022, 2023))
    ap.add_argument('--out-dir', default='voc/outputs/p2_ablation')
    ap.add_argument('--dry-run', action='store_true',
                    help=f'{DRY_N} cells per sector, {DRY_TREES} trees; every path entered once')
    ap.add_argument('--n-jobs', type=int, default=4)
    ap.add_argument('--configs', default=','.join(CONFIGS), help='comma list, subset of ' + ','.join(CONFIGS))
    ap.add_argument('--sectors', default=','.join(SCORED + REPORT_ONLY))
    args = ap.parse_args()
    configs = [c for c in args.configs.split(',') if c]
    sectors = [s for s in args.sectors.split(',') if s]
    assert all(c in CONFIGS for c in configs), configs
    assert all(s in SCORED + REPORT_ONLY for s in sectors), sectors
    assert 'B0' in configs, 'B0 is the reference and must be run'
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f'{args.year}' + ('_dryrun' if args.dry_run else '')
    print(f'P2 ablation year {args.year} dry_run={args.dry_run} configs={configs} sectors={sectors}')

    Xb, base_names = build_base_features()
    assert Xb.shape[1] == 43, Xb.shape
    assert ANNUAL_HCHO in base_names
    feat_lon, feat_lat = feat_grid_axes()
    hcho, hcho_meta = build_hcho_features(args.year, feat_lon, feat_lat)
    targets = build_targets()
    province_flat = load_province_flat()
    names = province_names()
    bio_mask, bio_meta = build_bio_mask(hcho['hcho_JJA'], Xb, base_names, province_flat)
    hcho['bio_mask'] = bio_mask
    print(f'features: 43 base; hcho valid 0.1 cells ' +
          ', '.join(f'{k} {v["valid_01"]}' for k, v in hcho_meta['embedded'].items() if k.startswith('hcho')))
    print(f'bio_mask: fit on {bio_meta["n_fit"]} cells, R2 {bio_meta["r2_of_fit"]:.3f}, '
          f'flagged {100 * bio_meta["flagged_fraction"]:.1f}% at {BIO_MASK_SD} sd')

    keep_b1 = [i for i, n in enumerate(base_names) if n != ANNUAL_HCHO]
    bases = {'B0': (Xb, base_names),
             'B1': (Xb[:, keep_b1], [base_names[i] for i in keep_b1])}
    all_metrics, all_importance, folds_out = {}, {}, {}
    for cfg in configs:
        base, extras = CONFIGS[cfg]
        X0, n0 = bases[base]
        X = np.column_stack([X0] + [hcho[e] for e in extras]) if extras else X0
        X, nm = add_latlon(X.astype(np.float32), list(n0) + extras)
        met, imp = run_config(cfg, X, nm, targets, province_flat, sectors, args, names, folds_out)
        all_metrics[cfg] = met
        all_importance[cfg] = imp
    decide(all_metrics)

    header = {'year': args.year, 'dry_run': args.dry_run, 'dry_n': DRY_N if args.dry_run else None,
              'n_estimators': DRY_TREES if args.dry_run else XGB_PARAMS['n_estimators'],
              'xgb_params': {k: v for k, v in XGB_PARAMS.items() if k != 'n_jobs'},
              'configs': {c: CONFIGS[c] for c in configs}, 'hcho': hcho_meta,
              'closure_definition': 'pre-anchoring, median over provinces of |ln(sum OOF pred / sum target)|',
              'protocol': 'voc/notes/p2_evaluation_protocol.md'}
    json.dump({'header': header, 'metrics': all_metrics},
              open(f'{args.out_dir}/metrics_{tag}.json', 'w'), indent=1)
    json.dump({'header': header, 'folds': folds_out},
              open(f'{args.out_dir}/folds_{tag}.json', 'w'), indent=1)
    json.dump(all_importance, open(f'{args.out_dir}/importance_{tag}.json', 'w'), indent=1)
    json.dump(bio_meta, open(f'{args.out_dir}/bio_mask_{tag}.json', 'w'), indent=1)
    print_summary(all_metrics, sectors)
    print_folds(folds_out)
    print(f'\nsaved to {args.out_dir} (tag {tag})  TOTAL {time.time() - t0:.1f}s')


if __name__ == '__main__':
    sys.exit(main())
