#!/usr/bin/env python
"""CINEI v2.1 -- XGBoost downscaling A' (MEIC 0.1 deg target, 43 features).

v2 of A': MEIC's 8 native sectors are merged to the CINEI v2.1 sector
definition before training, so results are directly comparable to v3:

  energy         = POWER
  industry       = INDUSTRY + SOLVENT      (solvent folded into industry)
  residential    = RESIDENTIAL
  transportation = TRANSPORTATION
  agriculture    = AGRICULTURE + BIOMASS   (biomass burning folded into agri)
  shipping       = SHIPPING

  -> 6 sectors. MEIC has no Waste, so Waste (v3 GNFR-J) is NOT validated here.

Features: 43 merged CINEI v2.1 features (0.05 deg) downscaled to 0.1 deg by
2x2 block mean over valid pixels, plus lat/lon. CV: provincial emission-
balanced 5-fold (same as v3). Hyperparameters identical to v3. Models saved.

Run via SLURM (run_xgboost_Aprime_minimal_v2.sbatch).
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

ROOT = Path(CINEI_WORK + "/cinei_v2.1")
MEIC_NC = Path(CINEI_EMISSION_DATA + "/meic/MEIC0.1/NOx_0.1x0.1.nc")
FEAT_PARQUET = ROOT / "features_005/cinei_v21_features_all_005.parquet"
PROVINCE_NC = ROOT / "static/province_mask/china_province_id_01deg.nc"
OUT_DIR = ROOT / "outputs/Aprime_meic01"
MODEL_DIR = OUT_DIR / "models"

F_LON0, F_LAT0, F_RES, FW, FH = 70.0, 60.0, 0.05, 1600, 1000
T_W, T_H = 800, 500
BLOCK = 2

# MEIC 8 sectors -> CINEI v2.1 sectors (simple additive merge of NOx)
SECTOR_MAP = {
    "energy":         ["POWER"],
    "industry":       ["INDUSTRY", "SOLVENT"],
    "residential":    ["RESIDENTIAL"],
    "transportation": ["TRANSPORTATION"],
    "agriculture":    ["AGRICULTURE", "BIOMASS"],
    "shipping":       ["SHIPPING"],
}
# GNFR labels for comparison with v3
GNFR = {"energy": "A", "industry": "B", "residential": "C",
        "transportation": "F", "agriculture": "K", "shipping": "G"}

XGB_PARAMS = dict(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    tree_method="hist", n_jobs=-1, random_state=42,
)
N_FOLDS = 5
PROVINCE_REMAP = {20: 6, 13: 6}   # Macau, Hong Kong -> Guangdong


def downscale_block_mean(arr_005):
    a = arr_005.reshape(FH // BLOCK, BLOCK, FW // BLOCK, BLOCK)
    valid = np.isfinite(a) & (a != 0)
    s = np.where(valid, a, 0.0).sum(axis=(1, 3))
    c = valid.sum(axis=(1, 3))
    out = np.full((T_H, T_W), np.nan, dtype=np.float32)
    nz = c > 0
    out[nz] = (s[nz] / c[nz]).astype(np.float32)
    return out


def build_features():
    print(f"loading features: {FEAT_PARQUET}")
    df = pd.read_parquet(FEAT_PARQUET)
    feat_cols = [c for c in df.columns if c not in ("lon", "lat")]
    print(f"  {len(feat_cols)} feature columns, {len(df)} rows")
    cols, names = [], []
    for c in feat_cols:
        g01 = downscale_block_mean(df[c].values.reshape(FH, FW))
        cols.append(g01.flatten())
        names.append(c)
    X = np.stack(cols, axis=1).astype(np.float32)
    print(f"  feature matrix on 0.1 grid: {X.shape}")
    return X, names


def build_targets():
    """Merge MEIC NOx sectors to CINEI 6-sector definition, annual sum,
    laid out north-down to match the feature grid."""
    ds = xr.open_dataset(MEIC_NC, mask_and_scale=False)
    lat = ds.lat.values.astype(float)
    lat_descending = lat[1] < lat[0]

    def annual(varname):
        v = ds[f"NOx_{varname}"].values.astype(np.float32)   # (12,500,800)
        a = np.nan_to_num(v, nan=0.0).sum(axis=0)
        return a if lat_descending else a[::-1, :]

    targets = {}
    for cinei_sec, meic_list in SECTOR_MAP.items():
        acc = np.zeros((T_H, T_W), dtype=np.float32)
        for mv in meic_list:
            acc += annual(mv)
        targets[cinei_sec] = acc.flatten()
        print(f"  {cinei_sec:<14s} = {' + '.join(meic_list):<28s} "
              f"nonzero={np.count_nonzero(acc):>6,}, max={acc.max():.2e}")
    ds.close()
    return targets


def load_province_flat():
    ds = xr.open_dataset(PROVINCE_NC, mask_and_scale=False)
    lat = ds.lat.values.astype(float)
    arr = ds["province_id"].values.astype(np.int32)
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
    summ = [(f, fold_p[f], fold_e[f], sum(stats[p][1] for p in fold_p[f]))
            for f in range(n_folds)]
    return p2f, summ


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X, feat_names = build_features()
    print("\nbuilding merged targets:")
    targets = build_targets()
    province_flat = load_province_flat()

    lon = F_LON0 + (np.arange(T_W) + 0.5) * 0.1
    lat = F_LAT0 - (np.arange(T_H) + 0.5) * 0.1
    LON, LAT = np.meshgrid(lon, lat)
    X = np.concatenate([X, LAT.reshape(-1, 1), LON.reshape(-1, 1)], axis=1).astype(np.float32)
    feat_names = feat_names + ["latitude", "longitude"]
    print(f"\nfinal feature matrix: {X.shape}, {len(feat_names)} features")
    print(f"province cells inside China: {np.count_nonzero(province_flat):,}")

    metrics_all, importance_all = {}, {}

    for sec, meic_list in SECTOR_MAP.items():
        g = GNFR[sec]
        print(f"\n{'='*60}\nSector {sec} (GNFR-{g})\n{'='*60}")
        y = targets[sec]
        valid = (y > 0) & (province_flat > 0)
        Xv, yv, pv = X[valid], y[valid], province_flat[valid]
        if len(yv) < 100:
            print(f"  SKIP: only {len(yv)} positive samples")
            continue
        print(f"  training samples: {len(yv):,}, max emission {yv.max():.2e}")

        target_2d = y.reshape(T_H, T_W)
        pg_2d = province_flat.reshape(T_H, T_W)
        p2f, summ = assign_province_folds(pg_2d, target_2d, N_FOLDS)
        tot = sum(x[2] for x in summ)
        print("  fold balance:", ", ".join(
            f"F{f}:{100*te/tot:.0f}%" for f, _, te, _ in summ))

        groups = np.array([p2f[int(p)] for p in pv])
        cv = GroupKFold(n_splits=N_FOLDS)
        r2s, maes = [], []
        for tr, va in cv.split(Xv, yv, groups):
            m = XGBRegressor(**XGB_PARAMS)
            m.fit(Xv[tr], yv[tr], verbose=False)
            pred = np.maximum(m.predict(Xv[va]), 0)
            r2s.append(r2_score(yv[va], pred))
            maes.append(mean_absolute_error(yv[va], pred))
        r2m, r2sd = float(np.mean(r2s)), float(np.std(r2s))
        print(f"  provincial CV R2: {r2m:.4f} +/- {r2sd:.4f}")
        print("  per-fold:", ", ".join(f"{r:.3f}" for r in r2s))

        model = XGBRegressor(**XGB_PARAMS)
        model.fit(Xv, yv, verbose=False)
        model.save_model(str(MODEL_DIR / f"model_{sec}.json"))

        imp = model.feature_importances_
        idx = np.argsort(imp)[::-1]
        print("  top features:", ", ".join(
            f"{feat_names[i]}({imp[i]:.3f})" for i in idx[:8]))

        importance_all[sec] = {feat_names[i]: float(imp[i]) for i in range(len(feat_names))}
        metrics_all[sec] = dict(
            sector=sec, gnfr=g, meic_sources=meic_list,
            r2_mean=r2m, r2_std=r2sd, r2_per_fold=[float(r) for r in r2s],
            mae_mean=float(np.mean(maes)), n_samples=int(len(yv)),
            n_features=int(X.shape[1]),
            cv_method="Provincial 5-fold (emission-balanced)",
            target="MEIC 0.1deg NOx annual, merged to CINEI sectors", year="2017",
        )

    json.dump(metrics_all, open(OUT_DIR / "metrics_Aprime.json", "w"), indent=2)
    json.dump(importance_all, open(OUT_DIR / "importance_Aprime.json", "w"), indent=2)
    json.dump({"features": feat_names}, open(MODEL_DIR / "metadata.json", "w"), indent=2)

    # v3 baseline (CINEI v1.1 target, 22 feat, 0.25deg) for reference
    V3 = {"energy": 0.118, "industry": 0.524, "residential": 0.568,
          "transportation": 0.807, "agriculture": 0.656, "shipping": -0.074}
    print(f"\n{'='*60}\nA' vs v3 baseline "
          f"(DIFFERENT target/grid; reference only)\n{'='*60}")
    print(f"{'sector':<16}{'A* R2':>10}{'v3 R2':>10}{'delta':>10}")
    for sec in SECTOR_MAP:
        if sec not in metrics_all:
            continue
        a = metrics_all[sec]["r2_mean"]
        v = V3.get(sec, float("nan"))
        d = f"{a-v:+.3f}" if not np.isnan(v) else "n/a"
        print(f"{sec:<16}{a:>10.3f}{v:>10.3f}{d:>10}")

    print(f"\nsaved to {OUT_DIR}\nTOTAL {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
