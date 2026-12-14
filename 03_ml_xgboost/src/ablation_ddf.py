#!/usr/bin/env python
"""Step 0 ablation: A' (MEIC 0.1 deg target) with external DDf-side products.

Reruns the exact A' provincial-CV ablation of
../scripts/xgboost_downscale_nox_Aprime.py, adding the ingested external NOx
products as candidate features:

  chen_nox   : Chen et al. (2026) TROPOMI top-down anthropogenic NOx emission
               (0.05 deg), aligned to the features_005 grid, zero outside its
               coverage. Default the 2019 field (configurable to the 6-year
               mean).
  beirle_nox : Beirle et al. (2023) v2 point-source NOx (kg/s), rasterized to
               the 0.05 features grid (summed per cell).

Both new features pass through the SAME 0.05 -> 0.1 block-mean-over-valid
downscaling and the SAME provincial emission-balanced 5-fold GroupKFold CV as
the 43-feature control, so R2 deltas are attributable only to the added
features. Everything is written to outputs/Aprime_ddf/ ONLY.

Configs run (each = 43 base features + lat/lon + the listed extras):
  base43      : reproduces Aprime_meic01 (sanity check, must match to ~1e-6)
  chen        : + chen_nox
  beirle      : + beirle_nox
  chen_beirle : + chen_nox + beirle_nox   (the "43+ddf" set)

CV, hyperparameters, seed, target merge, and province remap are copied verbatim
from the A' control; any change here would invalidate the 22/39/43 comparison.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")
import argparse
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
DDF_ROOT = ROOT / "ddf_feature"
CHEN_DIR = DDF_ROOT / "data/external/chen2026_zenodo"
BEIRLE_CSV = DDF_ROOT / "data/external/beirle2023/catalog_v2.0_total.csv"
OUT_DIR = ROOT / "outputs/Aprime_ddf"          # WRITE target (allowed)
MODEL_DIR = OUT_DIR / "models"

F_LON0, F_LAT0, F_RES, FW, FH = 70.0, 60.0, 0.05, 1600, 1000
T_W, T_H = 800, 500
BLOCK = 2

# ---- verbatim from the A' control -------------------------------------------
SECTOR_MAP = {
    "energy":         ["POWER"],
    "industry":       ["INDUSTRY", "SOLVENT"],
    "residential":    ["RESIDENTIAL"],
    "transportation": ["TRANSPORTATION"],
    "agriculture":    ["AGRICULTURE", "BIOMASS"],
    "shipping":       ["SHIPPING"],
}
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


def build_targets():
    ds = xr.open_dataset(MEIC_NC, mask_and_scale=False)
    lat = ds.lat.values.astype(float)
    lat_descending = lat[1] < lat[0]

    def annual(varname):
        v = ds[f"NOx_{varname}"].values.astype(np.float32)
        a = np.nan_to_num(v, nan=0.0).sum(axis=0)
        return a if lat_descending else a[::-1, :]

    targets = {}
    for cinei_sec, meic_list in SECTOR_MAP.items():
        acc = np.zeros((T_H, T_W), dtype=np.float32)
        for mv in meic_list:
            acc += annual(mv)
        targets[cinei_sec] = acc.flatten()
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
    return p2f


# ---- new: external DDf-side candidate features -------------------------------
def feat_grid_axes():
    df = pd.read_parquet(FEAT_PARQUET, columns=["lon", "lat"])
    lon2d = df.lon.values.reshape(FH, FW)
    lat2d = df.lat.values.reshape(FH, FW)
    return lon2d[0, :], lat2d[:, 0]          # feat_lon (asc), feat_lat (desc)


def build_chen(feat_lon, feat_lat, which="2019"):
    """Chen NOx (0.05) aligned to the features grid, zero outside coverage."""
    if which == "mean":
        arrs = []
        for y in range(2019, 2025):
            d = xr.open_dataset(CHEN_DIR / f"CHN_NOx_{y}.nc")
            arrs.append(d.NOx_emission)
        em = xr.concat(arrs, dim="y").mean("y")
    else:
        d = xr.open_dataset(CHEN_DIR / f"CHN_NOx_{which}.nc")
        em = d.NOx_emission
    al = em.reindex(lat=feat_lat, lon=feat_lon, method="nearest",
                    tolerance=0.001, fill_value=0.0)
    return al.values.astype(np.float32).flatten()


def build_beirle(feat_lon, feat_lat):
    """Beirle v2 point NOx (kg/s) rasterized (summed) to the 0.05 grid."""
    be = pd.read_csv(BEIRLE_CSV, comment="#")
    grid = np.zeros((FH, FW), np.float32)
    for lon, lat, E in zip(be.lon.values, be.lat.values, be.E.values):
        c = int((lon - F_LON0) // F_RES)
        r = int((F_LAT0 - lat) // F_RES)
        if 0 <= r < FH and 0 <= c < FW:
            grid[r, c] += E
    return grid.flatten()


def build_base_features():
    df = pd.read_parquet(FEAT_PARQUET)
    feat_cols = [c for c in df.columns if c not in ("lon", "lat")]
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
    return X, names + ["latitude", "longitude"]


def run_config(name, X, feat_names, targets, province_flat):
    print(f"\n{'#'*64}\n# CONFIG {name}  ({X.shape[1]} features)\n{'#'*64}")
    metrics, importance = {}, {}
    for sec, meic_list in SECTOR_MAP.items():
        g = GNFR[sec]
        y = targets[sec]
        valid = (y > 0) & (province_flat > 0)
        Xv, yv, pv = X[valid], y[valid], province_flat[valid]
        if len(yv) < 100:
            continue
        p2f = assign_province_folds(province_flat.reshape(T_H, T_W),
                                    y.reshape(T_H, T_W), N_FOLDS)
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
        print(f"  {sec:<14s} GNFR-{g}: R2 {r2m:.4f} +/- {r2sd:.4f}  "
              f"per-fold [{', '.join(f'{r:.3f}' for r in r2s)}]")

        model = XGBRegressor(**XGB_PARAMS)
        model.fit(Xv, yv, verbose=False)
        model.save_model(str(MODEL_DIR / f"model_{name}_{sec}.json"))
        imp = model.feature_importances_
        importance[sec] = {feat_names[i]: float(imp[i])
                           for i in range(len(feat_names))}
        metrics[sec] = dict(
            sector=sec, gnfr=g, config=name,
            r2_mean=r2m, r2_std=r2sd, r2_per_fold=[float(r) for r in r2s],
            mae_mean=float(np.mean(maes)), n_samples=int(len(yv)),
            n_features=int(X.shape[1]),
            cv_method="Provincial 5-fold (emission-balanced)",
            target="MEIC 0.1deg NOx annual, merged to CINEI sectors",
        )
    return metrics, importance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chen", default="2019",
                    help="Chen year (2019..2024) or 'mean'")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    Xb, base_names = build_base_features()
    feat_lon, feat_lat = feat_grid_axes()
    chen_flat = build_chen(feat_lon, feat_lat, which=args.chen)
    beirle_flat = build_beirle(feat_lon, feat_lat)
    chen_01 = downscale_block_mean(chen_flat.reshape(FH, FW)).flatten()
    beirle_01 = downscale_block_mean(beirle_flat.reshape(FH, FW)).flatten()

    targets = build_targets()
    province_flat = load_province_flat()

    configs = {
        "base43":      (Xb, base_names),
        "chen":        (np.column_stack([Xb, chen_01]), base_names + [f"chen_nox_{args.chen}"]),
        "beirle":      (np.column_stack([Xb, beirle_01]), base_names + ["beirle_nox"]),
        "chen_beirle": (np.column_stack([Xb, chen_01, beirle_01]),
                        base_names + [f"chen_nox_{args.chen}", "beirle_nox"]),
    }

    all_metrics, all_importance = {}, {}
    for name, (Xc, nm) in configs.items():
        Xc, nm = add_latlon(Xc, nm)
        met, imp = run_config(name, Xc, nm, targets, province_flat)
        all_metrics[name] = met
        all_importance[name] = imp

    json.dump(all_metrics, open(OUT_DIR / "metrics_ddf.json", "w"), indent=2)
    json.dump(all_importance, open(OUT_DIR / "importance_ddf.json", "w"), indent=2)

    # A/B focused comparison table
    print(f"\n{'='*64}\nSector A (energy) / B (industry): R2 by config\n{'='*64}")
    print(f"{'config':<14}{'A (energy)':>14}{'B (industry)':>14}")
    for name in configs:
        a = all_metrics[name].get("energy", {}).get("r2_mean", float("nan"))
        b = all_metrics[name].get("industry", {}).get("r2_mean", float("nan"))
        print(f"{name:<14}{a:>14.4f}{b:>14.4f}")
    print(f"\nsaved to {OUT_DIR}\nTOTAL {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
