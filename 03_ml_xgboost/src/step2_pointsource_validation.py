#!/usr/bin/env python
"""Step 2: point-source validation of the production sector-A field.

Integrates the CINEI v2.1 sector A (GNFR-A, energy) emission field within a 15 km
radius of each of the 124 coal plants and compares, three ways, against:

  Chen et al. (2026)  per-plant NOx from the TROPOMI DDf inversion  [kg/s]
                      (columns e2019 / e2024 of china_coalplants_124.csv, which the
                      Session 1 discovery confirmed are sourced from the Chen xlsx)
  Beirle et al. (2023) v2 point-source catalog                      [kg/s]
                      (catalog entries falling within the same 15 km radius, summed)

Method, and why:
  - The model is trained at 0.1 deg against MEIC (that is the A' target), but it is
    APPLIED at 0.05 deg. That is the whole point of the downscaling: the 0.05
    features carry sub-MEIC structure. Integrating at 0.1 would be meaningless here,
    because a 15 km radius spans only 1-2 cells of a 0.1 deg grid, whereas at 0.05
    deg (about 5.5 km x 4.6 km at 35N) it covers ~25-30 cells.
  - CINEI anchors ABSOLUTE MAGNITUDE to MEIC, so the predicted 0.05 field is rescaled
    so its China total equals the MEIC annual NOx_POWER total. Only then are the
    per-plant integrals comparable in mass units. Without the anchor we would be
    comparing an arbitrary XGBoost output scale against kg/s.
  - Units: MEIC is Mg/month per cell; annual Mg/yr converts to kg/s by
    1000 / (365.25 * 86400) = 3.1689e-5.

This is a VALIDATION, not a fit. Nothing here feeds back into the model.

  python src/step2_pointsource_validation.py
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from xgboost import XGBRegressor

from ablation_ddf import (
    FEAT_PARQUET, XGB_PARAMS, FH, FW,
    build_targets, load_province_flat, downscale_block_mean, feat_grid_axes,
)
from ablation_ddf_layers import build_ddf

ROOT = Path(CINEI_WORK + "/cinei_v2.1")
PLANTS = ROOT / "china_coalplants_124.csv"
BEIRLE = ROOT / "ddf_feature/data/external/beirle2023/catalog_v2.0_total.csv"
OUT = ROOT / "ddf_feature/outputs/step2"
NOTES = ROOT / "ddf_feature/notes"

RADIUS_KM = 15.0
MG_PER_YR_TO_KG_PER_S = 1000.0 / (365.25 * 86400.0)      # 3.1689e-5
R_EARTH = 6371.0


def haversine_km(lat0, lon0, lat, lon):
    p = np.pi / 180.0
    dlat = (lat - lat0) * p
    dlon = (lon - lon0) * p
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat0 * p) * np.cos(lat * p) * np.sin(dlon / 2) ** 2)
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- production feature matrix: 43 + ddf_cold + ddf_warm, at BOTH resolutions
    print("building features ...")
    df = pd.read_parquet(FEAT_PARQUET)
    base_cols = [c for c in df.columns if c not in ("lon", "lat")]
    feat_lon, feat_lat = feat_grid_axes()

    X05 = [df[c].values.astype(np.float32) for c in base_cols]
    for tag in ("cold", "warm"):
        X05.append(build_ddf(feat_lon, feat_lat, tag))
    names = base_cols + ["ddf_cold", "ddf_warm"]

    # 0.1 deg training matrix = block-mean of the same columns (identical to the ablation)
    X01 = np.stack([downscale_block_mean(c.reshape(FH, FW)).flatten() for c in X05],
                   axis=1).astype(np.float32)
    X05 = np.stack(X05, axis=1).astype(np.float32)

    # lat/lon appended exactly as in the ablation
    lon01 = 70.0 + (np.arange(800) + 0.5) * 0.1
    lat01 = 60.0 - (np.arange(500) + 0.5) * 0.1
    LO, LA = np.meshgrid(lon01, lat01)
    X01 = np.column_stack([X01, LA.ravel(), LO.ravel()]).astype(np.float32)
    X05 = np.column_stack([X05, df.lat.values, df.lon.values]).astype(np.float32)
    names = names + ["latitude", "longitude"]

    # ---- train sector A on the 0.1 MEIC target, apply at 0.05
    targets = build_targets()
    prov = load_province_flat()
    y = targets["energy"]
    # Train on ALL China cells INCLUDING ZEROS, matching the production pipeline
    # (scripts/xgboost_downscale_nox_v3.py sets y = nan_to_num(y, 0) and trains on the
    # full grid). The A' ABLATION masks to y > 0, but that is an EVALUATION choice for
    # measuring CV skill on emitting cells; carrying it into a production prediction is
    # wrong, because a model that never saw a zero emits a spurious background on the
    # ~300k non-emitting cells, which the national anchor then normalizes, crushing the
    # plant share. That defect produced the first (discarded) Step 2 result.
    m = prov > 0
    print(f"training GNFR-A on {m.sum():,} China cells "
          f"({(y[m] > 0).sum():,} emitting, {(y[m] == 0).sum():,} zero) "
          f"(43 + ddf_cold + ddf_warm)")
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X01[m], y[m], verbose=False)

    pred05 = np.maximum(model.predict(X05), 0.0)      # Mg/yr-ish, arbitrary scale

    # restrict to China land (province mask is 0.1 -> upsample by 2x2 nearest)
    prov05 = np.repeat(np.repeat(prov.reshape(500, 800), 2, axis=0), 2, axis=1).ravel()
    pred05 = np.where(prov05 > 0, pred05, 0.0)

    # ---- MEIC anchoring: the CINEI convention
    meic_total = float(y[prov > 0].sum())             # Mg/yr, China
    scale = meic_total / pred05.sum()
    field = (pred05 * scale).reshape(FH, FW)          # Mg/yr per 0.05 cell
    print(f"MEIC NOx_POWER China total : {meic_total:,.0f} Mg/yr "
          f"({meic_total * MG_PER_YR_TO_KG_PER_S:.1f} kg/s)")
    print(f"anchor scale factor        : {scale:.4e}")

    meic01 = y.reshape(500, 800)          # MEIC NOx_POWER, Mg/yr per 0.1 cell

    lat05 = df.lat.values.reshape(FH, FW)[:, 0]
    lon05 = df.lon.values.reshape(FH, FW)[0, :]

    # ---- 15 km integration
    plants = pd.read_csv(PLANTS)
    be = pd.read_csv(BEIRLE, comment="#")
    rows = []
    for _, p in plants.iterrows():
        # bounding box then exact haversine
        dlat = RADIUS_KM / 111.0
        dlon = RADIUS_KM / (111.0 * np.cos(np.radians(p.latitude)))
        jj = np.where(np.abs(lat05 - p.latitude) <= dlat)[0]
        ii = np.where(np.abs(lon05 - p.longitude) <= dlon)[0]
        if jj.size == 0 or ii.size == 0:
            continue
        LAg, LOg = np.meshgrid(lat05[jj], lon05[ii], indexing="ij")
        d = haversine_km(p.latitude, p.longitude, LAg, LOg)
        inside = d <= RADIUS_KM
        cinei_mg = float(field[np.ix_(jj, ii)][inside].sum())

        # CONTROL: what does MEIC itself put in this disc? If MEIC also puts
        # nothing at the plants, the model is faithfully reproducing its training
        # target and the failure is MEIC's spatial allocation, not our downscaling.
        jm = np.where(np.abs(lat01 - p.latitude) <= dlat)[0]
        im = np.where(np.abs(lon01 - p.longitude) <= dlon)[0]
        meic_mg = 0.0
        if jm.size and im.size:
            LAm, LOm = np.meshgrid(lat01[jm], lon01[im], indexing="ij")
            dm = haversine_km(p.latitude, p.longitude, LAm, LOm)
            meic_mg = float(meic01[np.ix_(jm, im)][dm <= RADIUS_KM].sum())

        db = haversine_km(p.latitude, p.longitude, be.lat.values, be.lon.values)
        beirle_kgs = float(be.E.values[db <= RADIUS_KM].sum())

        rows.append(dict(
            name=p["name"], lon=p.longitude, lat=p.latitude,
            n_cells=int(inside.sum()),
            cinei_kgs=cinei_mg * MG_PER_YR_TO_KG_PER_S,
            meic_kgs=meic_mg * MG_PER_YR_TO_KG_PER_S,
            chen_2019_kgs=float(p.e2019), chen_2024_kgs=float(p.e2024),
            chen_mean_kgs=0.5 * (float(p.e2019) + float(p.e2024)),
            beirle_kgs=beirle_kgs,
            beirle_matched=int((db <= RADIUS_KM).sum()),
        ))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "step2_pointsource_15km.csv", index=False)

    print(f"\n{'=' * 72}\nStep 2: {RADIUS_KM:.0f} km integration around {len(r)} plants\n{'=' * 72}")
    print(f"cells per plant (0.05 deg): median {r.n_cells.median():.0f}")
    print(f"plants with a Beirle match within {RADIUS_KM:.0f} km: "
          f"{(r.beirle_matched > 0).sum()}/{len(r)}")

    print(f"\n{'product':<16}{'median kg/s':>13}{'sum kg/s':>12}")
    natl = meic_total * MG_PER_YR_TO_KG_PER_S
    print(f"{'product':<16}{'median kg/s':>13}{'sum kg/s':>12}{'% of national':>14}")
    for c, lab in [("cinei_kgs", "CINEI v2.1 A"), ("meic_kgs", "MEIC (control)"),
                   ("chen_2019_kgs", "Chen 2019"), ("chen_2024_kgs", "Chen 2024"),
                   ("beirle_kgs", "Beirle v2")]:
        print(f"{lab:<16}{r[c].median():>13.3f}{r[c].sum():>12.1f}"
              f"{100 * r[c].sum() / natl:>13.1f}%")
    print(f"\n  national MEIC NOx_POWER total: {natl:.1f} kg/s")
    print(f"  uniform-area expectation for the 124 discs: "
          f"{100 * r.n_cells.sum() / (prov05 > 0).sum():.2f}% of national")

    # ---- three-way agreement (log space; these span orders of magnitude)
    print(f"\n{'=' * 72}\nAgreement (Spearman on values, Pearson on log10, matched plants)\n{'=' * 72}")
    pairs = [("cinei_kgs", "chen_mean_kgs"), ("meic_kgs", "chen_mean_kgs"),
             ("cinei_kgs", "meic_kgs"), ("cinei_kgs", "beirle_kgs"),
             ("chen_mean_kgs", "beirle_kgs")]
    agree = {}
    for a, b in pairs:
        ok = (r[a] > 0) & (r[b] > 0)
        sr = stats.spearmanr(r[a][ok], r[b][ok]).statistic
        pr = stats.pearsonr(np.log10(r[a][ok]), np.log10(r[b][ok])).statistic
        ratio = float(np.median(r[a][ok] / r[b][ok]))
        agree[f"{a}_vs_{b}"] = dict(spearman=float(sr), pearson_log=float(pr),
                                    median_ratio=ratio, n=int(ok.sum()))
        print(f"  {a:<16} vs {b:<16} n={ok.sum():>3}  "
              f"Spearman {sr:+.3f}  Pearson(log10) {pr:+.3f}  median ratio {ratio:.2f}")

    json.dump(dict(radius_km=RADIUS_KM, n_plants=int(len(r)),
                   meic_total_mg_yr=float(meic_total), anchor_scale=float(scale),
                   sums_kgs={c: float(r[c].sum()) for c in
                             ("cinei_kgs", "meic_kgs", "chen_mean_kgs", "beirle_kgs")},
                   agreement=agree), open(OUT / "step2_summary.json", "w"), indent=2)

    # ---- figure
    fig, axes = plt.subplots(1, 5, figsize=(24, 4.9), constrained_layout=True)
    for ax, (a, b) in zip(axes, pairs):
        ok = (r[a] > 0) & (r[b] > 0)
        ax.loglog(r[b][ok], r[a][ok], "o", ms=5, alpha=.65, mec="k", mew=.4)
        lo = min(r[a][ok].min(), r[b][ok].min()) * 0.6
        hi = max(r[a][ok].max(), r[b][ok].max()) * 1.6
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{b}  [kg/s]"); ax.set_ylabel(f"{a}  [kg/s]")
        ag = agree[f"{a}_vs_{b}"]
        ax.set_title(f"Spearman {ag['spearman']:+.2f}, "
                     f"median ratio {ag['median_ratio']:.2f}  (n={ag['n']})",
                     fontsize=9)
        ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    fig.suptitle(f"Step 2: {RADIUS_KM:.0f} km integration around the 124 coal plants, "
                 f"CINEI v2.1 sector A (43 + ddf_cold + ddf_warm, MEIC-anchored) "
                 f"vs Chen 2026 and Beirle 2023", fontsize=10)
    fp = NOTES / "step2_pointsource_15km.png"
    fig.savefig(fp, dpi=140)
    print(f"\nfigure -> {fp}")
    print(f"table  -> {OUT / 'step2_pointsource_15km.csv'}")


if __name__ == "__main__":
    main()
