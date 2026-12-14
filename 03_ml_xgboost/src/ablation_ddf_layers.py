#!/usr/bin/env python
"""Step 1 ablation: the three DDf aggregation arms against the A' controls.

Settles the aggregation question (see the OPEN DECISION section of the experiment
log). The three candidate DDf layers from src/aggregate_ddf.py are:

  ddf_all   72-month valid-day-weighted mean            (Option 1)
  ddf_cold  Oct-Apr, 42 months                          (Option 4)
  ddf_warm  May-Sep, 30 months

and the arms are:

  base43         reproduces Aprime_meic01 (sanity check, must match)
  ddf_all        43 + ddf_all
  ddf_cold       43 + ddf_cold
  ddf_cold_warm  43 + ddf_cold + ddf_warm               (Option 3)

Why the arms and not a physics argument alone: the raw TROPOMI column
(old_TROPOMI_NO2_2020) is ALREADY one of the 43 features, so what matters is the
MARGINAL information of DDf over it. The 72-month table shows DDf's gain over the
raw column is a cold-season phenomenon (+3.62 pts Oct-Apr vs +0.68 pts May-Sep),
but the plant percentile of the AGGREGATED warm layer is still high (99.2), i.e.
warm DDf is a good locator that may nonetheless be redundant. Only the ablation
can separate "good" from "non-redundant". All three arms are reported.

Everything reuses ablation_ddf by IMPORT (not by copy), so the CV scheme,
hyperparameters, seed, target merge, province remap, and the 0.05 -> 0.1
block-mean are literally the same code as the 43-feature control. Writes ONLY to
outputs/Aprime_ddf/.

  python src/ablation_ddf_layers.py
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import json
import time
from pathlib import Path

import numpy as np
import xarray as xr

from ablation_ddf import (
    FEAT_PARQUET, OUT_DIR, MODEL_DIR, FH, FW,
    SECTOR_MAP, GNFR,
    build_base_features, build_targets, load_province_flat,
    downscale_block_mean, add_latlon, run_config, feat_grid_axes,
)

DDF_AGG = Path(CINEI_WORK + "/cinei_v2.1/ddf_feature/outputs/ddf")

# A' controls already on disk (read-only), for the final comparison table
CONTROLS = {
    "base22 (control)": (CINEI_WORK + "/cinei_v2.1/outputs/Aprime_control22/"
                         "metrics_control22.json"),
    "base39 (no pp)":   (CINEI_WORK + "/cinei_v2.1/outputs/Aprime_no_pp/"
                         "metrics_no_pp.json"),
    "base43 (A')":      (CINEI_WORK + "/cinei_v2.1/outputs/Aprime_meic01/"
                         "metrics_Aprime.json"),
}


def build_ddf(feat_lon, feat_lat, tag):
    """DDf aggregate layer aligned to the features grid, zero outside coverage.

    Same treatment as chen_nox: nearest-neighbor reindex onto the exact 0.05
    feature lattice (the lattices coincide to 1e-14 deg, verified), zero-fill
    outside the DDf extent. Cells the DDf marked invalid are also zeroed, so
    zero-fill and invalid are the same convention, with the mask documented.
    """
    d = np.load(DDF_AGG / f"ddf_agg_{tag}_005deg.npz")
    ddf = np.where(d["valid"], d["ddf"], 0.0).astype(np.float32)
    da = xr.DataArray(ddf, dims=("lat", "lon"),
                      coords={"lat": d["lat"], "lon": d["lon"]})
    al = da.reindex(lat=feat_lat, lon=feat_lon, method="nearest",
                    tolerance=0.001, fill_value=0.0)
    return al.values.astype(np.float32).flatten()


def read_control(path, sector):
    try:
        m = json.load(open(path))
    except FileNotFoundError:
        return float("nan")
    # control files are {sector: {...}} or {config: {sector: {...}}}
    if sector in m:
        return m[sector].get("r2_mean", float("nan"))
    for v in m.values():
        if isinstance(v, dict) and sector in v:
            return v[sector].get("r2_mean", float("nan"))
    return float("nan")


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("building base 43-feature matrix ...")
    Xb, base_names = build_base_features()
    feat_lon, feat_lat = feat_grid_axes()

    layers = {}
    for tag in ("all", "cold", "warm"):
        flat = build_ddf(feat_lon, feat_lat, tag)
        l01 = downscale_block_mean(flat.reshape(FH, FW)).flatten()
        layers[tag] = l01
        nz = np.isfinite(l01) & (l01 != 0)
        print(f"  ddf_{tag:<5s} -> 0.1 deg: {nz.sum():,} nonzero cells, "
              f"range {np.nanmin(l01[nz]):.3e} .. {np.nanmax(l01[nz]):.3e}")

    targets = build_targets()
    province_flat = load_province_flat()

    configs = {
        "base43":        (Xb, base_names),
        "ddf_all":       (np.column_stack([Xb, layers["all"]]),
                          base_names + ["ddf_all"]),
        "ddf_cold":      (np.column_stack([Xb, layers["cold"]]),
                          base_names + ["ddf_cold"]),
        "ddf_cold_warm": (np.column_stack([Xb, layers["cold"], layers["warm"]]),
                          base_names + ["ddf_cold", "ddf_warm"]),
    }

    all_metrics, all_importance = {}, {}
    for name, (Xc, nm) in configs.items():
        Xc, nm = add_latlon(Xc, nm)
        met, imp = run_config(name, Xc, nm, targets, province_flat)
        all_metrics[name] = met
        all_importance[name] = imp

    json.dump(all_metrics, open(OUT_DIR / "metrics_ddf_layers.json", "w"), indent=2)
    json.dump(all_importance, open(OUT_DIR / "importance_ddf_layers.json", "w"),
              indent=2)

    # ---- the one table: A and B, all arms, against all three baselines ----
    print(f"\n{'=' * 78}")
    print("Sector A (energy, GNFR-A) and B (industry, GNFR-B): R2, provincial 5-fold CV")
    print(f"{'=' * 78}")
    print(f"{'config':<22}{'A (energy)':>13}{'B (industry)':>14}"
          f"{'dA vs base43':>14}{'dB vs base43':>14}")
    print("-" * 78)

    a43 = read_control(CONTROLS["base43 (A')"], "energy")
    b43 = read_control(CONTROLS["base43 (A')"], "industry")

    for label, path in CONTROLS.items():
        a, b = read_control(path, "energy"), read_control(path, "industry")
        print(f"{label:<22}{a:>13.4f}{b:>14.4f}{a - a43:>14.4f}{b - b43:>14.4f}")
    print("-" * 78)
    for name in configs:
        a = all_metrics[name].get("energy", {}).get("r2_mean", float("nan"))
        b = all_metrics[name].get("industry", {}).get("r2_mean", float("nan"))
        star = "  <- rerun of the control" if name == "base43" else ""
        print(f"{name:<22}{a:>13.4f}{b:>14.4f}{a - a43:>14.4f}{b - b43:>14.4f}{star}")
    print("=" * 78)

    # DDf feature importance, sectors A and B
    print("\nDDf layer importance (XGBoost gain fraction), sectors A and B:")
    for name in ("ddf_all", "ddf_cold", "ddf_cold_warm"):
        for sec in ("energy", "industry"):
            imp = all_importance[name].get(sec, {})
            got = {k: v for k, v in imp.items() if k.startswith("ddf_")}
            rank = sorted(imp.items(), key=lambda kv: -kv[1])
            pos = {k: 1 + [r[0] for r in rank].index(k) for k in got}
            s = "  ".join(f"{k}={v:.4f} (rank {pos[k]}/{len(imp)})"
                          for k, v in got.items())
            print(f"  {name:<15s} {sec:<11s} {s}")

    print(f"\nsaved -> {OUT_DIR}/metrics_ddf_layers.json")
    print(f"TOTAL {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
