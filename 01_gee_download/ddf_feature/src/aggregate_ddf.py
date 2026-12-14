#!/usr/bin/env python
"""Aggregate the 72 monthly DDf fields into the candidate CINEI feature layers.

Three layers, all on the 0.05 deg DDf grid (801 x 1401, lattice-aligned with
features_005):

  ddf_all   all 72 months                       (2019-01 .. 2024-12)
  ddf_cold  Oct, Nov, Dec, Jan, Feb, Mar, Apr   (42 months)
  ddf_warm  May, Jun, Jul, Aug, Sep             (30 months)

Aggregation is a per-cell VALID-DAY-WEIGHTED mean, not a mean of monthly means.
Each monthly file stores ddf_m = (1/n_m) * sum over that month's valid days, plus
the per-cell valid-day count n_m, so the day-sum is recovered as ddf_m * n_m and

    ddf_agg = sum_m (ddf_m * n_m) / sum_m (n_m)     over the months in the subset

which is exactly the mean over every valid day in the subset. A month where a cell
was invalid (n_m < MIN_DAYS at the monthly stage, so zero-filled) contributes
nothing to either sum. MIN_DAYS is then applied AGAIN to the subset total, so a
cell that never accumulated enough days across the whole season is masked out.

Weighting by day count matters: cloudy months contribute fewer days and are
correspondingly down-weighted, instead of counting equally with a clear month.

  python src/aggregate_ddf.py
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(CINEI_WORK + "/cinei_v2.1/ddf_feature")
DDF = ROOT / "outputs/ddf"
PLANTS = Path(CINEI_WORK + "/cinei_v2.1/china_coalplants_124.csv")

MIN_DAYS = 5            # same threshold as the monthly stage, applied to the subset
COLD = [10, 11, 12, 1, 2, 3, 4]
WARM = [5, 6, 7, 8, 9]
NEIGH_KM = 100.0

SUBSETS = {
    "all":  list(range(1, 13)),
    "cold": COLD,
    "warm": WARM,
}


def months():
    return [(y, m) for y in range(2019, 2025) for m in range(1, 13)]


def plant_pctrank(field, lat, lon):
    """Median percentile rank of the 124 plant cells in their 100 km neighborhood."""
    plants = pd.read_csv(PLANTS)
    half = int(round(0.5 * NEIGH_KM / 5.55))
    ranks = []
    for _, p in plants.iterrows():
        j = int(np.argmin(np.abs(lat - p.latitude)))
        i = int(np.argmin(np.abs(lon - p.longitude)))
        j0, j1 = max(0, j - half), min(lat.size, j + half + 1)
        i0, i1 = max(0, i - half), min(lon.size, i + half + 1)
        nb = field[j0:j1, i0:i1]
        nb = nb[np.isfinite(nb)]
        v = field[j, i]
        if nb.size < 50 or not np.isfinite(v):
            continue
        ranks.append(100.0 * (nb < v).mean())
    return float(np.median(ranks)), len(ranks)


def aggregate(subset_months):
    acc = None
    cnt = None
    used = []
    for y, m in months():
        if m not in subset_months:
            continue
        fp = DDF / f"ddf_{y}{m:02d}_daily_005deg.npz"
        d = np.load(fp)
        ddf, valid, nday = d["ddf"], d["valid"], d["nday"].astype(np.float64)
        if acc is None:
            acc = np.zeros(ddf.shape, np.float64)
            cnt = np.zeros(ddf.shape, np.float64)
            lat, lon = d["lat"], d["lon"]
        w = np.where(valid, nday, 0.0)
        acc += np.where(valid, ddf.astype(np.float64) * w, 0.0)
        cnt += w
        used.append(f"{y}{m:02d}")
    out = np.zeros(acc.shape, np.float32)
    ok = cnt >= MIN_DAYS
    out[ok] = (acc[ok] / cnt[ok]).astype(np.float32)
    return out, ok, cnt, lat, lon, used


def main():
    summary = {}
    for tag, mons in SUBSETS.items():
        ddf, valid, cnt, lat, lon, used = aggregate(mons)
        rank, n = plant_pctrank(np.where(valid, ddf, np.nan), lat, lon)

        fp = DDF / f"ddf_agg_{tag}_005deg.npz"
        np.savez_compressed(fp, ddf=ddf, valid=valid,
                            nday_total=cnt.astype(np.int32), lat=lat, lon=lon)

        dv = ddf[valid]
        s = dict(
            tag=tag, n_months=len(used), months=used,
            min_days=MIN_DAYS,
            valid_fraction=float(valid.mean()),
            total_days_median=float(np.median(cnt[valid])),
            total_days_min=int(cnt[valid].min()),
            ddf_min=float(dv.min()), ddf_max=float(dv.max()),
            ddf_mean=float(dv.mean()),
            negative_fraction=float((dv < 0).mean()),
            plant_pctrank_median=rank, n_plants_scored=n,
            file=str(fp),
        )
        summary[tag] = s

        print(f"\n{'=' * 66}\nddf_{tag}: {len(used)} months\n{'=' * 66}")
        print(f"valid cells      : {100 * s['valid_fraction']:.1f}%")
        print(f"total valid days : median {s['total_days_median']:.0f}  "
              f"min {s['total_days_min']}")
        print(f"DDf range        : {s['ddf_min']:.3e} .. {s['ddf_max']:.3e} mol m-2 s-1")
        print(f"negative cells   : {100 * s['negative_fraction']:.1f}%")
        print(f"plant pctrank    : {rank:.1f}  (n={n})")
        print(f"saved -> {fp}")

    json.dump(summary, open(DDF / "ddf_agg_summary.json", "w"), indent=2)
    print(f"\n{'=' * 66}\nAggregate plant percentile rank (the success metric)\n{'=' * 66}")
    for tag in SUBSETS:
        print(f"  ddf_{tag:<5s} {summary[tag]['plant_pctrank_median']:>6.1f}  "
              f"({summary[tag]['n_months']} months)")
    print(f"\nsaved -> {DDF / 'ddf_agg_summary.json'}")


if __name__ == "__main__":
    main()
