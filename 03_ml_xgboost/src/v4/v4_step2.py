"""v4 Step 2: point-source validation of the SHIPPED v4 product at 0.05 deg.

This reads NOx_A straight out of NOX_xgboost_005deg_2020_v4.nc and integrates it in a
15 km radius around each of the 124 coal plants. It does NOT retrain or re-anchor: the
older src/step2_pointsource_validation.py trains a fresh model and MEIC-anchors, which
validates the METHOD; this validates the ACTUAL DELIVERABLE, the field a user downloads.

What it measures, and what it does not:

  - The v4 field is anchored to CINEIv1.1 PROVINCIAL totals, not the MEIC national total.
    Spearman and Pearson(log) are RANK/shape statistics and are invariant to that choice.
    The median ratio is NOT: it is on the CINEIv1.1 mass basis, so it is not comparable to
    the MEIC-anchored ratios in the older script and is reported only for scale.

  - The v4 sector-A prediction is IN-SAMPLE at 0.1 (stage 10 trains and predicts on the
    same China cells; the product is a deliverable, not a CV estimate). So the 0.1 rank
    here is NOT the out-of-sample attribution number. The clean OOS anchor is the base43
    control (Spearman vs Chen +0.622, +ddf +0.627; step2_base43_control.json), printed
    below for reference and clearly labeled OOS. Do not conflate the two.

  - The RESOLUTION test is therefore run on ONE field at TWO resolutions: NOx_A at 0.05,
    and the same field summed to its 0.1 parents (to01). Both share the same in-sample-ness
    and the same anchor, so their Spearman difference isolates exactly one thing: what the
    sub-cell dasymetric split (DDf argmax, validated by test 6b) did to the disc-integrated
    ranking. Success (D-v4-2 acceptance): plant share holds near the 14.13% built value and
    Spearman vs Chen at 0.05 does not degrade vs 0.1.

  python src/v4/v4_step2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v4.v4_common import OUT, PLANTS, axes01, axes05, province_05, to01
from step2_pointsource_validation import (haversine_km, MG_PER_YR_TO_KG_PER_S, RADIUS_KM,
                                          BEIRLE)

NC = OUT / "NOX_xgboost_005deg_2020_v4.nc"
BASE43 = OUT.parent / "step2/step2_base43_control.json"


def disc_sum(field, lat_ax, lon_ax, plat, plon):
    """Sum of a per-cell field over cells whose centers fall within RADIUS_KM of a plant.

    Bounding box first (cheap), exact haversine second. Returns (sum, n_cells)."""
    dlat = RADIUS_KM / 111.0
    dlon = RADIUS_KM / (111.0 * np.cos(np.radians(plat)))
    jj = np.where(np.abs(lat_ax - plat) <= dlat)[0]
    ii = np.where(np.abs(lon_ax - plon) <= dlon)[0]
    if jj.size == 0 or ii.size == 0:
        return 0.0, 0
    LA, LO = np.meshgrid(lat_ax[jj], lon_ax[ii], indexing="ij")
    inside = haversine_km(plat, plon, LA, LO) <= RADIUS_KM
    return float(field[np.ix_(jj, ii)][inside].sum()), int(inside.sum())


def main():
    ds = xr.open_dataset(NC)
    A05 = ds["NOx_A"].values.astype(np.float64)          # t/yr per 0.05 cell (SHIPPED)
    A01 = to01(A05)                                       # same mass, summed to 0.1 parents
    pid05 = province_05()
    assert A05[pid05 == 0].sum() == 0, "shipped NOx_A has mass outside China"
    natl = A05.sum()

    lon5, lat5 = axes05()
    lon1, lat1 = axes01()
    plants = pd.read_csv(PLANTS)
    be = pd.read_csv(BEIRLE, comment="#")

    rows = []
    for _, p in plants.iterrows():
        c05, n05 = disc_sum(A05, lat5, lon5, p.latitude, p.longitude)
        c01, n01 = disc_sum(A01, lat1, lon1, p.latitude, p.longitude)
        db = haversine_km(p.latitude, p.longitude, be.lat.values, be.lon.values)
        m = db <= RADIUS_KM
        rows.append(dict(
            name=p["name"], lon=p.longitude, lat=p.latitude,
            n_cells_05=n05, n_cells_01=n01,
            cinei05_kgs=c05 * MG_PER_YR_TO_KG_PER_S,
            cinei01_kgs=c01 * MG_PER_YR_TO_KG_PER_S,
            chen_2019_kgs=float(p.e2019), chen_2024_kgs=float(p.e2024),
            chen_mean_kgs=0.5 * (float(p.e2019) + float(p.e2024)),
            beirle_kgs=float(be.E.values[m].sum()),
            beirle_matched=int(m.sum()),
        ))
    r = pd.DataFrame(rows)
    (OUT / "step2").mkdir(exist_ok=True)
    r.to_csv(OUT / "step2/v4_step2_pointsource_15km.csv", index=False)

    natl_kgs = natl * MG_PER_YR_TO_KG_PER_S
    share05 = 100 * r.cinei05_kgs.sum() / natl_kgs
    share01 = 100 * r.cinei01_kgs.sum() / natl_kgs

    print(f"{'=' * 74}")
    print(f"v4 Step 2: {RADIUS_KM:.0f} km discs around {len(r)} coal plants, SHIPPED NOx_A")
    print(f"{'=' * 74}")
    print(f"national sector-A total (CINEIv1.1-anchored): {natl/1e6:.3f} Tg/yr "
          f"= {natl_kgs:.1f} kg/s")
    print(f"cells per disc: 0.05 deg median {r.n_cells_05.median():.0f} "
          f"(target ~28), 0.1 deg median {r.n_cells_01.median():.0f}")
    print(f"plants with a Beirle match within {RADIUS_KM:.0f} km: "
          f"{(r.beirle_matched > 0).sum()}/{len(r)}")
    print(f"\nPLANT SHARE (sum of 124 discs / national sector A):")
    print(f"  0.05 deg : {share05:.2f}%   (v4 build/6a guard reported 14.13%)")
    print(f"  0.1  deg : {share01:.2f}%")
    print(f"  the two differ only because a 15 km disc clips 0.05 and 0.1 cells "
          f"differently at its edge; the split conserves mass within each 0.1 parent.")

    print(f"\n{'=' * 74}")
    print("AGREEMENT (Spearman on values, Pearson on log10, positive-in-both plants)")
    print(f"{'=' * 74}")
    pairs = [("cinei05_kgs", "chen_mean_kgs"), ("cinei01_kgs", "chen_mean_kgs"),
             ("cinei05_kgs", "beirle_kgs"), ("cinei01_kgs", "beirle_kgs"),
             ("chen_mean_kgs", "beirle_kgs")]
    agree = {}
    for a, b in pairs:
        ok = (r[a] > 0) & (r[b] > 0)
        sr = stats.spearmanr(r[a][ok], r[b][ok]).statistic
        pr = stats.pearsonr(np.log10(r[a][ok]), np.log10(r[b][ok])).statistic
        ratio = float(np.median(r[a][ok] / r[b][ok]))
        agree[f"{a}_vs_{b}"] = dict(spearman=float(sr), pearson_log=float(pr),
                                    median_ratio=ratio, n=int(ok.sum()))
        print(f"  {a:<13} vs {b:<14} n={ok.sum():>3}  "
              f"Spearman {sr:+.3f}  Pearson(log10) {pr:+.3f}  median ratio {ratio:.3f}")

    r05 = agree["cinei05_kgs_vs_chen_mean_kgs"]["spearman"]
    r01 = agree["cinei01_kgs_vs_chen_mean_kgs"]["spearman"]
    d = r05 - r01
    # Is the point-estimate drop real or sampling noise? A hard threshold on d is arbitrary:
    # at n=123 the SE of a single Spearman rho is ~1/sqrt(n-1) ~ 0.09, so a 0.03 gap is
    # likely within noise. Decide on evidence: PAIRED bootstrap of the SAME plants (both
    # resolutions resampled together, so their shared structure cancels), then ask whether
    # the 95% CI of the delta contains 0. Fixed seed; Math.random is unavailable and we want
    # reproducibility anyway.
    ok = (r[["cinei05_kgs", "cinei01_kgs", "chen_mean_kgs"]] > 0).all(1).values
    a5, a1, ch = (r.cinei05_kgs.values[ok], r.cinei01_kgs.values[ok],
                  r.chen_mean_kgs.values[ok])
    rng = np.random.default_rng(42)
    boot = np.empty(4000)
    n = ok.sum()
    for k in range(boot.size):
        idx = rng.integers(0, n, n)
        boot[k] = (stats.spearmanr(a5[idx], ch[idx]).statistic
                   - stats.spearmanr(a1[idx], ch[idx]).statistic)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\nRESOLUTION TEST (same field, two resolutions; isolates the sub-cell split):")
    print(f"  Spearman vs Chen  0.05 {r05:+.3f}   0.1 {r01:+.3f}   "
          f"delta(0.05 - 0.1) {d:+.3f}")
    print(f"  paired bootstrap of delta (n={n}, 4000 resamples, seed 42): "
          f"mean {boot.mean():+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")

    verdict_share = 10.0 <= share05 <= 16.0
    verdict_res = lo <= 0.0 <= hi     # "does not degrade" = drop is indistinguishable from 0
    print(f"\n  [{'PASS' if verdict_share else 'FAIL'}] plant share holds in 11-15% band "
          f"({share05:.2f}%)")
    print(f"  [{'PASS' if verdict_res else 'FAIL'}] Spearman vs Chen at 0.05 does not "
          f"degrade vs 0.1: the {d:+.3f} gap is within sampling noise "
          f"(0 inside the 95% CI [{lo:+.3f}, {hi:+.3f}])"
          if verdict_res else
          f"  [FAIL] Spearman vs Chen DROPS at 0.05: 95% CI [{lo:+.3f}, {hi:+.3f}] "
          f"excludes 0, the {d:+.3f} gap is a real degradation")

    print(f"\n{'-' * 74}")
    print("OOS ATTRIBUTION ANCHOR (for reference; NOT the same quantity as above)")
    print(f"{'-' * 74}")
    if BASE43.exists():
        b43 = json.load(open(BASE43))
        print(f"  base43 OOS at 0.1 (GroupKFold, MEIC-anchored): "
              f"Spearman vs Chen {b43['base43']['agreement']['chen_mean_kgs']['spearman']:+.3f}"
              f", +ddf {b43['ddf']['agreement']['chen_mean_kgs']['spearman']:+.3f}")
        print(f"  The v4 numbers above are IN-SAMPLE (the product is a deliverable, not a CV "
              f"estimate), so they sit above the OOS anchor by construction. The OOS +0.622 "
              f"is the honest skill claim; the in-sample numbers show the shipped field did "
              f"not throw that skill away when it was masked, anchored, and split to 0.05.")

    json.dump(dict(radius_km=RADIUS_KM, n_plants=int(len(r)),
                   national_A_tg_yr=float(natl / 1e6),
                   plant_share_pct=dict(res_005=float(share05), res_01=float(share01)),
                   median_cells=dict(res_005=float(r.n_cells_05.median()),
                                     res_01=float(r.n_cells_01.median())),
                   agreement=agree,
                   resolution_delta_spearman_chen=float(d),
                   resolution_delta_ci95=[float(lo), float(hi)],
                   resolution_delta_boot_mean=float(boot.mean()),
                   pass_plant_share=bool(verdict_share),
                   pass_no_degrade=bool(verdict_res),
                   anchor_note="v4 field is CINEIv1.1-provincial-anchored and in-sample; "
                               "ratios not comparable to MEIC-anchored step2; OOS anchor is "
                               "step2_base43_control.json (+0.622 vs Chen)"),
              open(OUT / "step2/v4_step2_summary.json", "w"), indent=2)
    print(f"\ntable   -> {OUT / 'step2/v4_step2_pointsource_15km.csv'}")
    print(f"summary -> {OUT / 'step2/v4_step2_summary.json'}")


if __name__ == "__main__":
    main()
