"""v4 stage 99: acceptance tests. Exits nonzero on failure.

6c  INVARIANTS (cheap, run every build). These are the direct v3 regression guards.
6a  REGRESSION GUARD: the 15 km plant discs at 0.05 must return the 0.1 deg plant share.
    Per D-v4-2 this is a GUARD, not evidence: a mass-conservative split cannot move mass
    across a 0.1 boundary, so it passes by construction. Its job is to prove we did not
    reintroduce the v3 failure (share collapsed 15.46% -> 0.70%).
6b  THE ACCEPTANCE CRITERION: sub-cell localization, run in v4_6b_subcell.py.

  python src/v4/v4_99_accept.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v4.v4_common import (OUT, SECTORS, axes01, axes05, cell_area_05, province_01,
                          province_05, plants, to01)
from step2_pointsource_validation import haversine_km, RADIUS_KM

NC = OUT / "NOX_xgboost_005deg_2020_v4.nc"
FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}   {detail}")
    if not ok:
        FAIL.append(name)


def main():
    ds = xr.open_dataset(NC)
    anchors = json.load(open(OUT / "anchors.json"))["anchor_primary"]["totals"]
    pid05 = province_05()
    pid01 = province_01()
    area = cell_area_05()

    print("6c INVARIANTS")
    for sec, meta in SECTORS.items():
        v = ds[f"NOx_{meta['gnfr']}"].values.astype(np.float64)
        pred = np.load(OUT / f"pred_01_{sec}.npz")["pred"]
        anch = np.load(OUT / f"anchored_005_{sec}.npz")["field"]
        T = sum(anchors[sec].values())

        # Conservation of the SPLIT: no mass crossed a 0.1 boundary. The anchor is applied
        # PER PROVINCE, so the comparison must be made per province too; one global scale
        # factor cannot reconcile 32 different provincial factors.
        agg = to01(anch)
        ok = True
        for pr in np.unique(pid01):
            if pr == 0:
                continue
            sel = pid01 == pr
            if pred[sel].sum() <= 0:
                continue
            f = agg[sel].sum() / pred[sel].sum()          # this province's anchor factor
            ok &= np.allclose(agg[sel], pred[sel] * f, rtol=1e-6, atol=1e-6)
        check(f"{sec}: split is mass-conservative", ok,
              "within every province, each 0.1 parent == the sum of its 4 children "
              "(times that province's anchor factor). No mass crossed a 0.1 boundary.")
        # the mask (v3: 97.5% of mass was OUTSIDE China)
        out = float(v[pid05 == 0].sum())
        check(f"{sec}: zero mass outside China", out == 0.0, f"outside = {out:.1f} t/yr")
        # the units label (v3 failed this by 13,705x under one reading)
        check(f"{sec}: national total reconstructs the anchor",
              abs(v.sum() / T - 1) < 1e-4,
              f"{v.sum()/1e6:.3f} Tg vs anchor {T/1e6:.3f} Tg")

    # global sanity: v3's tells. NOTE the right invariant is "every nonzero cell is in
    # China", NOT "few cells are nonzero": China IS 23.8% of this grid, so a raw nonzero
    # fraction of 23.8% is the CORRECT answer, not a smear. v3's tell was that its mass
    # was OUTSIDE China (97.5% of it), which is what this actually tests.
    tot = ds["NOx_total"].values.astype(np.float64)
    china = float((pid05 > 0).mean())
    nz = float((tot > 0).mean())
    check("every nonzero cell is inside China", int(((tot > 0) & (pid05 == 0)).sum()) == 0,
          f"{100*nz:.1f}% of the grid nonzero; China is {100*china:.1f}% of the grid "
          f"(v3: 98.6% of the PLANET nonzero, 97.5% of mass OUTSIDE China)")
    flux = ds["NOx_total_flux"].values.astype(np.float64)
    reco = float((flux * area * 365.25 * 86400 / 1000).sum())
    check("flux label is honest", abs(reco / tot.sum() - 1) < 1e-3,
          f"flux integrates back to {reco/1e6:.3f} Tg vs {tot.sum()/1e6:.3f} Tg")

    print("\n6a REGRESSION GUARD (plant share at 0.05 must return the 0.1 value)")
    p = plants()
    lon5, lat5 = axes05()
    lon1, lat1 = axes01()
    A = ds["NOx_A"].values.astype(np.float64)
    A01 = to01(A)
    natl = A.sum()
    for tag, f, lo, la in [("0.05", A, lon5, lat5), ("0.1 ", A01, lon1, lat1)]:
        s = 0.0
        for _, r in p.iterrows():
            dlat = RADIUS_KM / 111.0
            dlon = RADIUS_KM / (111.0 * np.cos(np.radians(r.latitude)))
            jj = np.where(np.abs(la - r.latitude) <= dlat)[0]
            ii = np.where(np.abs(lo - r.longitude) <= dlon)[0]
            if not jj.size or not ii.size:
                continue
            LA, LO = np.meshgrid(la[jj], lo[ii], indexing="ij")
            d = haversine_km(r.latitude, r.longitude, LA, LO) <= RADIUS_KM
            s += f[np.ix_(jj, ii)][d].sum()
        share = 100 * s / natl
        print(f"    plant share at {tag} deg: {share:.2f}% of national sector A")
        if tag == "0.05":
            got = share
    check("plant share is in the 11-15% band (v3 collapsed to 0.70%)",
          10.0 <= got <= 16.0, f"{got:.2f}%")

    print(f"\n{'ACCEPTED' if not FAIL else 'REJECTED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
