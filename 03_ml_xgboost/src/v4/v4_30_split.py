"""v4 stage 30: dasymetric split 0.1 -> 0.05, and stage 40: provincial anchoring.

Stage 30 (pillar P2). Each 0.1 cell's mass is distributed among its four 0.05 children by
the sector's weight layer, which sums to 1 within the parent. MASS-CONSERVATIVE BY
CONSTRUCTION: the split cannot move mass across a 0.1 boundary, so it cannot change a
plant share, which is exactly the failure that destroyed v3 (share 15.46% -> 0.70%).

Stage 40 (pillar P3, D-v4-1). Each province is scaled to its CINEIv1.1 2020 total. Only
the PATTERN of the model survives; the magnitude comes from the inventory. This is the
step AfriEmis has and China v3 does not, and it is the whole difference between a citable
product and a frozen one.

Sector-A weight layer: DDf, sharpened (see test 6b). WEIGHT_EXP is the one knob; stages
30/40/50 are cheap to re-run if it changes.

  python src/v4/v4_30_split.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v4.v4_common import (OUT, SECTORS, WEIGHTS, H1, W1, blocks, ddf_05, feature_05,
                          province_01, to01)
from v4.v4_20_weights import (argmax_within_parent, build_weights,
                              normalize_within_parent)

# SECTOR-A WEIGHT, decided by test 6b on its own evidence (D-v4-4), NOT by preference.
# Scored on the 83 catalog-blind-spot plants, which no candidate layer has ever seen:
#
#     candidate      median(T2)   mean(T2)   p vs uniform    zero-weight on truth
#     uniform            0.250      0.250          -                  0%
#     builtup            0.250      0.362       <1e-4                 8%
#     pp_capacity        0.250      0.250         n.s.               15%   <- pure pp
#     ddf soft           0.372      0.385       <1e-4                 0%
#     ddf^6              0.682      0.613       <1e-4                 0%
#     ddf ARGMAX         1.000      0.678       3.3e-11              27%   <- pure DDf
#     layered (pp->ddf)  1.000      0.678       <1e-4                40%
#
# ddf ARGMAX wins the signed-off criterion: median significantly above 0.25 and not
# inferior to ANY single competitor (it beats ddf^6 at p=0.005). The layered hybrid TIES
# it on TIER 2 only because it IS DDf there, and it is strictly WORSE on TIER 1 (0.439 vs
# 0.805): the catalog tier actively hurts, so layered is DOMINATED and was rejected.
#
# The cost, recorded honestly: argmax puts ZERO weight on the true child for 27% of
# plants. When it is wrong it is maximally wrong, displacing a whole cell's mass by one
# 0.05 cell (~5 km). ddf^6 is the graceful alternative (median 0.682, never zeroes the
# truth) and is ONE LINE away: set WEIGHT_MODE = "power".
WEIGHT_MODE = "argmax"        # "argmax" (6b winner) | "power" (hedged)
WEIGHT_EXP = 6                # used only when WEIGHT_MODE == "power"


def sector_weights(sec):
    """(chain, provenance) for one sector. build_weights() applies the fallback chain."""
    if sec == "energy":
        dd = np.maximum(ddf_05("all"), 0.0)
        dd = dd / dd.max()                      # scale-free, so the power is conditioned
        if WEIGHT_MODE == "argmax":
            w, ok = argmax_within_parent(dd)
            tag = "ddf_argmax"
        else:
            w, ok = normalize_within_parent(dd ** WEIGHT_EXP)
            tag = f"ddf^{WEIGHT_EXP}"
        chain = [(tag, w, ok)]
        for nm in ("new_pp_capacity_mw", "old_WorldCover_builtup_2021"):
            wi, oki = normalize_within_parent(feature_05(nm))
            chain.append((nm, wi, oki))
        prov = [tag, "new_pp_capacity_mw", "old_WorldCover_builtup_2021", "uniform"]
    else:
        chain, prov = [], []
        for nm in WEIGHTS[sec]:
            wi, oki = normalize_within_parent(feature_05(nm))
            chain.append((nm, wi, oki))
            prov.append(nm)
        prov.append("uniform")
    return chain, prov


# THREE anchor tables, ONE code path (D-v4-1). Selected with: python v4_30_split.py [key]
#   anchor_primary            CINEIv1.1 2020 provincial totals            <- ships
#   sensitivity_meic_grid     the MEIC grid the model trains on (~2017)   <- internal check
#   sensitivity_meic_accounts MEIC v2 provincial accounts (2021)          <- outer bound
ANCHORS = ("anchor_primary", "sensitivity_meic_grid", "sensitivity_meic_accounts")


def main(anchor_key="anchor_primary"):
    pid = province_01()
    tables = json.load(open(OUT / "anchors.json"))
    anchors = tables[anchor_key]["totals"]
    suffix = "" if anchor_key == "anchor_primary" else f"__{anchor_key}"
    print(f"ANCHOR: {anchor_key}  ({tables[anchor_key].get('role', 'PRIMARY, ships')})\n")
    provs = sorted(int(p) for p in np.unique(pid) if p > 0)

    report = {}
    print(f"{'sector':<15}{'mass split by each rung of the chain':<56}{'UNIFORM':>9}")
    print("-" * 80)
    for sec in SECTORS:
        if sec not in anchors:
            print(f"{sec:<15} SKIPPED: this anchor table has no total for it")
            continue
        pred = np.load(OUT / f"pred_01_{sec}.npz")["pred"]
        chain, prov = sector_weights(sec)
        w05, census = build_weights(chain, pred)

        # --- stage 30: the split ---
        field = (blocks(w05) * pred[:, :, None]).reshape(H1, W1, 2, 2) \
            .transpose(0, 2, 1, 3).reshape(1000, 1600)
        assert np.allclose(to01(field), pred, rtol=1e-9, atol=1e-9), \
            "SPLIT IS NOT MASS-CONSERVATIVE: a 0.1 parent != the sum of its 4 children"

        # --- stage 40: provincial anchoring ---
        # A province may be ABSENT from a sensitivity table (the MEIC v2 accounts cover the
        # 31 mainland provinces only: no Hong Kong, Macau or Taiwan). Dropping those
        # provinces would silently delete their emissions, so they are BACKFILLED from the
        # primary table and named in the report. Never a silent zero.
        primary = tables["anchor_primary"]["totals"]
        pid05 = np.repeat(np.repeat(pid, 2, axis=0), 2, axis=1)
        anch = np.zeros_like(field)
        missed, backfilled = [], []

        def total_for(p):
            if str(p) in anchors[sec]:
                return anchors[sec][str(p)]
            backfilled.append(int(p))
            return primary[sec][str(p)]

        for p in provs:
            sel = pid05 == p
            s = field[sel].sum()
            T = total_for(p)
            if s <= 0:
                if T > 0:
                    missed.append((p, T))
                continue
            anch[sel] = field[sel] * (T / s)
        for p in provs:
            sel = pid05 == p
            T = anchors[sec].get(str(p), primary[sec][str(p)])
            if anch[sel].sum() > 0:
                assert abs(anch[sel].sum() / T - 1) < 1e-6, f"province {p} not anchored"
        assert anch[pid05 == 0].sum() == 0, "mass outside the mask"

        np.savez_compressed(OUT / f"anchored_005_{sec}{suffix}.npz",
                            field=anch.astype(np.float64), w05=w05.astype(np.float32))
        unif = census["mass"].get("uniform", 0.0)
        report[sec] = dict(weight_chain=prov, census=census,
                           uniform_mass_fraction=float(unif),
                           national_total_t=float(anch.sum()),
                           provinces_with_no_prediction=missed,
                           provinces_backfilled_from_primary=sorted(set(backfilled)),
                           weight_mode=WEIGHT_MODE if sec == "energy" else None)
        c = "  ".join(f"{k}={100 * v:.1f}%" for k, v in census["mass"].items()
                      if v > 0.0005 and k != "uniform")
        print(f"{sec:<15}{c:<56}{100 * unif:>8.1f}%")
        if backfilled:
            print(f"    NOTE: provinces {sorted(set(backfilled))} are absent from this "
                  f"anchor table; their totals were BACKFILLED from the primary table")
        if missed:
            print(f"    WARNING: {len(missed)} province(s) have a nonzero CINEIv1.1 total "
                  f"but zero predicted mass; their emissions are DROPPED: {missed}")

    json.dump(dict(stage="30_split+40_anchor", conservative=True,
                   anchor=anchor_key, sectors=report),
              open(OUT / f"stage30{suffix}.json", "w"), indent=2)
    print(f"\nwrote anchored_005_*.npz and {OUT / 'stage30.json'}")


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "anchor_primary"
    assert key in ANCHORS, f"unknown anchor {key}; choose from {ANCHORS}"
    main(key)
