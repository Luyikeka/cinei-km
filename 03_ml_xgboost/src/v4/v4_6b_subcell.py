"""v4 TEST 6b: sub-cell localization. This is THE acceptance criterion (D-v4-2).

The weight layer's only job is to place mass WITHIN a 0.1 cell. So test exactly that,
where the truth is known: each of the 124 coal plants has a coordinate that falls in
exactly one of the four 0.05 children of its 0.1 parent. Score a candidate weight layer
by the weight it assigns to the child that actually contains the plant.

    uniform  scores 0.25 BY DEFINITION
    > 0.25   the layer carries real sub-cell information
    = 0.25   uniform with extra steps
    < 0.25   ACTIVELY ANTI-INFORMATIVE -> reject

THE CIRCULARITY TRAP, and how this test handles it (design doc section 7):
The 124 plants are probably in the same catalog that new_pp_capacity_mw is built from, so
pp already holds the answer key and will score ~1.0 by construction. That is a tautology,
not a validation. So the test is SPLIT:

  TIER 1  parent has pp_capacity > 0   -> pp is correct BY CONSTRUCTION. Reported and
                                          labeled a tautology. Not evidence.
  TIER 2  parent has pp_capacity == 0  -> a catalog BLIND SPOT: a real plant sits there
                                          and the catalog does not know. Nothing has seen
                                          this plant. DDf, builtup and uniform compete on
                                          equal terms. THIS IS THE REAL EXPERIMENT, and it
                                          is exactly the population the layered scheme's
                                          middle tier exists to serve.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v4.v4_common import OUT, blocks, ddf_05, feature_05, plants
from v4.v4_20_weights import argmax_within_parent, build_weights, normalize_within_parent

BUILTUP = "old_WorldCover_builtup_2021"
PPCAP = "new_pp_capacity_mw"


def score(w05, p, sel):
    """Mean weight landing on the child that actually contains the plant."""
    b = blocks(w05)
    v = np.array([b[r.j1, r.i1, r.child] for r in p.itertuples()])
    return v[sel]


def main():
    p = plants()
    pp05 = feature_05(PPCAP)
    bu05 = feature_05(BUILTUP)
    dd05 = np.maximum(ddf_05("all"), 0.0)          # clipped at zero, per D-v4-4

    # tier assignment: does the plant's PARENT cell have any catalog capacity?
    ppb = blocks(pp05).sum(-1)
    has_pp = np.array([ppb[r.j1, r.i1] > 0 for r in p.itertuples()])
    print(f"124 plants: TIER 1 (catalog-covered) {has_pp.sum()},  "
          f"TIER 2 (catalog blind spot) {(~has_pp).sum()}")

    w_pp, ok_pp = normalize_within_parent(pp05)
    w_ppmax, ok_ppmax = argmax_within_parent(pp05)
    w_bu, ok_bu = normalize_within_parent(bu05)
    w_dd, ok_dd = normalize_within_parent(dd05)
    w_ddmax, ok_ddmax = argmax_within_parent(dd05)

    cands = {}
    cands["uniform"] = build_weights([])
    cands["builtup"] = build_weights([("builtup", w_bu, ok_bu)])
    cands["ddf_soft"] = build_weights([("ddf", w_dd, ok_dd)])
    cands["ddf_argmax"] = build_weights([("ddf", w_ddmax, ok_ddmax)])
    for k in (4, 6):
        wk, okk = normalize_within_parent((dd05 / dd05.max()) ** k)
        cands[f"ddf^{k}"] = build_weights([(f"ddf^{k}", wk, okk)])
    cands["pp_capacity"] = build_weights([("pp", w_pp, ok_pp)])
    cands["pp_argmax"] = build_weights([("pp", w_ppmax, ok_ppmax)])
    # the LAYERED scheme (D-v4-4 candidate 3): pp where the catalog knows, DDf local
    # maxima where it does not, builtup else, uniform as terminator.
    cands["layered"] = build_weights([("pp", w_ppmax, ok_ppmax),
                                      ("ddf", w_ddmax, ok_ddmax),
                                      ("builtup", w_bu, ok_bu)])

    # PASS CRITERION (D-v4-2, as signed off): on the clean TIER-2 set, the MEDIAN child
    # fraction must be significantly > 0.25, AND the winner must not be inferior to any
    # single competitor layer. Scored with distribution-free tests: the scores are bounded
    # in [0,1], bimodal for argmax, and nowhere near normal, so a t-test would be wrong.
    print(f"\n{'candidate':<14}{'mean':>7}{'MEDIAN(T2)':>12}{'p vs 0.25':>11}"
          f"{'TIER1':>8}{'TIER2':>8}{'zero-wt':>9}")
    print("-" * 78)
    res = {}
    for name, (w05, census) in cands.items():
        a = score(w05, p, np.ones(len(p), bool))
        t1 = score(w05, p, has_pp)
        t2 = score(w05, p, ~has_pp)
        # one-sided Wilcoxon signed-rank against the uniform bar
        try:
            pv = float(stats.wilcoxon(t2 - 0.25, alternative="greater").pvalue)
        except ValueError:                     # all differences zero (uniform itself)
            pv = 1.0
        res[name] = dict(mean_all=float(a.mean()), mean_tier1=float(t1.mean()),
                         mean_tier2=float(t2.mean()), median_tier2=float(np.median(t2)),
                         p_vs_uniform_tier2=pv,
                         zero_weight_fraction=float((a == 0).mean()),
                         n_tier1=int(has_pp.sum()), n_tier2=int((~has_pp).sum()),
                         census=census, tier2_scores=[float(x) for x in t2])
        print(f"{name:<14}{a.mean():>7.3f}{np.median(t2):>12.3f}{pv:>11.4f}"
              f"{t1.mean():>8.3f}{t2.mean():>8.3f}{100 * (a == 0).mean():>8.0f}%")
    print("-" * 78)
    print(f"{'(the bar)':<14}{0.25:>7.3f}{0.25:>12.3f}{'':>11}{0.25:>8.3f}{0.25:>8.3f}")

    # adjudicate: best TIER-2 median, then check non-inferiority against every competitor
    comp = {k: v for k, v in res.items() if k != "uniform"}
    win = max(comp, key=lambda k: comp[k]["median_tier2"])
    verdict = {}
    for k, v in comp.items():
        if k == win:
            continue
        a = np.array(res[win]["tier2_scores"])
        b = np.array(v["tier2_scores"])
        try:
            pv = float(stats.wilcoxon(a - b, alternative="greater").pvalue)
        except ValueError:
            pv = 1.0
        verdict[k] = dict(delta_median=float(np.median(a) - np.median(b)), p_greater=pv)
    passed = (res[win]["median_tier2"] > 0.25
              and res[win]["p_vs_uniform_tier2"] < 0.05
              and all(v["delta_median"] >= 0 for v in verdict.values()))
    print(f"\nWINNER: {win}   median(TIER 2) = {res[win]['median_tier2']:.3f}, "
          f"p vs uniform = {res[win]['p_vs_uniform_tier2']:.2g}")
    for k, v in verdict.items():
        print(f"  vs {k:<12} delta median {v['delta_median']:+.3f}  "
              f"(p that {win} > {k}: {v['p_greater']:.3g})")
    print(f"\n6b {'PASS' if passed else 'FAIL'}: median significantly above 0.25 "
          f"and not inferior to any single competitor layer")

    json.dump(dict(test="6b sub-cell localization", sector="energy (GNFR-A)",
                   n_plants=int(len(p)), uniform_baseline=0.25,
                   pass_criterion="median(TIER 2) > 0.25, Wilcoxon p < 0.05, and not "
                                  "inferior to any single competitor layer",
                   winner=win, passed=bool(passed), non_inferiority=verdict,
                   tier1_is_a_tautology=True, results=res),
              open(OUT / "test6b_subcell.json", "w"), indent=2)
    print(f"wrote {OUT / 'test6b_subcell.json'}")


if __name__ == "__main__":
    main()
