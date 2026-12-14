# CINEI v2.1 downscaling, v4 SERVE PATH: design doc

Status: DESIGN ONLY. No implementation code has been written. This document is for
review before any code exists.

v4 rebuilds the SERVE path (mask, predict, split, anchor, write). It does NOT change the
model, the features, the CV scheme, or the training. v3 is citation-frozen (three
independent faults: unmasked globally, unnormalized across resolutions, false units
label). See experiment log Sessions 7e, 7g, and the V4 SPEC section.

## 1. What changed since the spec was written

Two findings from Session 8 change the design. Both are recorded in full in the log.

**The anchoring source is not what we assumed (Session 8c).** The going-in decision was
"CINEIv1.1 provincial accounts as primary, MEIC provincial accounts as sensitivity". The
discovery step inverts this:

- CINEIv1.1 has **no accounts table at all**. It ships as a 0.25 deg grid only (320x200,
  8 sector variables), with **no province dimension and no units attribute on any
  variable**. A CINEIv1.1 provincial anchor is obtainable only by grid aggregation.
- MEIC v2 **does** have a true per-province accounts table (31 provinces x 22 subsectors,
  ton/yr, reconciling to the national CSV to the last digit), but **only for 2021, 2022,
  2023**. There is none for 2020, the target year.
- The gridded MEIC 0.1 file we train on is a **different inventory version** from the v2
  accounts tables: power agrees to 1.5% (3.790 vs 3.733 Tg/yr for 2020) but all-sector
  differs by 24% (24.494 vs 19.785 Tg/yr).

Consequence: anchoring to an external accounts table would silently inject a 24%
inventory-version bias while *appearing* to add rigor. The anchor must be self-consistent
with the training target. See section 4.

**DDf is not the plant-ranking driver (Session 8b).** The attribution control shows the
43-feature field alone reaches Spearman +0.622 against Chen; adding DDf moves it to
+0.627. This does not change the v4 design, but it changes what the v4 acceptance test is
allowed to claim, and it is why the weight-layer choice for sector A is an open question
rather than a foregone one (section 3).

## 2. Pipeline shape

Five stages, one script each, each writing a checkpointed artifact so a stage can be
rerun without redoing the ones before it.

```
src/v4/
  v4_00_grids.py      # grid + mask contract. Builds and ASSERTS the 0.1 <-> 0.05 parent
                      #   map. Single source of truth for every other stage.
  v4_10_predict.py    # mask FIRST, then predict at 0.1 deg, per sector.   -> pred_01
  v4_20_weights.py    # build the within-cell 0.05 weight layers, per sector. -> w_005
  v4_30_split.py      # dasymetric split 0.1 -> 0.05 using w. Mass-conservative. -> field_005
  v4_40_anchor.py     # provincial anchoring, on ton/yr/grid semantics. -> anchored_005
  v4_50_write.py      # NetCDF writer. Metadata DERIVED, conservation ASSERTED.
  v4_99_accept.py     # acceptance tests (section 6). Exit nonzero on failure.
```

Rationale for splitting weights from the split itself: the weight layer is the one open
design choice, and we will want to swap it and re-run `30/40/50` without re-predicting.

### IO contract

Every stage reads and writes a single `.npz` per sector, plus a JSON sidecar recording
what it did. The JSON sidecars are what stage `50` reads to *generate* the NetCDF
metadata, so the metadata cannot drift from the operation (pillar P5).

| stage | reads | writes | invariant asserted on write |
|---|---|---|---|
| 00 | province mask 0.1, features_005 lattice | `grids.npz` (parent map, areas, masks) | every 0.05 cell has exactly one 0.1 parent; each 0.1 cell has exactly 4 children |
| 10 | `grids.npz`, feature table, model | `pred_01_{sector}.npz` | prediction is finite, >= 0, and zero outside the province mask |
| 20 | `grids.npz`, weight source layers | `w_005_{sector}.npz` | within every 0.1 cell, the 4 child weights sum to 1.0 (tol 1e-6) |
| 30 | `pred_01`, `w_005` | `field_005_{sector}.npz` | for every 0.1 cell: sum of its 4 children == parent value (tol 1e-9 relative) |
| 40 | `field_005`, provincial targets | `anchored_005_{sector}.npz` | per-province sum == provincial target (tol 1e-6 relative) |
| 50 | all of the above + sidecars | `NOX_xgboost_005deg_2020_v4.nc` | national total == anchoring target; units string == what the code actually did |

The invariants are `assert`s in the code, not comments. A stage that cannot satisfy its
invariant fails loudly rather than writing a plausible-looking array.

### Units, stated once and carried

The arrays are **ton/yr per 0.05 cell** (extensive, per-cell mass) end to end, because
that is what CINEIv1.1 and MEIC both are. The writer emits `units = "t yr-1 cell-1"` and
`cell_methods = "area: sum"`. If a flux is ever wanted, it is a **separate, explicit**
line dividing by cell area (m2, computed on the actual sphere, latitude-dependent) and by
seconds per year, and only then may the label say `kg m-2 s-1`. v3's entire units failure
was writing the flux label without ever performing that division.

## 3. Per-sector weight layers (the one open design choice)

The weight layer `w` decides how a 0.1 cell's mass is distributed among its four 0.05
children. It only ever redistributes *within* a parent cell, so it can never change a
provincial total, and (to within disc-boundary effects) never change a plant share.

Going-in decisions, as given:

| GNFR | CINEI sector | weight layer | source column |
|---|---|---|---|
| A | energy | DDf multi-year mean, clipped at 0 | `ddf_cold`/`ddf_warm` aggregate |
| F | transportation | road density | `new_road_density` |
| C | residential | builtup | `old_WorldCover_builtup_2021` |
| B | industry | builtup (fallback) | `old_WorldCover_builtup_2021` |
| K | agriculture | builtup (fallback) | -- see objection below |
| G | shipping | builtup (fallback) | -- see objection below |

Three things I want to raise before this is frozen.

**(a) The degenerate-weight problem, which must be solved regardless of the choice.**
Any weight layer can sum to **zero** inside a 0.1 cell that nonetheless carries emissions:
a rural cell with emissions but no builtup, a cell where clipped DDf is zero everywhere.
Then `w = shp/shp.sum()` is 0/0. This is not an edge case, it is common. The contract
must be an explicit **fallback chain**, evaluated per parent cell:

```
w_parent = primary weight layer, clipped at >= 0
if w_parent.sum() <= eps:  w_parent = secondary layer      # sector-specific
if w_parent.sum() <= eps:  w_parent = uniform (0.25 each)  # always terminates
```

Uniform is the guaranteed terminator: it is exactly what a mass-conservative split with
*no* sub-cell information should do, and it preserves conservation. Every stage-20 sidecar
records **how many cells fell to each rung of the chain**, because "90% of sector K fell
through to uniform" is a result, not a footnote, and it silently turns a dasymetric claim
into a uniform-smear claim if unreported.

**(b) Builtup is the wrong fallback for K and G, and I would not ship it.**
- **K (agriculture)**: NOx from agriculture is soil/fertilizer/livestock. Builtup is
  *anti-correlated* with it. Splitting agricultural emissions toward the built-up quarter
  of each cell is worse than uniform. Proposed: `old_MODIS_cropland_2020` or
  `new_dw_crops`, fallback uniform.
- **G (shipping)**: emissions are over water; builtup is identically zero over sea, so
  **every** shipping cell falls through the chain and the "dasymetric" split is uniform in
  100% of cells, dressed up as something else. Proposed: `old_GFW_vessel_hours_2016`
  (which is exactly the right physical proxy and is already in the table), fallback
  uniform. If we do not want to defend a shipping weight at all, the honest move is to
  declare G **uniform by design** and say so in the metadata.

Both are a strict improvement and neither costs anything. I want sign-off before coding
them, since they deviate from "builtup as fallback for all others".

**(c) A concern about DDf as the sector-A weight, which I want on the record.**
It is physically the most attractive choice, but note what Session 8b just established:
DDf ranks plants only marginally better than nothing (+0.004 Spearman over base43) and
scores |Spearman| < 0.08 against the MEIC target. A layer that weak *may* not carry usable
**within-0.1-cell** information, and at 0.05 the DDf field is itself derived from TROPOMI
at ~5.5 km native resolution, i.e. it is **smoother than the grid we are splitting onto**.
There is a real risk it acts as an approximately-uniform weight with extra steps.

`new_pp_capacity_mw` / `new_pp_nox_emis` are the competing candidate: for GNFR-A they are
near-perfect dasymetric information (a power plant is a point, and we know where it is).
Section 6 proposes the test that decides this on evidence rather than on preference.

## 4. Anchoring (pillar P3), revised

**Primary anchor: provincial totals aggregated from the same MEIC 0.1 grid used as the
training target** (province mask x target grid), applied per province, on ton/yr/grid
semantics.

This is exact, self-consistent with what the model was trained to reproduce, available for
the target year, and cannot disagree with the target by an inventory-version offset.

**Sensitivity variant: the MEIC v2 provincial accounts table (2021-2023).** Run it, report
the spread, do not ship it as primary. It cannot be primary for 2020 because it does not
exist for 2020.

**Rejected: CINEIv1.1 provincial accounts.** They do not exist.

Anchoring is per province, not one national constant, because a national constant cannot
correct a spatially structured bias, and the provincial CV already makes the province the
unit of generalization. Stage 40 asserts the per-province sums after scaling.

## 5. Masking (pillar P1)

The province mask is applied **before** inference, not after. v3 predicted over all
25,920,000 global cells and XGBoost, having no concept of "no data here", returned
in-range values everywhere (3,300 units of Public Power in Antarctica). Masking first is
also ~40x cheaper. Stage 10 asserts that the prediction is identically zero outside the
mask, by construction rather than by clipping afterward.

## 6. Acceptance tests

### 6a. The specified test, and an honest note about what it can prove

Specified: after v4 builds, rerun Step 2 at 0.05; pass = sector-A plant share recovers to
the ~11-15% band and Spearman vs Chen does not degrade against the 0.1 result.

I will implement exactly this, but it should be understood for what it is: **it is a
conservation regression test, and it passes by construction.** A mass-conservative split
cannot move mass across 0.1 cell boundaries, so the 15 km disc sums are preserved up to
disc-boundary rounding, and the plant share and Spearman *must* come back at the 0.1 deg
values (11.31% and +0.627) whatever weight layer we choose. That is precisely the property
v3 lacked (share collapsed to 0.70%), so it is a test worth having as a guard against
regression. But it will **not** discriminate between builtup, roads, DDf, and pp_capacity,
and if it passes we must not report it as evidence that the weight layer is good.

### 6b. The test that actually discriminates the weight layer

The weight layer's only job is placing mass **within** a 0.1 cell. So test exactly that,
at 0.05, where the truth is known:

**Sub-cell localization, sector A.** Each of the 124 coal plants has a known coordinate,
which lands in exactly one of the four 0.05 children of its 0.1 parent cell. For each
candidate weight layer, measure the fraction of the parent cell's mass assigned to the
child that actually contains the plant. Uniform scores 0.25 by definition. A useful weight
layer scores materially above 0.25; a weight layer that scores 0.25 is uniform with extra
steps, and a weight layer that scores *below* 0.25 is actively anti-informative and must
be rejected.

This is cheap (no retraining, it reads `w_005` directly), it is a real out-of-sample test
of sub-cell information, and it settles DDf vs pp_capacity vs builtup for sector A on
evidence. The same construction works for F using the Beirle point sources, and it is the
only proposed test that can fail in an informative way.

I recommend we run 6b across all four candidates for sector A before freezing the weight
config, and let it pick.

### 6c. Cheap invariants, run every build

- Conservation: every 0.1 parent equals the sum of its 4 children (tol 1e-9 relative).
- Mask: zero mass outside the province mask; zero finite cells outside China. This is the
  direct v3 regression guard (v3: 97.5% of mass outside the China bbox).
- Units: national total, recomputed from the written NetCDF under the label the file
  itself declares, must land within tolerance of the anchoring target (3.790 Tg/yr for
  power). This is the test v3 fails by 13,705x under one reading and by ~15 orders of
  magnitude under the other.
- Fallback-chain census: report the per-sector fraction of cells that fell through to
  uniform (section 3a). No silent smearing.

## 7. DECISIONS (signed off 2026-07-14). These supersede the recommendations above.

**D-v4-1. Anchor: CINEIv1.1 provincial totals, area-weighted, as PRIMARY.**
Overrides my section-4 recommendation. The rationale is product identity (v2.1 is the
high-resolution version of v1.1) plus the exact 2020 year match, which outweigh the
inconvenience of grid aggregation. MEIC-0.1-grid provincial totals and the MEIC v2
accounts table (2021-2023) both become SENSITIVITY VARIANTS, the latter carrying the
noted 24% inventory-version gap.

Measured before accepting (this is what makes the decision safe, and it was not known
when section 4 was written):

    CINEIv1.1 2020, energy      raw grid sum   6.573 Tg/yr
                                CHINA-MASKED   3.593 Tg/yr   <- the anchor
    MEIC 2020, power            gridded target 3.790 Tg/yr   (ratio 0.948)
                                v2 accounts    3.733 Tg/yr   (ratio 0.963)

The two inventories agree to within 5% for sector A, so anchoring a MEIC-trained model to
CINEIv1.1 totals rescales sector A by about 5%. That is a deliberate, small, documented
product choice, not a hidden bias. All-sector: CINEIv1.1 China-masked 22.506 Tg/yr, vs
MEIC gridded 24.494 and MEIC accounts 19.785, i.e. v1.1 sits between the two MEIC
versions. Per-sector China-masked v1.1 2020 totals (Tg/yr): energy 3.593, industry 8.255,
residential 0.782, transportation 6.704, agriculture 1.317, waste 1.504, shipping 0.304,
aviation 0.049.

NOTE, recorded so it is never rediscovered: **45% of the raw CINEIv1.1 energy grid lies
OUTSIDE China.** Its domain is lon 70-150, lat 10-60, which contains India, Southeast
Asia, Korea and Japan. Any total taken from that file without a mask is wrong by ~1.8x.
This is pillar P1 reappearing at the anchoring stage, and it is exactly the class of error
that produced v3.

Boundary cells: a 0.25 cell straddling a provincial border is split by AREA-WEIGHTED
assignment (subdivide into 0.05 subcells, assign each to a province via the 0.1 province
mask, weight by cos(lat)). No cell is assigned wholesale to one province.

**D-v4-2. Acceptance: test 6b is THE acceptance criterion.** The 0.1-return check
(plant share and Spearman coming back at the 0.1 values) is retained as a REGRESSION GUARD
only, and may not be reported as evidence that a weight layer is good.

**D-v4-3. Weights.** K -> cropland (approved). G -> vessel density if an existing layer is
on hand, else uniform-over-water with the fallback logged. `old_GFW_vessel_hours_2016` IS
in the feature table, so G uses it, with uniform as the terminator. The fallback chain
terminating in uniform is adopted, and the **per-sector fall-through census is written
into the product metadata**, not just the log.

**D-v4-4. Sector A: decided by test 6b on three candidates.**
  1. `pp_capacity` point-split (`new_pp_capacity_mw`)
  2. `DDf` multi-year mean, clipped at zero
  3. LAYERED: pp where catalog plants exist, DDf local-maxima where they do not, builtup else

### A circularity trap in test 6b, and how it is handled

The 124 coal plants are almost certainly a subset of the same power-plant catalog that
`new_pp_capacity_mw` is built from. If so, the pp layer already **contains the answer key**
and will score near 1.0 on test 6b by construction. That number would be a tautology, not
a validation, and reporting it as though pp "won" would be a self-deception of exactly the
kind the v3 audit exists to prevent.

It is handled by splitting the test, not by dropping the candidate:

- **Tier 1, catalog-covered cells** (parent 0.1 cell has pp_capacity > 0). Here pp is
  correct BY CONSTRUCTION (a plant is a point and we know where it is). It is not being
  validated, it is being used. Its 6b score is reported and explicitly labeled a
  tautology.
- **Tier 2, catalog BLIND SPOTS** (parent 0.1 cell has pp_capacity == 0, yet a real plant
  from the 124 sits there). This is a clean, non-circular test set, and it is precisely the
  population the layered scheme's DDf tier exists to serve. On this subset, DDf, builtup
  and uniform compete on equal terms, none of them having seen the plant. **This subset is
  the real experiment**, and it is what decides whether the layered scheme's middle tier is
  worth having.

If Tier 2 is empty (every one of the 124 is in the catalog), we say so and conclude that
the DDf tier cannot be validated against this plant list, rather than inventing a score.

## 8. FINAL DECISIONS (signed off 2026-07-14, second pass) AND WHAT THE TESTS RETURNED

**D-v4-1 (final). Three anchor tables, ONE code path.** `v4_30_split.py <anchor_key>`.

| key | table | year | role |
|---|---|---|---|
| `anchor_primary` | CINEIv1.1 grid, provincial aggregation, area-weighted | 2020 | **SHIPS** |
| `sensitivity_meic_grid` | the MEIC grid the model trains on | **~2017** | internal consistency |
| `sensitivity_meic_accounts` | MEIC v2 provincial accounts | 2021 | outer bound |

The MEIC training grid's year was checked, not assumed: `NOx_0.1x0.1.nc` declares **no year
attribute at all** (only `creattime 2022-09-19`). Its all-sector total, 24.494 Tg, exceeds
EVERY MEIC v2 accounts year (2015 is the max at 23.549), so it is an older MEIC version,
and a sibling file `NOx_annual_2017_0.1deg.nc` sits in the same directory. It is therefore
~2017, and anchoring a 2020 product to it would mislabel the year. Confirms the decision.

Sector-A national total under the three anchors: **3.609 / 3.591 / 3.415 Tg/yr** (a 5%
spread, which is the honest uncertainty attributable to the choice of anchor).

Two things the sensitivity tables cannot do, recorded rather than papered over:
- The MEIC v2 accounts have **no shipping subsector** and report **zero NOx for
  agriculture** (soil and livestock NOx are outside MEIC's anthropogenic scope). Those two
  sectors are DROPPED from that variant, not silently zeroed.
- The accounts cover the 31 mainland provinces only: no Hong Kong, Macau, Taiwan. Province
  13 is **backfilled from the primary table** and named in the report. Never a silent zero.
- District heating (供热, 2.5 Tg) is NOT folded into energy: the gridded MEIC `NOx_POWER`
  total tracks 电力 alone. Where the gridded product puts heating is undocumented, so this
  variant leaves 供热 unassigned rather than guessing.

**D-v4-3 (final). G: a vessel layer EXISTS.** `old_GFW_vessel_hours_2016` (AIS-derived,
Global Fishing Watch), 322,450 nonzero 0.05 cells, already in the feature table. Shipping
uses it, with uniform as the terminator. Uniform-over-water was not needed.

**D-v4-4 (final). Sector A = pure DDf, argmax. Decided by 6b, against my recommendation.**
Scored on the 83 catalog-blind-spot plants, which nothing in the pipeline has seen:

| candidate | median (T2) | mean (T2) | p vs uniform | zero weight on truth |
|---|---|---|---|---|
| uniform | 0.250 | 0.250 | - | 0% |
| builtup | 0.250 | 0.362 | <1e-4 | 8% |
| **pure pp_capacity** | 0.250 | 0.250 | n.s. | 15% |
| ddf soft | 0.372 | 0.385 | <1e-4 | 0% |
| ddf^6 | 0.682 | 0.613 | <1e-4 | 0% |
| **pure DDf (argmax)** | **1.000** | **0.678** | **3.3e-11** | 27% |
| **layered hybrid** | 1.000 | 0.678 | <1e-4 | 40% |

Pass criterion met: median significantly above 0.25 (Wilcoxon, one-sided) AND not inferior
to any single competitor (it beats even ddf^6 at p=0.005). Distribution-free tests, because
the scores are bounded in [0,1] and bimodal.

- **The layered hybrid is DOMINATED and was rejected.** It ties argmax on Tier 2 only
  because it IS DDf there, and it is strictly WORSE on Tier 1 (0.439 vs 0.805). The catalog
  tier actively hurts: `pp_capacity` scores only 0.450 even where it holds the answer key,
  because the catalog's coordinates disagree with our plant list at the ~5 km scale (only
  22 of 41 Tier-1 plants have capacity in their own 0.05 cell).
- **I recommended ddf^6 and the criterion overruled me.** argmax's cost is real and is
  recorded: it puts ZERO weight on the true child for 27% of plants, displacing a whole
  cell's mass by one 0.05 cell. `WEIGHT_MODE = "power"` reverts to ddf^6 in one line.
- Corollary worth stating in the paper: since the pp catalog and our plant list disagree at
  5 km, the truth 6b scores against is itself noisy, so DDf's score is if anything an
  UNDERSTATEMENT.

**Fall-through census (mass-weighted), the reason the census exists.** A, F, K are
genuinely dasymetric; **B, C, G are not**:

| sector | informed | split UNIFORMLY |
|---|---|---|
| energy (A) | ddf_argmax 91.4%, pp 2.5%, builtup 1.5% | 4.6% |
| transportation (F) | road density 99.3% | 0.7% |
| agriculture (K) | cropland 79.2% | 20.8% |
| industry (B) | builtup 55.2% | **44.8%** |
| residential (C) | builtup 41.6% | **58.4%** |
| shipping (G) | vessel hours 48.0% | **52.0%** |

Written into each variable's `attrs` with a caveat string, so the product cannot overclaim.
OPEN for next session: builtup is nonzero in only 5% of China's 0.1 cells, while VIIRS
nightlight and BlackMarble are nonzero in 100% and WorldPop in 86%. Adding nightlight as a
second rung for B and C would drive their uniform fraction to near zero. NOT done
unilaterally: it exceeds the signed-off config, and unlike sector A there is no
point-source truth set to validate it against.
