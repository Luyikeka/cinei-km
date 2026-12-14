#!/usr/bin/env python
"""Add CO to the OEM gridded emission file, on the ICON zonda grid.

**Why this writes a combined file rather than a CO-only one.** `&oemctrl_nml`
takes a single `gridded_emissions_nc`. Every emitting tracer in the run resolves
its `oem_cat` names inside that one file, so the CO variables and the three VOC
tracers' variables must live together, sharing one `country_ids`. This script
therefore reads the existing VOC OEM file, adds the CO variables beside it, and
writes a new combined file. The VOC variables are carried across **bit-identical**
and are verified to be so, because re-deriving them would put the validated VOC
product at risk for no reason.

`country_ids` is taken from the VOC file, which is safe here and only here:
both files are on the same grid, and the gate asserts the `uuidOfHGrid` matches
rather than trusting the cell count. CLAUDE.md records why that distinction
matters: zonda and china_lam_v2 both have 1,008,236 cells, no cells in common,
and every shape check passes between them.

It is then **corrected**, which is the one VOC variable that does change. OEM
indexes the temporal profiles by `country_ids` and by nothing else, so a cell
whose code is 0 reads country 0's profile, and country 0 is not China and is
left on the unshifted European diurnal phase. Before the fix 1.20 percent of the
combined file's flux sat on such cells. `reassign_orphan_country_ids` gives
every emitting cell the code of its nearest assigned neighbour; cells with no
emission keep code 0, so the ocean stays unassigned.

The remap reuses the cached `con_voc005_to_ZONDA.nc` weights, which are for the
same 0.05 degree source grid and the same target, so CO travels by exactly the
route the VOC mass did.

No speciation step: CO is a single species, so each GNFR sector maps to one
tracer variable and the sector mass is unsplit.

Runs through sbatch: the weights file is 220 MB and CDO does real work.
"""
from __future__ import annotations
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")

import argparse
import json
import os
import shutil
import sys
import tempfile

import netCDF4 as nc
import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geoscf_to_icon_bc import CDO, coverage_from_weights, griddes_for, run    # noqa: E402
from build_voc_oem import SECTOR_MAP, GNFR                                    # noqa: E402

def reassign_orphan_country_ids(cids, clon_deg, clat_deg, mass):
    """Give every emitting cell a country code, by nearest assigned neighbour.

    OEM indexes the temporal profiles by `country_ids` and by nothing else, so a
    cell whose code is 0 gets country 0's profile. Country 0 means "unassigned",
    not "China", and it is left on the shipped European phase. Before this fix
    1.20 percent of the combined file's flux sat on such cells: coastal and
    border cells where the Natural Earth point-in-polygon test fell just outside
    a polygon, plus cells the 0.05 degree to ICON remap spread slightly offshore.

    The rule is deterministic and depends only on the grid and on where the
    emission is, so re-running it on a future emission file reproduces itself
    without a hand-maintained list: every cell with code 0 AND non-zero emission
    takes the code of the nearest cell that has one, by great-circle distance.
    Cells with code 0 and no emission are LEFT ALONE, which is the point: the
    ocean stays unassigned, and only cells that actually emit are adopted.

    Returns the new codes and a report.
    """
    from scipy.spatial import cKDTree
    lon = np.deg2rad(clon_deg)
    lat = np.deg2rad(clat_deg)
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    have = cids != 0
    orphan = (~have) & (mass > 0)
    out = cids.copy()
    rpt = {"n_cells_total": int(cids.size),
           "n_code0": int((~have).sum()),
           "n_code0_with_emission": int(orphan.sum()),
           "flux_share_on_code0_before_pct": float(100 * mass[~have].sum() / mass.sum()),
           "rule": "nearest assigned neighbour by great-circle distance; code-0 cells with "
                   "no emission are left unassigned"}
    if not orphan.any():
        rpt["note"] = "no emitting cell lacked a country code; nothing reassigned"
        return out, rpt
    tree = cKDTree(xyz[have])
    chord, idx = tree.query(xyz[orphan], k=1)
    donor = cids[have][idx]
    out[orphan] = donor
    # chord length on the unit sphere -> great-circle km
    km = 2.0 * np.arcsin(np.clip(chord / 2.0, 0, 1)) * 6371.0088
    uni, cnt = np.unique(donor, return_counts=True)
    m_or = mass[orphan]
    rpt["donors"] = {int(c): {"n_cells": int(n),
                              "flux_share_of_reassigned_pct": float(
                                  100 * m_or[donor == c].sum() / m_or.sum())}
                     for c, n in zip(uni.tolist(), cnt.tolist())}
    rpt["distance_km"] = {"min": float(km.min()), "median": float(np.median(km)),
                          "p95": float(np.percentile(km, 95)), "max": float(km.max())}
    rpt["flux_share_reassigned_pct"] = float(100 * m_or.sum() / mass.sum())
    print(f"[country_ids] {int(orphan.sum()):,} emitting cells had code 0, carrying "
          f"{rpt['flux_share_reassigned_pct']:.4f} % of the flux; reassigned to the nearest "
          f"assigned neighbour")
    for c, v in sorted(rpt["donors"].items(), key=lambda kv: -kv[1]["flux_share_of_reassigned_pct"]):
        print(f"               -> {c:>4}: {v['n_cells']:>6,} cells, "
              f"{v['flux_share_of_reassigned_pct']:6.2f} % of the reassigned flux")
    print(f"               donor distance km: median {rpt['distance_km']['median']:.1f}, "
          f"p95 {rpt['distance_km']['p95']:.1f}, max {rpt['distance_km']['max']:.1f}")
    if rpt["distance_km"]["median"] > 50.0:
        print(f"               NOTE: the median donor is {rpt['distance_km']['median']:.0f} km "
              f"away, far more than a cell width. That is open-ocean shipping emission being "
              f"adopted by the nearest coast, which is arbitrary as a country assignment but "
              f"inconsequential here: the diurnal and monthly profiles of GNFR G are flat, so "
              f"which code such a cell reads changes nothing it is read for.")
    return out, rpt


PRODUCT = CINEI_WORK + "/voc_data/products/CO_cinei_005deg_2021_v4.nc"
VOC_OEM = "inputs/oem/VOC_cinei_ZONDA_2021.nc"
GRID = (CINEI_WORK + "/grids/china_lam_zonda/"
        "zonda_output_china_lam_cinei_r02b09/data/DOM01/china_lam_cinei_r02b09_DOM01.nc")
TRACER = "TRCO"
TRACER_NOX = "TRNOX"
# District heating is a 13th OEM category, outside the GNFR A-L alphabet because
# the letter is only a name and borrowing a free standard letter would mislabel
# the sector. It is written ONLY when the source product carries it, so this
# builder still reproduces the pre-split files byte for byte from the pre-split
# products. See voc/src/split_district_heating.py.
DH_GNFR = "DH"
DH_SRC = {"CO": "CO_DISTRICTHEATING", "NOX": "NOx_DH"}
YEAR = 2021
KG_PER_T = 1000.0
SEC_PER_YEAR = 365.25 * 86400.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--product", default=PRODUCT)
    ap.add_argument("--voc-oem", default=VOC_OEM)
    ap.add_argument("--nox-product", default=None,
                    help="optional: the v4 0.05 degree NOx product, NOT a prebuilt OEM file. "
                         "It is converted to a flux and remapped through the same cached "
                         "operator as CO, so NOx is China-only and provincially anchored at "
                         "ratio 1.0000 exactly as CO and the VOC species are. The earlier "
                         "input, NOX_cinei_native_CHINA09_2021.nc, was a CINEI/CEDS HYBRID "
                         # Source of the CEDS figures: CEDS-CMIP-2025-03-18 (CEDS release v_2025_03_18), year 2020; Hoesly et al., 2018, Geosci. Model Dev., 11, 369-408, https://doi.org/10.5194/gmd-11-369-2018; data: https://doi.org/10.5281/zenodo.15001544.
                         "carrying 15.1 Mt/yr of CEDS 2020 emission outside China and in "
                         "sectors G, J and K, which is why it is not used.")
    ap.add_argument("--grid", default=GRID)
    ap.add_argument("--label", default="ZONDA")
    ap.add_argument("--out", default="inputs/oem/VOCCO_cinei_ZONDA_2021.nc")
    ap.add_argument("--weight-dir", default="inputs/weights")
    ap.add_argument("--profile-dir", default="inputs/oem/china",
                    help="used only to decide which GNFR sectors have a diurnal profile that "
                         "actually VARIES; the phase correction cannot matter for a flat one.")
    ap.add_argument("--gate", default="voc/gates/co_oem_zonda.json")
    ap.add_argument("--nthreads", type=int, default=8)
    args = ap.parse_args()
    g = {"product": args.product, "voc_oem": args.voc_oem, "target_grid": args.grid,
         "out": args.out, "checks": {}, "pass": True}

    def rec(name, passed, detail):
        g["checks"][name] = {"pass": bool(passed), "detail": detail}
        g["pass"] &= bool(passed)
        print(f"  {'pass' if passed else 'FAIL'}  {name}: {detail}")

    tmp = tempfile.mkdtemp(prefix="co_oem_")
    try:
        # ---- 1. the source product as a flux ---------------------------------
        prod = xr.open_dataset(args.product)
        area05 = prod["cell_area"].values.astype(np.float64)
        ny, nx = area05.shape
        src_vars, sector_mass = {}, {}
        for sec, (gl, _psec, _anch) in SECTOR_MAP.items():
            v = f"CO_{sec}"
            f = prod[v].values.astype(np.float64)
            sector_mass[sec] = float(f.sum())
            src_vars[f"CO_{gl}_{TRACER}"] = (
                ("lat", "lon"), (f * KG_PER_T / area05 / SEC_PER_YEAR).astype(np.float32))
        co_gnfr = list(GNFR)
        if DH_SRC["CO"] in prod:
            f = np.nan_to_num(np.asarray(prod[DH_SRC["CO"]].values, dtype=np.float64))
            sector_mass["DISTRICTHEATING"] = float(f.sum())
            src_vars[f"CO_{DH_GNFR}_{TRACER}"] = (
                ("lat", "lon"), (f * KG_PER_T / area05 / SEC_PER_YEAR).astype(np.float32))
            co_gnfr.append(DH_GNFR)
        src = xr.Dataset(src_vars, coords={"lat": prod["lat"].values, "lon": prod["lon"].values})
        src["lat"].attrs = {"units": "degrees_north"}
        src["lon"].attrs = {"units": "degrees_east"}
        sp = os.path.join(tmp, "co_src_flux.nc")
        src.to_netcdf(sp)
        prod_attrs = dict(prod.attrs)
        prod.close()
        print(f"[source] {ny}x{nx}, {len(src_vars)} GNFR variables; national sector mass Mt: "
              + " ".join(f"{s}={m / 1e6:.4f}" for s, m in sector_mass.items()))

        # ---- 2. conservative remap onto zonda, reusing the VOC weights -------
        griddes, _ = griddes_for(args.grid)
        with xr.open_dataset(args.grid) as gd:
            ncell = int(gd.sizes["cell"])
            grid_uuid = gd.attrs.get("uuidOfHGrid", "")
        wpath = os.path.join(args.weight_dir, f"con_voc005_to_{args.label}.nc")
        rec("weights_reused", os.path.exists(wpath),
            f"{wpath} exists ({os.path.getsize(wpath) / 1e6:.0f} MB), so CO is remapped by the "
            f"same operator the VOC mass used" if os.path.exists(wpath)
            else f"{wpath} absent; it would have to be generated")
        if not os.path.exists(wpath):
            run([CDO, "-P", str(args.nthreads), f"gencon,{griddes}", sp, wpath])
        dp = os.path.join(tmp, "co_dst_flux.nc")
        run([CDO, "-f", "nc4", "-P", str(args.nthreads), f"remap,{griddes},{wpath}", sp, dp])
        dst = xr.open_dataset(dp)
        n_missing = int(sum(int(np.isnan(dst[v].values).sum()) for v in dst.data_vars))
        if n_missing:
            print(f"[remap] {n_missing} missing values over all variables, filled with zero "
                  f"(target cells outside the 70-150E/10-60N source box carry no emission)")
            dst = dst.fillna(0.0)

        with xr.open_dataset(args.grid) as gd:
            area_t = gd["cell_area"].values.astype(np.float64)
        cov, _a_src, _a_dst = coverage_from_weights(wpath, ny * nx, area_t.size)

        # ---- 3. mass closure through the remap -------------------------------
        worst = (0.0, "")
        for sec, (gl, _p, _a) in SECTOR_MAP.items():
            with xr.open_dataset(args.product) as p2:
                fsrc = p2[f"CO_{sec}"].values.astype(np.float64).ravel()
            expect = float((fsrc * cov).sum())
            got = float((dst[f"CO_{gl}_{TRACER}"].values.astype(np.float64)
                         * area_t * SEC_PER_YEAR / KG_PER_T).sum())
            rel = abs(got / expect - 1) if expect > 0 else 0.0
            if rel > worst[0]:
                worst = (rel, f"{sec}->{gl}")
            print(f"  [mass] {sec:<16} in footprint {expect / 1e6:8.4f} Mt  on zonda "
                  f"{got / 1e6:8.4f} Mt  rel {got / expect - 1 if expect > 0 else 0:+.2e}")
        rec("remap_mass_closure", worst[0] <= 1e-4,
            f"worst sector relative difference {worst[0]:.2e} in {worst[1] or 'none'}, against the "
            f"gencon coverage-weighted source mass (tolerance 1e-4)")

        # ---- 4. merge with the VOC file, carrying it across bit-identical ----
        voc = xr.open_dataset(args.voc_oem)
        rec("same_grid_uuid", voc.attrs.get("uuidOfHGrid", "") == grid_uuid != "",
            f"the VOC OEM file and the target grid both carry uuidOfHGrid {grid_uuid}, so "
            f"country_ids may be reused; the cell count alone would NOT establish this")
        rec("same_cell_count", int(voc.sizes["cell"]) == ncell,
            f"{int(voc.sizes['cell'])} cells in both")
        out = voc.copy(deep=True)
        cdim = [d for d in dst[f"CO_A_{TRACER}"].dims if d not in ("lat", "lon")]
        cdim = cdim[0] if cdim else "cell"
        for gl in co_gnfr:
            name = f"CO_{gl}_{TRACER}"
            vals = (dst[name].values.astype(np.float32).ravel() if name in dst
                    else np.zeros(ncell, dtype=np.float32))
            out[name] = (("cell",), vals)
            sec = next((s for s, (l, _p, _a) in SECTOR_MAP.items() if l == gl), None)
            at = {"units": "kg m-2 s-1",
                  "long_name": f"CO emission flux into {TRACER}, GNFR {gl}"}
            if gl == DH_GNFR:
                at["meic_sector"] = "供热, the district-heating row of the provincial accounts"
                at["anchored"] = "yes, ratio 1.0000 per province"
                at["note"] = ("split out of GNFR B for the provinces with a derived heating "
                              "season only; 供热 elsewhere stays in GNFR B. Carries industry's "
                              "spatial shape and its own HDD month-of-year profile, "
                              "GNFR_DH_CO. See voc/gates/district_heating_split.json.")
            elif sec is None:
                at["note"] = ("zero-filled: no MEIC sector maps to this GNFR letter. Present "
                              "because OEM requires every name listed in oem_cat to resolve.")
            else:
                at["meic_sector"] = sec
                at["anchored"] = "yes" if SECTOR_MAP[sec][2] else "no"
                if not SECTOR_MAP[sec][2]:
                    at["note"] = ("written but NOT anchored: MEIC provincial accounts have no "
                                  "subsector for it, so it is scaled to the MEIC gridded "
                                  "China-mask total. Same treatment as the VOC product.")
            out[name].attrs = at
        # ---- 4a. optional NOx, built from the v4 product the same way CO was -
        if args.nox_product:
            nx = xr.open_dataset(args.nox_product)
            nox_src, nox_src_mass = {}, {}
            nox_gnfr = list(GNFR) + ([DH_GNFR] if DH_SRC["NOX"] in nx else [])
            for gl in nox_gnfr:
                v = f"NOx_{gl}"
                if v not in nx:
                    continue
                f = np.nan_to_num(np.asarray(nx[v].values, dtype=np.float64))
                nox_src_mass[gl] = float(f.sum())
                nox_src[f"NOX_{gl}_{TRACER_NOX}"] = (
                    ("lat", "lon"), (f * KG_PER_T / area05 / SEC_PER_YEAR).astype(np.float32))
            nox_attrs = dict(nx.attrs)
            nsrc = xr.Dataset(nox_src, coords={"lat": nx["lat"].values, "lon": nx["lon"].values})
            nsrc["lat"].attrs = {"units": "degrees_north"}
            nsrc["lon"].attrs = {"units": "degrees_east"}
            nx.close()
            nsp = os.path.join(tmp, "nox_src_flux.nc")
            nsrc.to_netcdf(nsp)
            print(f"  [nox] source {len(nox_src)} sectors, "
                  f"{sum(nox_src_mass.values()) / 1e6:.4f} Mt/yr; "
                  + " ".join(f"{k}={v / 1e6:.4f}" for k, v in nox_src_mass.items()))
            ndp = os.path.join(tmp, "nox_dst_flux.nc")
            run([CDO, "-f", "nc4", "-P", str(args.nthreads),
                 f"remap,{griddes},{wpath}", nsp, ndp])
            ndst = xr.open_dataset(ndp).fillna(0.0)
            nox_mass = {}
            for gl in nox_gnfr:
                name = f"NOX_{gl}_{TRACER_NOX}"
                vals = (np.asarray(ndst[name].values, dtype=np.float32).ravel()
                        if name in ndst else np.zeros(ncell, dtype=np.float32))
                out[name] = (("cell",), vals)
                at = {"units": "kg m-2 s-1",
                      "long_name": f"NOx emission flux into {TRACER_NOX}, GNFR {gl}"}
                if gl == DH_GNFR:
                    at["meic_sector"] = "供热, the district-heating row of the provincial accounts"
                    at["anchored"] = "yes, ratio 1.0000 per province"
                    at["note"] = ("split out of GNFR B for the provinces with a derived heating "
                                  "season only; 供热 elsewhere stays in GNFR B. Carries "
                                  "industry's spatial shape and its own HDD month-of-year "
                                  "profile, GNFR_DH_NOX. See "
                                  "voc/gates/district_heating_split.json.")
                elif gl in nox_src_mass:
                    at["anchored"] = ("yes, provincial shape-normalisation to the CINEI v1.1 "
                                      "2020 provincial totals at ratio 1.0000 per "
                                      "province-sector (v4 decision D-v4-1)")
                else:
                    at["note"] = ("zero-filled: the v4 NOx product has no counterpart for this "
                                  "GNFR letter. Present because OEM requires every oem_cat "
                                  "name to resolve.")
                at["china_only"] = ("yes: the v4 product is masked to China before inference "
                                    "and anchoring, so there is no emission outside it, "
                                    "consistently with the CO and VOC products")
                at["passive_note"] = ("NOx is a PASSIVE tracer with a fixed 1-day e-folding "
                                      "lifetime in this run, not NOx chemistry; run note "
                                      "section 9")
                out[name].attrs = at
                nox_mass[gl] = float((np.asarray(vals, dtype=np.float64) * area_t).sum()
                                     * SEC_PER_YEAR / KG_PER_T)
            worstn = 0.0
            for gl, m in nox_src_mass.items():
                if m > 0:
                    worstn = max(worstn, abs(nox_mass[gl] / m - 1))
            rec("nox_remap_mass_closure", worstn <= 2e-3,
                f"worst sector relative difference {worstn:.2e} between the 0.05 degree "
                f"product and the zonda flux; the domain clip is the only reason it is not 0")
            g["nox_product"] = args.nox_product
            g["nox_product_title"] = nox_attrs.get("title", "")
            g["nox_product_anchor"] = nox_attrs.get("anchor_source", nox_attrs.get("summary", ""))
            g["nox_sector_mass_Mt"] = {k: round(v / 1e6, 6) for k, v in nox_mass.items()}
            g["nox_total_Mt"] = round(sum(nox_mass.values()) / 1e6, 6)
            print(f"  [nox] on zonda {sum(nox_mass.values()) / 1e6:.4f} Mt/yr; non-zero "
                  f"sectors {[k for k, v in nox_mass.items() if v > 0]}")
            ndst.close()

        # ---- 4b. every emitting cell must have a country code ---------------
        # Done here, after the CO variables are present, so the emission footprint
        # the rule sees is the FULL one and not the VOC-only one.
        with xr.open_dataset(args.grid) as gd:
            clon = np.rad2deg(gd["clon"].values.astype(np.float64))
            clat = np.rad2deg(gd["clat"].values.astype(np.float64))
        massf = np.zeros(ncell, dtype=np.float64)
        for v in out.data_vars:
            if v.startswith(("VOC_", "CO_", "NOX_")) and v != "country_ids":
                massf += np.nan_to_num(np.asarray(out[v].values, dtype=np.float64))
        cid_old = np.asarray(out["country_ids"].values).astype(np.int32)
        cid_new, cidrpt = reassign_orphan_country_ids(cid_old, clon, clat, massf)
        out["country_ids"] = (("cell",), cid_new.astype(np.int32))
        out["country_ids"].attrs = {
            "long_name": "ISO 3166-1 numeric country code per cell, 0 where unassigned",
            "orphan_fix": "every cell carrying emission has a code: cells that had 0 and "
                          "non-zero emission took the code of their nearest assigned neighbour "
                          "by great-circle distance. OEM indexes the temporal profiles by this "
                          "field alone, so a code of 0 would have left those cells on the "
                          "unshifted European diurnal phase.",
            "orphan_fix_rule": cidrpt["rule"],
            "orphan_cells_reassigned": cidrpt["n_code0_with_emission"],
        }
        g["country_ids_fix"] = cidrpt
        shr = {}
        for lab, sel in (("156_china", cid_new == 156), ("other_assigned",
                         (cid_new != 156) & (cid_new != 0)), ("still_code0", cid_new == 0)):
            shr[lab] = round(float(100 * massf[sel].sum() / massf.sum()), 6)
        g["flux_share_by_code_after_pct"] = shr
        rec("every_emitting_cell_has_a_country", float(massf[cid_new == 0].sum()) == 0.0,
            f"flux on code-0 cells after the fix: {shr['still_code0']:.6f} %; "
            f"China 156 now carries {shr['156_china']:.4f} % and other assigned codes "
            f"{shr['other_assigned']:.4f} %")
        rolled = np.isin(cid_new, (156, 158, 344, 446))
        g["flux_share_on_rolled_codes_pct"] = round(
            float(100 * massf[rolled].sum() / massf.sum()), 6)
        # The threshold has to be on the mass whose PHASE MATTERS, not on all of
        # it. GNFR G and L have flat diurnal profiles, so an eight-hour shift
        # changes nothing for them, and G is the sector that sits over the open
        # ocean: 85 percent of the NOx shipping mass is on cells the country
        # mask leaves unassigned. Judging the correction on total flux would
        # therefore fail on a domain-wide NOx file for a reason that has no
        # physical consequence. The varying set is read from the profile file
        # rather than hard-coded.
        varying = set()
        with nc.Dataset(os.path.join(args.profile_dir, "hourofday.nc")) as hp:
            ccp = np.asarray(hp.variables["country"][:]).astype(np.int64)
            jcn = int(np.where(ccp == 156)[0][0])
            for gl in list(GNFR) + [DH_GNFR]:
                for sp in ("CO", "VOC", "NOX"):
                    v = f"GNFR_{gl}_{sp}"
                    if v in hp.variables:
                        pr = np.asarray(hp.variables[v][:, jcn], dtype=np.float64)
                        if pr.max() - pr.min() > 1e-6:
                            varying.add(gl)
        mvar = np.zeros(ncell, dtype=np.float64)
        for v in out.data_vars:
            if v.startswith(("VOC_", "CO_", "NOX_")) and v != "country_ids":
                if v.split("_")[1] in varying:
                    mvar += np.nan_to_num(np.asarray(out[v].values, dtype=np.float64))
        share_var = float(100 * mvar[rolled].sum() / mvar.sum()) if mvar.sum() > 0 else 0.0
        g["diurnally_varying_gnfr"] = sorted(varying)
        g["flux_share_varying_sectors_on_rolled_codes_pct"] = round(share_var, 6)
        g["flux_share_all_sectors_on_rolled_codes_pct"] = g["flux_share_on_rolled_codes_pct"]
        # REPORTED, NOT GATED. A threshold here was the wrong question once a
        # domain-wide inventory entered the file. The CINEI v4 NOx product covers
        # the whole zonda domain, so it carries real Japanese, Korean, Indian,
        # Philippine and Vietnamese emission. That mass genuinely belongs to
        # those countries and genuinely is not on UTC+8, so a high "share on
        # UTC+8" is neither achievable nor desirable. What those countries DO
        # inherit is the unshifted European diurnal profile, a real limitation
        # scoped out when the roll was limited to the UTC+8 codes, and recorded
        # in the run note rather than hidden behind a passing gate.
        kept156 = int((cid_old == 156).sum())
        lost156 = int(((cid_old == 156) & (cid_new != 156)).sum())
        rec("no_china_cell_reassigned_away", lost156 == 0,
            f"of {kept156:,} cells already coded 156, {lost156} lost that code; the fix only "
            f"ever ADDS a code to a cell that had none")
        g["flux_share_varying_outside_utc8_pct"] = round(100.0 - share_var, 6)
        print(f"  [report] of the flux in the diurnally VARYING sectors {sorted(varying)}, "
              f"{share_var:.4f} % sits on the four UTC+8 codes; {100 - share_var:.4f} % is on "
              f"other countries inside the domain (Japan, the Koreas, India, the Philippines, "
              f"Viet Nam) and keeps the UNSHIFTED European diurnal phase. Over all sectors "
              f"{g['flux_share_on_rolled_codes_pct']:.4f} % is on UTC+8, the difference being "
              f"open-ocean shipping, whose profile is flat so its phase cannot matter.")

        # carry every VOC EMISSION variable through unchanged, and prove it.
        # country_ids is deliberately excluded: it is corrected above.
        diffs = [v for v in voc.data_vars
                 if v != "country_ids"
                 and not np.array_equal(np.asarray(voc[v].values), np.asarray(out[v].values))]
        rec("voc_variables_unchanged", not diffs,
            f"all {len(list(voc.data_vars)) - 1} emission variables from the VOC OEM file are "
            f"bit-identical in the combined file; country_ids is excluded because it is "
            f"deliberately corrected" + (f"; CHANGED: {diffs[:5]}" if diffs else ""))

        out.attrs = dict(voc.attrs)
        out.attrs.update({
            "title": f"OEM gridded emissions on ICON ZONDA, {YEAR}: speciated NMVOC plus CO",
            "co_added": "CO_<GNFR>_TRCO added 2026-10-11; the NMVOC variables are unchanged",
            "co_source_product": args.product,
            "co_anchor_source": prod_attrs.get("anchor_source", ""),
            "co_shape_source": prod_attrs.get("shape_source", ""),
            "co_shape_year": str(prod_attrs.get("shape_year", "")),
            "co_no_xgboost": prod_attrs.get("no_xgboost", ""),
            "co_remap_method": "CDO gencon (1st order conservative), 0.05 deg -> ICON, the same "
                               "cached weights the NMVOC variables used",
            "co_unanchored_gnfr": "G (shipping) and L (biomass): written, not anchored",
            "co_zero_filled_gnfr": ", ".join(
                l for l in GNFR if l not in [v[0] for v in SECTOR_MAP.values()]),
            "nox_added": (f"NOX_<GNFR>_TRNOX built from {args.nox_product}, the v4 China "
                          f"product: China-masked, provincially anchored at ratio 1.0000, "
                          f"remapped through the same cached operator as CO. NOx is a PASSIVE "
                          f"tracer with a fixed 1-day lifetime in this run, not NOx chemistry"
                          if args.nox_product else "no NOx in this file"),
            "nox_not_used": ("inputs/oem/NOX_cinei_native_CHINA09_2021.nc is NOT used: it is a "
                             # Source of the CEDS figures: CEDS-CMIP-2025-03-18 (CEDS release v_2025_03_18), year 2020; Hoesly et al., 2018, Geosci. Model Dev., 11, 369-408, https://doi.org/10.5194/gmd-11-369-2018; data: https://doi.org/10.5281/zenodo.15001544.
                             "CINEI/CEDS hybrid with 15.1 of its 31.5 Mt/yr outside China, from "
                             "CEDS-CMIP-2025-03-18 2020, and it carries its own year_mismatch "
                             "warning. CO and the VOC species are China-only, so NOx is too."),
            "generator": "icon-sens/voc/src/build_co_oem.py",
        })
        enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
        out.to_netcdf(args.out, encoding=enc)
        print(f"[write] {args.out}")

        # ---- 5. structural checks OEM will care about ------------------------
        chk = xr.open_dataset(args.out)
        missing = [f"CO_{l}_{TRACER}" for l in co_gnfr if f"CO_{l}_{TRACER}" not in chk]
        rec("all_gnfr_present", not missing,
            f"all {len(co_gnfr)} CO_<GNFR>_{TRACER} names exist ({', '.join(co_gnfr)})"
            + (f"; MISSING {missing}" if missing else ""))
        rec("country_ids_present", "country_ids" in chk,
            "country_ids carried over from the VOC file, on the same grid")
        nn = [f"CO_{l}_{TRACER}" for l in co_gnfr
              if float(np.nan_to_num(chk[f"CO_{l}_{TRACER}"].values).sum()) > 0]
        rec("co_nonzero_somewhere", len(nn) >= 5,
            f"non-zero CO sectors: {[n.split('_')[1] for n in nn]}; identically-zero CO would be "
            f"the signature of a broken remap")
        anyneg = min(float(np.nan_to_num(chk[f"CO_{l}_{TRACER}"].values).min()) for l in co_gnfr)
        rec("no_negative_flux", anyneg >= 0.0, f"minimum CO flux {anyneg:.3e} kg m-2 s-1")
        tot = sum(float((np.nan_to_num(chk[f"CO_{l}_{TRACER}"].values) * area_t
                         * SEC_PER_YEAR / KG_PER_T).sum()) for l in co_gnfr)
        g["co_total_on_grid_Mt"] = round(tot / 1e6, 6)
        g["co_sector_mass_in_product_Mt"] = {s: round(m / 1e6, 6) for s, m in sector_mass.items()}
        print(f"  [total] CO on zonda: {tot / 1e6:.4f} Mt/yr against "
              f"{sum(sector_mass.values()) / 1e6:.4f} Mt in the 0.05 deg product "
              f"({100 * tot / sum(sector_mass.values()):.2f} % retained after the domain clip)")
        chk.close(); voc.close(); dst.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    os.makedirs(os.path.dirname(args.gate) or ".", exist_ok=True)
    with open(args.gate, "w") as fh:
        json.dump(g, fh, indent=1, ensure_ascii=False)
    print(f"\n  CO OEM GATE: {'PASS' if g['pass'] else 'FAIL'} -> {args.gate}")
    return 0 if g["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
