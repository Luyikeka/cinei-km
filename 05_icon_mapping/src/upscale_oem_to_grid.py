"""Block-aggregate an OEM gridded-emission file from zonda R02B09 onto r03b05, with its gates.

Amendment 8 A8.0 (upscaling rule, approved addition 2) and design A.4:

  * every 5 km cell is assigned, whole, to the r03b05 cell that contains its
    centre (exact spherical point-in-triangle, define_analysis_region.py's
    test, the nearest-centre KD-tree only as the candidate finder);
  * F50 = sum over assigned 5 km cells of F5 x A5, divided by A50, for every
    flux variable (dimension `cell` only, `country_ids` excluded);
  * `country_ids` per 50 km cell by emission-mass majority over every flux
    variable of its 5 km cells (NOx + CO + VOC, the VOC remainder included);
    a cell with no mass takes the majority by 5 km area, a cell with no 5 km
    cell at all takes 0 (its fluxes are zero; 0 resolves on the profile axis).

5 km cells whose centre lies in no r03b05 cell (zonda's centres are 99.99 %
inside) cannot follow the rule; they are assigned to the nearest r03b05
centre so that no mass is dropped, and their number and mass are reported.

Gates, one JSON:
  mass        per variable |M50/M5 - 1| <= 1e-6, M50 read back from the written file;
  negatives   min of every variable >= 0 on the written file; NaN counts (5 km and 50 km) = 0;
  country     the mass whose temporal profile changes (5 km code differs from its
              50 km cell's code) per species family, and the 50 km cells affected; reported;
  dh          NOX_DH_TRNOX and CO_DH_TRCO present and mass-conserved;
  uuid        uuidOfHGrid of the output = the r03b05 grid's, cell count = its cell count;
  provinces   per province per species family, the 50 km total on the mass-majority
              province of each 50 km cell against the 5 km total; 0.5 % per province;
              the gross border-crossing mass is reported beside it. By construction the
              deviation IS the net border crossing, so a failure here is the method's
              floor and the aggregation is not altered to pass it (A.4);
  placement   the mass an area-overlap remap would have put in a different 50 km cell:
              each 5 km triangle sampled with a barycentric lattice of N points per
              edge (28 for N = 7), F5 x A5 x the fraction of points outside the
              assigned cell, per family and in total; reported.

Also reported, for design A.4's CINEI-smooth mapping: the ratio of the summed
5 km area of each block to its 50 km cell area, which decides whether
F5smooth = F50(assign) conserves block mass. The smooth file is not written.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime

import netCDF4 as nc
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from define_analysis_region import load, xyz                           # noqa: E402

FAMILIES = {"TRNOX": lambda v: v.startswith("NOX_") and v.endswith("_TRNOX"),
            "TRCO": lambda v: v.startswith("CO_") and v.endswith("_TRCO"),
            "TRC2H6": lambda v: v.endswith("_TRC2H6"),
            "TRC3H8": lambda v: v.endswith("_TRC3H8"),
            "TRCH3COCH3": lambda v: v.endswith("_TRCH3COCH3"),
            "VOC_REST": lambda v: v.startswith("VOC_") and v.endswith("_REST")}
MASS_TOL = 1e-6
PROV_TOL = 0.005


class Container:
    """Exact spherical point-in-triangle against one grid, the tree built once."""

    def __init__(self, grid, k=8):
        self.g = grid
        self.k = min(k, len(grid["clon"]))
        self.tree = cKDTree(xyz(grid["clon"], grid["clat"]))
        self.vv = xyz(grid["vlon"], grid["vlat"])

    def owner_xyz(self, p):
        _, cand = self.tree.query(p, k=self.k)
        cand = np.atleast_2d(cand)
        owner = np.full(len(p), -1, dtype=np.int64)
        voc = self.g["voc"]
        for j in range(cand.shape[1]):
            todo = owner < 0
            if not todo.any():
                break
            c = cand[todo, j]
            a, b, cv = self.vv[voc[0, c]], self.vv[voc[1, c]], self.vv[voc[2, c]]
            q = p[todo]
            s1 = np.einsum("ij,ij->i", np.cross(a, b), q)
            s2 = np.einsum("ij,ij->i", np.cross(b, cv), q)
            s3 = np.einsum("ij,ij->i", np.cross(cv, a), q)
            ok = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
            idx = np.where(todo)[0]
            owner[idx[ok]] = c[ok]
        return owner

    def nearest_xyz(self, p):
        return self.tree.query(p, k=1)[1].astype(np.int64)


def lattice(n):
    """Barycentric weights of the regular lattice with n points per edge."""
    m = n - 1
    return np.array([(i / m, j / m, (m - i - j) / m) for i in range(n) for j in range(n - i)])


def read_province(nc_path, csv_path, lon_deg, lat_deg):
    with nc.Dataset(nc_path) as d:
        plat = np.asarray(d.variables["lat"][:], dtype=np.float64)
        plon = np.asarray(d.variables["lon"][:], dtype=np.float64)
        pid = np.asarray(d.variables["province_id"][:].filled(0), dtype=np.int64)
    # the coordinates are the cells' lower-left corners (70.0 .. 149.9 for 800
    # cells of 0.1 deg, as p2_ablation.py reads the same file), so floor
    dlat = (plat[-1] - plat[0]) / (plat.size - 1)
    dlon = (plon[-1] - plon[0]) / (plon.size - 1)
    j = np.floor((lat_deg - plat[0]) / dlat).astype(np.int64)
    i = np.floor((lon_deg - plon[0]) / dlon).astype(np.int64)
    ok = (j >= 0) & (j < plat.size) & (i >= 0) & (i < plon.size)
    out = np.zeros(lon_deg.size, dtype=np.int64)
    out[ok] = pid[j[ok], i[ok]]
    names = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            keys = list(row)
            names[int(row[keys[0]])] = row[keys[1]]
    return out, names


def majority(owner, key, weight, n_coarse, fallback_weight):
    """Per coarse cell, the key value carrying the largest summed weight
    (fallback_weight where the weight sums to zero); -1 for empty cells."""
    keys = np.unique(key)
    best = np.full(n_coarse, -1, dtype=np.int64)
    bestw = np.full(n_coarse, -np.inf)
    bestf = np.full(n_coarse, -np.inf)
    for k in keys:
        sel = key == k
        w = np.bincount(owner[sel], weights=weight[sel], minlength=n_coarse)
        fw = np.bincount(owner[sel], weights=fallback_weight[sel], minlength=n_coarse)
        better = (w > bestw) | ((w == bestw) & (fw > bestf))
        best[better] = k
        bestw[better] = w[better]
        bestf[better] = fw[better]
    has = np.bincount(owner, minlength=n_coarse) > 0
    # cells with zero mass: decide by the fallback weight alone
    zero = has & (bestw <= 0)
    if zero.any():
        bf = np.full(n_coarse, -np.inf)
        for k in keys:
            sel = key == k
            fw = np.bincount(owner[sel], weights=fallback_weight[sel], minlength=n_coarse)
            better = zero & (fw > bf)
            best[better] = k
            bf[better] = fw[better]
    best[~has] = -1
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fine-grid", required=True)
    ap.add_argument("--coarse-grid", required=True)
    ap.add_argument("--emissions", required=True)
    ap.add_argument("--province-nc", required=True)
    ap.add_argument("--province-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--lattice-n", type=int, default=7, help="lattice points per triangle edge")
    ap.add_argument("--chunk", type=int, default=40000)
    args = ap.parse_args()

    F, C = load(args.fine_grid), load(args.coarse_grid)
    nf, ncs = len(F["clon"]), len(C["clon"])
    cont = Container(C)
    pf = xyz(F["clon"], F["clat"])
    owner = cont.owner_xyz(pf)
    orphan = owner < 0
    if orphan.any():
        owner[orphan] = cont.nearest_xyz(pf[orphan])
    print(f"fine {nf:,} cells, coarse {ncs:,}; {int(orphan.sum())} fine centres in no coarse cell "
          f"(assigned to the nearest coarse centre)", flush=True)
    A5, A50 = F["cell_area"], C["cell_area"]

    # ---- read the 5 km file ---------------------------------------------------
    src = nc.Dataset(args.emissions)
    if getattr(src, "uuidOfHGrid", None) != F["uuid"]:
        raise SystemExit(f"FATAL: emission file uuid {getattr(src, 'uuidOfHGrid', None)} is not the fine grid's {F['uuid']}")
    if len(src.dimensions["cell"]) != nf:
        raise SystemExit("FATAL: emission file cell count differs from the fine grid")
    fluxvars = [v for v, x in src.variables.items() if x.dimensions == ("cell",) and v != "country_ids"]
    cids5 = np.asarray(src.variables["country_ids"][:]).astype(np.int64)
    flux5, nan5 = {}, {}
    for v in fluxvars:
        a = src.variables[v][:]
        a = np.asarray(a.filled(np.nan) if np.ma.isMaskedArray(a) else a, dtype=np.float64)
        nan5[v] = int((~np.isfinite(a)).sum())
        flux5[v] = a
    fam_of = {v: next((f for f, t in FAMILIES.items() if t(v)), "OTHER") for v in fluxvars}
    print(f"{len(fluxvars)} flux variables; families "
          f"{ {f: sum(1 for v in fluxvars if fam_of[v] == f) for f in list(FAMILIES) + ['OTHER']} }", flush=True)

    # ---- aggregate ------------------------------------------------------------
    flux50 = {}
    for v in fluxvars:
        m = np.where(np.isfinite(flux5[v]), flux5[v], 0.0) * A5
        flux50[v] = np.bincount(owner, weights=m, minlength=ncs) / A50
    mass5_cell = sum(np.where(np.isfinite(flux5[v]), flux5[v], 0.0) * A5 for v in fluxvars)   # kg s-1
    cid50 = majority(owner, cids5, mass5_cell, ncs, A5)
    empty50 = cid50 < 0
    cid50[empty50] = 0

    # ---- write ----------------------------------------------------------------
    with nc.Dataset(args.out, "w", format="NETCDF4") as dst:
        dst.createDimension("cell", ncs)
        for v in fluxvars:
            x = src.variables[v]
            y = dst.createVariable(v, "f4", ("cell",), fill_value=np.float32(np.nan))
            y.setncatts({a: x.getncattr(a) for a in x.ncattrs() if a != "_FillValue"})
            y[:] = flux50[v].astype(np.float32)
        x = src.variables["country_ids"]
        y = dst.createVariable("country_ids", x.dtype, ("cell",))
        y.setncatts({a: x.getncattr(a) for a in x.ncattrs() if a != "_FillValue"})
        y[:] = cid50.astype(x.dtype)
        y.assignment = "emission-mass majority over every flux variable of the 5 km cells (A8.0)"
        dst.setncatts({a: src.getncattr(a) for a in src.ncattrs()})
        dst.target_grid = args.coarse_grid
        dst.uuidOfHGrid = C["uuid"]
        dst.number_of_cells = np.int64(ncs)
        dst.upscaled_from = args.emissions
        dst.upscaled_from_uuid = F["uuid"]
        dst.upscaling_rule = ("Amendment 8 A8.0: each 5 km cell assigned whole to the r03b05 cell containing its "
                              "centre (exact spherical point-in-triangle); F50 = sum F5*A5 / A50")
        dst.upscaling_generator = "icon-sens/voc/src/upscale_oem_to_grid.py"
        dst.upscaling_created = datetime.now().isoformat(timespec="seconds")
    src.close()

    # ---- gates on the written file ------------------------------------------------
    rep = {"what": __doc__.split("\n")[0], "written": datetime.now().isoformat(timespec="seconds"),
           "inputs": {"fine_grid": args.fine_grid, "coarse_grid": args.coarse_grid, "emissions": args.emissions,
                      "province_nc": args.province_nc}, "output": args.out,
           "cells": {"fine": nf, "coarse": ncs, "fine_centres_in_no_coarse_cell": int(orphan.sum()),
                     "coarse_cells_with_no_fine_cell": int(empty50.sum())}}
    ok_all = True
    with nc.Dataset(args.out) as d:
        rb = {v: np.asarray(d.variables[v][:].filled(np.nan), dtype=np.float64) for v in fluxvars}
        cid_rb = np.asarray(d.variables["country_ids"][:]).astype(np.int64)
        uuid_out = getattr(d, "uuidOfHGrid", None)
        n_out = len(d.dimensions["cell"])
    mass, worst = {}, 0.0
    for v in fluxvars:
        m5 = float(np.nansum(flux5[v] * A5))
        m50 = float(np.nansum(rb[v] * A50))
        rel = abs(m50 / m5 - 1.0) if m5 > 0 else (0.0 if m50 == 0 else float("inf"))
        worst = max(worst, rel)
        mass[v] = {"mass5_kg_s": m5, "mass50_kg_s": m50, "rel_diff": rel if np.isfinite(rel) else None,
                   "ok": bool(rel <= MASS_TOL)}
    g_mass = all(r["ok"] for r in mass.values())
    rep["gate_mass"] = {"tol": MASS_TOL, "worst_rel_diff": worst, "ok": bool(g_mass), "per_variable": mass}
    orphan_mass = float(mass5_cell[orphan].sum())
    rep["gate_mass"]["mass_of_fine_cells_in_no_coarse_cell_kg_s"] = orphan_mass
    rep["gate_mass"]["fraction_of_total"] = orphan_mass / float(mass5_cell.sum())

    neg = {v: {"min5": float(np.nanmin(flux5[v])), "min50": float(np.nanmin(rb[v])),
               "nan5": nan5[v], "nan50": int((~np.isfinite(rb[v])).sum())} for v in fluxvars}
    g_neg = all(r["min50"] >= 0 and r["nan50"] == 0 and r["nan5"] == 0 for r in neg.values())
    rep["gate_no_negatives"] = {"ok": bool(g_neg), "per_variable": neg}

    changed = cids5 != cid_rb[owner]
    ctab = {}
    for f in FAMILIES:
        vs = [v for v in fluxvars if fam_of[v] == f]
        if not vs:
            continue
        mf = sum(np.where(np.isfinite(flux5[v]), flux5[v], 0.0) * A5 for v in vs)
        ctab[f] = {"profile_changing_mass_kg_s": float(mf[changed].sum()),
                   "fraction": float(mf[changed].sum() / mf.sum()) if mf.sum() > 0 else None}
    codes5, n5 = np.unique(cids5, return_counts=True)
    codes50, n50 = np.unique(cid_rb, return_counts=True)
    rep["gate_country_ids"] = {
        "rule": "emission-mass majority over every flux variable; 5 km area majority where the mass is zero; "
                "0 where the 50 km cell holds no 5 km cell",
        "coarse_cells_with_a_changed_fine_cell": int(np.unique(owner[changed]).size),
        "fine_cells_changed": int(changed.sum()),
        "per_family": ctab,
        "codes_5km": {int(c): int(n) for c, n in zip(codes5, n5)},
        "codes_50km": {int(c): int(n) for c, n in zip(codes50, n50)},
        "codes_only_on_50km": sorted(int(c) for c in set(codes50) - set(codes5)),
        "ok": bool(set(codes50) <= set(codes5) | {0})}

    dh = {v: mass.get(v) for v in ("NOX_DH_TRNOX", "CO_DH_TRCO")}
    g_dh = all(x is not None and x["ok"] and x["mass5_kg_s"] > 0 for x in dh.values())
    rep["gate_dh"] = {"ok": bool(g_dh), "variables": dh}
    g_uuid = uuid_out == C["uuid"] and n_out == ncs
    rep["gate_uuid"] = {"ok": bool(g_uuid), "uuid": uuid_out, "expected": C["uuid"], "cells": n_out}

    # provinces
    lon5, lat5 = np.rad2deg(F["clon"]), np.rad2deg(F["clat"])
    prov5, pname = read_province(args.province_nc, args.province_csv, lon5, lat5)
    prov50 = majority(owner, prov5, mass5_cell, ncs, A5)
    cross = prov5 != prov50[owner]
    ptab, pfail = {}, []
    for f in ("TRNOX", "TRCO", "TRC2H6", "TRC3H8", "TRCH3COCH3"):
        vs = [v for v in fluxvars if fam_of[v] == f]
        m5c = sum(np.where(np.isfinite(flux5[v]), flux5[v], 0.0) * A5 for v in vs)
        m50c = np.bincount(owner, weights=m5c, minlength=ncs)
        rows = {}
        for p in sorted(set(np.unique(prov5)) - {0}):
            P5 = float(m5c[prov5 == p].sum())
            P50 = float(m50c[prov50 == p].sum())
            gross_out = float(m5c[(prov5 == p) & cross].sum())
            gross_in = float(m5c[(prov50[owner] == p) & cross].sum())
            dev = (P50 / P5 - 1.0) if P5 > 0 else None
            ok = dev is not None and abs(dev) <= PROV_TOL
            rows[pname.get(int(p), str(p))] = {"id": int(p), "mass5": P5, "mass50": P50, "rel_dev": dev,
                                               "border_out": gross_out, "border_in": gross_in, "ok": bool(ok)}
            if P5 > 0 and not ok:
                pfail.append((f, pname.get(int(p), str(p)), dev))
        ptab[f] = rows
    rep["gate_provinces"] = {
        "tol": PROV_TOL, "assignment": "province of a 5 km cell by its centre on the 0.1 deg mask; of a 50 km cell "
                                       "by emission-mass majority of its 5 km cells",
        "n_outside_tol": len(pfail), "n_rows": sum(len(r) for r in ptab.values()),
        "outside_tol": [{"family": f, "province": p, "rel_dev": d} for f, p, d in pfail],
        "note": "total mass is exact, so each province's deviation equals its net border crossing; the method is "
                "not altered to pass this gate (design A.4)",
        "ok": not pfail, "per_family": ptab}

    # placement error by lattice sampling
    W = lattice(args.lattice_n)
    vv = xyz(F["vlon"], F["vlat"])
    frac_out = np.zeros(nf)
    for s in range(0, nf, args.chunk):
        e = min(s + args.chunk, nf)
        a, b, c = vv[F["voc"][0, s:e]], vv[F["voc"][1, s:e]], vv[F["voc"][2, s:e]]
        pts = (W[:, 0, None, None] * a[None] + W[:, 1, None, None] * b[None] + W[:, 2, None, None] * c[None])
        pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
        o = cont.owner_xyz(pts.reshape(-1, 3)).reshape(len(W), e - s)
        frac_out[s:e] = (o != owner[None, s:e]).mean(axis=0)
        if (s // args.chunk) % 5 == 0:
            print(f"  placement lattice: {e:,} of {nf:,} fine cells", flush=True)
    place = {}
    for f in list(FAMILIES):
        vs = [v for v in fluxvars if fam_of[v] == f]
        if not vs:
            continue
        mf = sum(np.where(np.isfinite(flux5[v]), flux5[v], 0.0) * A5 for v in vs)
        place[f] = {"displaced_kg_s": float((mf * frac_out).sum()),
                    "fraction": float((mf * frac_out).sum() / mf.sum()) if mf.sum() > 0 else None}
    place["total"] = {"displaced_kg_s": float((mass5_cell * frac_out).sum()),
                      "fraction": float((mass5_cell * frac_out).sum() / mass5_cell.sum())}
    rep["placement_error"] = {"lattice_points_per_triangle": int(len(W)), "points_per_edge": args.lattice_n,
                              "fine_cells_touching_a_coarse_edge": int((frac_out > 0).sum()),
                              "per_family": place}

    # CINEI-smooth diagnostic: block area over coarse area
    blockA = np.bincount(owner, weights=A5, minlength=ncs)
    has = ~empty50
    r = blockA[has] / A50[has]
    w = np.bincount(owner, weights=mass5_cell, minlength=ncs)[has]
    rep["smooth_mapping_diagnostic"] = {
        "block_area_over_coarse_area": {"min": float(r.min()), "p05": float(np.percentile(r, 5)),
                                        "median": float(np.median(r)), "p95": float(np.percentile(r, 95)),
                                        "max": float(r.max()),
                                        "emission_weighted_mean": float((r * w).sum() / w.sum())},
        "note": "F5smooth = F50(assign(c)) gives block mass F50 x sum(A5) = original block mass x this ratio; it "
                "conserves block mass only where the ratio is 1. Not written; decision required before CINEI-smooth."}
    gates = {"mass": g_mass, "no_negatives": g_neg, "country_ids": rep["gate_country_ids"]["ok"], "dh": g_dh,
             "uuid": g_uuid}
    ok_all = all(gates.values())
    rep["verdict"] = {"hard_gates": gates, "hard_ok": bool(ok_all),
                      "provinces_ok": bool(rep["gate_provinces"]["ok"]),
                      "reported_not_gated": ["country profile-changing mass", "placement error",
                                             "province border-crossing mass", "smooth mapping diagnostic"]}
    with open(args.json, "w") as fh:
        json.dump(rep, fh, indent=1, allow_nan=False)
    json.load(open(args.json))
    print(f"mass worst {worst:.2e} ({'PASS' if g_mass else 'FAIL'}); negatives {'PASS' if g_neg else 'FAIL'}; "
          f"country {'PASS' if gates['country_ids'] else 'FAIL'}; DH {'PASS' if g_dh else 'FAIL'}; "
          f"uuid {'PASS' if g_uuid else 'FAIL'}; provinces {len(pfail)} rows outside {PROV_TOL:.1%}; "
          f"placement {place['total']['fraction']:.3f} of the mass", flush=True)
    for f, p in ctab.items():
        print(f"  country: {f} profile-changing fraction {p['fraction']}")
    for f, p in place.items():
        print(f"  placement: {f} {p['fraction']}")
    print("wrote", args.out, "and", args.json)
    return 0 if ok_all else 3


if __name__ == "__main__":
    sys.exit(main())
