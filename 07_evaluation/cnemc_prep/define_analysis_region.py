#!/usr/bin/env python
"""Define the analysis region shared by VOC_BC_5KM and VOC_BC_50KM.

Neither run's relaxation zone may enter the comparison. A limited-area ICON
run relaxes towards its boundary data over grf_bdywidth_c Dirichlet rows plus
nudge_zone_width nudging rows, which is refin_c_ctrl 1..12 for both of these
configurations. On the coarse grid those twelve rows are 627 km wide, so the
coarse run, not the fine one, sets the buffer.

The region is therefore the set of zonda cells that are
  (a) outside zonda's own refin_c_ctrl 1..12, and
  (b) contained in an r03b05 cell whose refin_c_ctrl is also outside 1..12.

Containment is the exact spherical point-in-triangle test, so (b) is decided
per zonda cell rather than by a distance proxy. The mask is written out for
reuse, because every later comparison has to use the same one.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import netCDF4 as nc
from scipy.spatial import cKDTree

RELAX_ROWS = 12          # grf_bdywidth_c 4 + nudge_zone_width 8


def load(path):
    d = nc.Dataset(path)
    g = {k: np.asarray(d.variables[k][:], dtype=np.float64)
         for k in ("clon", "clat", "vlon", "vlat", "cell_area")}
    g["voc"] = np.asarray(d.variables["vertex_of_cell"][:], dtype=np.int64) - 1
    g["refin"] = np.asarray(d.variables["refin_c_ctrl"][:], dtype=np.int32)
    g["uuid"] = getattr(d, "uuidOfHGrid", "?")
    d.close()
    return g


def xyz(lon, lat):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def containing_cell(points_ll, grid, k=8):
    """Index of the grid cell containing each point, or -1."""
    p = xyz(*points_ll)
    tree = cKDTree(xyz(grid["clon"], grid["clat"]))
    vv = xyz(grid["vlon"], grid["vlat"])
    _, cand = tree.query(p, k=min(k, len(grid["clon"])))
    cand = np.atleast_2d(cand)
    owner = np.full(len(p), -1, dtype=np.int64)
    for j in range(cand.shape[1]):
        todo = owner < 0
        if not todo.any():
            break
        c = cand[todo, j]
        a, b, cv = vv[grid["voc"][0, c]], vv[grid["voc"][1, c]], vv[grid["voc"][2, c]]
        q = p[todo]
        s1 = np.einsum("ij,ij->i", np.cross(a, b), q)
        s2 = np.einsum("ij,ij->i", np.cross(b, cv), q)
        s3 = np.einsum("ij,ij->i", np.cross(cv, a), q)
        ok = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
        idx = np.where(todo)[0]
        owner[idx[ok]] = c[ok]
    return owner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine", required=True)
    ap.add_argument("--coarse", required=True)
    ap.add_argument("--out-mask", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    F, C = load(args.fine), load(args.coarse)
    dxf = float(np.sqrt(F["cell_area"].mean()) / 1e3)
    dxc = float(np.sqrt(C["cell_area"].mean()) / 1e3)
    print(f"  fine   {len(F['clon']):>9,} cells, dx {dxf:6.2f} km, "
          f"relaxation {RELAX_ROWS} rows = {RELAX_ROWS*dxf:7.1f} km")
    print(f"  coarse {len(C['clon']):>9,} cells, dx {dxc:6.2f} km, "
          f"relaxation {RELAX_ROWS} rows = {RELAX_ROWS*dxc:7.1f} km")

    fine_ok = (F["refin"] == 0) | (F["refin"] > RELAX_ROWS)
    owner = containing_cell((F["clon"], F["clat"]), C)
    inside_coarse = owner >= 0
    coarse_refin = np.where(inside_coarse, C["refin"][np.clip(owner, 0, None)], -1)
    coarse_ok = inside_coarse & ((coarse_refin == 0) | (coarse_refin > RELAX_ROWS))
    mask = fine_ok & coarse_ok

    tot = F["cell_area"].sum()
    out = {
        "relax_rows": RELAX_ROWS,
        "fine": {"cells": len(F["clon"]), "dx_km": dxf, "uuid": F["uuid"],
                 "relax_width_km": RELAX_ROWS * dxf},
        "coarse": {"cells": len(C["clon"]), "dx_km": dxc, "uuid": C["uuid"],
                   "relax_width_km": RELAX_ROWS * dxc},
        "fine_cells_outside_own_relaxation": int(fine_ok.sum()),
        "fine_cells_inside_coarse": int(inside_coarse.sum()),
        "fine_cells_outside_coarse_relaxation": int(coarse_ok.sum()),
        "analysis_cells": int(mask.sum()),
        "analysis_frac_of_fine_cells": float(mask.mean()),
        "analysis_area_1e12_m2": float(F["cell_area"][mask].sum() / 1e12),
        "fine_total_area_1e12_m2": float(tot / 1e12),
        "analysis_frac_of_fine_area": float(F["cell_area"][mask].sum() / tot),
        "lon_range_deg": [float(np.rad2deg(F["clon"][mask]).min()),
                          float(np.rad2deg(F["clon"][mask]).max())],
        "lat_range_deg": [float(np.rad2deg(F["clat"][mask]).min()),
                          float(np.rad2deg(F["clat"][mask]).max())],
    }
    print()
    print(f"  fine cells outside their own relaxation zone : {out['fine_cells_outside_own_relaxation']:>9,}")
    print(f"  fine cells inside the coarse domain          : {out['fine_cells_inside_coarse']:>9,}")
    print(f"  fine cells outside the COARSE relaxation zone: {out['fine_cells_outside_coarse_relaxation']:>9,}")
    print(f"  ANALYSIS REGION                              : {out['analysis_cells']:>9,} cells "
          f"= {100*out['analysis_frac_of_fine_cells']:.2f}% of fine cells")
    print(f"    area {out['analysis_area_1e12_m2']:.4f}e12 m2 of {out['fine_total_area_1e12_m2']:.4f}e12 "
          f"= {100*out['analysis_frac_of_fine_area']:.2f}%")
    print(f"    lon {out['lon_range_deg'][0]:.2f} to {out['lon_range_deg'][1]:.2f} E, "
          f"lat {out['lat_range_deg'][0]:.2f} to {out['lat_range_deg'][1]:.2f} N")

    args.out_mask.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_mask, mask)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(out, indent=2))
    print(f"\n  wrote {args.out_mask} and {args.json}")


if __name__ == "__main__":
    main()
