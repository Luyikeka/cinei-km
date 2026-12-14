#!/usr/bin/env python
"""
CNEMC stations -> model cells: the sampling definition of the W1 NO2 validation
==============================================================================
For every station with coordinates, the model cell CONTAINING it (exact
spherical point-in-triangle, define_analysis_region.containing_cell), its
vertex neighbourhood (the cell plus every cell sharing a vertex with it: 13
cells on a regular part of the grid, about three cell widths across, the
triangular-grid analogue of a 3x3 box) as the representativeness check, the
analysis-region flag of the cell and of the whole neighbourhood, and the
extpar URBAN fraction of the cell.

Grid, region mask, extpar and label are arguments, so the same mapping is
built for the 50 km grid and later windows unchanged. The grid, the extpar
and the region record must carry the same uuidOfHGrid (the cell count alone
is not a check: zonda and china_lam_v2 share it).

    python -P voc/src/cnemc_station_cells.py \
      --stations ${CINEI_WORK}/obs/cnemc/processed/cnemc_2021-01.nc \
      --grid <zonda grid> --extpar <zonda extpar> \
      --region-mask <analysis_region_zonda.npy> --region-json voc/gates/analysis_region.json \
      --label zonda --out <station_cells_zonda.nc> --json <summary.json>

No model output is read here.
"""
import argparse
import json
import os
import sys

import netCDF4 as nc
import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from define_analysis_region import containing_cell, load, xyz              # noqa: E402

EARTH_KM = 6371.229


def uuid_of(path):
    with nc.Dataset(path) as d:
        return getattr(d, "uuidOfHGrid", None)


def vertex_ring(owner, voc, cov):
    """Per owner cell, the sorted set of cells sharing a vertex with it
    (itself included), padded with -1 to the widest set."""
    sets = []
    for c in owner:
        if c < 0:
            sets.append([])
            continue
        cells = cov[:, voc[:, c]].ravel()
        sets.append(sorted(set(int(x) for x in cells if x >= 0)))
    width = max((len(s) for s in sets), default=0)
    out = np.full((len(owner), width), -1, np.int64)
    for i, s in enumerate(sets):
        out[i, :len(s)] = s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--stations", required=True, help="a cnemc_stations.py output file")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--extpar", required=True)
    ap.add_argument("--region-mask", default=None, help="boolean .npy over the grid's cells")
    ap.add_argument("--region-json", required=True,
                    help="the record that built the mask; its fine.uuid (or coarse.uuid with "
                         "--region-relax-rows) must match the grid")
    ap.add_argument("--region-relax-rows", type=int, default=None,
                    help="for the 50 km grid: the region is its own cells outside this many "
                         "relaxation rows (refin_c_ctrl 0 or above ROWS), the A8.1 definition; "
                         "replaces --region-mask")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)

    g = load(a.grid)
    rj = json.load(open(a.region_json))
    reg_uuid = rj["coarse" if a.region_relax_rows is not None else "fine"]["uuid"]
    ext_uuid = uuid_of(a.extpar)
    if not (g["uuid"] == ext_uuid == reg_uuid):
        raise SystemExit(f"FAIL: uuid mismatch grid {g['uuid']} extpar {ext_uuid} region {reg_uuid}")
    if a.region_relax_rows is not None:
        if a.region_relax_rows != rj["relax_rows"]:
            raise SystemExit(f"FAIL: --region-relax-rows {a.region_relax_rows} vs record {rj['relax_rows']}")
        region = (g["refin"] == 0) | (g["refin"] > a.region_relax_rows)
    elif a.region_mask:
        region = np.load(a.region_mask)
    else:
        raise SystemExit("FAIL: give --region-mask or --region-relax-rows")
    if region.shape != g["clon"].shape:
        raise SystemExit(f"FAIL: region mask {region.shape} vs grid {g['clon'].shape}")
    with nc.Dataset(a.grid) as d:
        cov = np.asarray(d.variables["cells_of_vertex"][:], dtype=np.int64) - 1
    with nc.Dataset(a.extpar) as d:
        urban = np.asarray(d.variables["URBAN"][:].filled(np.nan), dtype=np.float64)

    st = xr.open_dataset(a.stations)
    codes = st["station"].values
    lon, lat = st["lon"].values, st["lat"].values
    has = np.isfinite(lon) & np.isfinite(lat)
    owner = np.full(codes.size, -1, np.int64)
    owner[has] = containing_cell((np.deg2rad(lon[has]), np.deg2rad(lat[has])), g)
    inside = owner >= 0
    oc = np.clip(owner, 0, None)

    ring = vertex_ring(owner, g["voc"], cov)
    ring_n = (ring >= 0).sum(axis=1)
    ring_in_region = np.array([bool(r[r >= 0].size) and bool(region[r[r >= 0]].all())
                               for r in ring])
    cell_in_region = inside & region[oc]
    dist = np.full(codes.size, np.nan)
    p = xyz(np.deg2rad(lon[inside]), np.deg2rad(lat[inside]))
    q = xyz(g["clon"][oc[inside]], g["clat"][oc[inside]])
    dist[inside] = EARTH_KM * np.arccos(np.clip(np.einsum("ij,ij->i", p, q), -1, 1))
    urb = np.where(inside, urban[oc], np.nan)

    out = xr.Dataset(coords={"station": codes})
    out["cell"] = ("station", owner, {"long_name": "0-based index of the containing cell, -1 outside the grid or no coordinates"})
    out["ring"] = (("station", "nring"), ring, {"long_name": "the cell plus every cell sharing a vertex with it, 0-based, -1 padded"})
    out["ring_n"] = ("station", ring_n)
    out["in_region"] = ("station", cell_in_region.astype(np.int8), {"long_name": "containing cell in the analysis region"})
    out["ring_in_region"] = ("station", ring_in_region.astype(np.int8), {"long_name": "every neighbourhood cell in the analysis region"})
    out["dist_km"] = ("station", dist, {"long_name": "station to containing-cell centre, great circle"})
    out["urban_frac"] = ("station", urb, {"long_name": "extpar URBAN of the containing cell"})
    for v in ("lon", "lat", "city", "province", "control", "stopped", "in_list"):
        out[v] = st[v]
    out.attrs.update({"grid_label": a.label, "uuidOfHGrid": g["uuid"], "grid": a.grid,
                      "extpar": a.extpar,
                      "region_mask": a.region_mask or f"refin_c_ctrl 0 or > {a.region_relax_rows}",
                      "history": "voc/src/cnemc_station_cells.py " + " ".join(sys.argv[1:])})
    out.to_netcdf(a.out)

    def n(x):
        return int(np.count_nonzero(x))
    complete = {k: st[k].values.astype(bool) for k in st.data_vars if k.startswith("complete_")}
    summary = {
        "label": a.label, "uuidOfHGrid": g["uuid"], "stations": int(codes.size),
        "with_coordinates": n(has), "inside_grid": n(inside),
        "cell_in_region": n(cell_in_region), "ring_in_region": n(ring_in_region),
        "ring_size_counts": {str(k): n(ring_n[inside] == k) for k in np.unique(ring_n[inside])},
        "dist_km_median_max": [float(np.nanmedian(dist)), float(np.nanmax(dist))],
        "stations_per_cell_in_region": {
            "cells": int(np.unique(owner[cell_in_region]).size),
            "max": int(np.bincount(owner[cell_in_region]).max()) if cell_in_region.any() else 0},
        "urban_frac_in_region_quartiles": [float(x) for x in
                                           np.nanpercentile(urb[cell_in_region], [25, 50, 75])],
        "control_Y_in_region": n(cell_in_region & (st["control"].values == "Y")),
        "control_Y_not_stopped_in_region": n(cell_in_region & (st["control"].values == "Y")
                                             & (st["stopped"].values == 0)),
        "complete_and_in_region": {k: n(v & cell_in_region) for k, v in complete.items()},
        "complete_and_ring_in_region": {k: n(v & ring_in_region) for k, v in complete.items()},
        "provinces_in_region": {str(k): int(v) for k, v in
                                zip(*np.unique(st["province"].values[cell_in_region], return_counts=True))},
    }
    with open(a.json, "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, allow_nan=False)
    json.load(open(a.json))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
