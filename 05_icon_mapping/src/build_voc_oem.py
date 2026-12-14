#!/usr/bin/env python
"""
VOC line, P3: speciation of the anchored NMVOC product into OEM emission fields
===============================================================================
Takes the P2 product NMVOC_cinei_005deg_2021_v4.nc (seven gridded sectors,
t/yr per 0.05 deg cell, anchored to the 2021 MEIC provincial accounts),
speciates it with VOC_fractions.csv, and writes ONE OEM emission file on
china_lam_v2 carrying all twelve GNFR sectors and the three ART tracers plus
the inventory-only remainder.

Product year 2021 and a single file are user decisions (2026-09-13): the ICON
episode is July 2021, and the tracer XML resolves variable names, so splitting
per species would only multiply gate runs and duplicate country_ids.

THE COLUMN MEAN, NOT THE COLUMN SUM
-----------------------------------
VOC_fractions.csv is 82 species x 85 profile columns, each column a normalised
profile summing to 100 percent. A sector's profile is the MEAN over the columns
its range selects. The shipped package
(${HOME}/cinei_package/cinei/voc_speciation.py, nmvoc_speciation) SUMS
instead: it multiplies the whole sector field by each column's fraction and adds
the results, which multiplies the sector's mass by the number of columns (22x
for transportation, 56x for residential and industry). That loop is not used
here. Gate 2 below is what catches this class of error: it recomputes each
tracer's national total from sector mass times profile share and compares it
against the mass actually in the shipped file.

SECTOR MAP
----------
gridded sector -> GNFR, profile sector (column range from SECTOR_SAMPLE_RANGE)
  POWER          -> A, energy          col 23
  INDUSTRY       -> B, industry        cols 29..84
  RESIDENTIAL    -> C, residential     cols 29..84
  SOLVENT        -> E, industry        cols 29..84
  TRANSPORTATION -> F, transportation  cols 0..21
  SHIPPING       -> G, transportation  cols 0..21  (package: shipping shares the range)
  BIOMASS        -> L, agriculture     cols 25..27 (open burning, harvest peaks)
GNFR D, H, I, J, K carry no MEIC gridded sector and are written as zeros,
because OEM requires all twelve names to resolve.

GATES (voc/gates/voc_oem_<label>_2021.json)
-------------------------------------------
1. SELECTED-COLUMN CLOSURE. Every profile column a sector actually selects must
   sum to 100 +- 0.05. Checked on the selected columns, not on all 85, so a
   wrong or out-of-range selection fails here rather than passing silently.
2. INDEPENDENT TRACER TOTALS. For each tracer, expected national mass is
   recomputed from scratch as sum over sectors of (sector mass inside the LAM
   footprint) x (that species' share in that sector's profile), never touching
   the split fields, and compared against the mass actually in the shipped file
   (flux x cell area x seconds per year). Tolerance 1e-3 relative. The mass
   clipped by the LAM domain is reported separately, not gated.
3. ACCOUNT RECONCILIATION. The four species columns summed over the five
   anchored gridded sectors must reproduce the crosswalked 2021 MEIC provincial
   account totals to 1e-4 relative, the tolerance the v4 product gate uses.
   BIOMASS and SHIPPING are unanchored and excluded, as in the v4 gate.
4. OEM STRUCTURE. All twelve GNFR names present for every species, country_ids
   present and resolving, units string kg m-2 s-1, no NaN, no negatives.
The Layer-2 gate (scripts/validate_oem_inputs.py) is run separately against the
shipped file, the OEM profiles and the tracer XML.

CAVEATS TRAVEL INSIDE THE FILE. Two limitations are written into the gate JSON
and into the NetCDF global attributes, not only into the handoff document,
because the next reader will open the file without reading section 7:
residential and industry share profile columns and therefore have identical
speciation by construction while carrying 84.7 percent of 2021 mass; and the
three in-model tracers cover 7.34 percent of NMVOC mass and 0.77 percent of
MIR-weighted reactivity.

Usage:
  python voc/src/build_voc_oem.py                       # china_lam_v2, label CHINA09V2
  python voc/src/build_voc_oem.py --dry-run             # coarse target, every path entered

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
_HOME = _os.path.expanduser("~")
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geoscf_to_icon_bc import CDO, coverage_from_weights, griddes_for, run    # noqa: E402

PRODUCT = CINEI_WORK + "/voc_data/products/NMVOC_cinei_005deg_{year}_v4.nc"
FRACTIONS = _HOME + "/cinei_package/cinei/data/VOC_fractions.csv"
GRID = CINEI_WORK + "/grids/china_lam_v2/china_lam_DOM01.nc"
NE_SHP = CINEI_WORK + "/cinei_v2.1/static/natural_earth/ne_10m_admin_0_countries.shp"
EMEP_YAML = CINEI_WORK + "/cinei_v2.1/static/emep_country_codes.yaml"
WEIGHT_DIR = "inputs/weights"
OUT_DIR = "inputs/oem"
GATE_DIR = "voc/gates"
ACCOUNT_GATE = "voc/gates/nmvoc_v4_{year}.json"

YEAR = 2021
GNFR = list("ABCDEFGHIJKL")
SEC_PER_YEAR = 365.25 * 86400.0
KG_PER_T = 1000.0

# profile sector -> (first, last+1) column index, verbatim from SECTOR_SAMPLE_RANGE
# in the shipped package (user decision 2026-09-11).
SECTOR_COLS = {
    "transportation": (0, 22),
    "energy": (23, 24),
    "agriculture": (25, 28),
    "residential": (29, 85),
    "industry": (29, 85),
}
# gridded sector -> (GNFR letter, profile sector, anchored?)
SECTOR_MAP = {
    "POWER": ("A", "energy", True),
    "INDUSTRY": ("B", "industry", True),
    "RESIDENTIAL": ("C", "residential", True),
    "SOLVENT": ("E", "industry", True),
    "TRANSPORTATION": ("F", "transportation", True),
    "SHIPPING": ("G", "transportation", False),
    "BIOMASS": ("L", "agriculture", False),
}
# ART tracer -> species name in VOC_fractions.csv, molar mass [g/mol]
TRACERS = {"TRC2H6": ("Ethane", 30.07), "TRC3H8": ("Propane", 44.10),
           "TRCH3COCH3": ("Acetone", 58.08)}
REST = "REST"
COLUMNS = list(TRACERS) + [REST]

TOL_COLUMN = 0.05        # percent, profile column closure
TOL_TRACER = 1e-3        # relative, independent tracer total vs shipped mass
TOL_ACCOUNT = 1e-4       # relative, account reconciliation (v4 gate tolerance)

CAVEAT_PROFILES = (
    "RESIDENTIAL and INDUSTRY (and SOLVENT, which uses the industry profile) are "
    "speciated from the SAME profile columns 29-84 of VOC_fractions.csv, so their "
    "species fractions are IDENTICAL BY CONSTRUCTION. No contrast between "
    "industrial and residential speciation is supportable from this product. Those "
    "sectors carry 84.7 percent of 2021 national NMVOC mass, so this is the "
    "dominant limitation of the speciation step. Blocked on MO_profiles1.csv "
    "(per-subsector profile IDs), which is not on Levante.")
CAVEAT_SLICE = (
    "The three in-model tracers (TRC2H6 ethane, TRC3H8 propane, TRCH3COCH3 acetone) "
    "are the only anthropogenic NMVOC species ART's OH chemistry can carry. They are "
    "7.34 percent of national NMVOC MASS and 0.77 percent of MIR-weighted "
    "REACTIVITY; alkenes plus aromatics, which ART cannot carry, are 48.3 percent of "
    "mass and 78.0 percent of reactivity (voc/outputs/art_slice_headline.json). The "
    "VOC_<GNFR>_REST variables carry the unrepresentable remainder so that the file "
    "closes on total NMVOC mass; they are NOT ART tracers and no oem_cat refers to "
    "them.")
CAVEAT_ACETONE = (
    "Acetone is OH-only in the lifetime tables of this line; ART also removes it by "
    "two photolysis channels, so its modelled lifetime is shorter than tabulated.")


def profile_shares(fractions_path):
    """Per profile sector: species mass shares [percent] as the MEAN over the
    selected columns, plus the per-column closure evidence for gate 1."""
    df = pd.read_csv(fractions_path).set_index("SPECIE NAME")
    # Species names in the table carry trailing blanks ("Acetone "); the mapping
    # table voc/outputs/species_mapping_art.csv stores them stripped.
    df.index = [str(s).strip() for s in df.index]
    shares, evidence = {}, {}
    for sec, (a, b) in SECTOR_COLS.items():
        assert 0 <= a < b <= df.shape[1], f"{sec}: column range {a}:{b} outside 0:{df.shape[1]}"
        sub = df.iloc[:, a:b]
        sums = sub.sum(axis=0).values.astype(float)
        shares[sec] = sub.mean(axis=1)
        evidence[sec] = {
            "columns": [int(a), int(b - 1)], "n_columns": int(sub.shape[1]),
            "column_sum_min": float(sums.min()), "column_sum_max": float(sums.max()),
            "max_abs_deviation_from_100": float(np.abs(sums - 100.0).max()),
            "pass": bool(np.abs(sums - 100.0).max() <= TOL_COLUMN),
        }
    return shares, evidence, df


def build_country_ids(clon_deg, clat_deg):
    """ISO 3166-1 numeric code per target cell by point-in-polygon.

    Same source and result as the NOx builder (Natural Earth 10m admin_0 ->
    EMEP ISO numeric), by a different route: that builder rasterizes with
    rasterio, and in this env rasterio, fiona and pyogrio all fail to import
    behind the libjxl 0.12 break (docs/voc_p1_results.md section 7), which also
    takes out geopandas.read_file. pyshp reads the .shp and .dbf in pure Python
    and shapely does the geometry, so neither GDAL nor a raster backend is
    needed.

    Copying country_ids from the NOx OEM file is NOT an option: that file is on
    the zonda grid, which has the same 1,008,236 cell count as china_lam_v2 but
    a different uuid and different cell positions.
    """
    import shapefile                                   # pyshp, pure Python
    import yaml
    from shapely import STRtree, points as shp_points
    from shapely.geometry import shape as shp_shape

    with open(EMEP_YAML) as f:
        iso3_to_code = {k: int(v) for k, v in yaml.safe_load(f).items()}
    r = shapefile.Reader(NE_SHP)
    flds = [f[0] for f in r.fields[1:]]
    key = "ADM0_A3" if "ADM0_A3" in flds else "ISO_A3"
    icol = flds.index(key)
    geoms, codes = [], []
    for sr in r.iterShapeRecords():
        geoms.append(shp_shape(sr.shape.__geo_interface__))
        codes.append(iso3_to_code.get(str(sr.record[icol]).strip(), 0))
    r.close()
    codes = np.asarray(codes, dtype=np.int32)
    tree = STRtree(geoms)
    pts = shp_points(np.asarray(clon_deg, float), np.asarray(clat_deg, float))
    ipt, igeom = tree.query(pts, predicate="within")
    cids = np.zeros(len(clon_deg), dtype=np.int32)
    cids[ipt] = codes[igeom]                           # later hit wins; polygons do not overlap
    print(f"[country] {len(geoms)} polygons, {len(np.unique(cids))} distinct codes, "
          f"{np.count_nonzero(cids == 0) / cids.size:.1%} ocean/unassigned, "
          f"{np.count_nonzero(cids == 156) / cids.size:.1%} China (156)", flush=True)
    return cids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=YEAR)
    ap.add_argument("--grid", default=GRID)
    ap.add_argument("--label", default="CHINA09V2")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--profile-dir", default=OUT_DIR,
                    help="OEM temporal profiles, read only (hourofday/dayofweek/monthofyear)")
    ap.add_argument("--gate-dir", default=GATE_DIR)
    ap.add_argument("--weight-dir", default=WEIGHT_DIR)
    ap.add_argument("--nthreads", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true",
                    help="coarse 1 deg target grid; every function entered, minutes not hours")
    args = ap.parse_args()
    t0 = time.time()
    label = args.label + ("_DRYRUN" if args.dry_run else "")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.gate_dir, exist_ok=True)
    os.makedirs(args.weight_dir, exist_ok=True)
    tmp = os.path.join(args.out_dir, f"tmp_{label}")
    os.makedirs(tmp, exist_ok=True)

    # ---- 1. profiles and gate 1 -------------------------------------------------
    shares, col_evidence, frac = profile_shares(FRACTIONS)
    gate1_pass = all(v["pass"] for v in col_evidence.values())
    print(f"[gate 1] selected-column closure: {'PASS' if gate1_pass else 'FAIL'}")
    for sec, e in col_evidence.items():
        print(f"    {sec:15s} cols {e['columns'][0]:2d}..{e['columns'][1]:2d} "
              f"n={e['n_columns']:2d} max|sum-100| {e['max_abs_deviation_from_100']:.3f} "
              f"{'ok' if e['pass'] else 'FAIL'}")
    species_share = {}
    for tr, (sp, _) in TRACERS.items():
        assert sp in frac.index, f"{sp} not in {FRACTIONS}"
        species_share[tr] = {sec: float(shares[sec][sp]) for sec in SECTOR_COLS}
    for tr in TRACERS:
        print(f"    share {tr:11s} " + "  ".join(
            f"{sec[:5]} {species_share[tr][sec]:6.3f}%" for sec in SECTOR_COLS))

    # ---- 2. product, split at 0.05 deg ------------------------------------------
    prod = xr.open_dataset(PRODUCT.format(year=args.year))
    area05 = prod["cell_area"].values.astype(np.float64)
    ny, nx = area05.shape
    sector_mass, split05 = {}, {}
    for sec, (g, psec, _) in SECTOR_MAP.items():
        f = prod[f"NMVOC_{sec}"].values.astype(np.float64)          # t/yr per cell
        sector_mass[sec] = float(f.sum())
        used = 0.0
        for tr in TRACERS:
            s = species_share[tr][psec] / 100.0
            split05[(sec, tr)] = f * s
            used += s
        split05[(sec, REST)] = f * (1.0 - used)
        assert split05[(sec, REST)].min() >= 0.0, f"{sec}: negative remainder"
    print(f"[split] national sector mass Mt: " + " ".join(
        f"{s}={sector_mass[s] / 1e6:.4f}" for s in SECTOR_MAP))

    # ---- 3. flux on the source grid, then conservative remap ---------------------
    src_vars = {}
    for (sec, col), fld in split05.items():
        g = SECTOR_MAP[sec][0]
        src_vars[f"VOC_{g}_{col}"] = (("lat", "lon"),
                                      (fld * KG_PER_T / area05 / SEC_PER_YEAR).astype(np.float32))
    src = xr.Dataset(src_vars, coords={"lat": prod["lat"].values, "lon": prod["lon"].values})
    src["lat"].attrs = {"units": "degrees_north"}
    src["lon"].attrs = {"units": "degrees_east"}
    sp = os.path.join(tmp, "src_flux.nc")
    src.to_netcdf(sp)

    if args.dry_run:
        griddes, ncell = "r360x180", 360 * 180
        grid_path = None
    else:
        griddes, _ = griddes_for(args.grid)
        with xr.open_dataset(args.grid) as g:
            ncell = int(g.sizes["cell"])
        grid_path = args.grid
    wpath = os.path.join(args.weight_dir, f"con_voc005_to_{label}.nc")
    if not os.path.exists(wpath):
        print(f"[remap] cdo gencon {ny}x{nx} -> {label} ({ncell} cells)", flush=True)
        run([CDO, "-P", str(args.nthreads), f"gencon,{griddes}", sp, wpath])
    dp = os.path.join(tmp, "dst_flux.nc")
    run([CDO, "-f", "nc4", "-P", str(args.nthreads), f"remap,{griddes},{wpath}", sp, dp])
    dst = xr.open_dataset(dp)
    cdim = [d for d in dst["VOC_A_TRC2H6"].dims if d not in ("lat", "lon")]
    cdim = cdim[0] if cdim else None
    # CDO writes a missing value where no source cell overlaps the target cell.
    # The 0.05 deg product covers 70-150E, 10-60N; a target cell outside that box
    # has no emission, so the honest fill is zero, not a gap. Counted, not silent.
    n_missing = int(sum(int(np.isnan(dst[v].values).sum()) for v in dst.data_vars))
    cells_missing = int(np.isnan(dst["VOC_A_TRC2H6"].values).sum())
    if n_missing:
        print(f"[remap] {cells_missing} target cells outside the source box, filled with zero "
              f"({n_missing} values over all variables)")
        dst = dst.fillna(0.0)

    # target cell areas [m2]
    if grid_path is not None:
        with xr.open_dataset(grid_path) as g:
            area_t = g["cell_area"].values.astype(np.float64)
    else:
        lat_t = dst["lat"].values.astype(np.float64)
        dlat, dlon = np.deg2rad(1.0), np.deg2rad(1.0)
        a = 6371008.8 ** 2 * dlon * (np.sin(np.deg2rad(lat_t + 0.5)) - np.sin(np.deg2rad(lat_t - 0.5)))
        area_t = np.repeat(a[:, None], dst.sizes["lon"], axis=1)
    cov, a_src, a_dst = coverage_from_weights(wpath, ny * nx, area_t.size)

    # ---- 4. gate 2: independent tracer totals -----------------------------------
    # expected = sum over sectors of (sector mass inside the target footprint)
    #            x (species share in that sector's profile). Never touches split05.
    gate2 = {}
    for tr in list(TRACERS) + [REST]:
        exp = 0.0
        for sec, (g, psec, _) in SECTOR_MAP.items():
            f = prod[f"NMVOC_{sec}"].values.astype(np.float64).ravel()
            m_in = float((f * cov).sum())
            s = (species_share[tr][psec] / 100.0 if tr != REST else
                 1.0 - sum(species_share[t][psec] / 100.0 for t in TRACERS))
            exp += m_in * s
        got = 0.0
        for g in GNFR:
            v = f"VOC_{g}_{tr}"
            if v in dst:
                got += float((dst[v].values.astype(np.float64) * area_t).sum())
        got = got * SEC_PER_YEAR / KG_PER_T                     # kg/s -> t/yr
        rel = got / exp - 1.0 if exp > 0 else float("inf")
        gate2[tr] = {"expected_t": exp, "shipped_t": got, "rel": rel,
                     "pass": bool(abs(rel) <= TOL_TRACER)}
        print(f"[gate 2] {tr:11s} expected {exp / 1e6:9.5f} Mt  shipped {got / 1e6:9.5f} Mt  "
              f"rel {rel:+.2e} {'PASS' if gate2[tr]['pass'] else 'FAIL'}")
    total_mass = sum(sector_mass.values())
    in_domain = sum(float((prod[f'NMVOC_{s}'].values.astype(np.float64).ravel() * cov).sum())
                    for s in SECTOR_MAP)
    clipped = 1.0 - in_domain / total_mass
    print(f"[gate 2] mass clipped by the target domain: {100 * clipped:.3f}% "
          f"({(total_mass - in_domain) / 1e6:.4f} Mt of {total_mass / 1e6:.4f} Mt), reported not gated")

    # ---- 5. gate 3: account reconciliation (source grid, anchored sectors) -------
    with open(ACCOUNT_GATE.format(year=args.year)) as f:
        v4 = json.load(f)
    groups = {"POWER": ["POWER"], "INDUSTRY+SOLVENT": ["INDUSTRY", "SOLVENT"],
              "RESIDENTIAL": ["RESIDENTIAL"], "TRANSPORTATION": ["TRANSPORTATION"]}
    gate3 = {}
    for grp, secs in groups.items():
        acct = v4["per_group"][grp]["account_t"]
        got = sum(float(split05[(sec, col)].sum()) for sec in secs for col in COLUMNS)
        rel = got / acct - 1.0
        gate3[grp] = {"account_t": acct, "speciated_t": got, "rel": rel,
                      "pass": bool(abs(rel) <= TOL_ACCOUNT)}
        print(f"[gate 3] {grp:17s} account {acct / 1e6:8.4f} Mt  speciated {got / 1e6:8.4f} Mt  "
              f"rel {rel:+.2e} {'PASS' if gate3[grp]['pass'] else 'FAIL'}")

    # ---- 6. assemble the OEM file ------------------------------------------------
    if grid_path is not None:
        with xr.open_dataset(grid_path) as g:
            clon_t, clat_t = np.rad2deg(g["clon"].values), np.rad2deg(g["clat"].values)
    else:                                   # dry run: centers of the coarse regular target
        LO, LA = np.meshgrid(dst["lon"].values, dst["lat"].values)
        clon_t, clat_t = LO.ravel(), LA.ravel()
    cids = build_country_ids(clon_t, clat_t)
    out_vars, zero_filled = {}, []
    flat = (lambda a: a.ravel()) if cdim is None else (lambda a: a)
    for col in COLUMNS:
        for g in GNFR:
            name = f"VOC_{g}_{col}"
            if name in dst:
                v = flat(dst[name].values.astype(np.float32))
            else:
                v = np.zeros(area_t.size, dtype=np.float32)
                zero_filled.append(name)
            assert np.all(np.isfinite(v)) and v.min() >= 0.0, f"{name}: NaN or negative"
            sec = next((s for s, m in SECTOR_MAP.items() if m[0] == g), None)
            is_tracer = col in TRACERS
            out_vars[name] = (("cell",), v.astype(np.float32), {
                "units": "kg m-2 s-1",
                "long_name": (f"{'ART tracer ' + col if is_tracer else 'inventory-only NMVOC remainder'}"
                              f" emission flux, GNFR sector {g}"),
                "gnfr_sector": g,
                "meic_gridded_sector": sec or "none (zero-filled: no MEIC counterpart)",
                "species_role": "ART tracer" if is_tracer else "NOT an ART tracer",
                "mol_weight_g_per_mol": TRACERS[col][1] if is_tracer else "n/a",
                "profile_sector": SECTOR_MAP[sec][1] if sec else "n/a",
                "profile_columns": (f"{SECTOR_COLS[SECTOR_MAP[sec][1]][0]}-"
                                    f"{SECTOR_COLS[SECTOR_MAP[sec][1]][1] - 1}") if sec else "n/a",
                "species_share_pct_of_sector": (
                    round(species_share[col][SECTOR_MAP[sec][1]], 4) if (sec and is_tracer) else "n/a"),
                "anchored": ("yes, 2021 MEIC provincial accounts" if sec and SECTOR_MAP[sec][2]
                             else ("no, scaled to the MEIC gridded total" if sec else "n/a")),
            })
    ds = xr.Dataset({k: (d, v, a) for k, (d, v, a) in out_vars.items()})
    ds["country_ids"] = (("cell",), cids.astype(np.int32),
                         {"long_name": "ISO 3166-1 numeric country code per cell",
                          "comment": "0 = ocean or unassigned; 156 = China",
                          "source": "Natural Earth 10m admin_0 via geopandas point-in-polygon"})
    ds.attrs = {
        "title": f"OEM gridded speciated NMVOC on ICON {args.label}, {args.year}",
        "summary": ("P2 anchored NMVOC product speciated with VOC_fractions.csv into the three "
                    "ART-representable tracers plus the inventory-only remainder, conservatively "
                    "remapped onto the China LAM."),
        "product_year": args.year,
        "target_grid": str(args.grid),
        "uuidOfHGrid": (xr.open_dataset(args.grid).attrs.get("uuidOfHGrid", "")
                        if grid_path is not None else ""),
        "source_product": PRODUCT.format(year=args.year),
        "speciation_table": FRACTIONS,
        "speciation_method": ("per sector, species share = MEAN over the profile columns that "
                              "sector selects (SECTOR_SAMPLE_RANGE of the shipped CINEI package); "
                              "NOT the package's own column SUM, which inflates mass by the column "
                              "count"),
        "emis_provenance": ("CINEI v4 downscaling of MEIC gridded NMVOC shape, anchored to the 2021 "
                            "MEIC provincial VOC accounts via the sector crosswalk of "
                            "voc/notes/p2_evaluation_protocol.md section 7"),
        "remap_method": "CDO gencon (1st order conservative), 0.05 deg -> ICON",
        "in_model_species": ", ".join(f"{t} ({s}, {m} g/mol)" for t, (s, m) in TRACERS.items()),
        "zero_filled_gnfr": ", ".join(sorted(set(n.split("_")[1] for n in zero_filled))) or "none",
        "CAVEAT_shared_profiles": CAVEAT_PROFILES,
        "CAVEAT_representable_slice": CAVEAT_SLICE,
        "CAVEAT_acetone": CAVEAT_ACETONE,
        "mass_clipped_by_domain_pct": round(100 * clipped, 4),
        "generator": "icon-sens/voc/src/build_voc_oem.py",
        "dry_run": str(bool(args.dry_run)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "Conventions": "CF-1.8",
    }
    out = os.path.join(args.out_dir, f"VOC_cinei_{label}_{args.year}.nc")
    ds.to_netcdf(out, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})

    # ---- 7. gate 4: structure ----------------------------------------------------
    # Where there is emission, the country code must be China. The product is
    # zero outside China by construction (v4 pillar i), so any other code on an
    # emitting cell means the point-in-polygon join is misaligned.
    # How much emission lands on cells whose country code is not China. The source
    # product is zero outside China, so this is border spill: a conservative remap
    # puts mass from a Chinese source cell into a target cell whose CENTRE lies
    # across the border. It matters because OEM applies that country's temporal
    # profile to it. Offshore shipping (GNFR G) legitimately sits on code 0, so it
    # is reported separately and excluded from the tolerance.
    mass_t = np.zeros(area_t.size)
    mass_noG = np.zeros(area_t.size)
    for name, (_, v, _) in out_vars.items():
        m = v.astype(np.float64) * area_t.ravel() * SEC_PER_YEAR / KG_PER_T
        mass_t += m
        if name.split("_")[1] != "G":
            mass_noG += m
    by_code = {}
    for c in np.unique(cids[mass_t > 0]):
        by_code[int(c)] = float(mass_t[cids == c].sum())
    spill = float(mass_noG[cids != 156].sum()) / max(float(mass_noG.sum()), 1e-30)
    # Does the spill matter? Only if OEM's temporal profiles differ by country.
    # They do not: every GNFR profile is identical across all 251 country entries
    # to float32 noise, so the country a cell is assigned cannot change the
    # emission OEM computes. Measured here rather than assumed, so that the day
    # someone ships country-specific profiles this flips and the spill becomes a
    # real failure.
    maxstd = 0.0
    for pf in ("hourofday", "dayofweek", "monthofyear"):
        with xr.open_dataset(os.path.join(args.profile_dir, f"{pf}.nc")) as pd_:
            for v in pd_.data_vars:
                a = pd_[v].values
                if a.ndim == 2:
                    maxstd = max(maxstd, float(np.nanmax(np.nanstd(a, axis=1))))
    invariant = maxstd < 1e-5
    chk = xr.open_dataset(out)
    gate4 = {
        "border_spill_mass_fraction": {
            "pass": bool(invariant or spill <= 1e-2),
            "value": spill, "tolerance_if_profiles_country_specific": 1e-2,
            "profiles_country_invariant": bool(invariant),
            "max_profile_std_across_countries": maxstd,
            "mass_t_by_country_code": dict(sorted(by_code.items(), key=lambda kv: -kv[1])[:12]),
            "shipping_excluded": "GNFR G is offshore by nature and sits on code 0",
            "note": ("Emission on cells whose centre is outside China, from conservative "
                     "remap across the border. It would matter because OEM applies that "
                     "cell's country temporal profile, but every GNFR profile in "
                     "inputs/oem is identical across all 251 countries, so the assignment "
                     "cannot change any emission. Reported as a number; gated only if the "
                     "profiles ever become country-specific.")},
        "all_gnfr_present_every_species": {
            "pass": all(f"VOC_{g}_{c}" in chk for g in GNFR for c in COLUMNS)},
        "country_ids_present": {"pass": "country_ids" in chk,
                                "n_distinct": int(len(np.unique(cids))),
                                "n_zero": int((cids == 0).sum())},
        "units_kg_m2_s1": {"pass": all(chk[f"VOC_{g}_{c}"].attrs.get("units") == "kg m-2 s-1"
                                       for g in GNFR for c in COLUMNS)},
        "finite_non_negative": {"pass": all(
            np.all(np.isfinite(chk[f"VOC_{g}_{c}"].values)) and chk[f"VOC_{g}_{c}"].values.min() >= 0
            for g in GNFR for c in COLUMNS)},
        "n_variables": int(len(chk.data_vars)),
    }
    chk.close()
    ok = (gate1_pass and all(v["pass"] for v in gate2.values())
          and all(v["pass"] for v in gate3.values())
          and all(v.get("pass", True) for v in gate4.values() if isinstance(v, dict)))
    gate = {
        "label": label, "year": args.year, "file": out, "dry_run": bool(args.dry_run),
        "target_grid": args.grid, "n_cells": int(area_t.size), "weights": wpath,
        "pass": bool(ok),
        "gate1_selected_column_closure": {"tolerance_pct": TOL_COLUMN, "pass": bool(gate1_pass),
                                          "by_profile_sector": col_evidence},
        "gate2_independent_tracer_totals": {
            "tolerance_rel": TOL_TRACER,
            "definition": ("expected = sum over gridded sectors of (sector mass inside the target "
                           "footprint, from the gencon coverage) x (species share in that sector's "
                           "profile); shipped = sum over cells and GNFR of flux x cell area x "
                           "seconds per year. The expected side never touches the split fields."),
            "species": gate2,
            "mass_clipped_by_domain_fraction": clipped,
            "mass_clipped_note": "reported, not gated: the LAM domain does not cover all of China",
            "target_cells_outside_source_box": cells_missing,
            "target_cells_outside_source_box_note": (
                "CDO leaves a missing value there; filled with zero, which is the emission "
                "in a cell the 0.05 deg product does not cover")},
        "gate3_account_reconciliation": {"tolerance_rel": TOL_ACCOUNT, "groups": gate3,
                                         "source": ACCOUNT_GATE.format(year=args.year),
                                         "note": "BIOMASS and SHIPPING are unanchored and excluded"},
        "gate4_oem_structure": gate4,
        "sector_map": {s: {"gnfr": m[0], "profile_sector": m[1], "anchored": m[2],
                           "profile_columns": list(SECTOR_COLS[m[1]]),
                           "national_mass_t": sector_mass[s]} for s, m in SECTOR_MAP.items()},
        "species_share_pct_by_profile_sector": species_share,
        "CAVEAT_shared_profiles": CAVEAT_PROFILES,
        "CAVEAT_representable_slice": CAVEAT_SLICE,
        "CAVEAT_acetone": CAVEAT_ACETONE,
        "next": ("run scripts/validate_oem_inputs.py --emissions <file> --profiles inputs/oem "
                 "--xml inputs/xml/tracers_voc_oem.xml"),
    }
    gp = os.path.join(args.gate_dir, f"voc_oem_{label}_{args.year}.json")
    with open(gp, "w") as f:
        json.dump(gate, f, indent=1)
    dst.close()
    prod.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n[out] {out} ({os.path.getsize(out) / 1e6:.1f} MB, {gate4['n_variables']} variables)")
    print(f"GATE {'PASS' if ok else 'FAIL'} -> {gp}   TOTAL {time.time() - t0:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
