#!/usr/bin/env python
"""
VOC line, P3 prerequisite: MEIC subsector -> speciation profile map
====================================================================
Mass enters the speciation through the MEIC subsector to profile assignment,
not through the profile table itself: every column of VOC_fractions.csv is a
normalised profile summing to 100 percent, so counting columns says nothing
about how much emission is affected. This script builds the assignment
explicitly and weights it by real mass.

    voc/outputs/meic_subsector_profile_map.csv

One row per MEIC subsector in the 2021 provincial sheet, carrying the profile
column range it maps to, whether those columns are assigned, and the
subsector's 2021 national NMVOC mass and share.

THE AUTHORITATIVE ASSIGNMENT is `SECTOR_SAMPLE_RANGE` in the shipped CINEI
package, ${HOME}/cinei_package/cinei/voc_speciation.py, which is the
code that actually speciates CINEI output, and it agrees with
SPECIATE/MO_sourceprofile/read_sourceprofiles.ipynb cell 7:

    transportation, aviation, shipping  (0, 22)    columns 0-21
    energy                              (23, 24)   column  23
    agriculture, waste                  (25, 28)   columns 25-27
    residential, industry               (29, 85)   columns 29-84

so columns 22, 24 and 28 are claimed by nothing. NOTE: this DISAGREES with
speciate.ipynb cell 7, which splits residential 29-54 from industry 56-84 and
therefore also leaves column 55 unassigned. voc/src/make_species_mapping.py
currently follows the speciate.ipynb split. The two cannot both be right and
the profile IDs that would settle it (MO_profiles1.csv) are not on Levante.
This script uses the packaged ranges because they are the shipped code path;
the discrepancy is recorded in the gate as an open item.

MEIC subsectors reach those sector names through the 22-to-5 mapping in the
"Definition of Sectors" sheet, then MEIC Power -> package energy. A subsector
whose sector has no range is reported with status "none" and is NOT given an
invented assignment.

Usage:
  python voc/src/make_subsector_profile_map.py
Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")
import csv
import os

import numpy as np
import pandas as pd

XLSX = CINEI_EMISSION_DATA + "/meic/v2_csv/2021.xlsx"
OUT_CSV = "voc/outputs/meic_subsector_profile_map.csv"
N_PROFILES = 85

# Verbatim from cinei/voc_speciation.py SECTOR_SAMPLE_RANGE (half-open).
SECTOR_SAMPLE_RANGE = {
    "transportation": (0, 22),
    "aviation": (0, 22),
    "shipping": (0, 22),
    "energy": (23, 24),
    "agriculture": (25, 28),
    "waste": (25, 28),
    "residential": (29, 85),
    "industry": (29, 85),
}

# MEIC 22 subsectors -> MEIC 5 sectors ("Definition of Sectors", Table 1)
SUB2SEC = {
    "电力": "power",
    "供热": "industry", "工业锅炉": "industry", "水泥": "industry",
    "焦化": "industry", "钢铁": "industry", "石化化工": "industry",
    "油气储运": "industry", "工业涂装": "industry", "印刷印染": "industry",
    "建筑涂料": "industry", "其他工业行业": "industry",
    "民用燃煤": "residential", "民用生物质燃烧": "residential",
    "民用化学品使用": "residential", "其他民用源": "residential",
    "汽油车": "transportation", "柴油车": "transportation",
    "摩托车": "transportation", "非道路移动源": "transportation",
    "化肥施用": "agriculture", "畜牧养殖": "agriculture",
}
SUB_EN = {
    "电力": "Power", "供热": "Heating", "工业锅炉": "Industrial boiler",
    "水泥": "Cement", "焦化": "Coking", "钢铁": "Iron and steel",
    "石化化工": "Petrochemical", "油气储运": "Oil and gas",
    "工业涂装": "Industry paint use", "印刷印染": "Printing",
    "建筑涂料": "Architecture paint use", "其他工业行业": "Other industries",
    "民用燃煤": "Residential coal combustion",
    "民用生物质燃烧": "Residential biofuel combustion",
    "民用化学品使用": "Domestic solvent use", "其他民用源": "Other residential",
    "汽油车": "Gasoline vehicle", "柴油车": "Diesel vehicle",
    "摩托车": "Motorcycle", "非道路移动源": "Off-road mobile source",
    "化肥施用": "Fertilizer", "畜牧养殖": "Livestock",
}
# MEIC 5-sector name -> the package's sector key
MEIC2PKG = {"power": "energy", "industry": "industry",
            "residential": "residential", "transportation": "transportation",
            "agriculture": "agriculture"}
TOTAL_ROW = "全部部门"


def assigned_columns():
    cols = set()
    for a, b in SECTOR_SAMPLE_RANGE.values():
        cols |= set(range(a, b))
    return cols


def subsector_mass_2021():
    """National NMVOC by subsector, tonnes, summed over the 2021 provinces."""
    raw = pd.read_excel(XLSX, sheet_name="VOC", header=None)
    hdr = raw.iloc[0].tolist()
    body = raw.iloc[1:].copy()
    body.columns = hdr
    body = body[body["month"].astype(str).str.strip() == "Annual total"]
    provinces = list(hdr[3:])
    body = body.set_index("sector")[provinces].apply(pd.to_numeric,
                                                     errors="coerce")
    body.index = [str(s).strip() for s in body.index]
    body = body.drop(index=[s for s in body.index if s == TOTAL_ROW])
    return body.sum(axis=1)


def build():
    mass = subsector_mass_2021()
    total = float(mass.sum())
    assigned = assigned_columns()
    unassigned = sorted(set(range(N_PROFILES)) - assigned)

    rows, no_assignment = [], []
    for sub, t in mass.items():
        meic_sec = SUB2SEC.get(sub)
        pkg = MEIC2PKG.get(meic_sec)
        rng = SECTOR_SAMPLE_RANGE.get(pkg) if pkg else None
        if rng is None:
            no_assignment.append(sub)
            cols_txt, ncols, status = "", 0, "none"
        else:
            a, b = rng
            cols_txt = f"{a}-{b - 1}"
            ncols = b - a
            # every column inside the range is assigned by definition; the
            # status records whether the subsector's profiles are the
            # unassigned ones, which is what the gate weights by mass
            status = "assigned"
        rows.append({
            "meic_subsector": sub,
            "meic_subsector_en": SUB_EN.get(sub, ""),
            "meic_sector": meic_sec or "",
            "package_sector": pkg or "",
            "profile_columns": cols_txt,
            "n_profile_columns": ncols,
            "column_status": status,
            "mass_2021_Mt": round(float(t) / 1e6, 6),
            "share_2021_pct": round(100.0 * float(t) / total, 4),
        })
    rows.sort(key=lambda r: -r["share_2021_pct"])

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    mass_unassigned = sum(r["share_2021_pct"] for r in rows
                          if r["column_status"] == "unassigned")
    mass_none = sum(r["share_2021_pct"] for r in rows
                    if r["column_status"] == "none")
    summary = {
        "source_assignment": "cinei/voc_speciation.py SECTOR_SAMPLE_RANGE",
        "profile_columns_total": N_PROFILES,
        "unassigned_columns": unassigned,
        "mass_year": 2021,
        "national_total_Mt": round(total / 1e6, 4),
        "share_mass_mapping_to_unassigned_profile_pct": round(mass_unassigned, 4),
        "share_mass_with_no_profile_assignment_pct": round(mass_none, 4),
        "subsectors_with_no_assignment": no_assignment,
        "n_subsectors": len(rows),
    }
    return rows, summary


def main():
    rows, summary = build()
    w = max(len(r["meic_subsector_en"]) for r in rows)
    print(f"{'subsector':{w}s} {'sector':14s} {'cols':>7s} {'status':10s} "
          f"{'Mt':>8s} {'share%':>7s}")
    for r in rows:
        print(f"{r['meic_subsector_en']:{w}s} {r['package_sector']:14s} "
              f"{r['profile_columns']:>7s} {r['column_status']:10s} "
              f"{r['mass_2021_Mt']:8.4f} {r['share_2021_pct']:7.2f}")
    print(f"\n2021 national NMVOC: {summary['national_total_Mt']} Mt "
          f"over {summary['n_subsectors']} subsectors")
    print(f"unassigned profile columns: {summary['unassigned_columns']}")
    print(f"share of mass mapping to an unassigned profile: "
          f"{summary['share_mass_mapping_to_unassigned_profile_pct']:.4f} %")
    print(f"share of mass with no profile assignment at all: "
          f"{summary['share_mass_with_no_profile_assignment_pct']:.4f} %  "
          f"{summary['subsectors_with_no_assignment']}")
    print(f"-> {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
