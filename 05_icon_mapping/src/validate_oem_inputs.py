#!/usr/bin/env python
"""Layer 2 gate: validate the OEM input set before ICON ever sees it.

Every check here corresponds to something ICON does at runtime, verified against
icon-2025.10-public source (externals/art/emissions/mo_art_oem_init.f90 and
mo_art_oem_emission.f90). Checks marked HARD abort with exit code 1.

The country-axis check is the one that matters most. At emission time ICON does:

    tp_country_idx(jc,jb) = 0
    DO ll = 1, tp_ncountry
      IF (country_ids(jc,jb) == tp_countryid(ll)) tp_country_idx(jc,jb) = ll
    END DO
    ...
    tsf_now = tp_hourofday(hod, cat, tp_country_idx(jc,jb)) * ...

There is NO guard on tp_country_idx == 0. A country_ids value present in the
emission file but absent from the profile country axis leaves the index at 0,
which is then used directly as a Fortran array index (lower bound 1). In an
optimized build with no bounds checking that reads adjacent memory and returns
it as a scaling factor: silently wrong emissions, no error, no warning.
So: every country_ids value in the emission file MUST appear in the profile
country axis. This is a hard gate.

Note that the search above is run for EVERY cell, with no special case for
country_ids == 0. On a global grid 0 (ocean/unassigned) is the single most
common value, so it is checked here like any other code, not skipped.

Usage:
  python scripts/validate_oem_inputs.py \
      --emissions /path/to/gridded_emissions.nc \
      --profiles  /path/to/oem/ \
      [--categories NOX_A_CINEI,NOX_B_CINEI,...]
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import xarray as xr

TEMPORAL = {"hourofday.nc": "hourofday",
            "dayofweek.nc": "dayofweek",
            "monthofyear.nc": "monthofyear"}
VERTICAL = "vertical_profiles.nc"

failures: list[str] = []
warnings: list[str] = []


def hard(ok: bool, msg: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    if not ok:
        failures.append(msg)


def soft(ok: bool, msg: str) -> None:
    print(f"  [{'ok  ' if ok else 'WARN'}] {msg}")
    if not ok:
        warnings.append(msg)


def check_emissions(path: Path, categories: list[str] | None):
    print(f"\nEmission file: {path}")
    if not path.is_file():
        hard(False, f"file exists: {path}")
        return None, None
    ds = xr.open_dataset(path)

    hard("cell" in ds.dims, f"has 'cell' dimension (ICON reads dim 'cell')")
    ncells = ds.sizes.get("cell", 0)
    print(f"         cells: {ncells:,}")

    # country_ids is read by name and is REQUIRED
    hard("country_ids" in ds.variables,
         "has 'country_ids' variable (read by name, mo_art_oem_init ~line 798)")

    cats = categories or [v for v in ds.data_vars if v.startswith("NOX_")]
    print(f"    categories: {len(cats)} ({', '.join(cats[:4])}{' ...' if len(cats) > 4 else ''})")
    for c in cats:
        hard(c in ds.variables, f"category variable present: {c}")

    for c in (c for c in cats if c in ds.variables):
        u = ds[c].attrs.get("units", "")
        soft(u.replace(" ", "").replace("-", "") in ("kgm2s1", "kg/m2/s"),
             f"{c} units = '{u}' (OEM assumes kg m-2 s-1)")
        break  # units are uniform by construction; check one representative

    # OEM applies time variation via the profiles: the gridded file must be
    # time-invariant. A time axis here means the emissions were built wrong.
    soft("time" not in ds.dims,
         "no 'time' dimension (annual mean; time comes from the profiles)")

    cids = None
    if "country_ids" in ds.variables:
        # Do NOT drop 0 here. ICON runs the same unguarded linear search for
        # every cell, including cells whose country_ids is 0, so 0 must resolve
        # on the profile axis like any other code. Excluding it would let the
        # most common value on a global grid (ocean) skip the gate entirely.
        cids = np.unique(ds["country_ids"].values)
        n_zero = int((ds["country_ids"].values == 0).sum())
        print(f"  country_ids: {len(cids)} distinct values "
              f"(including 0; {n_zero:,} cells carry it)")
    return ds, cids


def check_profiles(pdir: Path):
    country_axes = {}
    for fname, tdim in TEMPORAL.items():
        p = pdir / fname
        print(f"\nProfile: {p.name}")
        if not p.is_file():
            hard(False, f"file exists: {p}")
            continue
        ds = xr.open_dataset(p)

        hard("country" in ds.dims, "has 'country' dimension")
        hard("country" in ds.variables,
             "has 'country' coordinate variable (read into tp_countryid)")

        # THE TRANSPOSE CHECK: CDL order must be (time, country)
        for name, da in ds.data_vars.items():
            if set(da.dims) >= {"country"} and len(da.dims) == 2:
                order_ok = da.dims[0] != "country"
                other = [d for d in da.dims if d != "country"][0]
                hard(order_ok,
                     f"{name} dim order is {da.dims}; OEM requires "
                     f"({other}, country) with the time axis FIRST")
                break

        if "country" in ds.variables:
            country_axes[fname] = np.unique(ds["country"].values)
        ds.close()

    p = pdir / VERTICAL
    print(f"\nProfile: {p.name}")
    if not p.is_file():
        hard(False, f"file exists: {p}")
    else:
        ds = xr.open_dataset(p)
        hard("level" in ds.dims, "has 'level' dimension (ICON reads dim 'level')")
        # art_oem_read_vertical_profile_from_file reads these two BY NAME:
        #   nf90_inq_varid(ncid, "layer_bot", varid)
        #   nf90_inq_varid(ncid, "layer_top", varid)
        # The cinei_v2.1 file has neither (it carries level_height_m), and their
        # absence aborts art_oem_init with a bare "NetCDF: Variable not found"
        # that names no variable. scripts/make_oem_profiles.py derives them.
        for v in ("layer_bot", "layer_top"):
            hard(v in ds.variables,
                 f"has '{v}' variable (OEM reads it by name; ICON aborts without it)")
        if {"layer_bot", "layer_top"} <= set(ds.variables):
            bot = np.asarray(ds["layer_bot"].values)
            top = np.asarray(ds["layer_top"].values)
            hard(bool(np.all(top > bot)),
                 "layer_top > layer_bot for every emission layer")
        ds.close()

    return country_axes


def check_country_axis(cids, country_axes):
    """HARD GATE: emission country_ids must all resolve on the profile axis."""
    print("\n" + "=" * 70)
    print("HARD GATE: country_ids resolution")
    print("=" * 70)
    if cids is None or not country_axes:
        hard(False, "cannot check country axis (missing inputs above)")
        return

    for fname, axis in country_axes.items():
        missing = np.setdiff1d(cids, axis)
        ok = missing.size == 0
        hard(ok, f"{fname}: all {len(cids)} emission country_ids resolve "
                 f"on the profile country axis ({len(axis)} entries)")
        if not ok:
            print(f"         {missing.size} UNRESOLVED country_ids: "
                  f"{sorted(missing.tolist())[:15]}"
                  f"{' ...' if missing.size > 15 else ''}")
            print("         -> ICON would index tp_* with 0 for these cells and")
            print("            read out of bounds. Emissions would be silently wrong.")


def check_xml_names(xml: Path, emis: Path, pdir: Path) -> None:
    """HARD GATE: every name the tracer XML asks for must exist in the NetCDF.

    OEM resolves oem_cat / oem_vp / oem_tp with nf90_inq_varid. A name that is
    not there yields an identically zero tracer: the run completes, the log is
    clean, and the science is silently absent. This is the single most likely
    way for Layer 3 to "pass" while emitting nothing, so it is checked against
    the XML itself rather than against an assumed naming convention.
    """
    print("\n" + "=" * 70)
    print(f"HARD GATE: XML name resolution ({xml.name})")
    print("=" * 70)
    if not xml.is_file():
        hard(False, f"XML exists: {xml}")
        return

    root = ET.parse(xml).getroot()
    vars_in = {}
    for label, p in [("emissions", emis),
                     ("vertical_profiles.nc", pdir / VERTICAL)] + \
                    [(f, pdir / f) for f in TEMPORAL]:
        vars_in[label] = set(xr.open_dataset(p).variables) if p.is_file() else set()

    for tr in root.findall("chemtracer"):
        tid = tr.get("id")
        if (tr.findtext("oem_type") or "").strip() != "emis":
            continue
        def names(tag):
            t = tr.findtext(tag) or ""
            return [n.strip() for n in t.split(",") if n.strip()]

        cats, vps, tps = names("oem_cat"), names("oem_vp"), names("oem_tp")
        hard(len(cats) == len(vps) == len(tps),
             f"{tid}: oem_cat/oem_vp/oem_tp have equal length "
             f"({len(cats)}/{len(vps)}/{len(tps)}); OEM pairs them by position")

        missing = [n for n in cats if n not in vars_in["emissions"]]
        hard(not missing, f"{tid}: all {len(cats)} oem_cat names exist in the "
                          f"emission file" + (f" (MISSING: {missing})" if missing else ""))

        missing = [n for n in vps if n not in vars_in["vertical_profiles.nc"]]
        hard(not missing, f"{tid}: all {len(vps)} oem_vp names exist in "
                          f"vertical_profiles.nc" + (f" (MISSING: {missing})" if missing else ""))

        for f in TEMPORAL:
            missing = [n for n in tps if n not in vars_in[f]]
            hard(not missing, f"{tid}: all {len(tps)} oem_tp names exist in {f}"
                              + (f" (MISSING: {missing})" if missing else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emissions", type=Path, required=True)
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--categories", type=str, default=None)
    ap.add_argument("--xml", type=Path, default=None,
                    help="tracer XML; checks that every oem_cat/oem_vp/oem_tp resolves")
    args = ap.parse_args()

    cats = args.categories.split(",") if args.categories else None

    print("=" * 70)
    print("Layer 2: OEM input validation")
    print("=" * 70)

    ds, cids = check_emissions(args.emissions, cats)
    country_axes = check_profiles(args.profiles)
    check_country_axis(cids, country_axes)
    if args.xml:
        check_xml_names(args.xml, args.emissions, args.profiles)

    print("\n" + "=" * 70)
    if failures:
        print(f"LAYER 2 GATE: FAIL ({len(failures)} hard failures)")
        for f in failures:
            print(f"  - {f}")
        print("\nDo not proceed to Layer 3.")
        sys.exit(1)
    print("LAYER 2 GATE: PASS")
    if warnings:
        print(f"({len(warnings)} warnings, not blocking)")
        for w in warnings:
            print(f"  - {w}")
    sys.exit(0)


if __name__ == "__main__":
    main()
