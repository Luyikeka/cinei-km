#!/usr/bin/env python
"""Regenerate the four OEM profile files in the layout ICON actually expects.

Why this script exists
----------------------
The profile files in cinei_v2.1/outputs/static/ are TRANSPOSED relative to what
OEM reads. ICON reads the temporal profiles with

    nf90_get_var(..., count=(/tp_ncountry, tp_param/), map=(/tp_param, 1/))
    (externals/art/emissions/mo_art_oem_init.f90, ~line 1233)

which in CDL terms requires

    VAR(<time_dim>, country)          <-- time dimension FIRST

The cinei_v2.1 files are VAR(country, <time_dim>). ICON aborts on an index
bound error. The emiproc_test/R02B05 files have the correct order and are the
layout reference.

This script reads the cinei_v2.1 profiles, transposes them, and writes files in
OEM layout. Values are preserved exactly; only the axis order changes.

The vertical profile is 1D per category (level) and needs no transpose, but it
is NOT copied through unchanged: OEM reads two variables from it by name,

    ierror = nf90_inq_varid(ncid, "layer_bot", varid)
    ierror = nf90_inq_varid(ncid, "layer_top", varid)
    (externals/art/emissions/mo_art_oem_init.f90,
     art_oem_read_vertical_profile_from_file)

and the cinei_v2.1 file has neither. It carries the layer tops as
level_height_m instead. Without layer_bot/layer_top ICON aborts in art_oem_init
with "NetCDF: Variable not found", so this script derives them:

    layer_top = level_height_m            = 20, 92, 184, 324, 522, 781, 1106 m
    layer_bot = layer_top shifted, base 0 =  0, 20,  92, 184, 324, 522,  781 m

which is the standard 7-layer distribution of Jahn et al. 2020 (GMD 13:2379),
the OEM reference paper that the cinei profiles were built from.

Usage:  python scripts/make_oem_profiles.py [--out DIR]
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
from pathlib import Path

import numpy as np
import xarray as xr

SRC = Path(CINEI_WORK + "/cinei_v2.1/outputs/static")
DEFAULT_OUT = Path(CINEI_WORK + "/icon-sens/inputs/oem")

# source file -> (time dimension name in the source, OEM output filename)
TEMPORAL = {
    "hour_of_day_cinei.nc": ("hour", "hourofday.nc"),
    "day_of_week_cinei.nc": ("day", "dayofweek.nc"),
    "month_of_year_cinei.nc": ("month", "monthofyear.nc"),
}
VERTICAL = ("vertical_profile_cinei.nc", "vertical_profiles.nc")


def transpose_profile(src_path: Path, time_dim: str, out_path: Path) -> None:
    ds = xr.open_dataset(src_path)

    if "country" not in ds.dims:
        raise SystemExit(f"FATAL: {src_path.name} has no 'country' dimension")
    if time_dim not in ds.dims:
        raise SystemExit(f"FATAL: {src_path.name} has no '{time_dim}' dimension")

    out = xr.Dataset()
    n_moved = 0
    for name, da in ds.data_vars.items():
        if set(da.dims) == {"country", time_dim}:
            # force CDL order (time, country); xarray writes dims in this order
            out[name] = da.transpose(time_dim, "country")
            n_moved += 1
        else:
            out[name] = da

    # the country coordinate variable is REQUIRED: OEM reads it into
    # tp_countryid and linear-searches it for every cell's country_ids.
    if "country" not in ds.variables:
        raise SystemExit(
            f"FATAL: {src_path.name} has no 'country' coordinate variable. "
            "OEM reads it by name (mo_art_oem_init.f90 ~line 1277)."
        )
    out["country"] = ds["country"].astype(np.int32)

    out.attrs = dict(ds.attrs)
    out.attrs["layout"] = f"OEM order: VAR({time_dim}, country)"
    out.attrs["regenerated_by"] = "icon-sens/scripts/make_oem_profiles.py"
    out.attrs["source_file"] = str(src_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(out_path)
    ds.close()
    print(f"  {src_path.name} -> {out_path.name}: transposed {n_moved} vars "
          f"to ({time_dim}, country)")


def write_vertical(src_path: Path, out_path: Path) -> None:
    """Copy the vertical profile and add the layer_bot/layer_top OEM reads by name."""
    ds = xr.open_dataset(src_path)

    if "level_height_m" not in ds.variables:
        raise SystemExit(
            f"FATAL: {src_path.name} has no 'level_height_m'; cannot derive "
            "layer_top/layer_bot, which OEM reads by name."
        )
    top = np.asarray(ds["level_height_m"].values, dtype=np.float32)
    bot = np.concatenate(([0.0], top[:-1])).astype(np.float32)
    if not np.all(np.diff(top) > 0):
        raise SystemExit(f"FATAL: level_height_m in {src_path.name} is not increasing")

    out = xr.Dataset({n: da for n, da in ds.data_vars.items()})
    out["layer_bot"] = (("level",), bot,
                        {"units": "m", "long_name": "bottom of emission layer"})
    out["layer_top"] = (("level",), top,
                        {"units": "m", "long_name": "top of emission layer"})
    out["level"] = ds["level"]

    out.attrs = dict(ds.attrs)
    out.attrs["regenerated_by"] = "icon-sens/scripts/make_oem_profiles.py"
    out.attrs["source_file"] = str(src_path)
    out.attrs["layer_bounds"] = (
        "layer_top = level_height_m; layer_bot = layer_top shifted with base 0. "
        "OEM reads both by name (mo_art_oem_init.f90)."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(out_path)
    ds.close()
    print(f"  {src_path.name} -> {out_path.name}: added layer_bot/layer_top "
          f"({bot[0]:.0f}-{top[-1]:.0f} m, {len(top)} layers)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Source: {SRC}")
    print(f"Output: {args.out}\n")

    for src_name, (time_dim, out_name) in TEMPORAL.items():
        transpose_profile(SRC / src_name, time_dim, args.out / out_name)

    src_vp, out_vp = VERTICAL
    write_vertical(SRC / src_vp, args.out / out_vp)

    print("\nDone. Validate before use:")
    print("  python scripts/validate_oem_inputs.py --profiles", args.out)


if __name__ == "__main__":
    main()
