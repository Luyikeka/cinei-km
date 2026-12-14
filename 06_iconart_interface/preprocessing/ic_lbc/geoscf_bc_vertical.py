#!/usr/bin/env python
"""
VOC line, ICON interface: vertical step of the GEOS-CF boundary writer
=======================================================================
Second stage after voc/src/geoscf_to_icon_bc.py (horizontal remap onto the
LAM boundary strip, one file per GEOS-CF hour on native levels). For every
forcing timestep (3-hourly stamps of era5_china/latbc/forcing_ML_*_lbc.nc)
this stage:

  1. takes the GEOS-CF hourly files bracketing the stamp (records are
     hourly averages stamped HH:30, so the two neighbours of HH:00 are the
     HH-1 and HH files) and averages them; a single neighbour if only one
     exists (first stamp of the window);
  2. builds the ERA5 137-level pressures on the strip: p_mid = hyam + hybm
     * ps, p_ifc = hyai + hybi * ps, with ps = exp(LNPS) of the forcing
     file for that stamp. If no forcing file exists for the stamp (July
     2021: only 2021-01-18..26 forcing files exist on Levante), ps is the
     remapped GEOS-CF surface pressure and the A/B coefficients come from
     a reference forcing file; the choice is recorded per file in the
     attribute `surface_pressure_source` and in the gate;
  3. interpolates each species linearly in ln(p) from the GEOS-CF mid-level
     pressures (36 native levels plus the synthetic 1 Pa top that repeats
     the level-37 value, so the extension above the GEOS-CF top is constant)
     onto the ERA5 mid-level pressures; below the GEOS-CF surface layer the
     level-72 value is held. Both recorded in `vertical_interpolation`;
  4. writes one file per stamp with the forcing files' dimension, coordinate
     and attribute conventions (cell, nv, time, lev, nhym, nhyi; clon/clat
     with bounds, hyam/hybm/hyai/hybi and lev copied from the forcing file;
     time in hours since the stamp's day; CDI_grid_type unstructured;
     uuidOfHGrid), ready for `ncks -A <file> forcing_ML_<stamp>_lbc.nc`.

Gate, per species and stamp: domain-integrated column mass BELOW THE
GEOS-CF TOP INTERFACE before and after the vertical interpolation within
1 percent. Before: sum over native layers of vmr * delp * (1 - q) / g. After:
the same over ERA5 layers with interfaces clipped at the GEOS-CF top
interface, dry mass from the forcing file's QV when present, else from the
interpolated GEOS-CF q. Areas from the gencon weights (dst_grid_area). The
mass added by the constant extension above the top is reported, not gated.

Usage:
  python voc/src/geoscf_bc_vertical.py --start 2021-07-14 --end 2021-07-22
  (reads <out_dir>/geoscf_ML_*_lbc.nc from the horizontal stage, writes
   <out_dir>/era5lev/geoscf_ML_<stamp>_lbc_L137.nc)

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geoscf_to_icon_bc import G0, OUT_ROOT, GATE_DIR, SPECIES, TOL_GATE     # noqa: E402

FORCING_DIR = CINEI_WORK + "/era5_china/latbc"
FORCING_PATTERN = "forcing_ML_{stamp}_lbc.nc"
DTIME_H = 3
# The tracer-named variables are mass mixing ratio in kg/kg, and no `_mmr`
# duplicates exist: ICON's latbc path reads the tracer-named variable straight
# into a kg/kg array and a second variable sharing the prefix gets summed in.
# See the units note in geoscf_to_icon_bc.py.
INTERP_VARS = list(SPECIES) + ["oh_mmr", "OH_vmr", "q"]
GATE_VARS = list(SPECIES) + ["oh_mmr"]


def interp_logp(p_src, v_src, p_dst):
    """Linear in ln p along axis 0. p_src (ks, N) ascending in p, p_dst (kd, N).
    Clamps to the end values outside the source range."""
    x, xd = np.log(p_src), np.log(p_dst)
    ks = x.shape[0]
    idx = (x[:, None, :] <= xd[None, :, :]).sum(axis=0)          # (kd, N): number of src levels at or above
    i1 = np.clip(idx, 1, ks - 1)
    i0 = i1 - 1
    cols = np.arange(x.shape[1])[None, :]
    x0, x1 = x[i0, cols], x[i1, cols]
    w = np.clip((xd - x0) / (x1 - x0), 0.0, 1.0)
    return v_src[i0, cols] * (1 - w) + v_src[i1, cols] * w


def hourly_pair(out_dir, stamp):
    names = [os.path.join(out_dir, f"geoscf_ML_{t:%Y%m%dT%H}0000Z_lbc.nc")
             for t in (stamp - pd.Timedelta(hours=1), stamp)]
    have = [n for n in names if os.path.exists(n)]
    if not have:
        return None, []
    dss = [xr.open_dataset(n, decode_times=False) for n in have]
    mean = xr.concat(dss, dim="time", data_vars="all").mean("time", keep_attrs=True)
    for d in dss:
        d.close()
    return mean, [os.path.basename(n) for n in have]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out-dir", default=None, help="horizontal-stage directory")
    ap.add_argument("--forcing-dir", default=FORCING_DIR)
    ap.add_argument("--forcing-ref", default=None, help="forcing file supplying A/B and layout when no stamp file exists")
    ap.add_argument("--gate-dir", default=GATE_DIR)
    ap.add_argument("--label", default=None,
                    help="grid label for the GATE FILENAME. Defaults to the output "
                         "directory's basename, so two grids sharing a date window "
                         "cannot overwrite each other's gate.")
    ap.add_argument("--with-o3", action="store_true",
                    help="also carry TRO3. Must match the --with-o3 used for the "
                         "horizontal stage. OFF BY DEFAULT so the 5 km configuration "
                         "is unchanged.")
    args = ap.parse_args()
    # INTERP_VARS and GATE_VARS are built from SPECIES at import, before any flag
    # is parsed, so they have to be rebuilt here rather than mutated in place.
    global INTERP_VARS, GATE_VARS
    if args.with_o3:
        SPECIES["TRO3"] = "o3"
        INTERP_VARS = list(SPECIES) + ["oh_mmr", "OH_vmr", "q"]
        GATE_VARS = list(SPECIES) + ["oh_mmr"]
        print("  --with-o3: TRO3 added; interpolating " + ", ".join(INTERP_VARS), flush=True)
    t0 = time.time()
    days = pd.date_range(args.start, args.end, freq="D")
    tag = f"{days[0]:%Y%m%d}_{days[-1]:%Y%m%d}"
    out_dir = args.out_dir or os.path.join(OUT_ROOT, tag)
    vdir = os.path.join(out_dir, "era5lev")
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(args.gate_dir, exist_ok=True)
    ref = args.forcing_ref or sorted(glob.glob(os.path.join(args.forcing_dir, "forcing_ML_*_lbc.nc")))[0]
    fref = xr.open_dataset(ref, decode_times=False)
    hyam, hybm = fref["hyam"].values.astype(np.float64), fref["hybm"].values.astype(np.float64)
    hyai, hybi = fref["hyai"].values.astype(np.float64), fref["hybi"].values.astype(np.float64)
    nlev = hyam.size
    wfiles = glob.glob(os.path.join(out_dir, "weights_gencon_*.nc"))
    assert len(wfiles) == 1, wfiles
    area = xr.open_dataset(wfiles[0])["dst_grid_area"].values.astype(np.float64)
    assert area.size == fref.sizes["cell"], (area.size, fref.sizes["cell"])
    print(f"reference forcing {os.path.basename(ref)}: {nlev} levels, {fref.sizes['cell']} cells; out {vdir}", flush=True)

    stamps = pd.date_range(days[0], days[-1] + pd.Timedelta(days=1), freq=f"{DTIME_H}h")
    gate = {"window": tag, "reference_forcing": ref, "forcing_dir": args.forcing_dir, "tolerance": TOL_GATE,
            "stamps": {}, "pass": True, "n_files": 0,
            "interpolation": "linear in ln p onto ERA5 hybrid mid-level pressures; constant above the GEOS-CF "
                             "top (synthetic 1 Pa level repeats level 37); level-72 value held below the "
                             "GEOS-CF surface layer",
            "gate_definition": "domain-integrated column mass below the GEOS-CF top interface, native vs "
                               "interpolated, per species; extension mass above the top reported only"}
    for stamp in stamps:
        src, used = hourly_pair(out_dir, stamp)
        if src is None:
            print(f"  {stamp:%Y-%m-%dT%H}: no hourly file, skipped", flush=True)
            continue
        cdim = [d for d in src["TRC2H6"].dims if d != "lev"][0]
        N = src.sizes[cdim]
        fpath = os.path.join(args.forcing_dir, FORCING_PATTERN.format(stamp=f"{stamp:%Y%m%dT%H%M%S}Z"))
        if os.path.exists(fpath):
            ff = xr.open_dataset(fpath, decode_times=False)
            ps = np.exp(ff["LNPS"].values.astype(np.float64)).reshape(N)
            q_era = ff["QV"].values.astype(np.float64).reshape(nlev, N)
            ps_src, q_src = "forcing file LNPS", "forcing file QV"
            ff.close()
        else:
            ps = src["ps"].values.astype(np.float64).reshape(N)
            q_era = None
            ps_src, q_src = "GEOS-CF ps remapped (no forcing file for this stamp)", "interpolated GEOS-CF q"
        p_mid = hyam[:, None] + hybm[:, None] * ps[None, :]
        p_ifc = hyai[:, None] + hybi[:, None] * ps[None, :]
        # source columns, top-down = ascending pressure (synthetic 1 Pa level first)
        p_src = src["pres"].values.astype(np.float64)
        assert np.all(np.diff(p_src, axis=0) > 0), "source pressure not ascending top-down"
        out_v = {v: interp_logp(p_src, src[v].values.astype(np.float64), p_mid) for v in INTERP_VARS}
        if q_era is None:
            q_era = out_v["q"]
        # gate
        delp_nat = src["delp"].values.astype(np.float64)[1:]            # native 36 levels
        q_nat = src["q"].values.astype(np.float64)[1:]
        p_top37 = p_src[1] - 0.5 * delp_nat[0]                          # top interface of level 37
        dp_clip = np.clip(p_ifc[1:], p_top37[None, :], None) - np.clip(p_ifc[:-1], p_top37[None, :], None)
        dp_ext = np.clip(p_ifc[1:], None, p_top37[None, :]) - np.clip(p_ifc[:-1], None, p_top37[None, :])
        hg = {}
        for v in GATE_VARS:
            before = ((src[v].values.astype(np.float64)[1:] * delp_nat * (1 - q_nat)).sum(0) / G0 * area).sum()
            after = ((out_v[v] * dp_clip * (1 - q_era)).sum(0) / G0 * area).sum()
            ext = ((out_v[v] * dp_ext * (1 - q_era)).sum(0) / G0 * area).sum()
            rel = after / before - 1 if before != 0 else float("inf")   # before == 0: zero-filled source slab
            hg[v] = {"before": before, "after": after, "rel": rel, "extension_above_top_fraction": ext / before,
                     "pass": bool(abs(rel) <= TOL_GATE)}
            gate["pass"] &= hg[v]["pass"]
        # output in the forcing layout
        out = xr.Dataset()
        for c in ("clon", "clat", "clon_bnds", "clat_bnds", "hyai", "hybi", "hyam", "hybm", "lev"):
            out[c] = fref[c].variable.copy()
        out = out.set_coords(["clon", "clat", "lev"])
        out = out.assign_coords(time=("time", [float(stamp.hour)]))
        out["time"].attrs = {"standard_name": "time", "units": f"hours since {stamp:%Y-%m-%d} 00:00:00",
                             "calendar": "proleptic_gregorian", "axis": "T"}
        for v in INTERP_VARS:
            if v == "q":
                continue
            out[v] = (("time", "lev", "cell"), out_v[v][None].astype(np.float32))
            out[v].attrs = dict(src[v].attrs)
            out[v].attrs["CDI_grid_type"] = "unstructured"
        for v in SPECIES:
            out[v].attrs["standard_name"] = f"mass_fraction_of_{SPECIES[v]}_in_air"
        out.attrs = {"CDI": fref.attrs.get("CDI", ""), "Conventions": fref.attrs.get("Conventions", "CF-1.6"),
                     "uuidOfHGrid": fref.attrs.get("uuidOfHGrid", ""),
                     "title": f"GEOS-CF tracer boundary fields on ERA5 L{nlev} for {stamp:%Y-%m-%dT%H:%M}Z",
                     "source_hours": ", ".join(used), "surface_pressure_source": ps_src, "dry_mass_q_source": q_src,
                     "vertical_interpolation": gate["interpolation"],
                     "vertical_gate": json.dumps({k: round(v["rel"], 6) for k, v in hg.items()}),
                     "usage": "ncks -A <this file> forcing_ML_<stamp>_lbc.nc; tracers need <latbc>file</latbc> in tracers.xml"}
        fname = f"geoscf_ML_{stamp:%Y%m%dT%H%M%S}Z_lbc_L{nlev}.nc"
        out.to_netcdf(os.path.join(vdir, fname), format="NETCDF4_CLASSIC",
                      encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars if v not in
                                ("clon", "clat", "clon_bnds", "clat_bnds", "hyai", "hybi", "hyam", "hybm")})
        gate["stamps"][f"{stamp:%Y-%m-%dT%H:%M}"] = {"source_hours": used, "surface_pressure_source": ps_src, **hg}
        gate["n_files"] += 1
        worst = max(abs(v["rel"]) for v in hg.values())
        print(f"  {fname}: hours {len(used)}, ps {ps_src.split(' (')[0]}, worst |rel| {worst:.2e}, "
              f"ext above top {100 * max(v['extension_above_top_fraction'] for v in hg.values()):.2f}% "
              f"{'PASS' if all(v['pass'] for v in hg.values()) else 'FAIL'}", flush=True)
        src.close()
    fref.close()
    # Labelled by the output directory, because the date window alone collides
    # across grids: the r03b05 build overwrote the zonda gate on 2026-09-23.
    gp = os.path.join(args.gate_dir,
                      f"icon_bc_vertical_{tag}_{args.label or os.path.basename(out_dir.rstrip('/'))}.json")
    with open(gp, "w") as f:
        json.dump(gate, f, indent=1)
    print(f"{gate['n_files']} files, GATE {'PASS' if gate['pass'] else 'FAIL'} -> {gp}  TOTAL {time.time() - t0:.0f}s")
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
