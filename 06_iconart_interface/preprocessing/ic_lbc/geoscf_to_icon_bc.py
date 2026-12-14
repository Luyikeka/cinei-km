#!/usr/bin/env python
"""
VOC line, ICON interface: GEOS-CF window -> ICON LAM boundary fields
====================================================================
Remaps one cached GEOS-CF window (voc/src/fetch_geoscf_window.py, one file
per day, 0.25 deg China box, GEOS model levels 37..72) onto an ICON grid
with CDO first-order conservative weights (gencon) and writes one NetCDF per
hour in the layout of the ICON chat's ERA5 LBC files
(${CINEI_WORK}/era5_china/latbc/forcing_ML_*_lbc.nc): dimensions
`cell`, `nv`, `time`, `lev`; coordinates `clon`, `clat` in radian with
`clon_bnds`, `clat_bnds`; `time` in hours since the file's day; global
`uuidOfHGrid` of the target grid. Default target is the LAM's lateral
boundary strip grid, which is the grid those ERA5 files are on
(china_lam_latbc.grid.nc, 76,120 cells); the full DOM01 grid (1,008,236
cells) is accepted through --grid but multiplies file size by 13.

WHAT THE LATBC CHAIN ACTUALLY EXPECTS (read from the source, not assumed):
  ICON reads tracer boundary fields from the SAME forcing file as the
  meteorology, by tracer name, if the tracer's XML carries
  <latbc type="char">file</latbc> (src/io/atmo/mo_async_latbc.f90:929-934,
  test_cdi_varID on the latbc file). All fields of a timestep share ONE
  vertical axis, the ERA5 137 hybrid levels with LNPS and GEOSP, and ICON
  interpolates vertically itself. So the files written here, on GEOS-CF
  native levels, are NOT directly readable by ICON: they are the horizontal
  step, carrying pressure and height per level so the vertical interpolation
  onto the ERA5 axis and the merge into forcing_ML_*_lbc.nc can follow.
  That merge is the ICON chat's step and is not done here.

UNITS, THE ONE THING TO GET RIGHT HERE (corrected 2026-09-23).
The variable named after an ART tracer MUST hold the MASS mixing ratio in
kg/kg. ICON's lateral boundary path looks a tracer up by its own lowercased
name (mo_async_latbc.f90:934) and reads the array straight into the
prognostic tracer field (mo_async_latbc_utils.f90:811). That field is kg/kg
and NOTHING in the latbc path converts units or honours a units attribute.
This is the opposite of the chem-init path, where ART calls
art_convert_tracers_vmr_mmr once at startup
(mo_art_collect_atmo_state.f90:832) and the file must therefore hold vmr.
The two entry points disagree; geoscf_to_icon_ic.py writes vmr on purpose.

No second variable may share a tracer name as a prefix. The first version of
this script wrote both `TRCH4` (vmr) and `TRCH4_mmr` (kg/kg); the run then
came out with a boundary value of correct_mmr + raw_vmr, measured as
output/latbc = 1 + M_air/M per species, 2.8066 against a predicted 2.8061
for CH4. The `_mmr` duplicates are gone and the read-back gate below
enforces both rules.

Fields per hour, on (time, lev, cell):
  TRC2H6, TRC3H8, TRCH3COCH3   PRIMARY: mass mixing ratio, total air
                               [kg kg-1] = vmr * (M_species / M_dry) * (1 - q),
                               named after the ART tracers they feed
  oh_mmr                       PRIMARY (native): mass mixing ratio, total air
  OH_vmr                       SECONDARY: vmr dry = oh_mmr * (M_dry / M_OH) / (1 - q)
  pres [Pa]                    layer mid pressure from ps and delp, integrated
                               upward from the surface
  z_mc [m]                     layer mid height, hypsometric with the layer
                               temperature (dry air; q not used in the
                               virtual temperature, stated in the attrs)
  t, q, delp, ps, z_sfc        carried for the vertical step
Top extension: one synthetic level is PREPENDED at 1 Pa with the level-37
value of every species (constant above the collection top), its height from
an isothermal extension at T(37). Global attribute `top_extension` says so.

Gate (per species, per hour): mass-weighted domain mean before and after the
horizontal remap within 1 percent, where the "before" mean runs over the
source cells weighted by their fractional coverage by the target grid
(from the gencon weights: sum of link weights times target area over source
area) and the mass weight is the dry-air column mass of each layer,
delp * (1 - q). Written to the gate JSON; any failure returns non-zero.

Usage:
  python voc/src/geoscf_to_icon_bc.py --start 2021-07-14 --end 2021-07-22
Tiny check: point --cache-dir at a one-hour cache and --out-dir at scratch.

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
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

CDO = os.environ.get("CDO", "/sw/spack-levante/cdo-2.0.6-jkuh4i/bin/cdo")
CACHE_DIR = CINEI_WORK + "/voc_data/geoscf_3d"
OUT_ROOT = CINEI_WORK + "/voc_data/icon_bc"
GRIDDES_STRIP = CINEI_WORK + "/icon-sens/inputs/weights/griddes_LATBC.txt"
GRID_STRIP_NC = CINEI_WORK + "/era5_china/latbcgrid/china_lam_latbc.grid.nc"
GATE_DIR = "voc/gates"

G0 = 9.80665
R_DRY = 287.058
M_DRY = 28.9647e-3
M = {"TRC2H6": 30.07e-3, "TRC3H8": 44.10e-3, "TRCH3COCH3": 58.08e-3,
     "TRCO": 28.01e-3, "TRCH4": 16.04e-3}
M_OH = 17.01e-3
# output name -> cache name. TRCO and TRCH4 are here for the same reason they
# are in the chem-init file: they are ART's OH sinks, they are not emitted in
# the cross-check run, and with no boundary inflow their interiors drain over
# 72 h, biasing OH high. Requires the cache to hold co and ch4, i.e. the day
# was fetched with --extra-chm co,ch4.
SPECIES = {"TRC2H6": "c2h6", "TRC3H8": "c3h8", "TRCH3COCH3": "acet",
           "TRCO": "co", "TRCH4": "ch4"}
P_TOP_SYNTH = 1.0            # Pa, synthetic top level
TOL_GATE = 0.01


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stdout


def griddes_for(grid):
    """A CDO grid description for the target. A .txt is used as is; a grid
    file gets its CELL grid extracted by gridsize (CDO otherwise picks the
    vertex grid of an ICON LAM file silently; CLAUDE.md trap)."""
    if grid.endswith(".txt"):
        return grid, None
    ncell = int(xr.open_dataset(grid).sizes["cell"])
    blocks = run([CDO, "griddes", grid]).split("#\n# gridID")
    for b in blocks:
        if f"gridsize  = {ncell}\n" in b and "gridtype  = unstructured" in b:
            path = os.path.join(os.path.dirname(grid), f"griddes_cell_{ncell}.txt")
            with open(path, "w") as f:
                f.write("#\n# gridID" + b)
            return path, ncell
    raise RuntimeError(f"no unstructured cell grid of size {ncell} in {grid}")


def require_species(ds):
    """Every species the writer needs must be in the cached day."""
    missing = [c for c in SPECIES.values() if c not in ds]
    if missing:
        raise SystemExit(
            f"FATAL: the cached GEOS-CF day lacks {missing}. Refetch it with\n"
            f"  python voc/src/fetch_geoscf_window.py --start <day> --end <day> "
            f"--extra-chm co,ch4 --force")


def derive(ds):
    """Pressure, height and secondary mixing ratios on the source grid.
    ds: one hour, dims (lev, lat, lon), lev top-down 37..72."""
    delp = ds["delp"].values.astype(np.float64)
    t = ds["t"].values.astype(np.float64)
    q = ds["q"].values.astype(np.float64)
    ps = ds["ps"].values.astype(np.float64)
    nlev = delp.shape[0]
    p_bot = np.empty_like(delp)
    p_top = np.empty_like(delp)
    z_bot = np.empty_like(delp)
    z_top = np.empty_like(delp)
    p_bot[-1] = ps
    z_bot[-1] = ds["phis"].values.astype(np.float64) / G0
    for k in range(nlev - 1, -1, -1):          # surface layer (72) upward
        if k < nlev - 1:
            p_bot[k] = p_top[k + 1]
            z_bot[k] = z_top[k + 1]
        p_top[k] = p_bot[k] - delp[k]
        z_top[k] = z_bot[k] + R_DRY * t[k] / G0 * np.log(p_bot[k] / p_top[k])
    p_mid = 0.5 * (p_bot + p_top)
    z_mc = z_bot + R_DRY * t / G0 * np.log(p_bot / p_mid)
    out = {"pres": p_mid, "z_mc": z_mc, "z_sfc": z_bot[-1]}
    for name, cname in SPECIES.items():
        vmr = ds[cname].values.astype(np.float64)
        # The variable carrying the ART tracer's own name MUST be the mass
        # mixing ratio: ICON's latbc path reads it straight into the
        # prognostic tracer array, which is kg/kg, and converts nothing.
        # No second variable may share this name as a prefix. See the
        # units note in the module docstring.
        out[name] = vmr * (M[name] / M_DRY) * (1.0 - q)
    oh = ds["oh_mmr"].values.astype(np.float64)
    out["oh_mmr"] = oh
    out["OH_vmr"] = oh * (M_DRY / M_OH) / (1.0 - q)
    out["t"], out["q"], out["delp"], out["ps"] = t, q, delp, ps
    return out


def check_tracer_units(path):
    """Read a written file back and enforce the two latbc rules.

    1. Exactly one variable carries each tracer name, and no other variable
       has that name as a prefix. A boundary file holding both `TRCH4` and
       `TRCH4_mmr` gets them summed into the tracer.
    2. That variable is in kg kg-1, because the latbc path converts nothing.

    Raises SystemExit on violation; a bad boundary file is worth more than
    the run it would silently spoil.
    """
    with xr.open_dataset(path) as chk:
        names = list(chk.variables)
        for tr in SPECIES:
            hits = [n for n in names if n == tr or n.startswith(tr)]
            if hits != [tr]:
                raise SystemExit(
                    f"FATAL {os.path.basename(path)}: tracer {tr} must be carried by exactly "
                    f"one variable named {tr}; found {sorted(hits)}. A latbc file with a "
                    f"second variable sharing the prefix gets them summed into the tracer.")
            u = chk[tr].attrs.get("units", "")
            if u != "kg kg-1":
                raise SystemExit(
                    f"FATAL {os.path.basename(path)}: {tr} has units {u!r}, expected 'kg kg-1'. "
                    f"ICON's latbc path reads this into a kg/kg array and converts nothing.")


def coverage_from_weights(wpath, nsrc, ndst):
    w = xr.open_dataset(wpath)
    need = ("src_address", "dst_address", "remap_matrix", "src_grid_area", "dst_grid_area")
    missing = [v for v in need if v not in w]
    assert not missing, f"weights file lacks {missing}; has {list(w.variables)}"
    src = w["src_address"].values.astype(int) - 1
    dst = w["dst_address"].values.astype(int) - 1
    wt = w["remap_matrix"].values
    wt = wt[:, 0] if wt.ndim == 2 else wt
    a_src = w["src_grid_area"].values
    a_dst = w["dst_grid_area"].values
    assert a_src.size == nsrc and a_dst.size == ndst, (a_src.size, nsrc, a_dst.size, ndst)
    cov = np.zeros(nsrc)
    np.add.at(cov, src, wt * a_dst[dst])
    cov = cov / np.where(a_src > 0, a_src, np.nan)
    return np.nan_to_num(cov), a_src, a_dst


def mass_mean(v, m, wgt):
    """Mass-weighted mean of v over (lev, cells) with layer mass m and horizontal weight wgt."""
    mm = m * wgt[None, :]
    return float((v * mm).sum() / mm.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--grid", default=GRIDDES_STRIP, help="griddes .txt or ICON grid .nc")
    ap.add_argument("--grid-nc", default=GRID_STRIP_NC, help="grid file for uuidOfHGrid")
    ap.add_argument("--label", default=None,
                    help="grid label for the GATE FILENAME. Defaults to the first 8 "
                         "characters of the target uuidOfHGrid, so two grids sharing a "
                         "date window cannot overwrite each other's gate.")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--gate-dir", default=GATE_DIR)
    ap.add_argument("--nthreads", type=int, default=4)
    ap.add_argument("--with-o3", action="store_true",
                    help="also carry TRO3 from the cache variable o3. OFF BY DEFAULT: "
                         "the 5 km configuration does not use it and must not change. "
                         "Under irad_o3 = 10 ART takes its OH ozone from the TRO3 tracer "
                         "(mo_art_chemtracer.f90:181-184), so giving TRO3 a real field "
                         "changes the OH chemistry, which is the point of the O3 variant "
                         "and the reason this is opt-in. Requires a cache fetched with "
                         "--extra-chm o3.")
    args = ap.parse_args()
    if args.with_o3:
        SPECIES["TRO3"] = "o3"
        M["TRO3"] = 48.00e-3
        print("  --with-o3: TRO3 added, molar mass 48.00e-3 kg/mol", flush=True)
    t0 = time.time()
    days = pd.date_range(args.start, args.end, freq="D")
    tag = f"{days[0]:%Y%m%d}_{days[-1]:%Y%m%d}"
    out_dir = args.out_dir or os.path.join(OUT_ROOT, tag)
    tmp = os.path.join(out_dir, "tmp")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(args.gate_dir, exist_ok=True)
    griddes, _ = griddes_for(args.grid)
    uuid = xr.open_dataset(args.grid_nc).attrs.get("uuidOfHGrid", "")
    ncell_target = int(xr.open_dataset(args.grid_nc).sizes["cell"])
    print(f"target {griddes} ({ncell_target} cells, uuid {uuid}); out {out_dir}", flush=True)

    # weights once, from the first cached hour (2D field is enough for the grid)
    first = os.path.join(args.cache_dir, f"{days[0]:%Y%m%d}.nc")
    src0 = xr.open_dataset(first)
    nlat, nlon = src0.sizes["lat"], src0.sizes["lon"]
    src0[["ps"]].isel(time=0).to_netcdf(os.path.join(tmp, "src_grid.nc"))
    wpath = os.path.join(out_dir, f"weights_gencon_{nlat}x{nlon}_to_{ncell_target}.nc")
    if not os.path.exists(wpath):
        run([CDO, "-P", str(args.nthreads), f"gencon,{griddes}", os.path.join(tmp, "src_grid.nc"), wpath])
    cov, a_src, a_dst = coverage_from_weights(wpath, nlat * nlon, ncell_target)
    print(f"weights {os.path.basename(wpath)}: source cells covered {int((cov > 0).sum())} of {cov.size}, "
          f"target area fraction covered by source {float((a_dst > 0).mean()):.3f}", flush=True)

    gate = {"window": tag, "grid": griddes, "uuidOfHGrid": uuid, "ncell": ncell_target,
            "weights": wpath, "tolerance": TOL_GATE, "hours": {}, "pass": True,
            "layout": "ERA5 LBC layout: dims cell/nv/time/lev, clon/clat radian with bounds, "
                      "time hours since the file's day; GEOS-CF native levels, NOT ICON-readable "
                      "until vertically interpolated onto the ERA5 axis and merged into forcing_ML files",
            "top_extension": f"one synthetic level prepended at {P_TOP_SYNTH} Pa carrying the level-37 "
                             f"value of every species; height by isothermal extension at T(37)"}
    nfiles = 0
    for d in days:
        path = os.path.join(args.cache_dir, f"{d:%Y%m%d}.nc")
        if not os.path.exists(path):
            print(f"  {d:%Y-%m-%d}: no cache file, skipped", flush=True)
            continue
        day = xr.open_dataset(path)
        for it in range(day.sizes["time"]):
            hr = day.isel(time=it)
            stamp = pd.Timestamp(hr["time"].values)
            require_species(hr)
            fields = derive(hr)
            lev = hr["lev"].values.astype(np.float32)
            # intermediate lat-lon file
            dv = {}
            for k, v in fields.items():
                if v.ndim == 3:
                    dv[k] = (("lev", "lat", "lon"), v.astype(np.float32))
                else:
                    dv[k] = (("lat", "lon"), v.astype(np.float32))
            src = xr.Dataset(dv, coords={"lev": lev, "lat": hr["lat"].values, "lon": hr["lon"].values})
            src["lev"].attrs = {"positive": "down", "long_name": "GEOS model level"}
            src["lat"].attrs = {"units": "degrees_north"}
            src["lon"].attrs = {"units": "degrees_east"}
            sp, dp = os.path.join(tmp, "src_hour.nc"), os.path.join(tmp, "dst_hour.nc")
            src.to_netcdf(sp)
            run([CDO, "-f", "nc4", "-P", str(args.nthreads), f"remap,{griddes},{wpath}", sp, dp])
            dst = xr.open_dataset(dp, decode_times=False)
            cdim = [c for c in dst.dims if c not in ("lev", "nv", "time", "bnds")]
            assert len(cdim) == 1, cdim
            cdim = cdim[0]
            # gate on the horizontal step
            m_src = (fields["delp"] * (1.0 - fields["q"])).reshape(len(lev), -1)
            m_dst = (dst["delp"].values * (1.0 - dst["q"].values)).reshape(len(lev), -1).astype(np.float64)
            hg = {}
            for name in list(SPECIES) + ["oh_mmr"]:
                b = mass_mean(fields[name].reshape(len(lev), -1), m_src, cov * a_src)
                a = mass_mean(dst[name].values.reshape(len(lev), -1).astype(np.float64), m_dst, a_dst)
                rel = a / b - 1.0 if b != 0 else float("inf")     # b == 0: a zero-filled source slab
                hg[name] = {"before": b, "after": a, "rel": rel, "pass": bool(abs(rel) <= TOL_GATE)}
                gate["pass"] &= hg[name]["pass"]
            # assemble the output in the ERA5 layout
            out = xr.Dataset(coords={"time": ("time", [stamp.hour + stamp.minute / 60.0])})
            out["time"].attrs = {"standard_name": "time", "units": f"hours since {stamp:%Y-%m-%d} 00:00:00",
                                 "calendar": "proleptic_gregorian", "axis": "T"}
            for c in ("clon", "clat"):
                out[c] = ((cdim,), dst[c].values)
                out[c].attrs = dict(dst[c].attrs)
                out[c].attrs["bounds"] = f"{c}_bnds"
                out[f"{c}_bnds"] = ((cdim, "nv"), dst[f"{c}_bnds"].values)
            lev_out = np.concatenate([[0.0], lev]).astype(np.float32)
            out = out.assign_coords(lev=("lev", lev_out))
            out["lev"].attrs = {"long_name": "GEOS model level number (72 = surface layer); 0 = synthetic top",
                                "positive": "down", "units": "level"}
            t37 = dst["t"].values[0]
            p37 = dst["pres"].values[0]
            z_top = dst["z_mc"].values[0] + R_DRY * t37 / G0 * np.log(p37 / P_TOP_SYNTH)
            for name in list(SPECIES) + ["oh_mmr", "OH_vmr", "t", "q", "delp"]:
                v = dst[name].values.astype(np.float32)
                top = v[0:1] if name != "delp" else np.full_like(v[0:1], np.float32(p37 - P_TOP_SYNTH))
                out[name] = (("time", "lev", cdim), np.concatenate([top, v])[None])
            out["pres"] = (("time", "lev", cdim), np.concatenate([np.full_like(p37[None], P_TOP_SYNTH), dst["pres"].values])[None].astype(np.float32))
            out["z_mc"] = (("time", "lev", cdim), np.concatenate([z_top[None], dst["z_mc"].values])[None].astype(np.float32))
            for name in ("ps", "z_sfc"):
                out[name] = (("time", cdim), dst[name].values[None].astype(np.float32))
            # attributes
            for name in SPECIES:
                out[name].attrs = {"units": "kg kg-1",
                                   "long_name": f"{SPECIES[name]} mass mixing ratio, total air",
                                   "standard_name": f"mass_fraction_of_{SPECIES[name]}_in_air",
                                   "role": "PRIMARY", "art_tracer": name,
                                   "formula": f"vmr * ({M[name]:.5g} / {M_DRY:.6g}) * (1 - q)",
                                   "comment": "ICON's latbc path reads this straight into the prognostic "
                                              "tracer array (kg/kg) and converts nothing; it must not be vmr",
                                   "CDI_grid_type": "unstructured"}
            out["oh_mmr"].attrs = {"units": "kg kg-1", "long_name": "OH mass mixing ratio, total air (GEOS-CF native)",
                                   "role": "PRIMARY", "CDI_grid_type": "unstructured"}
            out["OH_vmr"].attrs = {"units": "mol mol-1", "long_name": "OH volume mixing ratio, dry air", "role": "SECONDARY",
                                   "formula": f"oh_mmr * ({M_DRY:.6g} / {M_OH:.5g}) / (1 - q)", "CDI_grid_type": "unstructured"}
            out["pres"].attrs = {"units": "Pa", "long_name": "layer mid pressure, 0.5*(p_bot+p_top), p from ps and delp integrated upward"}
            out["z_mc"].attrs = {"units": "m", "long_name": "layer mid height above sea level",
                                 "method": "hypsometric, z_top(k) = z_bot(k) + R_dry*T(k)/g * ln(p_bot/p_top), dry T (q not applied), z_sfc = phis/g"}
            out["t"].attrs = {"units": "K", "long_name": "air temperature"}
            out["q"].attrs = {"units": "kg kg-1", "long_name": "specific humidity"}
            out["delp"].attrs = {"units": "Pa", "long_name": "layer pressure thickness"}
            out["ps"].attrs = {"units": "Pa", "long_name": "surface pressure"}
            out["z_sfc"].attrs = {"units": "m", "long_name": "surface height, phis/g"}
            out.attrs = {"Conventions": "CF-1.6", "uuidOfHGrid": uuid,
                         "title": f"GEOS-CF fields on the ICON LAM boundary grid, {stamp:%Y-%m-%dT%H:%M}Z",
                         "source": "GEOS-CF chm_tavg_1hr_g1440x721_v36 and met_tavg_1hr_g1440x721_v36 via "
                                   "voc/src/fetch_geoscf_window.py; hourly averages stamped HH:30",
                         "remap": f"CDO gencon (first-order conservative), weights {os.path.basename(wpath)}",
                         "vertical_axis": "GEOS-CF native model levels 37..72 (top-down) plus one synthetic top level; "
                                          "NOT the ERA5 137-level axis of forcing_ML_*_lbc.nc: vertical interpolation "
                                          "and merge into the forcing files are required before ICON can read these",
                         "top_extension": gate["top_extension"],
                         "gate": json.dumps({k: round(v["rel"], 6) for k, v in hg.items()})}
            fname = f"geoscf_ML_{stamp:%Y%m%dT%H}0000Z_lbc.nc"
            fpath = os.path.join(out_dir, fname)
            out.to_netcdf(fpath, engine="netcdf4",
                          encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
            check_tracer_units(fpath)
            gate["hours"][f"{stamp:%Y-%m-%dT%H:%M}"] = hg
            nfiles += 1
            worst = max(abs(v["rel"]) for v in hg.values())
            print(f"  {fname}: worst |rel| {worst:.2e} {'PASS' if all(v['pass'] for v in hg.values()) else 'FAIL'}", flush=True)
            dst.close()
    shutil.rmtree(tmp, ignore_errors=True)
    gate["n_files"] = nfiles
    # The gate filename carries the TARGET GRID, not just the date window.
    # Keyed on the window alone it collides across grids: building the r03b05
    # boundary set for the same January window silently overwrote the zonda
    # gate on 2026-09-23. Same failure mode as the weights file keyed on cell
    # count alone, which the VOC section of CLAUDE.md already warns about.
    gp = os.path.join(args.gate_dir, f"icon_bc_{tag}_{args.label or uuid[:8]}.json")
    with open(gp, "w") as f:
        json.dump(gate, f, indent=1)
    print(f"{nfiles} files, GATE {'PASS' if gate['pass'] else 'FAIL'} -> {gp}  TOTAL {time.time() - t0:.0f}s")
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
