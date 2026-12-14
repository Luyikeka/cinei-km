#!/usr/bin/env python
"""
VOC line, ICON interface: GEOS-CF chem-init file for iart_init_gas = 4
======================================================================
Builds ONE initial-condition file on the full china_lam_v2 grid at the
forcing start time for ART's external chem-init route
(externals/art/shared/mo_art_init_chemtracer.f90, art_init_chemtracer_ext;
chem_init/mo_art_vinterp.f90; chem_init/mo_art_vinterp_chem_init.f90):

  namelist  iart_init_gas = 4, cart_cheminit_file = <this file>,
            cart_cheminit_coord = <this file>, cart_cheminit_type = 'EMAC'
  xml       <init_mode type="int">1</init_mode>
            <init_name type="char">TRC2H6</init_name>   (etc.)

What ART reads from it (line numbers in mo_art_vinterp.f90): dimension
`lev` (no_levels, line 199) and `hyai`, `hybi` of length no_levels+1 in Pa
(lines 217-226, press = hyai + hybi * PS for type EMAC); `T`, `Q`, `PS`
(lines 262-273, hard aborts if missing); the species by `init_name`
(mo_art_vinterp_chem_init.f90:135). The surface geopotential is taken
from ICON's own initial file (GEOSP/GEOP_ML/GEOP_SFC, lines 280-330), not
from here. Species values are read as VOLUME mixing ratio and converted to
the internal mass mixing ratio afterwards
(mo_art_collect_atmo_state.f90:831), so the GEOS-CF native vmr (dry air)
goes in unchanged.

Vertical axis: the GEOS-CF native 36 levels (37..72) with the GEOS-5
72-level hybrid interface coefficients restricted to interfaces 36..0
(surface-up index), i.e. 37 interfaces top-down. The coefficients are the
published GEOS-5/MERRA-2 table (GMAO; as distributed with GEOS-Chem) and
are VERIFIED against the collection's own delp and ps at the chosen record
before use: delp(k) must equal dA(k) + dB(k) * ps for every cell to within
DELP_TOL. A failure aborts; nothing is fitted silently.

Horizontal: CDO gencon from the 0.25 deg China box onto the target grid
(default the full DOM01 grid, 1,008,236 cells; the griddes is extracted by
cell count so CDO does not pick the vertex grid). Gate: mass-weighted
domain mean per species, coverage-weighted source vs target, within 1
percent, as in geoscf_to_icon_bc.py.

Time: the forcing start stamp's GEOS-CF record is the hourly average
stamped HH:30 (one record; the previous day's 23:30 would be the other
neighbour and is used when cached).

Usage:
  python voc/src/geoscf_to_icon_ic.py --stamp 2021-07-14T00:00
Tiny check: --grid inputs/weights/griddes_LATBC.txt --grid-nc <strip grid>.

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geoscf_to_icon_bc import (CDO, CACHE_DIR, OUT_ROOT, GATE_DIR, SPECIES as VOC_SPECIES,  # noqa: E402
                               TOL_GATE, coverage_from_weights, griddes_for, mass_mean, run)

SPECIES = {**VOC_SPECIES}      # filled with EXTRA_SPECIES in main() once defined

GRID_FULL = CINEI_WORK + "/grids/china_lam_v2/china_lam_DOM01.nc"

# Beyond the three VOC tracers, the chem-init file also carries CO and CH4.
# Under iart_init_gas = 4 ART runs only art_init_chemtracer_ext, which fills
# tracers with init_mode = 1. TRO3 and TRCH4 still get climatology outside that
# branch (mo_art_collect_atmo_state.f90:1067, :1083) but TRCO does NOT, so with
# init_mode = 0 it would start at ZERO. CO is an OH sink, so an empty CO field
# biases OH high, which is the quantity the cross-check exists to measure.
# Initialising both from GEOS-CF also replaces the CH4 climatology with an
# analysis. Requires the cache to hold co and ch4: fetch with --extra-chm co,ch4.
EXTRA_SPECIES = {"TRCO": "co", "TRCH4": "ch4"}
SPECIES.update(EXTRA_SPECIES)
DELP_TOL = 10.0         # Pa. The fields are hourly averages: the exact table leaves residuals of up to 4 Pa
                        # (rms 1 Pa), and a per-level regression of delp on ps reproduces the table
                        # coefficients (dA to 0.1 Pa, dB to 1e-6), so the residual is in the fields.
                        # A wrong table is off by hundreds of Pa.
DAY_CACHE_HOURS = 24

# GEOS-5 / MERRA-2 72-level hybrid coefficients at the 73 interfaces, SURFACE-UP
# (index 0 = surface: Ap 0 hPa, Bp 1; index 72 = model top 0.01 hPa). Ap in hPa.
AP_HPA = np.array([
    0.000000e+00, 4.804826e-02, 6.593752e+00, 1.313480e+01, 1.961311e+01, 2.609201e+01,
    3.257081e+01, 3.898201e+01, 4.533901e+01, 5.169611e+01, 5.805321e+01, 6.436264e+01,
    7.062198e+01, 7.883422e+01, 8.909992e+01, 9.936521e+01, 1.091817e+02, 1.189586e+02,
    1.286959e+02, 1.429100e+02, 1.562600e+02, 1.696090e+02, 1.816190e+02, 1.930970e+02,
    2.032590e+02, 2.121500e+02, 2.187760e+02, 2.238980e+02, 2.243630e+02, 2.168650e+02,
    2.011920e+02, 1.769300e+02, 1.503930e+02, 1.278370e+02, 1.086630e+02, 9.236572e+01,
    7.851231e+01, 6.660341e+01, 5.638791e+01, 4.764391e+01, 4.017541e+01, 3.381001e+01,
    2.836781e+01, 2.373041e+01, 1.979160e+01, 1.645710e+01, 1.364340e+01, 1.127690e+01,
    9.292942e+00, 7.619842e+00, 6.216801e+00, 5.046801e+00, 4.076571e+00, 3.276431e+00,
    2.620211e+00, 2.084970e+00, 1.650790e+00, 1.300510e+00, 1.019440e+00, 7.951341e-01,
    6.167791e-01, 4.758061e-01, 3.650411e-01, 2.785261e-01, 2.113490e-01, 1.594950e-01,
    1.197030e-01, 8.934502e-02, 6.600001e-02, 4.758501e-02, 3.270000e-02, 2.000000e-02,
    1.000000e-02])
BP = np.array([
    1.000000e+00, 9.849520e-01, 9.634060e-01, 9.418650e-01, 9.203870e-01, 8.989080e-01,
    8.774290e-01, 8.560180e-01, 8.346609e-01, 8.133039e-01, 7.919469e-01, 7.706375e-01,
    7.493782e-01, 7.211660e-01, 6.858999e-01, 6.506349e-01, 6.158184e-01, 5.810415e-01,
    5.463042e-01, 4.945902e-01, 4.437402e-01, 3.928911e-01, 3.433811e-01, 2.944031e-01,
    2.467411e-01, 2.003501e-01, 1.562241e-01, 1.136021e-01, 6.372006e-02, 2.801004e-02,
    6.960025e-03, 8.175413e-09] + [0.0] * 41)
assert AP_HPA.size == 73 and BP.size == 73


def geos5_interfaces(lev):
    """hyai [Pa], hybi for the interfaces bounding the given top-down GEOS levels."""
    lev = [int(v) for v in lev]
    assert lev == list(range(lev[0], lev[-1] + 1)) and lev[-1] == 72, lev
    # level k (1 = top) spans surface-up interfaces 72-k (bottom) .. 73-k (top)
    top_if = 73 - lev[0]
    idx = np.arange(top_if, -1, -1)                    # top-down interface indices, ends at the surface (0)
    return AP_HPA[idx] * 100.0, BP[idx]


def verify_coefficients(hyai, hybi, delp, ps):
    """delp(k) == (hyai[k+1]-hyai[k]) + (hybi[k+1]-hybi[k]) * ps, every level and cell."""
    da = np.diff(hyai)[:, None, None]
    db = np.diff(hybi)[:, None, None]
    pred = da + db * ps[None]
    err = np.abs(pred - delp)
    return float(err.max()), float(err.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default="2021-07-14T00:00")
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--grid", default=GRID_FULL, help="ICON grid .nc or griddes .txt")
    ap.add_argument("--grid-nc", default=GRID_FULL, help="grid file for uuidOfHGrid and cell count")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="china_lam_v2",
                    help="grid identity, used in the output, gate and WEIGHTS file names. "
                         "It must distinguish grids of equal cell count: china_lam_v2 and "
                         "zonda both have 1,008,236 cells with different geometry, so a "
                         "weights file keyed on the cell count alone would be reused across "
                         "them and silently scramble the field.")
    ap.add_argument("--weights-dir", default=OUT_ROOT)
    ap.add_argument("--gate-dir", default=GATE_DIR)
    ap.add_argument("--nthreads", type=int, default=4)
    ap.add_argument("--with-o3", action="store_true",
                    help="also carry TRO3 from the cache variable o3. OFF BY DEFAULT so "
                         "the 5 km configuration is unchanged. Under irad_o3 = 10 ART "
                         "reads its OH ozone from the TRO3 tracer, so a real TRO3 field "
                         "changes the OH chemistry. Requires a cache fetched with "
                         "--extra-chm o3.")
    args = ap.parse_args()
    if args.with_o3:
        SPECIES["TRO3"] = "o3"
        EXTRA_SPECIES["TRO3"] = "o3"
        print("  --with-o3: TRO3 added to the chem-init species", flush=True)
    t0 = time.time()
    stamp = pd.Timestamp(args.stamp)
    tag = f"{stamp:%Y%m%dT%H%M%S}Z"
    out = args.out or os.path.join(OUT_ROOT, "ic", f"geoscf_IC_{tag}_{args.label}.nc")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs(args.gate_dir, exist_ok=True)
    tmp = os.path.join(os.path.dirname(out), f"tmp_{tag}")
    os.makedirs(tmp, exist_ok=True)
    griddes, _ = griddes_for(args.grid)
    gnc = xr.open_dataset(args.grid_nc)
    uuid, ncell = gnc.attrs.get("uuidOfHGrid", ""), int(gnc.sizes["cell"])
    gnc.close()
    print(f"target {griddes} ({ncell} cells, uuid {uuid}); out {out}", flush=True)

    # the GEOS-CF records bracketing the stamp: HH:30 of the stamp hour and (HH-1):30
    recs = []
    for t in (stamp - pd.Timedelta(hours=1), stamp):
        p = os.path.join(args.cache_dir, f"{t:%Y%m%d}.nc")
        if os.path.exists(p):
            d = xr.open_dataset(p)
            want = t + pd.Timedelta(minutes=30)
            if want in pd.DatetimeIndex(d.time.values):
                recs.append(d.sel(time=want))
    assert recs, f"no cached GEOS-CF record for {stamp}"
    src = xr.concat(recs, dim="time", data_vars="all").mean("time", keep_attrs=True) if len(recs) > 1 else recs[0]
    used = [str(pd.Timestamp(r.time.values)) for r in recs]
    missing = [c for c in SPECIES.values() if c not in src]
    if missing:
        raise SystemExit(
            f"FATAL: the cached GEOS-CF day lacks {missing}. Refetch that day with\n"
            f"  python voc/src/fetch_geoscf_window.py --start <day> --end <day> "
            f"--extra-chm {','.join(sorted(set(EXTRA_SPECIES.values())))} --force")
    lev = src["lev"].values
    hyai, hybi = geos5_interfaces(lev)
    emax, emean = verify_coefficients(hyai, hybi, src["delp"].values.astype(np.float64),
                                      src["ps"].values.astype(np.float64))
    print(f"GEOS-5 coefficients vs delp/ps: max |err| {emax:.4f} Pa, mean {emean:.5f} Pa", flush=True)
    assert emax <= DELP_TOL, f"hybrid coefficient table does not reproduce delp: max err {emax} Pa"

    # intermediate lat-lon file and remap
    dv = {"T": (("lev", "lat", "lon"), src["t"].values.astype(np.float32)),
          "Q": (("lev", "lat", "lon"), src["q"].values.astype(np.float32)),
          "PS": (("lat", "lon"), src["ps"].values.astype(np.float32)),
          "delp": (("lev", "lat", "lon"), src["delp"].values.astype(np.float32))}
    for name, cname in SPECIES.items():
        dv[name] = (("lev", "lat", "lon"), src[cname].values.astype(np.float32))
    ll = xr.Dataset(dv, coords={"lev": lev.astype(np.float32), "lat": src["lat"].values, "lon": src["lon"].values})
    ll["lev"].attrs = {"positive": "down"}
    ll["lat"].attrs = {"units": "degrees_north"}
    ll["lon"].attrs = {"units": "degrees_east"}
    sp, dp = os.path.join(tmp, "src.nc"), os.path.join(tmp, "dst.nc")
    ll.to_netcdf(sp)
    nlat, nlon = ll.sizes["lat"], ll.sizes["lon"]
    os.makedirs(args.weights_dir, exist_ok=True)
    wpath = os.path.join(args.weights_dir,
                         f"weights_gencon_{nlat}x{nlon}_to_{ncell}_{args.label}.nc")
    if not os.path.exists(wpath):
        print(f"generating weights {os.path.basename(wpath)} ...", flush=True)
        run([CDO, "-P", str(args.nthreads), f"gencon,{griddes}", sp, wpath])
    cov, a_src, a_dst = coverage_from_weights(wpath, nlat * nlon, ncell)
    run([CDO, "-f", "nc4", "-P", str(args.nthreads), f"remap,{griddes},{wpath}", sp, dp])
    dst = xr.open_dataset(dp, decode_times=False)
    cdim = [c for c in dst["T"].dims if c != "lev"][0]

    # gate: mass-weighted domain mean per species, source (coverage-weighted) vs target
    nl = lev.size
    m_src = (src["delp"].values.astype(np.float64) * (1 - src["q"].values.astype(np.float64))).reshape(nl, -1)
    m_dst = (dst["delp"].values.astype(np.float64) * (1 - dst["Q"].values.astype(np.float64))).reshape(nl, -1)
    hg = {}
    for name, cname in SPECIES.items():
        b = mass_mean(src[cname].values.astype(np.float64).reshape(nl, -1), m_src, cov * a_src)
        a = mass_mean(dst[name].values.astype(np.float64).reshape(nl, -1), m_dst, a_dst)
        hg[name] = {"before": b, "after": a, "rel": a / b - 1, "pass": bool(abs(a / b - 1) <= TOL_GATE)}
    ok = all(v["pass"] for v in hg.values())

    # the chem-init file
    ic = xr.Dataset(coords={"time": ("time", [float(stamp.hour)]), "lev": ("lev", lev.astype(np.float64))})
    ic["time"].attrs = {"standard_name": "time", "units": f"hours since {stamp:%Y-%m-%d} 00:00:00",
                        "calendar": "proleptic_gregorian", "axis": "T"}
    ic["lev"].attrs = {"standard_name": "hybrid_sigma_pressure", "long_name": "GEOS-5 model level at layer midpoints (37..72)",
                       "formula": "hyam hybm (mlev=hyam+hybm*aps)", "formula_terms": "ap: hyam b: hybm ps: PS",
                       "units": "level", "positive": "down"}
    for c in ("clon", "clat"):
        ic[c] = ((cdim,), dst[c].values)
        ic[c].attrs = dict(dst[c].attrs)
        ic[c].attrs["bounds"] = f"{c}_bnds"
        ic[f"{c}_bnds"] = ((cdim, "nv"), dst[f"{c}_bnds"].values)
    ic["hyai"] = (("nhyi",), hyai)
    ic["hyai"].attrs = {"long_name": "hybrid A coefficient at layer interfaces, GEOS-5 72-level table, interfaces of levels 37..72 top-down", "units": "Pa"}
    ic["hybi"] = (("nhyi",), hybi)
    ic["hybi"].attrs = {"long_name": "hybrid B coefficient at layer interfaces", "units": "1"}
    ic["hyam"] = (("nhym",), 0.5 * (hyai[1:] + hyai[:-1]))
    ic["hyam"].attrs = {"long_name": "hybrid A coefficient at layer midpoints", "units": "Pa"}
    ic["hybm"] = (("nhym",), 0.5 * (hybi[1:] + hybi[:-1]))
    ic["hybm"].attrs = {"long_name": "hybrid B coefficient at layer midpoints", "units": "1"}
    for name, attrs in (("T", {"standard_name": "air_temperature", "units": "K"}),
                        ("Q", {"standard_name": "specific_humidity", "units": "kg kg-1"})):
        ic[name] = (("time", "lev", cdim), dst[name].values[None].astype(np.float32))
        ic[name].attrs = {**attrs, "CDI_grid_type": "unstructured"}
    ic["PS"] = (("time", cdim), dst["PS"].values[None].astype(np.float32))
    ic["PS"].attrs = {"standard_name": "surface_air_pressure", "units": "Pa", "CDI_grid_type": "unstructured"}
    for name, cname in SPECIES.items():
        ic[name] = (("time", "lev", cdim), dst[name].values[None].astype(np.float32))
        ic[name].attrs = {"units": "mol mol-1", "long_name": f"{cname} volume mixing ratio, dry air (GEOS-CF native)",
                          "init_name": name, "note": "read by ART as vmr, converted to mmr internally "
                          "(mo_art_collect_atmo_state.f90:831)", "CDI_grid_type": "unstructured",
                          "gate_rel": round(hg[name]["rel"], 7)}
    ic.attrs = {"Conventions": "CF-1.6", "uuidOfHGrid": uuid,
                "title": f"GEOS-CF chem-init file for ICON-ART iart_init_gas=4, {stamp:%Y-%m-%dT%H:%M}Z, china_lam_v2",
                "cart_cheminit_type": "EMAC (press = hyai + hybi * PS, hyai in Pa)",
                "source_records": ", ".join(used),
                "source": "GEOS-CF chm_tavg_1hr_g1440x721_v36 / met_tavg_1hr_g1440x721_v36 via voc/src/fetch_geoscf_window.py",
                "remap": f"CDO gencon, weights {os.path.basename(wpath)}",
                "hybrid_coefficients": f"GEOS-5 72-level table, interfaces of levels 37..72; verified against delp and ps: max |err| {emax:.4f} Pa",
                "vertical_extent": "GEOS-CF levels 37..72 only; ART's vertical interpolation holds the top value above",
                "surface_geopotential": "NOT in this file; ART takes GEOSP/GEOP_ML from the ICON initial file (mo_art_vinterp.f90:280-292)",
                "gate": json.dumps({k: round(v["rel"], 7) for k, v in hg.items()})}
    if os.path.exists(out):
        os.remove(out)
    ic.to_netcdf(out, engine="netcdf4", encoding={v: {"zlib": True, "complevel": 4} for v in ("T", "Q", "PS", *SPECIES)})
    dst.close()
    shutil.rmtree(tmp, ignore_errors=True)
    gate = {"stamp": str(stamp), "file": out, "grid": griddes, "uuidOfHGrid": uuid, "ncell": ncell,
            "source_records": used, "weights": wpath, "tolerance": TOL_GATE,
            "coefficient_check_max_err_Pa": emax, "coefficient_check_mean_err_Pa": emean,
            "species": hg, "pass": bool(ok), "size_MB": os.path.getsize(out) / 1e6}
    gp = os.path.join(args.gate_dir, f"icon_ic_{tag}_{args.label}.json")
    with open(gp, "w") as f:
        json.dump(gate, f, indent=1)
    for k, v in hg.items():
        print(f"  {k:12s} before {v['before']:.4e} after {v['after']:.4e} rel {v['rel']:+.2e} {'PASS' if v['pass'] else 'FAIL'}")
    print(f"wrote {out} ({gate['size_MB']:.0f} MB); GATE {'PASS' if ok else 'FAIL'} -> {gp}  TOTAL {time.time() - t0:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
