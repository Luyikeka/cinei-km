#!/usr/bin/env python
"""Convert the model TRNOX column to NO2-equivalent with GEOS-CF partitioning.

**The question this answers.** On 2021-01-19 the model TRNOX column is 1.68
times the TROPOMI NO2 column over China and 1.91 times it over the NCP. The
model carries TOTAL NOx as NO2-equivalent mass while the retrieval sees NO2
only, so part of that excess is a species mismatch and not a model error. This
measures how much.

**Method.** GEOS-CF `no` and `no2` on a 0.25 degree lattice, one field per day
valid at **05:30 UTC**, which is the TROPOMI overpass and the same instant the
model is sampled at. The NO2 fraction of NOx,

    f = no2 / (no + no2),

is formed per GEOS-CF cell and mapped onto the TROPOMI lattice by nearest index
(0.25 is a whole multiple of 0.05, so each TROPOMI cell lies in exactly one
GEOS-CF cell). The model's NO2-equivalent column is then `TRNOX_column * f`.
Working in moles makes this exact: TRNOX counts one mole of NOx as one mole of
NO2-equivalent, so multiplying by the NO2 molar fraction gives moles of NO2.

**The honest limit of it, and it does NOT run the safe way.** The file's own
note reads "daily 05:30Z records = 05-06 UTC hourly mean, TROPOMI overpass
window over China; **lowest model layer VMR**". So `f` is a SURFACE ratio
applied to a whole column, and the two differ in a known direction: near the
ground, fresh NO emission keeps the NO2 fraction low, while aloft and downwind
NO has been converted, so **f_column > f_surface**.

Using the surface value therefore multiplies the model by too small a number,
removes more NOx than the species mismatch justifies, and **OVERSTATES how much
of the excess the mismatch explains.** The corrected ratios this produces are
lower bounds on the true residual, not upper bounds. An earlier version of this
docstring claimed the opposite, that the correction was conservative; it is not,
and the sign matters for how the residual is read.

The right fix is a column-weighted `f` from a GEOS-CF profile, which this
two-dimensional file cannot give. Until then the corrected ratio is a floor.

Read-only. Writes one JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_trnox_tropomi import (bin_to_grid, column, grid_index,      # noqa: E402
                                nearest_model_cell, pressure, stats)

M_AIR = 28.9644e-3
RD, RV = 287.04, 461.51
NCP = dict(lon=(114.0, 120.0), lat=(34.0, 41.0))
CHINA_CODE = 156
P_TROP = 20000.0


def no2_fraction(path, day, lon, lat):
    """GEOS-CF NO2/(NO+NO2) at the overpass, on the TROPOMI lattice."""
    d = nc.Dataset(path)
    t = d.variables["time"]
    # capture every attribute BEFORE the dataset is closed: a variable handle is
    # invalid afterwards and raises "NetCDF: Not a valid ID" on attribute access
    units = str(t.units)
    base = datetime.strptime(units.split("since")[1].strip(), "%Y-%m-%d %H:%M:%S")
    days = np.asarray(t[:], dtype=np.float64)
    # Match the day at the file's OWN time of day, not at midnight. The epoch is
    # "days since 2021-01-01 05:30:00", so record n is valid at 05:30 on day n+1
    # of January; differencing against midnight truncates to the day before and
    # silently returns the wrong overpass. Caught by the smoke test: a request
    # for 20210119 returned index 17, valid 2021-01-18.
    target = datetime.strptime(day, "%Y%m%d").replace(
        hour=base.hour, minute=base.minute, second=base.second)
    want = (target - base).total_seconds() / 86400.0
    k = int(np.argmin(np.abs(days - want)))
    off_h = (days[k] - want) * 24.0
    if abs(off_h) > 1.0:
        raise SystemExit(f"FATAL: nearest GEOS-CF record is {off_h:+.1f} h from the "
                         f"requested overpass on {day}; refusing to use it")
    valid = base.toordinal() + days[k]
    glat = np.asarray(d.variables["lat"][:], dtype=np.float64)
    glon = np.asarray(d.variables["lon"][:], dtype=np.float64)
    no = np.asarray(d.variables["no"][k], dtype=np.float64)
    no2 = np.asarray(d.variables["no2"][k], dtype=np.float64)
    d.close()
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where((no + no2) > 0, no2 / (no + no2), np.nan)
    jy = np.clip(np.round((lat - glat[0]) / (glat[1] - glat[0])).astype(int), 0, glat.size - 1)
    jx = np.clip(np.round((lon - glon[0]) / (glon[1] - glon[0])).astype(int), 0, glon.size - 1)
    print(f"  GEOS-CF index {k}, valid {datetime.fromordinal(int(valid)).date()} "
          f"{units.split('since')[1].strip()[-8:]} UTC, requested {day}")
    return f[np.ix_(jy, jx)], float(np.nanmedian(f)), k


def no2_fraction_column(path3d, day, hour_utc, lon, lat):
    """COLUMN-WEIGHTED NO2/(NO+NO2) from a GEOS-CF 3D day file.

    The column number of a species is proportional to its volume mixing ratio
    times the layer pressure thickness, so the fraction a column-integrating
    instrument sees is

        f_col = sum_k (no2_k * delp_k) / sum_k ((no_k + no2_k) * delp_k)

    which is what this returns. `delp` comes from the same file and the same
    hour, so no regridding and no outside assumption enter. This replaces the
    lowest-model-layer approximation, which biases f low because fresh NO near
    the ground has not yet been converted.
    """
    d = nc.Dataset(path3d)
    tv = d.variables["time"]
    units = str(tv.units)
    base = datetime.strptime(units.split("since")[1].strip(), "%Y-%m-%d %H:%M:%S")
    hrs = np.asarray(tv[:], dtype=np.float64)
    target = datetime.strptime(day, "%Y%m%d").replace(hour=hour_utc)
    want = (target - base).total_seconds() / 3600.0
    k = int(np.argmin(np.abs(hrs - want)))
    off = hrs[k] - want
    if abs(off) > 1.0:
        raise SystemExit(f"FATAL: nearest 3D record is {off:+.1f} h from {day} {hour_utc:02d} UTC")
    glat = np.asarray(d.variables["lat"][:], dtype=np.float64)
    glon = np.asarray(d.variables["lon"][:], dtype=np.float64)
    no = np.asarray(d.variables["no"][k], dtype=np.float64)
    no2 = np.asarray(d.variables["no2"][k], dtype=np.float64)
    dp = np.asarray(d.variables["delp"][k], dtype=np.float64)
    d.close()
    num = np.nansum(no2 * dp, axis=0)
    den = np.nansum((no + no2) * dp, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(den > 0, num / den, np.nan)
    sfc = np.where((no[-1] + no2[-1]) > 0, no2[-1] / (no[-1] + no2[-1]), np.nan)
    jy = np.clip(np.round((lat - glat[0]) / (glat[1] - glat[0])).astype(int), 0, glat.size - 1)
    jx = np.clip(np.round((lon - glon[0]) / (glon[1] - glon[0])).astype(int), 0, glon.size - 1)
    print(f"  3D record {k}, {base + timedelta(hours=float(hrs[k]))} UTC, {no.shape[0]} levels; "
          f"column f median {np.nanmedian(f):.3f} against lowest-layer {np.nanmedian(sfc):.3f}")
    return f[np.ix_(jy, jx)], float(np.nanmedian(f)), k


def f_on_pressure_axis(path3d, day, hour_utc, paxis, record=None):
    """GEOS-CF NO2/(NO+NO2) as a function of pressure, per 0.25 degree column.

    Returns (f[ncol, npax], glat, glon). Layer-midpoint pressures are built by
    integrating `delp` UPWARD from the surface pressure, since the collection
    carries model levels 37..72 with 72 at the ground, and `f` is then mapped
    onto a fixed pressure axis so the caller can look it up by pressure with no
    per-cell interpolation.

    `record`, when given, is the time index to use and overrides the
    nearest-time rule (the day files start at 00:30, so hour 00 has no
    (HH-1):30 record in its own file; the caller passes the previous day's
    file with record 23).
    """
    d = nc.Dataset(path3d)
    tv = d.variables["time"]
    units = str(tv.units)
    base = datetime.strptime(units.split("since")[1].strip(), "%Y-%m-%d %H:%M:%S")
    hrs = np.asarray(tv[:], dtype=np.float64)
    if record is None:
        target = datetime.strptime(day, "%Y%m%d").replace(hour=hour_utc)
        k = int(np.argmin(np.abs(hrs - (target - base).total_seconds() / 3600.0)))
    else:
        k = int(record)
    glat = np.asarray(d.variables["lat"][:], dtype=np.float64)
    glon = np.asarray(d.variables["lon"][:], dtype=np.float64)
    no = np.asarray(d.variables["no"][k], dtype=np.float64)
    no2 = np.asarray(d.variables["no2"][k], dtype=np.float64)
    dp = np.asarray(d.variables["delp"][k], dtype=np.float64)
    ps = np.asarray(d.variables["ps"][k], dtype=np.float64)
    d.close()
    pe = np.empty((dp.shape[0] + 1,) + dp.shape[1:])
    pe[-1] = ps
    for i in range(dp.shape[0] - 1, -1, -1):
        pe[i] = pe[i + 1] - dp[i]
    pm = 0.5 * (pe[:-1] + pe[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where((no + no2) > 0, no2 / (no + no2), np.nan)
    nz, ny, nx = f.shape
    fcol = f.reshape(nz, -1).T                       # (ncol, nz)
    pcol = pm.reshape(nz, -1).T
    out = np.empty((fcol.shape[0], paxis.size))
    for j in range(fcol.shape[0]):
        out[j] = np.interp(np.log(paxis), np.log(pcol[j]), fcol[j])
    print(f"  3D record {k}, {base + timedelta(hours=float(hrs[k]))} UTC, {nz} levels, "
          f"{fcol.shape[0]:,} columns on a {paxis.size}-point pressure axis")
    return out, glat, glon


def column_pair(path, t, area, p_top, fax, paxis, gidx):
    """Model NOx and NO2-equivalent columns, mol m-2, f applied LEVEL BY LEVEL.

    This is the weighting the comparison actually needs. A delp-weighted f over
    GEOS-CF's whole column answers "what fraction of GEOS-CF's NOx is NO2",
    which is not the question: only 36 percent of that column NOx sits below
    850 hPa, and the model's TRNOX, emitted at the surface with a one-day
    lifetime, has essentially none of the free-tropospheric and stratospheric
    NOx that drags the whole-column fraction down. Weighting f by the MODEL's
    own NOx profile asks "what fraction of THIS field would the instrument see
    as NO2", which is the question.
    """
    d = nc.Dataset(path)
    zi = np.asarray(d.variables["z_ifc"][:], dtype=np.float64)
    dz = zi[:-1, :] - zi[1:, :]
    p, rho = pressure(d, t)
    vmr = np.asarray(d.variables["TRNOX"][t], dtype=np.float64)
    d.close()
    n_air = rho / M_AIR
    w = np.where(p >= p_top, vmr * n_air * dz, 0.0)
    col_nox = w.sum(axis=0)
    col_no2 = np.zeros_like(col_nox)
    for jk in range(w.shape[0]):
        ip = np.clip(np.searchsorted(paxis, p[jk]), 0, paxis.size - 1)
        col_no2 += w[jk] * fax[gidx, ip]
    with np.errstate(invalid="ignore", divide="ignore"):
        feff = np.where(col_nox > 0, col_no2 / col_nox, np.nan)
    del vmr, rho, p, n_air, dz, zi, w
    return col_nox, col_no2, feff


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--day", required=True)
    ap.add_argument("--hours-utc", default="5,6")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--emissions", required=True)
    ap.add_argument("--tropomi", required=True)
    ap.add_argument("--geoscf", required=True, help="2D lowest-layer file, the fallback")
    ap.add_argument("--weight", choices=("surface", "geoscf-column", "model"),
                    default="surface",
                    help="how f is weighted. 'model' applies f(p) level by level to the "
                         "model's own NOx profile and is the correct choice; the other two "
                         "are reported for comparison. 'model' requires --geoscf-3d.")
    ap.add_argument("--geoscf-3d", default=None,
                    help="GEOS-CF 3D day file with no, no2 and delp. When given, f is "
                         "COLUMN-WEIGHTED and the lowest-layer approximation is not used.")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    g = nc.Dataset(args.grid)
    clon = np.rad2deg(np.asarray(g.variables["clon"][:], dtype=np.float64))
    clat = np.rad2deg(np.asarray(g.variables["clat"][:], dtype=np.float64))
    area = np.asarray(g.variables["cell_area"][:], dtype=np.float64)
    g.close()
    e = nc.Dataset(args.emissions)
    cids = np.asarray(e.variables["country_ids"][:]).astype(np.int64)
    e.close()

    z = np.load(args.tropomi, allow_pickle=True)
    lon, lat, tdays = z["lon"], z["lat"], [str(x) for x in z["days"]]
    flat, ok = grid_index(clon, clat, lon, lat)
    nn_idx, nn_km = nearest_model_cell(clon, clat, lon, lat)

    hours = [int(x) for x in args.hours_utc.split(",")]
    mf = Path(args.rundir) / f"{args.prefix}_{args.day}T000000Z.nc"
    if args.weight == "model":
        paxis = np.logspace(np.log10(1000.0), np.log10(105000.0), 160)
        fax, glat, glon = f_on_pressure_axis(args.geoscf_3d, args.day, hours[0], paxis)
        jy = np.clip(np.round((clat - glat[0]) / (glat[1] - glat[0])).astype(int),
                     0, glat.size - 1)
        jx = np.clip(np.round((clon - glon[0]) / (glon[1] - glon[0])).astype(int),
                     0, glon.size - 1)
        gidx = jy * glon.size + jx
        pa, pb, fe = [], [], []
        for h in hours:
            a, b, fv = column_pair(mf, h, area, P_TROP, fax, paxis, gidx)
            pa.append(a); pb.append(b); fe.append(fv)
        mcol = np.mean(pa, axis=0)
        mcol_no2 = np.mean(pb, axis=0)
        feff_cell = np.nanmean(fe, axis=0)
        print(f"  effective f over the MODEL's own NOx profile: median "
              f"{np.nanmedian(feff_cell):.3f}")
    else:
        cols = []
        for h in hours:
            trop, _full, _frac = column(mf, h, area, P_TROP)
            cols.append(trop)
        mcol = np.mean(cols, axis=0)
        mcol_no2 = None
    mg, _mb, cnt, share, in_dom = bin_to_grid(mcol, cids, flat, ok, nn_idx, nn_km, lon, lat)
    if mcol_no2 is not None:
        mg_no2_direct, _b2, _c2, _s2, _d2 = bin_to_grid(mcol_no2, cids, flat, ok,
                                                        nn_idx, nn_km, lon, lat)

    obs = np.asarray(z["data"][tdays.index(args.day)], dtype=np.float64)
    obs = np.where(np.isfinite(obs) & (obs > -1e30), obs, np.nan)
    if args.weight == "model":
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = np.where(mg > 0, mg_no2_direct / mg, np.nan)
        fmed = float(np.nanmedian(fr))
        how = ("weighted by the MODEL's own NOx profile, level by level, from the "
               "GEOS-CF 3D f(p)")
    elif args.geoscf_3d:
        fr, fmed, _k = no2_fraction_column(args.geoscf_3d, args.day,
                                           int(args.hours_utc.split(",")[0]), lon, lat)
        how = ("delp-weighted over GEOS-CF's WHOLE column, which is NOT the right "
               "weighting for a boundary-layer tracer; kept for comparison")
    else:
        fr, fmed, _k = no2_fraction(args.geoscf, args.day, lon, lat)
        how = "lowest model layer only (a floor on the residual)"
    print(f"  f is {how}")

    valid = in_dom & np.isfinite(obs) & np.isfinite(fr)
    china = valid & (share >= 0.5)
    ncp = china & (lon[None, :] >= NCP["lon"][0]) & (lon[None, :] <= NCP["lon"][1]) \
                & (lat[:, None] >= NCP["lat"][0]) & (lat[:, None] <= NCP["lat"][1])
    mg_no2 = mg * fr

    rep = {"day": args.day, "geoscf": args.geoscf, "geoscf_3d": args.geoscf_3d, "f_method": how,
           "note": ("f is the LOWEST-MODEL-LAYER NO2/(NO+NO2) ratio applied to a whole "
                    "column. f_column > f_surface, because NO is converted aloft and "
                    "downwind, so this OVERSTATES the share of the excess that the "
                    "NOx-vs-NO2 species mismatch explains: ratio_as_NO2 is a LOWER BOUND "
                    "on the true residual, not an upper bound"),
           "f_median_domain": fmed, "masks": {}}
    print(f"\n  {'mask':<7}{'f median':>10}{'f p25':>8}{'f p75':>8}"
          f"{'ratio NOx':>11}{'ratio NO2':>11}{'explained':>11}")
    for nm, m in (("china", china), ("ncp", ncp)):
        s_nox = stats(mg, obs, m)
        s_no2 = stats(mg_no2, obs, m)
        f_in = fr[m]
        r0, r1 = s_nox["ratio_of_means"], s_no2["ratio_of_means"]
        # how much of the excess over 1 the correction removes
        expl = (r0 - r1) / (r0 - 1.0) if r0 > 1.0 else float("nan")
        rep["masks"][nm] = {"n": s_nox["n"],
                            "f_median": float(np.nanmedian(f_in)),
                            "f_p25": float(np.nanpercentile(f_in, 25)),
                            "f_p75": float(np.nanpercentile(f_in, 75)),
                            "ratio_as_NOx": r0, "ratio_as_NO2": r1,
                            "fraction_of_excess_explained": float(expl),
                            "pearson_r_NO2": s_no2["pearson_r"],
                            "spearman_r_NO2": s_no2["spearman_r"],
                            "pearson_r_NOx": s_nox["pearson_r"],
                            "spearman_r_NOx": s_nox["spearman_r"]}
        print(f"  {nm:<7}{np.nanmedian(f_in):>10.3f}{np.nanpercentile(f_in,25):>8.3f}"
              f"{np.nanpercentile(f_in,75):>8.3f}{r0:>11.2f}{r1:>11.2f}{100*expl:>10.0f}%")
    print("\n  pattern statistics are unchanged by a multiplicative field only to the "
          "extent that f is smooth; both are reported in the JSON")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(args.json, "w"), indent=1)
    print(f"  wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
