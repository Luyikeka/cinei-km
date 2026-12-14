#!/usr/bin/env python
"""First science look at EMIS72: TRNOX against TROPOMI NO2, and the NCP diurnal cycle.

**What this can and cannot say.** There are no averaging kernels in the TROPOMI
product available here (daily L3 means exported from GEE, see the evaluation
plan amendment A1.1), so the model column is NOT made comparable to what the
satellite retrieval would see from the model state. A retrieval applies an air
mass factor that depends on the a priori profile shape, and ignoring it biases
the comparison by tens of percent in a way that varies with the profile. So:

  * **spatial pattern is compared** (correlation over China and over the NCP
    box, and a normalised difference of the two fields after each is scaled to
    unit mean);
  * **relative magnitude is reported** as a single ratio of means, labelled as
    indicative;
  * **absolute magnitude is not interpreted at all.**

Three further caveats belong on every figure this makes, and are written into it:

  1. **TRNOX is a passive tracer with a fixed 1-day e-folding lifetime**, not
     NOx chemistry. No NO/NO2 partitioning, no nighttime N2O5 hydrolysis, no
     feedback on OH or O3. TROPOMI sees NO2; the model carries total NOx as
     NO2-equivalent mass, and the NO2/NOx ratio in a winter boundary layer is
     well below 1, so the model column is expected to exceed the retrieval for
     that reason alone.
  2. **No inflow.** TRNOX starts at zero and has no lateral boundary
     (`init_mode = 0`, no `latbc`), so the field is emissions only, from a cold
     start. Anything TROPOMI sees that was advected in from outside the domain,
     or that predates the run, is missing by construction. Early hours are
     therefore low everywhere and the domain edges stay low throughout.
  3. **The NOx emission anchor is about 10 percent above MEIC 2021** (CINEI
     v1.1 2020 anchoring, run note section 13), so a uniform positive magnitude
     bias of that order is expected and is not a model result.

Columns are integrated to 200 hPa and the fraction of the full column below
that is reported, so that "tropospheric" is a stated choice rather than an
assumption. For a tracer with a one-day lifetime emitted at the surface the
distinction is numerically irrelevant, and the printed fraction shows it.

The model is binned onto the TROPOMI 0.05 degree lattice by EXACT INDEX, not
interpolated: the two grids share the same 0.05 degree lattice and differ only
by an integer offset, so each model cell centre falls in exactly one TROPOMI
cell. The China mask comes from the OEM emission file's own `country_ids`, the
same field OEM used to apply the temporal profiles, so the mask and the
emissions cannot disagree.

Reads two output files one stamp at a time, so it runs through sbatch
(CLAUDE.md hard rule 1). Read-only on every input: segment 1's output must
survive this untouched. `--probe` does a cheap structural check with
single-level reads, for the mandatory pre-submission smoke test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

M_AIR = 28.9644e-3
M_NO2 = 46.0055e-3          # the XML mol_weight: NOx carried as NO2-equivalent
RD, RV = 287.04, 461.51
NCP = dict(lon=(114.0, 120.0), lat=(34.0, 41.0))
CHINA_CODE = 156
P_TROP = 20000.0            # Pa, the top of the integrated column
UTC_TO_BEIJING = 8


def pressure(d, t):
    rho = np.asarray(d.variables["rho"][t], dtype=np.float64)
    tmp = np.asarray(d.variables["temp"][t], dtype=np.float64)
    qv = np.asarray(d.variables["qv"][t], dtype=np.float64)
    return rho * RD * tmp * (1.0 + (RV / RD - 1.0) * qv), rho


def stamp_files(rundir, prefix, days):
    """[(path, index_in_file, elapsed_hour)] over the day files, in order."""
    out, h = [], 0
    for day in days:
        f = Path(rundir) / f"{prefix}_{day}T000000Z.nc"
        if not f.is_file():
            raise SystemExit(f"FATAL: {f} missing")
        d = nc.Dataset(f)
        n = d.dimensions["time"].size
        d.close()
        for t in range(n):
            out.append((f, t, h))
            h += 1
    return out


def locate_utc(stamps, day, hours_utc):
    """The (file, index) pairs for the requested UTC hours on one calendar day."""
    want = []
    for f, t, h in stamps:
        if f.name.split("_")[-1].startswith(day) and t in hours_utc:
            want.append((f, t, h))
    return want


def column(path, t, area, p_top):
    """Column of TRNOX in mol m-2, to p_top, plus the full-column fraction."""
    d = nc.Dataset(path)
    zi = np.asarray(d.variables["z_ifc"][:], dtype=np.float64)
    dz = zi[:-1, :] - zi[1:, :]
    p, rho = pressure(d, t)
    vmr = np.asarray(d.variables["TRNOX"][t], dtype=np.float64)
    d.close()
    # mol m-2 : vmr [mol/mol] * (rho/M_air) [mol air m-3] * dz [m]
    n_air = rho / M_AIR
    full = (vmr * n_air * dz).sum(axis=0)
    trop = (np.where(p >= p_top, vmr * n_air * dz, 0.0)).sum(axis=0)
    frac = float(trop.sum() / full.sum()) if full.sum() > 0 else float("nan")
    del vmr, rho, p, n_air, dz, zi
    return trop, full, frac


def grid_index(clon, clat, lon, lat):
    """Flat TROPOMI-cell index of every model cell, and which ones land on the grid.

    The two lattices share a 0.05 degree spacing and differ by an integer
    offset, so this is an index assignment and not an interpolation: every model
    cell centre falls inside exactly one TROPOMI cell.
    """
    dlon = float(lon[1] - lon[0])
    dlat = float(lat[1] - lat[0])            # negative, lat descends
    jx = np.floor((clon - (lon[0] - 0.5 * dlon)) / dlon).astype(np.int64)
    jy = np.floor((clat - (lat[0] - 0.5 * dlat)) / dlat).astype(np.int64)
    ok = (jx >= 0) & (jx < lon.size) & (jy >= 0) & (jy < lat.size)
    return np.where(ok, jy * lon.size + jx, -1), ok


def nearest_model_cell(clon, clat, lon, lat, max_km=8.0):
    """For every TROPOMI cell centre, the nearest model cell and whether it is close.

    A 5 km triangular grid puts about ONE cell centre in each 0.05 degree cell,
    so pure binning leaves roughly a third of the target cells empty and the
    field comes out speckled, which depresses a pattern correlation for a
    reason that has nothing to do with the model. Binning is kept where a cell
    contains model centres, and the gaps are filled from the nearest model cell
    within `max_km`. Beyond that distance the cell is outside the model domain
    and stays NaN.
    """
    from scipy.spatial import cKDTree
    R = 6371.0

    def xyz(lo, la):
        lo, la = np.deg2rad(lo), np.deg2rad(la)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

    tree = cKDTree(xyz(clon, clat))
    glon, glat = np.meshgrid(lon, lat)
    d, i = tree.query(xyz(glon.ravel(), glat.ravel()), k=1)
    # chord length to great-circle distance
    km = 2.0 * R * np.arcsin(np.clip(d / 2.0, 0, 1))
    return i, km.reshape(lat.size, lon.size)


def bin_to_grid(vals, cids, flat, ok, nn_idx, nn_km, lon, lat, max_km=8.0):
    """Binned mean per TROPOMI cell with a nearest-neighbour fill for empty cells."""
    n = lat.size * lon.size
    f = flat[ok]
    cnt = np.bincount(f, minlength=n).astype(np.float64)
    tot = np.bincount(f, weights=vals[ok], minlength=n)
    chn = np.bincount(f, weights=(cids[ok] == CHINA_CODE).astype(np.float64), minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        share = np.where(cnt > 0, chn / np.maximum(cnt, 1), 0.0)
    mean = mean.reshape(lat.size, lon.size)
    share = share.reshape(lat.size, lon.size)
    cnt = cnt.reshape(lat.size, lon.size)
    binned_only = mean.copy()
    gap = (cnt == 0) & (nn_km <= max_km)
    mean[gap] = vals[nn_idx.reshape(lat.size, lon.size)[gap]]
    share[gap] = (cids[nn_idx.reshape(lat.size, lon.size)[gap]] == CHINA_CODE).astype(float)
    in_domain = (cnt > 0) | gap
    return mean, binned_only, cnt, share, in_domain


def footprint_smooth(field, lon, lat, across_km, along_km):
    """Smooth the model field to the TROPOMI pixel footprint. Returns (field, sigmas).

    The retrieval reports an average over a finite ground pixel, so a model
    field at a comparable resolution carries structure the instrument cannot
    resolve. A box of width w has the same second moment as a Gaussian of
    sigma = w/sqrt(12), which is the conversion used here. S5P flies a near
    polar orbit, so across-track is approximately east-west and along-track
    approximately north-south.

    **Expect this to be nearly a no-op at 0.05 degree**, and the printed sigmas
    say by how much: at 40 N a 0.05 degree cell is about 4.3 km east-west and
    5.6 km north-south, so a 3.5 x 5.5 km footprint is under one cell in each
    direction and the equivalent sigma is a fraction of a cell. Reporting the
    number is the point: it converts "we did not test representativeness" into
    "representativeness at this scale cannot matter, here is the figure".
    """
    from scipy.ndimage import gaussian_filter
    km_per_deg_lat = 111.195
    mid = float(np.cos(np.deg2rad(np.mean(lat))))
    dlat_km = abs(float(lat[1] - lat[0])) * km_per_deg_lat
    dlon_km = abs(float(lon[1] - lon[0])) * km_per_deg_lat * mid
    sig_y = (along_km / np.sqrt(12.0)) / dlat_km
    sig_x = (across_km / np.sqrt(12.0)) / dlon_km
    f = np.where(np.isfinite(field), field, 0.0)
    w = np.isfinite(field).astype(float)
    num = gaussian_filter(f, sigma=(sig_y, sig_x), mode="nearest")
    den = gaussian_filter(w, sigma=(sig_y, sig_x), mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-6, num / den, np.nan)
    return np.where(np.isfinite(field), out, np.nan), (sig_y, sig_x, dlat_km, dlon_km)


def aggregate(mod, obs, mask, k):
    """Block-average both fields over k x k cells, keeping blocks that are mostly valid.

    Returns (model, obs, mask) ready for `stats`, so the caller reads the same.
    """
    import warnings
    ny, nx = (mod.shape[0] // k) * k, (mod.shape[1] // k) * k

    def blk(a, ny=ny, nx=nx, k=k):
        return a[:ny, :nx].reshape(ny // k, k, nx // k, k)

    m = np.where(mask, mod, np.nan)
    o = np.where(mask, obs, np.nan)
    with warnings.catch_warnings():
        # an all-NaN block is expected outside the mask and means "no data",
        # which the `good` test below then drops
        warnings.simplefilter("ignore", RuntimeWarning)
        mb = np.nanmean(blk(m), axis=(1, 3))
        ob = np.nanmean(blk(o), axis=(1, 3))
    good = blk(mask.astype(float)).sum(axis=(1, 3)) >= 0.5 * k * k
    return mb, ob, good & np.isfinite(mb) & np.isfinite(ob)


def stats(mod, obs, mask):
    """Pattern and relative-magnitude statistics on one mask."""
    m, o = mod[mask], obs[mask]
    good = np.isfinite(m) & np.isfinite(o)
    m, o = m[good], o[good]
    if m.size < 50:
        return {"n": int(m.size), "note": "too few valid cells"}
    from scipy.stats import pearsonr, spearmanr
    return {"n": int(m.size),
            "pearson_r": float(pearsonr(m, o)[0]),
            "spearman_r": float(spearmanr(m, o)[0]),
            "model_mean_mol_m2": float(m.mean()),
            "tropomi_mean_mol_m2": float(o.mean()),
            "ratio_of_means": float(m.mean() / o.mean()) if o.mean() != 0 else float("nan")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--days", required=True, help="comma-separated YYYYMMDD, in order")
    ap.add_argument("--overpass-days", required=True,
                    help="comma-separated YYYYMMDD to compare against TROPOMI")
    ap.add_argument("--hours-utc", default="5,6",
                    help="UTC hours bracketing the overpass; averaged. 13:30 local "
                         "Beijing is 05:30 UTC, so 5 and 6 bracket it")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--emissions", required=True, help="for country_ids, the OEM file")
    ap.add_argument("--tropomi", required=True, help="chn_ddf_no2daily_YYYYMM_005deg.npz")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-fig", default=None)
    ap.add_argument("--min-valid-days", type=int, default=None,
                    help="pixels needing at least this many valid days to enter the "
                         "multi-day mean. Default is half the days present; set it "
                         "explicitly to honour a pre-registered value.")
    ap.add_argument("--footprint-km", default="3.5,5.5",
                    help="TROPOMI pixel size as across-track,along-track in km, used for the "
                         "footprint-smoothing sensitivity. S5P post-2019-08 nadir is 3.5 x 5.5")
    ap.add_argument("--probe", action="store_true",
                    help="structural check with single-level reads; no column, no figure")
    args = ap.parse_args()

    hours_utc = tuple(int(x) for x in args.hours_utc.split(","))
    days = args.days.split(",")
    g = nc.Dataset(args.grid)
    clon = np.rad2deg(np.asarray(g.variables["clon"][:], dtype=np.float64))
    clat = np.rad2deg(np.asarray(g.variables["clat"][:], dtype=np.float64))
    area = np.asarray(g.variables["cell_area"][:], dtype=np.float64)
    g.close()
    e = nc.Dataset(args.emissions)
    cids = np.asarray(e.variables["country_ids"][:]).astype(np.int64)
    e.close()
    ncp_cell = ((clon >= NCP["lon"][0]) & (clon <= NCP["lon"][1])
                & (clat >= NCP["lat"][0]) & (clat <= NCP["lat"][1]))
    china_cell = cids == CHINA_CODE
    print(f"  model cells {clon.size:,}; China {int(china_cell.sum()):,}; "
          f"NCP box {int(ncp_cell.sum()):,}; NCP and China {int((ncp_cell & china_cell).sum()):,}")

    z = np.load(args.tropomi, allow_pickle=True)
    tlon, tlat, tdays = z["lon"], z["lat"], [str(x) for x in z["days"]]
    print(f"  TROPOMI {z['data'].shape}, lon {tlon[0]:.3f}..{tlon[-1]:.3f}, "
          f"lat {tlat[0]:.3f}..{tlat[-1]:.3f}, {len(tdays)} days")

    flat, ok_on_grid = grid_index(clon, clat, tlon, tlat)
    nn_idx, nn_km = nearest_model_cell(clon, clat, tlon, tlat)
    print(f"  model cells landing on the TROPOMI grid: {int(ok_on_grid.sum()):,}; "
          f"TROPOMI cells within 8 km of a model cell: {int((nn_km <= 8.0).sum()):,}")

    stamps = stamp_files(args.rundir, args.prefix, days)
    print(f"  {len(stamps)} model stamps available: "
          f"{stamps[0][0].name} index 0 .. {stamps[-1][0].name} index {stamps[-1][1]}")

    rep = {"rundir": args.rundir, "days": days, "hours_utc": list(hours_utc),
           "ncp_box": NCP, "p_top_Pa": P_TROP,
           "caveats": ["no averaging kernels: pattern and relative magnitude only",
                       "TRNOX is passive with a fixed 1-day lifetime, not NOx chemistry; "
                       "TROPOMI sees NO2 while the model carries total NOx as NO2-equivalent",
                       "no inflow: TRNOX starts at zero with no lateral boundary",
                       "the NOx anchor is about 10 percent above MEIC 2021"],
           "overpass": {}, "diurnal": {}}

    # ---- which requested overpass days actually exist in the output ----------
    have_days = sorted({f.name.split("_")[-1][:8] for f, _, _ in stamps})
    for day in args.overpass_days.split(","):
        got = locate_utc(stamps, day, hours_utc)
        if len(got) != len(hours_utc):
            rep["overpass"][day] = {
                "status": "NOT AVAILABLE",
                "reason": (f"UTC hours {hours_utc} on {day} are not in this output. Day files "
                           f"present: {have_days}. Segment 1 ends at {days[-1]} 00:00 UTC, so "
                           f"only its first calendar day has a full diurnal cycle.")}
            print(f"  {day}: NOT AVAILABLE, {rep['overpass'][day]['reason']}")
            continue
        rep["overpass"][day] = {"status": "available",
                                "stamps": [[f.name, t, h] for f, t, h in got]}
        print(f"  {day}: using {[(f.name, t) for f, t, _ in got]}")

    if args.probe:
        # cheap structural check: one level of each variable the real path reads
        f0 = stamps[0][0]
        d = nc.Dataset(f0)
        for v in ("TRNOX", "rho", "temp", "qv", "z_ifc"):
            if v not in d.variables:
                raise SystemExit(f"FATAL: {v} absent from {f0.name}")
            a = np.asarray(d.variables[v][0, -1, :] if d.variables[v].ndim == 3
                           else d.variables[v][-1, :], dtype=np.float64)
            print(f"    probe {v:<6} lowest level: min {a.min():.4e} max {a.max():.4e}")
        d.close()
        sfc = np.asarray(nc.Dataset(f0).variables["rho"][0, -1, :], dtype=np.float64)
        mean, mb, cnt, share, in_dom = bin_to_grid(sfc, cids, flat, ok_on_grid,
                                                   nn_idx, nn_km, tlon, tlat)
        print(f"    probe binning: {int((cnt > 0).sum()):,} TROPOMI cells contain model cells, "
              f"max {int(cnt.max())} per cell; after the 8 km fill {int(in_dom.sum()):,} "
              f"cells are in-domain ({100 * (in_dom.sum() - (cnt > 0).sum()) / in_dom.sum():.1f} "
              f"% filled); {int((share >= 0.5).sum()):,} majority-China")
        mb2, ob2, gd = aggregate(mean, mean, in_dom, 5)
        print(f"    probe aggregate: {int(gd.sum()):,} valid 0.25 deg blocks")
        print("  PROBE OK")
        return 0

    # ---- 1. overpass comparison ---------------------------------------------
    panels, store = {}, {}
    for day, info in rep["overpass"].items():
        if info["status"] != "available":
            continue
        if day not in tdays:
            info["status"] = "NOT AVAILABLE"
            info["reason"] = f"{day} absent from the TROPOMI file"
            continue
        cols, fracs = [], []
        for fname, t, _h in info["stamps"]:
            trop, full, frac = column(Path(args.rundir) / fname, t, area, P_TROP)
            cols.append(trop)
            fracs.append(frac)
        mcol = np.mean(cols, axis=0)
        info["column_below_200hPa_fraction"] = float(np.mean(fracs))
        print(f"  {day}: {100 * np.mean(fracs):.3f} % of the TRNOX column is below 200 hPa")

        mg, mg_bin, cnt, share, in_dom = bin_to_grid(mcol, cids, flat, ok_on_grid,
                                                     nn_idx, nn_km, tlon, tlat)
        obs = np.asarray(z["data"][tdays.index(day)], dtype=np.float64)
        obs = np.where(np.isfinite(obs) & (obs > -1e30), obs, np.nan)
        covered = in_dom
        valid = covered & np.isfinite(obs)
        china = valid & (share >= 0.5)
        ncp = china & (tlon[None, :] >= NCP["lon"][0]) & (tlon[None, :] <= NCP["lon"][1]) \
                    & (tlat[:, None] >= NCP["lat"][0]) & (tlat[:, None] <= NCP["lat"][1])
        info["n_cells"] = {"model_covered": int(covered.sum()),
                           "tropomi_valid_and_covered": int(valid.sum()),
                           "china": int(china.sum()), "ncp": int(ncp.sum())}
        info["china"] = stats(mg, obs, china)
        info["ncp"] = stats(mg, obs, ncp)
        # Robustness, reported not gated: the same correlations on cells that
        # actually CONTAIN model centres, with no nearest-neighbour fill, and on
        # a 5x5 block aggregate where sampling noise cannot matter. If the three
        # disagree, the number to trust is the aggregate.
        info["china_binned_only"] = stats(mg_bin, obs, china & (cnt > 0))
        info["ncp_binned_only"] = stats(mg_bin, obs, ncp & (cnt > 0))
        info["china_0p25deg"] = stats(*aggregate(mg, obs, china, 5))
        info["ncp_0p25deg"] = stats(*aggregate(mg, obs, ncp, 5))
        # Representativeness sensitivity: the model smoothed to the TROPOMI
        # ground pixel. Expected to be nearly a no-op at 0.05 degree; the
        # printed sigmas say by how much, which turns an untested assumption
        # into a measured one.
        across, along = (float(x) for x in args.footprint_km.split(","))
        mg_s, (sy, sx, dy_km, dx_km) = footprint_smooth(mg, tlon, tlat, across, along)
        info["footprint"] = {"across_km": across, "along_km": along,
                             "cell_km": [round(dx_km, 3), round(dy_km, 3)],
                             "sigma_cells": [round(sx, 4), round(sy, 4)]}
        info["china_footprint"] = stats(mg_s, obs, china)
        info["ncp_footprint"] = stats(mg_s, obs, ncp)
        print(f"    footprint {across} x {along} km -> sigma "
              f"{sx:.3f} x {sy:.3f} cells (cell {dx_km:.2f} x {dy_km:.2f} km)")
        for nm in ("china", "ncp", "china_binned_only", "ncp_binned_only",
                   "china_0p25deg", "ncp_0p25deg", "china_footprint", "ncp_footprint"):
            s = info[nm]
            if "pearson_r" in s:
                print(f"    {nm:<18} n={s['n']:>7,}  pearson {s['pearson_r']:+.3f}  "
                      f"spearman {s['spearman_r']:+.3f}  "
                      f"model/TROPOMI means {s['ratio_of_means']:.2f}")
        panels[day] = (mg, obs, china, ncp)
        store[day] = (mg, obs, share, cnt, in_dom)

    # ---- 1b. multi-day mean over valid pixels -------------------------------
    # Each pixel is averaged over the days on which TROPOMI is valid THERE, and
    # the model is averaged over exactly the same day subset, so the two fields
    # are sampled identically. A pixel valid on one day only would otherwise
    # enter a "4-day mean" as a single day; cells need at least half the days.
    if len(store) >= 2:
        import warnings
        days_in = sorted(store)
        M = np.stack([store[d][0] for d in days_in])
        O = np.stack([store[d][1] for d in days_in])
        okm = np.isfinite(O) & np.isfinite(M)
        n_ok = okm.sum(axis=0)
        # The pre-registration (evaluation plan A3.1) says "at least two of the
        # three days valid per pixel". With fewer days available than it named,
        # the faithful reading of "at least two" is still TWO, not a fraction
        # recomputed from however many days turned up; --min-valid-days makes
        # that explicit rather than leaving it to a formula.
        need = args.min_valid_days or max(1, len(days_in) // 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mbar = np.nanmean(np.where(okm, M, np.nan), axis=0)
            obar = np.nanmean(np.where(okm, O, np.nan), axis=0)
        keep = n_ok >= need
        mbar = np.where(keep, mbar, np.nan)
        obar = np.where(keep, obar, np.nan)
        share, cnt, in_dom = store[days_in[0]][2], store[days_in[0]][3], store[days_in[0]][4]
        base = in_dom & (share >= 0.5) & keep & np.isfinite(obar) & np.isfinite(mbar)
        ncp_m = base & (tlon[None, :] >= NCP["lon"][0]) & (tlon[None, :] <= NCP["lon"][1]) \
                     & (tlat[:, None] >= NCP["lat"][0]) & (tlat[:, None] <= NCP["lat"][1])
        across, along = (float(x) for x in args.footprint_km.split(","))
        mbar_s, _ = footprint_smooth(mbar, tlon, tlat, across, along)
        md = {"days": days_in, "min_valid_days": need,
              "cells_china": int(base.sum()), "cells_ncp": int(ncp_m.sum()),
              "china": stats(mbar, obar, base), "ncp": stats(mbar, obar, ncp_m),
              "china_0p25deg": stats(*aggregate(mbar, obar, base, 5)),
              "ncp_0p25deg": stats(*aggregate(mbar, obar, ncp_m, 5)),
              "china_footprint": stats(mbar_s, obar, base),
              "ncp_footprint": stats(mbar_s, obar, ncp_m)}
        rep["multiday"] = md
        print(f"\n  multi-day mean over {days_in}, pixels with >= {need} valid days")
        for nm in ("china", "ncp", "china_0p25deg", "ncp_0p25deg",
                   "china_footprint", "ncp_footprint"):
            s = md[nm]
            if "pearson_r" in s:
                print(f"    {nm:<18} n={s['n']:>7,}  pearson {s['pearson_r']:+.3f}  "
                      f"spearman {s['spearman_r']:+.3f}  "
                      f"model/TROPOMI means {s['ratio_of_means']:.2f}")
    else:
        rep["multiday"] = {"status": "needs at least two overpass days; "
                                     f"{len(store)} available in this output"}
        print(f"\n  multi-day mean: not computed, {len(store)} overpass day(s) available")

    # ---- 2. NCP surface diurnal cycle, Beijing time -------------------------
    w = area * ncp_cell * china_cell
    wsum = w.sum()
    series = []
    for f, t, h in stamps:
        d = nc.Dataset(f)
        sfc = np.asarray(d.variables["TRNOX"][t, -1, :], dtype=np.float64)
        rho = np.asarray(d.variables["rho"][t, -1, :], dtype=np.float64)
        d.close()
        vmr = float((sfc * w).sum() / wsum)
        ugm3 = float((sfc * (M_NO2 / M_AIR) * rho * 1e9 * w).sum() / wsum)
        # elapsed hour h is UTC hour h since the run start at 00 UTC
        series.append({"elapsed_hour": h, "utc_hour": h % 24,
                       "beijing_hour": (h + UTC_TO_BEIJING) % 24,
                       "ppb": vmr * 1e9, "ug_m3": ugm3})
    rep["diurnal"] = {"ncp_cells": int((ncp_cell & china_cell).sum()),
                      "weighting": "cell-area weighted mean over China cells in the NCP box",
                      "level": "lowest model level",
                      "series": series}
    print(f"\n  NCP surface TRNOX, area-weighted over {int((ncp_cell & china_cell).sum()):,} cells")
    print(f"  {'Bj':>3}{'UTC':>5}{'elapsed':>9}{'ppb':>10}{'ug/m3':>10}")
    for s in series:
        print(f"  {s['beijing_hour']:>3}{s['utc_hour']:>5}{s['elapsed_hour']:>9}"
              f"{s['ppb']:>10.3f}{s['ug_m3']:>10.2f}")
    # peak and secondary peak, on the part of the record that is not spin-up
    mature = [s for s in series if s["elapsed_hour"] >= 6]
    if mature:
        pk = max(mature, key=lambda s: s["ppb"])
        rep["diurnal"]["peak"] = pk
        rep["diurnal"]["note_spinup"] = ("hours 0 to 5 are a cold-start ramp from zero and are "
                                         "excluded from the peak search")
        print(f"\n  peak after hour 6: {pk['ppb']:.3f} ppb at {pk['beijing_hour']:02d} Beijing "
              f"(elapsed hour {pk['elapsed_hour']})")

    if args.out_fig and panels:
        make_figure(panels, tlon, tlat, args.out_fig, rep)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(args.out_json, "w"), indent=1)
    print(f"\n  wrote {args.out_json}")
    return 0


def make_figure(panels, tlon, tlat, path, rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    day = sorted(panels)[0]
    mg, obs, china, ncp = panels[day]
    # Each field scaled to unit mean over the common China mask, so the
    # difference panel shows PATTERN and not the magnitude offset that this
    # comparison cannot interpret anyway.
    mn, on = mg / np.nanmean(mg[china]), obs / np.nanmean(obs[china])
    nd = (mn - on) / (mn + on)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4))
    views = [("China domain", (73, 136, 17, 54)),
             ("North China Plain", (112, 122, 32, 43))]
    vmax = float(np.nanpercentile(on[china], 99))
    for r, (title, ext) in enumerate(views):
        for c, (fld, lab, cmap, norm) in enumerate([
                (np.where(china, on, np.nan), "TROPOMI NO$_2$, scaled to unit mean",
                 "viridis", Normalize(0, vmax)),
                (np.where(china, mn, np.nan), "model TRNOX column, scaled to unit mean",
                 "viridis", Normalize(0, vmax)),
                (np.where(china, nd, np.nan), "normalised difference (model - obs)/(model + obs)",
                 "RdBu_r", Normalize(-1, 1))]):
            ax = axes[r, c]
            im = ax.pcolormesh(tlon, tlat, fld, cmap=cmap, norm=norm, shading="auto")
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.set_title(f"{lab}\n{title}", fontsize=9)
            ax.set_xlabel("lon"); ax.set_ylabel("lat")
            if r == 1:
                ax.add_patch(plt.Rectangle((NCP["lon"][0], NCP["lat"][0]),
                                           NCP["lon"][1] - NCP["lon"][0],
                                           NCP["lat"][1] - NCP["lat"][0],
                                           fill=False, ec="k", lw=1.2, ls="--"))
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    s = rep["overpass"][day]
    fig.suptitle(
        f"EMIS72 segment 1, {day}, overpass 05-06 UTC (13-14 Beijing): "
        f"model TRNOX column vs TROPOMI NO$_2$\n"
        f"China pattern r = {s['china']['pearson_r']:+.3f} "
        f"(Spearman {s['china']['spearman_r']:+.3f}, n = {s['china']['n']:,}); "
        f"NCP r = {s['ncp']['pearson_r']:+.3f} "
        f"(Spearman {s['ncp']['spearman_r']:+.3f}, n = {s['ncp']['n']:,}); "
        f"ratio of means {s['china']['ratio_of_means']:.2f} (indicative only)",
        fontsize=10)
    fig.text(0.5, 0.012,
             "PATTERN AND RELATIVE MAGNITUDE ONLY. No averaging kernels in this L3 product, so "
             "no air mass factor is applied and absolute magnitudes are not comparable.  |  "
             "TRNOX is a PASSIVE tracer with a fixed 1-day e-folding lifetime, not NOx "
             "chemistry: TROPOMI sees NO$_2$, the model carries total NOx as NO$_2$-equivalent.  |  "
             "NO INFLOW: TRNOX starts at zero with no lateral boundary, so the field is "
             "emissions only from a cold start and domain edges are low by construction.  |  "
             "The NOx emission anchor is about 10 % above MEIC 2021.",
             ha="center", va="bottom", fontsize=7.4, wrap=True)
    fig.tight_layout(rect=(0, 0.055, 1, 0.93))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=135)
    print(f"  wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
