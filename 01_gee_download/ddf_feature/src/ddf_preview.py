#!/usr/bin/env python
"""YRD preview for the DDf field: raw NO2 column vs DDf, plus source statistics.

The scientific claim being tested is that DDf SHARPENS point sources: the raw
column is smeared downwind of a plant, so the plant cell is not the local peak,
whereas the directional derivative puts the signal back at the source.

Primary metric is a percentile rank, which is sign- and scale-free (important,
because DDf is signed and the raw column is not, so a plain ratio is not
comparable between the two fields): for each plant, take the rank of the plant
cell value within its 100 km x 100 km neighborhood. If DDf sharpens sources, the
plant cell should sit at a HIGHER percentile of its neighborhood in DDf than in
the raw column.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(CINEI_WORK + "/cinei_v2.1/ddf_feature")
PLANTS = Path(CINEI_WORK + "/cinei_v2.1/china_coalplants_124.csv")
NOTES = ROOT / "notes"

# Yangtze River Delta preview box
YRD = dict(lon0=118.0, lon1=123.0, lat0=29.0, lat1=33.5)

NEIGH_KM = 100.0        # neighborhood side for the percentile-rank metric


def _box(lat, lon, b):
    jj = np.where((lat >= b["lat0"]) & (lat <= b["lat1"]))[0]
    ii = np.where((lon >= b["lon0"]) & (lon <= b["lon1"]))[0]
    return jj, ii


def source_stats(field, lat, lon, plants, half_cells):
    """Percentile rank of each plant cell within its neighborhood."""
    ranks = []
    for _, p in plants.iterrows():
        j = int(np.argmin(np.abs(lat - p.latitude)))
        i = int(np.argmin(np.abs(lon - p.longitude)))
        j0, j1 = max(0, j - half_cells), min(lat.size, j + half_cells + 1)
        i0, i1 = max(0, i - half_cells), min(lon.size, i + half_cells + 1)
        nb = field[j0:j1, i0:i1]
        nb = nb[np.isfinite(nb)]
        v = field[j, i]
        if nb.size < 50 or not np.isfinite(v):
            continue
        ranks.append(100.0 * (nb < v).mean())
    return np.array(ranks)


def make_preview(r, ym, tag="monthlymean", figure=True):
    ddf, valid = r["ddf"], r["valid"]
    omega, lat, lon = r["omega"], r["lat"], r["lon"]
    u, v = r["u"], r["v"]

    plants = pd.read_csv(PLANTS)
    # ~100 km neighborhood: 0.05 deg is ~5.5 km in lat, so 100 km ~ 18 cells.
    half = int(round(0.5 * NEIGH_KM / 5.55))

    stats = {}
    dv = ddf[valid]
    stats["valid_fraction"] = float(valid.mean())
    stats["negative_fraction_all_valid"] = float((dv < 0).mean())
    stats["ddf_min"] = float(np.nanmin(dv))
    stats["ddf_max"] = float(np.nanmax(dv))
    stats["ddf_units"] = "mol m-2 s-1"

    # Source sharpening: raw column vs DDf, over the 124 plants.
    # DDf is signed and sources are expected POSITIVE (wind blowing outward from
    # a source gives u.grad(Omega) > 0 downwind of it), so rank the raw DDf.
    rank_no2 = source_stats(omega, lat, lon, plants, half)
    rank_ddf = source_stats(np.where(valid, ddf, np.nan), lat, lon, plants, half)
    n = min(rank_no2.size, rank_ddf.size)
    stats["n_plants_scored"] = int(n)
    stats["plant_pctrank_no2_median"] = float(np.median(rank_no2))
    stats["plant_pctrank_ddf_median"] = float(np.median(rank_ddf))
    stats["plants_sharpened_frac"] = float((rank_ddf[:n] > rank_no2[:n]).mean())
    stats["neighborhood_km"] = NEIGH_KM

    # YRD box stats
    jj, ii = _box(lat, lon, YRD)
    dy = ddf[np.ix_(jj, ii)]
    vy = valid[np.ix_(jj, ii)]
    stats["yrd_negative_fraction"] = float((dy[vy] < 0).mean())

    print(f"\n{'=' * 66}\nDDf preview stats, {ym}\n{'=' * 66}")
    print(f"valid fraction         : {stats['valid_fraction'] * 100:.2f}%")
    print(f"negative cells (all)   : {stats['negative_fraction_all_valid'] * 100:.1f}%")
    print(f"negative cells (YRD)   : {stats['yrd_negative_fraction'] * 100:.1f}%")
    print(f"DDf range              : {stats['ddf_min']:.3e} .. {stats['ddf_max']:.3e}"
          f" {stats['ddf_units']}")
    print(f"\nsource sharpening over {n} coal plants "
          f"({NEIGH_KM:.0f} km neighborhood):")
    print(f"  median percentile rank of plant cell, raw NO2 : "
          f"{stats['plant_pctrank_no2_median']:.1f}")
    print(f"  median percentile rank of plant cell, DDf     : "
          f"{stats['plant_pctrank_ddf_median']:.1f}")
    print(f"  plants where DDf rank > NO2 rank              : "
          f"{stats['plants_sharpened_frac'] * 100:.1f}%")

    # ---- the two agreed success criteria for the daily (gate-4 compliant) run ----
    if tag == "daily":
        neg = stats["negative_fraction_all_valid"] * 100
        c1 = neg > 80.0            # daily regime is ~98% negative by area;
        #                            the monthly-mean dipole regime is ~50%
        c2 = stats["plant_pctrank_ddf_median"] > 96.8   # beat the raw column
        print(f"\n{'-' * 66}\nSUCCESS CRITERIA (daily form)\n{'-' * 66}")
        print(f"  1. negative-cell fraction in the ~98% regime (>80%, not ~50%)")
        print(f"     observed {neg:.1f}%  ->  {'PASS' if c1 else 'FAIL'}")
        print(f"  2. plant percentile rank beats the 96.8 raw-column baseline")
        print(f"     observed {stats['plant_pctrank_ddf_median']:.1f}  ->  "
              f"{'PASS' if c2 else 'FAIL'}")
        print(f"\n  OVERALL: {'PASS' if (c1 and c2) else 'FAIL'}")
        stats["criterion_negfrac_pass"] = bool(c1)
        stats["criterion_plantrank_pass"] = bool(c2)
        stats["overall_pass"] = bool(c1 and c2)
        if "nday" in r:
            nd = r["nday"][valid]
            stats["valid_days_median"] = float(np.median(nd))
            stats["valid_days_min"] = int(nd.min())
            print(f"\n  per-cell valid days: median {np.median(nd):.0f}, "
                  f"min {nd.min()}")

    if not figure:
        return stats

    # ---------------- figure ----------------
    o = omega[np.ix_(jj, ii)]
    d = np.where(vy, dy, np.nan)
    ext = [lon[ii][0], lon[ii][-1], lat[jj][-1], lat[jj][0]]

    inbox = plants[(plants.longitude >= YRD["lon0"]) & (plants.longitude <= YRD["lon1"])
                   & (plants.latitude >= YRD["lat0"]) & (plants.latitude <= YRD["lat1"])]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), constrained_layout=True)

    im0 = axes[0].imshow(o * 1e6, extent=ext, origin="upper", cmap="YlOrRd",
                         vmin=0, vmax=np.nanpercentile(o * 1e6, 99))
    axes[0].set_title(f"Raw TROPOMI tropospheric NO$_2$ column\n"
                      f"{ym[:4]}-{ym[4:]} monthly mean")
    cb0 = fig.colorbar(im0, ax=axes[0], shrink=0.85)
    cb0.set_label(r"$\mu$mol m$^{-2}$")

    lim = np.nanpercentile(np.abs(d), 99)
    im1 = axes[1].imshow(d, extent=ext, origin="upper", cmap="RdBu_r",
                         norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
    axes[1].set_title("DDf = $f\\,\\mathbf{u}\\cdot\\nabla\\Omega + "
                      "\\Omega\\,\\mathbf{u}\\cdot\\nabla f$\n"
                      "(transport-corrected source proxy)")
    cb1 = fig.colorbar(im1, ax=axes[1], shrink=0.85)
    cb1.set_label(r"mol m$^{-2}$ s$^{-1}$")

    # mean wind arrow for the box
    um, vm = np.nanmean(u[np.ix_(jj, ii)]), np.nanmean(v[np.ix_(jj, ii)])

    for ax in axes:
        ax.scatter(inbox.longitude, inbox.latitude, s=55, facecolors="none",
                   edgecolors="lime", linewidths=1.6, label="coal plants")
        ax.set_xlabel("lon"); ax.set_ylabel("lat")
        ax.legend(loc="upper left", fontsize=8)
        ax.quiver(YRD["lon1"] - 0.6, YRD["lat1"] - 0.35, um, vm,
                  color="k", scale=30, width=0.006)
        ax.text(YRD["lon1"] - 0.95, YRD["lat1"] - 0.62,
                f"mean wind\n{np.hypot(um, vm):.1f} m/s", fontsize=7)

    fig.suptitle(
        f"YRD preview, {ym[:4]}-{ym[4:]}  |  DDf negative cells "
        f"{stats['yrd_negative_fraction'] * 100:.0f}%  |  plant percentile rank "
        f"NO2 {stats['plant_pctrank_no2_median']:.0f} -> DDf "
        f"{stats['plant_pctrank_ddf_median']:.0f}"
        + ("\n(PRODUCTION: daily Omega, mean_t[f*u_t.grad(Omega_t)], gate-4 compliant)"
           if tag == "daily" else
           "\n(PREVIEW: monthly-mean Omega, violates gate 4; production needs daily Omega)"),
        fontsize=10)

    out = NOTES / f"ddf_preview_yrd_{ym}_{tag}.png"
    fig.savefig(out, dpi=140)
    print(f"\nfigure -> {out}")
    stats["figure"] = str(out)
    return stats
