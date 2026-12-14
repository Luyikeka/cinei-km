#!/usr/bin/env python
"""DDf: transport-corrected satellite NOx source proxy (Step 1).

    DDf = f * (u . grad(Omega))  +  Omega * (u . grad(f))                [mol m-2 s-1]

    Omega = TROPOMI tropospheric NO2 column          [mol m-2], 0.05 deg
    f     = NOx/NO2 = (NO + NO2)/NO2 from GEOS-CF    [dimensionless], 0.25 deg
    u     = (u500, v500), the 500 m AGL ERA5 wind    [m s-1], 0.25 deg

Following Sun (2022) and Chen et al. (2026, ESSD). We compute ONLY the estimator:
no chemical lifetime term and no topography term are fitted, because CINEI
anchors absolute magnitude to MEIC and only the relative spatial pattern is
needed (see CLAUDE.md).

DECISIONS honored here:
  - Winds and f are bilinearly interpolated 0.25 -> 0.05 FIRST. Omega is never
    coarsened; all gradients are taken on the native 0.05 column field.
  - Second-order central differences, with proper spherical metric factors
    (dx shrinks as cos(lat)).
  - The output domain is defined ONE CELL INSIDE the smallest input extent, so
    the central differences never reach past an edge and produce NaN.
  - Outside the valid domain the field is ZERO-FILLED, and a companion validity
    mask records where the value is real. This matches the fill convention
    adopted for the Chen feature.

KNOWN LIMITATION (validation gate 4). Omega here is a MONTHLY MEAN column,
because that is what the GEE export produces, so this computes
    f_bar * u_bar . grad(Omega_bar)
rather than the time-mean of the daily product,
    mean_t[ f_t * u_t . grad(Omega_t) ].
Those differ by the wind-column covariance, which is exactly the transport
signal the estimator is built on, so the monthly-mean form systematically
understates it. CLAUDE.md gate 4 explicitly forbids monthly-mean wind times
monthly-mean NO2 for the production field. This module is written per-time-slice
(see ddf_estimator) so it is already correct for daily inputs; the production
run needs DAILY Omega exports. Use --preview only for the YRD sanity figure.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(CINEI_WORK + "/cinei_v2.1/ddf_feature")
GEE_NPZ = ROOT / "outputs/gee_npz"
GEOSCF = ROOT / "data/geoscf"
WIND = ROOT / "outputs/era5_wind"
PLANTS = Path(CINEI_WORK + "/cinei_v2.1/china_coalplants_124.csv")
OUT = ROOT / "outputs/ddf"

R_EARTH = 6371000.0          # m
DEG = np.pi / 180.0


# -----------------------------------------------------------------------------
# Core estimator: works on ONE time slice, all fields already on the 0.05 grid
# -----------------------------------------------------------------------------
def central_diff(field, lat, dlon_deg, dlat_deg):
    """Second-order central differences on a lat/lon grid, in per-meter units.

    `field` is (nlat, nlon) with lat DESCENDING (north-up, like features_005).
    Returns (d/dx eastward, d/dy northward). Edges are NaN: the caller trims.
    """
    ny, nx = field.shape
    dx = R_EARTH * np.cos(lat * DEG) * (dlon_deg * DEG)     # (ny,), shrinks poleward
    dy = R_EARTH * (dlat_deg * DEG)                          # scalar

    ddx = np.full_like(field, np.nan)
    ddy = np.full_like(field, np.nan)

    ddx[:, 1:-1] = (field[:, 2:] - field[:, :-2]) / (2.0 * dx[:, None])
    # lat descends with row index, so north is j-1 and the northward derivative
    # is (row_above - row_below), NOT the other way round.
    ddy[1:-1, :] = (field[:-2, :] - field[2:, :]) / (2.0 * dy)
    return ddx, ddy


def ddf_estimator(omega, f, u, v, lat, dlon_deg, dlat_deg):
    """DDf = f*(u.grad Omega) + Omega*(u.grad f), one time slice, all on 0.05."""
    dOdx, dOdy = central_diff(omega, lat, dlon_deg, dlat_deg)
    dfdx, dfdy = central_diff(f, lat, dlon_deg, dlat_deg)
    adv_omega = u * dOdx + v * dOdy                # [mol m-2 s-1]
    adv_f = u * dfdx + v * dfdy                    # [s-1]
    return f * adv_omega + omega * adv_f


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------
def load_omega(ym):
    """TROPOMI monthly-mean column on the 0.05 grid (lat descending)."""
    z = np.load(GEE_NPZ / f"chn_ddf_no2_{ym}_005deg.npz")
    return z["data"].astype(np.float64), z["lat"], z["lon"]


def load_omega_daily(ym):
    """TROPOMI DAILY columns, (nday, nlat, nlon) on 0.05, NaN where no retrieval.

    Band names are YYYYMMDD, so `days` comes back as a list of those strings in
    file order and is matched against the wind files by date."""
    z = np.load(GEE_NPZ / f"chn_ddf_no2daily_{ym}_005deg.npz")
    return (z["data"].astype(np.float64), [str(d) for d in z["days"]],
            z["lat"], z["lon"])


def load_wind_daily(ym):
    """Per-day overpass-hour (05, 06 UTC) 500 m AGL wind, 0.25 deg.

    Returns {'YYYYMMDD': (u, v)}, each the mean of that day's two overpass hours.
    """
    year = ym[:4]
    out = {}
    for fp in sorted((WIND / year).glob(f"era5_ddfwind_{ym[:4]}-{ym[4:6]}-*.nc")):
        ds = xr.open_dataset(fp)
        key = fp.stem.split("_")[-1].replace("-", "")      # 2019-07-15 -> 20190715
        out[key] = (ds["u500"].mean("time").values.astype(np.float64),
                    ds["v500"].mean("time").values.astype(np.float64),
                    ds.lat.values, ds.lon.values)
    return out


def load_f_025(ym):
    """f = (no+no2)/no2 from GEOS-CF, monthly mean, native 0.25 (lat ascending)."""
    ds = xr.open_dataset(GEOSCF / f"geoscf_no_no2_{ym}.nc")
    no = ds["no"].mean("time").values.astype(np.float64)
    no2 = ds["no2"].mean("time").values.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (no + no2) / no2
    return f, ds.lat.values, ds.lon.values


def load_wind_025(ym):
    """Monthly mean of the overpass-hour (05, 06 UTC) 500 m AGL wind, 0.25 deg.

    NOTE the gate-4 limitation in the module docstring: pairing this monthly-mean
    wind with a monthly-mean column is a PREVIEW-only construction."""
    year = ym[:4]
    files = sorted((WIND / year).glob(
        f"era5_ddfwind_{ym[:4]}-{ym[4:6]}-*.nc"))
    if not files:
        raise FileNotFoundError(f"no wind files for {ym} under {WIND / year}")
    ds = xr.open_mfdataset(files, combine="by_coords")
    u = ds["u500"].mean("time").values.astype(np.float64)
    v = ds["v500"].mean("time").values.astype(np.float64)
    return u, v, ds.lat.values, ds.lon.values, len(files)


def bilinear_to_005(field, src_lat, src_lon, dst_lat, dst_lon):
    """Bilinear 0.25 -> 0.05. Outside the source extent -> NaN (not extrapolated),
    which is what forces the one-cell-inside output domain."""
    asc = src_lat[1] > src_lat[0]
    lat_src = src_lat if asc else src_lat[::-1]
    fld = field if asc else field[::-1, :]
    itp = RegularGridInterpolator(
        (lat_src, src_lon), fld,
        method="linear", bounds_error=False, fill_value=np.nan)
    LAT, LON = np.meshgrid(dst_lat, dst_lon, indexing="ij")
    return itp(np.stack([LAT.ravel(), LON.ravel()], axis=-1)).reshape(LAT.shape)


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------
def compute_ddf(ym, verbose=True):
    omega, lat, lon = load_omega(ym)
    dlon = float(np.round(np.diff(lon).mean(), 6))
    dlat = float(np.round(np.abs(np.diff(lat)).mean(), 6))

    f25, flat, flon = load_f_025(ym)
    u25, v25, wlat, wlon, ndays = load_wind_025(ym)

    if verbose:
        print(f"omega : {omega.shape} on 0.05, lat {lat[0]:.3f}..{lat[-1]:.3f}, "
              f"lon {lon[0]:.3f}..{lon[-1]:.3f}")
        print(f"f     : {f25.shape} on 0.25  (GEOS-CF monthly mean)")
        print(f"wind  : {u25.shape} on 0.25  (mean of {ndays} days x 2 overpass hours)")

    f = bilinear_to_005(f25, flat, flon, lat, lon)
    u = bilinear_to_005(u25, wlat, wlon, lat, lon)
    v = bilinear_to_005(v25, wlat, wlon, lat, lon)

    ddf = ddf_estimator(omega, f, u, v, lat, dlon, dlat)

    # Validity: everything finite. The bilinear NaN halo (0.05 centers that fall
    # outside the 0.25 node extent) plus the central-difference edge NaNs
    # together ARE the "one cell inside the smallest input extent" rule.
    valid = np.isfinite(ddf)
    ddf_filled = np.where(valid, ddf, 0.0)

    if verbose:
        print(f"\nvalid DDf cells: {valid.sum():,} / {valid.size:,} "
              f"({100 * valid.mean():.1f}%)")
        print(f"DDf range      : {np.nanmin(ddf):.3e} .. {np.nanmax(ddf):.3e} "
              f"mol m-2 s-1")
        print(f"negative cells : {100 * (ddf[valid] < 0).mean():.1f}% of valid")

    return dict(ddf=ddf, ddf_filled=ddf_filled, valid=valid, omega=omega,
                f=f, u=u, v=v, lat=lat, lon=lon)


def compute_ddf_daily(ym, min_days=5, verbose=True):
    """PRODUCTION form: mean_t [ f * u_t . grad(Omega_t) ], gate-4 compliant.

    Each day is a full, independent DDf evaluation using THAT day's column and
    THAT day's overpass wind. Only then do we average over time. This preserves
    the wind-column covariance that the monthly-mean form destroys.

    Per-cell valid-day tracking: a cell that is cloud-masked on a given day is
    NaN in that day's DDf and is simply skipped for that cell. The time mean is
    taken over each cell's own valid days (nansum / count), NOT over a fixed
    denominator, so a cloudy cell is noisier but not biased toward zero. Cells
    with fewer than `min_days` valid days are marked invalid.

    f is the GEOS-CF monthly mean. That is a deliberate asymmetry: f is a smooth,
    slowly varying chemical ratio (1.1-2.0), not a transported field, so it
    carries almost no day-to-day covariance with the wind. Omega and u are the
    two fields whose covariance matters, and both are daily here.
    """
    om_d, days, lat, lon = load_omega_daily(ym)
    dlon = float(np.round(np.diff(lon).mean(), 6))
    dlat = float(np.round(np.abs(np.diff(lat)).mean(), 6))

    f25, flat, flon = load_f_025(ym)
    f = bilinear_to_005(f25, flat, flon, lat, lon)
    winds = load_wind_daily(ym)

    if verbose:
        print(f"omega : {om_d.shape} daily on 0.05, {len(days)} bands "
              f"({days[0]}..{days[-1]})")
        print(f"wind  : {len(winds)} daily files")
        print(f"f     : GEOS-CF monthly mean, bilinear to 0.05")

    acc = np.zeros_like(f)
    cnt = np.zeros(f.shape, dtype=np.int16)
    missing = []
    for k, day in enumerate(days):
        if day not in winds:
            missing.append(day)
            continue
        u25, v25, wlat, wlon = winds[day]
        u = bilinear_to_005(u25, wlat, wlon, lat, lon)
        v = bilinear_to_005(v25, wlat, wlon, lat, lon)
        d = ddf_estimator(om_d[k], f, u, v, lat, dlon, dlat)
        ok = np.isfinite(d)
        acc[ok] += d[ok]
        cnt[ok] += 1
    if missing:
        print(f"  WARNING: no wind file for {len(missing)} day(s): {missing}")

    valid = cnt >= min_days
    ddf = np.full_like(acc, np.nan)
    ddf[valid] = acc[valid] / cnt[valid]
    ddf_filled = np.where(valid, ddf, 0.0)

    if verbose:
        print(f"\nvalid-day count: min={cnt.min()} median={int(np.median(cnt))} "
              f"max={cnt.max()} (of {len(days)} days)")
        print(f"valid DDf cells: {valid.sum():,} / {valid.size:,} "
              f"({100 * valid.mean():.1f}%)  [>= {min_days} valid days]")
        print(f"DDf range      : {np.nanmin(ddf):.3e} .. {np.nanmax(ddf):.3e} "
              f"mol m-2 s-1")
        print(f"negative cells : {100 * (ddf[valid] < 0).mean():.1f}% of valid")

    # A representative wind/omega for the preview figure only.
    u25, v25, wlat, wlon = winds[days[len(days) // 2]]
    return dict(ddf=ddf, ddf_filled=ddf_filled, valid=valid, nday=cnt,
                omega=np.nanmean(om_d, axis=0), f=f,
                u=bilinear_to_005(u25, wlat, wlon, lat, lon),
                v=bilinear_to_005(v25, wlat, wlon, lat, lon),
                lat=lat, lon=lon)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", default="201907", help="YYYYMM")
    ap.add_argument("--daily", action="store_true",
                    help="PRODUCTION: mean_t[DDf(Omega_t, u_t)], gate-4 compliant")
    ap.add_argument("--min-days", type=int, default=5)
    ap.add_argument("--preview", action="store_true",
                    help="write the YRD preview figure and stats")
    ap.add_argument("--stats", action="store_true",
                    help="write the stats json only (no figure); this is what the "
                         "72-month production array uses to track the plant "
                         "percentile per month")
    args = ap.parse_args()

    tag = "daily" if args.daily else "monthlymean"
    print(f"{'=' * 66}\nDDf {args.ym}  [{tag}]\n{'=' * 66}")
    if not args.daily:
        print("WARNING (gate 4): Omega is a MONTHLY MEAN column, so this is the")
        print("monthly-mean form of the estimator. Preview only; production needs")
        print("daily Omega (--daily). See the module docstring.\n")

    OUT.mkdir(parents=True, exist_ok=True)
    r = compute_ddf_daily(args.ym, args.min_days) if args.daily else compute_ddf(args.ym)

    npz = OUT / f"ddf_{args.ym}_{tag}_005deg.npz"
    extra = {"nday": r["nday"]} if args.daily else {}
    np.savez_compressed(npz, ddf=r["ddf_filled"].astype(np.float32),
                        valid=r["valid"], lat=r["lat"], lon=r["lon"], **extra)
    print(f"\nsaved -> {npz}")

    if args.preview or args.stats:
        from ddf_preview import make_preview
        stats = make_preview(r, args.ym, tag=tag, figure=args.preview)
        stats["ym"] = args.ym
        json.dump(stats, open(OUT / f"ddf_{args.ym}_{tag}_stats.json", "w"),
                  indent=2)


if __name__ == "__main__":
    main()
