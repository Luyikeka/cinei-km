#!/usr/bin/env python
"""Interpolate ERA5 pressure-level u,v to a fixed height above ground (default
500 m AGL), and pass through the 10 m winds, on the china 0.25 grid.

Inputs are the per-day cdo outputs (already remapped to china025):
  u,v : (time, plev, lat, lon)  pressure-level wind [m/s], var131/var132
  z   : (time, plev, lat, lon)  geopotential [m2/s2], var129
  u10,v10 : (time, lat, lon)    10 m wind [m/s], var165/var166
  hs  : (lat, lon)              surface geopotential HEIGHT [m] (z_s/g0)

Geopotential height of each pressure level is H(p) = z(p)/g0. The target height
is Ht = Hs + height_agl. For each column we interpolate u,v linearly in
geometric height between the two levels bracketing Ht, using only levels that
lie ABOVE the surface (H(p) > Hs); sub-surface (extrapolated) levels are
ignored. Columns whose target lies above the topmost available level (rare, only
the very highest plateau cells when height_agl pushes past 500 hPa) are clamped
to the topmost level's wind. This is deliberately simple; validate on the
small-domain test (gate 3) before the full run.
"""
import argparse
import numpy as np
import xarray as xr

G0 = 9.80665  # standard gravity [m/s2]


def _da(path):
    """Open a single-variable netCDF and return its DataArray (name-agnostic)."""
    ds = xr.open_dataset(path)
    name = list(ds.data_vars)[0]
    return ds[name]


def interp_column_height(u, v, H, Hs, Ht):
    """Vectorized height interpolation over the level axis (axis=0).

    u,v,H : (nlev, ncol)   Hs,Ht : (ncol,).
    Returns u_t, v_t : (ncol,) and a per-column status code:
        0 = interpolated between two above-ground levels
        1 = clamped to the topmost above-ground level (Ht above it, e.g. the
            500 hPa top over high plateau); this is the "top-level clamp"
        2 = clamped to the lowest above-ground level (Ht below it, i.e. the
            surface-to-first-level gap exceeds the target height)
        3 = invalid: no level lies above the surface (even 500 hPa is
            sub-surface, e.g. Himalaya/Karakoram cells); output NaN
    """
    cols = np.arange(H.shape[1])
    aboveground = H > Hs[None, :]                        # exclude sub-surface
    n_above = aboveground.sum(axis=0)
    valid = n_above > 0

    # upper bracket: smallest above-ground H that is >= Ht
    up = np.where(aboveground & (H >= Ht[None, :]), H, np.inf)
    iu = np.argmin(up, axis=0)
    has_up = np.isfinite(up[iu, cols])
    # lower bracket: largest above-ground H that is <= Ht
    lo = np.where(aboveground & (H <= Ht[None, :]), H, -np.inf)
    il = np.argmax(lo, axis=0)
    has_lo = np.isfinite(lo[il, cols])
    # topmost / lowest above-ground level (for clamping); safe on all-NaN cols
    itop = np.where(aboveground, H, -np.inf).argmax(axis=0)
    ibot = np.where(aboveground, H, np.inf).argmin(axis=0)

    Hu, Uu, Vu = H[iu, cols], u[iu, cols], v[iu, cols]
    Hl, Ul, Vl = H[il, cols], u[il, cols], v[il, cols]
    denom = Hu - Hl
    denom_safe = np.where(denom > 0, denom, 1.0)         # guard div-by-zero
    w = (Ht - Hl) / denom_safe
    u_t = Ul + w * (Uu - Ul)
    v_t = Vl + w * (Vu - Vl)

    status = np.zeros(H.shape[1], dtype=np.int8)
    both = valid & has_up & has_lo
    only_top = valid & has_lo & ~has_up                 # Ht above topmost level
    only_bot = valid & has_up & ~has_lo                 # Ht below lowest level
    dead = ~valid
    u_t = np.where(only_top, u[itop, cols], u_t)
    v_t = np.where(only_top, v[itop, cols], v_t)
    u_t = np.where(only_bot, u[ibot, cols], u_t)
    v_t = np.where(only_bot, v[ibot, cols], v_t)
    u_t = np.where(dead, np.nan, u_t)
    v_t = np.where(dead, np.nan, v_t)
    status[only_top] = 1
    status[only_bot] = 2
    status[dead] = 3
    return u_t.astype(np.float32), v_t.astype(np.float32), status


def main():
    ap = argparse.ArgumentParser()
    for k in ("u", "v", "z", "u10", "v10", "hs", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--height", type=float, default=500.0)
    a = ap.parse_args()

    u, v, z = _da(a.u), _da(a.v), _da(a.z)
    u10, v10 = _da(a.u10), _da(a.v10)
    hs = _da(a.hs)

    H = (z / G0)                                    # (time, plev, lat, lon)
    nt, nl, ny, nx = u.shape
    Hs = hs.values.reshape(-1)                      # (ncol,)
    Ht = Hs + a.height

    u500 = np.empty((nt, ny, nx), np.float32)
    v500 = np.empty((nt, ny, nx), np.float32)
    status = np.empty((nt, ny, nx), np.int8)
    for t in range(nt):
        uu = u.isel(time=t).values.reshape(nl, -1)
        vv = v.isel(time=t).values.reshape(nl, -1)
        HH = H.isel(time=t).values.reshape(nl, -1)
        ut, vt, st = interp_column_height(uu, vv, HH, Hs, Ht)
        u500[t] = ut.reshape(ny, nx)
        v500[t] = vt.reshape(ny, nx)
        status[t] = st.reshape(ny, nx)

    # one-line diagnostic (t=0): clamp/invalid population is ~static in space
    s0 = status[0]
    ncol = s0.size
    print(f"[interp] {a.out.split('/')[-1]} N={ncol} "
          f"interp={int((s0 == 0).sum())} top_clamp={int((s0 == 1).sum())} "
          f"bot_clamp={int((s0 == 2).sum())} invalid={int((s0 == 3).sum())}",
          flush=True)

    out = xr.Dataset(
        {
            "u500": (("time", "lat", "lon"), u500),
            "v500": (("time", "lat", "lon"), v500),
            "u10": (("time", "lat", "lon"), u10.values.astype(np.float32)),
            "v10": (("time", "lat", "lon"), v10.values.astype(np.float32)),
            "interp_status": (("time", "lat", "lon"), status),
        },
        coords={"time": u.time.values, "lat": u.lat.values, "lon": u.lon.values},
    )
    for nm, ln in (("u500", "u wind at 500 m AGL"), ("v500", "v wind at 500 m AGL"),
                   ("u10", "u wind at 10 m"), ("v10", "v wind at 10 m")):
        out[nm].attrs.update(units="m s-1", long_name=ln)
    out["interp_status"].attrs.update(
        long_name="500 m AGL interpolation status",
        flag_values="0 1 2 3",
        flag_meanings="interpolated top_level_clamp bottom_level_clamp invalid_no_aboveground_level",
    )
    out.attrs.update(
        title="ERA5 wind for DDf feature (500 m AGL + 10 m) on china 0.25 grid",
        height_agl_m=a.height, source="ERA5 E5 pl/sf, remapped N320->0.25 bilinear",
    )
    comp = {"zlib": True, "complevel": 1}
    out.to_netcdf(a.out, encoding={v: comp for v in out.data_vars})


if __name__ == "__main__":
    main()
