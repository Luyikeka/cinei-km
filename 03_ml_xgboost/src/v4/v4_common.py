"""v4 serve path: shared grid / mask / IO contract.

Single source of truth for the grids. Every other v4 stage imports from here and never
re-derives a lattice, because v3's faults were all "the code assumed a grid property that
was not checked".

Design doc: notes/v4_design.md. Decisions D-v4-1 .. D-v4-4.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(CINEI_WORK + "/cinei_v2.1")
DDF = ROOT / "ddf_feature"
OUT = DDF / "outputs/v4"

FEAT_PARQUET = ROOT / "features_005/cinei_v21_features_all_005.parquet"   # READ-ONLY
PROVINCE_NC = ROOT / "static/province_mask/china_province_id_01deg.nc"    # READ-ONLY
CINEI11 = Path(CINEI_EMISSION_DATA + "/CINEIv1.1/NOx_2020.nc")             # READ-ONLY
MEIC01 = Path(CINEI_EMISSION_DATA + "/meic/MEIC0.1/NOx_0.1x0.1.nc")        # READ-ONLY
DDF_AGG = DDF / "outputs/ddf"
PLANTS = ROOT / "china_coalplants_124.csv"                                # READ-ONLY

# --- the grids. lon0/lat0 are EDGES; the arrays below are CELL CENTERS. ---
LON0, LAT0 = 70.0, 60.0
H5, W5 = 1000, 1600        # 0.05 deg
H1, W1 = 500, 800          # 0.1  deg
BLOCK = 2                  # each 0.1 cell has exactly BLOCK x BLOCK = 4 children

R_EARTH = 6_371_008.8

# CINEI sector -> GNFR, and the CINEIv1.1 variable that anchors it (D-v4-1).
SECTORS = {
    "energy":         dict(gnfr="A", cinei11="energy"),
    "industry":       dict(gnfr="B", cinei11="industry"),
    "residential":    dict(gnfr="C", cinei11="residential"),
    "transportation": dict(gnfr="F", cinei11="transportation"),
    "agriculture":    dict(gnfr="K", cinei11="agriculture"),
    "shipping":       dict(gnfr="G", cinei11="shipping"),
}

# Weight layers (D-v4-3). Sector A is filled in by test 6b, not hard-coded here.
# chain = ordered candidates; uniform is the implicit terminator and is always last.
# Second rung for B and C, chosen by census (Session 8f). builtup alone left 44.8% of
# industry and 58.4% of residential mass with NO sub-cell information at all, because
# builtup is nonzero in only 5% of China's 0.1 cells.
#
# All four candidates (VIIRS, BlackMarble, WorldPop, GHS-POP) drive the uniform fraction to
# ~0, so COVERAGE cannot discriminate. Within-cell CONTRAST (mean weight on the winning
# child; 0.25 = nonzero but flat, i.e. uniform in disguise) can:
#
#     second rung           contrast on the cells it actually serves:   B        C
#     old_VIIRS_nightlight_2020                                       0.401    0.358
#     new_ntl_blackmarble                                             0.511    0.436
#     old_WorldPop_2020                                               0.412    0.383
#     new_ghs_pop                                                     0.538    0.506
#
# ghs_pop has the highest contrast for BOTH. It is chosen for C (the classical
# population-dasymetric case) but NOT for B: population says where people LIVE, and using
# it for industry would push industrial NOx toward residential blocks with confident-looking
# contrast. HIGHER CONTRAST IS NOT HIGHER ACCURACY. The B/C gap (0.538 vs 0.511) is far too
# small to override that, so physical plausibility breaks the tie and B takes the
# economic-activity proxy.
#
# NEITHER CHOICE IS VALIDATED. Unlike sector A, B and C have no point-source truth set, so
# there is no 6b for them. A higher informed fraction claims PROXY COVERAGE, not accuracy,
# and the product attrs say so.
WEIGHTS = {
    "industry":       ["old_WorldCover_builtup_2021", "new_ntl_blackmarble"],
    "residential":    ["old_WorldCover_builtup_2021", "new_ghs_pop"],
    "transportation": ["new_road_density", "old_WorldCover_builtup_2021"],
    "agriculture":    ["old_MODIS_cropland_2020"],
    # G: no second rung. Over open water there is no honest sub-cell proxy, so vessel hours
    # then UNIFORM. About half of shipping mass is split uniformly; that is a stated
    # limitation, not a hidden one.
    "shipping":       ["old_GFW_vessel_hours_2016"],
}

# Sectors with a point-source truth set, i.e. whose weight layer is actually VALIDATED
# (test 6b). Everything else is a plausible proxy and must be labeled as such.
VALIDATED = {"energy"}


def axes05():
    lon = LON0 + (np.arange(W5) + 0.5) * 0.05
    lat = LAT0 - (np.arange(H5) + 0.5) * 0.05
    return lon, lat


def axes01():
    lon = LON0 + (np.arange(W1) + 0.5) * 0.1
    lat = LAT0 - (np.arange(H1) + 0.5) * 0.1
    return lon, lat


def cell_area_05():
    """Spherical cell area [m2] at 0.05 deg, latitude-dependent. (H5, W5)."""
    _, lat = axes05()
    dlon = np.radians(0.05)
    e1, e2 = np.radians(lat + 0.025), np.radians(lat - 0.025)
    a = R_EARTH ** 2 * dlon * (np.sin(e1) - np.sin(e2))       # (H5,)
    return np.repeat(a[:, None], W5, axis=1)


def province_01():
    """Province id on the 0.1 grid, (H1, W1) int. 0 = outside China.

    The file stores lat ASCENDING while the array itself is north-up (it came out of
    rasterio.features.rasterize). Reading .values raw therefore yields a VERTICALLY
    MIRRORED mask that still looks perfectly plausible: right cell count, right area,
    one connected component, and it even overlaps ~66% of China's emission mass. The
    existing loaders (ablation_ddf.load_province_flat, build_targets) both handle this;
    this one must too. assert_grid_contract() now checks it against DATA, not just shape.
    """
    d = xr.open_dataset(PROVINCE_NC)
    lat = d.lat.values.astype(float)
    pid = np.nan_to_num(d["province_id"].values, nan=0).astype(np.int16)
    if lat[1] > lat[0]:                       # ascending -> flip onto our descending grid
        pid = pid[::-1, :]
    assert pid.shape == (H1, W1), f"province mask is {pid.shape}, expected {(H1, W1)}"
    return pid


def province_05(pid01=None):
    """Province id on the 0.05 grid, by exact 2x2 replication of the 0.1 mask.

    Deliberately NOT re-derived from polygons: replication guarantees that all four
    children of a 0.1 cell live in the SAME province, which is what makes provincial
    anchoring identical at both resolutions and the split exactly mass-conservative
    within a province.
    """
    if pid01 is None:
        pid01 = province_01()
    return np.repeat(np.repeat(pid01, BLOCK, axis=0), BLOCK, axis=1)


def to01(a05):
    """Sum a 0.05 field into its 0.1 parents (extensive quantity)."""
    return a05.reshape(H1, BLOCK, W1, BLOCK).sum(axis=(1, 3))


def mean01(a05):
    """Block-MEAN a 0.05 field onto 0.1 (intensive quantity, e.g. a predictor)."""
    return a05.reshape(H1, BLOCK, W1, BLOCK).mean(axis=(1, 3))


def blocks(a05):
    """View a 0.05 field as (H1, W1, 4): the four children of each 0.1 parent."""
    return a05.reshape(H1, BLOCK, W1, BLOCK).transpose(0, 2, 1, 3).reshape(H1, W1, 4)


def unblocks(b):
    """Inverse of blocks(): (H1, W1, 4) -> (H5, W5)."""
    return b.reshape(H1, W1, BLOCK, BLOCK).transpose(0, 2, 1, 3).reshape(H5, W5)


def assert_grid_contract():
    """The invariants stage 00 exists to prove. Cheap; run them every time."""
    lon5, lat5 = axes05()
    lon1, lat1 = axes01()
    # each 0.1 center is the mean of its two 0.05 centers, exactly
    assert np.allclose(lon1, lon5.reshape(W1, 2).mean(1), atol=1e-12)
    assert np.allclose(lat1, lat5.reshape(H1, 2).mean(1), atol=1e-12)
    # blocks / unblocks round-trip
    t = np.arange(H5 * W5, dtype=np.float64).reshape(H5, W5)
    assert np.array_equal(unblocks(blocks(t)), t)
    # a 0.1 parent is the sum of its 4 children
    assert np.allclose(to01(t), blocks(t).sum(-1))
    # all four children of a parent share one province
    p = blocks(province_05().astype(np.float64))
    assert np.all(p.max(-1) == p.min(-1))
    # the features_005 lattice is OUR lattice (this is the alignment v3 never checked)
    import pandas as pd
    df = pd.read_parquet(FEAT_PARQUET, columns=["lon", "lat"])
    assert np.allclose(df.lon.values.reshape(H5, W5)[0, :], lon5, atol=1e-9)
    assert np.allclose(df.lat.values.reshape(H5, W5)[:, 0], lat5, atol=1e-9)

    # REGISTRATION, checked against DATA. Shape and area checks cannot catch a mirrored
    # mask (it has the right shape, the right area, and one connected component). Only
    # asking "does the mask actually sit on top of the emissions?" catches it.
    from ablation_ddf import build_targets
    t = build_targets()["energy"].reshape(H1, W1)
    inside = t[province_01() > 0].sum() / t.sum()
    assert inside > 0.90, (
        f"province mask holds only {inside:.1%} of MEIC power mass: the mask and the "
        f"target are NOT registered (a vertical flip gives ~66%). Refusing to proceed.")
    return True


def feature_05(name):
    """One predictor on the 0.05 grid, (H5, W5)."""
    import pandas as pd
    return pd.read_parquet(FEAT_PARQUET,
                           columns=[name])[name].values.astype(np.float64).reshape(H5, W5)


def ddf_05(tag="all"):
    """DDf aggregate on the 0.05 grid, zero where invalid. (H5, W5)."""
    d = np.load(DDF_AGG / f"ddf_agg_{tag}_005deg.npz")
    ddf = np.where(d["valid"], d["ddf"], 0.0).astype(np.float64)
    da = xr.DataArray(ddf, dims=("lat", "lon"), coords={"lat": d["lat"], "lon": d["lon"]})
    lon5, lat5 = axes05()
    return da.reindex(lat=lat5, lon=lon5, method="nearest",
                      tolerance=0.001, fill_value=0.0).values


def plants():
    """The 124 coal plants, with their 0.05 and 0.1 cell indices."""
    import pandas as pd
    p = pd.read_csv(PLANTS)
    p["j5"] = np.clip(((LAT0 - p.latitude) / 0.05).astype(int), 0, H5 - 1)
    p["i5"] = np.clip(((p.longitude - LON0) / 0.05).astype(int), 0, W5 - 1)
    p["j1"], p["i1"] = p.j5 // BLOCK, p.i5 // BLOCK
    # which of the 4 children of the parent the plant actually falls in
    p["child"] = (p.j5 % BLOCK) * BLOCK + (p.i5 % BLOCK)
    return p
