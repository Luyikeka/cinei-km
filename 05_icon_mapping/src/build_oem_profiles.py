#!/usr/bin/env python
"""Generate 4 OEM-compatible profile NetCDF files from hard-coded constants.

Output:
  outputs/static/vertical_profile_cinei.nc       # GNFR x 7 levels
  outputs/static/month_of_year_cinei.nc          # country x GNFR x 12
  outputs/static/day_of_week_cinei.nc            # country x GNFR x 7
  outputs/static/hour_of_day_cinei.nc            # country x GNFR x 24

Variable naming follows Empa OEM convention: 'GNFR_<LETTER>_CINEI'
(e.g. GNFR_A_CINEI, GNFR_F_CINEI). ICON namelist ytpl/yvpl uses these names.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import numpy as np
import xarray as xr
import yaml
from pathlib import Path
import sys
import time

ROOT = Path(CINEI_WORK + "/cinei_v2.1")
sys.path.insert(0, str(ROOT))

from cinei.oem.constants import (
    GNFR_LETTERS, N_GNFR,
    MONTH_OF_YEAR, DAY_OF_WEEK, HOUR_OF_DAY,
    VERTICAL_PROFILE, VERTICAL_LEVELS_M,
)

OUT_DIR = ROOT / "outputs/static"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load country code list (ISO 3166 numeric)
with open(ROOT / "static/emep_country_codes.yaml") as f:
    iso3_to_code = yaml.safe_load(f)
country_codes = sorted(set([0] + [int(v) for v in iso3_to_code.values()]))  # 0 = ocean
n_countries = len(country_codes)
print(f"Country list: {n_countries} entries (including ocean=0)")

COMMON_ATTRS = {
    "Conventions": "CF-1.8",
    "source": "Jahn et al. 2020 GMD 13:2379 supplement Tables S1-S5",
    "note": "CINEI v2.1: same profile applied to all countries (known v2.1 limitation, see README)",
    "generator": "CINEI v2.1 build_oem_profiles.py",
    "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
}

# -----------------------------------------------------------------------------
# 1. Vertical profile (GNFR x level)  — no country dimension in OEM
# -----------------------------------------------------------------------------
print("\n[1/4] vertical_profile_cinei.nc")
ds_v = xr.Dataset(
    coords={
        "level": ("level", np.arange(len(VERTICAL_LEVELS_M), dtype=np.int32),
                  {"long_name": "vertical level index (0=surface)"}),
        "level_height_m": ("level", VERTICAL_LEVELS_M,
                           {"units": "m", "long_name": "level top height AGL"}),
    },
    attrs={**COMMON_ATTRS, "title": "OEM vertical profile (GNFR_area_sources replacement)"},
)
for i, letter in enumerate(GNFR_LETTERS):
    name = f"GNFR_{letter}_CINEI"
    ds_v[name] = (("level",), VERTICAL_PROFILE[i],
                  {"long_name": f"Vertical emission fraction GNFR-{letter}",
                   "units": "1", "sum_over_levels": 1.0})
ds_v.to_netcdf(OUT_DIR / "vertical_profile_cinei.nc")
print(f"  -> {OUT_DIR/'vertical_profile_cinei.nc'} ({(OUT_DIR/'vertical_profile_cinei.nc').stat().st_size/1024:.1f} KB)")

# -----------------------------------------------------------------------------
# 2. Month-of-year scaling (country x GNFR tracer x 12 months)
#    OEM expects variables of shape (country, month) per GNFR tracer.
# -----------------------------------------------------------------------------
print("\n[2/4] month_of_year_cinei.nc")
ds_m = xr.Dataset(
    coords={
        "country": ("country", np.array(country_codes, dtype=np.int32),
                    {"long_name": "ISO 3166-1 numeric country code", "comment": "0 = ocean"}),
        "month": ("month", np.arange(1, 13, dtype=np.int32),
                  {"long_name": "month of year", "calendar": "1-based"}),
    },
    attrs={**COMMON_ATTRS, "title": "OEM month-of-year temporal scaling"},
)
for i, letter in enumerate(GNFR_LETTERS):
    name = f"GNFR_{letter}_CINEI"
    # Broadcast the global profile to all countries
    data = np.broadcast_to(MONTH_OF_YEAR[i], (n_countries, 12)).astype(np.float32).copy()
    ds_m[name] = (("country", "month"), data,
                  {"long_name": f"Month scaling GNFR-{letter}",
                   "units": "1", "mean_over_months": 1.0})
ds_m.to_netcdf(OUT_DIR / "month_of_year_cinei.nc")
print(f"  -> {OUT_DIR/'month_of_year_cinei.nc'} ({(OUT_DIR/'month_of_year_cinei.nc').stat().st_size/1024:.1f} KB)")

# -----------------------------------------------------------------------------
# 3. Day-of-week scaling (country x GNFR x 7)
# -----------------------------------------------------------------------------
print("\n[3/4] day_of_week_cinei.nc")
ds_d = xr.Dataset(
    coords={
        "country": ("country", np.array(country_codes, dtype=np.int32),
                    {"long_name": "ISO 3166-1 numeric country code"}),
        "day": ("day", np.arange(1, 8, dtype=np.int32),
                {"long_name": "day of week (1=Mon, 7=Sun)"}),
    },
    attrs={**COMMON_ATTRS, "title": "OEM day-of-week temporal scaling"},
)
for i, letter in enumerate(GNFR_LETTERS):
    name = f"GNFR_{letter}_CINEI"
    data = np.broadcast_to(DAY_OF_WEEK[i], (n_countries, 7)).astype(np.float32).copy()
    ds_d[name] = (("country", "day"), data,
                  {"long_name": f"Day scaling GNFR-{letter}",
                   "units": "1", "mean_over_days": 1.0})
ds_d.to_netcdf(OUT_DIR / "day_of_week_cinei.nc")
print(f"  -> {OUT_DIR/'day_of_week_cinei.nc'} ({(OUT_DIR/'day_of_week_cinei.nc').stat().st_size/1024:.1f} KB)")

# -----------------------------------------------------------------------------
# 4. Hour-of-day scaling (country x GNFR x 24)
# -----------------------------------------------------------------------------
print("\n[4/4] hour_of_day_cinei.nc")
ds_h = xr.Dataset(
    coords={
        "country": ("country", np.array(country_codes, dtype=np.int32),
                    {"long_name": "ISO 3166-1 numeric country code"}),
        "hour": ("hour", np.arange(1, 25, dtype=np.int32),
                 {"long_name": "hour of day (1..24)"}),
    },
    attrs={**COMMON_ATTRS, "title": "OEM hour-of-day temporal scaling"},
)
for i, letter in enumerate(GNFR_LETTERS):
    name = f"GNFR_{letter}_CINEI"
    data = np.broadcast_to(HOUR_OF_DAY[i], (n_countries, 24)).astype(np.float32).copy()
    ds_h[name] = (("country", "hour"), data,
                  {"long_name": f"Hour scaling GNFR-{letter}",
                   "units": "1", "mean_over_hours": 1.0})
ds_h.to_netcdf(OUT_DIR / "hour_of_day_cinei.nc")
print(f"  -> {OUT_DIR/'hour_of_day_cinei.nc'} ({(OUT_DIR/'hour_of_day_cinei.nc').stat().st_size/1024:.1f} KB)")

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Phase 5 OEM profiles generated:")
print("=" * 60)
for f in ["vertical_profile_cinei.nc", "month_of_year_cinei.nc",
          "day_of_week_cinei.nc", "hour_of_day_cinei.nc"]:
    path = OUT_DIR / f
    print(f"  {path.stat().st_size/1024:>8.1f} KB  {f}")
print(f"\nTotal 4 files, {n_countries} countries x {N_GNFR} GNFR categories")
print("Ready for OEM namelist oem_tp/oem_vp references.")
