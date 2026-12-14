"""Shared definitions of the speciation analysis (paths, regions, periods, sectors)."""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")
_HOME = _os.path.expanduser("~")
import datetime as dt
import os

ROOT = CINEI_WORK + '/caaba-mecca/speciation'
DATA = f'{ROOT}/data'          # git-ignored (fetched and derived grids)
TAB = f'{ROOT}/tables'
FIG = f'{ROOT}/figures'

# ---- read-only inputs ------------------------------------------------------------------------
CINEI_PKG = _HOME + '/cinei_package'                        # CINEI package, v2.1.2 (edad675)
FRACTIONS = f'{CINEI_PKG}/cinei/data/VOC_fractions.csv'           # 82 species x 85 profiles, mass %
MIR_TABLE = CINEI_EMISSION_DATA + '/meic/v1.3_csv/Speciated_MIR1_cleaned.csv'   # used by the VOC line
PRODUCT = CINEI_WORK + '/voc_data/products/NMVOC_cinei_005deg_2021_v4.nc'
GEOSCF_SFC = CINEI_WORK + '/voc_data/geoscf/{ym}.nc'        # surface OH (kg/kg), T, ps
CAABA = CINEI_WORK + '/caaba-mecca/src/caaba_4.6.0'
MOM_EQN = f'{CAABA}/mecca/gas.eqn'
MCM_EQN = f'{CAABA}/mecca/eqn/mcm/mcm_3.3.1.eqn'

# ---- regions (lat0, lat1, lon0, lon1), inclusive 0.25 deg GEOS-CF cell centres -------------
REGIONS = {
    'NCP':   (35.0, 40.0, 114.0, 119.0),    # North China Plain: Beijing-Tianjin-Hebei, west Shandong
    'PRD':   (22.0, 23.75, 112.5, 114.5),   # Pearl River Delta
    'SOUTH': (25.5, 28.0, 116.5, 119.0),    # low-NOx south: N Fujian / E Jiangxi hills (Mangdangshan site)
}
PERIODS = {'jul': (dt.date(2021, 7, 14), dt.date(2021, 7, 22)),
           'jan': (dt.date(2021, 1, 15), dt.date(2021, 1, 21))}
UTC_OFFSET = 8                 # China standard time = UTC + 8
DAY_HOURS = range(8, 18)       # local 08-17 (hour start) = "daytime"
NIGHT_HOURS = [20, 21, 22, 23, 0, 1, 2, 3, 4, 5]   # local 20-05 = "night-time"

# ---- CINEI profile columns (VOC_fractions.csv, 0-based, half-open as in the package) --------
# Package v2.1.2 SECTOR_SAMPLE_RANGE; residential and industry share 29..84.
SECTOR_COLS_PKG = {'transportation': (0, 22), 'energy': (23, 24), 'agriculture': (25, 28),
                   'residential': (29, 85), 'industry': (29, 85)}
UNASSIGNED = [22, 24, 28, 55]  # brief: excluded from every sector profile
# gridded product sector -> profile sector (icon-sens voc/src/build_voc_oem.py SECTOR_MAP)
PRODUCT_SECTORS = {'POWER': 'energy', 'INDUSTRY': 'industry', 'RESIDENTIAL': 'residential',
                   'SOLVENT': 'industry', 'TRANSPORTATION': 'transportation',
                   'SHIPPING': 'transportation', 'BIOMASS': 'agriculture'}


def sector_columns(sec):
    a, b = SECTOR_COLS_PKG[sec]
    return [c for c in range(a, b) if c not in UNASSIGNED]


for d in (DATA, TAB, FIG):
    os.makedirs(d, exist_ok=True)
