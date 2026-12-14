"""
DDf satellite side (Step 1) - GEE batch export
===============================================
Monthly-mean satellite inputs for the transport-corrected source proxy over
China, 2019-2024, on the CINEI 0.05 deg grid.

  1. TROPOMI tropospheric NO2 column   (COPERNICUS/S5P/OFFL/L3_NO2)
     Monthly mean. This is Omega (the column), and with the GEOS-CF ratio f it
     feeds the DDf estimator computed on Levante.
     NOTE: do NOT mask on qa_value. The GEE L3 collection has no qa_value band
     (bands: NO2_column_number_density, tropospheric_NO2_column_number_density,
     stratospheric_..., NO2_slant_..., tropopause_pressure,
     absorbing_aerosol_index, cloud_fraction, sensor/solar angles). The L3
     product is generated with harpconvert and is ALREADY qa-filtered upstream,
     so the recommended qa >= 0.75 screening is applied for us. The first
     submission (2026-07-11) masked on qa_value and all 72 tasks FAILED with
     "Band pattern 'qa_value' did not match any bands".

  2. GEOS-CF near-surface NO2           (NASA/GEOS-CF/v1/rpl/htf)
     CROSS-VALIDATION ONLY, not on the critical path. The htf collection carries
     NO2 but has NO 'NO' band (bands: CO, NO2, O3, PM25_RH35_GCC,
     PM25_RH35_GOCART, Q, RH, SLP, SO2, T, U, V), so the ratio
     f = NOx/NO2 = (NO + NO2)/NO2 cannot be built from GEE at all. Both species
     are therefore pulled from the NCCS OPeNDAP aggregation instead
     (src/fetch_geoscf_opendap.py), which is also the exact collection used by
     Chen et al. (2026). The 72 geoscf_no2 tasks submitted on 2026-07-11
     SUCCEEDED and are retained to cross-check the OPeNDAP NO2 field.

Domain 70-140 E, 15-55 N (matches the ERA5 china025 wind domain). Output grid
is the global-aligned 0.05 deg grid identical to CINEI-ML / features_005
(crsTransform origin -180.05, 90.05), so exports drop straight onto the CINEI
grid with no resampling.

Anti-timeout pattern: one export task per (product, month). Each task filters
the source collection to a single month only, so we never build a multi-year
server-side ImageCollection (which times out for hourly GEOS-CF). This mirrors
the monthly-sampling approach used on the AfriEmis GEOS-CF side.

Task prefix : chn_ddf_
Drive folder: chn_ddf_2019_2024
Output      : one GeoTIFF per (product, month), nodata = -9999

Authentication and task submission are done by the user outside CC
(earthengine authenticate). This script only builds and (optionally) starts
tasks; review with --dry-run first.

Author: Yijuan Zhang, 2026
"""

import argparse
import calendar

import ee


# -----------------------------------------------------------------------------
# Grid spec - IDENTICAL to CINEI-ML v1.0 / features_005 (global-aligned 0.05)
# -----------------------------------------------------------------------------
GRID = {
    'crs': 'EPSG:4326',
    'crsTransform': [0.05, 0, -180.05, 0, -0.05, 90.05],
}

# DDf / wind domain (matches ERA5 china025: 70-140 E, 15-55 N). All four edges
# fall on the global 0.05 grid, so no half-cell offset is introduced.
DOMAIN = [70.0, 15.0, 140.0, 55.0]         # [W, S, E, N]

DRIVE_FOLDER = 'chn_ddf_2019_2024'
TASK_PREFIX  = 'chn_ddf_'

YEARS = list(range(2019, 2025))            # 2019..2024 inclusive
MONTHS = list(range(1, 13))

# Overpass window (UTC) - same hours used for the ERA5 wind selection.
OVERPASS_HOURS = (5, 6)

NODATA = -9999


def init_ee(project):
    ee.Initialize(project=project,
                  opt_url='https://earthengine-highvolume.googleapis.com')


def region():
    return ee.Geometry.Rectangle(DOMAIN, proj='EPSG:4326', geodesic=False)


def month_bounds(year, month):
    """[start, end) ee.Date bounds for one calendar month."""
    start = ee.Date.fromYMD(year, month, 1)
    return start, start.advance(1, 'month')


# =============================================================================
# Product 1: TROPOMI tropospheric NO2 column, monthly mean
# =============================================================================
def tropomi_no2_month(year, month, geom):
    """Monthly mean tropospheric NO2 column. No qa_value mask: the band does not
    exist in the GEE L3 collection, which is already qa-filtered upstream by
    harpconvert. See the module docstring."""
    start, end = month_bounds(year, month)
    coll = (ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_NO2')
              .filterDate(start, end)
              .filterBounds(geom)
              .select('tropospheric_NO2_column_number_density'))
    return coll.mean().rename('trop_no2')


# =============================================================================
# Product 1b: TROPOMI DAILY tropospheric NO2, one band per day (THE production
#             input for DDf)
# =============================================================================
def tropomi_no2_daily_month(year, month, geom):
    """One multi-band image per month: band 'YYYYMMDD' = that day's mean column.

    WHY DAILY. DDf is linear in the wind and in grad(Omega), so the monthly-mean
    form f_bar * u_bar . grad(Omega_bar) is NOT the time mean of the daily
    product mean_t[f_t * u_t . grad(Omega_t)]. They differ by the wind-column
    covariance, which IS the transport signal. Measured on 2019-07: the
    monthly-mean form produces wind-aligned dipoles straddling the sources
    instead of peaks on them (plant percentile rank 79.6 vs 96.8 for the raw
    column). CLAUDE.md gate 4 forbids monthly-mean wind x monthly-mean NO2 for
    exactly this reason. See the session-5 log entry.

    One task per month (not per day) keeps the task count at 72 rather than
    2192 and reuses the anti-timeout monthly-filter pattern: the collection is
    filtered to a single month, then to a single day per band.

    Cells with no valid retrieval on a given day (cloud, swath gap) come back
    masked and are written as NODATA in that band. They do NOT contaminate the
    mean: the Levante side tracks a per-cell valid-day count and averages only
    over days that actually had data.
    """
    ndays = calendar.monthrange(year, month)[1]
    coll = (ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_NO2')
              .filterDate(*month_bounds(year, month))
              .filterBounds(geom)
              .select('tropospheric_NO2_column_number_density'))

    bands = []
    for d in range(1, ndays + 1):
        day = ee.Date.fromYMD(year, month, d)
        daily = coll.filterDate(day, day.advance(1, 'day')).mean()
        bands.append(daily.rename(f'{year}{month:02d}{d:02d}'))
    return ee.Image.cat(bands)


# =============================================================================
# Product 2: GEOS-CF near-surface NO2, monthly mean at overpass hours
# =============================================================================
def geoscf_month(year, month, band, geom):
    """NASA/GEOS-CF/v1/rpl/htf surface tracers. Only 'NO2' is available; there
    is no 'NO' band, which is why f is built from OPeNDAP instead."""
    start, end = month_bounds(year, month)
    coll = (ee.ImageCollection('NASA/GEOS-CF/v1/rpl/htf')
              .filterDate(start, end)
              .filter(ee.Filter.calendarRange(OVERPASS_HOURS[0],
                                               OVERPASS_HOURS[1], 'hour'))
              .filterBounds(geom)
              .select(band))
    return coll.mean().rename('geoscf_' + band.lower())


# -----------------------------------------------------------------------------
# Product registry: (id, builder(year, month, geom) -> ee.Image)
#
# 'ALL' deliberately covers only 'no2'. geoscf_no2 is already exported (72
# tasks, 2026-07-11, all SUCCEEDED) and is cross-validation only, so it is not
# resubmitted by accident; request it explicitly with --product geoscf_no2.
# 'geoscf_no' is gone entirely: the band does not exist in htf.
# -----------------------------------------------------------------------------
PRODUCTS = [
    ('no2daily',   lambda y, m, g: tropomi_no2_daily_month(y, m, g)),
]

OPTIONAL_PRODUCTS = [
    # Already exported. no2 (monthly mean) is retained as the Omega_bar
    # reference and as a Chen-style column feature, but it is NOT the DDf input.
    ('no2',        lambda y, m, g: tropomi_no2_month(y, m, g)),
    ('geoscf_no2', lambda y, m, g: geoscf_month(y, m, 'NO2', g)),
]


# -----------------------------------------------------------------------------
# Export driver: one task per (product, year, month)
# -----------------------------------------------------------------------------
def submit_exports(products, years, months, dry_run=False, skip=()):
    geom = region()
    tasks = []
    for pid, builder in products:
        for y in years:
            for m in months:
                ym = f'{y}{m:02d}'
                if ym in skip:
                    print(f'  [SKIP] {TASK_PREFIX}{pid}_{ym}_005deg '
                          f'(already exported)')
                    continue
                img = (builder(y, m, geom)
                       .toFloat()
                       .unmask(NODATA)
                       .clip(geom))
                name = f'{TASK_PREFIX}{pid}_{ym}_005deg'
                if dry_run:
                    print(f'  [DRY] {name}')
                    continue
                task = ee.batch.Export.image.toDrive(
                    image=img,
                    description=name,
                    folder=DRIVE_FOLDER,
                    fileNamePrefix=name,
                    region=geom,
                    crs=GRID['crs'],
                    crsTransform=GRID['crsTransform'],
                    maxPixels=1e13,
                    fileFormat='GeoTIFF',
                    formatOptions={'noData': NODATA},
                )
                task.start()
                tasks.append((name, task.id))
                print(f'  submitted {name}  (id={task.id})')
    return tasks


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', required=True, help='GEE Cloud project ID')
    p.add_argument('--product', default='ALL',
                   help="Product id (no2 | geoscf_no2) or ALL. ALL = no2 only; "
                        "geoscf_no2 is already exported and must be asked for "
                        "by name.")
    p.add_argument('--year', default='ALL',
                   help='Single year (e.g. 2019) or ALL')
    p.add_argument('--month', default='ALL',
                   help='Single month 1-12 or ALL')
    p.add_argument('--dry-run', action='store_true',
                   help='Print tasks without submitting (review first)')
    p.add_argument('--task-log', default='notes/gee_task_ids_resubmit.log',
                   help='Where to write name<TAB>task_id for submitted tasks')
    p.add_argument('--skip', default='',
                   help='Comma-separated YYYYMM to skip (already exported)')
    args = p.parse_args()

    init_ee(args.project)

    known = PRODUCTS + OPTIONAL_PRODUCTS
    if args.product == 'ALL':
        prods = PRODUCTS
    else:
        prods = [(pid, b) for pid, b in known if pid == args.product]
        if not prods:
            p.error(f"unknown product {args.product!r}; "
                    f"choose from {[x[0] for x in known]}")
    yrs = YEARS if args.year == 'ALL' else [int(args.year)]
    mos = MONTHS if args.month == 'ALL' else [int(args.month)]

    print(f'Products: {[p[0] for p in prods]}')
    print(f'Years   : {yrs}')
    print(f'Months  : {mos}')
    print(f'Domain  : {DOMAIN}  grid 0.05 deg (origin -180.05, 90.05)')
    print(f'Drive   : {DRIVE_FOLDER}')
    print(f'Total tasks: {len(prods) * len(yrs) * len(mos)}')
    print('-' * 60)

    skip = tuple(x.strip() for x in args.skip.split(',') if x.strip())
    tasks = submit_exports(prods, yrs, mos, dry_run=args.dry_run, skip=skip)

    if not args.dry_run:
        print('-' * 60)
        print(f'Submitted {len(tasks)} tasks. Monitor at:')
        print('  https://code.earthengine.google.com/tasks')
        with open(args.task_log, 'w') as fh:
            for name, tid in tasks:
                fh.write(f'{name}\t{tid}\n')
        print(f'Task log: {args.task_log}')
