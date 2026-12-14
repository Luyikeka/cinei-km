// ============================================================================
// PROVENANCE (added 2026-10-03, do not edit below this header)
// Source : claude.ai chat "夜间灯光数据分析与污染物指标对比"
//          https://claude.ai/chat/8d99263c-3998-44cd-9b8e-6dd1c554e5bd
// Drive  : GEE_CINEI_advanced. Each name was exported TWICE on 2026-05-05
//          (~12:49-13:10 and ~16:24-16:56 UTC).
// Status : CANDIDATE RECIPE as proposed in chat. UNVERIFIED.
//   - This version (explicit crsTransform grid + unmask(-9999)) most likely
//     corresponds to the SECOND (16:xx) run. The first run reportedly lacked
//     unmask(-9999) at least for the winter/summer ratio; that version is not
//     recovered.
//   - Downstream, scripts/resample_advanced_to_ref.py rewrote these files
//     onto the proxy lattice (origin -180.0185, 90.0342) with BILINEAR
//     resampling and -9999 nodata. The training table consumed the resampled
//     files. Recipe = this export + that resample step.
//   - Collection differs from the base nightlight: VCMSLCFG (stray-light
//     corrected) here vs VCMCFG in batch 1.
//   - Winter/summer ratio: winter = Nov-Feb over 2019-07-01..2021-06-30,
//     summer = May-Aug 2020.
//   - NO2/SO2 ratio: SO2 masked where <= 1e-5, then unmask(-9999); bilinear
//     resampling of -9999-filled pixels is the likely origin of the -9999
//     sentinels cc found in >= 1% of training cells.
// ============================================================================

var DRIVE_FOLDER = 'GEE_CINEI_advanced';

var GRID = {
  crs: 'EPSG:4326',
  crsTransform: [0.05, 0, -180.05, 0, -0.05, 90.05],
  dimensions: '7202x3602'
};

function exportProxy(image, name) {
  Export.image.toDrive({
    image: image.toFloat().unmask(-9999),
    description: name,
    folder: DRIVE_FOLDER,
    fileNamePrefix: name,
    crs: GRID.crs,
    crsTransform: GRID.crsTransform,
    dimensions: GRID.dimensions,
    maxPixels: 1e13,
    fileFormat: 'GeoTIFF'
  });
}

// --- 1. VIIRS Nightlight CV ---
var viirs_monthly = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate('2020-01-01', '2020-12-31')
  .select('avg_rad');
var viirs_mean = viirs_monthly.mean();
var viirs_std = viirs_monthly.reduce(ee.Reducer.stdDev());
var viirs_cv = viirs_std.divide(viirs_mean.max(0.1)).rename('cv');
exportProxy(viirs_cv, 'VIIRS_nightlight_CV_2020_005deg');

// --- 2. VIIRS Winter/Summer ratio ---
var viirs_winter = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filter(ee.Filter.calendarRange(11, 2, 'month'))
  .filterDate('2019-07-01', '2021-06-30')
  .select('avg_rad').mean();
var viirs_summer = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filter(ee.Filter.calendarRange(5, 8, 'month'))
  .filterDate('2020-01-01', '2020-12-31')
  .select('avg_rad').mean();
var ws_ratio = viirs_winter.divide(viirs_summer.max(0.5)).rename('ws');
exportProxy(ws_ratio, 'VIIRS_winter_summer_ratio_2020_005deg');

// --- 3. TROPOMI NO2/SO2 ratio (negative-safe) ---
var no2 = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_NO2')
  .filterDate('2020-01-01', '2020-12-31')
  .select('tropospheric_NO2_column_number_density').mean();
var so2 = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_SO2')
  .filterDate('2020-01-01', '2020-12-31')
  .select('SO2_column_number_density').mean();
var so2_valid = so2.updateMask(so2.gt(1e-5));
var ratio = no2.divide(so2_valid).rename('ratio');
exportProxy(ratio, 'TROPOMI_NO2_SO2_ratio_2020_005deg');

// --- 4. TROPOMI HCHO ---
var hcho = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_HCHO')
  .filterDate('2020-01-01', '2020-12-31')
  .select('tropospheric_HCHO_column_number_density').mean();
exportProxy(hcho, 'TROPOMI_HCHO_2020_005deg');

// --- 5. TROPOMI CO ---
var co = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_CO')
  .filterDate('2020-01-01', '2020-12-31')
  .select('CO_column_number_density').mean();
exportProxy(co, 'TROPOMI_CO_2020_005deg');
