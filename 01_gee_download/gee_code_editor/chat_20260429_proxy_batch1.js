// ============================================================================
// PROVENANCE (added 2026-10-03, do not edit below this header)
// Source : claude.ai chat "CINEI v2.1开发中的气候数据处理"
//          https://claude.ai/chat/950f1d2e-832d-4e29-9aa6-4c00958fad98
//          turns 249-259 (VIIRS single export, then 5-proxy batch)
// Drive  : CINEI_v2, outputs dated 2026-04-29 22:26-23:10 UTC
// Status : CANDIDATE RECIPE as proposed in chat. The user may have edited it
//          in the Code Editor before running. UNVERIFIED until the Phase 1
//          consistency gate passes against the file on disk.
// Known deviations:
//   - The GFW block below (2017) FAILED ("Image.reduce: 0 bands"). The file on
//     disk is GFW_vessel_hours_2016_005deg, produced by a later fix that is NOT
//     recovered here. GFW is static/out of scope for the multi-year line.
//   - region is ee.Geometry.Rectangle (geodesic) here; later batches use BBox.
//     The resulting lattice (origin -180.0185, 90.0342; 7202x3602) is the
//     "proxy lattice" measured on disk.
// ============================================================================

// ---- 0. VIIRS nightlight 2020 (exported first, alone) ----
var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG')
  .filterDate('2020-01-01', '2020-12-31')
  .select('avg_rad')
  .mean()
  .rename('nightlight');
viirs = viirs.max(0);

Export.image.toDrive({
  image: viirs,
  description: 'VIIRS_nightlight_2020_005deg',
  folder: 'CINEI_v2',
  fileNamePrefix: 'VIIRS_nightlight_2020_005deg',
  region: ee.Geometry.Rectangle([-180, -90, 180, 90]),
  scale: 5565,
  crs: 'EPSG:4326',
  maxPixels: 1e9,
  fileFormat: 'GeoTIFF'
});

// ---- batch of 5 ----
var globe = ee.Geometry.Rectangle([-180, -90, 180, 90]);
var scale = 5565;  // 0.05 deg
var crs = 'EPSG:4326';
var folder = 'CINEI_v2';

// ---- 1. ESA WorldCover 2021: built-up fraction ----
var wc = ee.ImageCollection('ESA/WorldCover/v200')
  .first()
  .select('Map');
var builtup = wc.eq(50).rename('builtup_fraction');
Export.image.toDrive({
  image: builtup,
  description: 'WorldCover_builtup_2021_005deg',
  folder: folder,
  fileNamePrefix: 'WorldCover_builtup_2021_005deg',
  region: globe, scale: scale, crs: crs,
  maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// ---- 2. WorldPop 2020 population density ----
var pop = ee.ImageCollection('WorldPop/GP/100m/pop')
  .filterDate('2020-01-01', '2020-12-31')
  .mosaic()
  .rename('population');
Export.image.toDrive({
  image: pop,
  description: 'WorldPop_2020_005deg',
  folder: folder,
  fileNamePrefix: 'WorldPop_2020_005deg',
  region: globe, scale: scale, crs: crs,
  maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// ---- 3. MODIS Land Cover 2020 -> cropland fraction (IGBP 12, 14) ----
var lc = ee.ImageCollection('MODIS/061/MCD12Q1')
  .filterDate('2020-01-01', '2020-12-31')
  .first()
  .select('LC_Type1')
  .rename('landcover_igbp');
var cropland = lc.eq(12).or(lc.eq(14)).rename('cropland_fraction');
Export.image.toDrive({
  image: cropland,
  description: 'MODIS_cropland_2020_005deg',
  folder: folder,
  fileNamePrefix: 'MODIS_cropland_2020_005deg',
  region: globe, scale: scale, crs: crs,
  maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// ---- 4. TROPOMI NO2 2020 annual mean ----
var no2 = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_NO2')
  .filterDate('2020-01-01', '2020-12-31')
  .select('tropospheric_NO2_column_number_density')
  .mean()
  .rename('trop_no2');
Export.image.toDrive({
  image: no2,
  description: 'TROPOMI_NO2_2020_005deg',
  folder: folder,
  fileNamePrefix: 'TROPOMI_NO2_2020_005deg',
  region: globe, scale: scale, crs: crs,
  maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// ---- 5. GFW vessel hours 2017 -- THIS VERSION FAILED, see header ----
var gfw = ee.ImageCollection('GFW/GFF/V1/vessel_hours')
  .filterDate('2017-01-01', '2017-12-31')
  .select(['fishing', 'trawlers', 'drifting_longlines',
           'fixed_gear', 'purse_seines', 'squid_jigger'])
  .sum()
  .reduce(ee.Reducer.sum())
  .rename('vessel_hours');
Export.image.toDrive({
  image: gfw,
  description: 'GFW_vessel_hours_2017_005deg',
  folder: folder,
  fileNamePrefix: 'GFW_vessel_hours_2017_005deg',
  region: globe, scale: scale, crs: crs,
  maxPixels: 1e9, fileFormat: 'GeoTIFF'
});
