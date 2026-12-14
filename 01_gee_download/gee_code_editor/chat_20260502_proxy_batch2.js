// ============================================================================
// PROVENANCE (added 2026-10-03, do not edit below this header)
// Source : claude.ai chat "CINEI v2.1开发中的气候数据处理"
//          https://claude.ai/chat/950f1d2e-832d-4e29-9aa6-4c00958fad98
//          turn 403 (12-proxy batch) and turn 405 (GAIA fix)
// Drive  : CINEI_v2, outputs dated 2026-05-02 ~16:17-16:39 UTC
// Status : CANDIDATE RECIPE as proposed in chat. UNVERIFIED until the Phase 1
//          consistency gate passes. The Code Editor script LST_dem_winter
//          (repo users/<gee-user>/L3_NO2) may be the version actually run for
//          the LST/SRTM part; if so, it takes precedence over this file.
// Notes for the inventory:
//   - old_MODIS_LST_winter: Nov-Feb (calendarRange 11..2 wraps), MOD11A2
//     LST_Day_1km, filterDate 2019-01-01..2021-12-31, i.e. a 3-year winter
//     composite, not a single year.
//   - MODIS_fire_count_2020 is exported here but is not in the cc RNF list;
//     check whether it entered the training table.
//   - GAIA: the ImageCollection version (block 9) errors; block 9b is the fix.
// ============================================================================

var globe = ee.Geometry.BBox(-180, -90, 180, 90);
var scale = 5565;
var crs = 'EPSG:4326';
var folder = 'CINEI_v2';

// --- 1. NDVI annual mean 2020 ---
var ndvi = ee.ImageCollection('MODIS/061/MOD13A2')
  .filterDate('2020-01-01', '2020-12-31')
  .select('NDVI').mean().multiply(0.0001).rename('ndvi');
Export.image.toDrive({
  image: ndvi, description: 'MODIS_NDVI_mean_2020_005deg',
  folder: folder, fileNamePrefix: 'MODIS_NDVI_mean_2020_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 2. NDVI seasonal amplitude (max - min) ---
var ndvi_coll = ee.ImageCollection('MODIS/061/MOD13A2')
  .filterDate('2020-01-01', '2020-12-31').select('NDVI');
var ndvi_amp = ndvi_coll.max().subtract(ndvi_coll.min())
  .multiply(0.0001).rename('ndvi_amplitude');
Export.image.toDrive({
  image: ndvi_amp, description: 'MODIS_NDVI_amplitude_2020_005deg',
  folder: folder, fileNamePrefix: 'MODIS_NDVI_amplitude_2020_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 3. Copernicus crop fraction (continuous %) ---
var cropfrac = ee.Image('COPERNICUS/Landcover/100m/Proba-V-C3/Global/2019')
  .select('crops-coverfraction').rename('crop_fraction_pct');
Export.image.toDrive({
  image: cropfrac, description: 'Copernicus_cropfrac_2019_005deg',
  folder: folder, fileNamePrefix: 'Copernicus_cropfrac_2019_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 4. TROPOMI SO2 annual mean 2020 ---
var so2 = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_SO2')
  .filterDate('2020-01-01', '2020-12-31')
  .select('SO2_column_number_density').mean().rename('trop_so2');
Export.image.toDrive({
  image: so2, description: 'TROPOMI_SO2_2020_005deg',
  folder: folder, fileNamePrefix: 'TROPOMI_SO2_2020_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 5. MODIS LST winter mean (heating demand proxy) ---
var lst = ee.ImageCollection('MODIS/061/MOD11A2')
  .filter(ee.Filter.calendarRange(11, 2, 'month'))
  .filterDate('2019-01-01', '2021-12-31')
  .select('LST_Day_1km').mean().multiply(0.02)
  .subtract(273.15).rename('lst_winter_celsius');
Export.image.toDrive({
  image: lst, description: 'MODIS_LST_winter_005deg',
  folder: folder, fileNamePrefix: 'MODIS_LST_winter_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 6. SRTM elevation ---
var dem = ee.Image('USGS/SRTMGL1_003').select('elevation').rename('elevation_m');
Export.image.toDrive({
  image: dem, description: 'SRTM_elevation_005deg',
  folder: folder, fileNamePrefix: 'SRTM_elevation_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 7. SRTM slope ---
var slope = ee.Terrain.slope(dem).rename('slope_degrees');
Export.image.toDrive({
  image: slope, description: 'SRTM_slope_005deg',
  folder: folder, fileNamePrefix: 'SRTM_slope_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 8. MODIS fire count 2020 ---
var fire = ee.ImageCollection('MODIS/061/MOD14A1')
  .filterDate('2020-01-01', '2020-12-31')
  .select('FireMask');
var fire_count = fire.map(function(img) {
  return img.gte(7).rename('fire');
}).sum().rename('fire_count_2020');
Export.image.toDrive({
  image: fire_count, description: 'MODIS_fire_count_2020_005deg',
  folder: folder, fileNamePrefix: 'MODIS_fire_count_2020_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 9. GAIA impervious surface (ERRORS: GAIA is an Image) -- see 9b ---
// var gaia = ee.ImageCollection('Tsinghua/FROM-GLC/GAIA/v10')
//   .mosaic().rename('impervious_year');

// --- 9b. GAIA fix (turn 405), task description GAIA_impervious_2020_005deg_v2 ---
var gaia = ee.Image('Tsinghua/FROM-GLC/GAIA/v10').rename('impervious_year');
var impervious = gaia.lte(2020).and(gaia.gt(0)).rename('impervious_2020');
Export.image.toDrive({
  image: impervious,
  description: 'GAIA_impervious_2020_005deg_v2',
  folder: 'CINEI_v2',
  fileNamePrefix: 'GAIA_impervious_2020_005deg',
  region: ee.Geometry.BBox(-180, -90, 180, 90),
  scale: 5565, crs: 'EPSG:4326',
  maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 10. TROPOMI CH4 annual mean 2020 ---
var ch4 = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_CH4')
  .filterDate('2020-01-01', '2020-12-31')
  .select('CH4_column_volume_mixing_ratio_dry_air').mean()
  .rename('trop_ch4');
Export.image.toDrive({
  image: ch4, description: 'TROPOMI_CH4_2020_005deg',
  folder: folder, fileNamePrefix: 'TROPOMI_CH4_2020_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 11. GHSL building height 2018 ---
var bh = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_H/2018')
  .select('built_height').rename('building_height_m');
Export.image.toDrive({
  image: bh, description: 'GHSL_building_height_2018_005deg',
  folder: folder, fileNamePrefix: 'GHSL_building_height_2018_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});

// --- 12. GHSL building volume 2020 ---
var bv = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_V/2020')
  .select('built_volume_total').rename('building_volume_m3');
Export.image.toDrive({
  image: bv, description: 'GHSL_building_volume_2020_005deg',
  folder: folder, fileNamePrefix: 'GHSL_building_volume_2020_005deg',
  region: globe, scale: scale, crs: crs, maxPixels: 1e9, fileFormat: 'GeoTIFF'
});
