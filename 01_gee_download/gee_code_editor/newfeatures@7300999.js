/**
 * CINEI v2.1 features, PLAN Y: GEE only aggregates loosely (scale-based export).
 * No reduceResolution, no crsTransform. This avoids the "reprojection output
 * too large" / "no valid default projection" / OOM failures.
 *
 * Exact alignment to the 0.05 deg grid, texture and coast distance are all done
 * locally in Python afterwards (see cinei_v21_regrid_local.py).
 *
 * Outputs (to Drive/gee_exports):
 *   v21_005_ntl_blackmarble   nightlight, annual mean (intensive)
 *   v21_005_ghs_built_v       built volume density (m3 per m2, intensive)
 *   v21_005_ghs_pop           population density (people per m2, intensive)
 *   v21_005_dw_classes        Dynamic World crops/trees/grass/bare probs
 *   v21_005_sea               water mask (0 to 1)
 *   v21_005_gppd_points.csv   power plant points (lon, lat, capacitymw, fuel1)
 * Point-source NOx (your 124 plants) is binned locally from the CSV you have.
 */

var CRS = 'EPSG:4326';
var region = ee.Geometry.Rectangle([70, 10, 150, 60], CRS, false);
var SCALE = 2000;                         // ~2 km loose grid; local regrids to 0.05
var START = '2020-01-01', END = '2021-01-01';

function expo(img, name) {
  Export.image.toDrive({
    image: img.toFloat(),
    description: name, folder: 'gee_exports', fileNamePrefix: name,
    crs: CRS, scale: SCALE, region: region, maxPixels: 1e13
  });
}

// 1. VIIRS Black Marble nightlight (daily VNP46A2 -> annual MEAN; mean is a
//    streaming reducer, much lighter than median, no OOM)
var ntl = ee.ImageCollection('NASA/VIIRS/002/VNP46A2')
  .filterDate(START, END).select('Gap_Filled_DNB_BRDF_Corrected_NTL')
  .mean().rename('ntl_blackmarble');
expo(ntl, 'v21_005_ntl_blackmarble');

// 2. GHSL built volume -> density (m3 per m2). Intensive, so coarsening by the
//    export pyramid (mean) is correct; multiply by cell area locally if needed.
var builtV = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_V/2020').select('built_volume_total');
expo(builtV.divide(ee.Image.pixelArea()).rename('ghs_built_v_density'), 'v21_005_ghs_built_v');

// 3. GHSL population -> density (people per m2). Same reason.
var pop = ee.Image('JRC/GHSL/P2023A/GHS_POP/2020').select('population_count');
expo(pop.divide(ee.Image.pixelArea()).rename('ghs_pop_density'), 'v21_005_ghs_pop');

// 4. Dynamic World class probabilities (annual mean)
var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
  .filterDate(START, END).filterBounds(region)
  .select(['crops', 'trees', 'grass', 'bare']).mean()
  .rename(['dw_crops', 'dw_trees', 'dw_grass', 'dw_bare']);
expo(dw, 'v21_005_dw_classes');

// 5. Water mask (JRC max_extent: 1 = ever water, 0 = land). Local makes sea_frac
//    and distance to coast from this.
var water = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('max_extent').unmask(0).rename('sea');
expo(water, 'v21_005_sea');

// 6. Power plant points as a table (rasterised locally onto the exact grid).
var gppd = ee.FeatureCollection('WRI/GPPD/power_plants').filterBounds(region)
  .map(function(f) {
    var c = f.geometry().centroid(100).coordinates();
    return f.set('lon', c.get(0), 'lat', c.get(1));
  });
Export.table.toDrive({
  collection: gppd, description: 'v21_005_gppd_points',
  folder: 'gee_exports', fileFormat: 'CSV',
  selectors: ['lon', 'lat', 'capacitymw', 'fuel1']
});

Map.setCenter(110, 35, 4);
Map.addLayer(ntl, {min: 0, max: 50, palette: ['000000', 'ffff00']}, 'nightlight', false);
print('6 export tasks created (5 images + 1 table). Run each in the Tasks tab.');