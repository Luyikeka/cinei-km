# 01 Satellite and auxiliary data

Earth Engine exports and the local regridding that builds the 43-feature
table on the 0.05° grid (1600 x 1000 cells, origin 70°E / 60°N).

- `gee_code_editor/`: Earth Engine Code Editor scripts (JavaScript), see the
  status table below.
- `regrid/`: local regridding of the exports and the merge into the feature
  table. The two `*_bands.txt` files plus road density define the 43 features.
- `ddf_feature/`: NO2 flux-divergence feature for the energy sector (daily
  TROPOMI NO2 export with the Earth Engine Python API, ERA5 wind, GEOS-CF).

## Status of the Earth Engine scripts

| Script | Status |
|---|---|
| `gee_code_editor/newfeatures@7300999.js` | saved Code Editor revision |
| `gee_code_editor/chat_20260429_proxy_batch1.js` | **unverified, to be replaced** |
| `gee_code_editor/chat_20260502_proxy_batch2.js` | **unverified, to be replaced** |
| `gee_code_editor/chat_20260505_advanced5.js` | **unverified, to be replaced** |

The three unverified files are recovered copies; they may differ from the
scripts that produced the exports. The original scripts will replace them.

## Missing exports

No script is included yet for these three products of the feature table:

| Product | Note |
|---|---|
| `WRI_thermal_capacity_005deg.tif` | no script found |
| `GFW_vessel_hours_2016_005deg.tif` | the recovered script exports 2017, not 2016 |
| `MODIS_LST_winter_005deg.tif` | only in an unverified copy (`chat_20260502_proxy_batch2.js`) |

Inputs, outputs and commands: `docs/01_gee_download.md`.
