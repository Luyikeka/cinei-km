# Stage 2: economic statistics

**Inputs.** GADM province polygons; CINEI v1.1 `NOx_2020.nc` (0.25°);
MEIC 0.1° gridded NOx and the MEIC provincial account table (both licensed,
not distributed), under `$CINEI_EMISSION_DATA`.

**Outputs.** `static/province_mask/china_province_id_01deg.nc`;
`ddf_feature/outputs/v4/{grids.npz,anchors.json}`.

**Run.**
```bash
python 02_statistics/build_province_id_01deg.py
python 03_ml_xgboost/src/v4/v4_00_grids.py
```
