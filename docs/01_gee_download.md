# Stage 1: satellite and auxiliary data

**Inputs.** An Earth Engine account and Cloud project; OSM roads (`roads_cn.gpkg`);
ERA5 model-level wind; GEOS-CF NO2 (OPeNDAP).

**Outputs.** GeoTIFFs under `$CINEI_WORK/cinei_v2.1/{static/proxy,gee_exports}`;
the feature table `features_005/cinei_v21_features_all_005.parquet`;
`ddf_cold` / `ddf_warm` under `ddf_feature/outputs/ddf`.

**Run.**

1. Run the scripts in `gee_code_editor/` in the Earth Engine Code Editor and
   download the exports from Drive.
2. Regrid and merge:
   ```bash
   python regrid/resample_advanced_to_ref.py
   python regrid/cinei_v21_align_old_features.py
   python regrid/cinei_v21_regrid_local_v2.py
   python regrid/cinei_v21_roads_local_v4.py
   python regrid/cinei_v21_merge_table.py
   ```
3. Flux-divergence feature:
   ```bash
   python ddf_feature/src/gee_export_ddf.py --project <your-ee-project> ...
   sbatch ddf_feature/slurm/prep_era5_static.sh
   sbatch ddf_feature/slurm/era5_wind_extract.sh
   sbatch ddf_feature/slurm/fetch_geoscf.sh
   sbatch ddf_feature/slurm/run_ddf_production.sh
   sbatch ddf_feature/slurm/run_aggregate_ddf.sh
   ```

**Known gaps.** No script exists for `WRI_thermal_capacity_005deg.tif`, for the
2016 version of `GFW_vessel_hours`, or for `MODIS_LST_winter` (candidate only).
