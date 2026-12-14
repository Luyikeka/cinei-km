# 04 Downscaling

Split of the 0.1° sector fields to 0.05° with proxy weights, provincial
anchoring, and the NetCDF writer for `NOX_xgboost_005deg_2020_v4.nc`
(GNFR sectors). The code is in the shared package of stage 3:

- `../03_ml_xgboost/src/v4/v4_20_weights.py`: within-parent weights and the fallback chain.
- `../03_ml_xgboost/src/v4/v4_30_split.py`: dasymetric split and provincial anchoring.
- `../03_ml_xgboost/src/v4/v4_50_write.py`: NetCDF writer.
- `../03_ml_xgboost/src/v4/v4_99_accept.py`: acceptance tests.
- `../03_ml_xgboost/slurm/run_v4_sens.sh`, `run_v4_step2.sh`: anchor sensitivity and validation.
- `v4_design.md`: design note of the v4 product.

Details: `docs/04_downscaling.md`.
