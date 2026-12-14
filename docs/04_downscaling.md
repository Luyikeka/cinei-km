# Stage 4: downscaling

**Inputs.** Sector predictions at 0.1° (stage 3), `anchors.json` (stage 2),
the 0.05° proxies of the feature table (WorldCover, Black Marble night lights,
GHS population, DDf).

**Outputs.** `ddf_feature/outputs/v4/NOX_xgboost_005deg_2020_v4.nc`
(0.05°, GNFR sectors).

**Run.** Part of `sbatch 03_ml_xgboost/slurm/run_v4_build.sh` (see stage 3). Then:
```bash
sbatch 03_ml_xgboost/slurm/run_v4_sens.sh    # MEIC anchor sensitivity
sbatch 03_ml_xgboost/slurm/run_v4_step2.sh   # point-source validation of the written file
```
