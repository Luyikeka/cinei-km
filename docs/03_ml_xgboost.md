# Stage 3: ML integration

**Inputs.** The feature table of stage 1; MEIC 0.1° gridded NOx (training
target, licensed); province mask; `ddf_cold` / `ddf_warm`.

**Outputs.** Sector predictions at 0.1° under `ddf_feature/outputs/v4`.

**Run.**
```bash
cd 03_ml_xgboost
python src/v4/v4_00_grids.py      # grid contract and anchors (stage 2)
python src/v4/v4_6b_subcell.py    # selects the sector A weight
sbatch slurm/run_v4_build.sh      # predict, split, write, accept (stages 3 and 4)
```
`run_v4_build.sh` runs `v4_10_predict.py`, `v4_30_split.py`, `v4_50_write.py`
and `v4_99_accept.py` in this order. No saved model is used: the model is
trained in the same job.
