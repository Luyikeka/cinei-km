# Stage 7: evaluation

**Inputs.** CNEMC hourly data (not distributed) under `$CINEI_WORK/obs/cnemc`;
model output of the S8 runs; TROPOMI NO2 L3 composite for the satellite check.

**Outputs.** Station-cell files, NMB / R tables (JSON, text), figures.

**Run.**
```bash
python cnemc_prep/cnemc_raw_ascii.py --raw $CINEI_WORK/obs/cnemc/raw --out ...
python cnemc_prep/cnemc_stations.py  --raw $CINEI_WORK/obs/cnemc/raw --out ...
python cnemc_prep/cnemc_station_cells.py --stations <monthly file> ...
python cnemc/cnemc_compare.py        # 50 km, cell-hour method
python cnemc/stage3_cnemc.py         # 5 km, cell-hour method
python cnemc/week_analysis.py        # week runs, both methods
python figures/fig_5km_vs_50km.py
sbatch satellite/trnox_tropomi.sh
```
See the docstring of each script for its arguments.
