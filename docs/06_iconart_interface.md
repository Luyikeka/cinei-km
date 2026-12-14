# Stage 6: ICON-ART interface

**Inputs.** `icon-2025.10-public` source; CAABA/MECCA 4.6.0; S8 emission files
(stage 5); ICON grids and extpar; ERA5 (DKRZ pool); GEOS-CF chemistry
(OPeNDAP); MERRA-2 `tavg1_2d_aer_Nx` (NASA Earthdata login in `~/.netrc`).

**Outputs.** Patched ICON-ART binary; chemistry IC and LBC files; aerosol
files for Cloud-J; experiment directories under `$CINEI_SCRATCH`.

**Run.**
```bash
# mechanism (see mechanism/README.md), then
./apply_patches.sh $ICON_SRC $KPP_DIR
sbatch build/build_p10.sbatch

# inputs
sbatch preprocessing/ic_lbc/fetch_geoscf_week.sbatch
sbatch preprocessing/ic_lbc/build_inputs_week.sbatch
bash   preprocessing/merra2/fetch_merra2_week.sh
sbatch preprocessing/merra2/merra2_week.sbatch
python preprocessing/make_o3top_table.py

# runs
sbatch run/run_s8_50km_week.sbatch EXPNAME MECCA_XML HOURS OMP none|m2 [ICON_BIN]
sbatch run/week5_ctl.sbatch ...        # 5 km week in 12 h restart segments
```
The final runs use patches 01, 02, 04, 05, 07, 08, 09, 10 and the S8 KPP
modules. The build scripts copy and patch a source tree in the original
layout; adapt them to call `apply_patches.sh`. `week5_ctl.sbatch` also calls an
experiment gate and a post-processing job that are not included.
