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
modules. `build/build_p10.sbatch` builds the tree patched by `apply_patches.sh`
into a new directory; `build_s8.sbatch` is the earlier in-place variant.
`week5_ctl.sbatch` also calls an experiment gate and a post-processing job that
are not included.

**Paths.** Build and run scripts read three optional variables:
`ICON_SRC` (the patched source tree, default `$CINEI_WORK/s8_icon/icon-src-s8-p10`
for the build and `.../icon-src-s8` for the run scripts), `ICON_BUILD` (the build
directory) and `ICON_BIN` (the binary). Set all three when the tree was patched
with `apply_patches.sh`. Create `logs/` in the submit directory first.

**Settings of the 50 km 48 h runs.** `run/run_s8_smoke_r03b05.sbatch` takes the
run settings from the environment (submit with `--export=ALL`). For
`S8_M2AER_DEPNOX_48H`:
```bash
export NUM_LEV=80 HTOP_THCKNLIMIT=14000. HBOT_QVSUBSTEP=6000. RAYLEIGH_COEFF=5.0
export INIT_LATBC_FROM_FG=.FALSE.
export CHEMINIT=$CINEI_WORK/s8_icon/run/inputs/geoscf_IC_20210118T00_r03b05_s8_top72.nc
export LATBC_DIR=$CINEI_WORK/s8_icon/run/inputs/latbc_s8lbc
export O3TOP_FILE=$CINEI_WORK/s8_icon/inputs/o3top_cmip6_jan.txt
export CLOUDJ_AERO=1 AERO_DIAG_CELL=5474
export AERO_FILE=$CINEI_WORK/s8_icon/merra2/r03b05/merra2_aod550_r03b05_20210117-21.nc
sbatch --export=ALL run/run_s8_smoke_r03b05.sbatch S8_M2AER_DEPNOX_48H \
    $CINEI_REPO/06_iconart_interface/xml/mecca_tracers_S8_lbc_depnox.xml 48 1
```
The script expects `xml/tracers_noxtot_s8.xml` at `$CINEI_WORK/s8_icon/xml/`
and the emission file of stage 5 at
`$CINEI_WORK/s8_icon/run/inputs/S8_OEM_MEIC2021_CINEI_R03B05.nc`.
