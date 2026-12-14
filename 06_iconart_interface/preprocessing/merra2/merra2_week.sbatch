#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH -p shared
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 01:00:00
#SBATCH -J s8_m2week
#SBATCH -o logs/merra2_week_%j.o
# MERRA-2 AOD550 for the week on both grids; per-segment files for the 5 km run (week/scripts/merra2_week.py).
set -euo pipefail
export TMPDIR=${CINEI_SCRATCH}/tmp HDF5_USE_FILE_LOCKING=FALSE
module load cdo
PY=${CINEI_PYTHON:-python}
$PY -I -B "${CINEI_REPO}/06_iconart_interface/preprocessing/merra2/merra2_week.py" --grid r03b05
$PY -I -B "${CINEI_REPO}/06_iconart_interface/preprocessing/merra2/merra2_week.py" --grid r02b09 --segments
ls -la ${CINEI_WORK}/s8_icon/merra2/r03b05 ${CINEI_WORK}/s8_icon/merra2/r02b09 ${CINEI_WORK}/s8_icon/merra2/r02b09/week_segments
