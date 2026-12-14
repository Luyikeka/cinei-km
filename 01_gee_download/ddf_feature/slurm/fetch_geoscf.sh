#!/bin/bash
#SBATCH --job-name=fetch_geoscf
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --account=CHANGE_ME
#SBATCH --output=slurm/logs/fetch_geoscf_%A_%a.out

# GEOS-CF surface NO + NO2 from NCCS OPeNDAP (the GEE htf collection has no NO
# band, so f = NOx/NO2 cannot be built there). Daily 05:30Z records = the
# 05-06 UTC overpass window, matching the ERA5 winds.
#
# Validation (one month):
#   sbatch slurm/fetch_geoscf.sh 2019 7
# Full range (array over years, throttled to 2 concurrent so we do not hammer
# the OPeNDAP server):
#   sbatch --array=0-5%2 slurm/fetch_geoscf.sh

set -euo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}
cd ${CINEI_WORK}/cinei_v2.1/ddf_feature
mkdir -p slurm/logs data/geoscf

if [[ $# -eq 2 ]]; then
    # single-month validation mode
    python "${CINEI_REPO}/01_gee_download/ddf_feature/src/fetch_geoscf_opendap.py" --year "$1" --month "$2" --gate1
else
    YEAR=$((2019 + SLURM_ARRAY_TASK_ID))
    echo "fetching year $YEAR"
    python "${CINEI_REPO}/01_gee_download/ddf_feature/src/fetch_geoscf_opendap.py" --start "${YEAR}01" --end "${YEAR}12"
fi
