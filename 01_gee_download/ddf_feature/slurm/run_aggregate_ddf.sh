#!/bin/bash
#SBATCH --job-name=ddf_agg
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --account=CHANGE_ME
#SBATCH --output=slurm/logs/ddf_agg_%j.out
set -euo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
cd ${CINEI_WORK}/cinei_v2.1/ddf_feature
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}
export PYTHONPATH="${CINEI_REPO}/01_gee_download/ddf_feature/src":${PYTHONPATH:-}
python "${CINEI_REPO}/01_gee_download/ddf_feature/src/aggregate_ddf.py"
