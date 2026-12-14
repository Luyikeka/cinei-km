#!/bin/bash
#SBATCH --job-name=v4_build
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --mem=64G
#SBATCH --account=CHANGE_ME
#SBATCH --output=slurm/logs/v4_build_%j.out
set -euo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
cd "${CINEI_REPO}/03_ml_xgboost"
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}
export PYTHONPATH=src:${PYTHONPATH:-}
echo "### stage 10: mask first, predict at 0.1"
python src/v4/v4_10_predict.py
echo
echo "### stage 30+40: dasymetric split to 0.05, provincial anchoring"
python src/v4/v4_30_split.py
echo
echo "### stage 50: write NetCDF (metadata generated, totals asserted)"
python src/v4/v4_50_write.py
echo
echo "### stage 99: acceptance"
python src/v4/v4_99_accept.py
