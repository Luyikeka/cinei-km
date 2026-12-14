#!/bin/bash
#SBATCH --job-name=v4_sens
#SBATCH --partition=interactive
#SBATCH --ntasks=1 --cpus-per-task=8 --time=00:30:00 --mem=32G --account=CHANGE_ME
#SBATCH --output=slurm/logs/v4_sens_%j.out
set -euo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
cd "${CINEI_REPO}/03_ml_xgboost"
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}
export PYTHONPATH=src:${PYTHONPATH:-}
for k in sensitivity_meic_grid sensitivity_meic_accounts; do
  echo "=============== $k"
  python src/v4/v4_30_split.py $k
done
