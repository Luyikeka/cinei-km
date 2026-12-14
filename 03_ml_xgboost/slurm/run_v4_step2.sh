#!/bin/bash
#SBATCH --job-name=v4_step2
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --mem=16G
#SBATCH --account=CHANGE_ME
#SBATCH --output=slurm/logs/v4_step2_%j.out
set -euo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
cd "${CINEI_REPO}/03_ml_xgboost"
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}
export PYTHONPATH=src:${PYTHONPATH:-}
echo "### v4 Step 2: point-source validation of the SHIPPED product at 0.05 deg"
python src/v4/v4_step2.py
