#!/bin/bash
#SBATCH --job-name=ddf_prod
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --account=CHANGE_ME
#SBATCH --output=slurm/logs/ddf_prod_%A_%a.out

# 72-month DDf production run, one array task per month.
#
#   DDf_month = mean_t [ f * u_t . grad(Omega_t) ]        [mol m-2 s-1]
#
# gate-4 compliant: one full DDf per DAY from that day's column and that day's
# overpass wind, averaged afterwards with per-cell valid-day tracking. Cells with
# fewer than MIN_DAYS valid days are marked invalid (zero-filled, mask recorded).
#
# Two envs per task, deliberately: rasterio is BROKEN in cinei_v21 (double-free),
# and geo_io has no xarray. Stage 1 reads the multi-band GeoTIFF in geo_io and
# caches it as npz; stage 2 does the DDf in cinei_v21.
#
# Success metric, tracked PER MONTH: the coal-plant percentile rank written into
# outputs/ddf/ddf_<ym>_daily_stats.json. Collect with src/collect_ddf_stats.py.
#
#   sbatch --array=0-71%12 slurm/run_ddf_production.sh
# Rerun a single month:
#   sbatch --array=6 slurm/run_ddf_production.sh

set -euo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
cd ${CINEI_WORK}/cinei_v2.1/ddf_feature
mkdir -p slurm/logs outputs/ddf outputs/gee_npz

MIN_DAYS=5

# array index 0..71 -> 2019-01 .. 2024-12
IDX=${SLURM_ARRAY_TASK_ID}
YEAR=$(( 2019 + IDX / 12 ))
MONTH=$(( IDX % 12 + 1 ))
YM=$(printf "%04d%02d" "$YEAR" "$MONTH")

TIF="data/gee/chn_ddf_no2daily_${YM}_005deg.tif"
NPZ="outputs/gee_npz/chn_ddf_no2daily_${YM}_005deg.npz"
OUT="outputs/ddf/ddf_${YM}_daily_005deg.npz"

echo "=== DDf production: $YM (array idx $IDX) ==="

if [[ -f "$OUT" ]]; then
    echo "$OUT exists, skipping"
    exit 0
fi
if [[ ! -f "$TIF" ]]; then
    echo "FATAL: missing $TIF (rclone the daily export first)" >&2
    exit 1
fi

# stage 1: GeoTIFF -> npz  (geo_io, rasterio)
if [[ ! -f "$NPZ" ]]; then
    echo "--- stage 1: reading $TIF"
    conda activate ${HOME}/.conda/envs/geo_io
    python "${CINEI_REPO}/01_gee_download/ddf_feature/src/read_gee_tif.py" --tif "$TIF"
    conda deactivate
fi

# stage 2: DDf  (cinei_v21, xarray + scipy)
echo "--- stage 2: DDf"
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}
export PYTHONPATH="${CINEI_REPO}/01_gee_download/ddf_feature/src":${PYTHONPATH:-}
python "${CINEI_REPO}/01_gee_download/ddf_feature/src/ddf_gradient.py" --ym "$YM" --daily --min-days "$MIN_DAYS" --stats

echo "=== done $YM ==="
