#!/bin/bash
#SBATCH --job-name=era5_prep
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --mem=8G
#SBATCH --account=CHANGE_ME
#SBATCH --output=slurm/logs/era5_prep_%j.out

# One-time preparation for the ERA5 500 m AGL wind extraction:
#   1. Precompute N320 -> china025 bilinear remap weights (source grid is the
#      same reduced Gaussian N320 for all pl and sf ERA5 fields, so one weights
#      file serves every variable).
#   2. Remap the ERA5 surface geopotential invariant (code 129) to china025 and
#      convert to surface geopotential HEIGHT Hs [m] = z_s / g0. Used by the
#      500 m AGL vertical interpolation as the above-ground reference.
# Not part of the per-day array; run this once before the array job.

set -euo pipefail
module purge
module load cdo/2.2.2-gcc-11.2.0

ROOT=${CINEI_WORK}/cinei_v2.1/ddf_feature
GRID=$ROOT/src/china025_grid.txt
OUT=$ROOT/data/era5           # gitignored; regenerable
mkdir -p "$OUT" "$ROOT/slurm/logs"

G0=9.80665                    # standard gravity [m/s2]
SAMPLE=/pool/data/ERA5/E5/pl/an/1H/131/E5pl00_1H_2019-07-01_131.grb
ZSFC=/pool/data/ERA5/E5/sf/an/IV/129/E5sf00_IV_INVARIANT_129.grb

echo "[1/2] genbil weights N320 -> china025"
cdo -s genbil,"$GRID" -setgridtype,regular -sellevel,85000 -selhour,5 \
    "$SAMPLE" "$OUT/weights_n320_china025.nc"

echo "[2/2] surface geopotential height Hs [m] on china025"
cdo -s -f nc4 -z zip_1 \
    divc,$G0 \
    -remap,"$GRID","$OUT/weights_n320_china025.nc" \
    -setgridtype,regular \
    "$ZSFC" "$OUT/hs_surface_height_china025.nc"

echo "done:"
ls -lh "$OUT/weights_n320_china025.nc" "$OUT/hs_surface_height_china025.nc"
