#!/bin/bash
#SBATCH --job-name=era5_wind
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --account=CHANGE_ME
#SBATCH --array=0-71%12
#SBATCH --output=slurm/logs/era5_wind_%A_%a.out

# ERA5 wind extraction for the DDf feature, one array task per month over
# 2019-01 .. 2024-12 (72 tasks). Per day, at the China overpass window
# (05 and 06 UTC), extract:
#   - pressure-level u (131), v (132), geopotential z (129) on the 16 levels
#     from 1000 to 500 hPa (brackets 500 m AGL everywhere incl. the Tibetan
#     Plateau),
#   - 10 m u (165), v (166).
# Selection order (cheapest first, cdo chain reads right-to-left):
#   selhour 05,06  ->  sellevel 1000..500 hPa  ->  setgridtype regular
#   (expand reduced Gaussian N320 to regular Gaussian)  ->  remap to china025
#   with the precomputed bilinear weights.
# Then interp_500m_agl.py interpolates u,v to 500 m above ground using z and the
# static surface height Hs, and writes the daily product (u500,v500,u10,v10) on
# the china 0.25 grid. The final bilinear resample to 0.05 is deferred to the
# DDf gradient step, not done here.
#
# DO NOT run the full array before the small-domain validation (gate 3): first
# run a single month (e.g. --array=6 for 2019-07, or 2020-01) and check units,
# ranges, and the 500 m interpolation over the Yangtze River Delta.

set -euo pipefail
module purge
module load cdo/2.2.2-gcc-11.2.0
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}   # xarray+numpy only

ROOT=${CINEI_WORK}/cinei_v2.1/ddf_feature
GRID=$ROOT/src/china025_grid.txt
STATIC=$ROOT/data/era5
WEIGHTS=$STATIC/weights_n320_china025.nc
HS=$STATIC/hs_surface_height_china025.nc
POOL=/pool/data/ERA5/E5
LEVS=50000,55000,60000,65000,70000,75000,77500,80000,82500,85000,87500,90000,92500,95000,97500,100000
CDOF="-s -f nc4 -z zip_1"

# month from array index
IDX=${SLURM_ARRAY_TASK_ID:-6}
YEAR=$(( 2019 + IDX / 12 ))
MON=$(( IDX % 12 + 1 ))
MON=$(printf "%02d" $MON)

OUTDIR=$ROOT/outputs/era5_wind/$YEAR
TMP=$(mktemp -d "${SCRATCH:-/scratch/$USER}/era5_${YEAR}${MON}_XXXX" 2>/dev/null || mktemp -d)
mkdir -p "$OUTDIR" "$ROOT/slurm/logs"
trap 'rm -rf "$TMP"' EXIT

echo "task $IDX -> $YEAR-$MON  tmp=$TMP  out=$OUTDIR"
NDAYS=$(cal $((10#$MON)) $YEAR | awk 'NF{d=$NF} END{print d}')

for D in $(seq -w 1 $NDAYS); do
  DATE=$YEAR-$MON-$D
  OUT=$OUTDIR/era5_ddfwind_${DATE}.nc
  [ -s "$OUT" ] && { echo "skip $DATE (exists)"; continue; }

  U=$POOL/pl/an/1H/131/E5pl00_1H_${DATE}_131.grb
  V=$POOL/pl/an/1H/132/E5pl00_1H_${DATE}_132.grb
  Z=$POOL/pl/an/1H/129/E5pl00_1H_${DATE}_129.grb
  U10=$POOL/sf/an/1H/165/E5sf00_1H_${DATE}_165.grb
  V10=$POOL/sf/an/1H/166/E5sf00_1H_${DATE}_166.grb
  for f in "$U" "$V" "$Z" "$U10" "$V10"; do
    [ -s "$f" ] || { echo "MISSING $f, skipping $DATE"; continue 2; }
  done

  # pressure-level fields: hour -> levels -> regular -> remap
  cdo $CDOF remap,"$GRID","$WEIGHTS" -setgridtype,regular -sellevel,$LEVS -selhour,5,6 "$U" "$TMP/u.nc"
  cdo $CDOF remap,"$GRID","$WEIGHTS" -setgridtype,regular -sellevel,$LEVS -selhour,5,6 "$V" "$TMP/v.nc"
  cdo $CDOF remap,"$GRID","$WEIGHTS" -setgridtype,regular -sellevel,$LEVS -selhour,5,6 "$Z" "$TMP/z.nc"
  # surface fields: hour -> regular -> remap
  cdo $CDOF remap,"$GRID","$WEIGHTS" -setgridtype,regular -selhour,5,6 "$U10" "$TMP/u10.nc"
  cdo $CDOF remap,"$GRID","$WEIGHTS" -setgridtype,regular -selhour,5,6 "$V10" "$TMP/v10.nc"

  python "${CINEI_REPO}/01_gee_download/ddf_feature/src/interp_500m_agl.py" \
      --u "$TMP/u.nc" --v "$TMP/v.nc" --z "$TMP/z.nc" \
      --u10 "$TMP/u10.nc" --v10 "$TMP/v10.nc" --hs "$HS" \
      --height 500 --out "$OUT"
  echo "wrote $OUT"
done
echo "task $IDX done"
