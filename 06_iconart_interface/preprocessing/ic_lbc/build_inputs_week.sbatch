#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=03:30:00
#SBATCH -J s8_week_in
#SBATCH -o logs/build_inputs_%x_%j.o
# overnight_week_s8.md Phase 0: S8 chem-init at 2021-01-17T00 and S8 MECCA LBC 17T00..25T00 (65 stamps, 3-hourly), built
# with the same scripts and method as the 48 h inputs (scripts/geoscf_to_s8_ic.py --top72, scripts/geoscf_to_s8_lbc.py),
# reading the week caches week/inputs/geoscf_{hox,extra,o3v72}. Usage: sbatch build_inputs_week.sbatch r03b05|r02b09
# Check at the end: the LBC files of 18T00..21T00 against the existing 48 h set (cmp; the 21T00 file may differ because
# the old extra cache had no second record there).
set -euo pipefail
G=$1
module load cdo/2.2.2-gcc-11.2.0
export HDF5_USE_FILE_LOCKING=FALSE
PY=${CINEI_PYTHON:-python}
S=${CINEI_WORK}/s8_icon; W=$S/week/inputs; O=$W/$G
C="--cache $W/geoscf_hox --extra $W/geoscf_extra --o3v72 $W/geoscf_o3v72"
mkdir -p $O/wdir_ic $O/wdir_lbc
case $G in
  r03b05)
    ln -sf $S/run/inputs/weights_gencon_161x281_hox_to_9316_r03b05.nc $O/wdir_ic/
    ln -sf $S/run/inputs/weights_gencon_161x281_hox_to_5988_latbc_r03b05.nc $O/wdir_lbc/
    $PY -B -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/geoscf_to_s8_ic.py" --stamp 2021-01-17T00:00 --top72 --out $O/geoscf_IC_20210117T00_r03b05_s8_top72.nc --wdir $O/wdir_ic --nthreads 32 $C
    $PY -B -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/geoscf_to_s8_lbc.py" --out-dir $O/latbc_s8lbc --start 2021-01-17T00 --end 2021-01-25T00 --wdir $O/wdir_lbc --nthreads 32 $C
    OLD=$S/run/inputs/latbc_s8lbc ;;
  r02b09)
    Z=${CINEI_WORK}/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01
    I=$S/S8_5KM_LBCFIX_48H/inputs
    ln -sf $I/wdir_ic/weights_gencon_161x281_hox_to_1008236_r02b09.nc $O/wdir_ic/
    ln -sf $I/wdir_lbc/weights_gencon_161x281_hox_to_76120_latbc_r02b09.nc $O/wdir_lbc/
    $PY -B -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/geoscf_to_s8_ic.py" --stamp 2021-01-17T00:00 --top72 --out $O/geoscf_IC_20210117T00_r02b09_s8_top72.nc \
        --grid-nc $Z/china_lam_cinei_r02b09_DOM01.nc --griddes $I/griddes_r02b09_cells.txt --wdir $O/wdir_ic --label r02b09 --nthreads 32 $C
    $PY -B -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/geoscf_to_s8_lbc.py" --out-dir $O/latbc_s8lbc --start 2021-01-17T00 --end 2021-01-25T00 --nthreads 32 \
        --forcing ${CINEI_WORK}/era5_china/latbc --griddes $I/griddes_r02b09_latbc.txt \
        --strip-nc $Z/china_lam_cinei_r02b09_DOM01_latbc.grid.nc --wdir $O/wdir_lbc --label latbc_r02b09 $C
    OLD=$I/latbc_s8lbc_r02b09 ;;
  *) echo "grid must be r03b05 or r02b09"; exit 2 ;;
esac
echo "LBC files: $(ls $O/latbc_s8lbc/forcing_ML_*_lbc.nc | wc -l) (expected 65); $(du -sh $O/latbc_s8lbc | cut -f1)"
n=0; same=0
for f in $OLD/forcing_ML_*_lbc.nc; do b=$(basename $f); n=$((n+1)); if cmp -s $f $O/latbc_s8lbc/$b; then same=$((same+1)); else echo "differs from the 48 h set: $b"; fi; done
echo "comparison with the 48 h LBC set: $same of $n files byte-identical"
ls -la $O
