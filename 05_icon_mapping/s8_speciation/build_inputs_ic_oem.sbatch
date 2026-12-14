#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH -J s8_5km_ic_oem
#SBATCH -o logs/build_ic_oem.%j.o
# S8_5KM_LBCFIX_48H steps 2-3 (zonda R02B09): grid descriptions; S8 chem-init (geoscf_to_s8_ic.py --top72, as at 50 km);
# S8 OEM emissions (build_s8_oem.py on the zonda source of the 50 km file); national totals against the 50 km file.
set -euo pipefail
module load cdo/2.2.2-gcc-11.2.0
PY=${CINEI_PYTHON:-python}
S=${CINEI_WORK}/s8_icon; D=$S/S8_5KM_LBCFIX_48H; I=$D/inputs
Z=${CINEI_WORK}/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01
mkdir -p $I/wdir_ic
$PY -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/make_griddes.py" $Z/china_lam_cinei_r02b09_DOM01.nc $I/griddes_r02b09_cells.txt
$PY -u "${CINEI_REPO}/05_icon_mapping/s8_speciation/build_s8_oem.py" --src ${CINEI_WORK}/icon-sens/inputs/oem/VOCCO_NOXMEIC2021_DH_ZONDA_2021.nc \
    --out $I/S8_OEM_MEIC2021_CINEI_R02B09.nc --label R02B09 --factors-csv $I/s8_oem_factors_r02b09.csv
cmp <(sort $S/mech/s8_oem_factors.csv) <(sort $I/s8_oem_factors_r02b09.csv) && echo "speciation factors identical to 50 km"
$PY -u "${CINEI_REPO}/05_icon_mapping/s8_speciation/check_oem_totals.py" $I/S8_OEM_MEIC2021_CINEI_R02B09.nc $S/run/inputs/S8_OEM_MEIC2021_CINEI_R03B05.nc || echo "OEM TOTALS GATE FAILED"
$PY -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/geoscf_to_s8_ic.py" --stamp 2021-01-18T00:00 --top72 --out $I/geoscf_IC_20210118T00_r02b09_s8_top72.nc \
    --grid-nc $Z/china_lam_cinei_r02b09_DOM01.nc --griddes $I/griddes_r02b09_cells.txt --wdir $I/wdir_ic --label r02b09 --nthreads 32
ls -la $I
