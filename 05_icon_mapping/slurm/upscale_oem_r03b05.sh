#!/bin/bash
#SBATCH -A CHANGE_ME
#SBATCH -p interactive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -J upscale50
#SBATCH -o logs/upscale_oem_r03b05.%j.o
set -uo pipefail
# Amendment 8 Part B, step 1: the W1_CINEI OEM file block-aggregated onto
# china_lam_zonda_r03b05 by the A8.0 rule, with every gate of design A.4, then
# the Layer 2 validator and the XML checker on the result with both tagged
# XMLs. Tiny test: scratchpad tiny_upscale.py, PASS. Writes a NEW file in the
# repo's inputs/oem (not committed: NetCDF), nothing outside the repo.
REPO=${CINEI_WORK}/icon-sens
PY=${CINEI_PYTHON:-python}
GZ=${CINEI_WORK}/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01/china_lam_cinei_r02b09_DOM01.nc
G50=${CINEI_WORK}/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01/china_lam_cinei_r03b05_DOM01.nc
PM=${CINEI_WORK}/cinei_v2.1/static/province_mask
SRC=$REPO/inputs/oem/VOCCO_NOXMEIC2021_DH_ZONDA_2021.nc
OUT=$REPO/inputs/oem/VOCCO_NOXMEIC2021_DH_R03B05_2021.nc
cd "$REPO" || exit 1
mkdir -p voc/gates/a8_partb
[ -e "$OUT" ] && { echo "REFUSING: $OUT exists; remove it by hand if a rebuild is intended" >&2; exit 2; }
rc=0
$PY -u "${CINEI_REPO}/05_icon_mapping/src/upscale_oem_to_grid.py" --fine-grid "$GZ" --coarse-grid "$G50" --emissions "$SRC" \
  --province-nc "$PM/china_province_id_01deg.nc" --province-csv "$PM/province_id_mapping_01deg.csv" \
  --out "$OUT" --json voc/gates/a8_partb/upscale_oem_r03b05.json || rc=1
echo "### upscale exit $rc"
for X in tracers_voc_emis_fs_tagged_sec.xml tracers_voc_noemis_fs_tagged_sec.xml; do
  echo; echo "######## Layer 2 + XML names: $X"
  $PY "${CINEI_REPO}/05_icon_mapping/src/validate_oem_inputs.py" --emissions "$OUT" --profiles inputs/oem/china_dh \
    --xml "inputs/xml/$X" || rc=1
  $PY "${CINEI_REPO}/06_iconart_interface/xml/check_tracer_xml.py" "inputs/xml/$X" || rc=1
done
echo "### upscale_oem_r03b05 exit $rc"
exit $rc
