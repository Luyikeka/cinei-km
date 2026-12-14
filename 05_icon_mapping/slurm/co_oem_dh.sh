#!/bin/bash
#SBATCH -A CHANGE_ME
#SBATCH -p interactive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH -t 03:00:00
#SBATCH -J co_oem_dh
#SBATCH -o logs/co_oem_dh.%j.o
set -uo pipefail
# The EMIS60 OEM gridded emission file: NOx on the MEIC 2021 anchor, and
# district heating as its own category in both NOx and CO.
#
# Differs from voc/slurm/co_oem.sh (which built EMIS72's file) in three inputs
# and the output name. Nothing it reads or writes is a file EMIS72 used:
#   --product      the CO product with 供热 split out of CO_INDUSTRY
#   --nox-product  the MEIC 2021 anchored NOx product, 供热 split out of NOx_B
#   --profile-dir  inputs/oem/china_dh, which carries GNFR_DH_*
#   --out          a new file; inputs/oem/VOCCO_cinei_ZONDA_2021.nc is untouched
REPO=${CINEI_WORK}/icon-sens
DEV=${CINEI_WORK}/icon-sens-dev
PY=${CINEI_PYTHON:-python}
VD=${CINEI_WORK}/voc_data/products
mkdir -p "$DEV"
cd "$DEV" || exit 1
mkdir -p "$DEV/voc/slurm/logs"
$PY "${CINEI_REPO}/05_icon_mapping/src/build_co_oem.py" --nthreads 16 \
  --product   "$VD/CO_cinei_005deg_2021_v4_dh.nc" \
  --nox-product "$VD/NOX_meic2021_dh_005deg_v4shape.nc" \
  --profile-dir "$REPO/inputs/oem/china_dh" \
  --weight-dir  "$REPO/inputs/weights" \
  --voc-oem     "$REPO/inputs/oem/VOC_cinei_ZONDA_2021.nc" \
  --out         "$REPO/inputs/oem/VOCCO_NOXMEIC2021_DH_ZONDA_2021.nc" \
  --gate        "$DEV/voc/gates/co_oem_zonda_noxmeic2021_dh.json"
echo "### build_co_oem (DH) exit $?"
