#!/bin/bash
#SBATCH --job-name=oem_products
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --mem=64G
#SBATCH --account=CHANGE_ME
#SBATCH --output=logs/oem_products_%j.out
# The 0.05 deg products (NOx on MEIC 2021, NMVOC, CO), the district-heating
# split and the OEM profile sets, in the order of docs/05_icon_mapping.md, with
# the arguments of the original calls. The scripts write their gate files to
# relative paths (voc/gates), so they run from $CINEI_WORK/icon-sens.
# Before the first run: copy 05_icon_mapping/static/emep_country_codes.yaml to
# $CINEI_WORK/cinei_v2.1/static/.
set -euo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}
SRC=${CINEI_REPO}/05_icon_mapping/src
mkdir -p ${CINEI_WORK}/icon-sens/voc/gates ${CINEI_WORK}/icon-sens/inputs/oem
cd ${CINEI_WORK}/icon-sens
python -u $SRC/p2_nox_meic2021.py
python -u $SRC/p2_v4_product.py --n-jobs 16
python -u $SRC/p2_co_product.py
python -u $SRC/heating_profile.py
python -u $SRC/split_district_heating.py
python -u $SRC/build_oem_profiles.py
python -u $SRC/make_oem_profiles.py
python -u $SRC/make_oem_profiles_china.py --in-dir inputs/oem --out-dir inputs/oem/china_dh \
    --json voc/gates/oem_profiles_china_dh.json
