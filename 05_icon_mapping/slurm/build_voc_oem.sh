#!/bin/bash
#SBATCH --job-name=voc_p3oem
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --mem=96G
#SBATCH --account=CHANGE_ME
#SBATCH --output=voc/slurm/logs/build_voc_oem_%j.out

# P3: speciate the 2021 anchored NMVOC product and build the OEM emission file.
# The cost is one CDO gencon from 1000x1600 at 0.05 deg onto the target cells
# plus a country_ids point-in-polygon join. 16 cores x 3 h = 0.19 node-hours.
#   sbatch voc/slurm/build_voc_oem.sh ZONDA /work/.../china_lam_cinei_r02b09_DOM01.nc
# The label MUST distinguish grids of equal cell count: zonda and china_lam_v2
# both have 1,008,236 cells with different geometry.
set -euo pipefail
LABEL=${1:-ZONDA}
GRID=${2:-${CINEI_WORK}/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01/china_lam_cinei_r02b09_DOM01.nc}
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate ${CINEI_CONDA_ENV:-cinei-icon-workflow}
cd ${CINEI_WORK}/icon-sens
python -u "${CINEI_REPO}/05_icon_mapping/src/build_voc_oem.py" --label "$LABEL" --grid "$GRID" --nthreads 16
python -u "${CINEI_REPO}/05_icon_mapping/src/validate_oem_inputs.py" \
    --emissions "inputs/oem/VOC_cinei_${LABEL}_2021.nc" \
    --profiles inputs/oem \
    --xml inputs/xml/tracers_voc_oem.xml
