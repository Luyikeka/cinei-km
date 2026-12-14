#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH -p interactive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 02:30:00
#SBATCH -J gcf_week
#SBATCH --array=0-16
#SBATCH -o logs/gcf_week.%A_%a.o
# overnight_week_s8.md Phase 0: GEOS-CF for the week 17 Jan 00 UTC - 25 Jan 00 UTC, the days missing from the existing
# caches (which hold 17-21 Jan), into NEW cache directories under s8_icon/week/inputs (existing day files are linked there,
# nothing existing is rewritten). Same fetchers, box, levels and stamps as before:
#   hox   (fetch_geoscf_window.py, as icon-sens/voc/slurm/fetch_geoscf_hox.sh): 16, 22, 23, 24 Jan; 25 Jan hour 0 (00:30)
#   extra (fetch_geoscf_s8_extra.py: h2o2, hno3, pan, n2o5): 16, 21, 22, 23, 24 Jan; 25 Jan hour 0
#   o3v72 (fetch_geoscf_o3_v72.py): 17 Jan with --met (chem-init at 17T00), 21-24 Jan; 25 Jan hour 0 (00:00)
set -uo pipefail
PY=${CINEI_PYTHON:-python}
S=${CINEI_WORK}/s8_icon; I=$S/week/inputs
TASKS=("hox 2021-01-16 24" "hox 2021-01-22 24" "hox 2021-01-23 24" "hox 2021-01-24 24" "hox 2021-01-25 1"
       "extra 2021-01-16 24" "extra 2021-01-21 24" "extra 2021-01-22 24" "extra 2021-01-23 24" "extra 2021-01-24 24" "extra 2021-01-25 1"
       "o3met 2021-01-17 24" "o3 2021-01-21 24" "o3 2021-01-22 24" "o3 2021-01-23 24" "o3 2021-01-24 24" "o3 2021-01-25 1")
set -- ${TASKS[${SLURM_ARRAY_TASK_ID}]}
KIND=$1; DAY=$2; HOURS=$3
echo "task ${SLURM_ARRAY_TASK_ID}: $KIND $DAY $HOURS h"
case $KIND in
  hox)   cd ${CINEI_WORK}/icon-sens && $PY -B -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_window.py" --start $DAY --end $DAY --hours $HOURS --cache-dir $I/geoscf_hox \
           --extra-chm ho2_mmr,alk4,prpe,isop,ald2,rcho,mek,hcho,hno2,no,no2,co,ch4,o3 ;;
  extra) $PY -B -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_s8_extra.py" --day $DAY --hours $HOURS --cache-dir $I/geoscf_extra ;;
  o3met) $PY -B -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_o3_v72.py" --day $DAY --hours $HOURS --met --cache-dir $I/geoscf_o3v72 ;;
  o3)    $PY -B -u "${CINEI_REPO}/06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_o3_v72.py" --day $DAY --hours $HOURS --cache-dir $I/geoscf_o3v72 ;;
esac
rc=$?
echo "### fetch $KIND $DAY exit $rc"
exit $rc
