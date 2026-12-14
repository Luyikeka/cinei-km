#!/bin/bash
#SBATCH -A CHANGE_ME
#SBATCH -p interactive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH -t 02:00:00
#SBATCH -J trnoxsat
#SBATCH -o logs/trnox_tropomi.%j.o
set -uo pipefail
# First science look at EMIS72 segment 1: TRNOX column against TROPOMI NO2, and
# the NCP surface diurnal cycle. Analysis only: no model, no model inputs
# touched, and READ-ONLY on segment 1's output, which must survive untouched.
#
# `interactive`, 8 cores, 72 GB: it reads a handful of 3D stamps out of a 109 GB file
# one at a time and holds at most a few of them, so it needs memory rather than
# nodes. CLAUDE.md hard rule 1 is why it is not run on the login node.
#
# Outputs go to the DEV worktree and to a figures directory of their own.
# Nothing is written under /scratch/.../EMIS72, which the running chain owns.
REPO=${CINEI_WORK}/icon-sens-dev
PY=${CINEI_PYTHON:-python}
G=${CINEI_WORK}/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01
RUN=${CINEI_SCRATCH}/icon-sens/EMIS72
TROPOMI=${CINEI_WORK}/cinei_v2.1/ddf_feature/outputs/gee_npz/chn_ddf_no2daily_202101_005deg.npz
# DAYS: every day file written so far. OVER: the overpass days to compare. A day
# the output does not reach is reported as NOT AVAILABLE rather than skipped, so
# re-running after segment 2 picks 20210119 up with no edit here.
DAYS=${DAYS:-20210118,20210119}
OVER=${OVER:-20210118,20210119}
cd "$REPO" || exit 1
mkdir -p voc/gates figures voc/slurm/logs

# -u so the log shows progress while the job runs; without it Python buffers
# stdout to a file and the log sits empty until the job exits
$PY -u "${CINEI_REPO}/07_evaluation/satellite/diag_trnox_tropomi.py" \
  --rundir "$RUN" --prefix EMIS72 \
  --days "$DAYS" --overpass-days "$OVER" --hours-utc 5,6 ${MINDAYS:+--min-valid-days "$MINDAYS"} \
  --grid "$G/china_lam_cinei_r02b09_DOM01.nc" \
  --emissions "$RUN/inputs_snapshot/oem_gridded_emissions.nc" \
  --tropomi "$TROPOMI" \
  --out-json "$REPO/voc/gates/emis72_seg1_trnox_tropomi.json" \
  --out-fig "$REPO/figures/emis72_seg1_trnox_vs_tropomi.png"
rc=$?
echo
echo "### trnox/tropomi analysis exit $rc"
exit "$rc"
