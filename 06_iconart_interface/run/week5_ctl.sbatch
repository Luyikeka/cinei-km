#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH -p shared
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:40:00
#SBATCH -J s8wk5_ctl
#SBATCH -o logs/ctl_%j.o
# Controller of the 5 km week chain (overnight_week_s8.md Phase B, user decisions of 2026-12-13). Runs after every segment
# (--dependency=afterany:<segment job>) and decides about the next one. It never cancels anything; it only submits.
#   usage: sbatch --dependency=afterany:<JOB> week5_ctl.sbatch <SEG 1..16> <JOB> <ATTEMPT 1|2>
# Rules:
#   - segment COMPLETED with "ICON exit code: 0", zero KPP failures and its restart file: go on;
#   - segment failed at start-up (no "Time step:" line in its log, and not the aerosol-file time error): ONE automatic
#     resubmission of that segment with --switches=1@12:00:00; a second failure of the same segment stops the chain;
#     (for segment 1 the run directory of the failed cold start is first renamed on scratch, nothing is deleted);
#   - any other failure (time limit, crash after the first time step, KPP failures, missing restart): stop;
#   - after segment 1: gate (scripts/week5_gate.py); failure stops the chain;
#   - cap 720 node-h on ACTUAL usage: used = sum of nodes x elapsed (sacct) of all segment jobs of this chain (logs/chain.txt,
#     failed attempts included); the next segment is submitted only if used + its expected cost <= 720 (expected = mean
#     elapsed of the completed segments of the same half-day, or 2:50 / 2:15 for the first of its kind);
#   - after segment 16: the post job (copy with checksums, Phase C analysis).
# Everything is appended to logs/chain.txt; a stop writes logs/STOPPED.txt with the reason.
set -uo pipefail
SEG=$1; JOB=$2; ATT=$3
E=S8_5KM_WEEK_DEPNOX_M2AER
D=${CINEI_WORK}/s8_icon/$E; RUN=${CINEI_SCRATCH}/s8_icon/$E
CH=$D/logs/chain.txt; LOG=$D/logs/s8_5km_wk_$JOB.o
PY=${CINEI_PYTHON:-python}
export TMPDIR=${CINEI_SCRATCH}/tmp HDF5_USE_FILE_LOCKING=FALSE
CAP=720
say() { echo "$(date -Is) $*" | tee -a $CH; }
stop() { say "STOP after segment $SEG (job $JOB, attempt $ATT): $*"; echo "$(date -Is) segment $SEG job $JOB attempt $ATT: $*" >> $D/logs/STOPPED.txt; exit 0; }
# sbatch from inside a job: drop this job's SLURM_*/SBATCH_* variables so that the new job does not inherit its geometry
clean() { ( for v in ${!SLURM_*} ${!SBATCH_*}; do unset $v; done; "$@" ); }
seg_start() { date -u -d "2021-01-17T00:00:00Z + $(( ($1 - 1) * 12 )) hours" +%Y-%m-%dT%H:%M:%SZ; }
seg_file() { echo ${CINEI_WORK}/s8_icon/merra2/r02b09/week_segments/merra2_aod550_r02b09_seg$(printf %02d $1)_$(date -u -d "2021-01-17T00:00:00Z + $(( ($1 - 1) * 12 )) hours" +%Y%m%dT%H).nc; }
seg_limit() { [ $(( $1 % 2 )) -eq 1 ] && echo 03:30:00 || echo 02:50:00; }
submit_seg() {  # $1 segment, $2 attempt, $3 extra sbatch options
  local s=$1 a=$2 lr=.TRUE. j c
  [ $s -eq 1 ] && lr=.FALSE.
  j=$(clean sbatch --parsable --account=${SLURM_JOB_ACCOUNT} -t $(seg_limit $s) $3 "${CINEI_REPO}/06_iconart_interface/run/run_s8_5km_week.sbatch" $E $(seg_start $s) $(seg_start $((s + 1))) $lr prod $(seg_file $s)) || { say "sbatch of segment $s failed"; return 1; }
  c=$(clean sbatch --parsable --account=${SLURM_JOB_ACCOUNT} --dependency=afterany:$j "${CINEI_REPO}/06_iconart_interface/run/week5_ctl.sbatch" $s $j $a) || { say "sbatch of the controller for segment $s failed (segment job $j is queued without a controller)"; return 1; }
  say "SUBMITTED segment $s attempt $a job $j controller $c limit $(seg_limit $s) $3 file $(basename $(seg_file $s))"
}
used_nh() { awk '/SUBMITTED segment/{for(i=1;i<=NF;i++) if($i=="job") print $(i+1)}' $CH | sort -u | paste -sd, - | { read js; [ -n "$js" ] && sacct -j $js -X -n -P --format=ElapsedRaw,NNodes | awk -F'|' '{s+=$1*$2/3600} END{printf "%.2f", s}' || echo 0; }; }

# first call: "week5_ctl.sbatch 0 0 0 [sbatch options]" (run by hand on the login node) submits segment 1
if [ "$SEG" -eq 0 ]; then
  [ -e $RUN ] && { say "run directory $RUN exists; segment 1 not submitted"; exit 1; }
  submit_seg 1 1 "${4:-}"; exit $?   # optional 4th argument: extra sbatch options for segment 1 (e.g. a dependency on the input build)
fi

st=$(sacct -j $JOB -X -n -P --format=State,ElapsedRaw,NNodes | head -1)
state=${st%%|*}; el=$(echo $st | cut -d'|' -f2); nn=$(echo $st | cut -d'|' -f3)
nh=$(awk -v e=$el -v n=$nn 'BEGIN{printf "%.2f", e*n/3600}')
used=$(used_nh)
say "segment $SEG attempt $ATT job $JOB: $state, ${el}s, $nh node-h; chain total $used node-h of $CAP"
okexit=$(grep -a -c "=== ICON exit code: 0" $LOG 2>/dev/null); okexit=${okexit:-0}
if [ "${state%% *}" != "COMPLETED" ] || [ "$okexit" -ne 1 ]; then
  steps=$(grep -a -c "Time step:" $LOG 2>/dev/null); steps=${steps:-0}
  aerr=$(grep -a -c "outside the aerosol file" $LOG 2>/dev/null); aerr=${aerr:-0}
  if [ "$steps" -eq 0 ] && [ "$aerr" -eq 0 ] && [ "$ATT" -eq 1 ] && [ "${state%% *}" != "TIMEOUT" ] && [ "${state%% *}" != "CANCELLED" ]; then
    exp=$(awk -v s=$SEG 'BEGIN{print (s%2==1) ? 2.84*16 : 2.25*16}')
    awk -v u=$used -v e=$exp -v c=$CAP 'BEGIN{exit !(u+e > c)}' && stop "start-up failure, but a resubmission would pass the cap (used $used + expected $exp > $CAP)"
    if [ $SEG -eq 1 ]; then   # the cold start refuses an existing run directory: set the failed one aside on scratch (nothing is deleted)
      ls $RUN/${E}_*.nc >/dev/null 2>&1 && stop "start-up failure of the cold start but output files exist in $RUN (needs a look)"
      mv $RUN ${RUN}_startfail_$JOB && say "run directory of the failed cold start moved to ${RUN}_startfail_$JOB" || stop "could not move $RUN"
    fi
    say "start-up failure (no time step in the log): one automatic resubmission with --switches=1@12:00:00"
    submit_seg $SEG 2 "--switches=1@12:00:00" || stop "resubmission failed"
    exit 0
  fi
  stop "segment not completed (state $state, ICON exit-0 lines $okexit, time steps in log $steps, aerosol-time errors $aerr); no resubmission by rule"
fi
kpp=$(grep -a "S8 KPP status" $LOG | tail -1 | sed 's/.*cumulative *\([0-9.]*\)\. of.*/\1/')
[ "${kpp:-x}" = "0" ] || stop "KPP failures not zero (last status line: '$(grep -a "S8 KPP status" $LOG | tail -1 | cut -c1-160)')"
rst=$RUN/dyn_grid_restart_ATMO_$(date -u -d "$(seg_start $((SEG + 1)))" +%Y%m%dT%H%M%SZ).nc
[ -s "$rst" ] || { [ $SEG -eq 16 ] && [ -s "$RUN/${E}_sfc_20210125T000000Z.nc" ]; } || stop "restart file $rst missing"
grep -a "S8 patch 09" $LOG | grep -a "first/last hour" | tail -1 | cut -c1-200 | tee -a $CH
if [ $SEG -eq 1 ]; then
  $PY -I -B $D/scripts/week5_gate.py $RUN $E $LOG 2>&1 | grep -v "Warning\|warn(" | tee $D/figures/gate_seg1.txt
  [ ${PIPESTATUS[0]} -eq 0 ] || stop "gate after segment 1 FAILED (figures/gate_seg1.txt)"
  say "gate after segment 1 PASS"
fi
if [ $SEG -eq 16 ]; then
  p=$(clean sbatch --parsable --account=${SLURM_JOB_ACCOUNT} $D/scripts/post_week5.sbatch) && say "all 16 segments done ($used node-h); post job $p" || say "all 16 segments done; post job submission FAILED"
  exit 0
fi
n=$((SEG + 1))
exp=$(awk -v par=$((n % 2)) -v def=$([ $((n % 2)) -eq 1 ] && echo 45.33 || echo 36.0) '/^.* segment [0-9]+ attempt [0-9]+ job [0-9]+: COMPLETED/{for(i=1;i<=NF;i++){if($i=="segment")s=$(i+1); if($i=="node-h;")v=$(i-1)} if(s%2==par){t+=v;k++}} END{printf "%.2f", k ? t/k : def}' $CH)
if awk -v u=$used -v e=$exp -v c=$CAP 'BEGIN{exit !(u+e > c)}'; then stop "cap: used $used + expected $exp node-h for segment $n > $CAP; segment $n not submitted"; fi
say "cap check: used $used + expected $exp for segment $n <= $CAP"
submit_seg $n 1 "" || stop "submission of segment $n failed"
