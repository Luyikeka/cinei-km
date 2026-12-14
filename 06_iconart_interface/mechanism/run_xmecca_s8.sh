#!/bin/bash
# Step 3 of the S8 mechanism route: xmecca/KPP for mech/mecca_s8_icon.ini in a
# CAABA/MECCA 4.6.0 installation. Usage: run_xmecca_s8.sh [CAABA_DIR]
# CAABA_DIR defaults to $CINEI_WORK/s8_icon/caaba_4.6.0. The ini file is written
# with the paths expanded, because xmecca does not expand ${CINEI_WORK}.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
C=${1:-${CINEI_WORK}/s8_icon/caaba_4.6.0}
set +u; source "$HERE/env_caaba.sh" >/dev/null 2>&1; set -u
envsubst '${CINEI_WORK}' < "$HERE/mech/mecca_s8_icon.ini" > "$C/mecca/ini/ws_s8_icon.ini"
cd "$C/mecca"
./xmecca ws_s8_icon > xmecca_s8_icon.log 2>&1 || { echo "xmecca exit non-zero"; tail -5 xmecca_s8_icon.log; exit 1; }
grep -q "exit status from KPP is: 0" xmecca_s8_icon.log || { echo "KPP did not exit 0"; exit 1; }
P=smcl/messy_mecca_kpp_parameters.f90
echo "KPP exit 0; $(grep -o 'NSPEC = [0-9]*' $P), $(grep -o 'NVAR = [0-9]*' $P), $(grep -o 'NREACT = [0-9]*' $P)"
