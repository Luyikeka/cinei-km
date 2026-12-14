#!/bin/bash
# xmecca/KPP for one stage in the sx CAABA workspace copy (sx/caaba_4.6.0; s8_icon/caaba_4.6.0 is not touched), then a copy
# of the generated smcl modules to sx/gen/<stage>/smcl. Usage: run_xmecca_sx.sh S7
set -euo pipefail
ST=$1; low=$(echo $ST | tr 'A-Z' 'a-z')
SX=${CINEI_WORK}/s8_icon/sx; C=$SX/caaba_4.6.0
set +u; source ${CINEI_WORK}/caaba-mecca/env_caaba.sh >/dev/null 2>&1; set -u
ln -sf $SX/mech/$ST/mecca_${low}_icon.ini $C/mecca/ini/ws_${low}_icon.ini
mkdir -p $SX/gen/$ST/smcl $SX/logs
cd $C/mecca
./xmecca ws_${low}_icon > $SX/logs/xmecca_$ST.log 2>&1 || { echo "$ST: xmecca exit non-zero"; tail -5 $SX/logs/xmecca_$ST.log; exit 1; }
grep -q "exit status from KPP is: 0" $SX/logs/xmecca_$ST.log || { echo "$ST: KPP did not exit 0"; exit 1; }
cp -p smcl/messy_mecca*.f90 $SX/gen/$ST/smcl/
P=$SX/gen/$ST/smcl/messy_mecca_kpp_parameters.f90
echo "$ST: KPP exit 0; $(grep -o 'NSPEC = [0-9]*' $P), $(grep -o 'NVAR = [0-9]*' $P), $(grep -o 'NFIX = [0-9]*' $P), $(grep -o 'NREACT = [0-9]*' $P), $(grep -o 'LU_NONZERO = [0-9]*' $P)"
