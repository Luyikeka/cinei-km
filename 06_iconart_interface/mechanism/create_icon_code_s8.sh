#!/bin/bash
# S8 copy of KIT create_icon_code_oem.sh (ICON-ART GMD 2026, Appendix D; md5 1a361b80...).
# Attribution: modified from create_icon_code_oem.sh in the data package of
# Hoshyaripour et al. (2026), "The atmospheric composition component of the ICON modeling
# framework: ICON-ART version 2025.10", Geosci. Model Dev., 19, 1645-1681,
# https://doi.org/10.5194/gmd-19-1645-2026; KIT RADAR dataset
# https://doi.org/10.35097/yuabhmjfkj38kyen, licensed CC BY 4.0
# (https://creativecommons.org/licenses/by/4.0/). This modified version is under the same licence.
# Every change is marked "S8:"; reasons in s8_icon/REPORT.md section 2.
# S8: stop on the first failing command (the KIT script copied files after a failed gawk)
set -euo pipefail
 
#------------------------------------------------------------------------
function edit_files
{
    typeset replacement_string file_name
    replacement_string=$1
    file_name=$2

    sed "${replacement_string}" ${file_name} > new_filename.txt
    mv new_filename.txt ${file_name}
}
#------------------------------------------------------------------------


############################################
## paths to MECCA and ICON-ART:
# S8: workspace copies (CAABA 4.6.0 copy with the S8-ICON xmecca output; ICON source copy)
MECCA_HOME=${CINEI_WORK}/s8_icon/caaba_4.6.0/mecca
# S8: optional. Empty (default): stop after writing for_icon/ and the XML; pass for_icon/ to
# ../apply_patches.sh as KPP_DIR. Set ICON_ART_HOME to copy into <ICON source>/externals/art as well.
icon_home=${ICON_ART_HOME:-}
S8MECH=${S8MECH:-${CINEI_WORK}/s8_icon/mech}   # S8: override for variants (mech/nobzj)
S8SCRIPTS=$(cd "$(dirname "$0")" && pwd)

# input files:
awk_script=${S8SCRIPTS}/write_tracers_to_xml.awk
# S8: species file = S8 stage.spc (lumped species are not in gas.spc -> mol_weight 1E-3)
chemcomp_file=s8_icon.spc
# S8: CAABA 4.6.0 keeps the table in bm3d/; S8 copy with rows for the 14 lumped species
chemprocess_file=process_gas_s8.tbl
# S8: per-species deposition/washout/init_mode/latbc (replaces the hard-coded MOZART list)
param_file=s8_tracer_params.txt

# output XML file:
xml_file=mecca_tracers.xml
############################################


rm -f $xml_file
rm -f $chemprocess_file

mkdir -p for_icon

ln -sf  ${MECCA_HOME}/smcl/messy_mecca_kpp_parameters.f90 messy_mecca_kpp_parameters.f90
ln -sf  ${S8MECH}/$chemcomp_file $chemcomp_file
ln -sf  ${S8MECH}/$chemprocess_file $chemprocess_file
ln -sf  ${S8MECH}/$param_file $param_file

# -----------------------------------------------------------------------------------
# -- create the XML file with the definitions of the tracers
# -----------------------------------------------------------------------------------

gawk -f $awk_script messy_mecca_kpp_parameters.f90 $chemcomp_file $chemprocess_file $param_file
# S8: the XML must hold NSPEC tracers, with no default molecular weight
nspec=$(grep -o "NSPEC = *[0-9]*" messy_mecca_kpp_parameters.f90 | grep -o "[0-9]*$")
ntr=$(grep -c "<meccatracer " $xml_file)
[ "$ntr" -eq "$nspec" ] || { echo "ERROR: $ntr tracers in $xml_file, NSPEC $nspec"; exit 1; }
if grep -q ">1E-3</mol_weight>" $xml_file; then echo "ERROR: default mol_weight 1E-3 in $xml_file"; exit 1; fi

# calculate checksum of the xml file and include it in the xml file itself as well as in parameters module (see below)
checksum=`md5sum $xml_file`
#remove "tracers.xml" from output
checksum=${checksum/$xml_file/}
# remove space at the end of the string
checksum=${checksum::-2}
sed "s/<tracers>/<tracers checksum=\"${checksum}\">/" $xml_file > new_filename.xml
mv new_filename.xml $xml_file

# ---------------------------------------------------------------------------------------------------------
# -- modify the set path_to_mecca/smcl/messy_mecca_kpp_*.f90 of Fortran files for their use in ICON-ART   
# ---------------------------------------------------------------------------------------------------------

cp ${MECCA_HOME}/smcl/*.f90 for_icon/.

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_function.f90
edit[0]="s/MODULE messy_mecca_kpp_Function/MODULE messy_mecca_kpp_function/" 
edit[1]="s/USE messy_mecca_kpp_Parameters/USE messy_mecca_kpp_parameters/" 
edit[2]="s/MODULE messy_mecca_kpp_function/MODULE messy_mecca_kpp_function \n#ifdef __ICON_ART/" 
edit[3]="/END MODULE messy_mecca_kpp_function/{n;/.*/d}" 
edit[4]="s/END MODULE messy_mecca_kpp_function/#endif \n END MODULE messy_mecca_kpp_function/" 
edit[5]="s/#ifdef __ICON_ART/#ifdef __ICON_ART \n  USE mo_kind,                 ONLY: dp/"  
edit[6]="s/IMPLICIT NONE/IMPLICIT NONE \n  PUBLIC :: Fun\n  PUBLIC :: A/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_function.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_global.f90
edit[0]="s/MODULE messy_mecca_kpp_Global/MODULE messy_mecca_kpp_global/"  
edit[1]="s/USE messy_mecca_kpp_Parameters/USE messy_mecca_kpp_parameters/"  
edit[2]="s/MODULE messy_mecca_kpp_global/MODULE messy_mecca_kpp_global \n#ifdef __ICON_ART/"  
edit[3]="/END MODULE messy_mecca_kpp_global/{n;/.*/d}"  
edit[4]="s/END MODULE messy_mecca_kpp_global/#endif \n END MODULE messy_mecca_kpp_global/"  
edit[5]="s/USE messy_mecca_kpp_parameters, ONLY: dp, NSPEC, NVAR, NFIX, NREACT/USE messy_mecca_kpp_parameters, ONLY:  NSPEC, NVAR, NFIX, NREACT \n  USE mo_kind,                    ONLY:  dp/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_global.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_initialize.f90
edit[0]="s/MODULE messy_mecca_kpp_Initialize/MODULE messy_mecca_kpp_initialize/"  
edit[1]="s/USE messy_mecca_kpp_Parameters/USE messy_mecca_kpp_parameters/"  
edit[2]="s/SUBROUTINE Initialize/SUBROUTINE initialize/"  
edit[3]="s/messy_mecca_kpp_Global/messy_mecca_kpp_global/"  
edit[4]="s/MODULE messy_mecca_kpp_initialize/MODULE messy_mecca_kpp_initialize \n#ifdef __ICON_ART/"  
edit[5]="/END MODULE messy_mecca_kpp_initialize/{n;/.*/d}"  
edit[6]="s/END MODULE messy_mecca_kpp_initialize/#endif \n END MODULE messy_mecca_kpp_initialize/"  
edit[7]="s/ USE messy_mecca_kpp_parameters, ONLY: dp, NVAR, NFIX/USE messy_mecca_kpp_parameters, ONLY: NVAR, NFIX \n USE mo_kind,                    ONLY: dp \n/"  
edit[8]="s/ IMPLICIT NONE/IMPLICIT NONE \n PUBLIC/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_initialize.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_integrator.f90
edit[1]="s/Integrator/integrator/"  
edit[2]="s/Rates/rates/"  
edit[3]="s/messy_mecca_kpp_Function/messy_mecca_kpp_function/"  
edit[4]="s/INTEGRATE/integrate/"  
edit[5]="s/USE messy_mecca_kpp_LinearAlgebra/USE messy_mecca_kpp_linearalgebra/"  
edit[6]="s/!    REAL(kind=dp) WLAMCH/    REAL(kind=dp) WLAMCH/"  
edit[7]="s/!    EXTERNAL WLAMCH/    EXTERNAL WLAMCH/"  
edit[8]="s/    ''Success                                           '' \/) !  1/    ''Success                                           '' \/) !  1\n    REAL(kind=dp) WLAMCH\n    EXTERNAL WLAMCH/"  
edit[9]="s/MODULE messy_mecca_kpp_integrator/MODULE messy_mecca_kpp_integrator \n#ifdef __ICON_ART/"  
edit[10]="/END MODULE messy_mecca_kpp_integrator/{n;/.*/d}"  
edit[11]="s/END MODULE messy_mecca_kpp_integrator/#endif \n END MODULE messy_mecca_kpp_integrator/"  
edit[12]="s/#ifdef __ICON_ART/#ifdef __ICON_ART \n  USE mo_kind,                 ONLY: dp/"  
edit[13]="0,/USE messy_mecca_kpp_linearalgebra/s/USE messy_mecca_kpp_linearalgebra/USE messy_mecca_kpp_linearalgebra \n  USE messy_mecca_kpp_JacobianSP/"   
edit[14]="s/USE messy_mecca_kpp_Jacobian, ONLY: Jac_SP, LU_IROW, LU_ICOL/USE messy_mecca_kpp_Jacobian, ONLY: Jac_SP \n USE messy_mecca_kpp_JacobianSP, ONLY: LU_IROW, LU_ICOL/"
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_integrator.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_jacobian.f90
edit[0]="s/USE messy_mecca_kpp_Parameters/USE messy_mecca_kpp_parameters/"  
edit[1]="s/MODULE messy_mecca_kpp_Jacobian/MODULE messy_mecca_kpp_Jacobian \n#ifdef __ICON_ART/"  
edit[2]="/END MODULE messy_mecca_kpp_Jacobian/{n;/.*/d}"  
edit[3]="s/END MODULE messy_mecca_kpp_Jacobian/#endif \n END MODULE messy_mecca_kpp_Jacobian/"  
edit[4]="0,/USE messy_mecca_kpp_JacobianSP/s/USE messy_mecca_kpp_JacobianSP/USE messy_mecca_kpp_JacobianSP \n  USE mo_kind, ONLY:dp/"  
edit[5]="s/IMPLICIT NONE/IMPLICIT NONE\n  PUBLIC :: Jac_SP/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_jacobian.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_linearalgebra.f90
edit[0]="s/USE messy_mecca_kpp_Parameters/USE messy_mecca_kpp_parameters/"  
edit[1]="s/MODULE messy_mecca_kpp_LinearAlgebra/MODULE messy_mecca_kpp_LinearAlgebra \n#ifdef __ICON_ART/"  
edit[2]="0,/IMPLICIT NONE/s/IMPLICIT NONE/IMPLICIT NONE \n  PUBLIC/"   
edit[3]="/END MODULE messy_mecca_kpp_LinearAlgebra/{n;/.*/d}"  
edit[4]="s/END MODULE messy_mecca_kpp_LinearAlgebra/#endif \n END MODULE messy_mecca_kpp_linearalgebra/"  
edit[5]="s/MODULE messy_mecca_kpp_LinearAlgebra/MODULE messy_mecca_kpp_linearalgebra/"  
edit[6]="0,/USE messy_mecca_kpp_JacobianSP/s/USE messy_mecca_kpp_JacobianSP/USE messy_mecca_kpp_JacobianSP \n USE mo_kind,                 ONLY: dp/"  
edit[7]="s/DOUBLE COMPLEX/complex/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_linearalgebra.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_monitor.f90
edit[0]="s/messy_mecca_kpp_Monitor/messy_mecca_kpp_monitor/"  
edit[1]="s/MODULE messy_mecca_kpp_monitor/MODULE messy_mecca_kpp_monitor \n#ifdef __ICON_ART/"  
edit[2]="/END MODULE messy_mecca_kpp_monitor/{n;/.*/d}"  
edit[3]="s/END MODULE messy_mecca_kpp_monitor/#endif \n END MODULE messy_mecca_kpp_monitor/"  
edit[4]="s/#ifdef __ICON_ART/#ifdef __ICON_ART \n PUBLIC/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_monitor.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_parameters.f90
edit[0]="s/MODULE messy_mecca_kpp_Parameters/MODULE messy_mecca_kpp_parameters/"  
edit[1]="s/INTEGER, PARAMETER :: ind_/INTEGER :: ind_/g"  
edit[2]="s/USE messy_mecca_kpp_Precision/USE messy_mecca_kpp_precision/"  
edit[3]="s/MODULE messy_mecca_kpp_parameters/MODULE messy_mecca_kpp_parameters \n#ifdef __ICON_ART/"  
#include check sum to parameters file
edit[4]="s/SAVE/SAVE\n\n  !checksum included in the xml file for verification of the mechanism\n  CHARACTER(LEN=*), PARAMETER :: KPP_XML_CHECKSUM = '${checksum}'/"  
edit[5]="/END MODULE messy_mecca_kpp_parameters/{n;/.*/d}"  
edit[6]="s/END MODULE messy_mecca_kpp_parameters/#endif \n END MODULE messy_mecca_kpp_parameters/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_parameters.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_precision.f90
edit[0]="s/KIND parameterization/KIND parameterization \n USE mo_kind,                 ONLY: wp, dp, sp/"  
edit[1]="s/ INTEGER, PARAMETER /!INTEGER, PARAMETER /"  
edit[2]="s/MODULE messy_mecca_kpp_Precision/MODULE messy_mecca_kpp_precision/"  
edit[3]="s/MODULE messy_mecca_kpp_precision/MODULE messy_mecca_kpp_precision \n#ifdef __ICON_ART/"  
edit[4]="/END MODULE messy_mecca_kpp_precision/{n;/.*/d}"  
edit[5]="s/END MODULE messy_mecca_kpp_precision/#endif \n END MODULE messy_mecca_kpp_precision/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_precision.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_rates.f90
edit[0]="s/USE messy_main_constants_mem/USE mo_art_mecicon_data/"  
edit[1]="s/MODULE messy_mecca_kpp_Rates/MODULE messy_mecca_kpp_rates \n#ifdef __ICON_ART/"  
edit[2]="/END MODULE messy_mecca_kpp_rates/{n;/.*/d}"  
edit[3]="s/END MODULE messy_mecca_kpp_rates/#endif \n END MODULE messy_mecca_kpp_rates/"  
edit[4]="0,/IMPLICIT NONE/s/IMPLICIT NONE/IMPLICIT NONE \n  PUBLIC :: Update_RCONST, Update_PHOTO, Update_SUN/"   
edit[5]="s/messy_mecca_kpp_Global/messy_mecca_kpp_global/"  
# S8: CAABA 4.6.0 module not in ICON-ART; S8 defines k_RO2_HO2 in its eqn (#INLINE F90_RATES)
edit[6]="/USE messy_main_tools_kinetics/d"
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_rates.f90
done

# S8: clear the sed list (KIT reused leftover entries of the previous file)
unset edit
#messy_mecca_kpp_util.f90
edit[0]="s/messy_mecca_kpp_Util/messy_mecca_kpp_util/"  
edit[1]="s/MODULE messy_mecca_kpp_Util/MODULE messy_mecca_kpp_Util \n#ifdef __ICON_ART/"  
edit[2]="/END MODULE messy_mecca_kpp_Util/{n;/.*/d}"  
edit[3]="s/END MODULE messy_mecca_kpp_Util/#endif \n END MODULE messy_mecca_kpp_Util/"  
edit[4]="s/MODULE messy_mecca_kpp_util/MODULE messy_mecca_kpp_util \n#ifdef __ICON_ART/"  
edit[5]="/END MODULE messy_mecca_kpp_util/{n;/.*/d}"  
edit[6]="s/END MODULE messy_mecca_kpp_util/#endif \n END MODULE messy_mecca_kpp_util/"  
edit[7]="s/#ifdef __ICON_ART/#ifdef __ICON_ART \n  USE mo_kind,                 ONLY: dp/"  
edit[8]="s/messy_mecca_kpp_Monitor/messy_mecca_kpp_monitor/"  
for i in "${edit[@]}"; do
edit_files "$i" for_icon/messy_mecca_kpp_util.f90
done

rm for_icon/messy_mecca_khet.f90
rm for_icon/messy_mecca_kpp.f90
rm for_icon/messy_mecca_aero.f90
rm for_icon/messy_mecca.f90
# S8: nothing outside the 12 KPP modules may reach the ICON tree
nf=$(ls for_icon/messy_mecca_kpp_*.f90 | wc -l)
[ "$nf" -eq 12 ] && [ "$(ls for_icon | wc -l)" -eq 12 ] || { echo "ERROR: for_icon holds $(ls for_icon)"; exit 1; }
if grep -il "^ *USE  *messy_main_" for_icon/*.f90; then echo "ERROR: MESSy module left"; exit 1; fi

[ -n "$icon_home" ] || { echo "for_icon/ and $xml_file written; ICON_ART_HOME not set, nothing copied"; exit 0; }
# S8: never write into the shared source tree
case "$icon_home" in ${CINEI_WORK}/s8_icon/*) ;; *) echo "ERROR: icon_home outside s8_icon"; exit 1;; esac
if [ ! -d ${icon_home}/externals/mecicon/kpp ]; then
    echo "there is no directory ${icon_home}/externals/mecicon/kpp"
    echo "either ${icon_home} does not exist (/ICON-ART/ versus /art/) or "
    echo "there is no subdirectory externals/mecicon/kpp"
    exit -1
fi

# -----------------------------------------------------------------
# -- copy Fortran files into corresponding ICON-ART directory 
# -----------------------------------------------------------------

cp for_icon/*.f90 $icon_home/externals/mecicon/kpp/

if [ ! -d ${icon_home}/runctrl_examples/xml_ctrl ]; then
   echo "there is no directory ${icon_home}/runctrl_examples/xml_ctrl"
   echo "either ${icon_home} does not exist or "
   echo "there is no subdirectory runctrl_examples/xml_ctrl"
   exit -1
fi
   
cp $xml_file $icon_home/runctrl_examples/xml_ctrl/$xml_file
