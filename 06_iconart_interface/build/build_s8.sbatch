#!/bin/bash
#SBATCH --job-name=icon-s8-build
#SBATCH --account=CHANGE_ME
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=logs/build_s8.%j.log
# ICON-ART with S8 (KIT route), out-of-source build of the workspace source copy.
# Same configure line as icon-build-mecca (mecca-recon/build_mecca.sbatch).
set -eu
# conda base env exports a GNU toolchain; levante.intel assigns CXXFLAGS without
# passing it, so an exported value leaks into configure/ComIn CMake. Clear it.
unset CC CXX FC F77 F90 CPP LD AR NM RANLIB STRIP HOST BUILD \
      CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS \
      DEBUG_CFLAGS DEBUG_CXXFLAGS DEBUG_CPPFLAGS DEBUG_FFLAGS DEBUG_FORTRANFLAGS
SRC=${CINEI_WORK}/s8_icon/icon-src-s8
BLD=${CINEI_WORK}/icon-build-s8
cd $BLD
echo "configure start $(date -Is)"
$SRC/config/dkrz/levante.intel --enable-openmp --enable-art --enable-art-gpl > configure.stdout 2> configure.stderr
grep -o -- "-D__ART_GPL" icon.mk | head -1
echo "make start $(date -Is)"
make -j 128 > make.log 2>&1 || { echo "MAKE FAILED"; grep -n -i " error\|\*\*\*" make.log | head -40; exit 1; }
echo "make end $(date -Is)"
ls -la bin/icon
echo "--- MECCA/KPP symbols"
nm bin/icon | grep -ci "messy_mecca_kpp"
nm bin/icon | grep -i "mo_mecicon_mp_mecicon_call_\|mo_mecicon_mp_mecicon_kpp_report_\|art_loss_full_chemistry_\|messy_mecca_kpp_integrator_mp_integrate_\|messy_mecca_kpp_rates_mp_k_ro2_ho2_"
strings bin/icon | grep -c "392d79961de05c30fb4019a615d431ce"
