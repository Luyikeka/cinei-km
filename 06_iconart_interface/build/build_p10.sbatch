#!/bin/bash
#SBATCH --job-name=icon-s8-p10
#SBATCH --account=CHANGE_ME
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=logs/build_p10.%j.log
# Fresh out-of-source build of icon-src-s8-p10 (= icon-src-s8 with patches 01-09 + patch 10, OEM gridded
# emissions streamed per category) into a NEW directory icon-build-s8-p10. Same configure line as
# build_s8.sbatch. icon-src-s8 and icon-build-s8 (bin/icon.S8_p07 etc.) are not touched.
set -eu
unset CC CXX FC F77 F90 CPP LD AR NM RANLIB STRIP HOST BUILD \
      CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS \
      DEBUG_CFLAGS DEBUG_CXXFLAGS DEBUG_CPPFLAGS DEBUG_FFLAGS DEBUG_FORTRANFLAGS
SRC=${CINEI_WORK}/s8_icon/icon-src-s8-p10
BLD=${CINEI_WORK}/icon-build-s8-p10
grep -q "S8 patch 10" $SRC/externals/art/emissions/mo_art_oem_init.f90 || { echo "patch 10 missing"; exit 2; }
grep -q "S8 patch 09" -r $SRC/externals/art/chemistry/ || { echo "patch 09 missing"; exit 2; }
grep -q "RCONST(98) = (0.0175\*jx(ip_NO2))" $SRC/externals/art/externals/mecicon/kpp/messy_mecca_kpp_rates.f90 || { echo "source is not S8"; exit 2; }
[ -e $BLD ] && { echo "$BLD exists, refusing"; exit 3; }
sha256sum ${CINEI_WORK}/s8_icon/patches/10_oem_stream_gridded_emissions.patch
sha256sum ${CINEI_WORK}/icon-build-s8/bin/icon.S8_p07
mkdir $BLD && cd $BLD
echo "configure start $(date -Is)"
$SRC/config/dkrz/levante.intel --enable-openmp --enable-art --enable-art-gpl > configure.stdout 2> configure.stderr
echo "make start $(date -Is)"
make -j 128 > make.log 2>&1 || { echo "MAKE FAILED"; grep -n -i " error\|\*\*\*" make.log | head -40; exit 1; }
echo "make end $(date -Is)"
cp -p bin/icon bin/icon.S8_p10
nm bin/icon | grep -c "mo_art_oem_init_mp_"
sha256sum bin/icon.S8_p10 ${CINEI_WORK}/icon-build-s8/bin/icon.S8_p07
