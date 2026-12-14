# Source before building/running CAABA/MECCA on Levante.
# conda base env exports a GNU toolchain + flags; clear them (pattern from mecca-recon/build_mecca.sbatch)
unset CC CXX FC F77 F90 CPP LD AR NM RANLIB STRIP HOST BUILD \
      CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS \
      DEBUG_CFLAGS DEBUG_CXXFLAGS DEBUG_CPPFLAGS DEBUG_FFLAGS DEBUG_FORTRANFLAGS
module load gcc/11.2.0-gcc-11.2.0 netcdf-fortran/4.6.1-gcc-11.2.0 >/dev/null 2>&1
export NFDIR=$(nf-config --prefix)
export LD_LIBRARY_PATH=$NFDIR/lib:$LD_LIBRARY_PATH
export LC_ALL=C
export PATH=${CINEI_WORK}/caaba-mecca/.venv/bin:$PATH
export CAABA=${CINEI_WORK}/caaba-mecca/src/caaba_4.6.0
