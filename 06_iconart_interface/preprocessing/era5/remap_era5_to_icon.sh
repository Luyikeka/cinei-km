#!/bin/bash
# ---------------------------------------------------------------------------
# remap_era5_to_icon.sh -- horizontal remap of a prepared ERA5 time step onto
# the China LAM grid (init) or onto its lateral boundary strip (lbc).
#
# Input is whatever prep_era5_timestep.sh produced: one NetCDF on a regular
# lon/lat grid, variables already named the way ICON's IFS reader expects.
# This step only moves them horizontally.  ICON does the VERTICAL work itself
# at init_mode = 2 (MODE_IFSANA), so ERA5's 137 model levels are carried
# through untouched -- there is no vertical interpolation anywhere in this
# pipeline, and there should not be.
#
# Two modes, because the two products have different targets and different
# field sets:
#
#   init  -> the full 1,008,236-cell domain grid, atmosphere AND surface.
#            Run once, for the simulation start time.
#   lbc   -> the 76,120-cell boundary strip only, atmosphere only.
#            Run for every boundary time step.  The strip is 7.55% of the
#            domain; putting LBC on the full grid instead would turn ~13 GB
#            into ~170 GB.
#
# The boundary grid came from Zonda (iconsub, refin_c_ctrl 1..14), so the
# PART I of DWD's xce_limarea template -- generating it with iconsub -- is
# skipped entirely.
#
# intp_method = 2 follows DWD's create_ic_ifs2icon for IFS-source data.
# U and V are combined into VN (edge-normal velocity) in a single
# input_field_nml, which is how icontools expects winds to reach an
# unstructured grid; read_extana_atm accepts either VN or U/V.
#
# Usage:
#   module load cdo            # not used here, but keeps the env consistent
#   ./remap_era5_to_icon.sh init /path/era5_icon_in_20210118T000000Z.nc /outdir
#   ./remap_era5_to_icon.sh lbc  /path/era5_icon_in_20210118T030000Z.nc /outdir
# ---------------------------------------------------------------------------
set -euo pipefail

MODE=${1:?usage: remap_era5_to_icon.sh init|lbc INFILE OUTDIR}
INFILE=${2:?usage: remap_era5_to_icon.sh init|lbc INFILE OUTDIR}
OUTDIR=${3:?usage: remap_era5_to_icon.sh init|lbc INFILE OUTDIR}

TOOLS=${ICONTOOLS_DIR}
GRIDDIR=${CINEI_WORK}/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01
DOMGRID=${GRIDDIR}/china_lam_cinei_r02b09_DOM01.nc
LBCGRID=${GRIDDIR}/china_lam_cinei_r02b09_DOM01_latbc.grid.nc

[ -x "${TOOLS}/iconremap" ] || { echo "ERROR: ${TOOLS}/iconremap not executable" >&2; exit 1; }
[ -r "$INFILE" ] || { echo "ERROR: cannot read $INFILE" >&2; exit 1; }
mkdir -p "$OUTDIR"

STEM=$(basename "$INFILE" .nc)
STAMP=${STEM##*_}

case "$MODE" in
  init) TARGET=$DOMGRID; OUT="${OUTDIR}/init_ML_${STAMP}.nc" ;;
  lbc)  TARGET=$LBCGRID; OUT="${OUTDIR}/forcing_ML_${STAMP}_lbc.nc" ;;
  *)    echo "ERROR: mode must be init or lbc" >&2; exit 1 ;;
esac
[ -r "$TARGET" ] || { echo "ERROR: cannot read target grid $TARGET" >&2; exit 1; }

WORK=$(mktemp -d "${OUTDIR}/.remap_${STAMP}_XXXXXX")
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

# intp_method.  DWD uses 2 (conservative) for IFS-source data onto a FULL
# ICON grid, and 3 onto an iconsub boundary strip.  That pairing is not
# arbitrary: conservative remapping needs the target's vertex/edge
# connectivity to compute cell overlaps, and iconsub does not write
# vertices_of_vertex / edges_of_vertex / refin_c_ctrl into a subgrid --
# regardless of output_type, checked on both Zonda's file and one we
# regenerated ourselves.  Combining 2 with the strip segfaults after
# "WARNING: Field <vertices_of_vertex> missing in grid file!".
case "$MODE" in
  init) IM=${IM:-2} ;;   # conservative, full grid has the connectivity for it
  lbc)  IM=${IM:-3} ;;   # RBF, the only thing that works on an iconsub subgrid
esac

# ---- field namelist --------------------------------------------------------
{
cat <<EOF
&input_field_nml
 inputname   = "T"
 outputname  = "T"
 intp_method = ${IM}
/
EOF
# VN (edge-normal wind) lives on edges and needs vertices_of_vertex to build.
# The iconsub-derived boundary strip does not carry that field: iconremap
# prints "WARNING: Field <vertices_of_vertex> missing in grid file!" and then
# segfaults.  DWD's own templates already encode the distinction -- their
# initial-condition script (full grid) maps U,V -> VN, while their lateral
# boundary script maps U -> U and V -> V.  ICON accepts either: map_file.latbc
# lists u->U, v->V and vn->VN.
# VN is opt-in via USE_VN=1, and off by default.  Two 4-hour jobs died at
# the wall limit with VN enabled (26955530 conservative, 26959730 RBF,
# 8 node-hours, no output), while the same script on the boundary strip
# finished in 3 minutes with U/V.  The target-cell ratio is only 13x, so
# the blow-up is superlinear and VN -- an RBF vector reconstruction over
# 1,513,737 edges -- is the one operation init does that lbc does not.
# read_extana_atm accepts U and V directly, so VN buys us nothing here.
if [ "${USE_VN:-0}" = "1" ]; then
cat <<EOF
&input_field_nml
 inputname   = "U", "V"
 outputname  = "VN"
 intp_method = ${IM}
/
EOF
else
for f in U V; do
cat <<EOF
&input_field_nml
 inputname   = "${f}"
 outputname  = "${f}"
 intp_method = ${IM}
/
EOF
done
fi
cat <<EOF
&input_field_nml
 inputname   = "W"
 outputname  = "W"
 intp_method = ${IM}
/
&input_field_nml
 inputname   = "LNPS"
 outputname  = "LNPS"
 intp_method = ${IM}
/
&input_field_nml
 inputname   = "GEOSP"
 outputname  = "GEOSP"
 intp_method = ${IM}
/
EOF
for f in QV QC QI QR QS; do
cat <<EOF
&input_field_nml
 inputname   = "${f}"
 outputname  = "${f}"
 intp_method = ${IM}
/
EOF
done

# Surface fields go into the initial condition only.  The lateral boundary
# stream carries atmosphere alone -- ICON reads no surface field from it.
if [ "$MODE" = "init" ]; then
cat <<EOF
&input_field_nml
 inputname   = "GEOP_SFC"
 outputname  = "GEOP_SFC"
 intp_method = ${IM}
/
&input_field_nml
 inputname   = "LSM"
 outputname  = "LSM"
 intp_method = ${IM}
/
EOF
for f in SKT SST CI STL1 STL2 STL3 STL4 SMIL1 SMIL2 SMIL3 SMIL4 \
         T_SNOW W_SNOW RHO_SNOW ALB_SNOW W_I; do
cat <<EOF
&input_field_nml
 inputname   = "${f}"
 outputname  = "${f}"
 intp_method = ${IM}
/
EOF
done
fi
} > NAMELIST_ICONREMAP_FIELDS

# ---- remap namelist --------------------------------------------------------
cat > NAMELIST_ICONREMAP <<EOF
&remap_nml
 in_grid_filename  = '${INFILE}'
 in_filename       = '${INFILE}'
 in_type           = 1
 out_grid_filename = '${TARGET}'
 out_filename      = '${OUT}'
 out_type          = 2
 out_filetype      = 4
 l_have3dbuffer    = .false.
 ncstorage_file    = 'ncstorage.tmp'
/
EOF

# iconremap links MPI, but it runs perfectly well as a single process --
# MPI "singleton init", no launcher needed.  That is how icongridgen was run
# in this project too.
#
# The one thing that breaks it: inside a SLURM allocation the OpenMPI runtime
# sees SLURM_* in the environment, concludes it was launched by srun, and goes
# looking for a PMI server that is not there.  Stripping those variables is
# the whole fix.
#
# Do NOT reach for mpirun to work around this.  The mpirun on PATH here comes
# from mambaforge and is MPICH's; driving an OpenMPI binary with it fails in
# MPI_Init with a different and more confusing error.  If real parallelism is
# ever needed, use the OpenMPI at
# /sw/spack-levante/openmpi-4.1.2-mnmady/bin/mpirun -- the one `ldd iconremap`
# points at -- and nothing else.
echo "=== iconremap ${MODE}: $(basename "$INFILE") -> $(basename "$OUT") ==="
echo "    target grid: $(basename "$TARGET")"
env -u SLURM_JOBID -u SLURM_JOB_ID -u SLURM_NODELIST -u SLURM_JOB_NODELIST \
    -u SLURM_NTASKS -u SLURM_STEP_ID -u SLURM_PROCID -u SLURM_TASKS_PER_NODE \
    -u SLURM_STEP_NODELIST -u SLURM_SRUN_COMM_HOST -u SLURM_STEP_TASKS_PER_NODE \
    -u PMI_RANK -u PMI_SIZE -u PMIX_RANK -u PMIX_NAMESPACE \
    "${TOOLS}/iconremap" \
    --remap_nml       NAMELIST_ICONREMAP \
    --input_field_nml NAMELIST_ICONREMAP_FIELDS

echo
ls -lh "$OUT"
