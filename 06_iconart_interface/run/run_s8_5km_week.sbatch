#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH -p compute
#SBATCH -N 16
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH -t 03:30:00
#SBATCH -J s8_5km_wk
#SBATCH -o logs/s8_5km_wk_%j.o
#=============================================================================
# S8_5KM_WEEK_DEPNOX_M2AER (2026-12-13, overnight_week_s8.md Phase B): copy of S8_5KM_DEPNOX_48H/scripts/run_s8_5km_depnox.sbatch with ONLY:
#   - experiment start 2021-01-17T00 (ERA5 init of 17 Jan), chem-init and LBC of the week (week/inputs/r02b09);
#   - Cloud-J aerosol on as in S8_5KM_M2AER_48H (CLOUDJ_AERO=1, scale 1.0, diagnostic cell 410480), with ONE MERRA-2 FILE PER
#     SEGMENT: argument 6 = the segment's file (merra2/r02b09/week_segments, 16 hourly records each; the reader keeps the
#     file on every rank and stops if the model time is outside it);
#   - hourly lowest-level stream: + HNO3, PAN;
#   - job name, log path, memory-log path, default time limit.
# usage: sbatch -t <limit> run_s8_5km_week.sbatch EXPNAME SEG_START SEG_END LRESTART OUTMODE AERO_FILE
# Header of the DEPNOX script follows.
# S8_5KM_DEPNOX_48H (2026-12-10, overnight_5km_depnox.md): copy of S8_5KM_M2AER_48H/scripts/run_s8_5km_m2aer.sbatch with the
# Cloud-J aerosol switched off again (CLOUDJ_AERO=0, no file, as R2) and the MECCA XML default = the DEPNOX twin of the R2 XML
# (NO reac 0, NO2 reac 0.1). Against the R2 script this leaves: R2 submission settings as defaults, the XML, the extra hourly
# fields (HO2, nine peroxy radicals, photo9, photo4), OUTMODE test, memory monitor, job name, log path. M2AER header follows.
# S8_5KM_M2AER_48H (2026-12-09, overnight_5km_m2aer.md): copy of S8_5KM_LBCFIX_48H/scripts/run_s8_5km.sbatch with ONLY:
#   - the R2 submission settings made the defaults: 128 MPI x 1 OMP per node (S8_NOMP=1), binary icon.S8_p10,
#     S8_DT_RESTART=43200. (12 h segments);
#   - Cloud-J aerosol on as in S8_M2AER_48H (50 km): CLOUDJ_AERO=1, AERO_SCALE=1.0, AERO_FILE = MERRA-2 species AOD550
#     on R02B09, trimmed to 17 Jan 23:30 ... 20 Jan 01:30 (v2: the 120-record file ran out of memory), AERO_DIAG_CELL = NCP cell 37.0N 117.0E (global index 410480; log line only);
#   - hourly lowest-level stream: + HO2, the nine peroxy radicals of the mechanism, photo9 = J(NO2), photo4 = J(O1D);
#   - OUTMODE test: the hourly stream's variables every 30 min (Stage 2 test);
#   - a memory monitor on the batch node (logs/mem_<job>_<host>.txt);
#   - job name, log path. Inputs are read from S8_5KM_LBCFIX_48H/inputs (unchanged).
# Header of the R2 script follows.
# S8_5KM_LBCFIX_48H: 5 km (zonda R02B09) twin of S8_LBCFIX_48H. Copy of s8_icon/run/run_s8_smoke_r03b05.sbatch
# (2026-12-03) with ONLY these changes (overnight_5km_s8.md, user corrections of 2026-12-03):
#   grid, extpar, boundary grid: zonda R02B09 (uuid ebe75c15; latbc grid 62b472a2)
#   IC/LBC: ERA5 init_ML on R02B09; S8 chem-init and S8 LBC (GEOS-CF, same scripts/method as 50 km) on R02B09
#   emissions: S8 OEM file built on R02B09 from the 50 km file's own source (same inventory)
#   Overrides (2026-12-03, patch 10): S8_NOMP (pass sbatch --ntasks-per-node=128/S8_NOMP --cpus-per-task=S8_NOMP too),
#   S8_ICON_BIN, S8_DT_RESTART (restart = checkpoint + stop at every dt_restart from 2021-01-18 00 UTC; set it to the segment length).
#   dtime 45 s (as W1); node count = sbatch -N; 32 MPI x 4 OMP per node as W1 (S8_LBCFIX: 128 x 1; OOM at 5 km, see NOMP)
#   transport: T3 (A14) = ART template 'on' (ihadv 22) on every advected tracer via the _hadv22 XML twins; beta_fct default
#   restart segments as W1 (lrestart_write_last, fixed experiment start); output by OUTMODE (smoke | prod)
#   the S8_LBCFIX_48H settings are fixed here instead of being read from the environment
# usage: sbatch -N <nodes> -t <hh:mm:ss> run_s8_5km.sbatch EXPNAME SEG_START SEG_END LRESTART OUTMODE
# Original header of the 50 km template follows.
# S8 smoke test, R03B05 China LAM, 1 node. Copy of
# mecca-recon/smoke/run_mecca_smoke_r03b05.sbatch (same meteorology set-up:
# ERA5 IC/LBC 2021-01-18T00Z, dtime 180 s, irad_o3 = 0, Cloud-J links,
# icpl_o3_tp = 0). Changes:
#   binary icon-build-s8 (S8 via the KIT route, patched mecicon)
#   MECCA XML = argument 2 (s8_icon/xml), chemtracer XML = passive NOX_TOT
#   iart_init_gas = 4 with the S8 GEOS-CF chem-init (EMAC type) for the
#   init_mode = 1 species; init_mode = 0 species from mecicon x0_ccmi
#   OEM: S8 emission file (MEIC 2021 NOx/CO, CINEI NMVOC with the S8 molar
#   factors) and the China-corrected profiles with district heating
#   run length = argument 3 in hours (default 12); OpenMP threads = argument 4
#   no MECCA lateral boundary values (boundary cells drain)
# usage: sbatch run_s8_smoke_r03b05.sbatch EXPNAME MECCA_XML [HOURS] [OMP]
#=============================================================================
set -o pipefail
ulimit -s unlimited
ulimit -c 0

BUILD=${ICON_BUILD:-${CINEI_WORK}/icon-build-s8}
SRC=${ICON_SRC:-${CINEI_WORK}/s8_icon/icon-src-s8}
S8=${CINEI_WORK}/s8_icon
REPO=${CINEI_WORK}/icon-sens
GRIDDIR=${CINEI_WORK}/grids/china_lam_zonda/zonda_output_china_lam_cinei_r02b09/data/DOM01
D5=${S8}/S8_5KM_LBCFIX_48H
ERA5=${CINEI_WORK}/era5_china
USAGE="usage: sbatch -N <nodes> run_s8_5km.sbatch EXPNAME SEG_START SEG_END LRESTART OUTMODE"
EXPNAME=${1:?$USAGE}
SEG_START=${2:?$USAGE}
SEG_END=${3:?$USAGE}
LRESTART=${4:?$USAGE}
OUTMODE=${5:?$USAGE}
EXP_START=2021-01-17T00:00:00Z
MECCA_XML=${S8_MECCA_XML:-${S8}/S8_5KM_DEPNOX_48H/xml/mecca_tracers_S8_lbc_hadv22_depnox.xml}   # NO reac 0, NO2 reac 0.1 (Wesely 1989); otherwise the R2 XML
CHEMTR_XML=${S8_CHEMTR_XML:-${D5}/inputs/xml/tracers_noxtot_s8_hadv22.xml}   # diag runs: + O3PASSIVE
NOMP=${S8_NOMP:-1}                                  # 128 MPI x 1 OMP per node as R2 (fits with patch 10: emissions streamed per category)
ICON_BIN=${S8_ICON_BIN:-${CINEI_WORK}/icon-build-s8-p10/bin/icon.S8_p10}   # the R2 binary (p07 + patches 08, 09, 10)
EMIS=${D5}/inputs/S8_OEM_MEIC2021_CINEI_R02B09.nc
OEMPROF=${REPO}/inputs/oem/china_dh
CHEMINIT=${S8}/week/inputs/r02b09/geoscf_IC_20210117T00_r02b09_s8_top72.nc
LATBC_DIR=${S8}/week/inputs/r02b09/latbc_s8lbc
for f in "$EMIS" "$CHEMINIT" "$MECCA_XML" "$OEMPROF/hourofday.nc" "$ICON_BIN" "${CHEMTR_XML}"; do [ -r "$f" ] || { echo "cannot read $f" >&2; exit 1; }; done
RUNDIR=${CINEI_SCRATCH}/s8_icon/${EXPNAME}
# Vertical grid and patch 07 (part 2). The defaults reproduce S8_48H: 60 levels,
# realised top 15068 m. 80 levels + HTOP_THCKNLIMIT=14000. reach 23000 m.
# O3TOP_FILE set -> art_nml cart_o3top_file (Cloud-J O3 above the model top, needs patch 07).
# Set these in the shell and submit with --export=ALL (sbatch --export splits at commas).
NUM_LEV=80                              # S8_LBCFIX_48H settings, fixed
HTOP_THCKNLIMIT=14000.
HBOT_QVSUBSTEP=6000.
RAYLEIGH_COEFF=5.0
INIT_LATBC_FROM_FG=.FALSE.
O3TOP_FILE=${S8}/inputs/o3top_cmip6_jan.txt
HTOP_LINE=""; [ -n "$HTOP_THCKNLIMIT" ] && HTOP_LINE=" htop_thcknlimit = ${HTOP_THCKNLIMIT}"
# CLOUDJ_AERO=1 -> art_nml lart_cloudj_aero (Tegen aerosol in Cloud-J, needs patch 08); AERO_SCALE = factor on
# organics/BC/sulfate (Cloud-J only); AERO_DIAG_CELL = global cell index (1-based) for a log line per call.
CLOUDJ_AERO=1                          # MERRA-2 aerosol in Cloud-J, as S8_5KM_M2AER_48H
AERO_SCALE=1.0
AERO_DIAG_CELL=410480
AERO_FILE=${6:?$USAGE AERO_FILE}
[ -r "$AERO_FILE" ] || { echo "cannot read $AERO_FILE" >&2; exit 1; }
AERO_LINE=""; [ "$CLOUDJ_AERO" = "1" ] && AERO_LINE=" lart_cloudj_aero = .TRUE.
 art_cloudj_aero_scale = ${AERO_SCALE}
 iart_cloudj_aero_diag_cell = ${AERO_DIAG_CELL}"
[ "$CLOUDJ_AERO" = "1" ] && [ -n "$AERO_FILE" ] && { [ -r "$AERO_FILE" ] || { echo "cannot read $AERO_FILE" >&2; exit 1; }; AERO_LINE="${AERO_LINE}
 cart_cloudj_aero_file = '${AERO_FILE}'"; }
O3TOP_LINE=""; [ -n "$O3TOP_FILE" ] && { [ -r "$O3TOP_FILE" ] || { echo "cannot read $O3TOP_FILE" >&2; exit 1; }; O3TOP_LINE=" cart_o3top_file  = '${O3TOP_FILE}'"; }

module load "${SRC}/etc/Modules/icon-levante"

export OMP_NUM_THREADS=${NOMP}
export ICON_THREADS=${NOMP}
export OMP_SCHEDULE=dynamic,1
export OMP_DYNAMIC="false"
export OMP_STACKSIZE=200M
export MALLOC_TRIM_THRESHOLD_="-1"
export KMP_AFFINITY="granularity=fine,scatter"
export KMP_LIBRARY="turnaround"
export MKL_ENABLE_INSTRUCTIONS="AVX2"
export OMPI_MCA_btl="self"
export OMPI_MCA_coll="^ml,hcoll"
export OMPI_MCA_io="romio321"
export OMPI_MCA_osc="ucx"
export OMPI_MCA_pml="ucx"
export UCX_HANDLE_ERRORS="bt"
export UCX_TLS="shm,dc_mlx5,dc_x,self"
export UCX_UNIFIED_MODE="y"
export SLURM_DIST_PLANESIZE="32"

mpi_procs_pernode=$(( 128 / OMP_NUM_THREADS ))
no_of_nodes=${SLURM_JOB_NUM_NODES:-1}
mpi_total_procs=$(( no_of_nodes * mpi_procs_pernode ))

if [ "${LRESTART}" = ".FALSE." ]; then
  [ -e "${RUNDIR}" ] && { echo "FATAL: ${RUNDIR} exists; a cold start never overwrites a run directory" >&2; exit 3; }
  mkdir -p "${RUNDIR}"
fi
cd "${RUNDIR}" || exit 1
if [ "${LRESTART}" = ".TRUE." ]; then
  # continuation (as W1): keep the staged links and ICON's restart link, rewrite only the namelists
  RESTART_LINK=restart_ATMO_DOM01.nc
  [ -e "$RESTART_LINK" ] || { echo "FATAL: no ${RESTART_LINK} in ${RUNDIR}" >&2; exit 4; }
  ls -lL "$RESTART_LINK"
else

ln -sf "${GRIDDIR}/china_lam_cinei_r02b09_DOM01.nc"                    ./dyn_grid.nc
ln -sf "${GRIDDIR}/china_lam_cinei_r02b09_DOM01.parent.nc"             ./rad_grid.nc
ln -sf "${GRIDDIR}/china_lam_cinei_r02b09_DOM01_external_parameter.nc" ./extpar_DOM01.nc
ln -sf "${GRIDDIR}/china_lam_cinei_r02b09_DOM01_latbc.grid.nc"         ./latbc_grid.nc

ln -sf "${ERA5}/init_cdo/init_ML_20210117T000000Z.nc" ./init_ML.nc
mkdir -p latbc
for f in "${LATBC_DIR}"/forcing_ML_*_lbc.nc; do ln -sf "$f" latbc/; done

ln -sf "/pool/data/ICON/ICON_training/exercise_lam/exercise_lam/map_file.latbc" ./map_file.latbc
ln -sf "${SRC}/run/ana_varnames_map_file.txt" ./map_file.ana

ln -sf "${BUILD}/externals/ecrad/data"     ./ecrad_data
ln -sf "${SRC}/data/rrtmg_lw.nc"           ./rrtmg_lw.nc
ln -sf "${SRC}/data/ECHAM6_CldOptProps.nc" ./rrtm_cldopt.nc

ln -sf "${CHEMTR_XML}" ./tracers.xml
ln -sf "${MECCA_XML}" ./tracers_mecca.xml
ln -sf ${SRC}/externals/art/runctrl_examples/photo_ctrl/*.dat .
ln -sf "${EMIS}"    ./oem_emissions.nc
ln -sf "${OEMPROF}/vertical_profiles.nc"                ./vertical_profiles.nc
ln -sf "${OEMPROF}/hourofday.nc"                        ./hourofday.nc
ln -sf "${OEMPROF}/dayofweek.nc"                        ./dayofweek.nc
ln -sf "${OEMPROF}/monthofyear.nc"                      ./monthofyear.nc
ln -sf "${CHEMINIT}"                                    ./cheminit.nc

fi
echo "=== inputs ==="; ls -lL dyn_grid.nc rad_grid.nc extpar_DOM01.nc latbc_grid.nc init_ML.nc cheminit.nc oem_emissions.nc tracers.xml tracers_mecca.xml; ls latbc/ | wc -l

start_date="${EXP_START}"
end_date="${SEG_END}"
SFCVARS="'O3_full','NO_full','NO2_full','CO_full','OH_full','HCHO_full','temp','u','v','hpbl','HO2_full','CH3O2_full','CH3CO3_full','LALKO2_full','LOLEO2_full','LAROO2_full','ISOPO2_full','LKETO2_full','LMVKO2_full','STYRENO2_full','photo9','photo4','HNO3_full','PAN_full'"
case "${OUTMODE}" in
  smoke) OUTPUT_NML="&output_nml
 filetype         = 4
 dom              = -1
 output_start     = \"${SEG_START}\"
 output_end       = \"${SEG_END}\"
 output_interval  = \"PT01H\"
 file_interval    = \"P1D\"
 include_last     = .TRUE.
 output_filename  = '${EXPNAME}'
 filename_format  = '<output_filename>_<datetime2>'
 remap            = 0
 m_levels         = '80'
 ml_varlist       = 'O3_full','NO_full','NO2_full','CO_full'
/" ;;
  prod) OUTPUT_NML="&output_nml
 filetype         = 4
 dom              = -1
 output_start     = \"${SEG_START}\"
 output_end       = \"${SEG_END}\"
 output_interval  = \"PT01H\"
 file_interval    = \"PT06H\"
 include_last     = .TRUE.
 output_filename  = '${EXPNAME}_sfc'
 filename_format  = '<output_filename>_<datetime2>'
 remap            = 0
 m_levels         = '80'
 ml_varlist       = ${SFCVARS}
/
&output_nml
 filetype         = 4
 dom              = -1
 output_start     = \"${SEG_START}\"
 output_end       = \"${SEG_END}\"
 output_interval  = \"PT06H\"
 file_interval    = \"PT06H\"
 include_last     = .TRUE.
 output_filename  = '${EXPNAME}_3d'
 filename_format  = '<output_filename>_<datetime2>'
 remap            = 0
 ml_varlist       = 'O3_full','NO_full','NO2_full','CO_full','pres','z_ifc'
/" ;;
  test) OUTPUT_NML="&output_nml
 filetype         = 4
 dom              = -1
 output_start     = \"${SEG_START}\"
 output_end       = \"${SEG_END}\"
 output_interval  = \"PT30M\"
 file_interval    = \"PT06H\"
 include_last     = .TRUE.
 output_filename  = '${EXPNAME}_sfc'
 filename_format  = '<output_filename>_<datetime2>'
 remap            = 0
 m_levels         = '80'
 ml_varlist       = ${SFCVARS}
/
" ;;
  diag)
    # diagnostic runs (2026-12-04): production sfc stream (bitwise check against production) + 10-min native
    # stream h03-h06, lowest 25 levels + hourly all tracers, lowest 25 levels
    ALLTR=$(grep -o '<meccatracer id="[A-Za-z0-9_]*" full="TRUE"' "${MECCA_XML}" | sed 's/.*id="\([^"]*\)".*/'"'"'\1_full'"'"'/' | paste -sd, -)
    OUTPUT_NML="&output_nml
 filetype         = 4
 dom              = -1
 output_start     = \"${SEG_START}\"
 output_end       = \"${SEG_END}\"
 output_interval  = \"PT01H\"
 file_interval    = \"PT06H\"
 include_last     = .TRUE.
 output_filename  = '${EXPNAME}_sfc'
 filename_format  = '<output_filename>_<datetime2>'
 remap            = 0
 m_levels         = '80'
 ml_varlist       = 'O3_full','NO_full','NO2_full','CO_full','OH_full','HCHO_full','temp','u','v','hpbl'
/
&output_nml
 filetype         = 4
 dom              = -1
 output_start     = \"2021-01-18T03:00:00Z\"
 output_end       = \"2021-01-18T06:00:00Z\"
 output_interval  = \"PT10M\"
 file_interval    = \"PT06H\"
 include_last     = .TRUE.
 output_filename  = '${EXPNAME}_10min'
 filename_format  = '<output_filename>_<datetime2>'
 remap            = 0
 m_levels         = '56...80'
 ml_varlist       = 'O3_full','NO_full','NO2_full','CO_full','HCHO_full','OH_full','HO2_full','LALK_full','LOLE_full','LARO_full','STYRENE_full','LALKO2_full','LOLEO2_full','LAROO2_full','CH3O2_full','CH3CO3_full','O3PASSIVE','NOX_TOT','photo4','photo9','temp','pres','rho','qv','u','v','w','tke','clc','qc','qi','hpbl','clct','tqc','tqi','sob_s','z_ifc'
/
&output_nml
 filetype         = 4
 dom              = -1
 output_start     = \"${SEG_START}\"
 output_end       = \"${SEG_END}\"
 output_interval  = \"PT01H\"
 file_interval    = \"PT06H\"
 include_last     = .TRUE.
 output_filename  = '${EXPNAME}_tr1h'
 filename_format  = '<output_filename>_<datetime2>'
 remap            = 0
 m_levels         = '56...80'
 ml_varlist       = ${ALLTR},'O3PASSIVE','NOX_TOT','photo4','photo9','temp','pres','rho','qv','z_ifc'
/" ;;
  *) echo "OUTMODE must be smoke, prod, test or diag" >&2; exit 2 ;;
esac

cat > icon_master.namelist << EOF
&master_nml
 lrestart            = ${LRESTART}
 lrestart_write_last = .TRUE.
/
&master_model_nml
 model_type              = 1
 model_name              = "ATMO"
 model_namelist_filename = "NAMELIST_${EXPNAME}"
 model_min_rank          = 1
 model_max_rank          = 65536
 model_inc_rank          = 1
/
&time_nml
 ini_datetime_string = "${start_date}"
 end_datetime_string = "${end_date}"
 dt_restart          = ${S8_DT_RESTART:-43200.}
/
EOF

cat > "NAMELIST_${EXPNAME}" << EOF
&parallel_nml
 nproma            = 32
 p_test_run        = .FALSE.
 num_io_procs      = 1
 num_restart_procs = 0
 num_prefetch_proc = 1
 iorder_sendrecv   = 3
/
&grid_nml
 dynamics_grid_filename  = 'dyn_grid.nc'
 radiation_grid_filename = 'rad_grid.nc'
 lredgrid_phys           = .TRUE.
 l_limited_area          = .TRUE.
 lfeedback               = .TRUE.
 ifeedback_type          = 2
/
&limarea_nml
 itype_latbc             = 1
 dtime_latbc             = 10800.
 latbc_boundary_grid     = 'latbc_grid.nc'
 latbc_path              = './latbc'
 latbc_filename          = 'forcing_ML_<y><m><d>T<h>0000Z_lbc.nc'
 latbc_varnames_map_file = 'map_file.latbc'
 init_latbc_from_fg      = ${INIT_LATBC_FROM_FG}
/
&run_nml
 ltestcase      = .FALSE.
 num_lev        = ${NUM_LEV}
 lvert_nest     = .FALSE.
 dtime          = 45.                    ! 5 km: 45 s as W1 (50 km: 180 s)
 ldynamics      = .TRUE.
 ltransport     = .TRUE.
 ntracer        = 0
 iforcing       = 3
 msg_level      = 12
 ltimer         = .TRUE.
 timers_level   = 10
 check_uuid_gracefully = .TRUE.
 output         = "nml"
 lart           = .TRUE.
/
&art_nml
 lart_chem        = .TRUE.
 lart_chemtracer  = .TRUE.
 lart_aerosol     = .FALSE.
 lart_pntSrc      = .FALSE.
 lart_diag_out    = .TRUE.
 iart_init_gas    = 4
 cart_cheminit_file  = 'cheminit.nc'
 cart_cheminit_coord = 'cheminit.nc'
 cart_cheminit_type  = 'EMAC'
 lart_mecca       = .TRUE.
 cart_mecca_xml   = 'tracers_mecca.xml'
 cart_chemtracer_xml = 'tracers.xml'
 cart_input_folder   = '${SRC}/externals/art'
${O3TOP_LINE}
${AERO_LINE}
/
&oemctrl_nml
 gridded_emissions_nc = 'oem_emissions.nc'
 vertical_profile_nc  = 'vertical_profiles.nc'
 hour_of_day_nc       = 'hourofday.nc'
 day_of_week_nc       = 'dayofweek.nc'
 month_of_year_nc     = 'monthofyear.nc'
/
&initicon_nml
 init_mode             = 2
 ifs2icon_filename     = 'init_ML.nc'
 lread_ana             = .FALSE.
 ana_varnames_map_file = 'map_file.ana'
 ltile_coldstart       = .TRUE.
 ltile_init            = .FALSE.
/
&extpar_nml
 itopo                   = 1
 itype_lwemiss           = 2
 itype_vegetation_cycle  = 1
 extpar_filename         = 'extpar_DOM<idom>.nc'
 n_iter_smooth_topo      = 1
 heightdiff_threshold    = 2250.
/
&nwp_phy_nml
 icpl_o3_tp      = 0
 inwp_gscp       = 1
 inwp_convection = 1
 inwp_radiation  = 4
 inwp_cldcover   = 1
 inwp_turb       = 1
 inwp_satad      = 1
 inwp_sso        = 1
 inwp_gwd        = 0
 inwp_surface    = 1
 icpl_aero_conv  = 1
 icpl_aero_gscp  = 1
 lrtm_filename   = 'rrtmg_lw.nc'
 cldopt_filename = 'rrtm_cldopt.nc'
 dt_rad          = 3600.
 dt_conv         = 720.
 dt_sso          = 720.
 dt_gwd          = 720.
/
&radiation_nml
 ecrad_isolver   = 2
 irad_o3         = 0
 irad_aero       = 6
 albedo_type     = 2
 ecrad_data_path = './ecrad_data'
/
&lnd_nml
 ntiles          = 3
 nlev_snow       = 3
 lmulti_snow     = .FALSE.
 idiag_snowfrac  = 20
 lsnowtile       = .TRUE.
 itype_root      = 2
 itype_heatcond  = 3
 itype_lndtbl    = 4
 itype_evsl      = 4
 cwimax_ml       = 5.e-4
 c_soil          = 1.75
 c_soil_urb      = 0.5
 lseaice         = .FALSE.
 llake           = .TRUE.
/
&nonhydrostatic_nml
 iadv_rhotheta   = 2
 ivctype         = 2
 itime_scheme    = 4
 ndyn_substeps   = 5
 exner_expol     = 0.333
 vwind_offctr    = 0.2
 damp_height     = 12500.
 rayleigh_coeff  = ${RAYLEIGH_COEFF}
 divdamp_order   = 24
 divdamp_type    = 3
 divdamp_fac     = 0.004
 igradp_method   = 3
 l_zdiffu_t      = .TRUE.
 thslp_zdiffu    = 0.02
 thhgtd_zdiffu   = 125.0
 htop_moist_proc = 22500.
 hbot_qvsubstep  = ${HBOT_QVSUBSTEP}
/
&sleve_nml
 min_lay_thckn   = 20.
 max_lay_thckn   = 400.
 top_height      = 23000.
 stretch_fac     = 0.65
 decay_scale_1   = 4000.
 decay_scale_2   = 2500.
 decay_exp       = 1.2
 flat_height     = 16000.
${HTOP_LINE}
/
&dynamics_nml
 divavg_cntrwgt  = 0.50
 lcoriolis       = .TRUE.
/
&transport_nml
 ivadv_tracer    = 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3
 itype_hlimit    = 3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4
 ihadv_tracer    = 52,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2
/
&diffusion_nml
 lhdiff_vn        = .TRUE.
 lhdiff_temp      = .TRUE.
 lhdiff_w         = .TRUE.
 hdiff_order      = 5
 itype_vn_diffu   = 1
 itype_t_diffu    = 2
 hdiff_efdt_ratio = 24.0
 hdiff_smag_fac   = 0.025
/
&interpol_nml
 nudge_zone_width     = 8
 nudge_max_coeff      = 0.075
 nudge_efold_width    = 2.0
 support_baryctr_intp = .FALSE.
/
&gridref_nml
 denom_diffu_v = 150.
/
&io_nml
 itype_pres_msl = 4
/
${OUTPUT_NML}
EOF

echo "=== ${EXPNAME}: ICON on ${mpi_total_procs} ranks, binary ${ICON_BIN}; segment ${SEG_START} -> ${SEG_END}, lrestart=${LRESTART}, outmode ${OUTMODE}"
echo "=== chem-init ${CHEMINIT}; latbc ${LATBC_DIR}; init_latbc_from_fg=${INIT_LATBC_FROM_FG}"
echo "=== vertical: num_lev=${NUM_LEV} htop_thcknlimit='${HTOP_THCKNLIMIT}' hbot_qvsubstep=${HBOT_QVSUBSTEP} rayleigh_coeff=${RAYLEIGH_COEFF}; o3top='${O3TOP_FILE}'; cloudj_aero=${CLOUDJ_AERO} scale=${AERO_SCALE} diag_cell=${AERO_DIAG_CELL} aero_file='${AERO_FILE}'"
date
# memory monitor on the batch node (first of the allocation, 128 ranks incl. rank 0): MemTotal and MemAvailable [kB] every 2 s
MEMLOG=${CINEI_WORK}/s8_icon/S8_5KM_WEEK_DEPNOX_M2AER/logs/mem_${SLURM_JOB_ID}_$(hostname -s).txt
( while :; do echo "$(date +%s) $(awk '/^MemTotal|^MemAvailable/{printf "%s ", $2}' /proc/meminfo)"; sleep 2; done ) > "$MEMLOG" &
MEMPID=$!
srun -l --kill-on-bad-exit=1 --nodes=${no_of_nodes} --distribution=plane \
     --hint=nomultithread --ntasks=${mpi_total_procs} \
     --ntasks-per-node=${mpi_procs_pernode} --cpus-per-task=${OMP_NUM_THREADS} \
     "${ICON_BIN}"
rc=$?
kill $MEMPID 2>/dev/null
date
echo "=== ICON exit code: ${rc}"
ls -la "${RUNDIR}"/${EXPNAME}_*.nc 2>/dev/null
exit ${rc}
