#!/bin/bash
#SBATCH -A CHANGE_ME
#SBATCH -p compute
#SBATCH -N 1
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH -t 02:30:00
#SBATCH -J s8_wk50
#SBATCH -o logs/s8_wk50_%j.o
#=============================================================================
# overnight_week_s8.md Phase A (2026-12-13): copy of run/run_s8_smoke_r03b05.sbatch for the one-week 50 km runs, with ONLY:
#   start 2021-01-17T00 (ERA5 init of 17 Jan); the S8_LBCFIX_48H settings fixed in the script instead of the environment
#   (80 levels, htop_thcknlimit 14000, hbot_qvsubstep 6000, rayleigh 5.0, o3top file, init_latbc_from_fg = .FALSE., the
#   extra Cloud-J/cloud output); chem-init and LBC of the week (week/inputs/r03b05); argument 5 = none | m2 (MERRA-2 aerosol
#   in Cloud-J as S8_M2AER_48H, week file); argument 6 = binary (default icon.S8_p10 = p07 + patches 08, 09, 10);
#   a cold start refuses an existing run directory (the original removes it); job name, log path, time limit.
# usage: sbatch run_s8_50km_week.sbatch EXPNAME MECCA_XML HOURS OMP none|m2 [ICON_BIN]
# Original header follows.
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

# ICON_SRC = source tree patched with ../apply_patches.sh, ICON_BUILD = its build directory
BUILD=${ICON_BUILD:-${CINEI_WORK}/icon-build-s8}
SRC=${ICON_SRC:-${CINEI_WORK}/s8_icon/icon-src-s8}
S8=${CINEI_WORK}/s8_icon
REPO=${CINEI_WORK}/icon-sens
GRIDDIR=${CINEI_WORK}/grids/china_lam_zonda_r03b05/zonda_output_china_lam_cinei_r03b05/data/DOM01
ERA5=${CINEI_WORK}/era5_china
EXPNAME=${1:?usage: sbatch run_s8_smoke_r03b05.sbatch EXPNAME MECCA_XML [HOURS] [OMP]}
MECCA_XML=${2:?usage: sbatch run_s8_smoke_r03b05.sbatch EXPNAME MECCA_XML [HOURS] [OMP]}
HOURS=${3:-12}
NOMP=${4:-4}
AEROMODE=${5:?usage: sbatch run_s8_50km_week.sbatch EXPNAME MECCA_XML HOURS OMP none|m2 [ICON_BIN]}
ICON_BIN=${6:-${CINEI_WORK}/icon-build-s8-p10/bin/icon.S8_p10}
[ -x "$ICON_BIN" ] || { echo "cannot execute $ICON_BIN" >&2; exit 1; }
NUM_LEV=80; HTOP_THCKNLIMIT=14000.; HBOT_QVSUBSTEP=6000.; RAYLEIGH_COEFF=5.0; INIT_LATBC_FROM_FG=.FALSE.
O3TOP_FILE=${S8}/inputs/o3top_cmip6_jan.txt
CHEMINIT=${S8}/week/inputs/r03b05/geoscf_IC_20210117T00_r03b05_s8_top72.nc
LATBC_DIR=${S8}/week/inputs/r03b05/latbc_s8lbc
EXTRA_VARS="'photo3','photo4','photo9','art_full_chemistry_o3_col','clc','qc','qi','tqc','tqi','albdif','cosmu0',"
case "$AEROMODE" in
  none) CLOUDJ_AERO=0; AERO_SCALE=1.0; AERO_DIAG_CELL=0; AERO_FILE= ;;
  m2)   CLOUDJ_AERO=1; AERO_SCALE=1.0; AERO_DIAG_CELL=5474; AERO_FILE=${S8}/merra2/r03b05/merra2_aod550_r03b05_20210116-25.nc ;;
  *) echo "argument 5 must be none or m2" >&2; exit 2 ;;
esac
EMIS=${S8}/run/inputs/S8_OEM_MEIC2021_CINEI_R03B05.nc
OEMPROF=${REPO}/inputs/oem/china_dh
CHEMINIT=${CHEMINIT:-${S8}/run/inputs/geoscf_IC_20210118T00_r03b05_s8.nc}   # Task 3: override from the environment
LATBC_DIR=${LATBC_DIR:-${ERA5}/latbc_r03b05}                              # Task 3: ERA5 + S8 MECCA tracers
for f in "$EMIS" "$CHEMINIT" "$MECCA_XML" "$OEMPROF/hourofday.nc"; do [ -r "$f" ] || { echo "cannot read $f" >&2; exit 1; }; done
RUNDIR=${CINEI_SCRATCH}/s8_icon/${EXPNAME}
# Vertical grid and patch 07 (part 2). The defaults reproduce S8_48H: 60 levels,
# realised top 15068 m. 80 levels + HTOP_THCKNLIMIT=14000. reach 23000 m.
# O3TOP_FILE set -> art_nml cart_o3top_file (Cloud-J O3 above the model top, needs patch 07).
# Set these in the shell and submit with --export=ALL (sbatch --export splits at commas).
NUM_LEV=${NUM_LEV:-60}
HTOP_THCKNLIMIT=${HTOP_THCKNLIMIT:-}
HBOT_QVSUBSTEP=${HBOT_QVSUBSTEP:-22500.}
RAYLEIGH_COEFF=${RAYLEIGH_COEFF:-1.5}
INIT_LATBC_FROM_FG=${INIT_LATBC_FROM_FG:-.TRUE.}                       # Task 3 fix: .FALSE. reads the t0 LBC file (ART tracers in slot 1)
O3TOP_FILE=${O3TOP_FILE:-}
HTOP_LINE=""; [ -n "$HTOP_THCKNLIMIT" ] && HTOP_LINE=" htop_thcknlimit = ${HTOP_THCKNLIMIT}"
# CLOUDJ_AERO=1 -> art_nml lart_cloudj_aero (Tegen aerosol in Cloud-J, needs patch 08); AERO_SCALE = factor on
# organics/BC/sulfate (Cloud-J only); AERO_DIAG_CELL = global cell index (1-based) for a log line per call.
CLOUDJ_AERO=${CLOUDJ_AERO:-0}
AERO_SCALE=${AERO_SCALE:-1.0}
AERO_DIAG_CELL=${AERO_DIAG_CELL:-0}
AERO_FILE=${AERO_FILE:-}            # patch 09: species AOD550 file on the model grid (MERRA-2); empty = Tegen (patch 08)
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

[ -e "${RUNDIR}" ] && { echo "FATAL: ${RUNDIR} exists; refusing to overwrite a run directory" >&2; exit 3; }
mkdir -p "${RUNDIR}"; cd "${RUNDIR}" || exit 1

ln -sf "${GRIDDIR}/china_lam_cinei_r03b05_DOM01.nc"                    ./dyn_grid.nc
ln -sf "${GRIDDIR}/china_lam_cinei_r03b05_DOM01.parent.nc"             ./rad_grid.nc
ln -sf "${GRIDDIR}/china_lam_cinei_r03b05_DOM01_external_parameter.nc" ./extpar_DOM01.nc
ln -sf "${GRIDDIR}/china_lam_cinei_r03b05_DOM01_latbc.grid.nc"         ./latbc_grid.nc

ln -sf "${ERA5}/init_cdo_r03b05/init_ML_20210117T000000Z.nc" ./init_ML.nc
mkdir -p latbc
for f in "${LATBC_DIR}"/forcing_ML_*_lbc.nc; do ln -sf "$f" latbc/; done

ln -sf "/pool/data/ICON/ICON_training/exercise_lam/exercise_lam/map_file.latbc" ./map_file.latbc
ln -sf "${SRC}/run/ana_varnames_map_file.txt" ./map_file.ana

ln -sf "${BUILD}/externals/ecrad/data"     ./ecrad_data
ln -sf "${SRC}/data/rrtmg_lw.nc"           ./rrtmg_lw.nc
ln -sf "${SRC}/data/ECHAM6_CldOptProps.nc" ./rrtm_cldopt.nc

ln -sf "${S8}/xml/tracers_noxtot_s8.xml" ./tracers.xml
ln -sf "${MECCA_XML}" ./tracers_mecca.xml
ln -sf ${SRC}/externals/art/runctrl_examples/photo_ctrl/*.dat .
ln -sf "${EMIS}"    ./oem_emissions.nc
ln -sf "${OEMPROF}/vertical_profiles.nc"                ./vertical_profiles.nc
ln -sf "${OEMPROF}/hourofday.nc"                        ./hourofday.nc
ln -sf "${OEMPROF}/dayofweek.nc"                        ./dayofweek.nc
ln -sf "${OEMPROF}/monthofyear.nc"                      ./monthofyear.nc
ln -sf "${CHEMINIT}"                                    ./cheminit.nc

echo "=== inputs ==="; ls -lL dyn_grid.nc rad_grid.nc extpar_DOM01.nc latbc_grid.nc init_ML.nc; ls -lL latbc/

start_date="2021-01-17T00:00:00Z"
end_date=$(date -u -d "2021-01-17T00:00:00Z + ${HOURS} hours" +%Y-%m-%dT%H:%M:%SZ)

cat > icon_master.namelist << EOF
&master_nml
 lrestart = .FALSE.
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
 dtime          = 180.                   ! 360 s blew up at step 447 (NaN flood, vert CFL 2.4); halved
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
&output_nml
 filetype         = 4
 dom              = -1
 output_start     = "${start_date}"
 output_end       = "${end_date}"
 output_interval  = "PT01H"
 file_interval    = "P1D"
 include_last     = .TRUE.
 output_filename  = '${EXPNAME}'
 filename_format  = '<output_filename>_<datetime2>'
 remap            = 0
 ml_varlist       = 'LARO_full','CH4_full','LALK_full','O3P_full','PAN_full','N2O5_full','HNO3_full','O1D_full','HONO_full','CH3OOH_full','GLYOX_full','H2O_full','H2O2_full','MGLYOX_full','BENZAL_full','CO_full','LMVKMACR_full','LALKO2_full','LUDC_full','STYRENE_full','LKET_full','C5H8_full','LOLE_full','HCHO_full','STYRENO2_full','LOLEO2_full','CH3O2_full','ISOPO2_full','LMVKO2_full','NO3_full','LRONO2_full','LAROO2_full','LKETO2_full','LROOH_full','CH3CO3_full','NO2_full','OH_full','O3_full','HO2_full','NO_full','CH3CHO_full','O2_full','N2_full','CO2_full','NOX_TOT',${EXTRA_VARS:-}'temp','pres','pres_sfc','u','v','qv','rho','z_ifc','t_g','t_2m','tot_prec','sob_s'
/
EOF

echo "=== ${EXPNAME}: ICON on ${mpi_total_procs} ranks, binary ${ICON_BIN:-${BUILD}/bin/icon}"
echo "=== chem-init ${CHEMINIT}; latbc ${LATBC_DIR}; init_latbc_from_fg=${INIT_LATBC_FROM_FG}"
echo "=== vertical: num_lev=${NUM_LEV} htop_thcknlimit='${HTOP_THCKNLIMIT}' hbot_qvsubstep=${HBOT_QVSUBSTEP} rayleigh_coeff=${RAYLEIGH_COEFF}; o3top='${O3TOP_FILE}'; cloudj_aero=${CLOUDJ_AERO} scale=${AERO_SCALE} diag_cell=${AERO_DIAG_CELL} aero_file='${AERO_FILE}'"
date
srun -l --kill-on-bad-exit=1 --nodes=${no_of_nodes} --distribution=plane \
     --hint=nomultithread --ntasks=${mpi_total_procs} \
     --ntasks-per-node=${mpi_procs_pernode} --cpus-per-task=${OMP_NUM_THREADS} \
     "${ICON_BIN:-${BUILD}/bin/icon}"
rc=$?
date
echo "=== ICON exit code: ${rc}"
ls -la "${RUNDIR}"/${EXPNAME}_*.nc 2>/dev/null
exit ${rc}
