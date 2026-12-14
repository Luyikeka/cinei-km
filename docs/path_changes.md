# Path changes

Every hard-coded site path in the copied files was replaced by a variable from
`config/paths.env.example`. No program logic was changed.

| Original | Replacement |
|---|---|
| `/work/<project>/<user>` (working root) | `CINEI_WORK` |
| `/work/<project>/emission` (MEIC, CINEI v1.1) | `CINEI_EMISSION_DATA` |
| `/scratch/<u>/<user>` | `CINEI_SCRATCH` |
| `/home/<u>/<user>` | `HOME` (Python: `os.path.expanduser("~")`) |
| `<working root>/miniforge3` | `CONDA_ROOT` |
| `<working root>/miniforge3/envs/cinei_v21/bin/python` | `${CINEI_PYTHON:-python}` |
| DWD icontools path of another project | `ICONTOOLS_DIR` |
| `#SBATCH --account=<project>` | `CHANGE_ME` (set your account); inside `week5_ctl.sbatch`: `${SLURM_JOB_ACCOUNT}` |
| `#SBATCH -o <absolute path>/logs/<file>` | `logs/<file>` (relative to the submit directory) |
| code called by absolute or work-tree path (`$S/scripts/x.py`, `voc/src/x.py`) | `${CINEI_REPO}/<stage folder>/x.py` |
| `sys.path.insert(0, "<work tree code dir>")` | path relative to the file, inside this repository |
| Earth Engine user name in a repository URL | `<gee-user>` |

In Python files a string that started with a site path became `VARIABLE + "rest"`, and a short
header reads the variable from the environment. Paths in comments and docstrings were rewritten as text.
`/pool/data/...` (DKRZ shared pool) and `/sw/spack-levante` (in `configure_args_s8.txt`) are site paths of Levante and were left.

The eight patch files had only their file headers normalised to `a/` and `b/` (`patch -p1`); the hunks are unchanged.

## Changed lines per file

| File | Lines changed |
|---|---|
| `01_gee_download/ddf_feature/slurm/era5_wind_extract.sh` | 5 |
| `01_gee_download/ddf_feature/slurm/fetch_geoscf.sh` | 6 |
| `01_gee_download/ddf_feature/slurm/prep_era5_static.sh` | 2 |
| `01_gee_download/ddf_feature/slurm/run_aggregate_ddf.sh` | 6 |
| `01_gee_download/ddf_feature/slurm/run_ddf_production.sh` | 8 |
| `01_gee_download/ddf_feature/src/aggregate_ddf.py` | 4 |
| `01_gee_download/ddf_feature/src/ddf_gradient.py` | 4 |
| `01_gee_download/ddf_feature/src/ddf_preview.py` | 4 |
| `01_gee_download/ddf_feature/src/fetch_geoscf_opendap.py` | 3 |
| `01_gee_download/ddf_feature/src/read_gee_tif.py` | 4 |
| `01_gee_download/gee_code_editor/chat_20260502_proxy_batch2.js` | 1 |
| `01_gee_download/gee_code_editor/README.md` | 1 |
| `01_gee_download/regrid/resample_advanced_to_ref.py` | 3 |
| `02_statistics/build_province_id_01deg.py` | 6 |
| `02_statistics/build_province_id.py` | 6 |
| `03_ml_xgboost/control/xgboost_downscale_nox_Aprime.py` | 5 |
| `03_ml_xgboost/slurm/run_v4_build.sh` | 4 |
| `03_ml_xgboost/slurm/run_v4_sens.sh` | 4 |
| `03_ml_xgboost/slurm/run_v4_step2.sh` | 4 |
| `03_ml_xgboost/src/ablation_ddf_layers.py` | 6 |
| `03_ml_xgboost/src/ablation_ddf.py` | 5 |
| `03_ml_xgboost/src/step2_pointsource_validation.py` | 3 |
| `03_ml_xgboost/src/v4/v4_00_grids.py` | 5 |
| `03_ml_xgboost/src/v4/v4_common.py` | 6 |
| `05_icon_mapping/s8_speciation/build_inputs_ic_oem.sbatch` | 9 |
| `05_icon_mapping/s8_speciation/build_s8_oem.py` | 8 |
| `05_icon_mapping/s8_speciation/check_oem_totals.py` | 4 |
| `05_icon_mapping/slurm/build_voc_oem.sh` | 7 |
| `05_icon_mapping/slurm/co_oem_dh.sh` | 7 |
| `05_icon_mapping/slurm/upscale_oem_r03b05.sh` | 10 |
| `05_icon_mapping/src/build_co_oem.py` | 4 |
| `05_icon_mapping/src/build_oem_profiles.py` | 3 |
| `05_icon_mapping/src/build_voc_oem.py` | 9 |
| `05_icon_mapping/src/heating_profile.py` | 10 |
| `05_icon_mapping/src/make_oem_profiles_china.py` | 3 |
| `05_icon_mapping/src/make_oem_profiles.py` | 4 |
| `05_icon_mapping/src/make_species_mapping.py` | 7 |
| `05_icon_mapping/src/make_subsector_profile_map.py` | 4 |
| `05_icon_mapping/src/meic_sector_crosswalk.py` | 1 |
| `05_icon_mapping/src/meic_voc_sanity.py` | 7 |
| `05_icon_mapping/src/p2_ablation.py` | 7 |
| `05_icon_mapping/src/p2_co_product.py` | 8 |
| `05_icon_mapping/src/p2_nox_meic2021.py` | 7 |
| `05_icon_mapping/src/p2_v4_product.py` | 9 |
| `05_icon_mapping/src/split_district_heating.py` | 7 |
| `06_iconart_interface/build/build_p10.sbatch` | 7 |
| `06_iconart_interface/build/build_s8.sbatch` | 4 |
| `06_iconart_interface/mechanism/box_model/analysis.py` | 3 |
| `06_iconart_interface/mechanism/box_model/build_s7c.py` | 4 |
| `06_iconart_interface/mechanism/box_model/common.py` | 10 |
| `06_iconart_interface/mechanism/box_model/S8/mecca_S8.ini` | 2 |
| `06_iconart_interface/mechanism/box_model/stages_lib/mech.py` | 5 |
| `06_iconart_interface/mechanism/build_species_table.py` | 4 |
| `06_iconart_interface/mechanism/create_icon_code_s8.sh` | 5 |
| `06_iconart_interface/mechanism/env_caaba.sh` | 2 |
| `06_iconart_interface/mechanism/make_run_xml.py` | 4 |
| `06_iconart_interface/mechanism/make_s8_icon_eqn.py` | 4 |
| `06_iconart_interface/mechanism/mech/mecca_s8_icon.ini` | 2 |
| `06_iconart_interface/mechanism/run_xmecca_sx.sh` | 2 |
| `06_iconart_interface/preprocessing/era5/prep_era5_timestep.sh` | 1 |
| `06_iconart_interface/preprocessing/era5/remap_era5_to_icon.sh` | 2 |
| `06_iconart_interface/preprocessing/ic_lbc/build_inputs_week.sbatch` | 10 |
| `06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_month.py` | 3 |
| `06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_o3_v72.py` | 5 |
| `06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_s8_extra.py` | 6 |
| `06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_week.sbatch` | 8 |
| `06_iconart_interface/preprocessing/ic_lbc/fetch_geoscf_window.py` | 3 |
| `06_iconart_interface/preprocessing/ic_lbc/geoscf_bc_vertical.py` | 3 |
| `06_iconart_interface/preprocessing/ic_lbc/geoscf_to_icon_bc.py` | 7 |
| `06_iconart_interface/preprocessing/ic_lbc/geoscf_to_icon_ic.py` | 3 |
| `06_iconart_interface/preprocessing/ic_lbc/geoscf_to_s8_ic.py` | 10 |
| `06_iconart_interface/preprocessing/ic_lbc/geoscf_to_s8_lbc.py` | 11 |
| `06_iconart_interface/preprocessing/make_o3top_table.py` | 3 |
| `06_iconart_interface/preprocessing/merra2/check_aerosol_file.py` | 3 |
| `06_iconart_interface/preprocessing/merra2/fetch_merra2_week.sh` | 1 |
| `06_iconart_interface/preprocessing/merra2/merra2_to_r03b05.py` | 5 |
| `06_iconart_interface/preprocessing/merra2/merra2_week.py` | 6 |
| `06_iconart_interface/preprocessing/merra2/merra2_week.sbatch` | 7 |
| `06_iconart_interface/run/run_s8_50km_week.sbatch` | 10 |
| `06_iconart_interface/run/run_s8_5km.sbatch` | 9 |
| `06_iconart_interface/run/run_s8_5km_week.sbatch` | 11 |
| `06_iconart_interface/run/run_s8_smoke_r03b05.sbatch` | 9 |
| `06_iconart_interface/run/week5_ctl.sbatch` | 9 |
| `07_evaluation/cnemc/analyse_part2.py` | 11 |
| `07_evaluation/cnemc/cnemc_compare.py` | 6 |
| `07_evaluation/cnemc/common.py` | 5 |
| `07_evaluation/cnemc_prep/cnemc_raw_ascii.py` | 2 |
| `07_evaluation/cnemc_prep/cnemc_station_cells.py` | 1 |
| `07_evaluation/cnemc_prep/cnemc_stations.py` | 2 |
| `07_evaluation/cnemc/stage2_analysis.py` | 5 |
| `07_evaluation/cnemc/stage3_cnemc.py` | 10 |
| `07_evaluation/cnemc/week_analysis.py` | 7 |
| `07_evaluation/figures/anim6_s8_50km.py` | 4 |
| `07_evaluation/figures/fig_5km_vs_50km.py` | 4 |
| `07_evaluation/figures/iconplot.py` | 6 |
| `07_evaluation/satellite/trnox_tropomi.sh` | 8 |
