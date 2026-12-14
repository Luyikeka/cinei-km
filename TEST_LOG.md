# Reproducibility test log (50 km), branch repro-fixes

Date: 2026-12-14. Clone of https://github.com/Luyikeka/cinei-km at 5e21820.
Work root `work/` inside the clone (git-excluded): inputs are symbolic links to
the existing files on Levante, every output is written below `work/`. After the
tests, no file in the linked original directories was newer than the start of
the test. Runs use the existing conda environment `cinei_v21` (same software as
the original products); `environment.yml` was not used to build an environment.
Stage 1 (GEE) and stage 2 (province masks) were not rerun; the mechanism route
(CAABA/MECCA, KPP) was not rerun, the existing KPP modules
(`s8_icon/gen/for_icon`) were passed to `apply_patches.sh`.

## Results

| Test | Compared | Result |
|---|---|---|
| T1 | `NOX_xgboost_005deg_2020_v4.nc` (10 variables), `pred_01_*.npz`, `anchored_005_*.npz`, `anchors.json`, `grids.npz`, `test6b_subcell.json` | all bitwise identical; sector totals equal, max abs and max relative cell difference 0. The models were retrained in the job (the pipeline keeps no saved models). |
| T2 | `S8_OEM_MEIC2021_CINEI_R03B05.nc` used by S8_M2AER_DEPNOX_48H, 161 variables | all 161 bitwise identical; only the global attributes `source`, `speciation`, `target_grid` differ (paths). Intermediate files also bitwise identical in all variables: five 0.05 deg products, profile sets, `VOC_cinei_ZONDA_2021.nc` (49), `VOCCO_NOXMEIC2021_DH_ZONDA_2021.nc` (75), `VOCCO_NOXMEIC2021_DH_R03B05_2021.nc` (75), `s8_oem_factors.csv`. |
| T3 | patched tree against `s8_icon/icon-src-s8-p10`; 6 h run `T3_REPRO_6H` against S8_M2AER_DEPNOX_48H | patched tree: no file differs. Build 14 min. Output: all 56 variables bitwise identical at h00, h01, h03 and h06. The reference file has 11 more output variables (photo3, photo4, photo9, art_full_chemistry_o3_col, clc, qc, qi, tqc, tqi, albdif, cosmu0) that the script in the repository does not write. The reference used the binary without patch 10 (icon.S8_p09); the test binary has patch 10. |
| T4 | `cnemc_compare.py` on `T3_REPRO_6H`, window 2021-01-18 01-06 UTC | tables, JSON and both figures written, exit 0; every metric of the T3 run equals that of the reference run in the same window. Needed fixes F9 and F10. With the default window the changed script gives the same tables and JSON as the unchanged script; against the existing `p6_cnemc_metrics.json` the region values are equal and the domain values differ by at most 5e-16 relative (same with the unchanged script). |

Node-hours: 0.32 in total (build 0.238, 6 h run 0.063, five pre-processing jobs on the interactive partition 0.016).

## Fixes (what failed, the fix)

| # | Where | What failed | Fix |
|---|---|---|---|
| F1 | batch scripts of stages 1, 3, 5 | `conda activate ${CONDA_ROOT}/envs/cinei_v21` is hard-coded; the README creates an environment of another name | scripts activate `${CINEI_CONDA_ENV:-cinei-km}`; variable added to `config/paths.env.example` |
| F2 | README quick start | `sbatch` fails: account `CHANGE_ME`; the `--output` directory does not exist and Slurm does not create it | README: use `sbatch -A <account>` and create the log directory first |
| F3 | `docs/05_icon_mapping.md` | the eight Python steps are listed without working directory and arguments; `make_oem_profiles_china.py` has required arguments; the gate files go to a relative path | new `05_icon_mapping/slurm/products.sh` with the original calls, run from `$CINEI_WORK/icon-sens`; docs updated |
| F4 | `build_oem_profiles.py`, `build_voc_oem.py` | `static/emep_country_codes.yaml` is not in the repository | added as `05_icon_mapping/static/emep_country_codes.yaml`; docs say where to copy it |
| F5 | `build_voc_oem.sh`, `upscale_oem_r03b05.sh` | the validators read `inputs/xml/tracers_voc_oem.xml`, `tracers_voc_emis_fs_tagged_sec.xml`, `tracers_voc_noemis_fs_tagged_sec.xml`, which are not in the repository | the three files added in `05_icon_mapping/xml/`; docs say where to copy them |
| F6 | `co_oem_dh.sh` | `cd $CINEI_WORK/icon-sens-dev` fails when the directory does not exist | `mkdir -p` before `cd` |
| F7 | `docs/05_icon_mapping.md`, `build_s8_oem.py` | no command for the 50 km S8 emission file; the script reads `s8_icon/gen/mecca_tracers.xml`, which the repository keeps in `06_iconart_interface/xml/` | command added to the docs; default path points to the file in the repository |
| F8 | `build_p10.sbatch`, run scripts, `docs/06_iconart_interface.md` | build script checks files of the original layout (`s8_icon/patches`, `icon.S8_p07`) and stops; source and build paths are fixed; the settings of S8_M2AER_DEPNOX_48H are not documented | the two checks removed; `ICON_SRC` / `ICON_BUILD` overrides in build and run scripts; docs give the environment settings of the run |
| F9 | `cnemc_compare.py` | the window is fixed to 2021-01-19, 24 h, so a 6 h output cannot be evaluated | optional arguments `START HOURS`; defaults unchanged. This is a code change beyond a path fix: the selection of hours is now a parameter, the calculation is the same |
| F10 | `cnemc_compare.py` | `KeyError` in the figure for a run name without a colour in `SLOT` (after the tables are written) | fallback colour |
| F11 | `docs/05_icon_mapping.md`, `docs/07_evaluation.md` | docs say the output files name their arguments (they name the generator only) and that the profile set `china` is built (only `china_dh` is); the output directory `s8_icon/figures` must exist | text corrected |

## Not fixed, for the author to decide

- `build_s8_oem.py` needs `caaba-mecca/speciation/s7_emission_factors.csv` and
  `species_map.csv`. They are not in the repository; I did not add them because
  I do not know whether their content (MIR values, mass fractions) may be
  published. Without them stage 5 cannot produce the S8 file.
- `build_voc_oem.py` reads the VOC table from `$HOME/cinei_package/...` and the
  Natural Earth shapefile; both are now named in the docs, not included.
- `run_s8_smoke_r03b05.sbatch` does not write the 11 extra diagnostic variables
  that the reference run has.
- `config/paths.env.example` and `environment.yml` still use the name
  `cinei-icon-workflow`; the repository is now `cinei-km`. (Done in the second round.)
- `mecca_tracers.xml` in the top directory is an empty tracer list (103 bytes).
- The table headings of `cnemc_compare.py` say "day 2" for any window.
- `heating_profile.py` and `geoscf_to_icon_bc.py` contain Levante paths of CDO
  and of the ERA5 pool.

## Second round (same day)

| Test | Result |
|---|---|
| T1 with a fresh environment from `environment.yml` (`work/envs/cinei-km`: python 3.11.18, numpy 2.4.6, pandas 3.1.2, xarray 2026.9.0, pyarrow 26.0.1, scikit-learn 1.9.1) | Environment created without errors, nothing missing; all steps ran and the acceptance tests passed. With the unpinned xgboost 3.4.2 the product is **not** reproduced: sector totals equal (they are anchored), but 7.7 % of the total NOx mass sits in other cells (by sector: A 12.3, B 13.2, C 6.5, F 4.8, K 14.8, G 26.9 %; cell correlation 0.994 for the total, 0.76 for shipping). `anchors.json` and `test6b_subcell.json` are identical. With xgboost pinned to 3.2.0 in the same environment (other packages still newer) every variable is bitwise identical again. Cause: `subsample = 0.8`, `colsample_bytree = 0.8` with a fixed seed; the sampling differs between xgboost versions. |
| Mechanism route, steps 1 to 5, in a copy of the CAABA/MECCA 4.6.0 workspace | `stage.eqn`, `s8_icon.eqn`, `stage.spc`, `s8_changes.json`, `process_gas_s8.tbl`, `s8_tracer_params.txt`, `s8_species_props.csv` and `mecca_tracers.xml` (same checksum) identical to the originals and to the copies in the repository. The 12 KPP modules in `for_icon/` are identical to `s8_icon/gen/for_icon` in every code line; `messy_mecca_kpp_precision.f90` is byte-identical, the other 11 differ only in the KPP header (time, working directory) and, in `messy_mecca_kpp_global.f90`, in the xmecca information strings (time stamp, file listings and sums of the intermediate files, which contain the path, `KPP_HOME`). |

Node-hours of the second round: 0.004 (two jobs on the interactive partition). Total 0.32.

| # | Where | What failed | Fix |
|---|---|---|---|
| F12 | `environment.yml` | xgboost unpinned: a new environment gives another product | `xgboost=3.2.0`; versions of the original environment in a comment |
| F13 | `mechanism/mech/mecca_s8_icon.ini`, README step 3 | the ini holds `${CINEI_WORK}`, which xmecca does not expand; linking it as the README says cannot work | new `run_xmecca_s8.sh` writes the ini with expanded paths and runs xmecca |
| F14 | `create_icon_code_s8.sh` | reads the awk script from `s8_icon/scripts` and stops when `s8_icon/icon-src-s8` does not exist | awk script taken from the script directory; copy into an ICON tree only when `ICON_ART_HOME` is set |
| F15 | `mechanism/README.md` | required directory layout and the files of step 1 that are not in the repository were not stated | README extended |
| F16 | top directory, names | empty `mecca_tracers.xml` (read by nothing) removed; `cinei-icon-workflow` renamed to `cinei-km` everywhere | |

Step 1 of the mechanism route needs files outside the repository
(`caaba-mecca/scenarios.yaml`, `caaba-mecca/harness/common.py`,
`caaba-mecca/speciation/tables/`, the `cinei` VOC table, the MEIC MIR table,
the NMVOC product); steps 2 to 5 need only CAABA/MECCA 4.6.0 and `stage.spc`.

## Third round

- **xgboost version.** The spatial distribution depends on the xgboost version
  through the row and column subsampling (3.4.2 against 3.2.0: 7.7 % of the NOx
  mass relocated, shipping 26.9 %). Results are reproducible only with xgboost
  3.2.0. A multi-seed ensemble is the planned way to quantify this sensitivity.
  The same note is in `03_ml_xgboost/README.md`.
- **Speciation tables added.** `s7_emission_factors.csv` and `species_map.csv`
  (without the columns `MIR` and `mass_pct_national`) are now in
  `05_icon_mapping/s8_speciation/`, and `build_s8_oem.py` reads them there. With
  these files the 50 km S8 emission file is again bitwise identical in all 161
  variables to the one used by S8_M2AER_DEPNOX_48H, and the factor table is
  identical. This closes the first point of "Not fixed" above.
