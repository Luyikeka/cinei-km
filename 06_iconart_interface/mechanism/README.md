# S8 mechanism route: MECCA → KPP → ICON-ART

CAABA/MECCA 4.6.0 (with KPP) is required and is not included; get it from the
official distribution (Sander et al., 2019). `env_caaba.sh` sets the compiler
environment used on Levante.

1. `box_model/build_s7c.py` (variant S8) with `species_defs.py`, `kinetics.py`,
   `common.py`, `analysis.py`, `stages_lib/mech.py`, `harness/setup_common.py`:
   writes the box-model mechanism `stage.eqn` (copy in `gpl/`), the species file and
   `S8/mecca_S8.ini`; `S8/s8_changes.json` lists the changes against the
   previous stage.
2. `make_s8_icon_eqn.py`: `stage.eqn` → `s8_icon.eqn` (copy in `gpl/`) and `s8_icon.spc`
   (removes test reactions, maps two photolysis channels).
3. `run_xmecca_s8.sh [CAABA_DIR]`: writes `mech/mecca_s8_icon.ini` with the
   paths expanded into `mecca/ini/` (xmecca does not expand `${CINEI_WORK}`)
   and runs `./xmecca`; KPP writes the Fortran modules. `run_xmecca_sx.sh` is
   the call used for the earlier stages.
4. `build_species_table.py`: `mech/s8_tracer_params.txt`,
   `mech/s8_species_props.csv` and the gas process table.
5. `create_icon_code_s8.sh` with `write_tracers_to_xml.awk` (run it in an empty
   directory): converts the KPP output to the ICON-ART mecicon form
   (`for_icon/*.f90`) and writes `mecca_tracers.xml`. With `ICON_ART_HOME` set
   it also copies both into that source tree. Both are modified from the KIT
   ICON-ART coupling scripts.
6. `make_run_xml.py`, then `make_hadv22_xml.py` for 5 km: run-time XML variants.
   The `_depnox` variants differ only in the `reac` value of NO2 (0.1) and NO (0).

The two `.eqn` files and patch 01 are in `gpl/` under GPL-3.0 (`gpl/README.md`);
`create_icon_code_s8.sh` and `write_tracers_to_xml.awk` are CC-BY-4.0 derivatives
(attribution in their headers). Everything else here is BSD-3-Clause.

Pass the directory with `for_icon/*.f90` to `../apply_patches.sh` as `KPP_DIR`.
The species file and the process table are not included because they are
CAABA/MECCA files with a few added lines; steps 2 and 4 write them again.

Layout the scripts expect below `$CINEI_WORK`:
`caaba-mecca/src/caaba_4.6.0` (step 1 reads `gas.eqn`, `gas.spc`),
`s8_icon/caaba_4.6.0` (steps 3 to 5; may be the same installation),
`caaba-mecca/.venv` (Python with the modules xmecca needs),
outputs in `caaba-mecca/speciation/S8/` and `s8_icon/mech/`.
Step 1 also reads files of the box-model work that are not in this repository:
`caaba-mecca/scenarios.yaml`, `caaba-mecca/harness/common.py`,
`caaba-mecca/speciation/tables/`, the VOC table of the `cinei` package, the
MEIC MIR table and the NMVOC product of stage 5. Without them, start at step 2
with `gpl/stage.eqn` and the species file `stage.spc` (CAABA `gas.spc` plus the
lumped species written by step 1).
