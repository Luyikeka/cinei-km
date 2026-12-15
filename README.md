# cinei-km

From the CINEI emission inventory to ICON-ART at 5 km: the code of the main
pipeline, collected from the working directories into one repository.

![cinei-km workflow: concept, tools, data, compute and storage](docs/cinei_km_pipeline.png)

Top: the concept; below: tools, data, compute and storage for each of the seven stages (folders 01–07). Compute and storage are given per emission year (inventory) and per simulated month (model).

## Stages

| Stage | Folder | What it does | Main product |
|---|---|---|---|
| 1 | `01_gee_download/` | Earth Engine exports of the satellite and geospatial products, regridding to the 0.05° grid, 43-feature table, NO2 flux-divergence feature | feature table (parquet) |
| 2 | `02_statistics/` | province masks; provincial anchor totals | `anchors.json` |
| 3 | `03_ml_xgboost/` | XGBoost training and prediction per sector (CINEI v2 NOx) | sector fields at 0.1° |
| 4 | `04_downscaling/` | split to 0.05° with proxy weights, provincial anchoring, NetCDF writer | `NOX_xgboost_005deg_2020_v4.nc` |
| 5 | `05_icon_mapping/` | NOx / CO / NMVOC products, temporal and vertical profiles, remapping to the ICON grids, speciation to the S8 classes | OEM emission files on R02B09 and R03B05 |
| 6 | `06_iconart_interface/` | ICON-ART patches, tracer XML, run scripts, S8 mechanism route (MECCA → KPP → ICON-ART), IC/LBC and MERRA-2 preprocessing | patched ICON-ART binary, run set-up |
| 7 | `07_evaluation/` | CNEMC station comparison (NMB, two methods), TROPOMI NO2 column pattern check | tables and figures |

Plain-text version of the workflow (fallback for the figure; vector version: `docs/cinei_km_pipeline.svg`):

```
 satellite and        economic          XGBoost        downscaling      ICON grid         ICON-ART        evaluation
 auxiliary data  -->  statistics   -->  (43 features) -> to 0.05 deg --> mapping      --> interface  -->  (CNEMC,
 (Earth Engine)       (provincial       CINEI v2,        by GNFR         R02B09 5 km,     patches, XML,    satellite)
                      totals)           NOx              sector          R03B05 50 km     S8 mechanism
 01_gee_download      02_statistics     03_ml_xgboost    04_downscaling  05_icon_mapping  06_iconart_      07_evaluation
                                                                                          interface
```

## Where the pipeline starts, and what the ICON runs use

- The pipeline does not start from raw economic statistics. It starts from the
  gridded CINEI v1.1 inventory (`NOx_2020.nc`, 0.25°,
  doi:10.5281/zenodo.15000795) and the MEIC tables; the provincial totals are
  taken from them (`02_statistics/`).
- The ICON emission files do not use `NOX_xgboost_005deg_2020_v4.nc` directly.
  They use its spatial shape, rescaled per province and sector to the MEIC 2021
  provincial totals (`05_icon_mapping/src/p2_nox_meic2021.py`).
- MEIC is not distributed here. Obtain it from http://meicmodel.org.cn;
  `02_statistics/README.md` lists the files needed and describes the format of
  `anchors.json` with a dummy example.

Stages 2 to 4 share one Python package (`03_ml_xgboost/src/v4`), so their code
stays together in `03_ml_xgboost/`; the folders `02_statistics/` and
`04_downscaling/` say which files belong to them.

## Quick start

```bash
conda env create -f environment.yml
conda activate cinei-km
cp config/paths.env.example config/paths.env   # edit the paths
source config/paths.env
```

Batch scripts: set your Slurm account with `sbatch -A <account> ...` (the
scripts carry the placeholder `CHANGE_ME`), and create the log directory named
in the `#SBATCH --output` line of the script before submitting (for example
`mkdir -p slurm/logs`); Slurm does not create it and the job fails without a
message otherwise.

Then follow the page of each stage in `docs/`. The scripts were developed on
DKRZ Levante (Slurm, CDO, Intel build of ICON). They are copies of the scripts
that produced the results, with site paths replaced by variables
(`docs/path_changes.md`); they were syntax-checked after that change, not re-run.

## What is not here

- No data: no inventories (MEIC, CINEI v1.1), no observations (CNEMC), no
  model output.
- No ICON source. The patches apply to `icon-2025.10-public`
  (`06_iconart_interface/apply_patches.sh`).
- Earth Engine: three of the four Code Editor scripts are unverified copies,
  and three exports have no script yet (`01_gee_download/README.md`).
- No CAABA/MECCA or KPP source, and no KPP-generated Fortran. Get CAABA/MECCA
  from its official distribution and regenerate the S8 modules
  (`06_iconart_interface/mechanism/README.md`).

## Licence and citation

The repository is under the BSD-3-Clause licence (`LICENSE`), with this split:

| Part | Licence |
|---|---|
| everything not listed below | BSD-3-Clause |
| `06_iconart_interface/mechanism/gpl/` (the two `.eqn` mechanism files, which use CAABA/MECCA rate expressions, and patch 01, which changes a GPL file of ICON-ART) | GPL-3.0, see the `LICENSE` and `README.md` in that folder |
| `06_iconart_interface/mechanism/create_icon_code_s8.sh`, `write_tracers_to_xml.awk` (modified from the data package of Hoshyaripour et al., 2026) | CC BY 4.0, attribution in the file headers |

The KPP-generated S8 modules are not distributed; the mechanism route
regenerates them. Details: `docs/licence_notes.md`.

To cite, see `CITATION.cff`. Contact: Yijuan Zhang, yijuancham@gmail.com,
yijuan.zhang@outlook.com.
