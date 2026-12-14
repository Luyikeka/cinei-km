# 02 Economic statistics

Provincial totals that anchor the downscaled fields.

- `build_province_id.py`, `build_province_id_01deg.py`: province masks from
  GADM at 0.25° and 0.1°; `province_id_mapping_01deg.csv` maps ids to names.
- `../03_ml_xgboost/src/v4/v4_00_grids.py`: builds the provincial anchor tables
  (`anchors.json`).

The pipeline starts from the gridded CINEI v1.1 file (`NOx_2020.nc`, 0.25°,
doi:10.5281/zenodo.15000795) and the MEIC tables. The code that builds
CINEI v1.1 from the statistics is not part of this repository.

## MEIC

MEIC data are not distributed here, and neither is `anchors.json`, because it
contains provincial MEIC totals. Obtain MEIC yourself from
http://meicmodel.org.cn and place the files under `$CINEI_EMISSION_DATA`:

- `meic/MEIC0.1/NOx_0.1x0.1.nc`: gridded NOx at 0.1° by sector (training target of stage 3);
- `meic/v2_csv/<year>.xlsx`: provincial accounts by subsector (sheet `NOx`; stage 5 uses 2021).

`v4_00_grids.py` then writes `anchors.json`.

## Format of `anchors.json`

Three anchor tables. `totals` maps sector → province id (as in
`province_id_mapping_01deg.csv`) → annual total in t yr-1.

**Dummy example: all numbers are invented and only show the format.**

```json
{
  "anchor_primary": {
    "source": "CINEI v1.1 NOx_2020.nc, area-weighted provincial totals",
    "year": 2020,
    "units": "t yr-1 (province total)",
    "method": "free text",
    "decision": "free text",
    "totals": {
      "energy":         {"1": 111.1, "2": 22.2},
      "industry":       {"1": 333.3, "2": 44.4},
      "residential":    {"1": 55.5,  "2": 6.6},
      "transportation": {"1": 777.7, "2": 88.8},
      "agriculture":    {"1": 9.9,   "2": 1.1},
      "shipping":       {"1": 2.2,   "2": 3.3}
    }
  },
  "sensitivity_meic_grid": {
    "source": "MEIC 0.1 deg gridded NOx",
    "units": "t yr-1 (province total)",
    "role": "free text",
    "year": "free text",
    "totals": {"energy": {"1": 100.0, "2": 20.0}, "industry": {"1": 300.0, "2": 40.0},
               "residential": {"1": 50.0, "2": 6.0}, "transportation": {"1": 700.0, "2": 80.0},
               "agriculture": {"1": 9.0, "2": 1.0}, "shipping": {"1": 2.0, "2": 3.0}}
  },
  "sensitivity_meic_accounts": {
    "source": "MEIC v2 provincial accounts",
    "year": 2021,
    "units": "t yr-1 (province total)",
    "role": "free text",
    "subsector_map": {"energy": ["<MEIC subsector>"], "industry": ["<MEIC subsector>", "<MEIC subsector>"],
                      "residential": ["<MEIC subsector>"], "transportation": ["<MEIC subsector>"],
                      "agriculture": [], "shipping": []},
    "notes": {"agriculture": "free text", "shipping": "free text"},
    "totals": {"energy": {"1": 120.0, "2": 25.0}, "industry": {"1": 350.0, "2": 45.0},
               "residential": {"1": 60.0, "2": 7.0}, "transportation": {"1": 800.0, "2": 90.0}}
  },
  "n_provinces": 2,
  "n_split_cells": 0
}
```

The real file has one entry per province in every sector. Stage 4 reads
`anchor_primary` by default; the two `sensitivity_*` tables are used by
`run_v4_sens.sh`. Details: `docs/02_statistics.md`.
