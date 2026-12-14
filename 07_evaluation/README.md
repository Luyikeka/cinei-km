# 07 Evaluation

- `cnemc_prep/`: CNEMC raw files → station list and monthly files, station to
  ICON cell mapping, analysis region.
- `cnemc/`: comparison of the S8 runs with CNEMC (NO2, O3, CO). Stations are
  sampled at their containing cell, outside the boundary zone. NMB is given
  with two methods:
  - cell-hour: stations with at least 75 % valid hours, averaged per cell and
    hour, NMB = Σ(M − O) / ΣO over cell-hours (`cnemc_compare.py`, `stage3_cnemc.py`);
  - station median: stations with at least 20 of 24 valid hours, hourly median
    over the stations of a region, NMB from the medians (`stage2_analysis.py`,
    `week_analysis.py`, `figures/`).
- `figures/`: diurnal cycles, 5 km against 50 km, NMB summary.
- `satellite/`: passive NOx column against TROPOMI NO2 (pattern only, no
  averaging kernels). There is no HCHO column comparison.

No observations are included. Details: `docs/07_evaluation.md`.
