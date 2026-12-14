# 03 ML integration (XGBoost)

Training and prediction of the sector emission distribution (CINEI v2, NOx),
and the shared `v4` package used by stages 2 to 4.

- `src/ablation_ddf.py`: `XGB_PARAMS` (200 trees, depth 6, learning rate 0.1)
  and `build_targets()` (MEIC 0.1° sector merge).
- `src/v4/v4_common.py`: grids, paths, sector to GNFR map, weight chains.
- `src/v4/v4_10_predict.py`: trains per sector and predicts at 0.1°
  (43 features + lon/lat; the energy sector also uses the two DDf features).
- `src/v4/v4_6b_subcell.py`: sub-cell test that selects the energy-sector weight.
- `src/step2_pointsource_validation.py`, `src/ablation_ddf_layers.py`,
  `src/v4/v4_step2.py`: point-source validation.
- `control/xgboost_downscale_nox_Aprime.py`: provincial cross-validation run
  that fixed the 43-feature configuration.
- `slurm/`: batch drivers.

Details: `docs/03_ml_xgboost.md`.

**Dependence on the xgboost version.** The fit uses row and column subsampling
(`subsample = 0.8`, `colsample_bytree = 0.8`, fixed seed), and the sampling
differs between xgboost versions. With xgboost 3.4.2 instead of 3.2.0 the
provincial sector totals are unchanged (they are anchored), but 7.7 % of the
NOx mass is relocated between cells (shipping 26.9 %). The published product is
reproducible only with xgboost 3.2.0 (`environment.yml` pins it). A multi-seed
ensemble is the planned way to quantify this sensitivity.
