"""v4 stage 10: MASK FIRST, then predict at 0.1 deg (pillars P1, P2).

The mask is applied BEFORE inference, not after. v3 called predict over all 25,920,000
global cells and XGBoost, having no concept of "no data here", returned in-range values
everywhere (3,300 t of Public Power in Antarctica). Masking first also makes inference
~40x cheaper.

Prediction is at 0.1 deg, the NATIVE training resolution, where the model is validated
out-of-sample. It is NEVER applied to 0.05 cells: that is stage 30's dasymetric split,
which is mass-conservative by construction.

Sector A carries the two DDf layers (DECISION D1). Other sectors use the 43-feature set.

  python src/v4/v4_10_predict.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v4.v4_common import (OUT, SECTORS, H1, W1, FEAT_PARQUET, assert_grid_contract,
                          axes01, ddf_05, mean01, province_01)
from ablation_ddf import XGB_PARAMS, build_targets
from xgboost import XGBRegressor

DDF_SECTORS = {"energy"}          # D1: ddf_cold + ddf_warm promoted for sector A only


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert_grid_contract()

    df = pd.read_parquet(FEAT_PARQUET)
    base = [c for c in df.columns if c not in ("lon", "lat")]
    X_base = np.stack([mean01(df[c].values.astype(np.float64).reshape(1000, 1600))
                       .ravel() for c in base], 1)
    ddf = np.stack([mean01(ddf_05(t)).ravel() for t in ("cold", "warm")], 1)
    lon1, lat1 = axes01()
    LO, LA = np.meshgrid(lon1, lat1)
    latlon = np.column_stack([LA.ravel(), LO.ravel()])

    pid = province_01()
    m = (pid > 0).ravel()                       # <-- THE MASK, applied BEFORE inference
    print(f"mask: predicting {m.sum():,} China cells of {H1 * W1:,} "
          f"({100 * m.mean():.1f}%); the other {(~m).sum():,} are never seen by the model")

    targets = build_targets()
    meta = {}
    for sec in SECTORS:
        feats = base + ["lat", "lon"]
        X = np.column_stack([X_base, latlon])
        if sec in DDF_SECTORS:
            X = np.column_stack([X_base, ddf, latlon])
            feats = base + ["ddf_cold", "ddf_warm", "lat", "lon"]
        y = targets[sec]

        mdl = XGBRegressor(**XGB_PARAMS)
        mdl.fit(X[m].astype(np.float32), y[m], verbose=False)

        pred = np.zeros(H1 * W1)
        pred[m] = np.maximum(mdl.predict(X[m].astype(np.float32)), 0.0)
        pred = pred.reshape(H1, W1)

        assert np.all(np.isfinite(pred)) and np.all(pred >= 0)
        assert pred[pid == 0].sum() == 0, "prediction leaked outside the mask"
        np.savez_compressed(OUT / f"pred_01_{sec}.npz", pred=pred.astype(np.float64))
        meta[sec] = dict(n_features=int(X.shape[1]), uses_ddf=sec in DDF_SECTORS,
                         n_cells_predicted=int(m.sum()),
                         pred_total_raw=float(pred.sum()),
                         target_total=float(y[m].sum()))
        print(f"  {sec:<15} GNFR-{SECTORS[sec]['gnfr']}  {X.shape[1]:>2} feats  "
              f"pred sum {pred.sum() / 1e6:>7.3f} Tg   target {y[m].sum() / 1e6:>7.3f} Tg")

    json.dump(dict(stage="10_predict", masked_before_inference=True,
                   resolution="0.1 deg (native training resolution)",
                   model=XGB_PARAMS, ddf_sectors=sorted(DDF_SECTORS), sectors=meta),
              open(OUT / "stage10.json", "w"), indent=2)
    print(f"\nwrote pred_01_*.npz and {OUT / 'stage10.json'}")
    print("NOTE: these raw magnitudes are NOT the product. Stage 40 anchors them to the "
          "CINEIv1.1 provincial totals; only the PATTERN survives.")


if __name__ == "__main__":
    main()
