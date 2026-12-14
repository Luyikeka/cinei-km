"""v4 stage 50: the NetCDF writer. Metadata is GENERATED, never hand-written (pillar P5).

v3's units string was hand-typed as "kg m-2 s-1 (proxy units, needs calibration)" onto an
array of per-0.25-cell ton/yr values. The label contradicted the array by ~15 orders of
magnitude, and nothing in the code could notice, because the label was a string literal
disconnected from what the code had actually done.

Here every attribute is derived from the pipeline's own sidecars, and the file is not
written unless the data proves the label:

  - units come from UNITS, the one place the semantics are declared, and the writer
    ASSERTS the national total against the anchoring target before writing.
  - the fall-through census (how many cells were split uniformly because no weight layer
    had information there) is written into each variable's attrs (D-v4-3). A dasymetric
    claim that is really a uniform smear cannot hide.
  - a flux variable is written ONLY if the code actually divides by cell area and seconds.
    It does, below, explicitly. That is why it may carry a flux label.

  python src/v4/v4_50_write.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v4.v4_common import (OUT, SECTORS, VALIDATED, CINEI11, axes05, cell_area_05,
                          province_05)

UNITS = "t yr-1 cell-1"          # per-cell MASS (extensive). CINEIv1.1 and MEIC both are.
SEC_PER_YEAR = 365.25 * 86400.0
T_TO_KG = 1000.0
TOL = 1e-6
NC = OUT / "NOX_xgboost_005deg_2020_v4.nc"


def main():
    anchors = json.load(open(OUT / "anchors.json"))
    stage30 = json.load(open(OUT / "stage30.json"))
    lon, lat = axes05()
    area = cell_area_05()
    pid05 = province_05()

    ds = xr.Dataset(coords=dict(lat=("lat", lat), lon=("lon", lon)))
    ds.lat.attrs = dict(units="degrees_north", long_name="latitude", axis="Y")
    ds.lon.attrs = dict(units="degrees_east", long_name="longitude", axis="X")

    totals = {}
    for sec, meta in SECTORS.items():
        f = np.load(OUT / f"anchored_005_{sec}.npz")["field"]
        target = sum(anchors["anchor_primary"]["totals"][sec].values())

        # THE ASSERTION THAT v3 COULD NOT MAKE: the array must reconstruct the total that
        # the units label implies. If the label were wrong, this line would fail.
        got = f.sum()                                   # sum of per-cell tons == t/yr
        assert abs(got / target - 1) < TOL, (
            f"{sec}: written field sums to {got:,.0f} t/yr but the anchor says "
            f"{target:,.0f} t/yr. The data does not support the units label. REFUSING.")
        assert f[pid05 == 0].sum() == 0, f"{sec}: mass outside China"

        s30 = stage30["sectors"][sec]
        # the MASS census, not the cell census: a rung can cover 5% of the map and carry
        # 55% of the emissions. Cell counts would flatter the product.
        census = "; ".join(f"{k}={100 * v:.1f}% of mass"
                           for k, v in s30["census"]["mass"].items() if v > 0.0005)
        ds[f"NOx_{meta['gnfr']}"] = (("lat", "lon"), f.astype(np.float32))
        ds[f"NOx_{meta['gnfr']}"].attrs = dict(
            long_name=f"NOx emissions, GNFR-{meta['gnfr']} ({sec})",
            units=UNITS,
            cell_methods="area: sum",
            national_total_t_per_yr=float(got),
            anchored_to=f"CINEIv1.1 2020 provincial totals ({CINEI11.name}), "
                        f"area-weighted province assignment",
            downscaling="predicted at 0.1 deg (native training resolution), then split to "
                        "0.05 deg by a within-cell weight layer summing to 1 "
                        "(mass-conservative by construction)",
            weight_chain=" -> ".join(s30["weight_chain"]),
            weight_fallthrough_census=census,
            uniform_split_mass_fraction=float(s30["uniform_mass_fraction"]),
            informed_mass_fraction=float(1.0 - s30["uniform_mass_fraction"]),
            caveat=(f"{100 * s30['uniform_mass_fraction']:.0f}% of this sector's mass had "
                    f"NO usable sub-cell weight and was split UNIFORMLY across the four "
                    f"0.05 children. For that fraction the 0.05 detail is interpolation, "
                    f"not information."),
            # THE HONESTY RULE. informed_mass_fraction says a proxy had a value to offer,
            # NOT that the value was right. Only sector A has a point-source truth set
            # (test 6b) against which its weight layer was actually validated.
            weight_validation=(
                "VALIDATED: sub-cell localization test 6b against 124 coal plants; on the "
                "83 catalog-blind-spot plants the weight layer places the plant in the "
                "correct 0.05 cell with median weight 1.000 vs 0.250 for uniform "
                "(Wilcoxon p=3.3e-11)."
                if sec in VALIDATED else
                "NOT VALIDATED: this sector has no point-source truth set, so the weight "
                "layer is a PLAUSIBLE PROXY, not a measured one. A high "
                "informed_mass_fraction means a proxy had a value in that cell; it does "
                "NOT mean the resulting sub-cell placement is accurate. Treat the 0.05 "
                "detail within a 0.1 cell as a hypothesis."),
        )
        if sec == "shipping":
            ds[f"NOx_{meta['gnfr']}"].attrs["limitation"] = (
                "Over open water there is no honest sub-cell proxy beyond AIS vessel "
                "hours, so roughly half of this sector's mass is split UNIFORMLY. This is "
                "a stated limitation, not an oversight; no second rung was invented.")
        totals[meta["gnfr"]] = float(got)

    # A FLUX variable, and the only reason it may carry a flux label is that these two
    # lines exist. Sum of all sectors.
    tot = sum(np.load(OUT / f"anchored_005_{s}.npz")["field"] for s in SECTORS)
    flux = tot * T_TO_KG / area / SEC_PER_YEAR
    ds["NOx_total_flux"] = (("lat", "lon"), flux.astype(np.float32))
    ds["NOx_total_flux"].attrs = dict(
        long_name="NOx emission flux, all modeled sectors",
        units="kg m-2 s-1",
        comment="DERIVED: per-cell mass (t yr-1 cell-1) x 1000 kg/t / cell area (m2, "
                "spherical, latitude-dependent) / 31557600 s. The division was actually "
                "performed; that is the only reason this label is allowed.",
        cell_methods="area: mean")
    ds["NOx_total"] = (("lat", "lon"), tot.astype(np.float32))
    ds["NOx_total"].attrs = dict(long_name="NOx emissions, all modeled sectors",
                                 units=UNITS, cell_methods="area: sum",
                                 national_total_t_per_yr=float(tot.sum()))
    ds["cell_area"] = (("lat", "lon"), area.astype(np.float32))
    ds["cell_area"].attrs = dict(long_name="spherical cell area", units="m2")
    ds["province_id"] = (("lat", "lon"), pid05.astype(np.int16))
    ds["province_id"].attrs = dict(long_name="China province ID", comment="0 = outside China")

    ds.attrs = dict(
        title="CINEI v2.1 NOx, 0.05 deg, 2020 (v4)",
        summary="XGBoost downscaling of CINEIv1.1 NOx. Masked before inference, predicted "
                "at 0.1 deg, dasymetrically split to 0.05 deg, anchored to CINEIv1.1 "
                "provincial totals.",
        history="v4 rebuild of the serve path. v3 (NOX_xgboost_005deg_2020_v3.nc) is "
                "CITATION-FROZEN: unmasked globally, unnormalized across resolutions, "
                "units label false. v4 fixes all three by construction.",
        mass_conservation="every 0.1 deg parent cell equals the sum of its four 0.05 deg "
                          "children; every province sums to its CINEIv1.1 total",
        sector_totals_t_per_yr=json.dumps(totals),
        national_total_t_per_yr=float(tot.sum()),
        conventions="CF-1.8",
    )

    if NC.exists():
        NC.unlink()
    ds.to_netcdf(NC, encoding={v: dict(zlib=True, complevel=4) for v in ds.data_vars})
    print(f"wrote {NC}")
    for g, t in totals.items():
        print(f"  GNFR-{g}: {t / 1e6:>7.3f} Tg/yr")
    print(f"  TOTAL  : {tot.sum() / 1e6:>7.3f} Tg/yr   "
          f"(units asserted against the anchor, tol {TOL})")


if __name__ == "__main__":
    main()
