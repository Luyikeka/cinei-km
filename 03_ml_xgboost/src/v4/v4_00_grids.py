"""v4 stage 00: prove the grid contract, and build the provincial anchor table.

Anchor = CINEIv1.1 2020 provincial totals, area-weighted for boundary cells (D-v4-1).
Sensitivity variants (computed here, shipped as alternatives, never as primary):
  - MEIC 0.1 gridded provincial totals
  - MEIC v2 provincial accounts table (2021-2023 only; no 2020 -> reported, not built)

Fortunate exact alignment, verified below: the CINEIv1.1 0.25 grid (lon 70-150,
lat 10-60) is EXACTLY 5x5 blocks of our 0.05 grid, so the area weighting is exact and
needs no interpolation.

  python src/v4/v4_00_grids.py
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")
import json
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from v4.v4_common import (OUT, CINEI11, MEIC01, SECTORS, H5, W5, assert_grid_contract,
                          axes05, cell_area_05, province_01, province_05)
from ablation_ddf import build_targets

SUB = 5          # one 0.25 cell = 5x5 cells of 0.05
H25, W25 = 200, 320

PROVINCE_MAP = __import__("pathlib").Path(
    CINEI_WORK + "/cinei_v2.1/static/province_mask/province_id_mapping_01deg.csv")
ACCOUNTS_YEAR = 2021          # nearest available to 2020; there is no 2020 accounts table
ACCOUNTS_XLSX = __import__("pathlib").Path(
    CINEI_EMISSION_DATA + f"/meic/v2_csv/{ACCOUNTS_YEAR}.xlsx")
# MEIC v2 subsectors -> CINEI sectors. Explicit, because the mapping is a judgment call
# and must be inspectable rather than buried.
# NOTE on 供热 (district heating): it is NOT folded into energy. The gridded MEIC NOx_POWER
# national total (3.790 Tg) tracks 电力 ALONE (3.733 Tg in 2020); adding 供热 would inflate
# energy to 5.9 Tg and silently redefine the sector. Where the gridded product puts heating
# is not documented, so this variant leaves 供热 UNASSIGNED rather than guessing.
# Source of the MEIC totals: MEIC v2 provincial accounts and MEIC gridded product, Tsinghua University, http://meicmodel.org.cn (Li et al., 2017, Natl. Sci. Rev., 4, 834-866; Zheng et al., 2018, Atmos. Chem. Phys., 18, 14095-14111).
ACCOUNTS_MAP = {
    "energy":         ["电力"],
    "industry":       ["工业锅炉", "水泥", "焦化", "钢铁", "石化化工", "油气储运",
                       "工业涂装", "印刷印染", "建筑涂料", "其他工业行业"],
    "residential":    ["民用燃煤", "民用生物质燃烧", "民用化学品使用", "其他民用源"],
    "transportation": ["汽油车", "柴油车", "摩托车", "非道路移动源"],
    "agriculture":    ["化肥施用", "畜牧养殖"],
    "shipping":       [],          # MEIC v2 accounts have no shipping subsector
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert_grid_contract()
    print("grid contract: OK (0.1 <-> 0.05 parent map, province replication, "
          "features_005 lattice)")

    pid01, pid05 = province_01(), province_05()
    provs = sorted(int(p) for p in np.unique(pid01) if p > 0)
    print(f"provinces: {len(provs)}  ids {provs[0]}..{provs[-1]}")

    # --- CINEIv1.1: check it really is a 5x5 superset of our 0.05 grid ---
    c = xr.open_dataset(CINEI11)
    lon5, lat5 = axes05()
    assert np.allclose(np.sort(c.lon.values), np.sort(lon5.reshape(W25, SUB).mean(1)),
                       atol=1e-9), "CINEIv1.1 lon lattice is not 5x5 of our 0.05 grid"
    assert np.allclose(np.sort(c.lat.values), np.sort(lat5.reshape(H25, SUB).mean(1)),
                       atol=1e-9), "CINEIv1.1 lat lattice is not 5x5 of our 0.05 grid"
    # CINEIv1.1 lat ASCENDS, ours descends: flip it onto our orientation, do not assume
    flip = c.lat.values[0] < c.lat.values[-1]
    print(f"CINEIv1.1 grid: {H25}x{W25} at 0.25 deg, exact 5x5 of our 0.05 grid "
          f"(lat {'ascending, flipped' if flip else 'descending'})")

    # --- area-weighted province fractions per 0.25 cell ---
    area5 = cell_area_05()
    a25 = area5.reshape(H25, SUB, W25, SUB).sum(axis=(1, 3))          # (200, 320)
    frac = {}
    for p in provs:
        ap = (area5 * (pid05 == p)).reshape(H25, SUB, W25, SUB).sum(axis=(1, 3))
        frac[p] = ap / a25
    china_frac = sum(frac.values())
    split = int(((china_frac > 1e-9) & (china_frac < 1 - 1e-9)).sum())
    print(f"0.25 cells with any China area: {int((china_frac > 1e-9).sum()):,}  "
          f"(of which {split:,} straddle the border or a province line and are SPLIT)")

    # --- the anchor table ---
    anchor, sens_meic, prov_frac_out = {}, {}, {}
    meic = build_targets()
    print(f"\n{'sector':<15}{'GNFR':>5}{'v1.1 raw':>11}{'v1.1 CHINA':>12}"
          f"{'MEIC 0.1':>11}{'ratio':>8}")
    for sec, meta in SECTORS.items():
        v = np.nan_to_num(c[meta["cinei11"]].values)
        if flip:
            v = v[::-1, :]
        tp = {int(p): float((v * frac[p]).sum()) for p in provs}
        anchor[sec] = tp
        tot = sum(tp.values())

        m = meic[sec].reshape(pid01.shape)
        mp = {int(p): float(m[pid01 == p].sum()) for p in provs}
        sens_meic[sec] = mp
        mtot = sum(mp.values())

        print(f"{sec:<15}{meta['gnfr']:>5}{v.sum() / 1e6:>10.3f}T{tot / 1e6:>11.3f}T"
              f"{mtot / 1e6:>10.3f}T{tot / mtot if mtot else float('nan'):>8.3f}")

    # --- THIRD anchor table: MEIC v2 provincial ACCOUNTS (outer sensitivity) ---
    # A true accounts table (31 provinces x 22 subsectors, ton/yr), but 2021-2023 only:
    # there is NO 2020, so it can never be primary for a 2020 product. Used as the OUTER
    # sensitivity bound, i.e. "what if we anchored to a different inventory version too".
    sens_acct, acct_note = {}, {}
    try:
        import pandas as pd
        names = pd.read_csv(PROVINCE_MAP)
        id_of = {r.NAME_1: int(r.province_id) for r in names.itertuples()}
        alias = {"Inner Mongolia": "Nei Mongol", "Tibet": "Xizang",
                 "Ningxia": "Ningxia Hui", "Xinjiang": "Xinjiang Uygur"}
        a = pd.ExcelFile(ACCOUNTS_XLSX).parse("NOx")
        for sec, subs in ACCOUNTS_MAP.items():
            if not subs:
                acct_note[sec] = "MEIC v2 accounts have NO shipping subsector: unavailable"
                continue
            row = a[a.sector.isin(subs)]
            tp = {}
            unmatched = []
            for col in row.columns:
                if col in ("year", "month", "sector"):
                    continue
                pid_ = id_of.get(alias.get(col, col))
                if pid_ is None:
                    unmatched.append(col)
                    continue
                tp[pid_] = float(np.nan_to_num(row[col].values).sum())
            if sum(tp.values()) <= 0:
                acct_note[sec] = ("MEIC v2 accounts report ZERO NOx for this sector "
                                  "(soil/livestock NOx is outside MEIC's anthropogenic "
                                  "scope): cannot anchor, sector dropped from this variant")
                continue
            sens_acct[sec] = tp
            if unmatched:
                acct_note[sec] = f"unmatched province names: {unmatched}"
    except Exception as e:                                     # never block the primary
        acct_note["error"] = f"{type(e).__name__}: {e}"
    if sens_acct:
        print(f"\nMEIC v2 accounts ({ACCOUNTS_YEAR}) provincial table built for "
              f"{len(sens_acct)} sectors: "
              + ", ".join(f"{s} {sum(v.values())/1e6:.3f}T" for s, v in sens_acct.items()))
    if acct_note:
        print(f"  notes: {acct_note}")

    np.savez_compressed(OUT / "grids.npz",
                        pid01=pid01, pid05=pid05, area05=area5.astype(np.float32),
                        china_frac25=china_frac.astype(np.float32),
                        provs=np.array(provs, dtype=np.int16))
    json.dump(dict(
        anchor_primary=dict(
            source=str(CINEI11), year=2020, units="t yr-1 (province total)",
            method="area-weighted province assignment of 0.25 cells via the 0.05 "
                   "province mask, cos(lat) area weights; boundary cells are SPLIT",
            decision="D-v4-1",
            totals=anchor),
        sensitivity_meic_grid=dict(
            source=str(MEIC01), units="t yr-1 (province total)",
            role="INTERNAL-CONSISTENCY variant: the grid the model is trained on, so "
                 "anchoring to it cannot disagree with what the model learned.",
            year="NOT DECLARED IN THE FILE (no year attribute; creattime 2022-09-19). "
                 # Source of the MEIC totals: MEIC v2 provincial accounts and MEIC gridded product, Tsinghua University, http://meicmodel.org.cn (Li et al., 2017, Natl. Sci. Rev., 4, 834-866; Zheng et al., 2018, Atmos. Chem. Phys., 18, 14095-14111).
                 "Its all-sector total (24.494 Tg) exceeds every MEIC v2 accounts year "
                 "(2015 max 23.549), so it is an older MEIC version, and a sibling file "
                 "NOx_annual_2017_0.1deg.nc sits in the same directory. Treated as ~2017. "
                 "Anchoring a 2020 product to it would MISLABEL THE YEAR, which is why it "
                 "is not primary.",
            totals=sens_meic),
        sensitivity_meic_accounts=dict(
            source=str(ACCOUNTS_XLSX), year=ACCOUNTS_YEAR,
            units="t yr-1 (province total)",
            role="OUTER sensitivity: a different inventory VERSION as well as a different "
                 "year. The accounts table exists only for 2021-2023, so it can never be "
                 "primary for a 2020 product.",
            subsector_map={k: v for k, v in ACCOUNTS_MAP.items()},
            notes=acct_note, totals=sens_acct),
        n_provinces=len(provs),
        n_split_cells=split,
    ), open(OUT / "anchors.json", "w"), indent=2)
    print(f"\nwrote {OUT / 'grids.npz'} and {OUT / 'anchors.json'}")


if __name__ == "__main__":
    main()
