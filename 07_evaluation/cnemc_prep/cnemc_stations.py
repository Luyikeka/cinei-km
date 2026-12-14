#!/usr/bin/env python
"""
CNEMC surface stations: build the QC'd hourly dataset (Part 0 of the W1 NO2 validation)
======================================================================================
Reads the CNEMC hourly wide tables (one china_sites_YYYYMMDD.csv per day,
header date,hour,type,<station codes>), keeps the hourly NO2, O3 and CO rows,
joins the station list, applies the QC in the registered order and writes one
NetCDF per period, station x UTC time, NO2 and O3 in ppb and CO in ppm.

    python -P voc/src/cnemc_stations.py --raw ${CINEI_WORK}/obs/cnemc/raw \
      --stations <list.xlsx> --provinces <city_province.csv> \
      --period 2021-01-01:2021-01-31 --period 2021-07-01:2021-07-31 \
      --window W1:2021-01-18T06:2021-01-20T12 \
      --out ${CINEI_WORK}/obs/cnemc/processed --json <report.json>

Run with -P, not -I: openpyxl lives in the user site, and -P alone keeps the
working directory and the script directory off sys.path.

Units and time, as stated on the raw files and in the task (no MEE notice is
on disk, so the reference state is a WORKING ASSUMPTION): gases are reported
at 25 C and 101.325 kPa since 2018-09, so ppb = ug m-3 * 24.465 / M and
ppm(CO) = mg m-3 * 24.465 / 28.01. Hours are Beijing time; the stored time is
the LABEL hour minus 8 h, with no assumption about whether the label closes
or opens the averaging hour (attribute hour_label_convention). The comparison
registers the +-1 h sensitivity instead.

QC, in this order, each step counted on what the previous ones left:
  1. negative values;
  2. NO2 > 500 ug m-3 or CO > 20 mg m-3 (O3 has no range test);
  3. runs of >= 6 identical consecutive values (a missing hour breaks a run),
     applied only to values above 5 reporting steps (NO2 and O3 > 5 ug m-3,
     CO > 0.5 mg m-3, raw units). Decision of 2026-10-27: the rule was never
     registered, and applied to every value it removed 17 and 38 percent of CO
     (January, July) because CO is on a 0.1 mg m-3 grid, preferentially at
     clean, steady stations, which biases what remains high. A value within
     five steps of zero repeats for resolution reasons, not because the
     instrument is stuck;
  4. per window, stations with < 75 % valid hours of that species. Step 4 is
     a mask (complete_<window>), not a deletion, because the files hold whole
     months and the windows are arguments.
Steps 1 to 3 set the value to NaN and record why in qc_<species>.
Never writes under raw/.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

# -P keeps the script directory off sys.path; put it back explicitly (it is
# the repo's own source, not the data tree)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from upscale_oem_to_grid import read_province                          # noqa: E402

SPECIES = ("NO2", "O3", "CO")
MOLAR = {"NO2": 46.0055, "O3": 48.00, "CO": 28.01}
VM25 = 24.465                       # L mol-1 at 25 C, 101.325 kPa
RANGE_MAX = {"NO2": 500.0, "CO": 20.0}   # ug m-3 and mg m-3, raw units
RUN_MIN = 6
# the run rule applies only above 5 reporting steps (steps: 1 ug m-3 for NO2 and
# O3, 0.1 mg m-3 for CO), raw units
RUN_ABOVE = {"NO2": 5.0, "O3": 5.0, "CO": 0.5}
COMPLETE_MIN = 0.75
# qc codes, per value
QC_OK, QC_MISSING, QC_NEG, QC_RANGE, QC_STUCK = 0, 1, 2, 3, 4
QC_MEANING = ("0 valid, 1 missing in raw, 2 negative, 3 above range, "
              "4 run of >= 6 identical above 5 reporting steps (NO2, O3 > 5 ug m-3; CO > 0.5 mg m-3)")
FILE_RE = re.compile(r"^china_sites_(\d{8})\.csv$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_files(raw, start, end):
    """Day files by NAME anywhere under raw (folder names are not assumed);
    AppleDouble '._' files are skipped. A date found twice must be identical."""
    days = pd.date_range(start, end, freq="D").strftime("%Y%m%d")
    want, found = set(days), {}
    # followlinks: the raw tree is read through processed/raw_ascii, which is symlinks
    for root, _, files in os.walk(raw, followlinks=True):
        for f in files:
            m = FILE_RE.match(f)
            if m and m.group(1) in want:
                found.setdefault(m.group(1), []).append(os.path.join(root, f))
    out = {}
    for d in days:
        paths = found.get(d, [])
        if not paths:
            raise SystemExit(f"FAIL: no file for {d} under {raw}")
        if len({sha256(p) for p in paths}) > 1:
            raise SystemExit(f"FAIL: {d} found {len(paths)} times with different content: {paths}")
        out[d] = paths[0]
    return out


def read_day(path):
    """Hourly NO2/O3/CO rows of one day as a long frame: code, local, species, value.
    A station code repeated in the header (1961A and 1966A in 2021) must carry
    identical columns; the first is kept, a difference is fatal."""
    with open(path) as f:
        header = f.readline().strip().split(",")
    df = pd.read_csv(path, header=None, skiprows=1, dtype=str)
    keep = []
    for i, h in enumerate(header):
        j = header.index(h)
        if j == i:
            keep.append(i)
        elif not df[i].fillna("").equals(df[j].fillna("")):
            raise SystemExit(f"FAIL: {path}: duplicate column {h} differs from its first copy")
    df = df[keep]
    df.columns = [header[i] for i in keep]
    df["hour"] = df["hour"].astype(int)
    df = df[df["type"].isin(SPECIES)]
    local = pd.to_datetime(df["date"], format="%Y%m%d") + pd.to_timedelta(df["hour"], unit="h")
    df = pd.concat([df.drop(columns=["date", "hour"]),
                    pd.Series(local.values, index=df.index, name="local")], axis=1)
    long = df.melt(id_vars=["local", "type"], var_name="code", value_name="value")
    return long.rename(columns={"type": "species"}).dropna(subset=["value"])


def read_stations(path):
    """The 2020-12-06 list is an xlsx with an unnamed seventh (type) column; the
    2021-01-01 list is a UTF-8 csv with the six named columns only."""
    if path.endswith(".csv"):
        st = pd.read_csv(path, dtype=str, encoding="utf-8")
    else:
        st = pd.read_excel(path, dtype=str)
    if list(st.columns[:6]) != ["监测点编码", "监测点名称", "城市", "经度", "纬度", "对照点"]:
        raise SystemExit(f"FAIL: unexpected station list columns {list(st.columns)}")
    st = st.iloc[:, :7]
    if st.shape[1] == 6:
        st["type"] = pd.NA
    st.columns = ["code", "name", "city", "lon", "lat", "control", "type"]
    st["lon"] = pd.to_numeric(st["lon"], errors="coerce")
    st["lat"] = pd.to_numeric(st["lat"], errors="coerce")
    st["stopped"] = st["name"].str.contains("停运", na=False)
    return st


def assign_provinces(stations, nc_path, csv_path):
    """Province per list code from the CINEI 0.1 deg province mask at the
    station coordinates; a station without coordinates or off the mask (coast,
    islands) takes the most common mask province of its city's other stations.
    Returns {code: province} and {code: 'mask' | 'city' | 'none'}."""
    st = stations.drop_duplicates("code").reset_index(drop=True)
    have = st["lon"].notna() & st["lat"].notna()
    pid = np.zeros(len(st), np.int64)
    ids, names = read_province(nc_path, csv_path, st.loc[have, "lon"].values,
                               st.loc[have, "lat"].values)
    pid[have.values] = ids
    prov = pd.Series([names.get(int(i), "") if i > 0 else "" for i in pid], index=st.index)
    source = pd.Series(np.where(prov != "", "mask", "none"), index=st.index)
    by_city = prov[prov != ""].groupby(st["city"][prov != ""]).agg(lambda s: s.mode().iloc[0])
    fill = (prov == "") & st["city"].isin(by_city.index)
    prov[fill] = st.loc[fill, "city"].map(by_city)
    source[fill] = "city"
    prov[prov == ""] = "UNKNOWN"
    return dict(zip(st["code"], prov)), dict(zip(st["code"], source))


def runs_mask(a):
    """True where a value sits in a run of >= RUN_MIN identical consecutive
    valid values along the last axis; NaN breaks a run."""
    out = np.zeros(a.shape, bool)
    for i in np.ndindex(a.shape[:-1]):
        x = a[i]
        start = 0
        for t in range(1, len(x) + 1):
            if t == len(x) or np.isnan(x[t]) or x[t] != x[start]:
                if not np.isnan(x[start]) and t - start >= RUN_MIN:
                    out[i + (slice(start, t),)] = True
                start = t
    return out


def build_period(files, start, end, stations, province):
    long = pd.concat([read_day(p) for p in files.values()], ignore_index=True)
    local = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    codes = sorted(str(c) for c in long["code"].unique())
    raw = np.full((len(SPECIES), len(codes), len(local)), np.nan)
    si = {s: i for i, s in enumerate(SPECIES)}
    ci = {c: i for i, c in enumerate(codes)}
    ti = pd.Series(np.arange(len(local)), index=local)
    raw[long["species"].map(si).values, long["code"].map(ci).values,
        ti.reindex(long["local"]).values] = long["value"].astype(float).values
    hours_present = int(pd.Index(long["local"].unique()).isin(local).sum())

    qc = np.where(np.isnan(raw), QC_MISSING, QC_OK).astype(np.int8)
    val = raw.copy()
    steps = {}
    prov = np.array([province.get(c, "UNKNOWN") for c in codes])

    def remove(name, mask):
        n = {sp: int(mask[k].sum()) for sp, k in si.items()}
        byprov = {sp: pd.Series(mask[k].sum(axis=1), index=prov).groupby(level=0).sum()
                  .loc[lambda s: s > 0].astype(int).to_dict() for sp, k in si.items()}
        steps[name] = {"values_removed": n, "by_province": byprov}
        return mask

    m = remove("1_negative", ~np.isnan(val) & (val < 0))
    qc[m] = QC_NEG; val[m] = np.nan
    m = np.zeros(val.shape, bool)
    for sp, lim in RANGE_MAX.items():
        m[si[sp]] = ~np.isnan(val[si[sp]]) & (val[si[sp]] > lim)
    m = remove("2_range", m)
    qc[m] = QC_RANGE; val[m] = np.nan
    above = np.zeros(val.shape, bool)
    for sp, lim in RUN_ABOVE.items():
        above[si[sp]] = ~np.isnan(val[si[sp]]) & (val[si[sp]] > lim)
    m = remove("3_runs_ge6_above_5_steps", runs_mask(val) & above)
    qc[m] = QC_STUCK; val[m] = np.nan

    utc = local - pd.Timedelta(hours=8)
    conv = np.array([VM25 / MOLAR[s] for s in SPECIES])[:, None, None]
    ppx = val * conv
    meta = stations.drop_duplicates("code").set_index("code").reindex(codes)
    ds = xr.Dataset(coords={"station": np.array(codes, dtype=str), "time": utc.values})
    for sp, k in si.items():
        unit = "ppm" if sp == "CO" else "ppb"
        raw_unit = "mg m-3" if sp == "CO" else "ug m-3"
        ds[sp.lower()] = (("station", "time"), ppx[k], {
            "units": unit, "long_name": f"{sp} after QC steps 1-3",
            "conversion": f"{raw_unit} * {VM25} / {MOLAR[sp]} (25 C, 101.325 kPa)"})
        ds[f"{sp.lower()}_raw"] = (("station", "time"), raw[k], {
            "units": raw_unit, "long_name": f"{sp} as reported, before QC"})
        ds[f"qc_{sp.lower()}"] = (("station", "time"), qc[k], {"flag_meaning": QC_MEANING})
    for col in ("name", "city", "control", "type"):
        # plain numpy strings: xarray cannot encode pandas' StringDtype
        ds[col] = ("station", meta[col].fillna("").to_numpy(dtype=str))
    ds["province"] = ("station", prov)
    ds["lon"] = ("station", meta["lon"].values.astype(float), {"units": "degrees_east"})
    ds["lat"] = ("station", meta["lat"].values.astype(float), {"units": "degrees_north"})
    ds["stopped"] = ("station", meta["stopped"].fillna(False).values.astype(np.int8),
                     {"long_name": "station name carries 停运 (decommissioned) in the list"})
    ds["in_list"] = ("station", meta["city"].notna().values.astype(np.int8))
    ds["time"].attrs.update({
        "long_name": "UTC time of the CNEMC hour label (Beijing label hour - 8 h)",
        "hour_label_convention": "unresolved: whether label h closes (h-1..h) or opens "
                                 "(h..h+1) the averaging hour is not documented on disk; "
                                 "the comparison registers a +-1 h sensitivity"})
    return ds, steps, hours_present


def window_completeness(ds, name, t0, t1):
    """QC step 4 for one window: fraction of valid hours per station and species."""
    sel = ds.sel(time=slice(np.datetime64(t0), np.datetime64(t1)))
    nt = sel.sizes["time"]
    out = {"window": [t0, t1], "hours": int(nt), "stations_kept": {}, "removed_by_province": {}}
    if nt == 0:
        return out
    for sp in SPECIES:
        frac = sel[sp.lower()].notnull().sum("time") / nt
        ok = frac >= COMPLETE_MIN
        ds[f"complete_{name}_{sp.lower()}"] = ("station", ok.values.astype(np.int8), {
            "long_name": f"QC step 4: >= {COMPLETE_MIN:.0%} valid {sp} hours in {name} "
                         f"{t0} to {t1} UTC ({nt} hours)"})
        has_any = sel[f"{sp.lower()}_raw"].notnull().any("time")
        lost = has_any & ~ok
        out["stations_kept"][sp] = int(ok.sum())
        out["removed_by_province"][sp] = (pd.Series(lost.values, index=ds["province"].values)
                                          .groupby(level=0).sum().loc[lambda s: s > 0]
                                          .astype(int).to_dict())
        out.setdefault("stations_with_any_data", {})[sp] = int(has_any.sum())
    return out


def records(df):
    """Rows as JSON-safe dicts: missing values as '', everything else as str
    (astype(str) keeps NaN on pandas' StringDtype)."""
    return [{k: "" if pd.isna(v) else str(v) for k, v in r.items()}
            for r in df.to_dict("records")]


def join_report(stations, data_codes):
    lst = set(stations["code"])
    data = set(data_codes)
    dup = stations[stations["code"].duplicated(keep=False)]
    bad = stations[stations["lon"].isna() | stations["lat"].isna()
                   | ~stations["lon"].between(73, 136) | ~stations["lat"].between(3, 54)]
    return {
        "list_rows": int(len(stations)), "list_codes": len(lst), "data_codes": len(data),
        "in_data_not_in_list": sorted(data - lst),
        "in_list_not_in_data": sorted(lst - data),
        "duplicate_codes": records(dup[["code", "name", "city", "lon", "lat"]]),
        "duplicates_identical": bool(len(dup) == 0 or
                                     (dup.drop_duplicates().shape[0] == dup["code"].nunique())),
        "impossible_or_missing_coords": records(bad[["code", "name", "city", "lon", "lat"]]),
        "control_flag": {str(k): int(v) for k, v in
                         stations["control"].fillna("").value_counts().items()},
        "type_column": {str(k): int(v) for k, v in
                        stations["type"].fillna("").value_counts().items()},
        "stopped_in_list": int(stations["stopped"].sum()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--stations", required=True)
    ap.add_argument("--province-nc", required=True,
                    help="CINEI province_id mask (static/province_mask/china_province_id_01deg.nc)")
    ap.add_argument("--province-csv", required=True,
                    help="its province_id,NAME_1 table")
    ap.add_argument("--period", action="append", required=True, help="YYYY-MM-DD:YYYY-MM-DD")
    ap.add_argument("--window", action="append", default=[],
                    help="NAME:YYYY-MM-DDTHH:YYYY-MM-DDTHH (UTC, inclusive) for QC step 4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)

    if os.path.abspath(a.out).startswith(os.path.abspath(a.raw)):
        raise SystemExit("FAIL: --out must not be under --raw")
    os.makedirs(a.out, exist_ok=True)
    stations = read_stations(a.stations)
    province, prov_source = assign_provinces(stations, a.province_nc, a.province_csv)
    windows = []
    for w in a.window:
        name, t0, t1 = w.split(":", 1)[0], *w.split(":", 1)[1].rsplit(":", 1)
        windows.append((name, t0, t1))

    report = {"script": "voc/src/cnemc_stations.py", "argv": sys.argv[1:], "periods": {}}
    sources, all_codes = {}, set()
    for p in a.period:
        start, end = p.split(":")
        files = find_files(a.raw, start, end)
        ds, steps, hours_present = build_period(files, start, end, stations, province)
        all_codes |= set(ds["station"].values)
        tag = start[:7] if start[:7] == end[:7] else f"{start}_{end}"
        rep = {"files": len(files), "stations": int(ds.sizes["station"]),
               "hours": int(ds.sizes["time"]), "hours_with_any_row": hours_present,
               "qc_steps": steps, "windows": {}}
        for name, t0, t1 in windows:
            rep["windows"][name] = window_completeness(ds, name, t0, t1)
        ds.attrs.update({
            "title": f"CNEMC hourly NO2, O3, CO, {start} to {end}, QC'd",
            "source": "CNEMC china_sites_YYYYMMDD.csv (raw, read-only), station list "
                      + os.path.basename(a.stations),
            "reference_state": "25 C, 101.325 kPa (working assumption; MEE notice not on disk)",
            "history": "voc/src/cnemc_stations.py " + " ".join(sys.argv[1:])})
        path = os.path.join(a.out, f"cnemc_{tag}.nc")
        ds.to_netcdf(path)
        rep["output"] = path
        report["periods"][tag] = rep
        sources.update({os.path.relpath(f, a.raw): f for f in files.values()})
        print(f"{tag}: {len(files)} files, {ds.sizes['station']} stations, "
              f"{ds.sizes['time']} hours -> {path}")

    report["join"] = join_report(stations, all_codes)
    report["province_source_in_data"] = (pd.Series([prov_source.get(c, "not in list")
                                                    for c in sorted(all_codes)])
                                         .value_counts().to_dict())
    report["province_by_city_fallback"] = sorted(c for c in all_codes
                                                 if prov_source.get(c) == "city")
    report["source_files"] = {rel: sha256(f) for rel, f in sorted(sources.items())}
    with open(a.json, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False, allow_nan=False, default=str)
    json.load(open(a.json))
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write("# CNEMC processed station data\n\nBuilt by `voc/src/cnemc_stations.py` "
                "(icon-sens repo). Not in git.\n\n"
                f"Command: `python -P voc/src/cnemc_stations.py {' '.join(sys.argv[1:])}`\n\n"
                "Units: NO2 and O3 in ppb, CO in ppm, converted at 25 C and 101.325 kPa "
                "(working assumption). Time is UTC, Beijing label hour - 8 h; the label "
                "convention is unresolved. QC flags in qc_<species>; step-4 masks in "
                "complete_<window>_<species>.\n\n"
                f"Station list: `{a.stations}` sha256 {sha256(a.stations)}\n\n"
                f"Province mask: `{a.province_nc}` sha256 {sha256(a.province_nc)}, table "
                f"`{a.province_csv}`; stations off the mask take their city's majority "
                "province\n\n"
                "## Source files (relative to raw/), sha256\n\n")
        for rel, h in report["source_files"].items():
            f.write(f"    {h}  {rel}\n")
    print(f"report -> {a.json}")


if __name__ == "__main__":
    main()
