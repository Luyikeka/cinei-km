#!/usr/bin/env python
"""Build China-correct OEM temporal profiles alongside the shipped European ones.

Two defects in the shipped profiles are corrected here, both established in
voc/notes/oem_temporal_profile_check.md.

**Phase.** OEM indexes hour-of-day by the model's UTC hour
(mo_art_oem_emission.f90:700, lookup at :491) and applies no time-zone
correction anywhere. **That is the documented contract, not a defect.** emiproc,
the tool that defines this input format, rolls the diurnal axis to UTC per
region before writing (`exports/icon.py`: `np.roll(sf, -tz_shift, axis=1)` under
`correct_tz_shift=True` by default) and states it in its own API docstring:
"Shifts for local time are applied to the countries individually." Our
generators never did that, which is the actual bug. emiproc shifts the diurnal
and hour-of-year profiles ONLY and leaves weekly and monthly unshifted, which is
what this script does too. China is UTC+8, so a local-time profile written
without the roll is applied eight hours early. The European shapes therefore land in the Beijing
night: traffic peaks at 01:00 and troughs at 11:00 Beijing. The fix is a roll of
the hour axis,

    P_new[k] = P_old[(k + 8) mod 24]

so the value read at UTC hour k is the one intended for Beijing hour k+8. A roll
is exactly mass-preserving: it permutes the 24 values, so the mean is unchanged
to the last bit. Only the FOUR UTC+8 country codes are rolled; every other
country keeps the shipped profile, because each would need its own offset and
this file is used only by China runs.

**Season.** The shipped month-of-year factors are European GNFR, so residential
peaks at 1.70 in January where MEIC's Chinese residential reaches 2.21, and
industry peaks at 1.10 where MEIC's falls to 0.92. MEIC's own monthly cycle is
used instead, taken as a normalised SHAPE from the 0.1 degree gridded files and
summed over the domain. The magnitude is untouched: it stays anchored to the
2021 provincial accounts, exactly as the VOC line takes only spatial shape from
the same file (voc/notes/p2_evaluation_protocol.md section 1).

**The Chinese New Year correction.** The gridded monthly files are **2017**,
proven rather than assumed: the annual sums of NOx_0.1x0.1.nc are bit-identical,
sector by sector, to the explicitly labelled NOx_annual_2017_0.1deg.nc in the
same directory. Chinese New Year 2017 fell on **28 January**, so January 2017
contains the holiday shutdown, while the run period 2021-01-18 to 2021-01-21 is
an ordinary working week (CNY 2021 was 12 February). For the sectors that shut
down, the 2017 January factor is therefore a holiday artefact and must not be
carried into a 2021 January run. Those sectors take **December**, the nearest
clean winter working month, and the twelve values are then renormalised to mean
1 so annual mass is still preserved. Sectors whose seasonality is weather-driven
rather than activity-driven keep their own January value.

Nothing in the shipped `GNFR_*_CINEI` variables is modified. They are left
bit-identical so that the August NOx runs E1 to E4, which used them, stay
reproducible. The new `GNFR_*_CO` and `GNFR_*_VOC` sets are added beside them
and are selected per tracer through `oem_tp` in the XML. OEM resolves profile
variables by name (`nf90_inq_varid` on the `oem_tp` list), so per-species
profiles need no model change.

Read-only on every input. Writes three files into --out-dir.
"""
from __future__ import annotations
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import netCDF4 as nc
import numpy as np

GNFR = "ABCDEFGHIJKL"
MEIC_DIR = Path(CINEI_EMISSION_DATA + "/meic/MEIC0.1")
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# GNFR letter -> the MEIC gridded sector whose monthly cycle it takes.
# D, H, I, J, K have no MEIC counterpart and are zero-filled in the emission
# file, so they keep the European profile; the choice cannot affect any run.
SECTOR_OF = {"A": "POWER", "B": "INDUSTRY", "C": "RESIDENTIAL",
             "E": "SOLVENT", "F": "TRANSPORTATION", "G": "SHIPPING",
             "L": "BIOMASS"}

# Country codes on UTC+8 whose hour axis is rolled. Taiwan, Hong Kong and Macau
# are included because they share the offset, not because they carry much mass.
UTC8 = (156, 158, 344, 446)
ROLL_HOURS = 8

# Sectors whose 2017 January factor is contaminated by the Chinese New Year
# shutdown and which therefore take December instead. A and B are the ruling;
# E is the same reasoning applied to the same kind of activity, and is flagged
# rather than assumed, see the report.
# Profile variable suffix -> the MEIC gridded file and variable prefix. The
# suffix is what an XML oem_tp name ends in; the prefix is how MEIC spells the
# species on disk, and NOx is spelled with a lower-case x there.
SPECIES = {"CO": "CO", "VOC": "VOC", "NOX": "NOx"}

CNY_SECTORS = ("A", "B", "E")

# District heating gets its own OEM category, outside the GNFR A-L alphabet,
# because the letter is only a name: OEM resolves oem_cat/oem_vp/oem_tp by
# nf90_inq_varid and ncat_max is 400 (mo_art_oem_init.f90:113). Using a free
# standard letter would mislabel the sector; "DH" cannot be mistaken for one.
#
# Only NOx and CO carry it. The three VOC tracers keep twelve categories,
# because the NMVOC product has not been split: 供热 is still inside its
# industry field. That is a stated inconsistency, not an oversight, and it is
# bounded by heating's small share of NMVOC.
#
# The diurnal and weekly shapes are industry's, corrected set, because MEIC
# publishes monthly fields only and supplies no diurnal information for any
# sector, heating included. Only the MONTH-OF-YEAR shape is heating's own.
DH = "DH"
DH_SPECIES = ("NOX", "CO")
DH_SHAPE_FROM = "B"
CNY_SUBSTITUTE_MONTH = 11          # zero-based: December
CNY_DATES = {2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16",
             2019: "2019-02-05", 2020: "2020-01-25", 2021: "2021-02-12"}


def meic_monthly(species, sector):
    """Normalised monthly shape of one MEIC sector, mean exactly 1, or None.

    `species` is the MEIC spelling on disk (CO, VOC, NOx), not the profile
    variable suffix.

    Returns None when the sector is identically zero in the 2017 file, which is
    the case for CO solvents: there is then no shape to take and the caller
    falls back to the European profile, which cannot matter because the
    corresponding emission field is zero too.
    """
    f = MEIC_DIR / f"{species}_0.1x0.1.nc"
    d = nc.Dataset(f)
    v = f"{species}_{sector}"
    if v not in d.variables:
        d.close()
        return None, f"{v} absent from {f.name}"
    a = np.nan_to_num(np.asarray(d.variables[v][:], dtype=np.float64))
    t = a.sum(axis=(1, 2))
    d.close()
    del a
    if t.sum() <= 0:
        return None, f"{v} is identically zero in {f.name}"
    return t / (t.sum() / 12.0), f"{v} of {f.name}"


def apply_cny(shape, letter, species, log):
    """Replace a holiday-contaminated January, then renormalise to mean 1.

    Substituting December for January breaks the mean-1 invariant by
    (Dec - Jan)/12, so the twelve values are rescaled afterwards. That keeps the
    annual total equal to the anchored accounts and spreads the correction over
    the year rather than hiding it in one month.
    """
    if letter not in CNY_SECTORS:
        return shape, None
    before = float(shape[0])
    out = shape.copy()
    out[0] = out[CNY_SUBSTITUTE_MONTH]
    scale = 1.0 / out.mean()
    out = out * scale
    note = (f"January {before:.4f} replaced by December {float(shape[CNY_SUBSTITUTE_MONTH]):.4f} "
            f"(CNY 2017 fell on {CNY_DATES[2017]}, inside January; the run period is "
            f"an ordinary week, CNY 2021 was {CNY_DATES[2021]}), then all twelve "
            f"renormalised by {scale:.6f} to restore mean 1; January becomes {float(out[0]):.4f}")
    log.append(f"  {letter} {species}: {note}")
    return out, note


def build(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.in_dir)
    with open(args.heating_json) as fh:
        hp = json.load(fh)
    if not hp.get("pass"):
        raise SystemExit(f"{args.heating_json} did not pass; refusing to write a DH profile")
    heating = hp["species"]
    heating_meta = {"year": hp["year"]}
    heating_provinces = [k for k, v in hp["provinces"].items() if v["heating_province"]]
    missing = [sp for sp in DH_SPECIES if sp not in heating]
    if missing:
        raise SystemExit(f"{args.heating_json} has no month_factor for {missing}")
    report = {"generator": "voc/src/make_oem_profiles_china.py",
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "roll_hours": ROLL_HOURS, "rolled_country_codes": list(UTC8),
              "meic_year": 2017,
              "meic_year_evidence": ("annual sums of NOx_0.1x0.1.nc are bit-identical, sector by "
                                     "sector, to NOx_annual_2017_0.1deg.nc in the same directory"),
              "cny_2017": CNY_DATES[2017], "cny_2021": CNY_DATES[2021],
              "cny_corrected_sectors": list(CNY_SECTORS),
              "species": {}, "files": {}}

    for kind, dim, nrec in (("hourofday", "hour", 24),
                            ("dayofweek", "day", 7),
                            ("monthofyear", "month", 12)):
        si = nc.Dataset(src / f"{kind}.nc")
        countries = np.asarray(si.variables["country"][:])
        rec = np.asarray(si.variables[dim][:])
        base = {g: np.asarray(si.variables[f"GNFR_{g}_CINEI"][:], dtype=np.float64)
                for g in GNFR}                                    # (nrec, ncountry)
        si_attrs = {a: getattr(si, a) for a in si.ncattrs()}
        si.close()
        assert base["A"].shape == (nrec, countries.size), f"{kind}: unexpected shape"
        is8 = np.isin(countries, UTC8)

        do = nc.Dataset(out / f"{kind}.nc", "w", format="NETCDF4_CLASSIC")
        do.createDimension("country", countries.size)
        do.createDimension(dim, nrec)
        vc = do.createVariable("country", "i4", ("country",)); vc[:] = countries
        vr = do.createVariable(dim, "i4", (dim,)); vr[:] = rec

        logs = []
        for g in GNFR:
            # 1. the shipped European set, carried through bit-identical
            v = do.createVariable(f"GNFR_{g}_CINEI", "f8", (dim, "country"))
            v[:] = base[g]
            v.setncattr("caveat", "European GNFR profile (Jahn et al. 2020) on a UTC clock, "
                                  "identical for all countries. For a China domain the diurnal "
                                  "phase is 8 h early and the month-of-year shape is European. "
                                  "Retained unmodified only so earlier runs stay reproducible. "
                                  "Do not use for new China runs; use GNFR_*_CO or GNFR_*_VOC.")
            # 2. the corrected per-species sets
            for sp in SPECIES:
                a = base[g].copy()
                prov = "European GNFR, unchanged"
                if kind == "hourofday":
                    rolled = np.roll(base[g], -ROLL_HOURS, axis=0)
                    a[:, is8] = rolled[:, is8]
                    prov = (f"European GNFR diurnal SHAPE, phase rolled by {ROLL_HOURS} h for "
                            f"country codes {list(UTC8)} so the UTC index carries the Beijing "
                            f"local value; all other countries unchanged. MEIC provides no "
                            f"diurnal information, so the shape is European and only the phase "
                            f"is corrected.")
                elif kind == "monthofyear" and g in SECTOR_OF:
                    shape, where = meic_monthly(SPECIES[sp], SECTOR_OF[g])
                    if shape is None:
                        prov = f"European GNFR retained: {where}"
                        logs.append(f"  {g} {sp}: fell back to European, {where}")
                    else:
                        shape, cny = apply_cny(shape, g, sp, logs)
                        a[:, is8] = shape[:, None]
                        prov = (f"MEIC 2017 monthly shape from {where}, normalised to mean 1, "
                                f"applied to country codes {list(UTC8)}; other countries keep "
                                f"the European profile.")
                        if cny:
                            prov += " Chinese New Year correction: " + cny
                        report["species"].setdefault(sp, {})[g] = {
                            "meic_sector": SECTOR_OF[g],
                            "factors": [round(float(x), 6) for x in shape],
                            "january": round(float(shape[0]), 6),
                            "european_january": round(float(base[g][0, 0]), 6),
                            "cny_corrected": bool(cny)}
                vv = do.createVariable(f"GNFR_{g}_{sp}", "f8", (dim, "country"))
                vv[:] = a
                vv.setncattr("provenance", prov)

        # ---- district heating, GNFR_DH_<species> ---------------------------
        for sp in DH_SPECIES:
            a = base[DH_SHAPE_FROM].copy()
            if kind == "hourofday":
                rolled = np.roll(base[DH_SHAPE_FROM], -ROLL_HOURS, axis=0)
                a[:, is8] = rolled[:, is8]
                prov = (f"GNFR {DH_SHAPE_FROM} diurnal shape, phase rolled by {ROLL_HOURS} h "
                        f"for the UTC+8 codes. MEIC supplies no diurnal information for any "
                        f"sector, so heating borrows industry's shape; only the phase is "
                        f"corrected.")
            elif kind == "dayofweek":
                prov = (f"GNFR {DH_SHAPE_FROM} weekly shape, unchanged. MEIC supplies no "
                        f"weekly information; heating is in any case not a weekday activity.")
            else:
                shape = np.asarray(heating[sp]["month_factor"], dtype=np.float64)
                a[:, is8] = shape[:, None]
                prov = (f"HEATING DEGREE DAYS within the derived heating season, from "
                        f"{args.heating_json}: ERA5 daily 2 m temperature for "
                        f"{heating_meta['year']}, season by the GB 50736 / JGJ 26 sustained-"
                        f"below-5-C rule on a centred 5-day running mean, HDD base 18 C, "
                        f"aggregated over the {len(heating_provinces)} provinces with a season "
                        f"and mass-weighted by their 供热 accounts. January "
                        f"{float(shape[0]):.4f} against GNFR {DH_SHAPE_FROM}'s "
                        f"{float(base[DH_SHAPE_FROM][0, 0]):.4f} European and the MEIC-derived "
                        f"industry value; zero June to August. DERIVED, NOT VALIDATED AGAINST "
                        f"OBSERVATION. Other countries keep the European industry profile.")
                report["species"].setdefault(sp, {})[DH] = {
                    "meic_sector": "供热, from the provincial accounts, not the gridded file",
                    "factors": [round(float(x), 6) for x in shape],
                    "january": round(float(shape[0]), 6),
                    "european_january": round(float(base[DH_SHAPE_FROM][0, 0]), 6),
                    "cny_corrected": False}
            vv = do.createVariable(f"GNFR_{DH}_{sp}", "f8", (dim, "country"))
            vv[:] = a
            vv.setncattr("provenance", prov)
            vv.setncattr("label", "derived, not validated against observation")

        for k, val in si_attrs.items():
            do.setncattr(f"original_{k}" if k in ("source", "note") else k, val)
        do.setncattr("title", f"OEM {kind} scaling: shipped European set plus China-corrected "
                              f"per-species sets")
        do.setncattr("layout", f"OEM order: VAR({dim}, country)")
        do.setncattr("generator", "icon-sens/voc/src/make_oem_profiles_china.py")
        do.setncattr("created", report["created"])
        do.setncattr("variable_sets", "GNFR_<X>_CINEI = shipped European, unmodified, for "
                                      "reproducibility of earlier runs. GNFR_<X>_CO and "
                                      "GNFR_<X>_VOC = corrected, select per tracer via oem_tp.")
        do.setncattr("correction_phase", f"hour axis rolled by {ROLL_HOURS} h for country codes "
                                         f"{list(UTC8)} (UTC+8); a roll permutes the 24 values so "
                                         f"the mean is preserved exactly")
        do.setncattr("correction_season", "month-of-year from the MEIC 2017 0.1 deg gridded files, "
                                          "normalised to mean 1; shape only, magnitude stays "
                                          "anchored to the 2021 provincial accounts")
        do.setncattr("meic_year_evidence", report["meic_year_evidence"])
        do.close()
        report["files"][kind] = str(out / f"{kind}.nc")
        print(f"[{kind}] wrote {out / f'{kind}.nc'}")
        for l in logs:
            print(l)

    # The Layer 2 gate and the run script both want a COMPLETE profile set in one
    # directory, so the vertical profile is carried across unchanged. It is
    # neither species- nor time-zone-dependent: it distributes a sector's
    # emission over height, and nothing established here touches that. Copied
    # rather than symlinked so the directory is self-contained, and copied here
    # rather than by hand so the set is reproducible from one command.
    import shutil
    vsrc, vdst = src / "vertical_profiles.nc", out / "vertical_profiles.nc"
    shutil.copyfile(vsrc, vdst)
    with nc.Dataset(vdst, "a") as dv:
        # District heating needs a vertical profile under the name its oem_vp
        # list asks for. It takes industry's: both are stack sources with the
        # same kind of plume rise, and nothing in the inputs distinguishes a
        # heating boiler stack from an industrial one.
        srcname, dhname = f"GNFR_{DH_SHAPE_FROM}_CINEI", f"GNFR_{DH}_CINEI"
        if dhname not in dv.variables:
            sv = dv.variables[srcname]
            kw = {"fill_value": sv.getncattr("_FillValue")} if "_FillValue" in sv.ncattrs() else {}
            nv = dv.createVariable(dhname, sv.dtype, sv.dimensions, **kw)
            nv[:] = sv[:]
            for a in sv.ncattrs():
                if a == "_FillValue":      # set at creation; setncattr rejects it afterwards
                    continue
                nv.setncattr(a, sv.getncattr(a))
            nv.setncattr("provenance", f"copy of {srcname}: district heating is a stack source "
                                       f"like industry, and nothing in the inputs distinguishes "
                                       f"a heating boiler stack from an industrial one")
        dv.setncattr("carried_from", str(vsrc))
        dv.setncattr("note", "unchanged from the shipped set except for the added "
                             f"{dhname}: the vertical profile is neither species- nor "
                             "time-zone-dependent, so neither correction applies. "
                             "Present here so this directory is a complete OEM profile set.")
    report["files"]["vertical_profiles"] = str(vdst)
    print(f"[vertical_profiles] copied unchanged -> {vdst}")

    jp = Path(args.json)
    jp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(jp, "w"), indent=1)
    print(f"\nwrote {jp}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in-dir", default="inputs/oem")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--heating-json", default="voc/gates/heating_profile.json",
                    help="the HDD district-heating profile written by heating_profile.py; "
                         "its month_factor becomes GNFR_DH_<species>")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
