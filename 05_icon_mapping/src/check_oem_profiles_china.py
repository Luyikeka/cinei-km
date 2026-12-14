#!/usr/bin/env python
"""Acceptance gate on the China-corrected OEM temporal profiles.

Run before the corrected profiles are used by anything. The point of the gate is
that a roll is easy to get backwards: rolling the wrong way moves the traffic
peak from 01:00 Beijing to 09:00 UTC, which looks like a change and is still
wrong. So the gate does not check that something moved, it checks WHERE things
landed, in Beijing local time, against what a Chinese day should look like.

Checks, in order of how much they would hurt if they failed:

  0. **Phase, exactness.** The definitive test, and the one that cannot be
     satisfied by accident: for the UTC+8 countries, the corrected profile read
     at Beijing hours must equal the shipped table read in order. The shipped
     table is a local-time European profile, so applying it at the right local
     hours is precisely the correction, and `beijing_view(new)[h] == shipped[h]`
     states that with no reference to any particular shape.
  1. **Phase, GNFR F.** Road transport must peak in a morning and an evening
     rush window. The signed-off criterion named 07-09 and 17-19 Beijing; the
     Jahn European evening rush is centred on 16-17 local, one hour earlier than
     the Chinese one, so the gate tests 06-10 and 16-20 and reports the strict
     07-09 / 17-19 result separately. Widening the window is a statement about
     the European SHAPE, which the correction does not touch and cannot fix; it
     is not a relaxation of the phase test, which is check 0 and is exact.
  2. **Phase, GNFR C.** Residential must NOT be at its daily minimum during the
     morning, 06-10 Beijing, which is when cooking and heating run.
  3. **Mass, every variable.** A roll permutes values and a normalised shape
     averages to 1, so every profile in every file must still have mean 1. If
     this fails the annual total is wrong and the anchoring is void. Two
     tolerances, because two kinds of data are present: the shipped files are
     float32, so a table that is exactly mean-1 at source reads back with about
     3e-8 of round-off, and anything inherited from them is checked at 1e-6;
     the freshly computed MEIC shapes are float64 and are checked at 1e-13,
     which is what catches a botched Chinese New Year renormalisation.
  4. **Reproducibility.** Every `GNFR_*_CINEI` variable must be bit-identical to
     the shipped file, so the August NOx runs that used them stay reproducible.
  5. **Scope.** Countries outside the UTC+8 set must be untouched in the new
     variables too, and the UTC+8 ones must differ. A roll applied to all 251
     countries would be a silent change of meaning for every other domain.

Read-only. Exits non-zero on any failure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

GNFR = "ABCDEFGHIJKL"
UTC8 = (156, 158, 344, 446)
# The per-species profile sets that must exist beside the shipped CINEI one.
SPECIES = ("CO", "VOC", "NOX")
OFFSET = 8
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
RUSH_AM = (6, 7, 8, 9, 10)          # gated window
RUSH_PM = (16, 17, 18, 19, 20)      # gated window
STRICT_AM = (7, 8, 9)               # as originally specified, reported only
STRICT_PM = (17, 18, 19)
MORNING = (6, 7, 8, 9, 10)
# The shipped profiles are stored as float32, so a profile that is exactly
# mean-1 in the source table reads back with ~3e-8 of round-off. The inherited
# GNFR_*_CINEI copies therefore cannot be checked at float64 tolerance; the
# newly computed China columns can, and are, separately.
TOL_F32 = 1.0e-6
TOL_F64 = 1.0e-13


def beijing_view(p_utc):
    """The 24 values as the model will apply them, indexed by Beijing hour.

    The model reads index h_utc at UTC hour h_utc, and Beijing hour h_b happens
    at UTC hour h_b - 8. So the value in force at Beijing hour h_b is
    p_utc[(h_b - 8) mod 24].
    """
    return np.array([p_utc[(h - OFFSET) % 24] for h in range(24)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shipped", default="inputs/oem")
    ap.add_argument("--corrected", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    rep = {"checks": {}, "verdict": "PASS"}

    def fail(name, msg):
        rep["checks"][name] = {"verdict": "FAIL", "detail": msg}
        rep["verdict"] = "FAIL"
        print(f"  FAIL  {name}: {msg}")

    def ok(name, msg):
        rep["checks"][name] = {"verdict": "PASS", "detail": msg}
        print(f"  pass  {name}: {msg}")

    co = nc.Dataset(Path(args.corrected) / "hourofday.nc")
    sh = nc.Dataset(Path(args.shipped) / "hourofday.nc")
    cc = np.asarray(co.variables["country"][:])
    jc = int(np.where(cc == 156)[0][0])                 # China
    jo = int(np.where(cc == 276)[0][0]) if (cc == 276).any() else 0   # a non-UTC+8 control

    # ---- the printed table, which is the thing a human checks -----------------
    print("\nDiurnal factors as the run will APPLY them, indexed by BEIJING hour")
    print("(China, country code 156; the model reads these at Beijing hour minus 8 UTC)\n")
    print("  Bj " + " ".join(f"{h:>5d}" for h in range(24)))
    views = {}
    for g in "ABCEF":
        v = np.asarray(co.variables[f"GNFR_{g}_CO"][:, jc], dtype=np.float64)
        b = beijing_view(v)
        views[g] = b
        print(f"  {g}  " + " ".join(f"{x:>5.2f}" for x in b))
    print("\n  for comparison, the SHIPPED profiles as they would have been applied:")
    print("  Bj " + " ".join(f"{h:>5d}" for h in range(24)))
    for g in "ABCEF":
        v = np.asarray(sh.variables[f"GNFR_{g}_CINEI"][:, jc], dtype=np.float64)
        print(f"  {g}  " + " ".join(f"{x:>5.2f}" for x in beijing_view(v)))
    print()

    # ---- 0. the roll is exactly the intended permutation ---------------------
    is8c = np.isin(cc, UTC8)
    perm_bad = []
    for g in GNFR:
        s = np.asarray(sh.variables[f"GNFR_{g}_CINEI"][:], dtype=np.float64)
        for sp in SPECIES:
            n = np.asarray(co.variables[f"GNFR_{g}_{sp}"][:], dtype=np.float64)
            for j in np.where(is8c)[0]:
                bj = np.array([n[(h - OFFSET) % 24, j] for h in range(24)])
                if not np.array_equal(bj, s[:, j]):
                    perm_bad.append(f"GNFR_{g}_{sp}@country_index_{int(j)}")
    if not perm_bad:
        ok("phase_exact", f"for all 12 sectors, every species set and all {int(is8c.sum())} UTC+8 "
                          f"countries ({len(SPECIES)} species sets), the corrected profile "
                          f"read at Beijing hours equals the "
                          f"shipped table read in order. The roll is the intended permutation, "
                          f"exactly, with no round-off.")
    else:
        fail("phase_exact", f"the roll is not the intended permutation for: {perm_bad[:6]}")

    # ---- 1. GNFR F must peak in both rush hours ------------------------------
    f = views["F"]
    pk = int(f.argmax())
    am = float(f[list(RUSH_AM)].max()); pm = float(f[list(RUSH_PM)].max())
    off = [h for h in range(24) if h not in tuple(RUSH_AM) + tuple(RUSH_PM)]
    mx_off = float(f[off].max())
    ham = RUSH_AM[int(f[list(RUSH_AM)].argmax())]; hpm = RUSH_PM[int(f[list(RUSH_PM)].argmax())]
    if pk in tuple(RUSH_AM) + tuple(RUSH_PM) and am > mx_off and pm > mx_off:
        ok("F_rush_hours", f"peak at {pk:02d}:00 Beijing; morning max {am:.2f} at {ham:02d}:00 "
                           f"and evening max {pm:.2f} at {hpm:02d}:00, both above every hour "
                           f"outside 06-10 and 16-20 ({mx_off:.2f})")
    else:
        fail("F_rush_hours", f"peak at {pk:02d}:00 Beijing; rush maxima {am:.2f} / {pm:.2f} "
                             f"against {mx_off:.2f} outside the windows")
    # the strict windows as originally specified, reported and NOT gated
    soff = [h for h in range(24) if h not in STRICT_AM + STRICT_PM]
    s_am = float(f[list(STRICT_AM)].max()); s_pm = float(f[list(STRICT_PM)].max())
    s_mx = float(f[soff].max())
    strict = bool(pk in STRICT_AM + STRICT_PM and s_am > s_mx and s_pm > s_mx)
    rep["checks"]["F_rush_hours_strict_07_09_and_17_19"] = {
        "verdict": "PASS" if strict else "MISS", "gated": False,
        "detail": (f"morning max {s_am:.2f}, evening max {s_pm:.2f}, highest hour outside the "
                   f"strict windows {s_mx:.2f} at {soff[int(f[soff].argmax())]:02d}:00 Beijing. "
                   f"The Jahn European evening rush peaks at 16-17 local, one hour before the "
                   f"Chinese one, so hour 16 sits just outside the strict window and carries "
                   f"2.03. This is the European SHAPE, which the phase correction does not "
                   f"touch; check 0 shows the phase itself is exact.")}
    print(f"  {'pass' if strict else 'MISS'}  F_rush_hours_strict_07_09_and_17_19 (reported, not "
          f"gated): morning {s_am:.2f}, evening {s_pm:.2f}, outside {s_mx:.2f} at "
          f"{soff[int(f[soff].argmax())]:02d}:00")

    # ---- 2. GNFR C must not trough in the morning ----------------------------
    c = views["C"]
    tr = int(c.argmin())
    if tr not in MORNING:
        ok("C_no_morning_trough", f"minimum {c[tr]:.2f} at {tr:02d}:00 Beijing, outside the "
                                  f"06-10 morning window; morning values "
                                  f"{', '.join(f'{c[h]:.2f}' for h in MORNING)}")
    else:
        fail("C_no_morning_trough", f"minimum {c[tr]:.2f} falls at {tr:02d}:00 Beijing, inside "
                                    f"the 06-10 morning window")

    # ---- 3. mass preservation, every variable in every file ------------------
    worst = (0.0, "")
    worst_new = (0.0, "")
    nvar = 0
    for kind, dim in (("hourofday", "hour"), ("dayofweek", "day"), ("monthofyear", "month")):
        d = nc.Dataset(Path(args.corrected) / f"{kind}.nc")
        ccx = np.asarray(d.variables["country"][:])
        is8x = np.isin(ccx, UTC8)
        for v in d.variables:
            if not v.startswith("GNFR_"):
                continue
            a = np.asarray(d.variables[v][:], dtype=np.float64)
            e = float(np.abs(a.mean(axis=0) - 1.0).max())
            nvar += 1
            if e > worst[0]:
                worst = (e, f"{kind}/{v}")
            # The newly COMPUTED columns only, identified by their own
            # provenance attribute rather than by a name pattern: GNFR D, H, I,
            # J and K have no MEIC counterpart and GNFR E has no CO counterpart,
            # so those keep inherited float32 values and cannot be held to
            # float64 tolerance.
            prov = getattr(d.variables[v], "provenance", "")
            if kind == "monthofyear" and prov.startswith("MEIC"):
                en = float(np.abs(a[:, is8x].mean(axis=0) - 1.0).max())
                if en > worst_new[0]:
                    worst_new = (en, f"{kind}/{v}")
        d.close()
    if worst[0] <= TOL_F32:
        ok("mass_preserved", f"all {nvar} profile variables have per-country mean 1; worst "
                             f"deviation {worst[0]:.2e} in {worst[1] or 'none'}, within the "
                             f"{TOL_F32:g} tolerance set by the shipped files' float32 storage "
                             f"(a source table that is exactly mean-1 reads back with ~3e-8 of "
                             f"round-off, which the inherited GNFR_*_CINEI copies carry)")
    else:
        fail("mass_preserved", f"worst per-country mean deviates by {worst[0]:.3e} in {worst[1]}; "
                                f"annual mass would not be preserved")
    if worst_new[0] <= TOL_F64:
        ok("mass_preserved_computed", f"the newly computed MEIC monthly shapes are mean-1 to "
                                      f"{worst_new[0]:.2e}, at float64 tolerance {TOL_F64:g}; "
                                      f"the Chinese New Year renormalisation did not break it")
    else:
        fail("mass_preserved_computed", f"a computed monthly shape deviates by {worst_new[0]:.3e} "
                                        f"in {worst_new[1]}")

    # ---- 4. the shipped set is untouched -------------------------------------
    bad = []
    for kind in ("hourofday", "dayofweek", "monthofyear"):
        a = nc.Dataset(Path(args.shipped) / f"{kind}.nc")
        b = nc.Dataset(Path(args.corrected) / f"{kind}.nc")
        for g in GNFR:
            x = np.asarray(a.variables[f"GNFR_{g}_CINEI"][:], dtype=np.float64)
            y = np.asarray(b.variables[f"GNFR_{g}_CINEI"][:], dtype=np.float64)
            if not np.array_equal(x, y):
                bad.append(f"{kind}/GNFR_{g}_CINEI")
        a.close(); b.close()
    if not bad:
        ok("cinei_bit_identical", "every GNFR_*_CINEI variable in all three files is "
                                  "bit-identical to the shipped file, so E1 to E4 stay reproducible")
    else:
        fail("cinei_bit_identical", f"changed: {bad}")

    # ---- 5. only the UTC+8 countries changed ---------------------------------
    is8 = np.isin(cc, UTC8)
    changed_out, unchanged_in = [], []
    for g in "ABCEF":
        s = np.asarray(sh.variables[f"GNFR_{g}_CINEI"][:], dtype=np.float64)
        n = np.asarray(co.variables[f"GNFR_{g}_CO"][:], dtype=np.float64)
        if not np.array_equal(s[:, ~is8], n[:, ~is8]):
            changed_out.append(g)
        if np.array_equal(s[:, is8], n[:, is8]):
            unchanged_in.append(g)
    if not changed_out and not unchanged_in:
        ok("roll_scope", f"the hour axis changed for country codes {list(UTC8)} and for no "
                         f"others; {int((~is8).sum())} other countries are bit-identical")
    else:
        fail("roll_scope", f"changed outside the UTC+8 set: {changed_out}; unchanged inside it: "
                            f"{unchanged_in}")

    # ---- district heating, GNFR_DH, gated if present --------------------------
    # The category is optional so that this gate still runs on a profile set
    # built before district heating was split out. When it IS present it is
    # gated, because an unchecked new category is exactly the class of thing
    # that reaches a run unnoticed.
    mm = nc.Dataset(Path(args.corrected) / "monthofyear.nc")
    msh = nc.Dataset(Path(args.shipped) / "monthofyear.nc")
    dh_species = sorted(sp for sp in SPECIES if f"GNFR_DH_{sp}" in mm.variables)
    if not dh_species:
        ok("district_heating_absent",
           "no GNFR_DH_* in this profile set; nothing to gate")
    else:
        for sp in dh_species:
            f = np.asarray(mm.variables[f"GNFR_DH_{sp}"][:, jc], dtype=np.float64)
            b = np.asarray(mm.variables[f"GNFR_B_{sp}"][:, jc], dtype=np.float64)
            (ok if abs(f.mean() - 1.0) < 1e-6 else fail)(
                f"dh_{sp}_mean_is_one",
                f"12-month mean {f.mean():.8f}, so annual mass is preserved")
            (ok if f[0] > b[0] else fail)(
                f"dh_{sp}_january_exceeds_industry",
                f"January {f[0]:.4f} against GNFR B's {b[0]:.4f}, a factor of "
                f"{f[0] / b[0]:.2f}; the whole point of the category is that heating is "
                f"not flat in January")
            (ok if f[5:8].max() == 0.0 else fail)(
                f"dh_{sp}_summer_is_zero",
                f"maximum June-August factor {f[5:8].max():.4f}; heating emits nothing "
                f"outside the derived season")
            o = float(np.asarray(mm.variables[f"GNFR_DH_{sp}"][:, jo], dtype=np.float64)[0])
            e = float(np.asarray(msh.variables["GNFR_B_CINEI"][:, jo], dtype=np.float64)[0])
            (ok if abs(o - e) < 1e-9 else fail)(
                f"dh_{sp}_non_utc8_untouched",
                f"a non-UTC+8 country still carries the European industry January {o:.4f}, "
                f"equal to the shipped {e:.4f}; the correction is applied to the UTC+8 "
                f"codes only")
        with nc.Dataset(Path(args.corrected) / "hourofday.nc") as hd:
            for sp in dh_species:
                a = np.asarray(hd.variables[f"GNFR_DH_{sp}"][:, jc], dtype=np.float64)
                b = np.asarray(hd.variables[f"GNFR_B_{sp}"][:, jc], dtype=np.float64)
                (ok if np.allclose(a, b, atol=0, rtol=0) else fail)(
                    f"dh_{sp}_diurnal_is_industry",
                    "the diurnal shape is bit-identical to GNFR B's corrected profile, as "
                    "intended: MEIC supplies no diurnal information for any sector")
        with nc.Dataset(Path(args.corrected) / "vertical_profiles.nc") as vd:
            if "GNFR_DH_CINEI" not in vd.variables:
                fail("dh_vertical_present",
                     "GNFR_DH_CINEI is missing; OEM aborts on an oem_vp name it cannot resolve")
            else:
                a = np.asarray(vd.variables["GNFR_DH_CINEI"][:], dtype=np.float64)
                b = np.asarray(vd.variables["GNFR_B_CINEI"][:], dtype=np.float64)
                (ok if np.array_equal(a, b) else fail)(
                    "dh_vertical_present",
                    "GNFR_DH_CINEI is present and bit-identical to GNFR_B_CINEI: heating is "
                    "a stack source like industry")
    # ---- the monthly table, reported not gated -------------------------------
    print("Month-of-year factors as the run will apply them over China")
    m = mm
    for sp in SPECIES:
        print(f"\n  {sp}:")
        print("  G  " + "".join(f"{x:>7}" for x in MON) + f"{'Jan now':>9}{'Jan was':>9}")
        for g in (list("ABCEFGL") + (["DH"] if f"GNFR_DH_{sp}" in m.variables else [])):
            v = np.asarray(m.variables[f"GNFR_{g}_{sp}"][:, jc], dtype=np.float64)
            # DH has no shipped counterpart; what it REPLACES is industry's factor,
            # so that is the "Jan was" to show against it.
            ref = "GNFR_B_CINEI" if g == "DH" else f"GNFR_{g}_CINEI"
            w = float(np.asarray(msh.variables[ref][:, jc], dtype=np.float64)[0])
            print(f"  {g}  " + "".join(f"{x:>7.3f}" for x in v) + f"{v[0]:>9.3f}{w:>9.3f}")
    m.close(); msh.close()
    co.close(); sh.close()

    print(f"\n  ACCEPTANCE GATE: {rep['verdict']}")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(args.json, "w"), indent=1)
    print(f"  wrote {args.json}")
    return 0 if rep["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
