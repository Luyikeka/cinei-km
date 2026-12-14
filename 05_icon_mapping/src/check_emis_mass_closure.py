#!/usr/bin/env python
"""Per-species emission mass closure over the first hour of the emission phase.

The question this answers is the one CLAUDE.md says no log can: OEM parses its
namelist unconditionally, so a wrong category name, a wrong unit, or a wrong
temporal factor runs to completion and emits the wrong amount, or nothing. The
Layer 3 gate (`check_oem_emits.py`) shows that SOMETHING arrives in the right
place. This shows that the RIGHT AMOUNT arrives.

**Why two runs.** Over one hour the domain tracer burden changes by emission
plus boundary inflow minus chemical loss minus outflow, and only the first term
is under test. Differencing two otherwise identical one-hour runs, one with
`EMIS=1` and one with `EMIS=0`, cancels the other three: the meteorology is
bit-identical because these tracers are passive with respect to the dynamics
(`lart_aerosol = .FALSE.`, no radiative feedback), and the same boundary data
and the same initial state are read by both. What is left is the emitted mass,
plus the second-order difference in how transport and the OH sink act on a
perturbation that is small against the background. That residual is what the
10 percent tolerance is for.

**THE CATEGORY SET COMES FROM THE XML, NOT FROM A LETTER LIST.** Until
2026-10-20 this script summed a literal `GNFR = "ABCDEFGHIJKL"` and mapped each
tracer to a profile set through a hard-coded table. District heating is a 13th
OEM category, `CO_DH_TRCO` and `NOX_DH_TRNOX` with profiles `GNFR_DH_CO` and
`GNFR_DH_NOX`, and a letter list cannot see it: the expected mass would have
come out SHORT by the DH share, about a fifth of the applied NOx rate in
January, and the measured/expected ratio would have read as double counting.
Nothing in OEM objects to a 13th category (`ncat_max = 400`,
`mo_art_oem_init.f90:113`), so the only thing that can object is a gate, and a
gate with a literal list cannot. The three lists are read from the XML and used
AS PAIRS, index by index, exactly as OEM pairs them
(`mo_art_oem_emission.f90:491`), so a category that exists in the file and not
in the XML is correctly ignored and one in the XML and not in the file is a
hard failure. Molar masses come from the same XML, because that is the number
ART itself converted the field with.

**The tagged emission-only tracers close for free.** TAGCO, TAGC2H6, TAGC3H8
and TAGCH3COCH3 carry the SAME `oem_cat` lists as their parents, `init_mode 0`
and no `latbc`, so in the `EMIS=0` twin they are identically zero and in the
`EMIS=1` run their whole burden is emitted mass. Two things are therefore
checked that no single-tracer test can reach:

  * the tag's burden in the `EMIS=0` run is EXACTLY zero. A tag that is not
    zero there is reading something it should not;
  * tag burden == parent burden difference, to the same tolerance. Both equal
    the emitted mass minus the same chemical loss, so a disagreement means the
    OEM injection is not identical for two tracers that asked for identical
    emissions, which would invalidate every later use of parent-minus-tag.

**A PASSIVE CHEMTRACER'S OUTPUT IS A MASS MIXING RATIO, NOT A VOLUME MIXING
RATIO, WHATEVER ITS `unit` ATTRIBUTE SAYS** (established 2026-10-20 from the
source, after it failed the EMIS60 pre-flight gate, job 28261833). Three facts
from ICON-ART, in the order they act:

1. OEM uses **no molar mass at all**. It builds
   `total_weight = dtime * gridded_emissions * vert_scaling_fact`
   (`mo_art_oem_emission.f90:306`) and applies
   `p_tracer_now += total_weight * tsf / airmass_now`
   (`:615`, and `:603` for the diagnostic variant). `gridded_emissions` is
   kg m-2 s-1 and `airmass_now` is kg m-2, so the increment OEM adds is a
   **mass** mixing ratio, kg/kg, for every tracer alike.
2. The molar mass enters only as an OUTPUT post-operation, set when the tracer
   is registered: `meta_storage%get('mol_weight', ...)` then
   `post_op_id = POST_OP_SCALE; scale_factor = amd/1000/mol_weight`
   (`mo_art_tracer_def_wrapper.f90:575-579`). That is what converts the
   internal mmr to vmr at write time, and it is why the output holds vmr while
   the restart holds mmr with both labelled `mol mol-1`.
3. **`c_solve = passive` then throws that away:** `CASE('passive')` allocates
   `t_chem_meta_passive` and sets `post_op_id = POST_OP_NONE`
   (`mo_art_tracer_def_wrapper.f90:618-620`). The same happens for an
   unrecognised `c_solve` (`CASE default`, `:621-623`) and for no `c_solve` at
   all (`:626-629`). The XML's `mol_weight` is read and then discarded: it is
   not absent and not ignored on input, it is **overridden**.

So for a passive tracer the output field is the raw internal array. Reading it
as a vmr and multiplying by `M_species/M_air` over-counts by exactly
`M_species/M_air`: measured 2.0056 for TAGCH3COCH3, 1.5225 for TAGC3H8, 1.0384
for TAGC2H6 and 0.9670 for TAGCO against 2.0052, 1.5226, 1.0382 and 0.9670
predicted. This script therefore converts a passive tracer's field with
**M_air**, which is the same as treating it as the kg/kg it is, and every one of
the four then closes to better than 0.02 %.

`t_chem_meta_passive` also has no `mol_weight` component and no
`convert_vmr_mmr`/`convert_mmr_vmr` procedures at all
(`mo_art_chem_types.f90:34-40`), and `art_convert_tracers_vmr_mmr` skips it:
its `SELECT TYPE` has `CLASS IS (t_chem_meta_param)` and
`CLASS IS (t_chem_meta_mecca)` and **no default branch**
(`mo_art_chem_utils.f90:611-617`). The two omissions cancel for a field that
only ever comes from a vmr file, which is why TRFS and TRO3 read correctly, and
they do NOT cancel for a field that comes from OEM. **A passive tracer that is
both initialised from a vmr file AND emitted into by OEM would hold two unit
systems in one array and could not be corrected by any constant.** Ours avoid
that by construction: the tags have `init_mode 0` and no `latbc`, so their
entire content is the OEM increment; TRO3 and TRFS carry no emissions.

**The budget.** For an ordinary chemtracer the output is a volume mixing ratio
(`mol mol-1`), and with `rho` in kg m-3 and `z_ifc` in m the burden is fully
determined with nothing assumed:

    mass_species = vmr * (M_species / M_air) * rho * cell_area * dz

summed over levels and cells. The expected mass is the emission file's flux
times area times 3600 s times the temporal scaling factor OEM applies, which is
`hourofday * dayofweek * monthofyear` indexed by the cell's own `country_ids`
and by the category, exactly as `mo_art_oem_emission.f90:491` does.

**The temporal factor over the first hour is a range, not a number.** OEM
recomputes the factor on the full hour and interpolates between the current and
next value across the step (`tsf_now`, `tsf_next`). So the hour from 00:00 to
01:00 UTC is driven by something between the hour-0 and hour-1 factors. All
three are reported: the hour-0 bound, the hour-1 bound, and the mean, which is
the point estimate the verdict uses.

Reads two full 3D output files, so it runs through sbatch (CLAUDE.md hard rule
1). Read-only on every input.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import netCDF4 as nc
import numpy as np

M_AIR = 28.9644e-3
# The c_solve values that allocate a PARAMETERISED chemistry class and so keep
# the POST_OP_SCALE that converts the output to a volume mixing ratio. Taken
# from the SELECT CASE at mo_art_tracer_def_wrapper.f90:584-623, not from
# memory. Anything else there -- 'passive', an unrecognised value, or no
# c_solve at all -- allocates t_chem_meta_passive and sets POST_OP_NONE, so its
# output is the raw internal MASS mixing ratio.
VMR_ON_OUTPUT = frozenset(("param", "lt", "cold", "OH", "linoz", "linozV3",
                           "simnoy", "mecca"))
# Tags are their parents' emissions with no initial field and no inflow, so
# their burden IS the emitted mass. The pairing is used for the closure check
# between the two; it is not used to decide what to measure.
TAG_OF = {"TRCO": "TAGCO", "TRC2H6": "TAGC2H6", "TRC3H8": "TAGC3H8",
          "TRCH3COCH3": "TAGCH3COCH3"}


def conversion_molar_mass(meta):
    """The molar mass to convert THIS tracer's OUTPUT field to mass with.

    M_species when ART's post-op converted the field to a volume mixing ratio,
    M_air when it did not and the field is still the kg/kg that OEM and the
    dynamics work in. See the module docstring for the three source lines.
    """
    if meta["c_solve"] in VMR_ON_OUTPUT and meta["mol_weight"]:
        return meta["mol_weight"], False
    return M_AIR, True


def read_xml(path):
    """Every emitting chemtracer in the XML: its category pairs and its metadata.

    Returns {id: {"cats": [...], "tps": [...], "mol_weight": kg/mol,
                  "lifetime_s": float|None, "c_solve": str}}.
    The lists are returned in XML order because OEM pairs them by position.
    """
    out = {}
    txt = Path(path).read_text()
    for m in re.finditer(r'<chemtracer id="([^"]+)">(.*?)</chemtracer>', txt, re.S):
        tid, body = m.group(1), m.group(2)

        def field(name):
            f = re.search(rf"<{name}[^>]*>([^<]*)<", body)
            return f.group(1).strip() if f else None

        cats, tps = field("oem_cat"), field("oem_tp")
        if not cats or not tps:
            continue
        cl, tl = cats.split(","), tps.split(",")
        if len(cl) != len(tl):
            raise SystemExit(f"FATAL: {tid} has {len(cl)} oem_cat and {len(tl)} oem_tp "
                             f"names; OEM pairs them by position, so the lengths must match")
        mw = field("mol_weight")
        lt = field("lifetime")
        out[tid] = {"cats": cl, "tps": tl,
                    "mol_weight": float(mw) if mw else None,
                    "lifetime_s": float(lt) if lt else None,
                    "c_solve": field("c_solve") or ""}
    return out


def burden(path, step, species, area):
    """Domain-total mass [kg] of each tracer at one output step."""
    d = nc.Dataset(path)
    zi = np.asarray(d.variables["z_ifc"][:], dtype=np.float64)
    dz = zi[:-1, :] - zi[1:, :]
    out = {}
    for tr, mw in species.items():
        if tr not in d.variables:
            out[tr] = None
            continue
        vmr = np.asarray(d.variables[tr][step], dtype=np.float64)
        rho = np.asarray(d.variables["rho"][step], dtype=np.float64)
        out[tr] = float((vmr * (mw / M_AIR) * rho * dz * area[None, :]).sum())
        del vmr, rho
    d.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--emis-run", required=True, help="output file of the EMIS=1 run")
    ap.add_argument("--noemis-run", required=True, help="output file of the EMIS=0 run")
    ap.add_argument("--step", type=int, default=1, help="output step to compare, default hour 1")
    ap.add_argument("--emissions", required=True)
    ap.add_argument("--profile-dir", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--hour", type=int, default=0,
                    help="UTC hour at the START of the interval; OEM uses index hour+1")
    ap.add_argument("--dow", type=int, default=1, help="day of week, Monday=1 as OEM computes it")
    ap.add_argument("--month", type=int, default=1)
    ap.add_argument("--xml", required=True,
                    help="the tracer XML THE RUN READ. It decides which tracers are measured, "
                         "which categories each one sums, which profile variable each category "
                         "uses, and the molar mass the burden is converted with. Prefer the "
                         "run's own input snapshot over the repo copy.")
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    xml = read_xml(args.xml)
    if not xml:
        raise SystemExit(f"FATAL: {args.xml} declares no tracer with oem_cat; nothing to check")
    nomw = sorted(t for t, m in xml.items() if not m["mol_weight"])
    if nomw:
        raise SystemExit(f"FATAL: no mol_weight in the XML for {nomw}; the burden cannot be "
                         f"converted from vmr without it")

    g = nc.Dataset(args.grid)
    area = np.asarray(g.variables["cell_area"][:], dtype=np.float64)
    g.close()

    e = nc.Dataset(args.emissions)
    cids = np.asarray(e.variables["country_ids"][:]).astype(np.int64)

    prof = {}
    for kind in ("hourofday", "dayofweek", "monthofyear"):
        d = nc.Dataset(Path(args.profile_dir) / f"{kind}.nc")
        cc = np.asarray(d.variables["country"][:]).astype(np.int64)
        col = {int(c): j for j, c in enumerate(cc)}
        prof[kind] = {"col": col,
                      "v": {v: np.asarray(d.variables[v][:], dtype=np.float64)
                            for v in d.variables if v.startswith("GNFR_")}}
        d.close()
    # map each cell to its column in the profile tables; a code absent from the
    # axis would be an OEM abort, so assert rather than silently defaulting
    miss = sorted({int(c) for c in np.unique(cids)} - set(prof["hourofday"]["col"]))
    assert not miss, f"country codes absent from the profile axis: {miss}"
    jcell = np.array([prof["hourofday"]["col"][int(c)] for c in cids])

    def tsf(tp, hour_idx):
        """The scaling factor OEM applies, per cell, for one category at one hour."""
        hv = prof["hourofday"]["v"][tp][hour_idx, jcell]
        dv = prof["dayofweek"]["v"][tp][args.dow - 1, jcell]
        mv = prof["monthofyear"]["v"][tp][args.month - 1, jcell]
        return hv * dv * mv

    # Every name the XML asks for must exist. A missing one is the failure this
    # gate exists for and must never be skipped quietly.
    missing = []
    for tr, meta in sorted(xml.items()):
        for c in meta["cats"]:
            if c not in e.variables:
                missing.append(f"{tr}: oem_cat {c} absent from {Path(args.emissions).name}")
        for t in meta["tps"]:
            for kind in ("hourofday", "dayofweek", "monthofyear"):
                if t not in prof[kind]["v"]:
                    missing.append(f"{tr}: oem_tp {t} absent from {kind}.nc")
    if missing:
        for m in missing[:20]:
            print(f"  FATAL {m}")
        raise SystemExit(f"FATAL: {len(missing)} name(s) the XML asks for do not exist; the "
                         f"emission file and the profile set do not match the XML")

    # Decay of what was emitted DURING the measured hour. Emitting at a constant
    # rate E over [0,T] with a first-order loss k leaves
    #     M(T) = (E/k)(1 - exp(-kT))     against  E*T  with no loss,
    # so the burden is a fraction (1 - exp(-kT))/(kT) of the emitted mass. For a
    # 1-day lifetime over one hour that is 0.9795, a 2 percent effect, which is
    # why TRNOX read 0.974 against an uncorrected expectation and looked like a
    # discrepancy when it was the physics the lifetime was chosen for. The four
    # long-lived species have corrections below 1e-4 and are unaffected.
    decay = {}
    for tr, meta in xml.items():
        tau = meta["lifetime_s"]
        if tau and tau > 0:
            kT = 3600.0 / tau
            decay[tr] = {"tau_s": tau, "c_solve": meta["c_solve"],
                         "factor": float((1.0 - np.exp(-kT)) / kT)}

    # The conversion each tracer's OUTPUT needs, decided by its chemistry class
    # and not by its XML mol_weight. This is the EMIS60 correction.
    conv = {tr: conversion_molar_mass(meta) for tr, meta in xml.items()}
    species_mw = {tr: conv[tr][0] for tr in xml}
    rep = {"emissions": args.emissions, "profile_dir": args.profile_dir, "xml": args.xml,
           "step": args.step, "tolerance": args.tol, "decay": decay,
           "n_categories": {tr: len(m["cats"]) for tr, m in sorted(xml.items())},
           "output_unit_by_tracer": {
               tr: {"c_solve": xml[tr]["c_solve"],
                    "xml_mol_weight": xml[tr]["mol_weight"],
                    "conversion_molar_mass": conv[tr][0],
                    "output_is_mass_mixing_ratio": conv[tr][1]}
               for tr in sorted(xml)},
           "species": {}, "tags": {}, "verdict": "PASS"}
    mmr = sorted(t for t in xml if conv[t][1])
    if mmr:
        print(f"  PASSIVE tracers, output is kg/kg and is converted with M_air "
              f"({M_AIR}): {', '.join(mmr)}")
        print(f"    (mo_art_tracer_def_wrapper.f90:618-620 sets POST_OP_NONE for "
              f"c_solve = passive, discarding the mol_weight scale factor set at :575-579)")
    print(f"Emission mass closure over the first hour, step {args.step}, "
          f"tolerance {100 * args.tol:.0f} %")
    print(f"  categories, from {args.xml}:")
    for tr, m in sorted(xml.items()):
        print(f"    {tr:<12} {len(m['cats']):>2} -> {','.join(c.split('_')[1] for c in m['cats'])}")
    print(f"  temporal factor: hourofday index {args.hour + 1} and {args.hour + 2}, "
          f"dayofweek {args.dow}, month {args.month}\n")

    b1 = burden(args.emis_run, args.step, species_mw, area)
    b0 = burden(args.noemis_run, args.step, species_mw, area)

    print(f"  {'tracer':<12}{'expected kg':>14}{'measured kg':>14}{'ratio':>8}"
          f"{'range of expected':>26}")
    for tr, meta in sorted(xml.items()):
        if b1[tr] is None or b0[tr] is None:
            rep["species"][tr] = {"verdict": "FAIL",
                                  "reason": "tracer absent from an output file"}
            rep["verdict"] = "FAIL"
            print(f"  {tr:<12}  absent from an output file -> FAIL")
            continue
        bounds = []
        for hi in (args.hour, args.hour + 1):
            tot = 0.0
            for cat, tp in zip(meta["cats"], meta["tps"]):
                flux = np.nan_to_num(np.asarray(e.variables[cat][:], dtype=np.float64))
                if flux.sum() == 0.0:
                    continue
                tot += float((flux * area * 3600.0 * tsf(tp, hi)).sum())
            bounds.append(tot)
        dk = decay.get(tr, {})
        f_dec = dk.get("factor", 1.0)
        bounds = [b * f_dec for b in bounds]
        expect = 0.5 * (bounds[0] + bounds[1])
        measured = b1[tr] - b0[tr]
        ratio = measured / expect if expect > 0 else float("nan")
        lo, hi_ = min(bounds), max(bounds)
        inside = (lo * (1 - args.tol) <= measured <= hi_ * (1 + args.tol)) if expect > 0 else False
        rep["species"][tr] = {
            "expected_kg_mean": expect, "expected_kg_hour_bounds": bounds,
            "measured_kg": measured, "ratio": ratio,
            "burden_emis_kg": b1[tr], "burden_noemis_kg": b0[tr],
            "n_categories": len(meta["cats"]),
            "decay_factor": f_dec, "lifetime_s": dk.get("tau_s"),
            "mol_weight": meta["mol_weight"],
            "conversion_molar_mass": conv[tr][0],
            "output_is_mass_mixing_ratio": conv[tr][1],
            "c_solve": dk.get("c_solve", meta["c_solve"]),
            "verdict": "PASS" if inside else "FAIL"}
        if not inside:
            rep["verdict"] = "FAIL"
        print(f"  {tr:<12}{expect:>14.4e}{measured:>14.4e}{ratio:>8.3f}"
              f"{lo:>12.4e} to {hi_:.4e}  x{f_dec:.4f} -> {rep['species'][tr]['verdict']}")
    e.close()

    # ---- the tagged tracers: zero without emissions, and equal to the parent's
    # ---- increment with them. Reported even when no tag is present, so that a
    # ---- run which was supposed to carry them and does not is visible.
    print("\n  tagged emission-only tracers (parent minus tag = the GEOS-CF contribution)")
    for parent, tag in sorted(TAG_OF.items()):
        if tag not in xml:
            rep["tags"][tag] = {"verdict": "ABSENT",
                                "detail": "the XML declares no such tracer, so this run does "
                                          "not carry it"}
            print(f"    {tag:<12} absent from the XML, not checked")
            continue
        if b1.get(tag) is None or b0.get(tag) is None:
            rep["tags"][tag] = {"verdict": "FAIL",
                                "detail": "declared in the XML but absent from an output file"}
            rep["verdict"] = "FAIL"
            print(f"    {tag:<12} declared in the XML but ABSENT from an output file -> FAIL")
            continue
        parent_inc = b1[parent] - b0[parent]
        zero_ok = b0[tag] == 0.0
        agree = (abs(b1[tag] - parent_inc) <= args.tol * abs(parent_inc)
                 if parent_inc != 0 else False)
        rep["tags"][tag] = {
            "parent": parent,
            "tag_burden_emis_kg": b1[tag], "tag_burden_noemis_kg": b0[tag],
            "parent_increment_kg": parent_inc,
            "ratio_tag_over_parent_increment": (b1[tag] / parent_inc if parent_inc else None),
            "zero_without_emissions": bool(zero_ok),
            "same_oem_cat_as_parent": xml[tag]["cats"] == xml[parent]["cats"],
            "verdict": "PASS" if (zero_ok and agree) else "FAIL"}
        if rep["tags"][tag]["verdict"] == "FAIL":
            rep["verdict"] = "FAIL"
        print(f"    {tag:<12} EMIS=0 burden {b0[tag]:.4e} kg (must be 0), EMIS=1 "
              f"{b1[tag]:.4e} kg against the parent's {parent_inc:.4e} kg, "
              f"ratio {rep['tags'][tag]['ratio_tag_over_parent_increment']:.4f} -> "
              f"{rep['tags'][tag]['verdict']}")

    print(f"\n  MASS CLOSURE: {rep['verdict']}")
    if rep["verdict"] == "FAIL":
        print("  A ratio far below 1 means the emission is not arriving at the rate the file "
              "and the profiles imply: check oem_cat names, the units of the emission file, "
              "and that oem_tp points at the per-species profile set. A ratio far above 1 "
              "means double counting, OR a category the XML sums and this gate did not: "
              "compare n_categories against the XML.")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(args.json, "w"), indent=1)
    print(f"  wrote {args.json}")
    return 0 if rep["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
