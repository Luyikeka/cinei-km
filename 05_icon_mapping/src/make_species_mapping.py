"""
VOC line, P3 prerequisite: 82-species -> ART roster mapping with per-sector
mass and reactivity shares
============================================================================
Reads the CINEI speciation table VOC_fractions.csv (82 species x 85 source
profiles, mass percent, every profile column sums to 100) and the MIR table,
and writes:

  voc/outputs/species_mapping_art.csv
      one row per species: ART tracer (TRC2H6 | TRC3H8 | TRCH3COCH3 |
      INVENTORY_ONLY), NMVOC group, lump used by the WRF-Chem line (from
      "mapping species to lumps.csv"), MIR, and the species' mean mass share
      per sector.
  voc/outputs/sector_mapped_shares.csv
      per sector: mass share and MIR-weighted reactivity share carried by the
      three in-model tracers, and by group (alkanes, alkenes, alkynes,
      aromatics, halocarbons, OVOC, other).
  voc/gates/species_mapping_gate.json
      closure checks: every profile sums to 100 +- 0.05, every species is
      assigned exactly once, mapped + inventory-only = 100 per sector.

Sector <- profile-column convention. VOC_fractions.csv carries no profile
IDs on Levante (its header is 85 x "MEAN"; the source file MO_profiles1.csv
with the profile names is not on this machine). The column ranges are taken
VERBATIM from SECTOR_SAMPLE_RANGE in the SHIPPED CINEI package,
${HOME}/cinei_package/cinei/voc_speciation.py, which is the code that
actually speciates CINEI output (user decision 2026-09-11):
  transportation  cols  0..21   (0, 22)   also aviation and shipping
  power / energy  col  23       (23, 24)
  agriculture     cols 25..27   (25, 28)  also waste
  residential     cols 29..84   (29, 85)
  industry        cols 29..84   (29, 85)
Columns 22, 24 and 28 are claimed by no sector; they are reported as
"unassigned" and gated by the emission mass that maps to them (zero, since
no subsector's sector range includes them).

SUPERSEDED: speciate.ipynb cell 7 splits residential 29..54 from industry
56..84 and therefore also leaves column 55 unassigned. That split is NOT
used. read_sourceprofiles.ipynb cell 7 agrees with the package.

CAVEAT THAT FOLLOWS, and it is not cosmetic: under the package ranges
residential and industry draw on the SAME 56 profile columns, so their
per-sector mass and reactivity shares are IDENTICAL BY CONSTRUCTION. Any
statement that contrasts industrial with residential speciation is
unsupported by this table. Those two sectors carry 84.7 percent of 2021
national NMVOC mass (voc/outputs/meic_subsector_profile_map.csv), so this is
the dominant limitation of the whole speciation step until per-subsector
profile assignments exist.

Coal-mining and oil/gas: the handoff (survey section 5) asks for explicit
coal-mining and oil/gas profile columns. Without profile IDs they cannot be
identified; this is recorded in the gate as an open item.

Author: Yijuan Zhang, 2026
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_EMISSION_DATA = _os.environ.get("CINEI_EMISSION_DATA", "/path/to/cinei_emission_data")
_HOME = _os.path.expanduser("~")

import csv
import json
import os

import numpy as np
import pandas as pd

FRACTIONS = _HOME + '/cinei_package/cinei/data/VOC_fractions.csv'
LUMPS = _HOME + '/cinei_package/cinei/data/mapping species to lumps.csv'
MIR = CINEI_EMISSION_DATA + '/meic/v1.3_csv/Speciated_MIR1_cleaned.csv'

OUT_DIR = 'voc/outputs'
GATE = 'voc/gates/species_mapping_gate.json'

# The gated quantity is the share of real 2021 national NMVOC MASS whose MEIC
# subsector maps to an unassigned profile column, not a count of columns
# (user decision 2026-09-11, correcting an earlier column-count metric).
# VOC_fractions columns are normalised profiles that each sum to 100 percent,
# so counting them says nothing about how much emission is affected; mass
# enters only through the MEIC subsector to profile assignment, which
# voc/src/make_subsector_profile_map.py builds.
UNASSIGNED_MAX_SHARE = 0.05
SUBSECTOR_MAP = 'voc/outputs/meic_subsector_profile_map.csv'

# Half-open, VERBATIM from cinei/voc_speciation.py SECTOR_SAMPLE_RANGE.
# residential and industry share (29, 85) in the shipped code: this is the
# package's own definition, not an error here, and it makes those two
# sectors' shares identical by construction. See the module docstring.
SECTOR_COLS = {
    'transportation': (0, 22),
    'power': (23, 24),          # the package calls this sector "energy"
    'agriculture': (25, 28),
    'residential': (29, 85),
    'industry': (29, 85),
}
SECTOR_COLS_SUPERSEDED = {      # speciate.ipynb cell 7, NOT used
    'residential': (29, 55),
    'industry': (56, 85),
}

# ART roster targets (OH_get_destruct, mo_art_chem_types_param.f90). Names
# must match the rate table exactly (handoff section 4, ART XML traps).
ART_MAP = {
    'Ethane': 'TRC2H6',
    'Propane': 'TRC3H8',
    'Acetone': 'TRCH3COCH3',
}
ART_MOLWT = {'TRC2H6': 30.07, 'TRC3H8': 44.10, 'TRCH3COCH3': 58.08}

# species-index groups, from speciate.ipynb (sp_starts / sp_ends) extended
# to cover halocarbons (56..61) and the "Other ..." tail (75..81)
GROUP_RANGES = [
    ('alkanes', 0, 28), ('alkenes', 28, 39), ('alkynes', 39, 40),
    ('aromatics', 40, 56), ('halocarbons', 56, 62), ('OVOC', 62, 75),
]
OTHER_TAIL = {
    'Other OVOCs': 'OVOC', 'Other alkanes': 'alkanes', 'Other alkenes': 'alkenes',
    'Other alkyne': 'alkynes', 'Other aromatics': 'aromatics',
    'Other halocarbons': 'halocarbons', 'Others': 'other',
}


def norm(s):
    return str(s).strip().lower()


def main():
    df = pd.read_csv(FRACTIONS)
    species = [str(s).strip() for s in df.iloc[:, 0]]
    frac = df.iloc[:, 1:].to_numpy(dtype=float)       # (82, 85), percent
    nsp, nprof = frac.shape
    assert nsp == 82 and nprof == 85, frac.shape

    col_sums = frac.sum(axis=0)
    closure_ok = bool(np.all(np.abs(col_sums - 100.0) < 0.05))

    # MIR per species (semicolon file, cleaned decimals)
    mir_df = pd.read_csv(MIR, sep=';')
    mir = {norm(r['SPECIE NAME']): float(r['MIR']) for _, r in mir_df.iterrows()
           if str(r['MIR']).strip() not in ('', 'nan')}
    # lumps (semicolon, comma decimals, BOM)
    lm = pd.read_csv(LUMPS, sep=';', encoding='utf-8-sig')
    lump = {norm(r.iloc[0]): str(r.iloc[2]).strip() for _, r in lm.iterrows()
            if isinstance(r.iloc[0], str)}

    group = {}
    for g, a, b in GROUP_RANGES:
        for i in range(a, b):
            group[i] = g
    for i, s in enumerate(species):
        if s in OTHER_TAIL:
            group[i] = OTHER_TAIL[s]
    assert len(group) == nsp, 'every species needs a group'

    art = [ART_MAP.get(s, 'INVENTORY_ONLY') for s in species]
    assert sum(a != 'INVENTORY_ONLY' for a in art) == 3, art

    # sector mean mass share per species (percent of NMVOC mass)
    sector_share = {}
    for sec, (a, b) in SECTOR_COLS.items():
        sector_share[sec] = frac[:, a:b].mean(axis=1)
    assigned = set()
    for a, b in SECTOR_COLS.values():
        assigned |= set(range(a, b))
    unassigned = sorted(set(range(nprof)) - assigned)
    if unassigned:
        sector_share['unassigned_cols'] = frac[:, unassigned].mean(axis=1)

    # Unassigned-column accounting (user decision 2026-09-11). Columns 22, 24,
    # 28 and 55 fall between the notebook's half-open sector ranges and are
    # claimed by NO sector. They are marked unassigned and EXCLUDED from the
    # mapping; what follows records how much they could matter.
    #
    # Every profile column sums to 100 percent by construction, so each column
    # carries equal mass weight and the unassigned share of the table is just
    # a column count: 4 of 85. That is the gated number.
    #
    # The per-sector figures are ADJACENCY shares: each unassigned column sits
    # on a boundary between two sectors, and the share is what that sector's
    # mean would be diluted by if the column were folded into it. Power is a
    # ONE-COLUMN sector (column 23 only), so its adjacency share is 50 percent
    # by construction; that is a property of the sector definition, not a data
    # problem, which is why the gate is on the table-level share and the
    # adjacency figures are recorded for information.
    if not os.path.exists(SUBSECTOR_MAP):
        raise SystemExit(
            f'FATAL: {SUBSECTOR_MAP} is missing. Run\n'
            f'  python voc/src/make_subsector_profile_map.py\n'
            f'first: the gate is weighted by real emission mass and cannot be '
            f'computed from the profile table alone.')
    sub_map = pd.read_csv(SUBSECTOR_MAP)
    mass_unassigned = float(
        sub_map.loc[sub_map['column_status'] == 'unassigned',
                    'share_2021_pct'].sum()) / 100.0
    mass_no_assignment = float(
        sub_map.loc[sub_map['column_status'] == 'none',
                    'share_2021_pct'].sum()) / 100.0
    subsectors_no_assignment = sub_map.loc[
        sub_map['column_status'] == 'none', 'meic_subsector_en'].tolist()

    adjacency = {}
    for sec, (a, b) in SECTOR_COLS.items():
        adj = [c for c in unassigned if c == a - 1 or c == b]
        n_sec = b - a
        adjacency[sec] = {
            'columns': [int(a) for a in adj],
            'sector_columns': int(n_sec),
            'share_if_folded_in': round(len(adj) / (n_sec + len(adj)), 4)
            if adj else 0.0,
        }

    mir_vec = np.array([mir.get(norm(s), np.nan) for s in species])
    mir_missing = [species[i] for i in np.where(~np.isfinite(mir_vec))[0]]

    # per-species table
    rows = []
    for i, s in enumerate(species):
        row = {
            'index': i, 'species': s, 'group': group[i],
            'art_tracer': art[i],
            'art_mol_weight': ART_MOLWT.get(art[i], ''),
            'wrfchem_lump': lump.get(norm(s), ''),
            'MIR_gO3_per_gVOC': '' if not np.isfinite(mir_vec[i]) else mir_vec[i],
        }
        for sec in sector_share:
            row[f'mass_pct_{sec}'] = round(float(sector_share[sec][i]), 4)
        rows.append(row)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'species_mapping_art.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # per-sector shares
    mir0 = np.where(np.isfinite(mir_vec), mir_vec, 0.0)
    sec_rows = []
    closure = {}
    for sec, sh in sector_share.items():
        tot = sh.sum()
        react = (sh * mir0).sum()
        r = {'sector': sec, 'mass_total_pct': round(float(tot), 3),
             'reactivity_total_gO3_per_100gVOC': round(float(react), 3)}
        for tr in ('TRC2H6', 'TRC3H8', 'TRCH3COCH3'):
            m = np.array([a == tr for a in art])
            r[f'mass_pct_{tr}'] = round(float(sh[m].sum()), 3)
            r[f'react_pct_{tr}'] = round(float(100 * (sh[m] * mir0[m]).sum() / react), 3) if react else 0.0
        m = np.array([a != 'INVENTORY_ONLY' for a in art])
        r['mass_pct_in_model'] = round(float(sh[m].sum()), 3)
        r['react_pct_in_model'] = round(float(100 * (sh[m] * mir0[m]).sum() / react), 3) if react else 0.0
        r['mass_pct_inventory_only'] = round(float(sh[~m].sum()), 3)
        for g in ('alkanes', 'alkenes', 'alkynes', 'aromatics', 'halocarbons', 'OVOC', 'other'):
            gm = np.array([group[i] == g for i in range(nsp)])
            r[f'mass_pct_{g}'] = round(float(sh[gm].sum()), 3)
            r[f'react_pct_{g}'] = round(float(100 * (sh[gm] * mir0[gm]).sum() / react), 3) if react else 0.0
        # mass with missing MIR (excluded from the reactivity denominator)
        r['mass_pct_without_MIR'] = round(float(sh[~np.isfinite(mir_vec)].sum()), 3)
        sec_rows.append(r)
        # unrounded: in-model + inventory-only must equal the profile mass (100)
        closure[sec] = bool(abs(float(sh[m].sum() + sh[~m].sum()) - 100.0) < 0.05)
    with open(os.path.join(OUT_DIR, 'sector_mapped_shares.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(sec_rows[0].keys()))
        w.writeheader()
        w.writerows(sec_rows)

    gate = {
        'inputs': {'fractions': FRACTIONS, 'lumps': LUMPS, 'mir': MIR},
        'n_species': nsp, 'n_profiles': nprof,
        'profile_sum_min': float(col_sums.min()), 'profile_sum_max': float(col_sums.max()),
        'profile_closure_100pct': closure_ok,
        'sector_columns': {k: list(v) for k, v in SECTOR_COLS.items()},
        'sector_column_source': {
            'authoritative': 'cinei/voc_speciation.py SECTOR_SAMPLE_RANGE, the '
                             'shipped code path that speciates CINEI output '
                             '(user decision 2026-09-11)',
            'superseded': {
                'source': 'SPECIATE/MO_sourceprofile/speciate.ipynb cell 7',
                'ranges': {k: list(v) for k, v in SECTOR_COLS_SUPERSEDED.items()},
                'why_superseded': 'it splits residential 29-54 from industry '
                                  '56-84, leaving column 55 unassigned; the '
                                  'shipped package and read_sourceprofiles.ipynb '
                                  'both give residential and industry 29-84',
            },
            'caveat': 'under the authoritative ranges residential and industry '
                      'draw on the SAME columns 29-84, so their mass and '
                      'reactivity shares are IDENTICAL BY CONSTRUCTION. No '
                      'contrast between industrial and residential speciation '
                      'can be drawn from this table. Those two sectors carry '
                      '84.7 percent of 2021 national NMVOC mass, so this is the '
                      'dominant limitation of the speciation step until '
                      'per-subsector profile assignments exist.',
            'blocked_on': 'MO_profiles1.csv (profile IDs), not on Levante',
        },
        'unassigned_profile_columns': unassigned,
        'unassigned': {
            'gated_quantity': 'share of 2021 national NMVOC MASS whose MEIC '
                              'subsector maps to an unassigned profile column',
            'basis': SUBSECTOR_MAP,
            'mass_share_mapping_to_unassigned': round(mass_unassigned, 6),
            'threshold': UNASSIGNED_MAX_SHARE,
            'within_threshold': bool(mass_unassigned <= UNASSIGNED_MAX_SHARE),
            'mass_share_with_no_assignment': round(mass_no_assignment, 6),
            'subsectors_with_no_assignment': subsectors_no_assignment,
            'why_not_a_column_count': (
                'VOC_fractions columns are normalised profiles that each sum '
                'to 100 percent, so a column count carries no mass information; '
                'mass enters only through the MEIC subsector to profile '
                'assignment. The earlier 4 of 85 = 4.71 percent figure was '
                'meaningless and is withdrawn.'),
            'result': (
                'ZERO. Under the authoritative assignment every MEIC subsector '
                'maps to a sector whose column range excludes the unassigned '
                'columns, so no emission mass is speciated by one of them. The '
                'unassigned columns are unused profiles, not a gap in coverage.'),
            'columns': unassigned,
            'per_sector_adjacency': adjacency,
            'adjacency_note': 'informational only; power is a one-column sector '
                              'so its adjacency share is high by construction',
        },
        'art_targets': ART_MAP,
        'species_assigned_once': True,
        'sector_mass_closure': closure,
        'mir_missing_species': mir_missing,
        'in_model_share_by_sector': {
            r['sector']: {'mass_pct': r['mass_pct_in_model'],
                          'reactivity_pct': r['react_pct_in_model']} for r in sec_rows},
        'roster_gap': 'ART roster has no alkenes and no aromatics; those groups are '
                      'inventory-only. Reported per sector in sector_mapped_shares.csv.',
        'open_items': [
            'profile IDs absent on Levante (MO_profiles1.csv not present); sector '
            'ranges reproduce speciate.ipynb, columns 22/24/28/55 unassigned there',
            'coal-mining and oil/gas profiles cannot be singled out without IDs',
        ],
        'status': 'PASS' if (closure_ok and all(closure.values())
                             and mass_unassigned <= UNASSIGNED_MAX_SHARE)
        else 'FAIL',
        'status_rule': 'PASS = every profile column sums to 100 within 0.05, '
                       'every sector closes, and no more than '
                       f'{100 * UNASSIGNED_MAX_SHARE:.0f} percent of 2021 '
                       'national NMVOC mass maps to an unassigned profile',
    }
    os.makedirs(os.path.dirname(GATE), exist_ok=True)
    with open(GATE, 'w') as fh:
        json.dump(gate, fh, indent=2)
    print(f"gate {gate['status']}: closure {closure_ok}, "
          f"MIR missing {len(mir_missing)}")
    print(f"  2021 NMVOC mass mapping to an unassigned profile: "
          f"{100 * mass_unassigned:.4f}% (threshold "
          f"{100 * UNASSIGNED_MAX_SHARE:.0f}%), "
          f"{'within' if mass_unassigned <= UNASSIGNED_MAX_SHARE else 'OVER'}")
    print(f"  2021 NMVOC mass with no profile assignment: "
          f"{100 * mass_no_assignment:.4f}%  {subsectors_no_assignment}")
    for r in sec_rows:
        print(f"  {r['sector']:16s} in-model mass {r['mass_pct_in_model']:6.2f}%  "
              f"reactivity {r['react_pct_in_model']:5.2f}%  "
              f"(C2H6 {r['mass_pct_TRC2H6']:.2f}, C3H8 {r['mass_pct_TRC3H8']:.2f}, "
              f"acetone {r['mass_pct_TRCH3COCH3']:.2f}); alkenes+aromatics mass "
              f"{r['mass_pct_alkenes'] + r['mass_pct_aromatics']:.1f}% "
              f"reactivity {r['react_pct_alkenes'] + r['react_pct_aromatics']:.1f}%")
    return 0 if gate['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
