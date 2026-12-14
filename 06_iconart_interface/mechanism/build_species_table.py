#!/usr/bin/env python3
"""S8 species table for the KIT XML generator.

Writes
  mech/process_gas_s8.tbl   CAABA 4.6.0 bm3d/process_gas.tbl + one row per S8 species that has none,
                            copied from the closest MOM species (flags only; basename replaced)
  mech/s8_tracer_params.txt '|'-separated: name|heff|f0|win|wsub|init_mode|latbc  (read by the patched awk)
  mech/s8_species_props.csv the documentation table (process row source, deposition and washout values
                            with their source, init/latbc choice, GEOS-CF expression)

Dry deposition (ART art_calc_v_drydep, Wesely-type): heff = MESSy chemprop R_pss (the effective Henry
constant MOM's DDEP uses), f0 = R_dryreac_sf. BIG_DP (HNO3, N2O5) -> 1e14.
Wet removal (ART art_calc_loss_wetdepo = EMEP MSC-W eqs. 71/72): scavenging ratios W_in/W_sub of
Simpson et al. (2012), Table 6; species without an EMEP entry get the value of the EMEP species with the
closest effective Henry constant (marked "assigned"). Species with H_eff < 1e3 M/atm get no washout.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import csv, math, re

CAABA = CINEI_WORK + '/s8_icon/caaba_4.6.0'
OUT = CINEI_WORK + '/s8_icon/mech'
PARAMS = f'{CAABA}/mecca/smcl/messy_mecca_kpp_parameters.f90'

# S8 species without a process_gas.tbl row -> closest MOM species (flags copied)
ROW_ANALOGUE = {
    'LALK': 'NC4H10', 'LOLE': 'C3H6', 'LARO': 'TOLUENE', 'LKET': 'MEK', 'LMVKMACR': 'MVK',
    'LUDC': 'MALDIAL', 'LROOH': 'LC4H9OOH', 'LRONO2': 'LC4H9NO3',
    'LALKO2': 'LC4H9O2', 'LOLEO2': 'LHOC3H6O2', 'LAROO2': 'TLBIPERO2', 'LKETO2': 'LMEKO2',
    'LMVKO2': 'LHMVKABO2', 'ISOPO2': 'ISOPBO2',
}
# dry-deposition property source (chemprop name) where it differs from the species itself
DEP_ANALOGUE = {
    'LARO': 'TOLUENE', 'LKET': 'MEK', 'LMVKMACR': 'MVK', 'LUDC': 'MALDIAL', 'LROOH': 'LC4H9OOH',
    'LRONO2': 'LC4H9NO3',
}
# EMEP MSC-W scavenging ratios (Simpson et al. 2012, Table 6), x1e6
EMEP_W = {'HNO3': (1.4, 0.5), 'HONO': (1.4, 0.5), 'H2O2': (1.4, 0.5), 'HCHO': (0.1, 0.03)}
WASH_ASSIGN = {  # S8 species -> (EMEP species, reason)
    'HNO3': ('HNO3', 'EMEP'), 'HONO': ('HONO', 'EMEP'), 'H2O2': ('H2O2', 'EMEP'), 'HCHO': ('HCHO', 'EMEP'),
    'N2O5': ('HNO3', 'assigned: dissolves as HNO3'),
    'GLYOX': ('H2O2', 'assigned: H_eff 4.2e5 M/atm, closest to H2O2'),
    'MGLYOX': ('HCHO', 'assigned: H_eff 3.7e3 M/atm, closest to HCHO'),
    'CH3OOH': ('HCHO', 'assigned: H_eff 3e2 M/atm, HCHO value is an upper bound'),
    'LROOH': ('HCHO', 'assigned: as CH3OOH'),
    'LUDC': ('H2O2', 'assigned: MALDIAL H_eff (R_pss) 3.6e5 M/atm, closest to H2O2'),
}
# initial values from GEOS-CF (variables of voc_data/geoscf_3d_hox, mol/mol unless noted)
GEOSCF = {
    'O3': 'o3', 'NO': 'no', 'NO2': 'no2', 'CO': 'co', 'CH4': 'ch4', 'HCHO': 'hcho',
    'CH3CHO': 'ald2 + rcho', 'C5H8': 'isop', 'LALK': 'c3h8 + alk4', 'LOLE': 'prpe', 'LKET': 'mek',
    'HONO': 'hno2', 'H2O': 'q * M_air/M_H2O (specific humidity -> vmr)',
}
NO_LATBC = {'H2O': 'reset to ICON qv after every KPP call (mo_mecicon.f90)'}
# in GEOS-CF but not in the local cache (no downloads in this task) -> init_mode 0 for now
GEOSCF_NOT_CACHED = {
    'H2O2': 'h2o2', 'HNO3': 'hno3', 'PAN': 'pan', 'N2O5': 'n2o5', 'NO3': 'no3', 'LMVKMACR': 'mvk + macr',
    'LARO': 'tolu + xyle (benz?)', 'CH3OOH': 'mp (to check)', 'GLYOX': 'glyx (to check)',
    'MGLYOX': 'mgly (to check)', 'OH': 'oh (cached, not used: radical, not advected)',
    'HO2': 'ho2 (cached, not used: radical, not advected; unit label ambiguous)',
}


def molw(formula):
    aw = {'O': 15.9994, 'H': 1.00797, 'N': 14.0067, 'C': 12.011, 'S': 32.06}
    w = 0.
    for tok in formula.replace('+', ' ').split():
        m = re.match(r'^(\d*)([A-Za-z]+)$', tok)
        if m and m.group(2) in aw:
            w += (int(m.group(1)) if m.group(1) else 1) * aw[m.group(2)]
    return w


def read_tbl(path):
    rows, lines = {}, open(path).read().splitlines()
    for l in lines:
        if l.startswith('|') and not l.startswith('|-'):
            f = l.split('|')
            name = f[1].strip()
            if name and name != 'basename':
                rows.setdefault(name, l)
    return rows, lines


def chemprop():
    hdr, rows = None, {}
    for l in open(f'{CAABA}/tools/chemprop/chemprop.tbl'):
        if not l.startswith('|') or l.startswith('|-'):
            continue
        f = [x.strip() for x in l.strip().strip('|').split('|')]
        if f[0] == '<CHEMPROP>':
            hdr = f
        elif hdr and f[0] and not f[0].startswith('<'):
            rows[f[0]] = dict(zip(hdr, f))
    return rows


def num(s):
    s = re.sub(r'\{.*?\}', '', s or '').strip()
    if s == 'BIG_DP':
        return 1e14
    try:
        return float(eval(s)) if s else None
    except Exception:
        return None


def main():
    species = [m.group(1) for m in re.finditer(r'ind_(\w+) = ([1-9]\d*)', open(PARAMS).read())]
    spc = {}
    for l in open(f'{OUT}/s8_icon.spc'):
        m = re.match(r'^(\w+)\s*=\s*([^;]*);', l)
        if m:
            spc[m.group(1)] = m.group(2)
    rows, lines = read_tbl(f'{CAABA}/mecca/bm3d/process_gas.tbl')
    added = []
    for s in species:
        if s not in rows:
            a = ROW_ANALOGUE[s]
            src = rows[a]
            f = src.split('|')
            f[1] = ' ' + s.ljust(len(f[1]) - 1)
            added.append('|'.join(f))
            rows[s] = added[-1]
    # append the S8 rows before the final separator line
    last = max(i for i, l in enumerate(lines) if l.startswith('|-'))
    out = lines[:last] + ['# ---- S8 lumped species (s8_icon/scripts/build_species_table.py): flags of the analogue in ROW_ANALOGUE'] \
        + added + lines[last:]
    open(f'{OUT}/process_gas_s8.tbl', 'w').write('\n'.join(out) + '\n')

    cp = chemprop()
    props, prm = [], []
    for s in species:
        f = [x.strip() for x in rows[s].split('|')]
        # python index = awk field - 1: I_advect f[8] (awk 9), I_convect, I_vdiff, I_drydep, I_scav f[13]
        adv, conv, vdiff, ddep, scav = f[8], f[9], f[10], f[11], f[13]
        M = molw(spc[s])
        heff = f0 = win = wsub = 0.
        dep_src = wash_src = ''
        if adv == 'ON' and vdiff == 'ON' and ddep == 'ON':
            dsp = DEP_ANALOGUE.get(s, s)
            r = cp.get(dsp, {})
            heff, f0 = num(r.get('R_pss')), num(r.get('R_dryreac_sf'))
            if heff is None and num(r.get('R_Henry_T0')) is not None:
                heff, dep_src = num(r.get('R_Henry_T0')), f'chemprop {dsp} (R_Henry_T0, no R_pss)'
            else:
                dep_src = f'chemprop {dsp} (R_pss, R_dryreac_sf)'
            if f0 is None:
                f0 = 0.1
                dep_src += '; f0 0.1 default'
            if heff is None:
                heff, f0, dep_src = 0., 0., f'drydep flag ON but no chemprop value for {dsp}: off'
        if adv == 'ON' and scav == 'ON' and s in WASH_ASSIGN:
            e, why = WASH_ASSIGN[s]
            win, wsub = (x * 1e6 for x in EMEP_W[e])
            wash_src = f'EMEP {e} ({why})'
        init_mode = 1 if s in GEOSCF else 0
        latbc = 'file' if (init_mode == 1 and s not in NO_LATBC) else ''
        prm.append(f'{s}|{heff:.4g}|{f0:.3g}|{win:.4g}|{wsub:.4g}|{init_mode}|{latbc}')
        props.append(dict(species=s, formula=spc[s].strip(), mol_weight_g=round(M, 3),
                          tbl_row='CAABA 4.6.0' if s not in ROW_ANALOGUE else f'added, flags of {ROW_ANALOGUE[s]}',
                          advect=adv, convect=conv, vdiff=vdiff, drydep_flag=ddep, scav_flag=scav,
                          idep=int(heff > 0), heff=heff, f0=f0, vdmol=round(math.sqrt(M / 18.015), 3) if M else '',
                          dep_source=dep_src, iwash=int(win > 0), win=win, wsub=wsub, wash_source=wash_src,
                          init_mode=init_mode, latbc=latbc or 'none', geoscf=GEOSCF.get(s, ''),
                          geoscf_not_cached=GEOSCF_NOT_CACHED.get(s, ''), note=NO_LATBC.get(s, '')))
    open(f'{OUT}/s8_tracer_params.txt', 'w').write('\n'.join(prm) + '\n')
    with open(f'{OUT}/s8_species_props.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(props[0]))
        w.writeheader()
        w.writerows(props)
    print(f'{len(species)} species; {len(added)} rows added; '
          f'idep {sum(p["idep"] for p in props)}, iwash {sum(p["iwash"] for p in props)}, '
          f'init_mode 1: {sum(p["init_mode"] for p in props)}')


if __name__ == '__main__':
    main()
