#!/usr/bin/env python3
"""Phases 1-4: CINEI NMVOC species -> S7 / ART mapping, lifetimes, reactivity budgets, lump weights
and S7 emission factors.

Inputs (read-only): VOC_fractions.csv (CINEI package v2.1.2), MEIC MIR table, NMVOC_cinei_005deg_2021_v4.nc,
MOM gas.eqn / MCM v3.3.1 (kinetics.py), tables/oxidants_summary.csv (oxidants.py).
Speciation logic: sector profile = MEAN over the sector's profile columns (package v2.1.2), with the
unassigned columns 22, 24, 28, 55 excluded (common.UNASSIGNED).
Outputs: tables/*.csv, species_map.csv, s7_emission_factors.csv (all in speciation/).
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import json, math, os, sys
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ROOT, TAB, FRACTIONS, MIR_TABLE, PRODUCT, REGIONS, PERIODS, SECTOR_COLS_PKG,
                    UNASSIGNED, PRODUCT_SECTORS, sector_columns)
from species_defs import SPECIES, mw, formula_str
from kinetics import rates_for

NA = 6.02214076e23
M_AIR = 2.46e19            # molec cm-3 at 298 K, 1 atm (falloff reactions)
DAY = 86400.
PROFILE_SECTORS = ['transportation', 'energy', 'agriculture', 'industry']   # residential == industry
S7_EXPLICIT = ['HCHO', 'CH3CHO', 'C5H8', 'C2H4']
S7_LUMPS = ['LALK', 'LOLE', 'LARO', 'LKET', 'LMVKMACR']
ART = ['TRC2H6', 'TRC3H8', 'TRCH3COCH3']
TCLASS = [('<1 d', 0, 1), ('1-30 d', 1, 30), ('>30 d', 30, np.inf)]

# ---- current provisional S7 lumps (stages/lib/mech.py, read only) ------------------------------
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'stages_lib'))
import mech as S7MECH                                                  # noqa: E402
from kinetics import k_3rd                                              # noqa: E402


def s7_k(expr, T, M=M_AIR):
    return eval(expr.replace('EXP', 'math.exp'), {'math': math, 'k_3rd': k_3rd, 'temp': T, 'cair': M})


# LOLE/C2H4: the ethene-split configuration (S7e, build_s7c.py): LOLE = C3H6 1.5 : C4H8 0.5, C2H4 explicit
K_LOLE_OH_E = '(1.5*k_3rd(temp,cair,8.0E-27,3.5,3.0E-11,0.,0.5)+0.5*5.4E-11)/2.'
K_LOLE_O3_E = '(1.5*5.50E-15*EXP(-1880./temp)+0.5*2.70E-15*EXP(-1630./temp))/2.0'
K_LOLE_NO3_E = '(1.5*4.6E-13*EXP(-1156./temp)+0.5*1.35E-14)/2.'
S7_K_OH = {'LALK': S7MECH.K_LALK_OH, 'LOLE': K_LOLE_OH_E, 'LARO': '1.7E-12*EXP(352./temp)',
           'C2H4': 'k_3rd(temp,cair,1.0E-28,0.8,8.8E-12,0.,0.6)',
           'LKET': '2.3E-12*EXP(-170./temp)', 'LMVKMACR': S7MECH.K_LMVK_OH,
           'CH3CHO': '5.6E-12*EXP(270./temp)', 'C5H8': '2.54E-11*EXP(410./temp)',
           'HCHO': '9.52E-18*EXP(2.03*math.log(temp)+636./temp)'}
S7_K_O3 = {'LOLE': K_LOLE_O3_E, 'C5H8': '1.03E-14*EXP(-1995./temp)', 'C2H4': '9.1E-15*EXP(-2580./temp)'}
S7_K_NO3 = {'LOLE': K_LOLE_NO3_E, 'C5H8': '3.03E-12*EXP(-446./temp)', 'C2H4': '3.3E-12*EXP(-2880./temp)'}
S7_K_OH_WITH_ETHENE = S7MECH.K_LOLE_OH          # the S7 LOLE rate before the split (for the report)
S7_PROVISIONAL = {'LALK': 'MOZART C3H8 3 : BIGALK (C5H12) 6 ppb', 'LOLE': 'C3H6 1.5 : C4H8 0.5 ppb (ethene explicit)',
                  'LARO': 'MOZART TOLUENE', 'LKET': 'MOZART MEK', 'LMVKMACR': 'MVK 0.58 : MACR 0.42',
                  'CH3CHO': 'acetaldehyde (all aldehydes lumped)'}
# names of the provisional members as CINEI species (for the weight comparison)
PROV_MEMBERS = {'LALK': {'Propane': 3, 'n-Pentane': 6}, 'LOLE': {'Propene': 1.5, 'trans-2-Butene': 0.5},
                'LARO': {'Toluene': 1}}


# ================================================================================================
def load_profiles(exclude=UNASSIGNED):
    df = pd.read_csv(FRACTIONS)
    names = [str(s).strip() for s in df.iloc[:, 0]]
    F = df.iloc[:, 1:].to_numpy(float)
    assert F.shape == (82, 85)
    assert np.allclose(F.sum(0), 100, atol=0.05)
    prof = {}
    for sec, (a, b) in SECTOR_COLS_PKG.items():
        cols = [c for c in range(a, b) if c not in exclude]
        prof[sec] = F[:, cols].mean(1)
    return names, F, pd.DataFrame(prof, index=names)


def sector_totals():
    ds = xr.open_dataset(PRODUCT)
    lat, lon = ds.lat.values, ds.lon.values
    china = ds.province_id.values > 0
    out = {}
    for scope in ['national', 'NCP', 'PRD']:
        if scope == 'national':
            m = china
        else:
            la0, la1, lo0, lo1 = REGIONS[scope]
            m = ((lat[:, None] >= la0 - .125) & (lat[:, None] <= la1 + .125) &
                 (lon[None, :] >= lo0 - .125) & (lon[None, :] <= lo1 + .125))
        out[scope] = {s: float(ds[f'NMVOC_{s}'].values[m].sum()) * 1e3 for s in PRODUCT_SECTORS}  # kg/yr
    tot_all = {s: float(ds[f'NMVOC_{s}'].sum()) * 1e3 for s in PRODUCT_SECTORS}
    return out, tot_all


def mir_values(names):
    m = pd.read_csv(MIR_TABLE, sep=';')
    assert len(m) == 82
    vals = []
    for i, n in enumerate(names):
        r = m.iloc[i]
        assert str(r['SPECIE NAME']).strip().lower()[:6] == n.lower()[:6], (n, r['SPECIE NAME'])
        vals.append(float(str(r['MIR']).replace(',', '.')))
    return np.array(vals)


# ================================================================================================
def build_species_table(names, prof, nat_mass):
    """Phase 1 table + molecular weights (with class means for the unspecified rows)."""
    rows = []
    for i, (n, d) in enumerate(zip(names, SPECIES)):
        assert n.lower().replace(' ', '') == d['name'].lower().replace(' ', ''), (n, d['name'])
        rows.append(dict(index=i, species=n, cls=d['cls'], formula=formula_str(d['formula']),
                         mw=mw(d['formula']) if d['formula'] else np.nan))
    t = pd.DataFrame(rows)
    # class-mean molecular weight for "Other ..." rows: harmonic mass-weighted mean over the named
    # class members in the national profile (keeps moles = mass / MW consistent)
    for i, d in enumerate(SPECIES):
        if d['formula'] is None:
            cls = d['cls']
            sel = (t.cls == cls) & t.mw.notna() if cls != 'other' else t.mw.notna()
            m = nat_mass[sel.values]
            t.loc[i, 'mw'] = m.sum() / (m / t.mw[sel]).sum()
            t.loc[i, 'mw_note'] = f'class mean ({cls if cls != "other" else "all named species"})'
    return t


def rate_table(t, nat_mass):
    """k(T) callables per species and oxidant; analogue k_OH for species without a rate."""
    R = [rates_for(d) for d in SPECIES]
    src = []
    for i, r in enumerate(R):
        src.append({ox: (r[ox].source if r[ox] else '') for ox in r})
    # analogues (sensitivity only): structural neighbour or class mole-weighted mean
    by_name = {d['name']: i for i, d in enumerate(SPECIES)}
    ANALOG = {'Methylcyclopentane': ['Cyclohexane'],
              '2,3-DimethylPentane': ['2-Methylhexane', '3-Methylhexane'],
              '2,4-Dimethylpentane': ['2-Methylhexane', '3-Methylhexane'],
              '2,3,4-Trimethylpentane': ['n-Octane'], '2-Methylheptane': ['n-Octane'],
              '3-Methylheptane': ['n-Octane'],
              'm-Diethylbenzene': ['m-Ethyltoluene', 'p-Ethyltoluene'],
              'p-Diethylbenzene': ['m-Ethyltoluene', 'p-Ethyltoluene']}
    analog = {}
    for i, d in enumerate(SPECIES):
        if R[i]['OH'] is not None or d['name'] == 'tetrachloromethane':
            continue
        if d['name'] in ANALOG:
            analog[i] = ('species', [by_name[a] for a in ANALOG[d['name']]], None)
        else:
            cls = d['cls']
            mem = [j for j, e in enumerate(SPECIES) if (e['cls'] == cls or cls == 'other')
                   and not (cls == 'halocarbon' and e['s7'])
                   and R[j]['OH'] is not None and e['formula'] is not None]
            w = np.array([nat_mass[j] / t.mw[j] for j in mem])
            analog[i] = ('class', mem, w / w.sum())
    return R, src, analog


def kvec(R, ox, T, analog=None, use_analog=False):
    """k of every species at T (NaN = no rate); tetrachloromethane and missing O3/NO3 = 0."""
    k = np.zeros(82)
    for i, r in enumerate(R):
        if r[ox] is not None:
            k[i] = r[ox](T, M_AIR)
        elif ox == 'OH' and r['OH'] is None and SPECIES[i]['name'] != 'tetrachloromethane':
            k[i] = np.nan
    if use_analog:
        for i, (kind, mem, w) in analog.items():
            if ox == 'OH' or kind == 'species':
                kk = np.array([kvec_single(R, j, ox, T) for j in mem])
                k[i] = kk.mean() if w is None else float((kk * w).sum())
    return k


def kvec_single(R, j, ox, T):
    return R[j][ox](T, M_AIR) if R[j][ox] is not None else 0.


# ================================================================================================
def main():
    names, F, prof = load_profiles()
    _, _, prof_pkg = load_profiles(exclude=[22, 24, 28])            # package ranges incl. column 55
    totals, tot_all = sector_totals()
    nat_sec = totals['national']
    # species mass per scope [kg/yr]
    def species_mass(scope, P=prof):
        return sum(totals[scope][s] * P[PRODUCT_SECTORS[s]].values / 100. for s in PRODUCT_SECTORS)
    nat_mass = species_mass('national')
    t = build_species_table(names, prof, nat_mass)
    mir = mir_values(names)
    t['MIR'] = mir
    R, src, analog = rate_table(t, nat_mass)
    t['s7_target'] = [d['s7'] or 'not represented' for d in SPECIES]
    t['art_tracer'] = [d['art'] or '' for d in SPECIES]
    t['s7_category'] = ['S7 explicit' if (d['s7'] in S7_EXPLICIT and d['name'] in
                                          ('Formaldehyde', 'Acetaldehyde', 'Isoprene', 'Ethene'))
                        else 'S7 lump' if d['s7'] else 'not represented' for d in SPECIES]
    t['reason'] = [d['why'] for d in SPECIES]
    t['ambiguous'] = [d['amb'] for d in SPECIES]
    for ox in ('OH', 'O3', 'NO3'):
        t[f'k{ox}_298'] = kvec(R, ox, 298.)
        t[f'k{ox}_source'] = [s[ox] for s in src]
    t['kOH_analog_298'] = kvec(R, 'OH', 298., analog, True)
    t['analog_note'] = ['' if i not in analog else
                        ('structural analogue: ' + ' / '.join(SPECIES[j]['name'] for j in analog[i][1])
                         if analog[i][0] == 'species' else
                         f'class mole-weighted mean ({SPECIES[i]["cls"]})') for i in range(82)]
    t.loc[t.species == 'tetrachloromethane', 'kOH_source'] = 'no reaction in either file (k = 0)'
    t.loc[t.kOH_source == '', 'kOH_source'] = 'no rate available'
    for sec in PROFILE_SECTORS:
        t[f'mass_pct_{sec}'] = prof[sec].values
    t['mass_pct_national'] = nat_mass / nat_mass.sum() * 100
    t['mol_per_kg'] = 1000. / t.mw
    t['kOH298_x_mol_per_kg'] = t.kOH_298 * t.mol_per_kg

    # ---- species_map.csv (Phase 1) -------------------------------------------------------------
    cols = ['index', 'species', 'cls', 'formula', 'mw', 's7_target', 's7_category', 'art_tracer',
            'ambiguous', 'reason', 'kOH_298', 'kOH_source', 'kO3_298', 'kO3_source', 'kNO3_298',
            'kNO3_source', 'kOH_analog_298', 'analog_note', 'MIR', 'mass_pct_national',
            'mass_pct_transportation', 'mass_pct_energy', 'mass_pct_agriculture', 'mass_pct_industry']
    t[cols].to_csv(f'{ROOT}/species_map.csv', index=False, float_format='%.4g')

    # ---- Phase 2: lifetimes per species, region, period, window -------------------------------
    ox = pd.read_csv(f'{TAB}/oxidants_summary.csv')
    life = []
    for _, o in ox.iterrows():
        kk = {x: kvec(R, x, o['T']) for x in ('OH', 'O3', 'NO3')}
        ka = kvec(R, 'OH', o['T'], analog, True)
        for i in range(82):
            lOH = kk['OH'][i] * o.OH; lO3 = kk['O3'][i] * o.O3; lNO3 = kk['NO3'][i] * o.NO3
            lOHa = ka[i] * o.OH
            tot = lOH + lO3 + lNO3
            tota = lOHa + lO3 + lNO3
            life.append(dict(region=o.region, period=o.period, window=o.window, species=names[i],
                             tau_d=(1 / tot / DAY) if tot > 0 else np.inf if not np.isnan(tot) else np.nan,
                             tau_analog_d=(1 / tota / DAY) if tota > 0 else np.inf,
                             f_OH=lOH / tot if tot > 0 else np.nan, f_O3=lO3 / tot if tot > 0 else np.nan,
                             f_NO3=lNO3 / tot if tot > 0 else np.nan,
                             tau_OH_d=1 / lOH / DAY if lOH > 0 else np.inf,
                             kOH_T=kk['OH'][i], kOH_x_mol_per_kg=kk['OH'][i] * 1000 / t.mw[i]))
    life = pd.DataFrame(life)
    life.to_csv(f'{TAB}/lifetimes.csv', index=False, float_format='%.4g')
    # wide summary: 24-h lifetime per species, region x period
    w = life[life.window == '24h'].pivot_table(index='species', columns=['region', 'period'],
                                               values='tau_d', sort=False)
    w.columns = [f'tau24h_{a}_{b}_d' for a, b in w.columns]
    w.to_csv(f'{TAB}/lifetimes_24h_wide.csv', float_format='%.4g')

    # ---- Phase 3: budgets ---------------------------------------------------------------------
    ox24 = ox[ox.window == '24h'].set_index(['region', 'period'])
    budgets = []
    scopes = {'national': None, 'NCP': 'NCP', 'PRD': 'PRD'}
    for scope, reg in scopes.items():
        m = species_mass(scope)
        for per in PERIODS:
            for variant in ('rated', 'analogue'):
                if reg is None:     # national: mean oxidant levels and T of the three regions
                    o = ox24.xs(per, level='period')[['OH', 'O3', 'NO3', 'T']].mean()
                else:
                    o = ox24.loc[(reg, per)]
                kOH = kvec(R, 'OH', o['T'], analog, variant == 'analogue')
                kO3, kNO3 = kvec(R, 'O3', o['T']), kvec(R, 'NO3', o['T'])
                loss = kOH * o.OH + kO3 * o.O3 + kNO3 * o.NO3
                with np.errstate(divide='ignore', invalid='ignore'):
                    tau = np.where(loss > 0, 1 / loss / DAY, np.inf)
                tau = np.where(np.isnan(kOH), np.nan, tau)
                n = m / (t.mw.values / 1000.)                         # mol/yr
                react = np.nan_to_num(kOH) * n                        # OH reactivity, cm3 s-1 x mol/yr
                ofp = mir * m
                lc = np.array(['no rate' if np.isnan(x) else next(c for c, a, b in TCLASS if a <= x < b or (b == np.inf and x == np.inf))
                               for x in tau])
                W = {'mass': m, 'mole': n, 'OH_reactivity': react, 'MIR': ofp}
                for gname, gval in [('lifetime', lc), ('s7', t.s7_category.values),
                                    ('art', np.where(t.art_tracer.values != '', 'ART tracers', 'not in ART')),
                                    ('s7_x_lifetime', np.char.add(np.char.add(t.s7_category.values.astype(str), ' | '), lc))]:
                    for g in np.unique(gval):
                        sel = gval == g
                        row = dict(scope=scope, period=per, variant=variant, grouping=gname, group=g)
                        for wn, wv in W.items():
                            row[f'{wn}_pct'] = 100 * wv[sel].sum() / wv.sum()
                        budgets.append(row)
                for wn, wv in W.items():
                    budgets.append(dict(scope=scope, period=per, variant=variant, grouping='total',
                                        group=wn, **{f'{wn}_pct': 100.}, total=wv.sum()))
    B = pd.DataFrame(budgets)
    B.to_csv(f'{TAB}/budgets.csv', index=False, float_format='%.4g')

    # per-sector budget (national oxidants, July and January) by S7 category and ART
    sec_rows = []
    for per in PERIODS:
        o = ox24.xs(per, level='period')[['OH', 'O3', 'NO3', 'T']].mean()
        kOH = np.nan_to_num(kvec(R, 'OH', o['T']))
        for sec in PROFILE_SECTORS:
            m = prof[sec].values / 100.
            n = m / (t.mw.values / 1000.)
            react = kOH * n
            for gname, gval in [('s7', t.s7_category.values),
                                ('art', np.where(t.art_tracer.values != '', 'ART tracers', 'not in ART'))]:
                for g in np.unique(gval):
                    sel = gval == g
                    sec_rows.append(dict(period=per, sector=sec, grouping=gname, group=g,
                                         mass_pct=100 * m[sel].sum() / m.sum(),
                                         OH_reactivity_pct=100 * react[sel].sum() / react.sum(),
                                         MIR_pct=100 * (mir * m)[sel].sum() / (mir * m).sum()))
    pd.DataFrame(sec_rows).to_csv(f'{TAB}/budgets_by_sector.csv', index=False, float_format='%.4g')

    # ---- Phase 4: lump weights, k_rep, emission factors ---------------------------------------
    targets = S7_LUMPS + ['CH3CHO']                 # CH3CHO = acetaldehyde + all other aldehydes
    member = {L: [i for i, d in enumerate(SPECIES) if d['s7'] == L] for L in targets}
    kOH298 = kvec(R, 'OH', 298.)
    kOH298a = kvec(R, 'OH', 298., analog, True)
    nat_n = nat_mass / (t.mw.values / 1000.)
    lump_rows, weight_rows = [], []
    k_rep = {}
    for L in targets:
        mem = member[L]
        n = nat_n[mem]; k = kOH298[mem]; ka = kOH298a[mem]
        ok = ~np.isnan(k)
        k_mole = (n[ok] * k[ok]).sum() / n[ok].sum()
        k_mole_a = (n * ka).sum() / n.sum()
        kO3m = (n * kvec(R, 'O3', 298.)[mem]).sum() / n.sum()
        kNO3m = (n * kvec(R, 'NO3', 298.)[mem]).sum() / n.sum()
        k_rep[L] = k_mole_a if L != 'CH3CHO' else s7_k(S7_K_OH['CH3CHO'], 298.)
        k_s7 = s7_k(S7_K_OH[L], 298.)
        lump_rows.append(dict(lump=L, n_members=len(mem), members_without_rate=int((~ok).sum()),
                              mole_share_without_rate_pct=100 * n[~ok].sum() / n.sum(),
                              kOH_mole_weighted_rated=k_mole, kOH_mole_weighted_analogue=k_mole_a,
                              kOH_reactivity_weighted=(n * ka ** 2).sum() / (n * ka).sum(),
                              kOH_S7_current=k_s7, ratio_CINEI_to_S7=k_mole_a / k_s7,
                              kO3_mole_weighted=kO3m, kO3_S7_current=(s7_k(S7_K_O3[L], 298.) if L in S7_K_O3 else 0.),
                              kNO3_mole_weighted=kNO3m, kNO3_S7_current=(s7_k(S7_K_NO3[L], 298.) if L in S7_K_NO3 else 0.),
                              k_rep_used=k_rep[L], provisional_mix=S7_PROVISIONAL.get(L, '')))
        for j in mem:
            weight_rows.append(dict(lump=L, species=names[j], mole_frac_pct=100 * nat_n[j] / n.sum(),
                                    kOH_298=kOH298a[j], OH_react_frac_pct=100 * nat_n[j] * kOH298a[j] / (n * ka).sum(),
                                    analogue_rate=bool(np.isnan(kOH298[j]))))
    LT = pd.DataFrame(lump_rows)
    LT.to_csv(f'{TAB}/lump_rates.csv', index=False, float_format='%.4g')
    pd.DataFrame(weight_rows).sort_values(['lump', 'mole_frac_pct'], ascending=[True, False]) \
        .to_csv(f'{TAB}/lump_member_weights.csv', index=False, float_format='%.4g')
    # provisional vs CINEI mole weights of the provisional members
    prov = []
    for L, pm in PROV_MEMBERS.items():
        mem = member[L]; ntot = nat_n[mem].sum(); tot = sum(pm.values())
        for sname, x in pm.items():
            j = names.index(sname)
            prov.append(dict(lump=L, species=sname, provisional_mole_frac_pct=100 * x / tot,
                             cinei_mole_frac_pct=100 * nat_n[j] / ntot))
    pd.DataFrame(prov).to_csv(f'{TAB}/lump_weights_provisional_vs_cinei.csv', index=False, float_format='%.4g')

    # emission factors: mol of S7 species per kg sector NMVOC, both conventions, 298 K and T range
    ef = []
    T_cases = {'298K': 298.}
    for _, o in ox[ox.window == '24h'].iterrows():
        T_cases[f'{o.region}_{o.period}'] = o['T']
    for psec in list(PRODUCT_SECTORS) + ['NATIONAL_TOTAL']:
        if psec == 'NATIONAL_TOTAL':
            m = nat_mass / nat_mass.sum()
        else:
            m = prof[PRODUCT_SECTORS[psec]].values / 100.
        n = m / (t.mw.values / 1000.)                     # mol per kg sector NMVOC
        for L in ['HCHO', 'C5H8', 'C2H4'] + targets:
            mem = member.get(L) if L in member else [i for i, d in enumerate(SPECIES) if d['s7'] == L]
            row = dict(sector=psec, profile=PRODUCT_SECTORS.get(psec, 'mass-weighted national'),
                       s7_species=L, members=len(mem), mol_per_kg_mole=n[mem].sum())
            facs = {}
            for tc, T in T_cases.items():
                k = kvec(R, 'OH', T, analog, True)[mem]
                krep = (s7_k(S7_K_OH[L], T) if L in ('HCHO', 'C5H8', 'CH3CHO', 'C2H4') else
                        (nat_n[mem] * k).sum() / nat_n[mem].sum())
                facs[tc] = (n[mem] * k).sum() / krep
            row['mol_per_kg_react_298K'] = facs['298K']
            row['k_rep_298K'] = (s7_k(S7_K_OH[L], 298.) if L in ('HCHO', 'C5H8', 'CH3CHO', 'C2H4') else k_rep[L])
            # same convention with S7's own (provisional) rate constant as k_rep: conserves the OH reactivity
            # in the box model as long as S7 keeps its provisional constants (decision 2026-11-02)
            k298 = kvec(R, 'OH', 298., analog, True)[mem]
            row['k_S7_298K'] = s7_k(S7_K_OH[L], 298.)
            row['mol_per_kg_react_kS7'] = (n[mem] * k298).sum() / row['k_S7_298K']
            vals = np.array([v for kk, v in facs.items() if kk != '298K'])
            row['react_min_over_regions'] = vals.min(); row['react_max_over_regions'] = vals.max()
            row['react_max_dev_pct'] = 100 * np.max(np.abs(vals / facs['298K'] - 1)) if facs['298K'] else 0.
            row['ratio_react_to_mole'] = facs['298K'] / row['mol_per_kg_mole'] if row['mol_per_kg_mole'] else np.nan
            ef.append(row)
    EF = pd.DataFrame(ef)
    EF.to_csv(f'{ROOT}/s7_emission_factors.csv', index=False, float_format='%.5g')

    # ---- O3 / NO3 reactivity error of the lumps under the reactivity-weighted OH convention -------
    err = []
    kO3, kNO3 = kvec(R, 'O3', 298.), kvec(R, 'NO3', 298.)
    kOHa = kvec(R, 'OH', 298., analog, True)
    for L in ('LOLE', 'LARO'):
        mem = member[L]
        kO3_cinei = (nat_n[mem] * kO3[mem]).sum() / nat_n[mem].sum()
        kNO3_cinei = (nat_n[mem] * kNO3[mem]).sum() / nat_n[mem].sum()
        kO3_s7 = s7_k(S7_K_O3[L], 298.) if L in S7_K_O3 else 0.
        kNO3_s7 = s7_k(S7_K_NO3[L], 298.) if L in S7_K_NO3 else 0.
        for psec in list(PRODUCT_SECTORS) + ['NATIONAL_TOTAL']:
            m = nat_mass / nat_mass.sum() if psec == 'NATIONAL_TOTAL' else prof[PRODUCT_SECTORS[psec]].values / 100.
            n = (m / (t.mw.values / 1000.))[mem]
            true_o3, true_no3 = (n * kO3[mem]).sum(), (n * kNO3[mem]).sum()
            e_cinei = (n * kOHa[mem]).sum() / k_rep[L]
            e_s7 = (n * kOHa[mem]).sum() / s7_k(S7_K_OH[L], 298.)
            err.append(dict(lump=L, sector=psec, members_O3_react=true_o3, members_NO3_react=true_no3,
                            ratio_O3_krep_cinei=e_cinei * kO3_cinei / true_o3 if true_o3 else np.nan,
                            ratio_NO3_krep_cinei=e_cinei * kNO3_cinei / true_no3 if true_no3 else np.nan,
                            ratio_O3_krep_S7=e_s7 * kO3_s7 / true_o3 if true_o3 else np.nan,
                            ratio_NO3_krep_S7=e_s7 * kNO3_s7 / true_no3 if true_no3 else np.nan,
                            kO3_lump_cinei=kO3_cinei, kO3_lump_S7=kO3_s7, kNO3_lump_cinei=kNO3_cinei, kNO3_lump_S7=kNO3_s7))
    pd.DataFrame(err).to_csv(f'{TAB}/lump_o3_no3_error.csv', index=False, float_format='%.4g')
    # styrene: LARO (default) or LOLE
    sty = names.index('Styrene')
    srows = []
    for L, mem in (('LARO', member['LARO']), ('LARO', [i for i in member['LARO'] if i != sty]),
                   ('LOLE', member['LOLE']), ('LOLE', member['LOLE'] + [sty])):
        n = nat_n[mem]; k = kOHa[mem]
        srows.append(dict(lump=L, styrene_in=sty in mem, n_members=len(mem),
                          kOH_mole_weighted=(n * k).sum() / n.sum(), kOH_reactivity_weighted=(n * k * k).sum() / (n * k).sum(),
                          kO3_mole_weighted=(n * kO3[mem]).sum() / n.sum(), kNO3_mole_weighted=(n * kNO3[mem]).sum() / n.sum(),
                          styrene_mole_pct=100 * nat_n[sty] / n.sum() if sty in mem else 0.,
                          styrene_OH_react_pct=100 * nat_n[sty] * kOHa[sty] / (n * k).sum() if sty in mem else 0.))
    pd.DataFrame(srows).to_csv(f'{TAB}/styrene_sensitivity.csv', index=False, float_format='%.4g')
    # named species that still need a literature rate constant
    lit = t[t.analog_note.str.startswith('structural analogue')][['species', 'formula', 'mw', 's7_target', 'mass_pct_national', 'kOH_analog_298', 'analog_note']]
    lit.to_csv(f'{TAB}/literature_rates_wanted.csv', index=False, float_format='%.4g')

    # ---- Phase 0 records: unassigned columns, column-55 sensitivity, sector totals -------------
    rec = dict(sector_totals_kg_per_yr=totals, product_sector_totals_all_cells_kg_per_yr=tot_all)
    resind = sum(nat_sec[s] for s in nat_sec if PRODUCT_SECTORS[s] in ('industry', 'residential'))
    rec['col55_mass_share_pct_under_package_ranges'] = 100 * resind / 56 / sum(nat_sec.values())
    rec['cols_22_24_28_mass_share_pct'] = 0.0
    d55 = (prof['industry'] - prof_pkg['industry']).abs()
    rec['col55_exclusion_max_abs_change_in_industry_profile_pct_points'] = float(d55.max())
    rec['col55_exclusion_species_max_change'] = d55.idxmax()
    json.dump(rec, open(f'{TAB}/phase0_records.json', 'w'), indent=1)

    # ---- console summary ----------------------------------------------------------------------
    print('national sector totals [Mt/yr]:', {s: round(v / 1e9, 3) for s, v in nat_sec.items()})
    print('NCP:', round(sum(totals["NCP"].values()) / 1e9, 3), 'PRD:', round(sum(totals["PRD"].values()) / 1e9, 3))
    print(t.groupby('s7_category').size().to_dict(), 'ambiguous', int(t.ambiguous.sum()),
          'no rate', int(t.kOH_source.eq('no rate available').sum()))
    hb = B[(B.scope == 'national') & (B.variant == 'rated')]
    print(hb[hb.grouping.isin(['lifetime', 's7', 'art'])][['period', 'grouping', 'group', 'mass_pct', 'mole_pct',
                                                         'OH_reactivity_pct', 'MIR_pct']].to_string(index=False))
    print(LT[['lump', 'kOH_mole_weighted_analogue', 'kOH_S7_current', 'ratio_CINEI_to_S7',
              'kO3_mole_weighted', 'kO3_S7_current', 'kNO3_mole_weighted', 'kNO3_S7_current']].to_string(index=False))


if __name__ == '__main__':
    main()
