#!/usr/bin/env python3
"""Staged reduced tropospheric mechanism for CAABA/MECCA (S0..S5).

One reaction table; stage n = every reaction whose stage range contains n.
For each stage this writes (MECCA manual Sect. "Other chemistry mechanisms":
a static equation file selected with gaseqnfile/gasspcfile in an xmecca ini):
  stage.eqn  - #INLINE blocks + #EQUATIONS (rate expressions copied from the
               distribution's gas.eqn where the species is explicit there,
               lumped VOC rates from mozart.eqn, see S1_voc_selection.csv)
  stage.spc  - copy of the distribution's gas.spc + lumped species appended
  mecca_<stage>.ini - xmecca config
  mech.json  - stoichiometry / metadata used by the analysis scripts
The distribution's gas.eqn / gas.spc are only read, never modified.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import json, os, re, sys
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'harness'))
import setup_common     # shared run set-up: /STAGED/ namelist, heterogeneous uptake

CAABA = CINEI_WORK + '/caaba-mecca/src/caaba_4.6.0'
STAGES = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
STAGE_DIRS = {'S0': 'S0_core', 'S1': 'S1_voc', 'S2': 'S2_ro2prop', 'S3': 'S3_term',
              'S4': 'S4_pan_hono', 'S5': 'S5_night', 'S6': 'S6_ozonolysis',
              'S7': 'S7_dicarbonyl'}
MAXS = 7   # highest stage; a reaction with s1 = MAXS stays in all later stages

# --------------------------------------------------------------------------
# lumped species not in gas.spc (MECCA convention: lumped names start with L)
NEW_SPECIES = {
    'LALK':     ('4C + 10H',          'lumped alkanes C3+ (propane, C4+ alkanes), butane-like'),
    'LOLE':     ('3C + 6H',           'lumped alkenes (ethene, propene, butenes)'),
    'LARO':     ('7C + 8H',           'lumped aromatics (toluene, xylenes, benzene)'),
    'LKET':     ('4C + 8H + O',       'lumped ketones (MEK-like, also ACETOL, dicarbonyl ring-opening products)'),
    'LMVKMACR': ('4C + 6H + O',       'lumped MVK + MACR (isoprene first-generation carbonyls)'),
    'LALKO2':   ('4C + 9H + 2O',      'peroxy radical from LALK'),
    'LOLEO2':   ('3C + 7H + 3O',      'peroxy radical from LOLE'),
    'LAROO2':   ('7C + 9H + 5O',      'peroxy radical from LARO'),
    'LKETO2':   ('4C + 7H + 3O',      'peroxy radical from LKET'),
    'LMVKO2':   ('4C + 7H + 4O',      'peroxy radical from LMVKMACR'),
    'LROOH':    ('3C + 8H + 2O',      'lumped organic hydroperoxides (all RO2 except CH3O2) incl. peracids'),
    'LRONO2':   ('4C + 9H + 3O + N',  'lumped organic nitrates'),
}
# peroxy radicals (radical budget counts OH + HO2 + these)
RO2_SPECIES = ['CH3O2', 'LALKO2', 'LOLEO2', 'LAROO2', 'ISOPO2', 'CH3CO3', 'LKETO2', 'LMVKO2']
RADICALS = ['OH', 'HO2'] + RO2_SPECIES
# primary VOCs held at their initial value (re-injection each time step)
HELD_VOC = ['LALK', 'LOLE', 'LARO', 'C5H8']

# Lumped VOC + OH rates: mole-weighted means of the MOZART (reference) member
# expressions with the provisional polluted mix (ppb): C3H8 3, C5H12 6 |
# C2H4 4, C3H6 1.5, C4H8 0.5 | aromatics = MOZART TOLUENE | MVK:MACR = 0.58:0.42
# (MOZART ISOPO2+NO yields .32 MVK/.23 MACR). Kept as T/p-dependent expressions.
K_LALK_OH = '(3.*8.7E-12*EXP(-615./temp)+6.*3.5E-12)/9.'
K_LOLE_OH = ('(4.*k_3rd(temp,cair,1.0E-28,0.8,8.8E-12,0.,0.6)'
             '+1.5*k_3rd(temp,cair,8.0E-27,3.5,3.0E-11,0.,0.5)+0.5*5.4E-11)/6.')
K_LOLE_NO3 = '(4.*3.3E-12*EXP(-2880./temp)+1.5*4.6E-13*EXP(-1156./temp)+0.5*1.35E-14)/6.'
K_LMVK_OH = '0.58*4.13E-12*EXP(452./temp)+0.42*1.86E-11*EXP(175./temp)'

# organic nitrate yields alpha of RO2 + NO (S3+); documented in REPORT
ALPHA = {'LALKO2': 0.08, 'LOLEO2': 0.02, 'LAROO2': 0.08, 'ISOPO2': 0.10,
         'LKETO2': 0.04, 'LMVKO2': 0.08}
# RO2 + NO non-nitrate products (propagation channel, S2+)
RO2NO_PROD = {
    'LALKO2': 'NO2 + HO2 + 0.4 CH3CHO + 0.6 LKET',
    'LOLEO2': 'NO2 + HO2 + 1.4 HCHO + 0.6 CH3CHO',
    'LAROO2': 'NO2 + HO2 + 0.9 CH3CHO + 0.9 LKET',
    'ISOPO2': 'NO2 + HO2 + 0.6 HCHO + 0.55 LMVKMACR + 0.37 CH3CHO',
    'LKETO2': 'NO2 + CH3CO3 + CH3CHO',
    'LMVKO2': 'NO2 + 0.5 HO2 + 0.5 CH3CO3 + 0.5 HCHO + CH3CHO',
}
# S7: glyoxal / methylglyoxal split out of the CH3CHO lump (MOZART yields):
#  LAROO2: 0.9 CH3CHO = MOZART C716O2 + NO 0.45 GLYOX + 0.45 MGLYOX (G4702)
#  LMVKO2: 1.0 CH3CHO = MOZART MACRO2 + NO 0.25 MGLYOX + 0.53 HOCH2CHO + 0.22 ACETOL (G4411);
#          the glycolaldehyde + hydroxyacetone part stays in CH3CHO
RO2NO_PROD_S7 = dict(RO2NO_PROD,
    LAROO2='NO2 + HO2 + 0.45 GLYOX + 0.45 MGLYOX + 0.9 LKET',
    LMVKO2='NO2 + 0.5 HO2 + 0.5 CH3CO3 + 0.5 HCHO + 0.25 MGLYOX + 0.75 CH3CHO')


def ro2no_segments(r):
    """(first stage, last stage, RO2 + NO products) from S3 on"""
    if RO2NO_PROD_S7[r] == RO2NO_PROD[r]:
        return [(3, MAXS, RO2NO_PROD[r])]
    return [(3, 6, RO2NO_PROD[r]), (7, MAXS, RO2NO_PROD_S7[r])]


NC = {'LALKO2': 4, 'LOLEO2': 2, 'LAROO2': 7, 'ISOPO2': 5, 'LKETO2': 4, 'LMVKO2': 4}
TAGS = {'LALKO2': '43', 'LOLEO2': '44', 'LAROO2': '47', 'ISOPO2': '45', 'LKETO2': '46', 'LMVKO2': '48'}


def parse_side(s):
    d = {}
    for ch in s.split('+'):
        ch = ch.strip()
        if not ch or ch == 'hv':
            continue
        m = re.match(r'^([0-9.]+)\s+(\S+)$', ch)
        c, sp = (float(m.group(1)), m.group(2)) if m else (1.0, ch)
        d[sp] = d.get(sp, 0.0) + c
    return d


def scale_side(s, f):
    out = []
    for sp, c in parse_side(s).items():
        out.append(f'{c*f:.4g} {sp}')
    return ' + '.join(out)


R = []   # reaction table


def rx(tag, eq, rate, s0, s1=MAXS, lab='TrG', note=''):
    R.append(dict(tag=tag, eq=eq, rate=rate, s0=s0, s1=s1, lab=lab, note=note))


# ---------------------------- S0 core ------------------------------------
rx('J1001a', 'O3 + hv = O1D + O2', 'jx(ip_O1D)', 0, lab='TrGJ')
rx('J1001b', 'O3 + hv = O3P + O2', 'jx(ip_O3P)', 0, lab='TrGJ')
rx('J3101', 'NO2 + hv = NO + O3P', 'jx(ip_NO2)', 0, lab='TrGJ')
rx('J2101', 'H2O2 + hv = 2 OH', 'jx(ip_H2O2)', 0, lab='TrGJ')
rx('J3201', 'HNO3 + hv = NO2 + OH', 'jx(ip_HNO3)', 0, lab='TrGJ')
rx('J4101a', 'HCHO + hv = CO', 'jx(ip_COH2)', 0, lab='TrGJ', note='H2 not carried')
rx('J4101b', 'HCHO + hv = CO + 2 HO2', 'jx(ip_CHOH)', 0, lab='TrGJ', note='H + HCO -> 2 HO2 + CO')
rx('G1000', 'O2 + O1D = O3P + O2', '3.3E-11*EXP(55./temp)', 0)
rx('G3101', 'N2 + O1D = O3P + N2', '2.15E-11*EXP(110./temp)', 0)
rx('G1001', 'O2 + O3P = O3', '6.1E-34*((temp/300.)**(-2.4))*cair', 0)
rx('G2111', 'H2O + O1D = 2 OH', '1.63E-10*EXP(60./temp)', 0)
rx('G2104', 'OH + O3 = HO2 + O2', '1.7E-12*EXP(-940./temp)', 0)
rx('G2107', 'HO2 + O3 = OH + 2 O2', '1.E-14*EXP(-490./temp)', 0)
rx('G2110', 'HO2 + HO2 = H2O2 + O2', '3.0E-13*EXP(460./temp)', 0, 2,
   note='S0-S2: bimolecular term only (no p, H2O dependence)')
rx('G2110', 'HO2 + HO2 = H2O2 + O2', 'k_HO2_HO2', 3, MAXS,
   note='S3+: full JPL form with pressure and water-vapour dependence (gas.eqn)')
rx('G2112', 'H2O2 + OH = H2O + HO2', '1.8E-12', 0)
rx('G3103', 'NO + O3 = NO2 + O2', '3.0E-12*EXP(-1500./temp)', 0)
rx('G3201', 'NO + HO2 = NO2 + OH', '3.44E-12*EXP(260./temp)', 0)
rx('G3202', 'NO2 + OH = HNO3', 'k_NO2_OH', 0,
   note='JPL-19 termolecular k_3rd(1.8E-30,3.0,2.8E-11,0.0,0.6)')
rx('G4110', 'CO + OH = HO2 + CO2', '1.57E-13+cair*3.54E-33', 0)
rx('G4101', 'CH4 + OH = CH3O2 + H2O', '1.85E-20*EXP(2.82*LOG(temp)-987./temp)', 0)
rx('G4104', 'CH3O2 + NO = HCHO + HO2 + NO2', '2.3E-12*EXP(360./temp)', 0,
   note='CH3NO3 branch (~0.1 %) neglected')
rx('G4108', 'HCHO + OH = CO + H2O + HO2', '9.52E-18*EXP(2.03*LOG(temp)+636./temp)', 0)
# non-chemical source/sink terms (TEST tags skip xmecca balance checks)
rx('TESTE3000', 'O2 = NO + O2', 'em_NO/C(ind_O2)', 0, lab='TrG', note='NOx hold: re-inject NO')
rx('TESTD3000', 'HNO3 = Dummy', 'k_dep_fast', 0, note='deposition')
rx('TESTD2000', 'H2O2 = Dummy', 'k_dep_fast', 0, note='deposition')
rx('TESTD1000', 'O3 = Dummy', 'k_dep_O3', 0, note='deposition')

# ---------------------------- S1 VOC + OH --------------------------------
rx('G4301', 'LALK + OH = LALKO2 + H2O', K_LALK_OH, 1)
rx('G4401', 'LOLE + OH = LOLEO2', K_LOLE_OH, 1)
rx('G4701', 'LARO + OH = LAROO2', '1.7E-12*EXP(352./temp)', 1)
rx('G4501', 'C5H8 + OH = ISOPO2', '2.54E-11*EXP(410./temp)', 1)
rx('G4201', 'CH3CHO + OH = CH3CO3 + H2O', '5.6E-12*EXP(270./temp)', 1,
   note='CH3CHO represents all aldehydes/dicarbonyls (lumped carbonyl)')
rx('G4601', 'LKET + OH = LKETO2', '2.3E-12*EXP(-170./temp)', 1)
rx('G4801', 'LMVKMACR + OH = LMVKO2', K_LMVK_OH, 1)
for v in HELD_VOC:
    rx(f'TESTE{v}', f'O2 = {v} + O2', f'em_{v}/C(ind_O2)', 1, note='VOC hold: re-inject')

# ---------------------------- S2 RO2 propagation -------------------------
for r, prod in RO2NO_PROD.items():
    t = TAGS[r]
    rx(f'G{t}05', f'{r} + NO = {prod}', 'KRO2NO', 2, 2)
    a = ALPHA[r]
    for s0, s1, p in ro2no_segments(r):
        rx(f'G{t}05', f'{r} + NO = {scale_side(p, 1.0)}', f'(1.-{a})*KRO2NO', s0, s1,
           note=f'propagation channel, 1-alpha, alpha={a}')
    rx(f'G{t}05n', f'{r} + NO = LRONO2', f'{a}*KRO2NO', 3, MAXS, note=f'RONO2 branch alpha={a}')
rx('G4205', 'CH3CO3 + NO = NO2 + CH3O2 + CO2', '8.1E-12*EXP(270./temp)', 2)
rx('J4201', 'CH3CHO + hv = CH3O2 + HO2 + CO', 'jx(ip_CH3CHO)', 2, lab='TrGJ')
rx('J4601', 'LKET + hv = CH3CO3 + CH3CHO + HO2', 'jx(ip_CH3COCH3)', 2, lab='TrGJ',
   note='as MOZART MEK+hv; C2H5O2 short-cut to CH3CHO + HO2')
rx('J4801', 'LMVKMACR + hv = CH3CO3 + HCHO + HO2 + CO', '0.58*jx(ip_MVK)+0.42*jx(ip_MACR)', 2, lab='TrGJ')

# ---------------------------- S3 termination -----------------------------
rx('G2109', 'OH + HO2 = H2O + O2', '4.8E-11*EXP(250./temp)', 3)
rx('G4103a', 'CH3O2 + HO2 = CH3OOH + O2', '3.8E-13*EXP(780./temp)/(1.+1./498.*EXP(1160./temp))', 3)
rx('G4103b', 'CH3O2 + HO2 = HCHO + H2O + O2', '3.8E-13*EXP(780./temp)/(1.+498.*EXP(-1160./temp))', 3)
for r in RO2NO_PROD:
    rx(f'G{TAGS[r]}03', f'{r} + HO2 = LROOH', f'k_RO2_HO2(temp,{NC[r]})', 3)
rx('G4211', 'CH3CO3 + HO2 = 0.61 OH + 0.61 CH3O2 + 0.61 CO2 + 0.39 LROOH',
   '5.20E-13*EXP(980./temp)*1.507', 3, note='gas.eqn G42011a-c; peracid+acid lumped into LROOH, O3 channel dropped')
rx('J41000', 'CH3OOH + hv = HCHO + HO2 + OH', 'jx(ip_CH3OOH)', 3, lab='TrGJ')
rx('G4107', 'CH3OOH + OH = 0.6 CH3O2 + 0.4 HCHO + 0.4 OH + H2O', 'k_CH3OOH_OH', 3)
rx('J4901', 'LROOH + hv = OH + HO2 + CH3CHO', 'jx(ip_CH3OOH)', 3, lab='TrGJ')
rx('G4901', 'LROOH + OH = 0.5 LALKO2 + 0.5 CH3CHO + 0.5 OH', '3.8E-12*EXP(200./temp)', 3,
   note='MOZART generic ROOH + OH')
# RO2 + RO2 (MCM-style pool reactions, first order in RO2_i x RO2sum)
rx('G4106a', 'CH3O2 = HCHO + HO2', '7.4E-13*EXP(-520./temp)*RO2sum*2.', 3)
rx('G4106b', 'CH3O2 = 0.5 HCHO', '(k_CH3O2-7.4E-13*EXP(-520./temp))*RO2sum*2.', 3,
   note='0.5 CH3OH not carried')
rx('G4206', 'CH3CO3 = 0.9 CH3O2 + 0.9 CO2', 'k_RO2RCO3*RO2sum', 3, note='0.1 acid not carried')
for r in RO2NO_PROD:
    for s0, s1, prod in ro2no_segments(r):
        d = parse_side(prod); d.pop('NO2')
        out = []
        for sp, c in d.items():
            f = 0.6 if sp in ('HO2', 'CH3CO3') else 0.8
            out.append(f'{c*f:.4g} {sp}')
        rx(f'G{TAGS[r]}06', f'{r} = ' + ' + '.join(out), 'k_RO2RO2*RO2sum', s0, s1,
           note='0.6 RO (-> HO2 + carbonyl) + 0.2 carbonyl + 0.2 alcohol (not carried)')
rx('G4902', 'LRONO2 + OH = NO2 + LKET', '2.0E-12', 3, note='provisional lumped value')
rx('J4902', 'LRONO2 + hv = NO2 + HO2 + LKET', 'jx(ip_C2H5NO3)', 3, lab='TrGJ')
rx('TESTD4900', 'LROOH = Dummy', 'k_dep_slow', 3, note='deposition')
rx('TESTD4100', 'CH3OOH = Dummy', 'k_dep_slow', 3, note='deposition')
rx('TESTD4901', 'LRONO2 = Dummy', 'k_dep_slow', 3, note='deposition')

# ---------------------------- S4 PAN, HONO --------------------------------
rx('G4213', 'CH3CO3 + NO2 = PAN', 'k_CH3CO3_NO2', 4)
rx('G4221', 'PAN = CH3CO3 + NO2', 'k_PAN_M', 4)
rx('J4221', 'PAN + hv = CH3CO3 + NO2', 'jx(ip_PAN)', 4, lab='TrGJ')
rx('G3200', 'NO + OH = HONO', 'k_3rd(temp,cair,7.0E-31,2.6,3.6E-11,0.1,0.6)', 4)
rx('J3200', 'HONO + hv = NO + OH', 'jx(ip_HONO)', 4, lab='TrGJ')
rx('G3205', 'HONO + OH = NO2 + H2O', '3.0E-12*EXP(250./temp)', 4)

# ---------------------------- S5 night ------------------------------------
rx('G3106', 'NO2 + O3 = NO3 + O2', '1.2E-13*EXP(-2450./temp)', 5)
rx('G3109', 'NO3 + NO2 = N2O5', 'k_NO3_NO2', 5)
rx('G3110', 'N2O5 = NO2 + NO3', 'k_NO3_NO2/(5.8E-27*EXP(10840./temp))', 5)
rx('J3103a', 'NO3 + hv = NO2 + O3P', 'jx(ip_NO2O)', 5, lab='TrGJ')
rx('J3103b', 'NO3 + hv = NO + O2', 'jx(ip_NOO2)', 5, lab='TrGJ')
rx('G3108', 'NO3 + NO = 2 NO2', '1.7E-11*EXP(125./temp)', 5)
rx('G4402', 'LOLE + NO3 = LOLEO2 + 0.2 LRONO2 + 0.8 NO2', K_LOLE_NO3, 5,
   note='nitrooxy-RO2 represented as LOLEO2; 20 % of N retained as LRONO2')
rx('G4502', 'C5H8 + NO3 = ISOPO2 + 0.65 LRONO2 + 0.35 NO2', '3.03E-12*EXP(-446./temp)', 5,
   note='nitrooxy-RO2 represented as ISOPO2; 65 % of N retained as LRONO2')
rx(*setup_common.HET_N2O5[:3], 5, lab='TrHet', note=setup_common.HET_N2O5[3])

# ---------------------------- S6 ozonolysis --------------------------------
# Rates and products from the distribution's gas.eqn (MOM).  Explicit species are
# mapped onto stage species: MACR/MVK -> LMVKMACR, C3H6 -> LOLE, CH3CO -> CH3CO3,
# CH3 -> CH3O2, HCOCH2O2 -> LOLEO2, CH3COCH2O2 -> LKETO2, CH3CHOHOOH -> LROOH,
# CH2OOA (G4158 KDEC) -> .16 OH + .16 HO2 + .63 CO.  Not carried: stabilised
# Criegee CH2OO, CH3OH, CH2CO, MACO2H, LCARBON, acetone (tau_OH > 30 d).
_CI = {'OH': .16, 'HO2': .16, 'CO': .63}          # CH2OOA decomposition (G4158)
LOLE_O3_MEMBERS = {   # member: (A, -E/R, polluted mix ppb, products per molecule)
    'C2H4': (9.1E-15, -2580., 4.0, {'HCHO': 1., **_CI}),                       # G42001
    'C3H6': (5.5E-15, -1880., 1.5, {                                            # G43001a/b
        'HCHO': .57, 'LROOH': .57 * .16, 'OH': .57 * .5 + .43 * .16, 'LOLEO2': .57 * .5,
        'CO': .57 * .09 + .43 * .63, 'CH3CHO': .43, 'HO2': .43 * .16}),
    'MEPROPENE': (2.7E-15, -1630., 0.5, {                                       # G44088a/b, C4H8 member
        'OH': .67 + .33 * .16, 'HO2': .33 * .16, 'HCHO': .67, 'LKETO2': .67, 'CO': .33 * .63}),
}


def _lole_o3():
    """mole-weighted k (T expression) and flux-weighted (298 K) products of LOLE + O3"""
    import math
    ntot = sum(v[2] for v in LOLE_O3_MEMBERS.values())
    k = '(' + '+'.join(f'{v[2]}*{v[0]:.2E}*EXP({v[1]:.0f}./temp)' for v in LOLE_O3_MEMBERS.values()) + f')/{ntot}'
    flux = {m: v[2] * v[0] * math.exp(v[1] / 298.) for m, v in LOLE_O3_MEMBERS.items()}
    ftot = sum(flux.values()); prod = {}
    for m, v in LOLE_O3_MEMBERS.items():
        for sp, y in v[3].items():
            prod[sp] = prod.get(sp, 0.) + y * flux[m] / ftot
    return k, ' + '.join(f'{y:.3f} {sp}' for sp, y in prod.items()), {m: f / ftot for m, f in flux.items()}


K_LOLE_O3, P_LOLE_O3, W_LOLE_O3 = _lole_o3()
rx('G4407', f'LOLE + O3 = {P_LOLE_O3}', K_LOLE_O3, 6,
   note='flux weights (298 K) ' + ', '.join(f'{m} {w:.2f}' for m, w in W_LOLE_O3.items()))
rx('G4507', 'C5H8 + O3 = 0.595 LMVKMACR + 0.78 HCHO + 0.1275 LOLE + 0.1575 CH3CO3 + 0.051 CH3O2 + '
   '0.2625 HO2 + 0.27 OH + 0.095 H2O2 + 0.54 CO', '1.03E-14*EXP(-1995./temp)', 6,
   note='gas.eqn G45000 (MOM); 0.11 CH2OO, MACO2H, LCARBON not carried')


# ---------------------------- S7 dicarbonyls --------------------------------
# rates from gas.eqn (MOM); HCOCO -> 2 CO + HO2 (G42038a channel), CH3CO -> CH3CO3, CH3 -> CH3O2.
# NO3 + GLYOX/MGLYOX (KNO3AL) not included, as for the other aldehydes.
rx('G42036', 'GLYOX + OH = HO2 + 2 CO', '3.1E-12*EXP(340./temp)', 7, note='gas.eqn G42036, HCOCO decomposed')
rx('G43017', 'MGLYOX + OH = 0.6 CH3CO3 + 0.4 CH3O2 + 1.4 CO', '1.9E-12*EXP(575./temp)', 7, note='gas.eqn G43017')
rx('J42008', 'GLYOX + hv = 2 CO + 2 HO2', 'jx(ip_GLYOX)', 7, lab='TrGJ', note='gas.eqn J42008')
rx('J43003', 'MGLYOX + hv = CH3CO3 + CO + HO2', 'jx(ip_MGLYOX)', 7, lab='TrGJ', note='gas.eqn J43003')


# exchange with background air ("dilution", k_dil, all stages): stable secondary species
# relax to zero, O3 relaxes to its initial (background) value. Added after S2 showed
# O3 ~700 ppb / HCHO ~24 ppb when precursors are held without any ventilation.
DILUTE = ['O3', 'H2O2', 'HNO3', 'HCHO', 'CH3CHO', 'LKET', 'LMVKMACR', 'CH3OOH', 'LROOH',
          'LRONO2', 'PAN', 'HONO', 'GLYOX', 'MGLYOX']


def stage_reactions(n):
    rx_n = [r for r in R if r['s0'] <= n <= r['s1']]
    spc = species_of(rx_n)
    for i, s in enumerate(DILUTE):
        if s in spc:
            rx_n.append(dict(tag=f'TESTDX{i:02d}', eq=f'{s} = Dummy', rate='k_dil', s0=n, s1=n,
                             lab='TrG', note='dilution / exchange with background air'))
    if 'HONO' in spc:      # common set-up: heterogeneous NO2 -> HONO (k = 0 unless l_het_hono)
        t, e, k, note = setup_common.HET_HONO
        rx_n.append(dict(tag=t, eq=e, rate=k, s0=n, s1=n, lab='TrHet', note=note))
    rx_n.append(dict(tag='TESTEO3BG', eq='O2 = O3 + O2', rate='k_dil*tgt_O3/C(ind_O2)', s0=n, s1=n,
                     lab='TrG', note='O3 entrained from background (= initial O3)'))
    return rx_n


def species_of(rxns):
    sp = set()
    for r in rxns:
        lhs, rhs = r['eq'].split('=')
        sp |= set(parse_side(lhs)) | set(parse_side(rhs))
    return sp


def inline_blocks(n, spc):
    ro2 = [s for s in RO2_SPECIES if s in spc]
    held = [v for v in HELD_VOC if v in spc]
    g = ['#INLINE F90_GLOBAL',
         '  ! staged reduced mechanism (stages/lib/mech.py), stage S%d' % n,
         '  REAL(dp) :: k_HO2_HO2, k_NO2_OH, k_NO3_NO2, k_CH3OOH_OH, k_CH3CO3_NO2, k_PAN_M',
         '  REAL(dp) :: KRO2NO, k_CH3O2, k_RO2RCO3, k_RO2RO2, RO2sum',
         '  REAL(dp) :: em_NO, tgt_NOx, tgt_O3' + ''.join(f', em_{v}, tgt_{v}' for v in HELD_VOC),
         '  INTEGER  :: ios_stg',
         '  LOGICAL  :: l_stg_init = .FALSE.',
         '  ! run-time parameters, namelist /STAGED/ in file staged.nml (harness/setup_common.py)',
         *setup_common.global_lines(),
         '#ENDINLINE', '']
    c = ['#INLINE F90_RCONST',
         '  IF (.NOT. l_stg_init) THEN',
         "    OPEN(77, FILE='staged.nml', STATUS='OLD', IOSTAT=ios_stg)",
         '    IF (ios_stg == 0) THEN',
         '      READ(77, NML=STAGED, IOSTAT=ios_stg)',
         "      IF (ios_stg /= 0) STOP 'STAGED: error reading namelist in staged.nml'",
         '      CLOSE(77)',
         '    ELSE',
         "      PRINT *, 'STAGED: no staged.nml, using defaults'",
         '    ENDIF',
         '    tgt_NOx = C(ind_NO) + C(ind_NO2)',
         '    tgt_O3  = C(ind_O3)']
    c += [f'    tgt_{v} = C(ind_{v})' for v in held]
    c += ["    WRITE(*,'(A,2L2,4ES11.3)') ' STAGED: hold_nox/voc, dt, gamma, sa, NOx target: ', &",
          '      l_hold_nox, l_hold_voc, dt_hold, gamma_N2O5, sa_aer, tgt_NOx',
          '    l_stg_init = .TRUE.',
          '  ENDIF',
          '  em_NO = 0._dp',
          '  IF (l_hold_nox) em_NO = MAX(0._dp, tgt_NOx - C(ind_NO) - C(ind_NO2)) / dt_hold']
    for v in held:
        c += [f'  em_{v} = 0._dp',
              f'  IF (l_hold_voc) em_{v} = MAX(0._dp, tgt_{v} - C(ind_{v})) / dt_hold']
    c += ['  k_HO2_HO2 = (3.0E-13*EXP(460./temp)+2.1E-33*EXP(920./temp)*cair)* &',
          '              (1.+1.4E-21*EXP(2200./temp)*C(ind_H2O))   ! gas.eqn',
          '  k_NO2_OH  = k_3rd(temp,cair,1.8E-30,3.0,2.8E-11,0.0,0.6) ! JPL-19 termolecular',
          '  k_NO3_NO2 = k_3rd(temp,cair,2.4E-30,3.0,1.6E-12,-0.1,0.6) ! gas.eqn (JPL)',
          '  k_CH3OOH_OH  = 5.3E-12*EXP(190./temp)                   ! gas.eqn',
          '  k_CH3CO3_NO2 = k_3rd(temp,cair,7.3E-29,4.1,9.5E-12,1.6,0.6) ! gas.eqn',
          '  k_PAN_M      = k_CH3CO3_NO2/(9.0E-29*EXP(14000./temp))  ! gas.eqn',
          '  KRO2NO    = 2.54E-12*EXP(360./temp)                      ! MCM generic RO2+NO',
          '  k_CH3O2   = 1.03E-13*EXP(365./temp)                      ! gas.eqn CH3O2 self',
          '  k_RO2RCO3 = 2.*2.E-12*EXP(500./temp)                     ! gas.eqn RCO3 + RO2 pool',
          '  k_RO2RO2  = 1.0E-12                                      ! generic lumped RO2 + RO2 pool (provisional)',
          *setup_common.rconst_lines(),
          '  RO2sum = 0._dp']
    c += [f'  RO2sum = RO2sum + C(ind_{s})' for s in ro2]
    c += ['#ENDINLINE', '']
    return '\n'.join(g + c)


def write_stage(n, outdir):
    rx_n = stage_reactions(n)
    spc = species_of(rx_n)
    tags = [r['tag'] for r in rx_n]
    assert len(tags) == len(set(tags)), 'duplicate tags'
    os.makedirs(outdir, exist_ok=True)
    name = f'S{n}'
    lines = [f'// {name} staged reduced tropospheric mechanism -- generated by stages/lib/mech.py',
             '// DO NOT EDIT: edit mech.py and regenerate', '']
    lines.append(inline_blocks(n, spc))
    lines.append('#EQUATIONS')
    for r in rx_n:
        note = f" // {r['note']}" if r['note'] else ''
        lines.append(f"<{r['tag']}> {r['eq']} : {{%{r['lab']}}} {r['rate']};{note}")
    open(f'{outdir}/stage.eqn', 'w').write('\n'.join(lines) + '\n')
    # species file: distribution gas.spc + appended lumped species
    base = open(f'{CAABA}/mecca/gas.spc', encoding='utf-8').read()
    add = ['', '{----- lumped species of the staged mechanism (stages/lib/mech.py) -----}']
    for s, (comp, desc) in NEW_SPECIES.items():
        add.append(f'{s:15s} = {comp:20s}; {{@{s}}} {{{desc}}}')
    open(f'{outdir}/stage.spc', 'w', encoding='utf-8').write(base + '\n'.join(add) + '\n')
    ini = f"""# xmecca config for stage {name} (generated by stages/lib/mech.py)
[xmecca]
gasspcfile         = {outdir}/stage.spc
gaseqnfile         = {outdir}/stage.eqn
setfixlist         = CO2; O2; N2; CO; CH4; Dummy;
ignoremassbalance  = True   # lumped species: carbon not conserved; N checked by check_n_balance()
ignorecarboncount  = True
ignoresectionerror = True
ignoremissingref   = True
rxnrates           = y
latex              = n
graphviz           = n
"""
    open(f'{outdir}/mecca_{name}.ini', 'w').write(ini)
    # metadata for analysis
    comp = composition()
    meta = dict(stage=name, reactions=[], species=sorted(spc),
                radicals=[s for s in RADICALS if s in spc], ro2=[s for s in RO2_SPECIES if s in spc],
                fixed=['CO2', 'O2', 'N2', 'CO', 'CH4', 'Dummy'],
                nN={s: comp.get(s, {}).get('N', 0) for s in spc})
    for r in rx_n:
        lhs, rhs = r['eq'].split('=')
        meta['reactions'].append(dict(tag=r['tag'], eq=r['eq'], rate=r['rate'], note=r['note'],
                                      reac=parse_side(lhs), prod=parse_side(rhs)))
    json.dump(meta, open(f'{outdir}/mech.json', 'w'), indent=1)
    return meta


def composition():
    comp = {}
    txt = open(f'{CAABA}/mecca/gas.spc', encoding='utf-8').read().splitlines()
    txt += [f'{s} = {c};' for s, (c, d) in NEW_SPECIES.items()]
    for line in txt:
        m = re.match(r'^\s*([A-Za-z0-9_]+)\s*=\s*([^;]+);', line)
        if m:
            d = {}
            for ch in m.group(2).replace(' ', '').split('+'):
                mm = re.match(r'([0-9.]*)([A-Za-z]+)', ch)
                if mm:
                    d[mm.group(2)] = float(mm.group(1) or 1)
            comp[m.group(1)] = d
    return comp


def check_n_balance(meta):
    """N must be conserved by every chemical reaction (TEST* = source/sink terms)."""
    bad = []
    nN = meta['nN']
    for r in meta['reactions']:
        if r['tag'].startswith('TEST'):
            continue
        dn = sum(c * nN.get(s, 0) for s, c in r['prod'].items()) - \
             sum(c * nN.get(s, 0) for s, c in r['reac'].items())
        if abs(dn) > 1e-9:
            bad.append((r['tag'], r['eq'], dn))
    return bad


if __name__ == '__main__':
    root = CINEI_WORK + '/caaba-mecca/stages'
    for n in range(MAXS + 1):
        s = f'S{n}'
        meta = write_stage(n, f'{root}/{STAGE_DIRS[s]}/mech')
        nchem = len([x for x in meta['species'] if x not in ('O2', 'N2', 'CO2', 'Dummy')])
        print(f"{s}: {len(meta['reactions'])} reactions, {nchem} chemical species; N-balance errors: {check_n_balance(meta)}")
