#!/usr/bin/env python3
"""Phase 5: variant S7c = S7 with CINEI-derived lump rate constants and reactivity-weighted scenario mixes.

  build_s7c.py gen   [S7c|S7c_oh|S7e]   write speciation/<variant>/mech/* , harness.json (, scenarios yaml)
  build_s7c.py build [S7c|S7c_oh|S7e]   gen + xmecca + KPP + gmake (same steps as stages/lib/run_stage.py build)
S7c_oh is a diagnostic sub-variant: only the three OH rate constants change (LOLE + O3/NO3 stay as S7).
S8 (round of 2026-11-02, third request): S7c (CINEI-derived lump constants; LARO refitted without styrene)
+ explicit held styrene (STYRENE, STYRENO2) + explicit benzaldehyde (BENZAL, its photolysis is the IUPAC-based
JVAL channel MOM uses) + a lumped unsaturated dicarbonyl LUDC from LAROO2 + NO with MOM's MALDIAL photolysis
and OH/O3 reactions. S8_nobzj = S8 with the benzaldehyde photolysis switched off (check 1a). Map "stage_s8".
S7e (decision of 2026-11-02): S7 with ethene as an explicit, held species C2H4 and LOLE = the remaining
provisional alkene mix (C3H6 1.5 : C4H8 0.5), all rate constants the provisional S7 member terms; used with
speciation/scenarios_cinei.yaml (species map "stage_e").

S7 itself is not touched: stages/lib/mech.py is imported read-only and its in-memory reaction table is
edited before write_stage() is called with an output directory under speciation/.

Changes relative to S7 (everything else identical):
  G4301 LALK + OH, G4401 LOLE + OH, G4701 LARO + OH : k = Arrhenius fit A exp(-E/T) to the CINEI
      national mole-weighted k_OH(T) of the lump members (fit 250-310 K, 1 atm; max error recorded);
  G4407 LOLE + O3, G4402 LOLE + NO3 : same for k_O3 and k_NO3 (products unchanged);
  scenario mixes: each scenario species (MOZART names) enters its lump with the factor
      k_i^MOM(298 K) / k_rep(298 K), so the initial (and held) OH reactivity of every lump equals that
      of the species MOM receives (reactivity-weighted convention, k_rep = mole-weighted CINEI k).
LKET, LMVKMACR and CH3CHO keep their S7 rates: they are mainly secondary in the box model, and their
CINEI emissions enter through the reactivity-weighted factors.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import copy, json, os, re, shutil, subprocess, sys, time
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'stages_lib'))
from common import ROOT, TAB                                      # noqa: E402  (speciation/scripts)
import analysis as A                                              # noqa: E402
import mech as M                                                  # noqa: E402  (read only)
from species_defs import SPECIES                                  # noqa: E402

CM = CINEI_WORK + '/caaba-mecca'
VARIANT = sys.argv[2] if len(sys.argv) > 2 else 'S7c'
assert VARIANT in ('S7c', 'S7c_oh', 'S7e', 'S8', 'S8_nobzj')
OUT = f'{ROOT}/{VARIANT}'
ENV = f'{CM}/env_caaba.sh'
CAABA = M.CAABA
TFIT = np.linspace(250., 310., 61)


def cinei_lump_k(exclude=()):
    """national mole weights of the S7 lump members and k(T) per oxidant (analogue rates included)"""
    names, F, prof = A.load_profiles()
    totals, _ = A.sector_totals()
    nat = sum(totals['national'][s] * prof[A.PRODUCT_SECTORS[s]].values / 100. for s in A.PRODUCT_SECTORS)
    t = A.build_species_table(names, prof, nat)
    R, src, analog = A.rate_table(t, nat)
    n = nat / (t.mw.values / 1000.)
    out = {}
    for L in ('LALK', 'LOLE', 'LARO'):
        # ethene stays inside LOLE in S7c/S8 (species_defs lists it as explicit since the S7e split)
        mem = [i for i, d in enumerate(SPECIES) if (d['s7'] == L or (L == 'LOLE' and d['s7'] == 'C2H4'))
               and d['name'] not in exclude]
        w = n[mem] / n[mem].sum()
        out[L] = {ox: np.array([(w * A.kvec(R, ox, T, analog, True)[mem]).sum() for T in TFIT])
                  for ox in ('OH', 'O3', 'NO3')}
    return out


def arrhenius_fit(k):
    """k(T) ~ A exp(-E/T); returns expression string, A, E, max relative error"""
    c = np.polyfit(1. / TFIT, np.log(k), 1)
    A_, E = float(np.exp(c[1])), float(-c[0])
    err = float(np.max(np.abs(A_ * np.exp(-E / TFIT) / k - 1)))
    return f'{A_:.4E}*EXP({-E:.1f}/temp)', A_, E, err


def mom_k298():
    """k_OH(298 K) of the species MOM receives for each scenario species (scenarios.yaml species_maps.mom)"""
    from kinetics import rates_for
    S = yaml.safe_load(open(f'{CM}/scenarios.yaml'))
    mmap = S['species_maps']['mom']

    def k(name):
        return rates_for(dict(mom=name, mcm=None, lit=None))['OH'](298., A.M_AIR)
    out = {}
    for sp in ('C3H8', 'C5H12', 'C2H4', 'C3H6', 'C4H8', 'TOLUENE'):
        tgt = mmap.get(sp, {sp: 1})
        out[sp] = sum(f * k(t) for t, f in tgt.items())
    return out


def gen_s7e():
    """S7 + explicit ethene: edit the in-memory reaction table of mech.py, then write_stage(7)"""
    os.makedirs(f'{OUT}/mech', exist_ok=True)
    M.LOLE_O3_MEMBERS.pop('C2H4')
    k_o3, p_o3, w_o3 = M._lole_o3()
    new = {'G4401': ('LOLE + OH = LOLEO2', '(1.5*k_3rd(temp,cair,8.0E-27,3.5,3.0E-11,0.,0.5)+0.5*5.4E-11)/2.'),
           'G4402': ('LOLE + NO3 = LOLEO2 + 0.2 LRONO2 + 0.8 NO2', '(1.5*4.6E-13*EXP(-1156./temp)+0.5*1.35E-14)/2.'),
           'G4407': (f'LOLE + O3 = {p_o3}', k_o3)}
    n = 0
    for r in M.R:
        if r['tag'] in new and r['s0'] <= 7 <= r['s1']:
            r['eq'], r['rate'] = new[r['tag']]
            r['note'] = 'S7e: provisional mix without ethene (C3H6 1.5 : C4H8 0.5)' + (
                '; flux weights (298 K) ' + ', '.join(f'{m} {w:.2f}' for m, w in w_o3.items()) if r['tag'] == 'G4407' else '')
            n += 1
    assert n == 3, n
    M.rx('G42002', 'C2H4 + OH = LOLEO2', 'k_3rd(temp,cair,1.0E-28,0.8,8.8E-12,0.,0.6)', 7,
         note='S7e: ethene explicit, MOZART term of the former LOLE mix; HOCH2CH2O2 represented by LOLEO2')
    M.rx('G42001', 'C2H4 + O3 = HCHO + 0.16 OH + 0.16 HO2 + 0.63 CO', '9.1E-15*EXP(-2580./temp)', 7,
         note='S7e: gas.eqn G42001 with CH2OOA decomposed (as in the former LOLE + O3)')
    M.rx('G42004', 'C2H4 + NO3 = LOLEO2 + 0.2 LRONO2 + 0.8 NO2', '3.3E-12*EXP(-2880./temp)', 7,
         note='S7e: MOZART term of the former LOLE + NO3; 20 % of N retained as LRONO2')
    M.rx('TESTEC2H4', 'O2 = C2H4 + O2', 'em_C2H4/C(ind_O2)', 7, note='VOC hold: re-inject')
    M.HELD_VOC.append('C2H4')
    meta = M.write_stage(7, f'{OUT}/mech')
    assert not M.check_n_balance(meta)
    meta['stage'] = VARIANT
    json.dump(meta, open(f'{OUT}/mech/mech.json', 'w'), indent=1)
    os.replace(f'{OUT}/mech/mecca_S7.ini', f'{OUT}/mech/mecca_{VARIANT}.ini')
    import importlib.util
    spec = importlib.util.spec_from_file_location('harness_common', f'{CM}/harness/common.py')
    HC = importlib.util.module_from_spec(spec); spec.loader.exec_module(HC)
    time.sleep(1.1)
    H = HC.stage_harness_json(OUT)
    H['species_map'] = 'stage_e'
    H['held'] = H['held'] + ['C2H4']
    json.dump(H, open(f'{OUT}/harness.json', 'w'), indent=0)
    rec = dict(lole_o3_products=p_o3, lole_o3_rate=k_o3, lole_o3_flux_weights=w_o3, changed=list(new),
               added=['G42002', 'G42001', 'G42004', 'TESTEC2H4'])
    json.dump(rec, open(f'{OUT}/s7e_changes.json', 'w'), indent=1)
    print(json.dumps(rec, indent=1))
    return rec


def add_s8():
    """S8 additions on top of the S7c rate changes (called from gen before write_stage)."""
    M.NEW_SPECIES['LUDC'] = ('4C + 4H + 2O', 'lumped unsaturated dicarbonyl from aromatic ring opening (butenedial-like)')
    M.RO2_SPECIES.append('STYRENO2'); M.RADICALS.append('STYRENO2')
    M.DILUTE += ['BENZAL', 'LUDC']
    # LAROO2 + NO: 0.6 of the 0.9 ketone co-product becomes the unsaturated dicarbonyl (MOM G47408a: TLBIPERO2 + NO
    # gives 0.2 C4MDIAL + 0.2 C5DICARB + 0.2 MALDIAL = 0.6 unsaturated dicarbonyls per NO reaction)
    n = 0
    for r in M.R:
        if r['tag'] in ('G4705', 'G4706') and r['s0'] <= 7 <= r['s1'] and 'LKET' in r['eq'] and 'LAROO2' in r['eq'].split('=')[0]:
            lhs, rhs = r['eq'].split('=')
            d = M.parse_side(rhs)
            k = d.pop('LKET')
            d['LUDC'] = k * 2. / 3.; d['LKET'] = k / 3.
            r['eq'] = lhs + '= ' + ' + '.join(f'{c:.4g} {sp}' for sp, c in d.items())
            r['note'] = (r['note'] + '; ' if r['note'] else '') + 'S8: 2/3 of the ketone co-product as LUDC (MOM TLBIPERO2 + NO: 0.6 unsaturated dicarbonyls)'
            n += 1
    assert n == 2, n
    # styrene (MOM G48404-G48415): phenylperoxy C6H5O2 represented by LAROO2, benzaldehyde explicit
    M.rx('G48406', 'STYRENE + OH = STYRENO2', '5.80E-11', 7, note='S8: gas.eqn G48406')
    M.rx('G48405', 'STYRENE + O3 = 0.545 HCHO + 0.28 LAROO2 + 0.56 CO + 0.36 OH + 0.28 HO2 + 0.545 BENZAL + 0.09 H2O2',
         '1.70E-17', 7, note='S8: gas.eqn G48405; C6H5O2 -> LAROO2; 0.1 benzene, acids, CO2 not carried')
    M.rx('G48404', 'STYRENE + NO3 = STYRENO2 + 0.2 LRONO2 + 0.8 NO2', '1.50E-12', 7,
         note='S8: gas.eqn G48404; nitrooxy-RO2 as STYRENO2, 20 % of N retained as LRONO2 (LOLE convention)')
    M.rx('G48413', 'STYRENO2 + NO = NO2 + HO2 + HCHO + BENZAL', 'KRO2NO', 7, note='S8: gas.eqn G48413 (no nitrate channel in MOM)')
    M.rx('G48412', 'STYRENO2 + HO2 = LROOH', 'k_RO2_HO2(temp,8)', 7, note='S8: gas.eqn G48412a; OH-forming channel not carried')
    M.rx('G48415', 'STYRENO2 = 0.6 HO2 + 0.8 HCHO + 0.8 BENZAL', 'k_RO2RO2*RO2sum', 7,
         note='S8: RO2 pool as for the other lumped RO2 (0.6 RO + 0.2 carbonyl + 0.2 alcohol)')
    M.rx('TESTESTYRENE', 'O2 = STYRENE + O2', 'em_STYRENE/C(ind_O2)', 7, note='VOC hold: re-inject')
    M.HELD_VOC.append('STYRENE')
    # benzaldehyde (MOM G47416/G47417/J47403): C6H5CO3 represented by CH3CO3 + LARO-type carbon not carried
    jb = '0.*jx(ip_BENZAL)' if VARIANT == 'S8_nobzj' else 'jx(ip_BENZAL)'
    M.rx('J47403', 'BENZAL + hv = HO2 + CO + LAROO2', jb, 7, lab='TrGJ',
         note='S8: gas.eqn J47403, JVAL benzaldehyde channel (IUPAC 2012 quantum yield 0.3); C6H5O2 -> LAROO2')
    M.rx('G47417', 'BENZAL + OH = CH3CO3', '5.9E-12*EXP(225./temp)', 7, note='S8: gas.eqn G47417; C6H5CO3 -> CH3CO3')
    # unsaturated dicarbonyl (MOM MALDIAL G44424/G44425/J44406); MALDIALCO3 -> CH3CO3 + GLYOX, MALDIALO2 -> LKETO2
    M.rx('J44406', 'LUDC + hv = 0.6 HO2 + 0.6 CH3CO3 + 0.6 GLYOX + 0.4 LKET', 'jx(ip_NO2)*0.14', 7, lab='TrGJ',
         note='S8: gas.eqn J44406 (butenedial): 0.6 HO2 + 0.6 acylperoxy, 0.4 furanone as LKET')
    M.rx('G44425', 'LUDC + OH = 0.83 CH3CO3 + 0.83 GLYOX + 0.17 LKETO2', '5.20E-11', 7, note='S8: gas.eqn G44425')
    M.rx('G44424', 'LUDC + O3 = 1.0675 GLYOX + 0.125 HCHO + 0.82 HO2 + 0.57 OH + 1.265 CO + 0.0675 H2O2', '2.00E-18', 7,
         note='S8: gas.eqn G44424; acids and CO2 not carried')


def gen():
    if VARIANT == 'S7e':
        return gen_s7e()
    os.makedirs(f'{OUT}/mech', exist_ok=True)
    K = cinei_lump_k(exclude=('Styrene',) if VARIANT.startswith('S8') else ())
    fits = {}
    new_rate = {}
    changes = [('G4301', 'LALK', 'OH'), ('G4401', 'LOLE', 'OH'), ('G4701', 'LARO', 'OH'),
               ('G4407', 'LOLE', 'O3'), ('G4402', 'LOLE', 'NO3')]
    if VARIANT == 'S7c_oh':
        changes = changes[:3]
    for tag, L, ox in changes:
        expr, A_, E, err = arrhenius_fit(K[L][ox])
        k298 = A_ * np.exp(-E / 298.)
        fits[tag] = dict(lump=L, oxidant=ox, expr=expr, A=A_, E_over_R=E, k298=k298, max_fit_err=err)
        new_rate[tag] = expr
    n_changed = 0
    for r in M.R:
        if r['tag'] in new_rate and r['s0'] <= 7 <= r['s1']:
            fits[r['tag']]['old'] = r['rate']
            r['rate'] = new_rate[r['tag']]
            r['note'] = (r['note'] + '; ' if r['note'] else '') + 'S7c: CINEI mole-weighted k (Arrhenius fit)'
            n_changed += 1
    assert n_changed == len(changes), n_changed
    if VARIANT.startswith('S8'):
        add_s8()
    meta = M.write_stage(7, f'{OUT}/mech')
    bad = M.check_n_balance(meta)
    assert not bad, bad
    meta['stage'] = VARIANT
    json.dump(meta, open(f'{OUT}/mech/mech.json', 'w'), indent=1)
    # ini: rename so that xmecca links do not collide with S7's ws_S7.ini
    os.replace(f'{OUT}/mech/mecca_S7.ini', f'{OUT}/mech/mecca_{VARIANT}.ini')
    # scenario file: scenarios.yaml + species map "stage_cinei" (reactivity-weighted)
    k_mom = mom_k298()
    lump_of = {'C3H8': 'LALK', 'C5H12': 'LALK', 'C2H4': 'LOLE', 'C3H6': 'LOLE', 'C4H8': 'LOLE',
               'TOLUENE': 'LARO'}
    tag_of = {'LALK': 'G4301', 'LOLE': 'G4401', 'LARO': 'G4701'}
    S = yaml.safe_load(open(f'{CM}/scenarios.yaml'))
    smap = copy.deepcopy(S['species_maps']['stage'])
    factors = {}
    for sp, L in lump_of.items():
        f = k_mom[sp] / fits[tag_of[L]]['k298']
        smap[sp] = {L: round(float(f), 4)}
        factors[sp] = dict(lump=L, k_MOM_298=k_mom[sp], k_rep_298=fits[tag_of[L]]['k298'], factor=f)
    S['species_maps']['stage_cinei'] = smap
    with open(f'{OUT}/scenarios_{VARIANT.lower()}.yaml', 'w') as fh:
        fh.write('# scenarios.yaml + species map "stage_cinei" for S7c (speciation/scripts/build_s7c.py)\n')
        yaml.safe_dump(S, fh, sort_keys=False, width=110)
    # harness.json (written after mech.json so that load_harness() does not regenerate it)
    import importlib.util                                   # harness/common.py (name clash with ours)
    spec = importlib.util.spec_from_file_location('harness_common', f'{CM}/harness/common.py')
    HC = importlib.util.module_from_spec(spec); spec.loader.exec_module(HC)
    time.sleep(1.1)
    H = HC.stage_harness_json(OUT)
    H['species_map'] = 'stage_s8' if VARIANT.startswith('S8') else 'stage_cinei'
    if VARIANT.startswith('S8'):
        H['held'] = H['held'] + ['STYRENE']
        H['ro2'] = H['ro2'] + ['STYRENO2']; H['radicals'] = H['radicals'] + ['STYRENO2']
    json.dump(H, open(f'{OUT}/harness.json', 'w'), indent=0)
    rec = dict(rate_changes=fits, scenario_factors=factors, fit_range_K=[250, 310])
    json.dump(rec, open(f'{OUT}/{VARIANT.lower()}_changes.json', 'w'), indent=1)
    for tag, f in fits.items():
        print(f"{tag} {f['lump']}+{f['oxidant']}: {f['expr']}  k298 {f['k298']:.3e}  fit err {100 * f['max_fit_err']:.1f} %"
              f"  (S7: {f['old']})")
    for sp, f in factors.items():
        print(f"{sp:8s} -> {f['factor']:.3f} {f['lump']}")
    return rec


def sh(cmd, log, cwd):
    with open(log, 'w') as f:
        return subprocess.run(['bash', '-c', f'source {ENV} >/dev/null 2>&1; {cmd}'], cwd=cwd,
                              stdout=f, stderr=subprocess.STDOUT).returncode


def build():
    gen()
    os.makedirs(f'{OUT}/build', exist_ok=True)
    link = f'{CAABA}/mecca/ini/ws_{VARIANT}.ini'
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(f'{OUT}/mech/mecca_{VARIANT}.ini', link)
    res = {}
    t0 = time.time()
    rc = sh(f'./xmecca ws_{VARIANT}', f'{OUT}/build/xmecca.log', f'{CAABA}/mecca')
    txt = open(f'{OUT}/build/xmecca.log', errors='replace').read()
    res['kpp_ok'] = rc == 0 and 'exit status from KPP is: 0' in txt
    res['xmecca_s'] = round(time.time() - t0, 1)
    if not res['kpp_ok']:
        json.dump(res, open(f'{OUT}/build/build.json', 'w'), indent=1); return res
    for f in ['mecca.eqn', 'mecca.spc']:
        shutil.copy(f'{CAABA}/mecca/{f}', f'{OUT}/build/{f}')
    t0 = time.time()
    rc = sh('gmake clean >/dev/null 2>&1; rm -f caaba.exe; gmake -j 8', f'{OUT}/build/gmake.log', CAABA)
    res['compile_ok'] = rc == 0 and os.path.exists(f'{CAABA}/caaba.exe')
    res['compile_s'] = round(time.time() - t0, 1)
    if res['compile_ok']:
        shutil.copy(f'{CAABA}/caaba.exe', f'{OUT}/build/caaba.exe')
    json.dump(res, open(f'{OUT}/build/build.json', 'w'), indent=1)
    print(res)
    return res


if __name__ == '__main__':
    {'gen': gen, 'build': build}[sys.argv[1]]()
