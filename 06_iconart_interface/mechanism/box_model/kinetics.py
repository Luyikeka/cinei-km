"""Rate constants k_OH, k_O3, k_NO3 (T-dependent) from MOM gas.eqn and MCM v3.3.1 (caaba_4.6.0).

The equation files are parsed as text; every reaction whose left-hand side is exactly
{species, oxidant} (any order, "{+M}" ignored) is collected and its channels summed. Rate
expressions are translated from Fortran to Python and evaluated at (T, M). The MCM inline rate
coefficients (KMT15, KMT16, KNO3AL, ...) are obtained by executing the F90_RCONST block of
mcm_3.3.1.eqn; the MECCA functions k_3rd and k_3rd_iupac are re-implemented from
mecca/kpp/util/UserRateLaws.f90 and messy_main_tools_kinetics.f90.
"""
import math
import re

from common import MOM_EQN, MCM_EQN

OXIDANTS = ('OH', 'O3', 'NO3')


def k_3rd(temp, cair, k0_300K, n, kinf_300K, m, fc):
    z = 300. / temp
    k0 = k0_300K * z ** n * cair
    kinf = kinf_300K * z ** m
    r = k0 / kinf
    return k0 / (1. + r) * fc ** (1. / (1. + math.log10(r) ** 2))


def k_3rd_iupac(temp, cair, k0_300K, n, kinf_300K, m, fc):
    z = 300. / temp
    k0 = k0_300K * z ** n * cair
    kinf = kinf_300K * z ** m
    r = k0 / kinf
    nu = 0.75 - 1.27 * math.log10(fc)
    return k0 / (1. + r) * fc ** (1. / (1. + (math.log10(r) / nu) ** 2))


def k_arr(k_298, tdep, temp):
    return k_298 * math.exp(tdep * (1. / temp - 1. / 298.15))


def fortran_to_py(expr):
    e = re.sub(r'\{[^}]*\}', '', expr)                       # MECCA uncertainty / comment braces
    e = re.sub(r'(\d)[dD]([+-]?\d)', r'\1e\2', e)
    e = re.sub(r'(\d)[dD]0\b', r'\1', e)
    e = re.sub(r'\bEXP\(', 'exp(', e, flags=re.I)
    e = re.sub(r'\bLOG10\(', 'log10(', e, flags=re.I)
    e = re.sub(r'\bLOG\(', 'log(', e, flags=re.I)
    e = re.sub(r'\bSQRT\(', 'sqrt(', e, flags=re.I)
    e = re.sub(r'\bC\(ind_(\w+)\)', r'\1', e, flags=re.I)
    e = e.replace('TEMP', 'temp').replace('_dp', '')
    return e.strip()


def parse_eqn(path):
    """list of (tag, set of reactants, rate expression, source line)"""
    out = []
    for line in open(path, encoding='utf-8', errors='replace'):
        m = re.match(r'^<([^>]+)>\s*([^=]+)=([^:]*):\s*\{%[^}]*\}\s*([^;]+);', line)
        if not m:
            continue
        lhs = re.sub(r'\{[^}]*\}', '', m.group(2))
        reac = [s.strip() for s in lhs.split('+') if s.strip()]
        out.append((m.group(1), reac, m.group(4).strip(), line.rstrip()))
    return out


def rconst_env(path):
    """execute the F90_RCONST block of an equation file; returns a function (T, M) -> dict"""
    txt = open(path, encoding='utf-8', errors='replace').read()
    blk = txt.split('#INLINE F90_RCONST', 1)[1].split('#ENDINLINE', 1)[0]
    lines, cur = [], ''
    for l in blk.splitlines():
        l = l.split('!')[0].rstrip()
        cont = l.endswith('&')
        cur += ' ' + l.rstrip('&').strip()
        if cont:
            continue
        l, cur = cur.strip(), ''
        if not l or l.upper().startswith('IF') or '=' not in l:
            continue
        lines.append(fortran_to_py(l))

    cache = {}

    def env(temp, M):
        key = (round(float(temp), 6), round(float(M), -12))
        if key in cache:
            return dict(cache[key])
        d = dict(temp=temp, M=M, cair=M, press=1.013e5, O2=0.2095 * M, N2=0.7808 * M, H2O=0.01 * M,
                 RO2=0., exp=math.exp, log=math.log, log10=math.log10, sqrt=math.sqrt, MAX=max,
                 k_3rd=k_3rd, k_3rd_iupac=k_3rd_iupac, _dp='')
        for l in lines:
            try:
                exec(l, {}, d)
            except Exception:
                pass                                          # lines needing NO, HO2, ... (not used)
        cache[key] = d
        return dict(d)
    return env


_MCM_ENV = rconst_env(MCM_EQN)
_MOM_ENV = rconst_env(MOM_EQN)
_MOM = parse_eqn(MOM_EQN)
_MCM = parse_eqn(MCM_EQN)


def reactions(db, species, ox):
    return [r for r in db if sorted(r[1]) == sorted([species, ox])]


_CODE = {}


def eval_rate(expr, temp, M, mcm=False):
    d = _MCM_ENV(temp, M) if mcm else _MOM_ENV(temp, M)
    d.update(k_3rd=k_3rd, k_3rd_iupac=k_3rd_iupac, k_arr=k_arr)
    if expr not in _CODE:
        _CODE[expr] = compile(fortran_to_py(expr), '<rate>', 'eval')
    return float(eval(_CODE[expr], {}, d))


class Rate:
    """k(T, M) for one CINEI species and oxidant, with its provenance."""

    def __init__(self, items, source):
        self.items = items          # list of (weight, expr, mcm flag)
        self.source = source

    def __call__(self, temp, M=2.46e19):
        return sum(w * eval_rate(e, temp, M, mc) for w, e, mc in self.items)

    def expr(self):
        return ' + '.join(f'{w:g}*[{e}]' if w != 1 else f'[{e}]' for w, e, _ in self.items)


# MOM G42022 (C2H2 + OH) carries a factor 0.29 on the JPL termolecular expression although its
# product yields sum to one channel; the total is then 0.29 x JPL. MCM v3.3.1 (two channels summing
# to the full IUPAC value) is used instead.
MOM_SKIP = {('C2H2', 'OH')}


def rates_for(spdef):
    """dict oxidant -> Rate (or None) and a provenance string per oxidant"""
    out = {}
    for ox in OXIDANTS:
        r = None
        if spdef['mom'] and (spdef['mom'], ox) in MOM_SKIP:
            rx = reactions(_MCM, spdef['mom'], ox)
            r = Rate([(1., x[2], True) for x in rx], 'MCM v3.3.1 ' + ','.join(x[0] for x in rx)
                     + ' (MOM G42022 not used: factor 0.29)')
        elif spdef['mom']:
            rx = reactions(_MOM, spdef['mom'], ox)
            if rx:
                r = Rate([(1., x[2], False) for x in rx], 'MOM gas.eqn ' + ','.join(x[0] for x in rx))
        if r is None and spdef['mcm']:
            items, tags = [], []
            w = 1. / len(spdef['mcm'])
            for name in spdef['mcm']:
                rx = reactions(_MCM, name, ox)
                items += [(w, x[2], True) for x in rx]
                tags += [x[0] for x in rx]
            if items:
                r = Rate(items, 'MCM v3.3.1 ' + ','.join(tags))
        if r is None and spdef['mom'] and spdef['mcm'] is None:
            # MOM species without an MOM reaction for this oxidant: try the MCM name = MOM name
            rx = reactions(_MCM, spdef['mom'], ox)
            if rx:
                r = Rate([(1., x[2], True) for x in rx], 'MCM v3.3.1 ' + ','.join(x[0] for x in rx))
        if r is None and ox == 'OH' and spdef['lit']:
            k = spdef['lit']
            r = Rate([(1., f'{k:.3e}', False)], 'Atkinson (2003), 298 K value, T-independent')
        out[ox] = r
    return out
