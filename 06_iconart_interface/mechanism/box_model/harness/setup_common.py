"""Run set-up shared by EVERY mechanism (stages via stages/lib/mech.py, references via
harness/build_reference.py).  Single definition of:
  - the /STAGED/ namelist (file staged.nml in the run directory) and its defaults
  - heterogeneous uptake processes, as pseudo-first-order reactions:
      HET3001  N2O5 -> 2 HNO3                 k = gamma_N2O5 * cbar_N2O5 * SA_aer / 4
      HET3002  2 NO2 + H2O -> HONO + HNO3      written per NO2: NO2 -> 0.5 HONO + 0.5 HNO3 (N conserved)
               k = cbar_NO2/4 * (gamma_NO2_aer * SA_aer + gamma_NO2_gnd / H_mix), only if l_het_hono
The mechanisms' own equations are not changed; these reactions are appended as set-up terms.
"""

# namelist variables: (name, Fortran type, default, comment)
NML = [
    ('l_hold_nox',    'LOGICAL',  '.TRUE.',      'hold NOx (re-inject NO each step)'),
    ('l_hold_voc',    'LOGICAL',  '.TRUE.',      'hold primary hydrocarbons'),
    ('dt_hold',       'REAL(dp)', '600._dp',     'must equal CAABA timesteplen [s]'),
    ('k_dep_fast',    'REAL(dp)', '1.157E-5_dp', 'HNO3, H2O2 deposition [1/s] (1 day)'),
    ('k_dep_slow',    'REAL(dp)', '3.858E-6_dp', 'ROOH, RONO2 deposition [1/s] (3 days)'),
    ('k_dep_O3',      'REAL(dp)', '4.0E-6_dp',   'O3 deposition [1/s] (0.4 cm/s over 1 km)'),
    ('k_dil',         'REAL(dp)', '1.157E-5_dp', 'exchange with background air [1/s] (1 day)'),
    ('gamma_N2O5',    'REAL(dp)', '0.02_dp',     'N2O5 uptake coefficient [1]'),
    ('sa_aer',        'REAL(dp)', '6.0E-6_dp',   'aerosol surface area [cm2/cm3]'),
    ('l_het_hono',    'LOGICAL',  '.FALSE.',     'heterogeneous NO2 -> HONO on/off'),
    ('gamma_NO2_aer', 'REAL(dp)', '1.0E-5_dp',   'NO2 -> HONO uptake coefficient, aerosol [1]'),
    ('gamma_NO2_gnd', 'REAL(dp)', '1.0E-5_dp',   'NO2 -> HONO uptake coefficient, ground [1]'),
    ('h_mix',         'REAL(dp)', '1000._dp',    'mixing height for ground S/V = 1/H [m]'),
]

HET_N2O5 = ('HET3001', 'N2O5 = 2 HNO3', 'k_het_N2O5', 'k = gamma*cbar*SA/4, gamma and SA from staged.nml')
HET_HONO = ('HET3002', 'NO2 = 0.5 HONO + 0.5 HNO3', 'k_het_NO2',
            'het. 2 NO2 + H2O -> HONO + HNO3 on aerosol + ground, k = cbar/4*(g_aer*SA + g_gnd/H); 0 unless l_het_hono')


def global_lines():
    out = ['  REAL(dp) :: k_het_N2O5, k_het_NO2']
    for n, t, d, c in NML:
        out.append(f'  {t:8s} :: {n:13s} = {d:12s} ! {c}')
    names = [n for n, *_ in NML]
    out.append('  NAMELIST /STAGED/ ' + ', '.join(names[:5]) + ', &')
    out.append('                    ' + ', '.join(names[5:]))
    return out


def rconst_lines():
    return ['  k_het_N2O5 = 0.25*gamma_N2O5*sa_aer*100.*SQRT(8.*8.314462*temp/(3.14159265*0.108))',
            '  k_het_NO2 = 0._dp',
            '  IF (l_het_hono) k_het_NO2 = 0.25*100.*SQRT(8.*8.314462*temp/(3.14159265*0.046)) &',
            '                          * (gamma_NO2_aer*sa_aer + gamma_NO2_gnd/(100.*h_mix))']


def nml_text(values):
    """staged.nml content; values: dict name -> python value (missing -> Fortran default)"""
    out = ['&STAGED']
    for n, t, d, c in NML:
        if n in values:
            v = values[n]
            v = ('T' if v else 'F') if t == 'LOGICAL' else (f'{v:.6e}' if isinstance(v, float) else str(v))
            out.append(f'{n:13s} = {v}')
    return '\n'.join(out + ['/', ''])
