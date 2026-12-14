"""The 82 CINEI NMVOC species: composition, rate-constant source names and the S7 / ART assignment.

Columns of SPECIES (one tuple per row of VOC_fractions.csv, same order):
  name     CINEI name (stripped)
  formula  dict of element counts (None for the unspecified "Other ..." rows)
  cls      structural class (CINEI group)
  mom      species name in MOM gas.eqn (caaba_4.6.0), or None
  mcm      species name(s) in MCM v3.3.1 (list; several = arithmetic mean, e.g. m/p-xylene), or None
  lit      k_OH(298 K) literature value [cm3 s-1] used only when neither file has the species
  s7       S7 target: explicit species, lump, or None (= not represented in S7)
  art      ICON-ART tracer (TRC2H6, TRC3H8, TRCH3COCH3) or None
  why      reason for the assignment
  amb      True = ambiguous assignment (alternatives listed in "why")
Literature k_OH (Atkinson 2003, Atmos. Chem. Phys. 3, 2233-2307; 298 K recommendations, no T dependence
applied) only for alkanes that neither MOM nor MCM v3.3.1 contains and whose value is unambiguous:
cyclopentane 4.97E-12, methylcyclohexane 9.64E-12, 2,2,4-trimethylpentane 3.34E-12.
"""

AT = {'C': 12.011, 'H': 1.008, 'O': 15.999, 'Cl': 35.45}


def f(**k):
    return k


S = []


def sp(name, formula, cls, mom=None, mcm=None, lit=None, s7=None, art=None, why='', amb=False):
    S.append(dict(name=name, formula=formula, cls=cls, mom=mom, mcm=mcm, lit=lit, s7=s7, art=art,
                  why=why, amb=amb))


ALK = 'C3+ alkane: OH H-abstraction, no O3/NO3 chemistry; LALK class'
# ---- alkanes ------------------------------------------------------------------------------------
sp('Ethane', f(C=2, H=6), 'alkane', mom='C2H6', art='TRC2H6',
   why='not carried in S7 (LALK is C3+); tau_OH of weeks to months; ART tracer TRC2H6')
sp('Propane', f(C=3, H=8), 'alkane', mom='C3H8', s7='LALK', art='TRC3H8', why=ALK + '; also ART TRC3H8')
sp('i-Butane', f(C=4, H=10), 'alkane', mom='IC4H10', s7='LALK', why=ALK)
sp('n-Butane', f(C=4, H=10), 'alkane', mom='NC4H10', s7='LALK', why=ALK)
sp('Cyclopentane', f(C=5, H=10), 'alkane', lit=4.97e-12, s7='LALK', why=ALK)
sp('i-Pentane', f(C=5, H=12), 'alkane', mcm=['IC5H12'], s7='LALK', why=ALK)
sp('n-Pentane', f(C=5, H=12), 'alkane', mcm=['NC5H12'], s7='LALK', why=ALK)
sp('Methylcyclopentane', f(C=6, H=12), 'alkane', s7='LALK', why=ALK)
sp('Cyclohexane', f(C=6, H=12), 'alkane', mcm=['CHEX'], s7='LALK', why=ALK)
sp('2,2-Dimethylbutane', f(C=6, H=14), 'alkane', mcm=['M22C4'], s7='LALK', why=ALK)
sp('2,3-Dimethylbutane', f(C=6, H=14), 'alkane', mcm=['M23C4'], s7='LALK', why=ALK)
sp('2-Methylpentane', f(C=6, H=14), 'alkane', mcm=['M2PE'], s7='LALK', why=ALK)
sp('3-Methylpentane', f(C=6, H=14), 'alkane', mcm=['M3PE'], s7='LALK', why=ALK)
sp('n-Hexane', f(C=6, H=14), 'alkane', mcm=['NC6H14'], s7='LALK', why=ALK)
sp('Methylcyclohexane', f(C=7, H=14), 'alkane', lit=9.64e-12, s7='LALK', why=ALK)
sp('2,3-DimethylPentane', f(C=7, H=16), 'alkane', s7='LALK', why=ALK)
sp('2,4-Dimethylpentane', f(C=7, H=16), 'alkane', s7='LALK', why=ALK)
sp('2-Methylhexane', f(C=7, H=16), 'alkane', mcm=['M2HEX'], s7='LALK', why=ALK)
sp('3-Methylhexane', f(C=7, H=16), 'alkane', mcm=['M3HEX'], s7='LALK', why=ALK)
sp('n-Heptane', f(C=7, H=16), 'alkane', mcm=['NC7H16'], s7='LALK', why=ALK)
sp('2,2,4-Trimethylpentane', f(C=8, H=18), 'alkane', lit=3.34e-12, s7='LALK', why=ALK)
sp('2,3,4-Trimethylpentane', f(C=8, H=18), 'alkane', s7='LALK', why=ALK)
sp('2-Methylheptane', f(C=8, H=18), 'alkane', s7='LALK', why=ALK)
sp('3-Methylheptane', f(C=8, H=18), 'alkane', s7='LALK', why=ALK)
sp('n-Octane', f(C=8, H=18), 'alkane', mcm=['NC8H18'], s7='LALK', why=ALK)
sp('n-Nonane', f(C=9, H=20), 'alkane', mcm=['NC9H20'], s7='LALK', why=ALK)
sp('n-Decane', f(C=10, H=22), 'alkane', mcm=['NC10H22'], s7='LALK', why=ALK)
sp('n-Un.a.ecane', f(C=11, H=24), 'alkane', mcm=['NC11H24'], s7='LALK',
   why=ALK + ' (CINEI name garbled; n-undecane)')
# ---- alkenes, alkyne --------------------------------------------------------------------------
OLE = 'alkene: OH/O3/NO3 addition; LOLE class'
sp('Ethene', f(C=2, H=4), 'alkene', mom='C2H4', s7='C2H4', why='explicit S7 species since the ethene split (decision 2026-11-02); before: LOLE')
sp('Propene', f(C=3, H=6), 'alkene', mom='C3H6', s7='LOLE', why=OLE)
sp('1,3-butadiene', f(C=4, H=6), 'alkene', mcm=['C4H6'], s7='LOLE', amb=True,
   why=OLE + '; conjugated diene, k_OH and products closer to isoprene (alternative C5H8)')
sp('1-Butene', f(C=4, H=8), 'alkene', mom='BUT1ENE', s7='LOLE', why=OLE)
sp('cis-2-Butene', f(C=4, H=8), 'alkene', mom='CBUT2ENE', s7='LOLE', why=OLE)
sp('trans-2-Butene', f(C=4, H=8), 'alkene', mom='TBUT2ENE', s7='LOLE', why=OLE)
sp('Isoprene', f(C=5, H=8), 'alkene', mom='C5H8', s7='C5H8', why='explicit S7 species')
sp('1-Pentene', f(C=5, H=10), 'alkene', mcm=['PENT1ENE'], s7='LOLE', why=OLE)
sp('cis-2-Pentene', f(C=5, H=10), 'alkene', mcm=['CPENT2ENE'], s7='LOLE', why=OLE)
sp('trans-2-Pentene', f(C=5, H=10), 'alkene', mcm=['TPENT2ENE'], s7='LOLE', why=OLE)
sp('1-Hexene', f(C=6, H=12), 'alkene', mcm=['HEX1ENE'], s7='LOLE', why=OLE)
sp('Ethyne', f(C=2, H=2), 'alkyne', mom='C2H2', amb=True,
   why='no alkyne class in S7; tau_OH about two weeks; alternative LOLE (reactivity-weighted)')
# ---- aromatics --------------------------------------------------------------------------------
ARO = 'aromatic: OH addition, ring-opening to dicarbonyls; LARO class'
sp('Benzene', f(C=6, H=6), 'aromatic', mom='BENZENE', s7='LARO', why=ARO + ' (slow, tau_OH ~ 10 d)')
sp('Toluene', f(C=7, H=8), 'aromatic', mom='TOLUENE', s7='LARO', why=ARO)
sp('m/p-Xylene', f(C=8, H=10), 'aromatic', mcm=['MXYL', 'PXYL'], s7='LARO',
   why=ARO + '; k = mean of MCM MXYL and PXYL (MOM has only lumped LXYL)')
sp('Ethylbenzene', f(C=8, H=10), 'aromatic', mom='EBENZ', s7='LARO', why=ARO)
sp('o-Xylene', f(C=8, H=10), 'aromatic', mcm=['OXYL'], s7='LARO', why=ARO)
sp('Styrene', f(C=8, H=8), 'aromatic', mom='STYRENE', s7='LARO', amb=True,
   why=ARO + '; vinyl group reacts like an alkene (fast OH, reacts with O3/NO3): alternative LOLE')
for n, m in [('1,2,3-Trimethylbenzene', 'TM123B'), ('1,2,4-Trimethylbenzene', 'TM124B'),
             ('1,3,5-Trimethylbenzene', 'TM135B'), ('i-Propylbenzene', 'IPBENZ'),
             ('m-Ethyltoluene', 'METHTOL'), ('n-Propylbenzene', 'PBENZ'), ('o-Ethyltoluene', 'OETHTOL'),
             ('p-Ethyltoluene', 'PETHTOL')]:
    sp(n, f(C=9, H=12), 'aromatic', mcm=[m], s7='LARO',
       why=ARO + ('; MOM has only lumped LTMB' if n.startswith('1,') else ''))
sp('m-Diethylbenzene', f(C=10, H=14), 'aromatic', s7='LARO', why=ARO)
sp('p-Diethylbenzene', f(C=10, H=14), 'aromatic', s7='LARO', why=ARO)
# ---- halocarbons ------------------------------------------------------------------------------
HAL = 'halocarbon; no halogen chemistry in S7; tau_OH months to years'
sp('tetrachloromethane', f(C=1, Cl=4), 'halocarbon', why=HAL + ' (no OH, O3 or NO3 reaction in either file)')
sp('Chloroform', f(C=1, H=1, Cl=3), 'halocarbon', mcm=['CHCl3'], why=HAL)
sp('Dichloromethane', f(C=1, H=2, Cl=2), 'halocarbon', mcm=['CH2Cl2'], why=HAL)
sp('Chloromethane', f(C=1, H=3, Cl=1), 'halocarbon', mom='CH3Cl', why=HAL)
sp('Tetrachloroethylene', f(C=2, Cl=4), 'halocarbon', mcm=['TCE'], why=HAL)
sp('Vinyl chloride', f(C=2, H=3, Cl=1), 'halocarbon', mcm=['VINCL'], s7='LOLE', amb=True,
   why='chlorinated alkene, tau_OH ~ 1-2 d: LOLE by structure (alternative: not represented, '
       'its products HCHO + HC(O)Cl are not alkene products)')
# ---- OVOCs ------------------------------------------------------------------------------------
ALD = 'aldehyde: S7 CH3CHO represents all aldehydes (lumped carbonyl)'
sp('Formaldehyde', f(C=1, H=2, O=1), 'OVOC', mom='HCHO', s7='HCHO', why='explicit S7 species')
sp('Acetaldehyde', f(C=2, H=4, O=1), 'OVOC', mom='CH3CHO', s7='CH3CHO', why='explicit S7 species')
sp('acrolein', f(C=3, H=4, O=1), 'OVOC', mcm=['ACR'], s7='LMVKMACR', amb=True,
   why='unsaturated aldehyde, structural analogue of MACR (alternative CH3CHO lump)')
sp('Propionaldehyde/Propanal', f(C=3, H=6, O=1), 'OVOC', mom='C2H5CHO', s7='CH3CHO', why=ALD)
sp('Butyraldehyde/n-Butanal', f(C=4, H=8, O=1), 'OVOC', mcm=['C3H7CHO'], s7='CH3CHO', why=ALD)
sp('Valeraldehyde/n-Pentanal', f(C=5, H=10, O=1), 'OVOC', mcm=['C4H9CHO'], s7='CH3CHO', why=ALD)
sp('Isovaleraldehyde', f(C=5, H=10, O=1), 'OVOC', mcm=['C3ME3CHO'], s7='CH3CHO', why=ALD + ' (MCM C3ME3CHO)')
sp('Benzaldehyde', f(C=7, H=6, O=1), 'OVOC', mom='BENZAL', s7='CH3CHO', amb=True,
   why=ALD + '; aromatic aldehyde (alternative LARO)')
sp('Hexanaldehyde/n-Hexanal', f(C=6, H=12, O=1), 'OVOC', mcm=['C5H11CHO'], s7='CH3CHO', why=ALD)
sp('Acetone', f(C=3, H=6, O=1), 'OVOC', mom='CH3COCH3', art='TRCH3COCH3', amb=True,
   why='dropped from S7 (tau_OH > 30 d); ART tracer TRCH3COCH3; alternative LKET')
sp('Methyl ethyl ketone/Butanone', f(C=4, H=8, O=1), 'OVOC', mom='MEK', s7='LKET', why='LKET is MEK-like')
sp('isopropanol', f(C=3, H=8, O=1), 'OVOC', mom='IPROPOL', s7='LALK', amb=True,
   why='alcohol, OH H-abstraction with k close to LALK; product is acetone + HO2 (alternative: '
       'not represented)')
sp('ethyl acetate', f(C=4, H=8, O=2), 'OVOC', mcm=['ETHACET'], s7='LALK', amb=True,
   why='ester, slow OH H-abstraction like a small alkane (alternative: not represented)')
# ---- unspecified remainders -------------------------------------------------------------------
sp('Other OVOCs', None, 'OVOC', amb=True,
   why='unspecified oxygenates, no single class: not represented (alternative CH3CHO/LKET)')
sp('Other alkanes', None, 'alkane', s7='LALK', why=ALK + '; unspecified members')
sp('Other alkenes', None, 'alkene', s7='LOLE', why=OLE + '; unspecified members')
sp('Other alkyne', None, 'alkyne', why='as ethyne: no alkyne class in S7')
sp('Other aromatics', None, 'aromatic', s7='LARO', why=ARO + '; unspecified members')
sp('Other halocarbons', None, 'halocarbon', why=HAL)
sp('Others', None, 'other', why='unspecified, no class')

SPECIES = S
assert len(SPECIES) == 82


def mw(formula):
    return sum(AT[e] * n for e, n in formula.items())


def formula_str(formula):
    if formula is None:
        return ''
    return ''.join(f'{e}{n if n > 1 else ""}' for e, n in formula.items())
