#!/usr/bin/env python3
"""OEM gridded emissions for S8 on the R03B05 China LAM.

Source (read-only): icon-sens/inputs/oem/VOCCO_NOXMEIC2021_DH_R03B05_2021.nc
  NOX_<G>_TRNOX  NOx as NO2 mass (MEIC 2021 accounts), CO_<G>_TRCO, GNFR A-L plus DH (district heating)
  VOC_<G>_{TRC2H6,TRC3H8,TRCH3COCH3,REST}: CINEI NMVOC mass, GNFR A-L; their sum is total NMVOC
Speciation (read-only): caaba-mecca/speciation/s7_emission_factors.csv, column mol_per_kg_mole (the molar
  convention, decision of 2 Nov), with the S8 changes: STYRENE split out of LARO (species_map.csv mass
  fraction / M), ethene inside LOLE (S7c/S8 convention: LOLE = LOLE + C2H4 rows).
Output (kg of the model species m-2 s-1; OEM adds the flux as tracer mass):
  S8_<G>_<SP>  for the S8 VOC species, G = A..L
  NO_<G>, NO2_<G>, CO_<G>, NOX_<G> for G = A..L, DH   (NOx: 90 % NO / 10 % NO2 by moles; NOX_ = source NOx
                                                       as NO2 mass, for the passive control tracer)
Mass per mole: the mol_weight that mecca_tracers.xml carries for the species, so moles are conserved.
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import argparse, re, sys
import numpy as np, pandas as pd, netCDF4 as nc

SRC = CINEI_WORK + '/icon-sens/inputs/oem/VOCCO_NOXMEIC2021_DH_R03B05_2021.nc'
_HERE = _os.path.dirname(_os.path.abspath(__file__))
EF = _os.path.join(_HERE, 's7_emission_factors.csv')      # copies of the box-model speciation results
SMAP = _os.path.join(_HERE, 'species_map.csv')            # (without the MIR and national mass columns)
XML = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '06_iconart_interface', 'xml', 'mecca_tracers.xml')
OUT = CINEI_WORK + '/s8_icon/run/inputs/S8_OEM_MEIC2021_CINEI_R03B05.nc'
GNFR = list('ABCDEFGHIJKL')
PROFILE = {'A': 'energy', 'B': 'industry', 'C': 'industry', 'E': 'industry', 'F': 'transportation',
           'G': 'transportation', 'L': 'agriculture'}          # D, H, I, J, K: zero in the source
MASSCOL = {'transportation': 'mass_pct_transportation', 'energy': 'mass_pct_energy',
           'agriculture': 'mass_pct_agriculture', 'industry': 'mass_pct_industry'}
VOC = ['LALK', 'LOLE', 'LARO', 'STYRENE', 'HCHO', 'CH3CHO', 'LKET', 'LMVKMACR', 'C5H8']
F_NO = 0.9
M_NO2 = 46.0055e-3


def main():
    # 5 km (S8_5KM_LBCFIX_48H): source/output overrides; the defaults are the R03B05 values used at 50 km
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC, help='VOCCO_NOXMEIC2021_DH_<grid>_2021.nc (icon-sens/inputs/oem, read-only)')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--label', default='R03B05', help='grid label in the title')
    ap.add_argument('--factors-csv', default=CINEI_WORK + '/s8_icon/mech/s8_oem_factors.csv')
    args = ap.parse_args()
    # mol_weight in kg/mol
    mw = {m.group(1): float(m.group(2)) for m in re.finditer(
        r'<meccatracer id="(\w+)".*?<mol_weight type="real">([0-9.]+E-3)</mol_weight>', open(XML).read(), re.S)}
    ef = pd.read_csv(EF)
    sm = pd.read_csv(SMAP)
    sty = sm[sm.species == 'Styrene'].iloc[0]
    fac = {}
    for p in set(PROFILE.values()):
        e = ef[ef.profile == p].groupby('s7_species').mol_per_kg_mole.first()
        n_sty = sty[MASSCOL[p]] / 100. / (sty.mw / 1000.)
        f = {'LALK': e.LALK, 'LOLE': e.LOLE + e.C2H4, 'LARO': e.LARO - n_sty, 'STYRENE': n_sty,
             'HCHO': e.HCHO, 'CH3CHO': e.CH3CHO, 'LKET': e.LKET, 'LMVKMACR': e.LMVKMACR, 'C5H8': e.C5H8}
        assert min(f.values()) >= 0, (p, f)
        fac[p] = f
    src = nc.Dataset(args.src)
    out = nc.Dataset(args.out, 'w')
    out.createDimension('cell', src.dimensions['cell'].size)

    def put(name, data, long_name):
        v = out.createVariable(name, 'f4', ('cell',), zlib=True)
        v[:] = data.astype(np.float32)
        v.units = 'kg m-2 s-1'
        v.long_name = long_name

    rows = []
    area_note = 'per-cell flux; domain totals in the gate below use the grid cell areas'
    for g in GNFR:
        tot = sum(np.asarray(src[f'VOC_{g}_{t}'][:], np.float64) for t in ('TRC2H6', 'TRC3H8', 'TRCH3COCH3', 'REST'))
        for s in VOC:
            f = fac[PROFILE[g]][s] if g in PROFILE else 0.
            put(f'S8_{g}_{s}', tot * f * mw[s],
                f'S8 {s} emission, GNFR {g}: NMVOC x {f:.4g} mol/kg x {mw[s]*1e3:.3f} g/mol (profile {PROFILE.get(g, "none")})')
            rows.append(dict(gnfr=g, profile=PROFILE.get(g, ''), species=s, mol_per_kg=f, mw_g=mw[s] * 1e3))
    for g in GNFR + ['DH']:
        nox = np.asarray(src[f'NOX_{g}_TRNOX'][:], np.float64)
        put(f'NO_{g}', nox / M_NO2 * F_NO * mw['NO'], f'NO emission, GNFR {g}: 90 % of NOx moles')
        put(f'NO2_{g}', nox / M_NO2 * (1 - F_NO) * mw['NO2'], f'NO2 emission, GNFR {g}: 10 % of NOx moles')
        put(f'NOX_{g}', nox, f'NOx as NO2 mass, GNFR {g} (source, passive control)')
        put(f'CO_{g}', np.asarray(src[f'CO_{g}_TRCO'][:], np.float64) * mw['CO'] / 28.010e-3, f'CO emission, GNFR {g}')
    # OEM maps the temporal profiles by country (art_oem_init stops without this field)
    cid = out.createVariable('country_ids', src['country_ids'].dtype, ('cell',), zlib=True)
    cid.setncatts({k: src['country_ids'].getncattr(k) for k in src['country_ids'].ncattrs() if k != '_FillValue'})
    cid[:] = src['country_ids'][:]
    for a in ('uuidOfHGrid', 'target_grid'):
        if hasattr(src, a):
            setattr(out, a, getattr(src, a))
    out.title = f'OEM gridded emissions for S8 (MECCA) on the {args.label} China LAM, 2021'
    out.source = args.src
    out.speciation = f'{EF} (mol_per_kg_mole); styrene from {SMAP}; LOLE includes ethene; LARO excludes styrene'
    out.nox_split = 'NO 90 % / NO2 10 % of NOx moles; NOx source given as NO2 mass'
    out.generator = 's8_icon/scripts/build_s8_oem.py'
    out.close()
    pd.DataFrame(rows).to_csv(args.factors_csv, index=False, float_format='%.5g')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    sys.exit(main())
