#!/usr/bin/env python3
"""Run XMLs for the S8 smoke test, derived from the generated mecca_tracers.xml.

The checksum attribute is KIT's md5 of the generated file and is compiled into the binary
(KPP_XML_CHECKSUM); ICON only compares the two strings, so the variants keep the attribute
unchanged (as the mecca-recon OEM test did).

  xml/mecca_tracers_S8.xml           the generated file (latbc = file for the GEOS-CF species)
  xml/mecca_tracers_S8_smoke.xml     latbc removed (no MECCA LBC yet), OEM tags on the emitted species
  xml/mecca_tracers_S8_B.xml         smoke without idep/iwash keys (N-budget pair, emissions on)
  xml/mecca_tracers_S8_A.xml         as B without OEM tags (N-budget pair, emissions off)
  xml/tracers_noxtot_s8.xml          chemtracer XML: passive NOx control NOX_TOT, same OEM hookup
  xml/mecca_tracers_S8_lbc.xml       Task 3: smoke + latbc = file for every advected species with a GEOS-CF
                                     counterpart (LBC_SPECIES), init_mode 1 for H2O2, HNO3, PAN, N2O5
"""
import os as _os  # site paths come from the environment, see config/paths.env.example
CINEI_WORK = _os.environ.get("CINEI_WORK", "/path/to/cinei_work")
import re, shutil

GEN = CINEI_WORK + '/s8_icon/gen/mecca_tracers.xml'
X = CINEI_WORK + '/s8_icon/xml'
G12 = list('ABCDEFGHIJKL')
G13 = G12 + ['DH']
VOC = ['LALK', 'LOLE', 'LARO', 'STYRENE', 'HCHO', 'CH3CHO', 'LKET', 'LMVKMACR', 'C5H8']
# Task 3: species read from the chem-init and the LBC files (geoscf_to_s8_ic.py, geoscf_to_s8_lbc.py)
INIT_NEW = ['H2O2', 'HNO3', 'PAN', 'N2O5']
LBC_SPECIES = ['CH4', 'LALK', 'HONO', 'H2O', 'CO', 'LKET', 'C5H8', 'LOLE', 'HCHO', 'NO2', 'O3', 'NO', 'CH3CHO'] + INIT_NEW


def oem(cats, vps, tps):
    return (f'    <oem_type type="char">emis</oem_type>\n'
            f'    <oem_cat type="char">{",".join(cats)}</oem_cat>\n'
            f'    <oem_vp type="char">{",".join(vps)}</oem_vp>\n'
            f'    <oem_tp type="char">{",".join(tps)}</oem_tp>\n'
            f'    <oem_tscale type="int">1</oem_tscale>\n')


def oem_for(sp):
    if sp in VOC:
        return oem([f'S8_{g}_{sp}' for g in G12], [f'GNFR_{g}_CINEI' for g in G12], [f'GNFR_{g}_VOC' for g in G12])
    if sp in ('NO', 'NO2'):
        return oem([f'{sp}_{g}' for g in G13], [f'GNFR_{g}_CINEI' for g in G13], [f'GNFR_{g}_NOX' for g in G13])
    if sp == 'CO':
        return oem([f'CO_{g}' for g in G13], [f'GNFR_{g}_CINEI' for g in G13], [f'GNFR_{g}_CO' for g in G13])
    return ''


def blocks(txt):
    return re.findall(r'  <meccatracer id="(\w+)".*?</meccatracer>\n', txt, re.S), \
        re.findall(r'(  <meccatracer id="\w+".*?</meccatracer>\n)', txt, re.S)


def variant(txt, latbc=False, oem_on=True, dep=True, lbc=False):
    head = txt[:txt.index('  <meccatracer')]
    tail = txt[txt.rindex('</meccatracer>') + len('</meccatracer>\n'):]
    names, bl = blocks(txt)
    out = []
    for sp, b in zip(names, bl):
        if not latbc:
            b = re.sub(r'    <latbc type="char">file</latbc>\n', '', b)
        if lbc and sp in LBC_SPECIES:
            b = b.replace('  </meccatracer>\n', '    <latbc type="char">file</latbc>\n  </meccatracer>\n')
        if lbc and sp in INIT_NEW:
            assert '<init_mode type="int">0</init_mode>' in b, sp
            b = b.replace('<init_mode type="int">0</init_mode>', '<init_mode type="int">1</init_mode>')
        if not dep:
            b = re.sub(r'    <(idep|heff|reac|vdmol1|vdmol2|iwash|win|wsub) type="\w+">[^<]*</\1>\n', '', b)
        if oem_on:
            b = b.replace('  </meccatracer>\n', oem_for(sp) + '  </meccatracer>\n')
        out.append(b)
    return head + ''.join(out) + tail


def main():
    txt = open(GEN).read()
    shutil.copy(GEN, f'{X}/mecca_tracers_S8.xml')
    for name, kw in (('smoke', {}), ('B', {'dep': False}), ('A', {'dep': False, 'oem_on': False}), ('lbc', {'lbc': True})):
        open(f'{X}/mecca_tracers_S8_{name}.xml', 'w').write(variant(txt, **kw))
    nox = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE tracers SYSTEM "tracers.dtd">
<!-- passive NOx control: source NOx as NO2 mass, same OEM categories and profiles as NO/NO2_full -->
<tracers>
  <chemtracer id="NOX_TOT">
    <transport type="char">hadv52aero</transport>
{oem([f"NOX_{g}" for g in G13], [f"GNFR_{g}_CINEI" for g in G13], [f"GNFR_{g}_NOX" for g in G13])}    <unit type="char">none</unit>
    <init_mode type="int">0</init_mode>
    <c_solve type="char">passive</c_solve>
  </chemtracer>
</tracers>
'''
    open(f'{X}/tracers_noxtot_s8.xml', 'w').write(nox)


if __name__ == '__main__':
    main()
