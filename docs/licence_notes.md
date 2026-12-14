# Licence notes

The repository is BSD-3-Clause (`LICENSE`). Files with another origin:

| Files | Origin | Licence |
|---|---|---|
| `06_iconart_interface/mechanism/gpl/stage.eqn`, `s8_icon.eqn` | own mechanism; rate expressions from CAABA/MECCA 4.6.0 | GPL-3.0 |
| `06_iconart_interface/mechanism/gpl/01_mo_mecicon_kpp_ierr_check.patch` | diff against ICON-ART `mecicon/mo_mecicon.f90` (GPL-3.0-only) | GPL-3.0 |
| `06_iconart_interface/mechanism/create_icon_code_s8.sh`, `write_tracers_to_xml.awk` | modified from the data package of Hoshyaripour et al. (2026), doi:10.35097/yuabhmjfkj38kyen | CC BY 4.0 |
| `06_iconart_interface/patches/02, 04, 05, 07, 08, 09, 10` | diffs against ICON / ICON-ART `icon-2025.10-public` | BSD-3-Clause |
| `06_iconart_interface/xml/mecca_tracers*.xml` | generated tracer XML in the format of the ART `runctrl_examples` | BSD-3-Clause (own, generated) |
| `05_icon_mapping/src/cinei/oem/constants.py` | temporal and vertical profiles after Jähn et al. (2020) | published values |

Not distributed: the KPP-generated S8 Fortran modules (patches 03 and 06 of the
original series), the species file `s8_icon.spc` and `process_gas_s8.tbl`
(CAABA/MECCA files with a few added lines). The mechanism route regenerates them.
