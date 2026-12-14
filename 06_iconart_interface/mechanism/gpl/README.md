# GPL-3.0 part of the repository

The repository is BSD-3-Clause, except the three files in this folder, which
derive from GPL code and are under the GNU General Public License version 3
(`LICENSE` in this folder).

| File | Derives from |
|---|---|
| `stage.eqn` | S8 box-model mechanism; rate expressions taken from the CAABA/MECCA 4.6.0 files `gas.eqn` and `mozart.eqn` |
| `s8_icon.eqn` | the same mechanism in the form for ICON-ART (written by `../make_s8_icon_eqn.py`) |
| `01_mo_mecicon_kpp_ierr_check.patch` | diff against `externals/art/externals/mecicon/mo_mecicon.f90` of ICON-ART (GPL-3.0-only) |

`../../apply_patches.sh` reads patch 01 from here. The KPP-generated S8
modules (patch 03 of the original series) are not distributed; the mechanism
route in `../README.md` regenerates them.

CAABA/MECCA asks its users to cite Sander et al. (2019),
https://doi.org/10.5194/gmd-12-1365-2019, and to share derived code with its
authors.
