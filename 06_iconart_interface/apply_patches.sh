#!/bin/bash
# Apply the S8 / CINEI interface patches to a clean icon-2025.10-public tree.
#
# Usage: ./apply_patches.sh /path/to/icon-2025.10-public [KPP_DIR]
#
#   KPP_DIR (optional): directory with the 12 KPP-generated S8 modules
#   (messy_mecca_kpp*.f90) from the mechanism route in mechanism/README.md.
#   They replace the MOZART-T1 modules shipped in
#   externals/art/externals/mecicon/kpp/. They are not part of this
#   repository because they are KPP (GPL) output; without them the patched
#   tree still carries the shipped mechanism and will not match
#   mecca_tracers.xml (KPP_XML_CHECKSUM).
#
# Order matters: 08 builds on 07, and 09 builds on 08.
set -euo pipefail

ICON_SRC=${1:?usage: $0 ICON_SRC [KPP_DIR]}
KPP_DIR=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)

# patch 01 changes a GPL-3.0-only file and is kept in mechanism/gpl/
patch_file() {
  if [ -f "$HERE/patches/$1.patch" ]; then echo "$HERE/patches/$1.patch"; else echo "$HERE/mechanism/gpl/$1.patch"; fi
}

PATCHES="01_mo_mecicon_kpp_ierr_check
02_mo_art_full_chemistry_report_and_unit_debug
04_xml_ctrl_mecca_tracers
05_mo_art_gas_depo_omp_init_fix
07_cloudj_o3_above_model_top
08_cloudj_tegen_aerosol
09_cloudj_merra2_aerosol
10_oem_stream_gridded_emissions"

# check everything first, on a scratch copy of the touched files
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
for p in $PATCHES; do
  for f in $(grep -hE '^--- a/' "$(patch_file $p)" | sed 's#^--- a/##'); do
    if [ ! -e "$TMP/$f" ]; then
      mkdir -p "$TMP/$(dirname "$f")"
      cp "$ICON_SRC/$f" "$TMP/$f"
    fi
  done
  patch -d "$TMP" -p1 -s --no-backup-if-mismatch < "$(patch_file $p)" \
    || { echo "patch $p does not apply cleanly; nothing was changed" >&2; exit 1; }
done

for p in $PATCHES; do
  echo "applying $p"
  patch -d "$ICON_SRC" -p1 -s --no-backup-if-mismatch < "$(patch_file $p)"
done

if [ -n "$KPP_DIR" ]; then
  echo "copying KPP modules from $KPP_DIR"
  cp "$KPP_DIR"/messy_mecca_kpp*.f90 "$ICON_SRC/externals/art/externals/mecicon/kpp/"
else
  echo "note: no KPP_DIR given, the S8 KPP modules were not installed"
fi
