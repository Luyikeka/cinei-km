#!/bin/bash
# ---------------------------------------------------------------------------
# prep_era5_timestep.sh -- assemble ONE ERA5 time step into a single NetCDF
# file carrying the variable names ICON's IFS reader expects, ready for
# iconremap.
#
# Design notes, all of them checked against the source rather than assumed:
#
# 1. Two grid types, two treatments.  ERA5 model-level t/u/v/w/lnsp live in
#    SPECTRAL space (T639) and need -sp2gpl.  q/clwc/ciwc/crwc/cswc and every
#    single-level field live on a REDUCED GAUSSIAN grid (N320) and need
#    -setgridtype,regular.  Measured with `cdo sinfon`, not guessed.
#
# 2. Renaming is done here, not by iconremap.  DKRZ's ERA5 GRIBs carry no
#    resolvable shortName -- `cdo sinfon` reports them as var130, var165 and
#    so on -- so iconremap's inputname matching has nothing to match against.
#    We convert to NetCDF and rename to the names DWD's create_ic_ifs2icon
#    uses, then let iconremap map those to ICON's internal names.
#
# 3. The target name list comes from ICON's own reader, not from DWD's script.
#    read_extana_atm  wants: T U V W QV QC QI QR QS LNPS GEOSP
#    read_extana_sfc  wants: SKT SST CI LSM GEOP_SFC STL1..4 SMIL1..4
#                            T_SNOW W_SNOW RHO_SNOW ALB_SNOW W_I
#    DWD's script also emits Z0 and GEOP_ML; read_extana_sfc reads neither,
#    so they are skipped.  ERA5 has no surface-roughness field in the DKRZ
#    pool anyway (code 173 is absent), which would have been a dead end.
#
# 4. SWVL -> SMIL is a RENAME, deliberately.  ICON's smi_to_wsoil treats the
#    field as a dimensionless soil moisture index, while ERA5 SWVL is
#    volumetric water content -- but DWD's own create_ic_ifs2icon does the
#    plain rename, so this is the standard path and the one every other
#    ERA5-driven ICON study is on.  The bias is monotonic and common-mode
#    across our four experiments.  Documented, not silently inherited.
#    See docs/era5_pipeline.md.
#
# Usage:
#   module load cdo
#   ./prep_era5_timestep.sh 2021-01-18 00 ${CINEI_WORK}/era5_china/in
# ---------------------------------------------------------------------------
set -euo pipefail

DATE=${1:?usage: prep_era5_timestep.sh YYYY-MM-DD HH OUTDIR}
HOUR=${2:?usage: prep_era5_timestep.sh YYYY-MM-DD HH OUTDIR}
OUTDIR=${3:?usage: prep_era5_timestep.sh YYYY-MM-DD HH OUTDIR}

ROOT=/pool/data/ERA5/E5
STAMP="${DATE//-/}T${HOUR}0000Z"
OUT="${OUTDIR}/era5_icon_in_${STAMP}.nc"
TMP=$(mktemp -d "${OUTDIR}/.tmp_${STAMP}_XXXXXX")
trap 'rm -rf "$TMP"' EXIT

command -v cdo >/dev/null || { echo "ERROR: cdo not found. module load cdo" >&2; exit 1; }
mkdir -p "$OUTDIR"

# A generous lon/lat crop.  The China LAM spans 73.87-136.13 E, 15.40-54.61 N;
# the margin below leaves iconremap room at the rim without carrying the globe
# through every step.  Cropping here is what keeps the pipeline affordable.
BOX="68,142,10,60"

find_file () {  # $1 = subpath under $ROOT, $2 = param code, $3 = date (or IV)
    if [ "$3" = "IV" ]; then
        ls "$ROOT"/$1/"$2"/*_"$2".grb 2>/dev/null | head -1
    else
        ls "$ROOT"/$1/"$2"/*_"$3"_"$2".grb 2>/dev/null | head -1
    fi
}

# extract one field -> NetCDF on a regular grid, renamed to $4
# $1 subpath  $2 code  $3 spectral|gridpoint|invariant  $4 target name
grab () {
    local sub=$1 code=$2 kind=$3 name=$4
    local src grid sel out
    if [ "$kind" = "invariant" ]; then
        src=$(find_file "$sub" "$code" IV); sel=""
    else
        src=$(find_file "$sub" "$code" "$DATE"); sel="-selhour,${HOUR}"
    fi
    [ -n "$src" ] || { echo "MISSING: code $code in $sub for $DATE" >&2; return 1; }

    case $kind in
        spectral) grid="-sp2gpl" ;;
        *)        grid="-setgridtype,regular" ;;
    esac

    out="${TMP}/${name}.nc"
    # shellcheck disable=SC2086
    cdo -s -f nc4 -sellonlatbox,"$BOX" $grid $sel "$src" "${TMP}/raw_${name}.nc"
    local have
    have=$(cdo -s showname "${TMP}/raw_${name}.nc" | tr -s ' ' '\n' | grep -v '^$' | head -1)
    if [ "$have" = "$name" ]; then
        mv "${TMP}/raw_${name}.nc" "$out"
    else
        cdo -s chname,"$have","$name" "${TMP}/raw_${name}.nc" "$out"
        rm -f "${TMP}/raw_${name}.nc"
    fi
    printf '  %-10s <- code %-3s %-10s (%s)\n' "$name" "$code" "$kind" "$have"
}

echo "=== ${DATE} ${HOUR}Z -> ${OUT} ==="
echo "-- model level, spectral (T639) --"
grab ml/an/1H 130 spectral  T
grab ml/an/1H 131 spectral  U
grab ml/an/1H 132 spectral  V
grab ml/an/1H 135 spectral  W          # ERA5 code 135 is omega; ICON's W slot
grab ml/an/1H 152 spectral  LNPS       # lnsp

echo "-- model level, reduced Gaussian (N320) --"
grab ml/an/1H 133 gridpoint QV
grab ml/an/1H 246 gridpoint QC
grab ml/an/1H 247 gridpoint QI
grab ml/an/1H 075 gridpoint QR
grab ml/an/1H 076 gridpoint QS

echo "-- single level, analysis --"
grab sf/an/1H 235 gridpoint SKT
grab sf/an/1H 034 gridpoint SST
grab sf/an/1H 031 gridpoint CI
grab sf/an/1H 139 gridpoint STL1
grab sf/an/1H 170 gridpoint STL2
grab sf/an/1H 183 gridpoint STL3
grab sf/an/1H 236 gridpoint STL4
grab sf/an/1H 039 gridpoint SMIL1      # SWVL1, see note 4
grab sf/an/1H 040 gridpoint SMIL2
grab sf/an/1H 041 gridpoint SMIL3
grab sf/an/1H 042 gridpoint SMIL4
grab sf/an/1H 238 gridpoint T_SNOW     # TSN
grab sf/an/1H 141 gridpoint W_SNOW     # SD
grab sf/an/1H 033 gridpoint RHO_SNOW   # RSN
grab sf/an/1H 032 gridpoint ALB_SNOW   # ASN
grab sf/an/1H 198 gridpoint W_I        # SRC

echo "-- time invariant --"
grab sf/an/IV 172 invariant LSM
grab sf/an/IV 129 invariant GEOP_SFC
# read_extana_atm asks for GEOSP, read_extana_sfc for GEOP_SFC; same field.
cdo -s chname,GEOP_SFC,GEOSP "${TMP}/GEOP_SFC.nc" "${TMP}/GEOSP.nc"

echo "-- merge --"
# Order matters, and it is not cosmetic.  ICON's height_or_lev() takes the
# dimension called 'height' or 'lev' as the model-level count.  CDO gives the
# name 'lev' to whichever file it merges first, so a plain "${TMP}"/*.nc glob
# starts with ALB_SNOW.nc, hands lev = 1 to the surface fields, and the 137
# model levels land in lev_2 where ICON cannot see them.  It then reports
# "Number of levels in file is 1 ... assuming the top 136 levels were cut off"
# and dies in prepare_lin_intp.  3-D fields first gives lev = 137, matching
# how iconremap lays its output out.
cdo -s -O merge \
    "${TMP}/T.nc" "${TMP}/U.nc" "${TMP}/V.nc" "${TMP}/W.nc" \
    "${TMP}/QV.nc" "${TMP}/QC.nc" "${TMP}/QI.nc" "${TMP}/QR.nc" "${TMP}/QS.nc" \
    $(ls "${TMP}"/*.nc | grep -vE '/(T|U|V|W|QV|QC|QI|QR|QS)\.nc$') \
    "$OUT"

echo
echo "Wrote $OUT"
cdo -s showname "$OUT" | tr -s ' ' '\n' | grep -v '^$' | sort | tr '\n' ' '
echo
ls -lh "$OUT"
