#!/bin/bash
# overnight_week_s8.md Phase 0 (2026-12-13): the days 16 and 22-25 Jan 2021 added for the one-week runs; existing subsets and
# MANIFEST.txt untouched: the new days go to merra2/raw_week with their own MANIFEST_week.txt (user decision 2026-12-13). Otherwise scripts/fetch_merra2_aer.sh:
# Patch 09 phase 1: MERRA-2 M2T1NXAER (tavg1_2d_aer_Nx, MERRA2_400 stream) subsets via NASA Earthdata OPeNDAP (DAP4),
# 2021-01-17..21, 70-140E (lon index 400-512), 10-60N (lat index 200-300), all 24 hourly records (HH:30).
# Authentication: curl -n (~/.netrc; never printed or copied) with the URS cookie jar. Login node, with timeouts.
# Output: merra2/raw/MERRA2_400.tavg1_2d_aer_Nx.<day>.subset.nc4 and merra2/MANIFEST.txt (sizes, SHA-256, date).
set -euo pipefail
OUT=${CINEI_WORK}/s8_icon/merra2
COLL=C1276812830-GES_DISC
VARS="TOTEXTTAU TOTSCATAU TOTANGSTR BCEXTTAU BCSCATAU OCEXTTAU OCSCATAU SUEXTTAU SUSCATAU DUEXTTAU DUSCATAU SSEXTTAU SSSCATAU"
CE="/lat[200:1:300];/lon[400:1:512];/time"
for v in $VARS; do CE="$CE;/$v[0:1:23][200:1:300][400:1:512]"; done
mkdir -p $OUT/raw_week
for day in 20210116 20210122 20210123 20210124 20210125; do
  fn=MERRA2_400.tavg1_2d_aer_Nx.$day.nc4
  f=$OUT/raw_week/MERRA2_400.tavg1_2d_aer_Nx.$day.subset.nc4
  url="https://opendap.earthdata.nasa.gov/collections/$COLL/granules/M2T1NXAER.5.12.4%3A$fn.dap.nc4"
  for try in 1 2 3; do
    code=$(curl -s -n -L -c ~/.urs_cookies -b ~/.urs_cookies -m 300 -G --data-urlencode "dap4.ce=$CE" -o "$f.part" -w "%{http_code}" "$url" || true)
    [ "$code" = "200" ] && { mv "$f.part" "$f"; break; }
    echo "$day try $try: HTTP $code" >&2; rm -f "$f.part"; sleep 5
  done
  [ -s "$f" ] || { echo "FAILED $day" >&2; exit 1; }
  echo "$day $(stat -c %s "$f") B"
done
{
  echo "# MERRA-2 M2T1NXAER subsets (NASA open data; GMAO 2015, DOI 10.5067/KLICLTZ8EM9D), CMR collection $COLL"
  echo "# source: NASA Earthdata OPeNDAP DAP4, granules M2T1NXAER.5.12.4:MERRA2_400.tavg1_2d_aer_Nx.YYYYMMDD.nc4"
  echo "# subset: lat[200:300] = 10..60N, lon[400:512] = 70..140E, time[0:23] (HH:30), variables: $VARS"
  echo "# downloaded $(date -u +%Y-%m-%dT%H:%MZ) on $(hostname -s) by scripts/fetch_merra2_aer.sh"
  echo "# size_bytes sha256 file"
  cd $OUT/raw_week
  for f in MERRA2_400.tavg1_2d_aer_Nx.*.subset.nc4; do echo "$(stat -c %s $f) $(sha256sum $f | cut -d' ' -f1) $f"; done
} > $OUT/MANIFEST_week.txt
cat $OUT/MANIFEST_week.txt
