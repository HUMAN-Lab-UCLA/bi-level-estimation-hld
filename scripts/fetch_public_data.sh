#!/usr/bin/env bash
# Download the public inputs (about 170 MB) into data/raw, or into $HLDCAL_DATA/raw when it is set.
# Sources: U.S. Census Bureau (LEHD LODES 8, 2020 Gazetteer, ACS 2015-2019 summary file, TIGER/Line 2020).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="${HLDCAL_DATA:-$ROOT/data}/raw"
LODES=https://lehd.ces.census.gov/data/lodes/LODES8/ca
ACS=https://www2.census.gov/programs-surveys/acs/summary_file/2019
GAZ=https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer
TIGER=https://www2.census.gov/geo/tiger/TIGER2020/TRACT

fetch() {  # fetch URL DEST: skip files that are already there
  if [[ -s "$2" ]]; then echo "have $2"; return; fi
  mkdir -p "$(dirname "$2")"
  echo "get  $1"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

fetch "$LODES/od/ca_od_main_JT00_2019.csv.gz"  "$RAW/lodes/ca_od_main_JT00_2019.csv.gz"
fetch "$LODES/ca_xwalk.csv.gz"                  "$RAW/lodes/ca_xwalk.csv.gz"
fetch "$LODES/wac/ca_wac_S000_JT00_2019.csv.gz" "$RAW/lodes/ca_wac_S000_JT00_2019.csv.gz"
fetch "$LODES/rac/ca_rac_S000_JT00_2019.csv.gz" "$RAW/lodes/ca_rac_S000_JT00_2019.csv.gz"

fetch "$GAZ/2020_Gaz_tracts_national.zip" "$RAW/gazetteer/2020_Gaz_tracts_national.zip"
[[ -s "$RAW/gazetteer/2020_Gaz_tracts_national.txt" ]] || unzip -o -q "$RAW/gazetteer/2020_Gaz_tracts_national.zip" -d "$RAW/gazetteer"

for SEQ in 0022 0027; do
  fetch "$ACS/data/5_year_seq_by_state/California/Tracts_Block_Groups_Only/20195ca${SEQ}000.zip" "$RAW/acs/seq${SEQ}.zip"
  [[ -s "$RAW/acs/seq${SEQ}/e20195ca${SEQ}000.txt" ]] || unzip -o -q "$RAW/acs/seq${SEQ}.zip" -d "$RAW/acs/seq${SEQ}"
done
fetch "$ACS/documentation/geography/5yr_year_geo/ca.xlsx" "$RAW/acs/geography.xlsx"

fetch "$TIGER/tl_2020_06_tract.zip" "$RAW/tiger/tl_2020_06_tract.zip"

echo "public inputs are in $RAW; next: hldcal prepare lodes --raw $RAW/lodes --out ${RAW%/raw}/processed"
