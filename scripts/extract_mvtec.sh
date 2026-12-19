#!/bin/bash
# Extract MVTec AD archives into datasets/MVTecAD and check every category.
# Works with the single full archive (mvtec_anomaly_detection.tar.xz, about 4.9 GB) or with per-category
# archives (bottle.tar.xz, cable.tar.xz, ...). Download them from https://www.mvtec.com/company/research/datasets/mvtec-ad
# Usage: bash scripts/extract_mvtec.sh                 (looks in ~/Downloads)
#        bash scripts/extract_mvtec.sh /path/to/folder (folder that holds the .tar.xz files)
set -e
cd "$(dirname "$0")/.."
SRC=${1:-$HOME/Downloads}
DEST=datasets/MVTecAD
mkdir -p "$DEST"
shopt -s nullglob
found=0
for f in "$SRC"/mvtec_anomaly_detection.tar.xz "$SRC"/{bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper}.tar.xz; do
  [ -f "$f" ] || continue
  found=1
  echo "extracting $(basename "$f") ..."
  tar -xf "$f" -C "$DEST"
done
[ $found = 1 ] || echo "No MVTec AD .tar.xz found in $SRC (already extracted? the check below still runs)"
echo
printf "%-11s %6s %6s %6s  %s\n" category train test masks status
for c in bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper; do
  d="$DEST/$c"
  if [ -d "$d/train/good" ]; then
    tr=$(find "$d/train/good" -name '*.png' | wc -l | tr -d ' ')
    te=$(find "$d/test" -name '*.png' | wc -l | tr -d ' ')
    gt=$(find "$d/ground_truth" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')
    printf "%-11s %6s %6s %6s  %s\n" $c $tr $te $gt ok
  else
    printf "%-11s %6s %6s %6s  %s\n" $c - - - missing
  fi
done
