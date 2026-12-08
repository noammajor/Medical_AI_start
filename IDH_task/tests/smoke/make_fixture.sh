#!/usr/bin/env bash
# Builds tests/smoke/data/{train/IDH+,train/IDH-,test}/ out of symlinks to the 3 downloaded
# public slides, named like TCGA barcodes. Two fake patients have 2 slides each, so the
# patient-grouped CV and per-case patch counts are exercised. Labels are FAKE.
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="$S/raw_slides"
for f in CMU-1-Small-Region.svs CMU-1.svs CMU-3.svs; do
  [ -f "$R/$f" ] || { echo "missing $R/$f — download from https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/" >&2; exit 1; }
done
rm -rf "$S/data"; mkdir -p "$S/data/train/IDH+" "$S/data/train/IDH-" "$S/data/test"
SR="$R/CMU-1-Small-Region.svs"
ln -s "$R/CMU-1.svs" "$S/data/train/IDH+/TCGA-AA-0001-01Z-00-DX1.svs"
ln -s "$SR"          "$S/data/train/IDH+/TCGA-AA-0001-01Z-00-DX2.svs"   # same patient, 2nd slide
ln -s "$SR"          "$S/data/train/IDH+/TCGA-AA-0002-01Z-00-DX1.svs"
ln -s "$SR"          "$S/data/train/IDH+/TCGA-AA-0003-01Z-00-DX1.svs"
ln -s "$R/CMU-3.svs" "$S/data/train/IDH-/TCGA-BB-0001-01Z-00-DX1.svs"
ln -s "$SR"          "$S/data/train/IDH-/TCGA-BB-0001-01Z-00-DX2.svs"   # same patient, 2nd slide
ln -s "$SR"          "$S/data/train/IDH-/TCGA-BB-0002-01Z-00-DX1.svs"
ln -s "$SR"          "$S/data/train/IDH-/TCGA-BB-0003-01Z-00-DX1.svs"
ln -s "$SR"          "$S/data/test/TCGA-CC-0001-01Z-00-DX1.svs"
ln -s "$SR"          "$S/data/test/TCGA-CC-0002-01Z-00-DX1.svs"
find "$S/data" -name '*.svs' | sort
echo "fixture ready: 8 train (4 IDH+ / 4 IDH-, 6 patients) + 2 test"
