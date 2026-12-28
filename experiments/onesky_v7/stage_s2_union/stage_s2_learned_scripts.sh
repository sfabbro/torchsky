#!/usr/bin/env bash
# Flatten the scripts of the learned rest-frame Stage S2 job into one directory, for upload with vcp:
#   bash stage_s2_learned_scripts.sh /tmp/s2_spherex_sources_a2d
#   vcp /tmp/s2_spherex_sources_a2d/* arc:projects/astroai/torchsky/onesky/scripts/v7/s2_spherex_sources_a2d/
# Runs on any machine with a torchsky checkout; reads no data.
set -euo pipefail
DEST=${1:?destination directory}
HERE=$(cd "$(dirname "$0")" && pwd)
V7=$(dirname "$HERE")
mkdir -p "$DEST"
for d in protocol_v2 test1_f6 test2_solver test3_spectra stage_s2_union test6_measurement test7_multi_instrument; do
  for f in "$V7/$d"/*.py; do
    case "$(basename "$f")" in test_*) continue ;; esac
    cp "$f" "$DEST/"
  done
done
cp "$HERE"/run_stage_s2_spherex_learned_v*.sh "$HERE"/run_stage_s2_spherex_only_*.sh "$HERE"/run_stage_s2_imaging_learned_b*.sh "$DEST/"
cp "$HERE"/filter_curves/*.par "$DEST/"  # measured broadband throughputs (FILTER_CURVE_DIR when flat)
cp "$V7"/test3_spectra/published_templates_k*.json "$DEST/"  # starting spectra (published_templates.py)
cp "$HERE"/run_stage_s2_spherex_sources_*.sh "$HERE"/run_track_a_*.sh "$DEST/"  # track A run A2 onwards, scouting
(cd "$DEST" && sha256sum ./*.py ./*.par ./*.json > scripts.sha256)
echo "staged $(ls "$DEST"/*.py | wc -l) scripts in $DEST (commit $(git -C "$V7" rev-parse --short HEAD))"
