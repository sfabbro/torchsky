#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice, fixed 16 cores / 64 GB), track A NEP run 5: stars and galaxies on their own
# spectra, redshifts with a prior learned from the field, and cells made without the bad SPHEREx pixels.
# Why: in run 4 learning improved the held-out light (mostly the stars') but not the redshifts. Simulated fields
# with run 4's brightnesses and redshifts show the same when stars and galaxies share four spectra; apart, failed
# redshifts drop by a quarter, and a prior on (redshift, dust, mix) learned from the field takes off another third.
# What, on the field, frames, sources and held-out frames of runs 3 and 4:
#   A  fits on run 3's cells, so that every arm compares with run 4 directly;
#   B  meanwhile, on the CPUs, the same cells made again by the fixed loader (persistence and unflagged dead pixels
#      masked); then the main fits on them.
# Arms: frozen+pub, learned+pub (as run 4), frozen+split, learned+split and other starts @1, @2 of it (A only).
#   +split            four spectra learned from 129 Brown et al. 2014 galaxies for the galaxies, three from
#                     Castelli & Kurucz atmospheres for the stars
#   --field-prior     every arm's redshifts also scored under the prior the field teaches (population_prior.py)
# Reads onesky/v7/track_a_nep_v3 (writes nothing there); writes onesky/v7/track_a_nep_v5/{fit_old_cells,cells,
# fit_new_cells}. Scripts: onesky/scripts/v7/track_a_nep_v5 (stage_s2_learned_scripts.sh). Rerunning resumes.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_v5
OUT=$ROOT/onesky/v7/track_a_nep_v5
ZENSUS=/arc/projects/hats/zensus/20261019/zensus_20261019
REGION_DEG=0.25  # as runs 3 and 4
RUN=$ROOT/onesky/v7/track_a_nep_v3
UNIT_WORKERS=${UNIT_WORKERS:-7}
for f in "$RUN/scene.npz" "$RUN/kept.npz" "$RUN/DONE" "$SCRIPTS/population_prior.py" \
  "$SCRIPTS/published_templates_k4.json" "$SCRIPTS/published_templates_split.json"; do
  [ -f "$f" ] || { echo "FAILED: $f missing"; exit 1; }
done
[ -f "$OUT/DONE" ] && { echo "$OUT done already"; exit 0; }
CELLS=$OUT/cells
mkdir -p "$CELLS/logs" "$OUT/fit_old_cells" "$OUT/fit_new_cells" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
nvidia-smi -L || true
cp "$SCRIPTS"/*.py "$SCRIPTS"/*.json /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py ./*.json) > "$OUT/scripts.sha256"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvNep5
/scratch/venvNep5/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvNep5/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvNep5/bin/python
"$PY" -c "import torch, torchfits, torchsky, xmatcher, polars; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, xmatcher.__version__, polars.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
NEP="$PY -u /scratch/job/track_a_nep.py"
step () { echo "=== $1 $(date -u +%FT%TZ) ==="; }

fits () {  # fits RUN_DIR RESULTS_DIR WORKERS ARM...
  local run=$1 res=$2 workers=$3
  shift 3
  [ -f "$res/DONE" ] && { echo "$res done already"; return 0; }
  $NEP fit --scene "$RUN/scene.npz" --out "$run" --results-dir "$res" --zensus "$ZENSUS" \
    --region-deg "$REGION_DEG" --rounds 4 --steps 300 --device cuda --star-z0 --repeat-weights \
    --workers "$workers" --field-prior --arms "$@" && echo "OK $(date -u +%FT%TZ)" > "$res/DONE"
}

# B, first half: the same selection (sources, frames, held-out frames), cells from the fixed loader
cp "$RUN/kept.npz" "$RUN/select.json" "$CELLS/" || { echo "FAILED: selection"; exit 1; }
step "cells ($UNIT_WORKERS workers, in the background)"
PIDS=()
for ((i = 0; i < UNIT_WORKERS; i++)); do
  OMP_NUM_THREADS=2 nice -n 5 $NEP units --scene "$RUN/scene.npz" --out "$CELLS" --worker "$i/$UNIT_WORKERS" \
    --threads 2 --device cpu > "$CELLS/logs/units_worker$i.log" 2>&1 &
  PIDS+=($!)
done

step "A: fits on run 3's cells"
fits "$RUN" "$OUT/fit_old_cells" 4 frozen+pub learned+pub frozen+split learned+split learned+split@1 learned+split@2
ARC=$?
echo "[A] rc=$ARC $(date -u +%FT%TZ)"

step "waiting for the cells"
( while sleep 900; do echo "[cells $(date -u +%FT%TZ)] $(find "$CELLS/units" -name '*.npz' | wc -l) frames done"; done ) &
TICK=$!
URC=0
for p in "${PIDS[@]}"; do wait "$p" || URC=1; done
kill "$TICK" 2>/dev/null
WANT=$("$PY" -c "import numpy as np, sys; print(len(np.load(sys.argv[1])['frames']))" "$CELLS/kept.npz")
HAVE=$(find "$CELLS/units" -name '*.npz' | wc -l)
echo "[cells] $HAVE of $WANT frames; worker rc=$URC"
grep -h '"failed"' -A3 "$CELLS"/units_worker*of"$UNIT_WORKERS".json 2>/dev/null | head -20
# a few frames may fail to read; many missing would make another field of it
if [ "$URC" != 0 ] || [ "$HAVE" -lt $((WANT * 99 / 100)) ]; then
  echo "FAILED at cells $(date -u +%FT%TZ)"
  exit 1
fi

step "B: fits on the new cells"
fits "$CELLS" "$OUT/fit_new_cells" 16 frozen+pub learned+pub frozen+split learned+split
BRC=$?
rc=$((ARC != 0 || BRC != 0))
[ "$rc" -eq 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
echo "rc=$rc end=$(date -u +%FT%TZ)"
exit $rc
