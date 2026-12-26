#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice, fixed 16 cores / 64 GB), track A NEP: is run 3's scoreboard robust?
# Why: in run 3 (t9rqj6oi, 26 Dec 2026, WISE-anchored priors) the learned arm's spec-z outliers fell to 29%
# from run 2's 89%, on one fit each; and the held-out chi2 per row (~35, null 540 against run 2's 156 on nearly
# the same sources) may be set by a few bright stars.
# What: fits only, on the cells runs 2 and 3 already made (track_a_nep.py fit --results-dir):
#   run3/  frozen, learned (both as run 3) and learned@1, learned@2 (other starts: jittered templates, same
#          shift gauge), each scored source by source (stars, galaxies, AB bins, one vote per source)
#   run2/  learned@1, learned@2 on run 2's cells: do its redshifts fail from every start?
# Outliers near 29% from every start on run 3's cells and near 89% on run 2's put the change on the inputs;
# a mix on either puts it on the start.
# Reads onesky/v7/track_a_nep_v2 and _v3 (writes nothing there); writes onesky/v7/track_a_nep_repeat.
# Scripts: onesky/scripts/v7/track_a_nep_repeat (stage_s2_learned_scripts.sh). A rerun skips a finished half.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_repeat
OUT=$ROOT/onesky/v7/track_a_nep_repeat
ZENSUS=/arc/projects/hats/zensus/20261019/zensus_20261019
REGION_DEG=0.25  # as runs 2 and 3
for r in v2 v3; do
  for f in scene.npz kept.npz DONE; do
    [ -f "$ROOT/onesky/v7/track_a_nep_$r/$f" ] || { echo "FAILED: track_a_nep_$r/$f missing"; exit 1; }
  done
done
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
nvidia-smi -L || true
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvNepRep
/scratch/venvNepRep/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvNepRep/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvNepRep/bin/python
"$PY" -c "import torch, torchfits, torchsky, xmatcher, polars; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, xmatcher.__version__, polars.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

fit () {  # run folder, results folder, arms...
  local run=$ROOT/onesky/v7/$1 dst=$OUT/$2
  shift 2
  [ -f "$dst/DONE" ] && { echo "=== $dst done already ==="; return; }
  echo "=== $dst: $* $(date -u +%FT%TZ) ==="
  "$PY" -u /scratch/job/track_a_nep.py fit --scene "$run/scene.npz" --out "$run" --results-dir "$dst" \
    --zensus "$ZENSUS" --region-deg "$REGION_DEG" --arms "$@" --rounds 4 --steps 300 --device cuda \
    || { echo "FAILED at $dst rc=$? $(date -u +%FT%TZ)"; exit 1; }
  echo "OK $(date -u +%FT%TZ)" > "$dst/DONE"
}
fit track_a_nep_v3 run3 frozen learned learned@1 learned@2
fit track_a_nep_v2 run2 learned@1 learned@2

echo "rc=0 end=$(date -u +%FT%TZ)"
exit 0
