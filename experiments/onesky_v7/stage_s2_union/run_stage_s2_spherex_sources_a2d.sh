#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice), track A run A2d (16 Dec 2026): which SMACS sources SPHEREx really
# measures, and whether the SPHEREx scene sits where JWST puts it.
# Why: A2c (stage_s2_spherex_sources_a2c) showed the SMACS redshift failures come mostly from the data: two of
# five cluster members undetected in SPHEREx though selected at predicted S/N 11 and 7 (the selection left
# out the faint-light fit), four of six kept atoms without spec-z selected on a single spurious JWST band,
# one member at 1.6x its JWST flux (a neighbour's light), the free fit at median reduced chi2 1.9
# (ROADMAP_AND_HANDOFF.md 5.15).
# What: A2c plus --selection a2d (predicted S/N with the faint light profiled; SPHEREx must detect each kept
# atom, matched filter S/N >= 5 on the training exposures) and --geometry-check (per SPHEREx exposure, the
# shift and PSF broadening that best fit its pixels against the JWST positions; "[geometry]" lines).
# Scripts: onesky/scripts/v7/s2_spherex_sources_a2d (staged by stage_s2_learned_scripts.sh). Inputs, scripts
# and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/s2_spherex_sources_a2d
OUT=$ROOT/onesky/v7/stage_s2_spherex_sources_a2d
SPLITS=$ROOT/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json
TRUTH=$ROOT/data/smacs0723/union/truth/smacs0723_specz_ned_truth.json
STAGE1=$ROOT/onesky/v7/stage_s2_spherex_only_a1/stage1.npz
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true
[ -f "$STAGE1" ] || { echo "missing $STAGE1 (A1's Stage One)"; exit 1; }
sha256sum "$STAGE1"
cp "$SCRIPTS"/*.py "$SCRIPTS"/*.par /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py ./*.par) > "$OUT/scripts.sha256"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvS2src2d
/scratch/venvS2src2d/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2src2d/bin/pip install -q "numpy>=2.0" scipy matplotlib polars "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.8.0"
PY=/scratch/venvS2src2d/bin/python
"$PY" -c "import torch, torchfits, torchsky, xmatcher; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, xmatcher.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

RC=0
run () {
  local TAG="$1"; shift
  echo "=== $TAG $(date -u +%FT%TZ) ==="
  # loader and Stage One arguments as A1 (the cache is checked against them); every SPHEREx exposure
  "$PY" -u /scratch/job/run_stage_s2_spherex_sources.py \
    --splits "$SPLITS" --psflib-dir "$ROOT/calib/psflib/v1" --truth "$TRUTH" \
    --half-arcsec 16.0 --max-bb-per-filter 3 --bb-margin-arcsec 8 \
    --max-atoms 0 --s1-rounds 12 --s1-births 64 --stage1-cache "$STAGE1" \
    --rounds 8 --steps 300 --start deblended --device cuda \
    --out "$OUT/$TAG.json" "$@"
  local rc=$?
  echo "=== $TAG rc=$rc $(date -u +%FT%TZ) ==="
  [ "$rc" = 0 ] || RC=1
}

run sources --spx-min-snr 5 --parameterization direct \
  --exposure-weights moderated --bound-tau --profile-dz 0.002 --diag \
  --selection a2d --geometry-check

echo "rc=$RC end=$(date -u +%FT%TZ)"
[ "$RC" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit $RC
