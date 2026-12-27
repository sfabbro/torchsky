#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice), track A of 16 Dec 2026: learned continuous rest-frame spectra against
# the frozen hand-typed templates on SPHEREx alone, on real SMACS 0723.
# Why: v1-v5.2 fitted JWST and SPHEREx together, and the JWST scene model (galaxy shapes) misses its pixels at
# reduced chi2 ~340, so every flux and spectrum inherited that error before any spectral comparison
# (ROADMAP_AND_HANDOFF.md 5.1-5.11). SPHEREx pixels are 6.2", where galaxy shapes barely matter.
# What: JWST Stage One fixes the atoms' positions and shapes (as in v5.2, which got through it: 653 atoms);
# the three arms (frozen, learned blind, learned with cross-fitted spec-z anchors) train on the SPHEREx training
# exposures alone (--fit-data spherex, no shape modes, deblended start, no flux floor). Scored on held-out
# SPHEREx exposures, on every JWST exposure (all held out: ln of model over free flux per filter), and on
# NED spec-z; the "[scoreboard]" lines at the end of session.log hold the headline numbers.
# Stage One is saved to $OUT/stage1.npz and reloaded when this launcher runs again (--stage1-cache).
# Scripts: onesky/scripts/v7/s2_spherex_only_a1 (staged by stage_s2_learned_scripts.sh). Inputs, scripts
# and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/s2_spherex_only_a1
OUT=$ROOT/onesky/v7/stage_s2_spherex_only_a1
SPLITS=$ROOT/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json
TRUTH=$ROOT/data/smacs0723/union/truth/smacs0723_specz_ned_truth.json
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true
cp "$SCRIPTS"/*.py "$SCRIPTS"/*.par /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py ./*.par) > "$OUT/scripts.sha256"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvS2spx1
/scratch/venvS2spx1/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2spx1/bin/pip install -q "numpy>=2.0" scipy matplotlib polars "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.8.0"
PY=/scratch/venvS2spx1/bin/python
"$PY" -c "import torch, torchfits, torchsky, xmatcher; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, xmatcher.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

RC=0
run () {
  local TAG="$1"; shift
  echo "=== $TAG $(date -u +%FT%TZ) ==="
  "$PY" -u /scratch/job/run_stage_s2_spherex_learned.py \
    --splits "$SPLITS" --psflib-dir "$ROOT/calib/psflib/v1" --truth "$TRUTH" \
    --half-arcsec 16.0 --max-bb-per-filter 3 --max-spx-per-det 16 --max-spx-tune-per-det 4 \
    --max-atoms 0 --bb-margin-arcsec 8 --s1-rounds 12 --s1-births 64 --rounds 8 --steps 300 --device cuda \
    --out "$OUT/$TAG.json" "$@"
  local rc=$?
  echo "=== $TAG rc=$rc $(date -u +%FT%TZ) ==="
  [ "$rc" = 0 ] || RC=1
}

run spherex_only --parameterization direct --flux-floor 0 --start deblended --fit-data spherex \
    --stage1-cache "$OUT/stage1.npz"

echo "rc=$RC end=$(date -u +%FT%TZ)"
[ "$RC" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit $RC
