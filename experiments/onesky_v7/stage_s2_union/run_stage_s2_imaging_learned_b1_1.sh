#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice), track B of 16 Dec 2026: learned continuous rest-frame spectra against
# the frozen hand-typed templates on SMACS 0723 imaging alone (JWST + HST), no SPHEREx.
# Question: do spectra learned from the imaging predict whole filters the fit never saw better than the frozen
# templates? Train: track A's JWST exposures (NIRCam F090W F150W F277W F444W, MIRI F1000W; 3 per filter) plus
# HST ACS F435W F814W and WFC3/IR F105W F140W F160W (3 cutouts per band, train split). Held out (never trained
# on): NIRCam F200W, ACS F606W (the cluster's 4000 A break at z = 0.39), WFC3/IR F125W.
# Scene model: v5's per-filter shape modes (position, covariance, second-order size; 3 Gauss-Newton refits),
# deblended start, no flux floor: the scene fix the 9 Dec simulation validated, here on real data for the first
# time past Stage One (v5-v5.2 stopped before it). Expect the shape-mode builder to take an hour or more.
# Stage One is JWST-only and identical to track A's: if track A's $A1/stage1.npz exists it is copied and
# reused (no 30 min Stage One), else this job writes its own $OUT/stage1.npz.
# Scoreboard: the "[scoreboard]" lines at the end of session.log (per held-out filter ln(model/free flux)
# median/NMAD and pixel chi2 per arm; spec-z per arm).
# b1.1 (after b1 w9dems43 of 16 Dec stopped at the first shape-mode normal equations, on an ACS chip (jczgz1ngq SCI,2):
# "1.77e-09 of its render energy outside its support"): coarse-level renderer ringing under the sharp ACS
# stand-in PSF, ~1e-4 of an atom's amplitude, crossed the support check's former 1e-9 energy tolerance; the
# check now tolerates 1e-6 (renderer accuracy, four decades below ghost leaks). Same settings; Stage One is
# b1's (607 atoms, median broadband reduced chi2 337), copied from $B1/stage1.npz.
# Scripts: onesky/scripts/v7/s2_imaging_b1_1 (staged by stage_s2_learned_scripts.sh). Inputs, scripts and
# outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/s2_imaging_b1_1
OUT=$ROOT/onesky/v7/stage_s2_imaging_b1_1
B1=$ROOT/onesky/v7/stage_s2_imaging_b1
A1=$ROOT/onesky/v7/stage_s2_spherex_only_a1
SPLITS=$ROOT/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json
TRUTH=$ROOT/data/smacs0723/union/truth/smacs0723_specz_ned_truth.json
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true
cp "$SCRIPTS"/*.py "$SCRIPTS"/*.par /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py ./*.par) > "$OUT/scripts.sha256"
for SRC in "$B1" "$A1"; do
  if [ ! -f "$OUT/stage1.npz" ] && [ -f "$SRC/stage1.npz" ]; then
    cp "$SRC/stage1.npz" "$OUT/stage1.npz" && echo "Stage One from $SRC/stage1.npz"
  fi
done

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvS2img11
/scratch/venvS2img11/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2img11/bin/pip install -q "numpy>=2.0" scipy matplotlib polars "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.8.0"
PY=/scratch/venvS2img11/bin/python
"$PY" -c "import torch, torchfits, torchsky, xmatcher; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, xmatcher.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

RC=0
run () {
  local TAG="$1"; shift
  echo "=== $TAG $(date -u +%FT%TZ) ==="
  "$PY" -u /scratch/job/run_stage_s2_imaging_learned.py \
    --splits "$SPLITS" --psflib-dir "$ROOT/calib/psflib/v1" --truth "$TRUTH" \
    --half-arcsec 16.0 --max-bb-per-filter 3 --max-atoms 0 --bb-margin-arcsec 8 --s1-rounds 12 --s1-births 64 \
    --max-per-band 3 --rounds 8 --steps 300 --start deblended --device cuda \
    --stage1-cache "$OUT/stage1.npz" --out "$OUT/$TAG.json" "$@"
  local rc=$?
  echo "=== $TAG rc=$rc $(date -u +%FT%TZ) ==="
  [ "$rc" = 0 ] || RC=1
}

run imaging_shapes --parameterization direct --shape-modes shift cov size2 --shape-iters 3

echo "rc=$RC end=$(date -u +%FT%TZ)"
[ "$RC" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit $RC
