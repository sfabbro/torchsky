#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice), track A run A2b (16 Dec 2026): learned continuous rest-frame spectra
# against the frozen hand-typed templates on SPHEREx alone, on the SMACS 0723 sources SPHEREx can measure.
# Why: A2 (stage_s2_spherex_sources_a2) put learned ahead of frozen on typical held-out exposures and on JWST
# F150W/F200W, but one corrupt SPHEREx training exposure (2026W07_2A_0498 D6, 5.0 um: free-flux reduced chi2
# 184,000, the next worst 66) held 98.6 % of the training chi2 and bent every spectrum at 5 um; attenuation
# tau ran to 3-16 outside the profiled grid, so 9 of 14 frozen redshifts fell outside their own 95 % interval
# (ROADMAP_AND_HANDOFF.md 5.15).
# What: A2 with (1) each SPHEREx exposure's variances scaled by its free-flux reduced chi2 shrunk to the
# population (empirical Bayes, Smyth 2004; no threshold), (2) tau kept within the grid, (3) redshift profiles
# on a 0.002 z grid with each atom's fitted tau. Same Stage One (A1's stage1.npz), sources and splits as A2.
# The "[scoreboard]" lines at the end of session.log hold the headline numbers.
# Scripts: onesky/scripts/v7/s2_spherex_sources_a2b (staged by stage_s2_learned_scripts.sh). Inputs, scripts
# and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/s2_spherex_sources_a2b
OUT=$ROOT/onesky/v7/stage_s2_spherex_sources_a2b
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
python3 -m venv /scratch/venvS2src2b
/scratch/venvS2src2b/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2src2b/bin/pip install -q "numpy>=2.0" scipy matplotlib polars "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.8.0"
PY=/scratch/venvS2src2b/bin/python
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
  --exposure-weights moderated --bound-tau --profile-dz 0.002

echo "rc=$RC end=$(date -u +%FT%TZ)"
[ "$RC" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit $RC
