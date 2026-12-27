#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice): learned continuous rest-frame spectra on real SMACS 0723
# JWST + SPHEREx LVF exposures, against the frozen hand-typed templates, on the same atoms.
# Arms (run_stage_s2_spherex_learned.py): frozen, learned (blind, shift-gauge prior), learned_anchored
# (NED spec-z anchors, 2-fold cross-fitted). Then a second pass with the neural-field parameterisation.
# v2 (after the negative v1 of 3 Dec): every Stage-One atom enters the spectral fit (v1 kept the 48 brightest
# of 325), the broadband cutouts reach 8" beyond the scored box so neighbours are pinned, Stage One has no
# birth cap and up to 12 rounds, the population fit runs 8 rounds (4 do not converge with ~150 blended atoms in
# simulation), the polish keeps its best state, and the runner reports train-pixel chi2.
# After the 4 Dec review: measured JWST throughputs instead of top-hats, projected polish steps (zero-weight
# atoms can return), anchored arm scored on spec-z-free refits of each fold.
# v3 (after v2 nrfkijbk of 5 Dec failed): without a birth cap Stage One never settled (3,200 atoms after 12
# rounds, thousands born and removed per round, median broadband reduced chi2 321) and the normal equations ran
# out of GPU memory. v3 restores v1's cap of 64 births per round, with 12 rounds instead of 6 so the 8"-wider
# broadband cutouts (2.25x v1's area) can reach v1's source density (~325 atoms in v1's box, at most ~770 here),
# fits every atom it keeps, and the normal-equation builder bounds its memory before allocating.
# v4 (after v3 wj94ewef of 6 Dec ran but came out negative): the scene model misses the JWST pixels at
# reduced chi2 ~350, so each filter's fluxes carry morphology biases of hundreds of sigma that outweighed
# SPHEREx and the spectral priors; learned spectra bent to fit them and the unseen F200W blew up. v4
# marginalises a fractional flux error per atom and filter, shared by the filter's exposures (exact Woodbury
# form), its size per filter by maximum likelihood: the frozen arm alternating with frozen fits, the learned
# arms with learned fits (--flux-floor ml-arm). New score: unseen-F200W model/free flux ratios. Direct
# parameterisation only (the field polish stalled in v3).
# Scripts: onesky/scripts/v7/s2_learned_v4 (staged by stage_s2_learned_scripts.sh). Inputs, scripts
# and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/s2_learned_v4
OUT=$ROOT/onesky/v7/stage_s2_spherex_learned_v4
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
python3 -m venv /scratch/venvS2learn4
/scratch/venvS2learn4/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2learn4/bin/pip install -q "numpy>=2.0" scipy matplotlib polars "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.8.0"
PY=/scratch/venvS2learn4/bin/python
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

run floor --parameterization direct --flux-floor ml-arm

echo "rc=$RC end=$(date -u +%FT%TZ)"
[ "$RC" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit $RC
