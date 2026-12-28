#!/usr/bin/env bash
# CANFAR CPU job (fixed 16 cores / 64 GB, no GPU), track A NEP: where does the held-out light that no arm
# explains come from?
# Why: the repeat check (torchsky-nep-repeat, c40h8fjt, 27 Dec 2026) found 1% of the sources holding 92-94% of
# run 3's held-out chi2, many with ~100% residuals and the same chi2 in every arm. They are not pieces of the
# Cat's Eye nebula and are not near bright stars (checked 28 Dec), so the cause is in single frames or pixels.
# What (diag_unexplained_light.py): the held-out residuals cell by cell (one source in one frame), each cell
# against the same source at the same wavelength in the training frames, the arms' scores without the cells
# that disagree, and the Level-2 flags and pixels of the 40 worst cells.
# Reads onesky/v7/track_a_nep_v3 (scene, selection, units), onesky/v7/track_a_nep_repeat/run3 (fits) and the
# Level-2 frames; writes only onesky/v7/track_a_nep_light (light.json, session.log).
# Scripts: onesky/scripts/v7/track_a_nep_light (stage_s2_learned_scripts.sh).
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_light
RUN=$ROOT/onesky/v7/track_a_nep_v3
FITS=$ROOT/onesky/v7/track_a_nep_repeat/run3
OUT=$ROOT/onesky/v7/track_a_nep_light
WORKERS=${WORKERS:-16}
for f in "$RUN/scene.npz" "$RUN/kept.npz" "$RUN/DONE" "$FITS/fit_frozen.npz" "$FITS/model_learned.npz" "$FITS/DONE"; do
  [ -f "$f" ] || { echo "FAILED: $f missing"; exit 1; }
done
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

# one BLAS thread per worker process; the main process sets its own torch threads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvNepLight
/scratch/venvNepLight/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvNepLight/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvNepLight/bin/python
"$PY" -c "import torch, torchfits, torchsky, numpy; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, numpy.__version__)"

"$PY" -u /scratch/job/diag_unexplained_light.py --scene "$RUN/scene.npz" --out "$RUN" --fit-dir "$FITS" \
  --arms frozen learned --train-frames 2000 --worst 40 --workers "$WORKERS" --report "$OUT/light.json"
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)"
exit $rc
