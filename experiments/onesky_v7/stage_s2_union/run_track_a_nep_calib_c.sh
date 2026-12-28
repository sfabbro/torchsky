#!/usr/bin/env bash
# CANFAR CPU job (flexible session, no GPU), track A NEP: template flux priors checked on run 2's cells.
# Why: check b (torchsky-nep-calib-b, agzbxhxl, 25 Dec) showed that the NEP scene has no measured band past
# Euclid H (1.77 um): the interpolation prior is flat beyond it and SPHEREx reads 0.4 of it at 3-5 um. A
# template prior (template_prior.py) fits a spectral model's latents to each source's photometry over a
# redshift grid and predicts its flux at any SPHEREx wavelength, with errors from the redshift posterior, the
# weights and a template mismatch delta from leave-one-band-out cross-validation. This run checks three priors
# on the same cells: interp (as run 2), frozen (the hand templates) and learned (run 2's learned densities,
# templates.npz). Which predicts SPHEREx past 1.8 um from the photometry alone is also a test of the learned
# spectra against the frozen ones on wavelengths the fit of each source never saw.
# What: reads onesky/v7/track_a_nep_v2 (scene.npz, kept.npz, units/, templates.npz) and writes
# calibration_c.json, calib_c_session.log, prior_frozen.npz and prior_learned.npz there; touches nothing else
# of run 2. Scripts: onesky/scripts/v7/track_a_nep_calib_c (stage_s2_learned_scripts.sh). Inputs, scripts and
# outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_calib_c
OUT=$ROOT/onesky/v7/track_a_nep_v2
CAL_FRAMES=${CAL_FRAMES:-600}  # training frames read, evenly spaced
CAL_SNR=${CAL_SNR:-20}         # predicted S/N of the compared sources
CAL_NAME=calibration_c.json
JOB=/scratch/job_calib_c
for f in scene.npz kept.npz templates.npz DONE; do
  [ -f "$OUT/$f" ] || { echo "FAILED: $OUT/$f missing (run 2 not complete)"; exit 1; }
done
mkdir -p "$JOB"
exec > >(tee -a "$OUT/calib_c_session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
cp "$SCRIPTS"/*.py "$JOB/"
cp "$0" "$OUT/"
(cd "$JOB" && sha256sum ./*.py) > "$OUT/calib_c_scripts.sha256"
echo "unit files: $(find "$OUT/units" -name '*.npz' | wc -l)"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvCalibC
/scratch/venvCalibC/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvCalibC/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvCalibC/bin/python
"$PY" -c "import torch, torchfits, torchsky, numpy; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, numpy.__version__)"

echo "=== calibrate $(date -u +%FT%TZ) ==="
"$PY" -u "$JOB/track_a_nep.py" calibrate --scene "$OUT/scene.npz" --out "$OUT" \
  --cal-frames "$CAL_FRAMES" --cal-snr "$CAL_SNR" --cal-name "$CAL_NAME" --priors interp frozen learned --device cpu || { echo "FAILED at calibrate rc=$? $(date -u +%FT%TZ)"; exit 1; }

echo "rc=0 end=$(date -u +%FT%TZ)"
exit 0
