#!/usr/bin/env bash
# CANFAR CPU job (flexible session, no GPU), track A NEP: the catalogue calibration check on run 2's cells.
# Why: run 2 (track_a_nep_v2, dao63eu8) logged SPHEREx free fluxes against the catalogue prior at 0.62-1.43 by
# wavelength, but it chose the compared sources by their measured S/N, which biases the ratio upward, and it
# did not split stars from galaxies. `track_a_nep.py calibrate` repeats the check on the units run 2 already
# computed, choosing sources by their predicted S/N (prior mean / error), by detector, wavelength, class
# (Gaia stars, galaxies) x wavelength and class x AB magnitude. The result sets how the neighbour priors are
# calibrated against SPHEREx before run 3.
# What: reads onesky/v7/track_a_nep_v2 (scene.npz, kept.npz, units/) and writes calibration.json and
# calib_session.log there; touches nothing else of run 2. Scripts: onesky/scripts/v7/track_a_nep_calib
# (stage_s2_learned_scripts.sh). Inputs, scripts and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_calib
OUT=$ROOT/onesky/v7/track_a_nep_v2
CAL_FRAMES=${CAL_FRAMES:-200}  # training frames read, evenly spaced
CAL_SNR=${CAL_SNR:-20}         # predicted S/N of the compared sources
JOB=/scratch/job_calib
for f in scene.npz kept.npz DONE; do
  [ -f "$OUT/$f" ] || { echo "FAILED: $OUT/$f missing (run 2 not complete)"; exit 1; }
done
mkdir -p "$JOB"
exec > >(tee -a "$OUT/calib_session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
cp "$SCRIPTS"/*.py "$JOB/"
cp "$0" "$OUT/"
(cd "$JOB" && sha256sum ./*.py) > "$OUT/calib_scripts.sha256"
echo "unit files: $(find "$OUT/units" -name '*.npz' | wc -l)"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvCalib
/scratch/venvCalib/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvCalib/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvCalib/bin/python
"$PY" -c "import torch, torchfits, torchsky, numpy; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, numpy.__version__)"

echo "=== calibrate $(date -u +%FT%TZ) ==="
"$PY" -u "$JOB/track_a_nep.py" calibrate --scene "$OUT/scene.npz" --out "$OUT" \
  --cal-frames "$CAL_FRAMES" --cal-snr "$CAL_SNR" --device cpu || { echo "FAILED at calibrate rc=$? $(date -u +%FT%TZ)"; exit 1; }

echo "rc=0 end=$(date -u +%FT%TZ)"
exit 0
