#!/usr/bin/env bash
# CANFAR CPU job (flexible session, no GPU), track A NEP: follow-up of the calibration check on run 2's cells.
# Why: the first check (torchsky-nep-calib, hian9nna, 22 Dec) found SPHEREx free fluxes at 1.2-1.4x the
# catalogue prior below 1.9 um and 0.4-0.6x past 2.4 um, for Gaia stars and galaxies alike. Either the
# catalogue's long-wavelength bands (Euclid MER's IRAC ch1/ch2 template fits scaled to total) are too bright,
# or SPHEREx's long detectors (D4-D6) read too faint. This run tells them apart: (1) SPHEREx against each
# catalogue band's own flux at that band's wavelength, no interpolation (at_band); (2) each detector's range
# in five steps, so a jump between the end of one detector and the start of the next shows on the SPHEREx
# side (by_detector_sub); (3) the catalogue's own colours against Ks with no SPHEREx at all (scene_colours:
# FGK stars have F(3.6)/F(Ks) ~ 0.44 and F(4.5)/F(Ks) ~ 0.27 in AB). 600 frames instead of 200.
# What: reads onesky/v7/track_a_nep_v2 (scene.npz, kept.npz, units/) and writes calibration_b.json and
# calib_b_session.log there; touches nothing else of run 2. Scripts: onesky/scripts/v7/track_a_nep_calib_b
# (stage_s2_learned_scripts.sh). Inputs, scripts and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_calib_b
OUT=$ROOT/onesky/v7/track_a_nep_v2
CAL_FRAMES=${CAL_FRAMES:-600}  # training frames read, evenly spaced
CAL_SNR=${CAL_SNR:-20}         # predicted S/N of the compared sources
CAL_NAME=calibration_b.json
JOB=/scratch/job_calib_b
for f in scene.npz kept.npz DONE; do
  [ -f "$OUT/$f" ] || { echo "FAILED: $OUT/$f missing (run 2 not complete)"; exit 1; }
done
mkdir -p "$JOB"
exec > >(tee -a "$OUT/calib_b_session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
cp "$SCRIPTS"/*.py "$JOB/"
cp "$0" "$OUT/"
(cd "$JOB" && sha256sum ./*.py) > "$OUT/calib_b_scripts.sha256"
echo "unit files: $(find "$OUT/units" -name '*.npz' | wc -l)"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvCalibB
/scratch/venvCalibB/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvCalibB/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvCalibB/bin/python
"$PY" -c "import torch, torchfits, torchsky, numpy; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, numpy.__version__)"

echo "=== calibrate $(date -u +%FT%TZ) ==="
"$PY" -u "$JOB/track_a_nep.py" calibrate --scene "$OUT/scene.npz" --out "$OUT" \
  --cal-frames "$CAL_FRAMES" --cal-snr "$CAL_SNR" --cal-name "$CAL_NAME" --device cpu || { echo "FAILED at calibrate rc=$? $(date -u +%FT%TZ)"; exit 1; }

echo "rc=0 end=$(date -u +%FT%TZ)"
exit 0
