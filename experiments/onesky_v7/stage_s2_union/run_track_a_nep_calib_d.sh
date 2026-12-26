#!/usr/bin/env bash
# CANFAR CPU job (flexible session, no GPU), track A NEP: SPHEREx against WISE at 3.4 and 4.6 um on run 2's
# cells, and the same check on cells redone with WISE-informed neighbours.
# Why: check c (torchsky-nep-calib-c, m2nb3rg6, 26 Dec) found SPHEREx at ~0.5 of every prior past 2.5 um,
# template priors included. Two causes remain: (1) run 2's cells subtracted neighbours with the flat
# interpolation prior (the scene has no band past Euclid H), which over-predicts most of them at 3-5 um and
# pushes the owners' fluxes down; (2) something on the SPHEREx side at long wavelengths (calibration, ePSF).
# Template extrapolation past the last band cannot settle it (template_prior.py docstring), measured bands can.
# What: (a) run 2's scene rebuilt with the same catalogues plus CatWISE2020 W1/W2 matched to its sources
# (scene_wise.npz; the job stops unless it holds the same sources in the same order); (b) run 2's cells
# calibrated against it (calibration_d.json): SPHEREx vs W1/W2 at their own wavelengths (at_band), and the
# interp / frozen / learned priors on one common selection; (c) the cells of the same 600 training frames
# redone with the interpolation prior on scene_wise (units_wise/) and calibrated again (calibration_e.json).
# SPHEREx matching WISE in (c) but not in (b) puts the gap on the neighbours; low in both, on SPHEREx.
# Reads onesky/v7/track_a_nep_v2 (scene.npz, kept.npz, units/, templates.npz) and the catalogues on
# /arc/projects/hats; writes scene_wise.npz, calibration_d.json, calibration_e.json, prior_*_wise.npz,
# units_wise/, units_wise_worker*.json and calib_d_session.log there, nothing else of run 2. Scripts:
# onesky/scripts/v7/track_a_nep_calib_d (stage_s2_learned_scripts.sh). Rerunning resumes (scene, priors and
# finished frames are kept).
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_calib_d
OUT=$ROOT/onesky/v7/track_a_nep_v2
HATS=/arc/projects/hats
RA=270.0
DEC=66.5607
SCENE_DEG=0.35                 # as run 2: the rebuilt scene must hold the same sources
WISE_RADIUS=${WISE_RADIUS:-1.5}  # arcsec, CatWISE row to its nearest scene source, one to one
CAL_FRAMES=${CAL_FRAMES:-600}  # training frames read (and redone), evenly spaced
CAL_SNR=${CAL_SNR:-20}         # predicted S/N of the compared sources
UNIT_WORKERS=${UNIT_WORKERS:-6}
JOB=/scratch/job_calib_d
for f in scene.npz kept.npz templates.npz DONE; do
  [ -f "$OUT/$f" ] || { echo "FAILED: $OUT/$f missing (run 2 not complete)"; exit 1; }
done
mkdir -p "$JOB"
exec > >(tee -a "$OUT/calib_d_session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
cp "$SCRIPTS"/*.py "$JOB/"
cp "$0" "$OUT/"
(cd "$JOB" && sha256sum ./*.py) > "$OUT/calib_d_scripts.sha256"
echo "run 2 unit files: $(find "$OUT/units" -name '*.npz' | wc -l)"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvCalibD
/scratch/venvCalibD/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvCalibD/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvCalibD/bin/python
"$PY" -c "import torch, torchfits, torchsky, xmatcher, numpy; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, xmatcher.__version__, numpy.__version__)"

step () { echo "=== $1 $(date -u +%FT%TZ) ==="; }
fail () { echo "FAILED at $1 rc=$2 $(date -u +%FT%TZ)"; exit 1; }
# a HATS collection's primary table (collection.properties -> hats_primary_table_url), else the folder itself
hats_table () {
  local d="$1" p
  if [ -f "$d/collection.properties" ]; then
    p=$(sed -n 's/^hats_primary_table_url *= *//p' "$d/collection.properties" | tr -d '[:space:]' | sed 's#/*$##')
    echo "$d/$p"
  else
    echo "$d"
  fi
}
EUCLID=$(hats_table "$HATS/euclid/dr1/mer_catalogue_deep_survey")
EUCLID_PHOT=$(hats_table "$HATS/euclid/dr1/mer_catalogue_deep_survey_photometry")
UNIONS=$(hats_table "$HATS/unions/gaap_sp_ugriz_photoz_ext")
CATWISE=$(hats_table "$HATS/catwise/2020")
echo "catalogues: $EUCLID | $EUCLID_PHOT | $HATS/gaia/dr3 | $UNIONS | $CATWISE"
NEP="$PY -u $JOB/track_a_nep.py"
SAME=(--same-sources-as "$OUT/scene.npz")
PRIORS=(--prior-tag wise --priors interp frozen learned --cal-common --cal-frames "$CAL_FRAMES" --cal-snr "$CAL_SNR")

if [ ! -f "$OUT/scene_wise.npz" ]; then
  step "scene + CatWISE"
  # run 2's scene arguments (run_track_a_nep_v2.sh) plus the matched CatWISE bands
  (cd "$JOB" && "$PY" -u catalog_scene.py --ra $RA --dec $DEC --radius "$SCENE_DEG" \
    --primary "euclid_dr1_mer=$EUCLID" \
    --joined "euclid_dr1_mer_photometry=$EUCLID_PHOT:object_id=object_id" \
    --joined "gaia_dr3=$HATS/gaia/dr3:gaia_id=source_id" \
    --matched "catwise2020=$CATWISE@$WISE_RADIUS" \
    --pa-reference "unions_gaap=$UNIONS@0.5" \
    --out "$OUT/scene_wise.part.npz") || fail scene $?
  mv "$OUT/scene_wise.part.json" "$OUT/scene_wise.json"
  mv "$OUT/scene_wise.part.npz" "$OUT/scene_wise.npz"
fi
"$PY" -c "import json, sys; m = json.load(open(sys.argv[1]))['meta']['matched']; print('[scene] matched:', [{k: v for k, v in x.items() if k != 'spec'} for x in m])" "$OUT/scene_wise.json"

step "calibrate run 2 cells against the WISE scene"
$NEP calibrate --scene "$OUT/scene_wise.npz" --out "$OUT" "${SAME[@]}" "${PRIORS[@]}" \
  --cal-name calibration_d.json --device cpu || fail calibrate_d $?

step "cells of the $CAL_FRAMES calibration frames redone with WISE-informed neighbours ($UNIT_WORKERS workers)"
PIDS=()
for ((i = 0; i < UNIT_WORKERS; i++)); do
  OMP_NUM_THREADS=2 $NEP units --scene "$OUT/scene_wise.npz" --out "$OUT" "${SAME[@]}" --prior interp \
    --units-dir units_wise --units-cal-frames "$CAL_FRAMES" --worker "$i/$UNIT_WORKERS" --threads 2 --device cpu \
    > "$JOB/units_wise_worker$i.log" 2>&1 &
  PIDS+=($!)
done
URC=0
for p in "${PIDS[@]}"; do wait "$p" || URC=1; done
tail -n 2 "$JOB"/units_wise_worker*.log
echo "[units_wise] $(find "$OUT/units_wise" -name '*.npz' | wc -l) frames; worker rc=$URC"
[ "$URC" = 0 ] || fail units_wise $URC

step "calibrate the redone cells"
$NEP calibrate --scene "$OUT/scene_wise.npz" --out "$OUT" "${SAME[@]}" "${PRIORS[@]}" --units-dir units_wise \
  --cal-name calibration_e.json --device cpu || fail calibrate_e $?

echo "rc=0 end=$(date -u +%FT%TZ)"
exit 0
