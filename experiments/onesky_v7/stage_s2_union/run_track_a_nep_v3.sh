#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice, fixed 16 cores / 64 GB), track A NEP run 3 (26 Dec 2026): learned
# against frozen rest-frame spectra on SPHEREx alone, at the NEP deep field, with WISE-anchored flux priors.
# Why: run 2's scene had no measured band past Euclid H (1.77 um), so its interpolation prior was flat beyond
# it and about twice too bright at 3-5 um. The WISE check (torchsky-nep-calib-d2, zigggw9i, 26 Dec) added
# CatWISE2020 W1/W2 (3.35, 4.60 um; 18,617 sources matched within 1.5"): SPHEREx then agrees with the catalogue
# prediction within a few per cent at 2.4-5 um (W1: stars 1.01, galaxies 1.08). Run 2 selected its fitted
# atoms by full-depth S/N from that flat prior; run 3 selects them, and marginalises their neighbours, with
# the WISE-anchored prior (its interpolation error re-estimated), and checks that the scoreboard holds.
# What: as run 2 (track_a_nep.py: scene, select, units, fit) on the scene of run 2 plus CatWISE: the WISE
# check's scene_wise.npz (same catalogues, same sources) when present, else built here. Frames from
# data/nep/spherex_l2; outputs under onesky/v7/track_a_nep_v3. Scripts: onesky/scripts/v7/track_a_nep_v3
# (stage_s2_learned_scripts.sh). Inputs, scripts and outputs under /arc/projects/astroai/torchsky/ only;
# /arc/projects/hats is read only. Rerunning resumes (skips scene, select and finished frames).
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_v3
OUT=$ROOT/onesky/v7/track_a_nep_v3
WISE_SCENE=$ROOT/onesky/v7/track_a_nep_v2/scene_wise.npz  # from the WISE check
FRAMES=$ROOT/data/nep/spherex_l2
HATS=/arc/projects/hats
ZENSUS=$HATS/zensus/20261019/zensus_20261019
RA=270.0
DEC=66.5607
REGION_DEG=${REGION_DEG:-0.25}   # SNE memory ~0.8 MB per fitted source: 0.25 deg ~ 3-6k sources
SCENE_DEG=${SCENE_DEG:-0.35}     # region + promotion margin (0.05) + a cell's reach
MAX_FRAMES=${MAX_FRAMES:-6000}   # n_eff ~ 53 visits per resolution element; 0 = every frame
UNIT_WORKERS=${UNIT_WORKERS:-8}
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
nvidia-smi -L || true
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"
echo "frames on arc: $(find "$FRAMES" -maxdepth 1 -name '*.fits' | wc -l)"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvNep3
/scratch/venvNep3/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvNep3/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvNep3/bin/python
"$PY" -c "import torch, torchfits, torchsky, xmatcher, polars; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, xmatcher.__version__, polars.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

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
echo "catalogues: $EUCLID | $EUCLID_PHOT | $HATS/gaia/dr3 | $UNIONS | $ZENSUS"

NEP="$PY -u /scratch/job/track_a_nep.py"
BASE=(--scene "$OUT/scene.npz" --out "$OUT")
step () { echo "=== $1 $(date -u +%FT%TZ) ==="; }
fail () { echo "FAILED at $1 rc=$2 $(date -u +%FT%TZ)"; exit 1; }

if [ ! -f "$OUT/scene.npz" ]; then
  step "scene (run 2's catalogues + CatWISE W1/W2)"
  if [ -f "$WISE_SCENE" ] && [ "$SCENE_DEG" = 0.35 ]; then
    cp "$WISE_SCENE" "$OUT/scene.part.npz" && cp "${WISE_SCENE%.npz}.json" "$OUT/scene.json" || fail scene $?
    mv "$OUT/scene.part.npz" "$OUT/scene.npz"
    echo "[scene] copied $WISE_SCENE"
  else
    CATWISE=$(hats_table "$HATS/catwise/2020")
    (cd /scratch/job && "$PY" -u catalog_scene.py --ra $RA --dec $DEC --radius "$SCENE_DEG" \
      --primary "euclid_dr1_mer=$EUCLID" \
      --joined "euclid_dr1_mer_photometry=$EUCLID_PHOT:object_id=object_id" \
      --joined "gaia_dr3=$HATS/gaia/dr3:gaia_id=source_id" \
      --matched "catwise2020=$CATWISE@1.5" \
      --pa-reference "unions_gaap=$UNIONS@0.5" \
      --out "$OUT/scene.npz") || fail scene $?
  fi
fi

if [ ! -f "$OUT/kept.npz" ]; then
  step select
  $NEP select "${BASE[@]}" --frames-dir "$FRAMES" --max-frames "$MAX_FRAMES" --region-deg "$REGION_DEG" \
    --heldout-frac 0.1 --snr-min 5 --kappa 0.3 --half 4 --promote-frames 16 --device cpu || fail select $?
fi

step "units ($UNIT_WORKERS workers)"
mkdir -p "$OUT/logs"
PIDS=()
for ((i = 0; i < UNIT_WORKERS; i++)); do
  OMP_NUM_THREADS=2 $NEP units "${BASE[@]}" --worker "$i/$UNIT_WORKERS" --threads 2 --device cpu \
    > "$OUT/logs/units_worker$i.log" 2>&1 &
  PIDS+=($!)
done
( while sleep 900; do echo "[units $(date -u +%FT%TZ)] $(find "$OUT/units" -name '*.npz' | wc -l) frames done"; done ) &
TICK=$!
URC=0
for p in "${PIDS[@]}"; do wait "$p" || URC=1; done
kill "$TICK" 2>/dev/null
echo "[units] $(find "$OUT/units" -name '*.npz' | wc -l) frames with units; worker rc=$URC"
grep -h '"failed"' -A3 "$OUT"/units_worker*of"$UNIT_WORKERS".json 2>/dev/null | head -20
[ "$URC" = 0 ] || fail units $URC

step fit
$NEP fit "${BASE[@]}" --zensus "$ZENSUS" --region-deg "$REGION_DEG" --arms frozen learned learned_anchored \
  --rounds 4 --steps 300 --folds 2 --device cuda || fail fit $?

echo "rc=0 end=$(date -u +%FT%TZ)"
echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit 0
