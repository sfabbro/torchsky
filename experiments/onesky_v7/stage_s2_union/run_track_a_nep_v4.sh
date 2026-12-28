#!/usr/bin/env bash
# CANFAR GPU job (one 40 GB MIG slice, fixed 16 cores / 64 GB), track A NEP run 4: do learned spectra beat frozen
# ones when both start from published spectra?
# Why: in runs 2, 3 and the repeat both arms started from hand-typed templates that miss real galaxies by 41%
# (median) and set every redshift ~0.15 (1+z) too high; single bad frames held 92% of the held-out chi2.
# What: fits only, on the cells run 3 already made (track_a_nep.py fit --results-dir), with
#   +pub              four spectra learned from 129 Brown et al. 2014 galaxies and Castelli & Kurucz stars
#   --star-z0         Gaia stars held at redshift 0 in every arm
#   --repeat-weights  each cell weighed by its agreement with the same source at the same wavelength in the
#                     training frames; no template enters, the weights are the same in every arm
# Arms: frozen (hand-typed, for continuity with run 3), frozen+pub, learned+pub from three starts, and
# learned_anchored+pub. Every arm is also scored on run 3's weights (chi2_per_row_pixel_noise) and with one
# cross-fitted redshift offset removed.
# Reads onesky/v7/track_a_nep_v3 (writes nothing there); writes onesky/v7/track_a_nep_v4.
# Scripts: onesky/scripts/v7/track_a_nep_v4 (stage_s2_learned_scripts.sh).
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_nep_v4
OUT=$ROOT/onesky/v7/track_a_nep_v4
ZENSUS=/arc/projects/hats/zensus/20261019/zensus_20261019
REGION_DEG=0.25  # as run 3
RUN=$ROOT/onesky/v7/track_a_nep_v3
for f in "$RUN/scene.npz" "$RUN/kept.npz" "$RUN/DONE" "$SCRIPTS/published_templates_k4.json"; do
  [ -f "$f" ] || { echo "FAILED: $f missing"; exit 1; }
done
[ -f "$OUT/DONE" ] && { echo "$OUT done already"; exit 0; }
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
nvidia-smi -L || true
cp "$SCRIPTS"/*.py "$SCRIPTS"/*.json /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py ./*.json) > "$OUT/scripts.sha256"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvNep4
/scratch/venvNep4/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvNep4/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.7.2"
PY=/scratch/venvNep4/bin/python
"$PY" -c "import torch, torchfits, torchsky, xmatcher, polars; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, xmatcher.__version__, polars.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

"$PY" -u /scratch/job/track_a_nep.py fit --scene "$RUN/scene.npz" --out "$RUN" --results-dir "$OUT" \
  --zensus "$ZENSUS" --region-deg "$REGION_DEG" --rounds 4 --steps 300 --device cuda \
  --star-z0 --repeat-weights --workers 16 \
  --arms frozen frozen+pub learned+pub learned+pub@1 learned+pub@2 learned_anchored+pub
rc=$?
[ "$rc" -eq 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
echo "rc=$rc end=$(date -u +%FT%TZ)"
exit $rc
