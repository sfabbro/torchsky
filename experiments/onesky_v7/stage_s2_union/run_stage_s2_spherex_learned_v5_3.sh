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
# v5 (after v4 ll33e9ik of 9 Dec ran but came out negative): the floors came out at 40-100 % and threw the
# JWST fluxes away. A simulation at SMACS source density reproduces that, and shows the flux errors are broad
# morphology errors (colour gradients, PSF), not outliers. v5 moves the fix into the scene model: every atom
# gets shape modes in every broadband filter (position, intrinsic covariance, second-order size, rendered
# through the exposure PSF), shared by the filter's exposures and profiled exactly (--shape-modes), about
# each atom's own shape in that filter, refitted first by up to 3 Gauss-Newton steps (--shape-iters 3;
# template-free; a step that worsens the filter's fit is undone). No flux floor: in the simulation the refit
# and modes bring every filter's free-flux fit to reduced chi2 ~1 (F1000W 14, from 442), and a floor on top
# still climbs to ~100 % because it also absorbs the hand templates' mismatch.
# The same simulation with the true spectra showed the population fit itself stalling at ~26x the truth's
# chi2 with 19 % of galaxies at wrong redshifts: its first sweep starts every atom at zero, and in a blend the
# first atom visited takes the blend's light at the blend's redshift, which no single-atom move undoes. v5
# starts every atom from its own deblended fluxes, every neighbour free in every exposure (exact profile;
# --start deblended): with the true spectra that start alone gives scatter 0.008, and two rounds reach the
# truth's chi2. From it, in the simulation, blind learned spectra beat the hand templates on every held-out
# score (F200W pixel chi2 5x lower, SPHEREx 10x, F200W flux-ratio scatter 0.159 -> 0.111). v1-v4 all used
# the zero start.
# v5.1 (after v5 w72zmn26 of 13 Dec stopped right after Stage One): the shape-mode builder's support check
# found 75 % of an atom's light inside a NIRCam F090W cutout but outside the atom's own support. The atom lay
# outside that exposure's cutout (another exposure sees it), and the renderer's padded grid is periodic: an
# atom more than ~two paddings outside a cutout wrapped back into it as a ghost on the opposite side. That
# has held for every exposure, in Stage One and in the normal equations of every earlier run (v1-v4), and
# went unseen in simulation, where every exposure covers the whole field. The renderer now drops off-grid
# placement points (exact: the PSF kernel is no longer than the padding), keeps atoms that straddle the grid
# edge on its finest level, and no longer caps the placement stencil at half the grid. Same settings as v5.
# v5.2 (after v5.1 zr7qwza9 of 15 Dec stopped in Stage One round 5): two faults of the v5.1 renderer fix.
# (1) The normalisation term of the position and covariance gradients summed only the placement points left
# on the grid, so every atom across a cutout edge got wrong slide gradients (its size gradient could change
# sign); the slide moves all atoms with one step length, so those rode along with the good moves. (2) A slide
# trial then made an atom so large (sigma ~300 native px) that its finest-grid stencil (radius 4660 cells)
# hit the renderer's fail-closed size bound, which stopped the job. Gradients now match finite differences
# to 1e-10 at the edges, and a stencil wider than the grid is evaluated on the grid's cells only, normalised
# over the whole lattice in closed form (Poisson summation): any atom size renders exactly at the cost of one
# grid. Before the stop, v5.1's Stage One (without ghosts) cut the broadband excess faster than v5 (+199 vs
# +1371 by round 4) but its 2nll stalled near 2.5e9 (v5: 1.56e9). Same settings as v5.
# v5.3 (after v5.2 j5eecb4c of 15 Dec passed Stage One: 653 atoms, median broadband reduced chi2 337 against
# v5's 381): it stopped in the first shape-mode normal equations, on the same F090W exposure as v5, with 5 %
# of an atom's energy "outside its support". Not a ghost: the check measured the energy left on the cutout
# outside the support box against the atom's own in-cutout energy, and an atom just outside the cutout (in the
# renderer's padding) has only round-off tails on it, so the ratio of two round-off numbers can be anything
# (up to ~5 in a test). The check now measures against the atom's energy as if it lay inside the cutout. Same
# settings as v5.
# Scripts: onesky/scripts/v7/s2_learned_v5_3 (staged by stage_s2_learned_scripts.sh). Inputs, scripts
# and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/s2_learned_v5_3
OUT=$ROOT/onesky/v7/stage_s2_spherex_learned_v5_3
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
python3 -m venv /scratch/venvS2learn53
/scratch/venvS2learn53/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2learn53/bin/pip install -q "numpy>=2.0" scipy matplotlib polars "torchfits>=1.3.3" "torchsky>=0.6.0" "xmatcher>=0.8.0"
PY=/scratch/venvS2learn53/bin/python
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

run shapes --parameterization direct --shape-modes shift cov size2 --shape-iters 3 --flux-floor 0 \
    --start deblended

echo "rc=$RC end=$(date -u +%FT%TZ)"
[ "$RC" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit $RC
