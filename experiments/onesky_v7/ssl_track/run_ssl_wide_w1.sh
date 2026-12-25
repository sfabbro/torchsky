#!/usr/bin/env bash
# CANFAR GPU job, self-supervised track on wide-survey coadds, W1 pilot.
# Region: HSC-SSP PDR3 Deep/UltraDeep COSMOS with CLAUDS u/u* and UltraVISTA DR6.
# 1. the track's tests (synthetic, CPU) as a gate;
# 2. the region manifest: HSC patches of the COSMOS tracts from the flat pdr3_dud directory,
#    CLAUDS and UltraVISTA from external_bands.parquet. CLAUDS tiles stay in the vault
#    (vos:clauds/tilesv5) and are fetched on first use into the job's scratch (needs the
#    session's CADC proxy certificate; one tile is fetched up front as a probe);
#    EXTERNAL=UltraVISTA runs the pilot without them;
# 3. calibrate: per coadd, once, the zero point (HSC: the persisted PhotoCalib), mask bits,
#    WCS cards, noise and weight scales; failures are listed and dropped (at most 5 %); CLAUDS
#    tiles must sit on the HSC grid;
# 4. describe one file per survey and band (HDUs, mask planes, cards), a read-only record;
#    4v. vault and staged files copied to scratch in parallel (PREFETCH_WORKERS);
#    PROFILE=1: 4p. read profile, seconds to read a window per survey and band in place on
#    /arc and from a local copy (diagnostic);
#    4a. how the HSC variance planes follow the image noise (variance-audit, diagnostic);
#    REGION_FROM=<earlier run dir> reuses its manifest, calibration and record instead of
#    steps 2-4 (same session: its vault cache is still on scratch);
#    PROBES_FROM=<earlier run dir> runs only the probes (steps 8-10) of that run's first model
#    and cross-band control, in place of steps 4c-7 (whose reports it copies for the digest);
#    REGION_FROM then defaults to it;
#    RESCORE_FROM=<earlier run dir> only recomputes the cross-band control on the boxes of
#    that run's predictions (refitted when its inputs or the control's model changed:
#    `control`) and scores them again, in place of steps 4c-7, then reruns the redshift
#    probes (10, 10b) on that run's saved spec-z embeddings when it has them (no training,
#    no prediction, no embedding; DEVICE=cpu will do); its predictions and embeddings are
#    linked, never changed; REGION_FROM then defaults to it;
# 4c. BATCH=auto (on CUDA): the largest training batch of BATCH_SIZES whose measured peak
#    stays within FIT_BUDGET of the GPU's memory (GPU slices differ: 40 GB MIG slices now),
#    on train-cell windows, written to batch_fit.json (default: 8, see BATCH below);
# 5. first model: plain transformer, completion loss, band holdout, windows wholly inside
#    train cells, early stopping on stop cells; STEPS defaults to a pilot that measures
#    throughput;
# 6. predictions of the tune cells (model and the linear cross-band control), box by box;
# 7. scores of both on identical pixels, bootstrapped over sky cells, with the seed range of
#    the model over SEEDS;
# 8-10 (PROBES=1; EMBED_PROBES=0 keeps step 8 only): injection probe of the predicted band
#    in tune cells; grid embeddings of train and tune cells with the untrained control and
#    the position-leak probe; then the
#    redshift probe: by default the field's zensus spectroscopic redshifts (HATS catalogues
#    under ZENSUS_DIR; `specz` reads only the partitions that touch the field and keeps rows
#    on the coadds; good redshifts are wspec >= 0.9 and z >= 0.01), fitted on train-cell
#    objects of merged_specz and scored on tune-cell objects of merged_specz and, apart, of
#    merged_specz_holdout (other surveys: an independent test, with the apertures of
#    HOLDOUT_AP_BANDS only, reported as underpowered rather than failing when too few of its
#    objects are measured); or SPECZ=<table> (with
#    SPECZ_RA, SPECZ_DEC, SPECZ_Z, SPECZ_KEEP, SPECZ_WHERE). Labels enter only at that step. With
#    EXT_BACKBONE=<Hugging Face id> (e.g. facebook/dinov2-small; `stub` in dry runs), a frozen
#    external backbone embedded at the same positions is probed too (gate G2). With zensus,
#    the published CLAUDS photo-z (Desprez et al. 2023: Phosphoros on HSC-pipeline photometry,
#    all bands and u+grizy, and LePhare on SExtractor photometry; in the CLAUDS vault, copied
#    to scratch in step 1b) are matched
#    to the same objects with xmatcher and scored beside the probes as references, never inputs
#    (PHOTOZ: specs separated by ';', see `specz --photoz`; empty: the field's defaults;
#    none: skip). Their files and columns are checked in step 1b, before any training.
# EXTRA_FIELDS="XMM-LSS DEEP2-3 ELAIS-N1" adds further Deep fields (step 4b: manifest and
# calibration of each, the same EXTERNAL surveys where they exist): every model trains on the
# train cells of all fields, windows drawn in proportion to each field's usable area, while
# predictions and scores stay on FIELD; with PROBES=1, step 9b embeds every field on the
# bands they all have and runs the field-identity probe (gate G2).
# UNSEEN_FIELDS="ELAIS-N1" (fields not in EXTRA_FIELDS): step 7b predicts their tune cells
# with the trained models, which never saw them, and scores them against the cross-band
# control fitted on their own train cells: the move from seen to unseen sky (gate G3).
# Last, $OUT/digest.md: one page of the numbers to read first, from the reports above.
# run_ssl_wide_w1_smoke_pilot.sh runs a short smoke run of this script and, if it passes, the
# pilot in the same session.
# Inputs are read in place (HSC under /arc/projects/ots is read only); scripts and outputs
# live under /arc/projects/astroai/torchsky/ only. Untouched cells are not read.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=${SCRIPTS:-$ROOT/onesky/scripts/v7/ssl_w1}
OUT=${OUT:-$ROOT/onesky/v7/ssl_w1_pilot}
HSC_DIR=${HSC_DIR:-/arc/projects/ots/pdr3_dud}
# HSC folder of the manifest a REGION_FROM run reuses: when HSC_DIR differs (the calexps
# moved), the reused manifest's HSC paths are pointed at HSC_DIR, and every file must be
# there under the same name or the run stops (`relocate`).
HSC_DIR_REUSED=${HSC_DIR_REUSED:-/arc/projects/ots/pdr3_dud}
INDEX=${INDEX:-/arc/projects/astroai/ext/external_bands.parquet}
EXTERNAL=${EXTERNAL:-CLAUDS,UltraVISTA}
FIELD=${FIELD:-COSMOS}
EXTRA_FIELDS=${EXTRA_FIELDS:-}
UNSEEN_FIELDS=${UNSEEN_FIELDS:-}
NPROC=$(nproc 2>/dev/null || echo 4)
CALIB_WORKERS=${CALIB_WORKERS:-$((NPROC < 16 ? NPROC : 16))}
PROBES_FROM=${PROBES_FROM:-}
RESCORE_FROM=${RESCORE_FROM:-}
REGION_FROM=${REGION_FROM:-${PROBES_FROM:-$RESCORE_FROM}}
if [ -n "$RESCORE_FROM" ] && [ -n "$PROBES_FROM" ]; then
  echo "RESCORE_FROM and PROBES_FROM exclude each other"; exit 1
fi
STEPS=${STEPS:-2000}
# Training seeds of the first model: Protocol v2 claims no difference below the seed range,
# so G1 needs at least two.
SEEDS=${SEEDS:-0 1}
DEC_STEPS=${DEC_STEPS:-$STEPS}  # decoder steps of a latent-objective model
# Completion training loss: beta-NLL exponent (Seitzer et al. 2022), 0 = the NLL. The pilot
# (6 Dec, NLL) predicted bright cores at ~1/40 of their flux: with the NLL, a pixel with a
# large predicted variance hardly moves its mean. Scores and early stopping use the NLL.
NLL_BETA=${NLL_BETA:-0}
# Or LOSS=crps: the Gaussian CRPS, whose gradients on the mean and sigma do not scale with the
# pixel's variance and stay bounded for outliers; early stopping then uses the tune CRPS. The
# beta-NLL run (8 Dec, beta 0.5) stopped at step 250 with ~1.5 % of tune pixels beyond 5 sigma
# holding ~80 % of the NLL.
LOSS=${LOSS:-nll}
# Evaluations (every 250 steps) without a tune gain before training stops; 0 trains the whole
# schedule and keeps the best tune state. The pilot's tune scores fell only once its cosine
# learning rate decayed (2000 steps: tails gone by step 1250), and the 10k-step beta-NLL seeds
# stopped at steps 1750 and 2750 with the rate still above 90 % of its peak.
PATIENCE=${PATIENCE:-6}
# The first model's pretext: HOLDOUT=band hides one band at every pixel of a window (the other
# bands as context; control: cross-band OLS); HOLDOUT=block hides only a 2" block of that band
# behind a 0.5" guard ring, its surroundings and the other bands staying context (control:
# blockkrig, cross-band OLS plus kriging of the band's own residual from the ring), so the
# band's own sky counts, not colours alone. OBJECTIVE=latent trains the encoder by predicting the
# features of the hidden tokens from an EMA teacher (V-JEPA 2.1 style) for STEPS, then a pixel
# decoder on the frozen encoder for DEC_STEPS, which every score and probe below uses.
# Band holdout with the completion loss read colours more than context (8-9 Dec: trained and
# untrained encoders tie on redshift once apertures are added).
HOLDOUT=${HOLDOUT:-band}
OBJECTIVE=${OBJECTIVE:-completion}
case "$HOLDOUT" in band|block) ;; *) echo "HOLDOUT must be band or block, got $HOLDOUT"; exit 1 ;; esac
case "$OBJECTIVE" in completion|latent) ;; *) echo "OBJECTIVE must be completion or latent, got $OBJECTIVE"; exit 1 ;; esac
# The score's reference: the control the pretext admits.
REF=crossband_ols; [ "$HOLDOUT" = block ] && REF=blockkrig
if [ "$HOLDOUT" = block ] && [ -n "$RESCORE_FROM$PROBES_FROM" ]; then
  echo "RESCORE_FROM and PROBES_FROM reuse band-holdout predictions: HOLDOUT=band only"; exit 1
fi
# SWEEP="label=train args;label=train args;..." trains one model per entry (first seed, the
# first model's holdout and objective, STEPS each) into $OUT/sweep/<label>, writes
# $OUT/sweep/sweep.md (`sweep-digest`: tune NLL and CRPS, NLL per observed-SNR bin) and
# stops: no predictions or probes. An entry with no args is the default model; a label
# whose model.pt exists is kept (a resumed sweep). For the pixel value transforms
# (`ssl_values`), e.g. "base=;band_k4=--value-anchor band --value-k 4".
SWEEP=${SWEEP:-}
if [ -n "$SWEEP" ] && [ -n "$RESCORE_FROM$PROBES_FROM" ]; then
  echo "SWEEP trains models: not with RESCORE_FROM or PROBES_FROM"; exit 1
fi
# FIRST_ARGS: more train args for the first model only (step 5), split on spaces, e.g.
# "--sigreg 0.02" (LeJEPA's SIGReg on the student's tokens; OBJECTIVE=latent only).
FIRST_ARGS=${FIRST_ARGS:-}
if [ -n "$FIRST_ARGS" ] && [ -n "$RESCORE_FROM$PROBES_FROM" ]; then
  echo "FIRST_ARGS changes the first model: not with RESCORE_FROM or PROBES_FROM"; exit 1
fi
# TRAINED_FROM=<run dir>: take the first seed's model from that run (plain_band/, copied;
# its holdout and objective must match HOLDOUT and OBJECTIVE) instead of training it, and run
# every later step (predictions, scores, probes) into OUT, e.g. after a crash past training.
TRAINED_FROM=${TRAINED_FROM:-}
if [ -n "$TRAINED_FROM" ]; then
  [ -n "$RESCORE_FROM$PROBES_FROM$SWEEP$FIRST_ARGS" ] \
    && { echo "TRAINED_FROM excludes RESCORE_FROM, PROBES_FROM, SWEEP and FIRST_ARGS"; exit 1; }
  [ -f "$TRAINED_FROM/plain_band/model.pt" ] || { echo "TRAINED_FROM lacks plain_band/model.pt"; exit 1; }
fi
# DIAG="label=model.pt;label=model.pt@init;...": no training; after the region and the local
# copies, decoder diagnostics of those trained models on their tune windows (`diag-decoder`,
# DIAG_BATCHES batches of BATCH windows) into $OUT/diag/decoder.{md,json}, then stop.
DIAG=${DIAG:-}
if [ -n "$DIAG" ] && [ -n "$RESCORE_FROM$PROBES_FROM$SWEEP$TRAINED_FROM$FIRST_ARGS" ]; then
  echo "DIAG trains nothing: not with RESCORE_FROM, PROBES_FROM, SWEEP, TRAINED_FROM or FIRST_ARGS"; exit 1
fi
# More models scored beside the first, each swapping one part: alternating (trunk), latent
# (objective). EXT_BACKBONE below adds an external model to the probes.
EXTRA=${EXTRA:-}
# 1: also a fresh standard decoder (DEC_STEPS) on each completion model's frozen encoder, so
# encoders compare like for like across objectives (the latent model's decoder is one).
STD_DECODER=${STD_DECODER:-0}
# Sampler locality: PER_CHUNK consecutive windows from one CHUNK-arcsec sky square (0: off).
CHUNK=${CHUNK:-60}
PER_CHUNK=${PER_CHUNK:-4}
# Squares open at once, taking turns, so a batch mixes CHUNK_STREAMS squares (each worker's
# block cache then holds that many squares: SSL_COADD_CACHE_MB below).
CHUNK_STREAMS=${CHUNK_STREAMS:-4}
PROBES=${PROBES:-1}
[ -n "$RESCORE_FROM" ] && PROBES=0
# 0: of the probes, only the injections (step 8), without the embedding probes (9-10).
EMBED_PROBES=${EMBED_PROBES:-1}
N_INJECT=${N_INJECT:-300}
# Aperture bands of the holdout-survey redshift test (10b): bands, or surveys for all their
# bands. In the 6 Dec pilot UltraVISTA measured 36 % and CLAUDS 75 % of the spec-z objects,
# so apertures in all eleven bands left 4 holdout objects in the tune cells.
HOLDOUT_AP_BANDS=${HOLDOUT_AP_BANDS:-HSC}
GRID_STEP=${GRID_STEP:-20}
# Spectroscopic redshifts: zensus of the field unless SPECZ names another table.
ZENSUS_DIR=${ZENSUS_DIR:-/arc/projects/astroai/zensus/data}
case "$FIELD" in COSMOS) ZFIELD=cosmos_field ;; XMM-LSS) ZFIELD=xmmlss_field ;; *) ZFIELD="" ;; esac
ZENSUS=${ZENSUS:-${ZFIELD:+$ZENSUS_DIR/$ZFIELD/merged_specz/final}}
ZENSUS_HOLDOUT=${ZENSUS_HOLDOUT:-${ZFIELD:+$ZENSUS_DIR/$ZFIELD/merged_specz_holdout/final}}
SPECZ=${SPECZ:-}
USE_ZENSUS=0
if [ -z "$SPECZ" ] && [ -n "$ZENSUS" ]; then
  USE_ZENSUS=1
  SPECZ_RA=ra SPECZ_DEC=dec  # columns of the table `specz` writes
  SPECZ_Z=${SPECZ_Z:-zspec}
  SPECZ_COLS=${SPECZ_COLS:-zspec,wspec}
  SPECZ_KEEP=${SPECZ_KEEP:-$SPECZ_COLS,specz_set,pz_*}
  SPECZ_WHERE=${SPECZ_WHERE:-wspec>=0.9 zspec>=0.01}
else
  SPECZ_RA=${SPECZ_RA:-ra}
  SPECZ_DEC=${SPECZ_DEC:-dec}
  SPECZ_Z=${SPECZ_Z:-z}
  SPECZ_KEEP=${SPECZ_KEEP:-$SPECZ_Z}
  SPECZ_WHERE=${SPECZ_WHERE:-}
fi
# Published photo-z as probe references (with zensus only; Desprez et al. 2023). Column names
# as read from the release headers (3 Dec 2026): Phosphoros ZPHOT (PDF median) with
# Z_LOW68/Z_HIGH68, suffix _6B for u+grizy; LePhare Z_ML (median of the likelihood PDF) with
# Z_ML68_LOW/HIGH, and Z_BEST (minimum chi2) with Z_BEST68_LOW/HIGH. Step 1b fails closed,
# listing a file's columns; PHOS_COLS / PHOS6_COLS / LEPH_COLS / LEPHB_COLS override.
# The release left /arc/projects/ots/clauds (gone 8 Dec 2026); its vault copy is fetched
# whole to scratch (vos: paths in PHOTOZ, step 1b), outside the bounded tile cache.
CLAUDS_PZ_DIR=${CLAUDS_PZ_DIR:-vos:clauds/desprez/PublicRelease}
case "$FIELD" in COSMOS) PZF=COSMOS ;; XMM-LSS) PZF=XMMLSS ;; *) PZF="" ;; esac
PHOS_COLS=${PHOS_COLS:-z=ZPHOT,lo=Z_LOW68,hi=Z_HIGH68}
PHOS6_COLS=${PHOS6_COLS:-z=ZPHOT_6B,lo=Z_LOW68_6B,hi=Z_HIGH68_6B}
LEPH_COLS=${LEPH_COLS:-z=Z_ML,lo=Z_ML68_LOW,hi=Z_ML68_HIGH}
LEPHB_COLS=${LEPHB_COLS:-z=Z_BEST,lo=Z_BEST68_LOW,hi=Z_BEST68_HIGH}
PHOTOZ=${PHOTOZ:-}
if [ -z "$PHOTOZ" ] && [ -n "$PZF" ] && [ "$USE_ZENSUS" = 1 ]; then
  PHOS=$CLAUDS_PZ_DIR/$PZF-HSCpipe-Phosphoros.fits
  LEPH=$CLAUDS_PZ_DIR/${PZF}_11bands-SExtractor-Lephare.fits
  PHOTOZ="name=phosphoros,path=$PHOS,$PHOS_COLS;name=phosphoros_6b,path=$PHOS,$PHOS6_COLS"
  PHOTOZ="$PHOTOZ;name=lephare,path=$LEPH,$LEPH_COLS;name=lephare_best,path=$LEPH,$LEPHB_COLS"
fi
[ "$PHOTOZ" = none ] && PHOTOZ=""
# PZA: --photoz arguments of PHOTOZ; PZN: their names.
set_photoz_args() {
  PZA=(); PZN=""
  local _pz _s _n
  IFS=';' read -r -a _pz <<< "$PHOTOZ"
  for _s in "${_pz[@]}"; do
    [ -n "$_s" ] || continue
    PZA+=(--photoz "$_s"); _n=${_s#*name=}; PZN=${PZN:+$PZN,}${_n%%,*}
  done
}
set_photoz_args
EXT_BACKBONE=${EXT_BACKBONE:-}
NSIDE=${NSIDE:-256}
# Dry runs (see make_fake_arc.py): SCRATCH elsewhere, PY an existing interpreter (no venv),
# DEVICE=cpu, TESTS=0, PATH_MAP="vos:clauds=/local/copy" (CLAUDS then needs no certificate).
SCRATCH=${SCRATCH:-/scratch}
JOB=$SCRATCH/job
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-$((NPROC > 9 ? 8 : NPROC - 1))}
# Spec-z objects embedded for the redshift probe: all (0) or a random subset (smoke runs).
SPECZ_SAMPLE=${SPECZ_SAMPLE:-0}
TESTS=${TESTS:-1}
PATH_MAP=${PATH_MAP:-}
PY=${PY:-}
PRED_BANDS=${PRED_BANDS:-i}  # bands predicted and scored in the pilot (HSC i)
# Batch sizes. GPU sessions get one MIG slice of 40 GB (fewer, larger slices than the
# 1g.12gb ones). Training keeps the pilot's 8 windows by default (the learning rate and
# warmup are set for it); train_report.json records the peak GPU memory against the slice's
# total, to size a larger batch for the full run. BATCH=auto measures instead the largest of
# BATCH_SIZES whose training peak stays within FIT_BUDGET of the slice (step 4c; 8 off
# CUDA). Inference batches do not change the results and use the larger slice.
BATCH=${BATCH:-8}
BATCH_SIZES=${BATCH_SIZES:-8,16,32,64}
FIT_BUDGET=${FIT_BUDGET:-0.8}
PRED_BATCH=${PRED_BATCH:-64}
# Prediction batches also stop at PRED_MAX_PAIRS padded context token pairs (windows times
# the longest context squared; 2.5e8 = 8 windows of 5600 tokens) and halve on an OOM. Step 6
# predicts a seeded random sample of PRED_MAX_BOXES boxes of 1024 pixels holding tune cells
# (0: all; the COSMOS tune cells hold ~900 i boxes at ~40 s each), the same for every model.
PRED_MAX_PAIRS=${PRED_MAX_PAIRS:-2.5e8}
PRED_MAX_BOXES=${PRED_MAX_BOXES:-64}
PRED=(--batch-size "$PRED_BATCH" --max-pairs "$PRED_MAX_PAIRS" --max-boxes "$PRED_MAX_BOXES")
EMBED_BATCH=${EMBED_BATCH:-256}
# Embedding windows (and aperture fluxes) are read by EMBED_WORKERS forked processes, each
# sweeping its own rows of sky, while the GPU encodes (one process read ~1.5 positions per
# second in COSMOS, 6 Dec); each worker has its own SSL_COADD_CACHE_MB block cache.
EMBED_WORKERS=${EMBED_WORKERS:-$WORKERS}
EMB=(--batch-size "$EMBED_BATCH" --max-pairs "$PRED_MAX_PAIRS" --workers "$EMBED_WORKERS")
# Fewer, growable CUDA segments: less memory stranded between long and short batches.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export SSL_COADD_CACHE_MB=${SSL_COADD_CACHE_MB:-2048} SSL_COADD_MAX_READERS=${SSL_COADD_MAX_READERS:-64}
# Vault copies (CLAUDS): on scratch, bounded; COSMOS u and u* tiles with weights are ~80 GB.
export SSL_VOS_CACHE=${SSL_VOS_CACHE:-$SCRATCH/vos_cache} SSL_VOS_CACHE_GB=${SSL_VOS_CACHE_GB:-100}
# Staged inputs: files of the STAGE_SURVEYS records are copied whole to scratch on first use
# and read there. A window of an uncompressed 48096-pixel-wide UltraVISTA mosaic is hundreds
# of row pieces spread over ~100 MB of the file, which /arc serves at near-zero CPU (attempt
# 8 stalled in step 9 that way); the four bands with weights are ~74 GB, copied once per
# session. HSC (row-tiled, read in contiguous strips) is read in place.
STAGE_SURVEYS=${STAGE_SURVEYS-UltraVISTA}  # set empty to read every file in place
export SSL_STAGE_DIR=${SSL_STAGE_DIR:-$SCRATCH/stage} SSL_STAGE_GB=${SSL_STAGE_GB:-200}
# A process with no progress for SSL_STALL_S seconds writes its threads' stacks to the log.
export SSL_STALL_S=${SSL_STALL_S:-1200}
PROFILE=${PROFILE:-0}
case "$OUT" in /arc/projects/ots/*) echo "refusing to write under /arc/projects/ots"; exit 1 ;; esac
case "$SSL_VOS_CACHE" in /arc/*) echo "the vault cache belongs on scratch, not /arc"; exit 1 ;; esac
case "$SSL_STAGE_DIR" in /arc/*) echo "the stage cache belongs on scratch, not /arc"; exit 1 ;; esac
case "$EXTERNAL:$PATH_MAP" in
  *CLAUDS*:*vos:clauds=*) ;;  # CLAUDS read from a local copy
  *CLAUDS*)
    # The certificate is only tested here (exit code), never printed or copied.
    openssl x509 -checkend $((2 * 86400)) -noout -in "$HOME/.ssl/cadcproxy.pem" > /dev/null 2>&1 \
      || { echo "CADC proxy certificate missing or expiring within 2 days; renew it (cadc-get-cert)"; exit 1; } ;;
esac
mkdir -p "$OUT" "$JOB"
exec > >(tee -a "$OUT/session.log") 2>&1
# The vault cache may not outgrow the session's scratch: its bound is capped at the free space
# plus what it already holds, less 20 GB for the venv, pip cache and temporary files.
FREE_GB=$(df -Pk "$SCRATCH" | awk 'NR == 2 {print int($4 / 1048576)}')
USED_GB=0; [ -d "$SSL_VOS_CACHE" ] && USED_GB=$(du -sk "$SSL_VOS_CACHE" | awk '{print int($1 / 1048576)}')
CAP_GB=$((FREE_GB + USED_GB - 20))
echo "scratch: ${FREE_GB} GB free, vault cache ${USED_GB} GB held, bound ${SSL_VOS_CACHE_GB} GB"
case "$EXTERNAL:$PATH_MAP" in
  *CLAUDS*:*vos:clauds=*) ;;
  *CLAUDS*)
    [ "$CAP_GB" -ge 20 ] || { echo "scratch too small for the vault cache"; exit 1; }
    if [ "$CAP_GB" -lt "${SSL_VOS_CACHE_GB%.*}" ]; then
      export SSL_VOS_CACHE_GB=$CAP_GB
      echo "vault cache bound lowered to $CAP_GB GB (tiles evicted are fetched again)"
    fi ;;
esac
# The stage cache gets what the vault cache cannot grow into, less 20 GB.
VAULT_GROW_GB=0
case "$EXTERNAL:$PATH_MAP" in
  *CLAUDS*:*vos:clauds=*) ;;
  *CLAUDS*) VAULT_GROW_GB=$(( ${SSL_VOS_CACHE_GB%.*} - USED_GB )); [ "$VAULT_GROW_GB" -gt 0 ] || VAULT_GROW_GB=0 ;;
esac
SUSED_GB=0; [ -d "$SSL_STAGE_DIR" ] && SUSED_GB=$(du -sk "$SSL_STAGE_DIR" | awk '{print int($1 / 1048576)}')
SCAP_GB=$((FREE_GB + SUSED_GB - VAULT_GROW_GB - 20))
if [ -n "$STAGE_SURVEYS" ] && [ "$SCAP_GB" -lt "${SSL_STAGE_GB%.*}" ]; then
  [ "$SCAP_GB" -ge 20 ] || { echo "scratch too small to stage $STAGE_SURVEYS (STAGE_SURVEYS= reads in place)"; exit 1; }
  export SSL_STAGE_GB=$SCAP_GB
fi

echo "start $(date -u +%FT%TZ) host=$(hostname) field=$FIELD extra_fields=${EXTRA_FIELDS:-none} external=$EXTERNAL steps=$STEPS seeds=$SEEDS holdout=$HOLDOUT objective=$OBJECTIVE loss=$LOSS patience=$PATIENCE sweep=${SWEEP:+yes} first_args=\"$FIRST_ARGS\" trained_from=${TRAINED_FROM:-none} diag=${DIAG:+yes} nside=$NSIDE batch=$BATCH region_from=${REGION_FROM:-none} probes_from=${PROBES_FROM:-none} cpus=$NPROC"
nvidia-smi -L || true
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true

cp "$SCRIPTS"/*.py "$JOB"/
cp "$0" "$OUT/run_ssl_wide_w1.sh"
(cd "$JOB" && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PIP_CACHE_DIR=$SCRATCH/pip-cache TMPDIR=$SCRATCH/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
if [ -z "$PY" ]; then
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' \
    || { echo "python3 of this image is older than 3.12 (torchsky and xmatcher need 3.12)"; exit 1; }
  python3 -m venv "$SCRATCH/venvSSLW1"
  "$SCRATCH/venvSSLW1/bin/pip" install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
  "$SCRATCH/venvSSLW1/bin/pip" install -q "numpy>=2.0" scipy pytest pyarrow vos "torchfits>=1.3.3" "torchsky>=0.6.0"
  PY=$SCRATCH/venvSSLW1/bin/python
  if [ -n "$EXT_BACKBONE" ] && [ "$EXT_BACKBONE" != stub ]; then
    "$PY" -m pip install -q transformers || { echo "transformers install failed"; exit 1; }
  fi
  if [ "$PROBES" = 1 ] && [ "${#PZA[@]}" -gt 0 ]; then
    # The photo-z match is xmatcher's (0.8.0: Python 3.12 to 3.14, torchsky 0.7.0 or later).
    "$PY" -m pip install -q "xmatcher>=0.8.0" \
      || { echo "xmatcher install failed (PHOTOZ=none runs without the photo-z references)"; exit 1; }
  fi
fi
"$PY" -c "import torch, torchfits, torchsky; print('torch', torch.__version__, 'torchfits', torchfits.__version__, 'torchsky', torchsky.__version__, 'gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== 1. tests ==="
if [ "$TESTS" = 1 ]; then
  (cd "$JOB" && "$PY" -m pytest -q -p no:cacheprovider test_ssl_track.py test_ssl_coadds.py test_ssl_probes.py test_ssl_values.py) || { echo "tests failed"; exit 1; }
fi

# Published photo-z: files and columns (headers only). Vault catalogues (vos: paths) are
# copied whole to scratch first, in the background: one vault stream runs at a few MB/s, so
# the ~12 GB of COSMOS catalogues take about an hour, which the GPU need not wait for; their
# check then runs before step 10a, and a failure there only drops the references (rc=1).
photoz_check() {
  "$PY" -u "$JOB/run_ssl_wide.py" photoz-check "${PZA[@]}" \
    || { echo "photo-z check failed (set PHOS_COLS / PHOS6_COLS / LEPH_COLS / LEPHB_COLS, or PHOTOZ=none)"; return 1; }
}
PZ_PID=""
if [ "$PROBES" = 1 ] && [[ "$PHOTOZ" == *path=vos:* ]]; then
  echo "=== 1b. published photo-z: vault catalogues copied to scratch in the background ==="
  (cd "$JOB" && SSL_VOS_TIMEOUT_S=${PHOTOZ_FETCH_TIMEOUT_S:-7200} "$PY" - "$PHOTOZ" \
    "$SCRATCH/photoz_cache" > "$SCRATCH/photoz_local.txt" <<'PYEOF'
import sys, time
from ssl_coadds import _VosCache
from ssl_specz import fits_records_complete, localize_photoz
t = time.time()
cache = _VosCache(sys.argv[2], 1 << 62, check=fits_records_complete)
print(localize_photoz(sys.argv[1], cache))
print(f"photo-z catalogues: {cache.n_fetched} fetched, {cache.bytes_fetched / 1e9:.1f} GB, "
      f"{time.time() - t:.0f} s", file=sys.stderr)
PYEOF
  ) &
  PZ_PID=$!
elif [ "$PROBES" = 1 ] && [ "${#PZA[@]}" -gt 0 ]; then
  echo "=== 1b. published photo-z: files and columns (headers only) ==="
  photoz_check || exit 1
fi
# Before the photo-z are used: the background copy done and its catalogues checked, or
# the references dropped.
photoz_wait() {
  [ -n "$PZ_PID" ] || return 0
  echo "=== 10a0. published photo-z: waiting for the vault copies, then files and columns ==="
  local ok=0
  wait "$PZ_PID" && PHOTOZ=$(cat "$SCRATCH/photoz_local.txt") && [ -n "$PHOTOZ" ] && ok=1
  PZ_PID=""
  if [ "$ok" = 1 ]; then
    set_photoz_args
    photoz_check && return 0
  else
    echo "photo-z vault copy failed"
  fi
  echo "going on without the published photo-z references"
  PHOTOZ=""; PZA=(); PZN=""
  return 1
}
if [ "$PROBES" = 1 ] && [ "$USE_ZENSUS" = 1 ]; then
  echo "=== 1c. zensus: ra, dec and $SPECZ_COLS in each catalogue (schema only) ==="
  ZC=(--hats "merged_specz=$ZENSUS")
  [ -d "$ZENSUS_HOLDOUT" ] && ZC+=(--hats "merged_specz_holdout=$ZENSUS_HOLDOUT")
  "$PY" -u "$JOB/run_ssl_wide.py" specz-check "${ZC[@]}" --columns "$SPECZ_COLS" \
    || { echo "zensus check failed (set SPECZ_COLS, or ZENSUS_DIR)"; exit 1; }
fi

PM=(); for m in $PATH_MAP; do PM+=(--path-map "$m"); done
# The directories of the STAGE_SURVEYS files of a manifest, comma-separated (SSL_STAGE).
set_stage() {
  [ -n "$STAGE_SURVEYS" ] || { export SSL_STAGE=""; return 0; }
  SSL_STAGE=$("$PY" - "$1" "$STAGE_SURVEYS" <<'PYEOF'
import json, os, sys
want = set(sys.argv[2].split(","))
dirs = set()
for r in json.load(open(sys.argv[1]))["records"]:
    if r["survey"] in want:
        for p in (r["image_path"], r.get("noise_path"), r.get("mask_path")):
            if p and not p.startswith("vos:"):
                dirs.add(os.path.dirname(os.path.abspath(p)))
print(",".join(sorted(dirs)))
PYEOF
  ) || { echo "stage prefixes unreadable"; return 1; }
  export SSL_STAGE
  echo "staged on scratch on first use: $STAGE_SURVEYS files under ${SSL_STAGE:-nothing} (into $SSL_STAGE_DIR, bound $SSL_STAGE_GB GB)"
}
REGION_FILES="region_raw.json region.json describe_files.txt describe.json"
if [ -n "$REGION_FROM" ]; then
  echo "=== 2-4. manifest, calibration and record reused from $REGION_FROM ==="
  for f in $REGION_FILES; do
    cp "$REGION_FROM/$f" "$OUT/$f" || { echo "REGION_FROM lacks $f"; exit 1; }
  done
  if [ "${HSC_DIR%/}" != "${HSC_DIR_REUSED%/}" ]; then
    for f in region_raw.json region.json; do
      "$PY" -u "$JOB/run_ssl_wide.py" relocate --manifest "$OUT/$f" --survey HSC \
        --old "$HSC_DIR_REUSED" --new "$HSC_DIR" || { echo "relocate of $f failed"; exit 1; }
    done
    sed -i "s#^${HSC_DIR_REUSED%/}/#${HSC_DIR%/}/#" "$OUT/describe_files.txt"
  fi
  set_stage "$OUT/region_raw.json" || exit 1
else
echo "=== 2. region manifest ==="
"$PY" -u "$JOB/run_ssl_wide.py" manifest --field "$FIELD" --hsc-dir "$HSC_DIR" \
  --index "$INDEX" --external-surveys "$EXTERNAL" "${PM[@]}" --out "$OUT/region_raw.json" \
  || { echo "manifest failed"; exit 1; }
set_stage "$OUT/region_raw.json" || exit 1
# Probe the vault with one tile before calibrating hundreds.
(cd "$JOB" && "$PY" - "$OUT/region_raw.json" <<'PYEOF') || { echo "vault probe failed"; exit 1; }
import json, sys, time
from ssl_coadds import local_path
uris = [r["image_path"] for r in json.load(open(sys.argv[1]))["records"] if r["image_path"].startswith("vos:")]
if uris:
    t = time.time()
    print("vault probe", uris[0], "->", local_path(uris[0]), f"{time.time() - t:.1f} s")
PYEOF

echo "=== 3. calibrate ==="
T3=$(date +%s)
"$PY" -u "$JOB/run_ssl_wide.py" calibrate --manifest "$OUT/region_raw.json" \
  --out "$OUT/region.json" --workers "$CALIB_WORKERS" || { echo "calibrate failed"; exit 1; }
echo "calibrate: $(( $(date +%s) - T3 )) s; staged $(du -sh "$SSL_STAGE_DIR" 2>/dev/null | cut -f1), vault cache $(du -sh "$SSL_VOS_CACHE" 2>/dev/null | cut -f1)"

echo "=== 4. describe one file per survey and band ==="
"$PY" - "$OUT/region.json" > "$OUT/describe_files.txt" <<'PYEOF' || { echo "manifest read failed"; exit 1; }
import json, sys
seen = set()
for r in json.load(open(sys.argv[1]))["records"]:
    k = (r["survey"], r["band"])
    if k in seen:
        continue
    seen.add(k)
    for p in (r["image_path"], r.get("noise_path"), r.get("mask_path")):
        if p:
            print(p)
PYEOF
xargs "$PY" -u "$JOB/run_ssl_wide.py" describe < "$OUT/describe_files.txt" > "$OUT/describe.json" \
  || { echo "describe failed"; exit 1; }
fi

# Vault tiles and staged files copied in parallel before any step reads them (a calibration
# fetches them itself; a reused one would leave them to the first reader, one at a time).
echo "=== 4v. local copies of vault and staged files ==="
"$PY" -u "$JOB/run_ssl_wide.py" prefetch --manifest "$OUT/region.json" \
  --workers "${PREFETCH_WORKERS:-$CALIB_WORKERS}" || { echo "prefetch failed"; exit 1; }

if [ -n "$DIAG" ]; then
  echo "=== 4d. decoder diagnostics (no training) ==="
  DA=(); IFS=';' read -r -a DS <<< "$DIAG"
  for C in "${DS[@]}"; do C=$(echo "$C" | tr -d ' '); [ -n "$C" ] && DA+=(--ckpt "$C"); done
  mkdir -p "$OUT/diag"
  "$PY" -u "$JOB/run_ssl_wide.py" diag-decoder --manifest "$OUT/region.json" "${DA[@]}" \
    --n-batches "${DIAG_BATCHES:-8}" --batch-size "$BATCH" --device "$DEVICE" \
    --out "$OUT/diag/decoder"
  drc=$?
  echo "rc=$drc end=$(date -u +%FT%TZ)"
  [ "$drc" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit "$drc"
fi

if [ "$PROFILE" = 1 ]; then
  echo "=== 4p. read profile: a window per survey and band, in place and from a local copy ==="
  "$PY" -u "$JOB/run_ssl_wide.py" read-profile --manifest "$OUT/region.json" \
    --tmp-dir "$SCRATCH/tmp" --out "$OUT/read_profile.json" \
    || echo "read profile failed (diagnostic only; the run goes on)"
fi

# 4a. read-only diagnostic: does the HSC variance plane follow its own image's noise, and
# what bias would that give a 1/variance weighted fit (per pixel and per PSF aperture)?
echo "=== 4a. HSC variance audit (diagnostic) ==="
"$PY" -u "$JOB/run_ssl_wide.py" variance-audit --manifest "$OUT/region.json" --survey HSC \
  --out "$OUT/variance_audit.json" > /dev/null \
  || echo "variance audit failed (diagnostic only; the run goes on)"

# Manifest and calibration of a further field F into directory D.
prep_field() {
  mkdir -p "$2"
  "$PY" -u "$JOB/run_ssl_wide.py" manifest --field "$1" --hsc-dir "$HSC_DIR" \
    --index "$INDEX" --external-surveys "$EXTERNAL" "${PM[@]}" --out "$2/region_raw.json" \
    || { echo "manifest failed ($1)"; return 1; }
  "$PY" -u "$JOB/run_ssl_wide.py" calibrate --manifest "$2/region_raw.json" \
    --out "$2/region.json" --workers "$CALIB_WORKERS" || { echo "calibrate failed ($1)"; return 1; }
}
for F in $UNSEEN_FIELDS; do
  case " $FIELD $EXTRA_FIELDS " in *" $F "*) echo "UNSEEN_FIELDS: $F is trained on"; exit 1 ;; esac
done
EF=()
for F in $EXTRA_FIELDS; do
  [ "$F" = "$FIELD" ] && { echo "EXTRA_FIELDS repeats FIELD ($F)"; exit 1; }
  if [ -n "$REGION_FROM" ] && [ -f "$REGION_FROM/fields/$F/region.json" ]; then
    echo "=== 4b. extra field $F: reused from $REGION_FROM ==="
    mkdir -p "$OUT/fields/$F" && cp "$REGION_FROM/fields/$F"/region*.json "$OUT/fields/$F/" || exit 1
  else
    echo "=== 4b. extra field $F: manifest and calibration ==="
    prep_field "$F" "$OUT/fields/$F" || exit 1
  fi
  EF+=(--extra-manifest "$OUT/fields/$F/region.json")
done

COMMON=(--manifest "$OUT/region.json" --nside "$NSIDE" --split-seed 0 --device "$DEVICE")
BF16=(); [ "$DEVICE" = cuda ] && BF16=(--bf16)
# The model's shape, shared by the batch fit and every training below.
SHAPE=(--holdout "$HOLDOUT" --window 8.0 --token 0.5 --margin 1.5
  --dim 256 --depth 6 --heads 8 --latent-side 8 --dec-depth 2)

# Redshift probes (steps 10 and 10b) on the spec-z embeddings in $OUT/embed: ssl and rand,
# and ext when $1 = 1. Uses W, ZW and PZN; returns 1 when a probe failed.
zprobes() {
  local zrc=0 E=() F=ssl:centre,ssl:tokens,rand:centre,ap,ssl:centre+ap,rand:centre+ap
  [ "$1" = 1 ] && { E=(--embed "ext=$OUT/embed/specz_ext.npz"); F=$F,ext:ext; }
  local PZ=(--embed "ssl=$OUT/embed/specz_ssl.npz" --embed "rand=$OUT/embed/specz_rand.npz"
    "${E[@]}" --target "$SPECZ_Z" "${W[@]}" "${ZW[@]}" --features "$F" --ap-min-frac 0.9
    --device "$DEVICE")
  [ "$USE_ZENSUS" = 1 ] && [ -n "$PZN" ] && PZ+=(--points "$PZN")
  local SW=(); [ "${#ZW[@]}" -gt 0 ] && SW=(--score-where "specz_set==0")
  "$PY" -u "$JOB/run_ssl_wide.py" probe-z "${PZ[@]}" "${SW[@]}" \
    --n-labels 100,300,1000,3000 --out "$OUT/probes/specz.json" || zrc=1
  if [ "${#ZW[@]}" -gt 0 ] && [ -d "$ZENSUS_HOLDOUT" ]; then
    echo "=== 10b. the same probes scored on the holdout surveys' tune-cell objects ($HOLDOUT_AP_BANDS apertures) ==="
    "$PY" -u "$JOB/run_ssl_wide.py" probe-z "${PZ[@]}" --score-where "specz_set==1" \
      --ap-bands "$HOLDOUT_AP_BANDS" --allow-underpowered \
      --out "$OUT/probes/specz_holdout.json" || zrc=1
  fi
  return "$zrc"
}

if [ -n "$RESCORE_FROM" ]; then
  echo "=== 6-7. cross-band control and scores of the predictions of $RESCORE_FROM (rescore only) ==="
  [ "$(cd "$RESCORE_FROM" && pwd -P)" != "$(mkdir -p "$OUT" && cd "$OUT" && pwd -P)" ] \
    || { echo "RESCORE_FROM must differ from OUT"; exit 1; }
  mkdir -p "$OUT/preds"
  M=""; LABELS=""
  for d in "$RESCORE_FROM"/preds/ssl_*/; do
    [ -d "$d" ] || continue
    n=$(basename "$d")
    ln -sfn "${d%/}" "$OUT/preds/$n" || exit 1
    M=${M:+$M,}$n
    case "$n" in ssl_plain_band|ssl_plain_band_s*) LABELS=${LABELS:+$LABELS,}$n ;; esac
  done
  [ -n "$LABELS" ] || { echo "RESCORE_FROM lacks preds/ssl_plain_band"; exit 1; }
  (cd "$RESCORE_FROM" && for f in batch.txt */train_report.json preds/predict_report_*.json; do
    [ -f "$f" ] || continue
    mkdir -p "$OUT/$(dirname "$f")" && cp "$f" "$OUT/$f" || exit 1
  done) || { echo "RESCORE_FROM reports not copied"; exit 1; }
  "$PY" -u "$JOB/run_ssl_wide.py" control "${COMMON[@]}" --pred-dir "$OUT/preds" \
    --like ssl_plain_band --split tune --out "$OUT/preds" || { echo "control failed"; exit 1; }
  rc=0
  "$PY" -u "$JOB/run_ssl_wide.py" score "${COMMON[@]}" --pred-dir "$OUT/preds" \
    --methods "$M,crossband_ols" --reference crossband_ols --split tune \
    --seed-group "ssl_plain_band=$LABELS" --out "$OUT/score" || rc=1
  if [ -f "$RESCORE_FROM/embed/specz_ssl.npz" ] && [ -f "$RESCORE_FROM/embed/specz_rand.npz" ]; then
    echo "=== 10. redshift probes of the saved spec-z embeddings of $RESCORE_FROM ==="
    mkdir -p "$OUT/embed"
    for f in "$RESCORE_FROM"/embed/specz_*.npz; do
      ln -sfn "$f" "$OUT/embed/$(basename "$f")" || exit 1
    done
    W=(); for w in $SPECZ_WHERE; do W+=(--where "$w"); done
    ZW=(); [ "$USE_ZENSUS" = 1 ] && ZW=(--fit-where "specz_set==0")
    XE=0; [ -f "$OUT/embed/specz_ext.npz" ] && XE=1
    zprobes "$XE" || rc=1
  fi
  "$PY" -u "$JOB/run_ssl_wide.py" digest --run-dir "$OUT" --out "$OUT/digest.md" > /dev/null \
    || echo "digest failed"
  echo "rc=$rc end=$(date -u +%FT%TZ)"
  [ "$rc" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit "$rc"
fi
if [ -n "$PROBES_FROM" ]; then
  echo "=== 4c-7. first model, predictions and scores of $PROBES_FROM (probes only) ==="
  CK="$PROBES_FROM/plain_band/model.pt"; CTRL_FIT="$PROBES_FROM/preds/crossband_ols"
  [ -f "$CK" ] && [ -e "$CTRL_FIT" ] \
    || { echo "PROBES_FROM lacks plain_band/model.pt or preds/crossband_ols"; exit 1; }
  # The digest's training, score and cost sections read that run's reports.
  (cd "$PROBES_FROM" && for f in batch.txt */train_report.json score*/score_report.json \
    preds/predict_report_*.json; do
    [ -f "$f" ] || continue
    mkdir -p "$OUT/$(dirname "$f")" && cp "$f" "$OUT/$f" || exit 1
  done) || { echo "PROBES_FROM reports not copied"; exit 1; }
  rc=0; rc_extra=0
else
CK="$OUT/plain_band/model.pt"; CTRL_FIT="$OUT/preds/crossband_ols"
if [ "$BATCH" = auto ]; then
  if [ "$DEVICE" = cuda ]; then
    echo "=== 4c. batch fit: largest of $BATCH_SIZES within $FIT_BUDGET of the GPU ==="
    "$PY" -u "$JOB/run_ssl_wide.py" train "${COMMON[@]}" --out "$OUT/batch_fit" --seed 0 \
      --encoder plain --objective completion "${SHAPE[@]}" "${BF16[@]}" "${EF[@]}" \
      --fit-batch "$BATCH_SIZES" --fit-budget "$FIT_BUDGET" \
      || { echo "batch fit failed"; exit 1; }
    BATCH=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["chosen"])' \
      "$OUT/batch_fit/batch_fit.json") || { echo "batch fit unreadable"; exit 1; }
  else
    BATCH=8
  fi
fi
case "$BATCH" in ''|*[!0-9]*) echo "BATCH must be auto or a number, got $BATCH"; exit 1 ;; esac
echo "batch sizes: train $BATCH, predict $PRED_BATCH (pairs $PRED_MAX_PAIRS, boxes $PRED_MAX_BOXES), embed $EMBED_BATCH ($EMBED_WORKERS readers)"
echo "$BATCH" > "$OUT/batch.txt"

# The first seed is plain_band (the probes read it); further seeds plain_band_s<seed>.
mdir() { if [ "$1" = "${SEEDS%% *}" ]; then echo plain_band; else echo "plain_band_s$1"; fi; }
mlabel() { if [ "$1" = "${SEEDS%% *}" ]; then echo ssl_plain_band; else echo "ssl_plain_band_s$1"; fi; }

TRAIN=("${SHAPE[@]}"
  --steps "$STEPS" --decoder-steps "$DEC_STEPS" --batch-size "$BATCH" --lr 3e-4 --warmup 200
  --loss "$LOSS" --nll-beta "$NLL_BETA"
  --eval-every 250 --patience "$PATIENCE" --chunk-arcsec "$CHUNK" --per-chunk "$PER_CHUNK" --chunk-streams "$CHUNK_STREAMS"
  "${BF16[@]}" --workers "$WORKERS" "${EF[@]}")
# EXTRA models swap one part behind the same seams (first seed only).
declare -A MARGS=([alternating]="--encoder alternating --objective completion"
  [latent]="--encoder plain --objective latent")
for X in $EXTRA; do [ -n "${MARGS[$X]:-}" ] || { echo "EXTRA: unknown model $X"; exit 1; }; done
case " $EXTRA " in *" latent "*) [ "$OBJECTIVE" = latent ] && { echo "EXTRA=latent repeats OBJECTIVE=latent"; exit 1; } ;; esac

if [ -n "$SWEEP" ]; then
  echo "=== 5s. sweep: plain, $OBJECTIVE, $HOLDOUT holdout, seed ${SEEDS%% *}, $STEPS steps each ==="
  src=0
  IFS=';' read -r -a CFGS <<< "$SWEEP"
  for C in "${CFGS[@]}"; do
    L=$(echo "${C%%=*}" | tr -d ' '); ARGS=""; [ "$C" != "${C#*=}" ] && ARGS=${C#*=}
    [ -n "$L" ] || continue
    case "$L" in *[!A-Za-z0-9_.-]*) echo "SWEEP: bad label '$L'"; exit 1 ;; esac
    if [ -f "$OUT/sweep/$L/model.pt" ]; then echo "--- $L: trained before, kept"; continue; fi
    echo "--- $L: ${ARGS:-default} ($(date -u +%FT%TZ))"
    # shellcheck disable=SC2086
    "$PY" -u "$JOB/run_ssl_wide.py" train "${COMMON[@]}" --out "$OUT/sweep/$L" \
      --seed "${SEEDS%% *}" --encoder plain --objective "$OBJECTIVE" "${TRAIN[@]}" $ARGS \
      || { echo "sweep $L failed"; src=1; }
  done
  "$PY" -u "$JOB/run_ssl_wide.py" sweep-digest --run-dir "$OUT/sweep" \
    --out "$OUT/sweep/sweep.md" || src=1
  echo "rc=$src end=$(date -u +%FT%TZ)"
  [ "$src" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit "$src"
fi

rc=0; rc_extra=0
echo "=== 5. first model: plain, $OBJECTIVE, $HOLDOUT holdout (seeds: $SEEDS) ==="
for SD in $SEEDS; do
  if [ -n "$TRAINED_FROM" ] && [ "$SD" = "${SEEDS%% *}" ]; then
    "$PY" - "$TRAINED_FROM/plain_band/model.pt" "$HOLDOUT" "$OBJECTIVE" <<'PYEOF' || exit 1
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
got = (ck.get("holdout"), ck.get("objective", "completion"))
if got != (sys.argv[2], sys.argv[3]):
    sys.exit(f"TRAINED_FROM model has holdout/objective {got}, not {tuple(sys.argv[2:4])}")
PYEOF
    mkdir -p "$OUT/plain_band" && cp -p "$TRAINED_FROM"/plain_band/* "$OUT/plain_band/" \
      || { echo "TRAINED_FROM copy failed"; exit 1; }
    echo "seed $SD: model taken from $TRAINED_FROM/plain_band (not retrained)"
    continue
  fi
  # shellcheck disable=SC2086
  "$PY" -u "$JOB/run_ssl_wide.py" train "${COMMON[@]}" --out "$OUT/$(mdir "$SD")" --seed "$SD" \
    --encoder plain --objective "$OBJECTIVE" "${TRAIN[@]}" $FIRST_ARGS \
    || { echo "train failed (seed $SD)"; exit 1; }
done
DONE_EXTRA=""
for X in $EXTRA; do
  echo "=== 5b. $X, $HOLDOUT holdout ==="
  # shellcheck disable=SC2086
  "$PY" -u "$JOB/run_ssl_wide.py" train "${COMMON[@]}" --out "$OUT/${X}_band" \
    --seed "${SEEDS%% *}" ${MARGS[$X]} "${TRAIN[@]}" \
    && DONE_EXTRA="$DONE_EXTRA $X" || { echo "train failed ($X)"; rc_extra=1; }
done
# Like for like across objectives: a fresh standard decoder on each frozen encoder (the
# latent model's decoder already is one).
DONE_STD=""
if [ "$STD_DECODER" = 1 ]; then
  for X in plain $DONE_EXTRA; do
    [ "$X" = latent ] && continue
    [ "$X" = plain ] && [ "$OBJECTIVE" = latent ] && continue
    echo "=== 5c. standard decoder on the frozen $X encoder ==="
    "$PY" -u "$JOB/run_ssl_wide.py" train "${COMMON[@]}" --out "$OUT/stddec_${X}_band" \
      --seed "${SEEDS%% *}" --encoder-from "$OUT/${X}_band/model.pt" --objective completion \
      "${TRAIN[@]}" --steps "$DEC_STEPS" \
      && DONE_STD="$DONE_STD $X" || { echo "train failed (stddec $X)"; rc_extra=1; }
  done
fi

echo "=== 6. predictions of the tune cells ==="
CTRL=(--control ols)
for SD in $SEEDS; do
  "$PY" -u "$JOB/run_ssl_wide.py" predict "${COMMON[@]}" --ckpt "$OUT/$(mdir "$SD")/model.pt" \
    --label "$(mlabel "$SD")" --out "$OUT/preds" --split tune "${CTRL[@]}" "${PRED[@]}" \
    --target-bands "$PRED_BANDS" \
    || { echo "predict failed (seed $SD)"; exit 1; }
  CTRL=(--control "")
done
for X in $DONE_EXTRA; do
  "$PY" -u "$JOB/run_ssl_wide.py" predict "${COMMON[@]}" --ckpt "$OUT/${X}_band/model.pt" \
    --label "ssl_${X}_band" --out "$OUT/preds" --split tune --control "" "${PRED[@]}" \
    --target-bands "$PRED_BANDS" || { echo "predict failed ($X)"; exit 1; }
done
for X in $DONE_STD; do
  "$PY" -u "$JOB/run_ssl_wide.py" predict "${COMMON[@]}" \
    --ckpt "$OUT/stddec_${X}_band/model.pt" --label "ssl_stddec_${X}_band" \
    --out "$OUT/preds" --split tune --control "" "${PRED[@]}" \
    --target-bands "$PRED_BANDS" || { echo "predict failed (stddec $X)"; exit 1; }
done

echo "=== 7. scores (the seed range is Protocol v2's guard on any claimed difference) ==="
LABELS=$(for SD in $SEEDS; do mlabel "$SD"; done | paste -sd, -)
M="$LABELS"; G=(--seed-group "ssl_plain_band=$LABELS")
for X in $DONE_EXTRA; do M="$M,ssl_${X}_band"; G+=(--seed-group "ssl_${X}_band=ssl_${X}_band"); done
for X in $DONE_STD; do M="$M,ssl_stddec_${X}_band"; done
RM=crossband_ols; [ "$REF" = blockkrig ] && RM=crossband_ols,blockkrig
"$PY" -u "$JOB/run_ssl_wide.py" score "${COMMON[@]}" --pred-dir "$OUT/preds" \
  --methods "$M,$RM" --reference "$REF" --split tune \
  "${G[@]}" --out "$OUT/score" || rc=1

for F in $UNSEEN_FIELDS; do
  echo "=== 7b. unseen field $F: tune cells predicted by models that never saw it ==="
  FD="$OUT/unseen/$F"
  prep_field "$F" "$FD" || { rc=1; continue; }
  UC=(--manifest "$FD/region.json" --nside "$NSIDE" --split-seed 0 --device "$DEVICE")
  CTRL=(--control ols)
  for SD in $SEEDS; do
    "$PY" -u "$JOB/run_ssl_wide.py" predict "${UC[@]}" --ckpt "$OUT/$(mdir "$SD")/model.pt" \
      --label "$(mlabel "$SD")" --out "$FD/preds" --split tune "${CTRL[@]}" "${PRED[@]}" \
      --target-bands "$PRED_BANDS" || { echo "predict failed ($F, seed $SD)"; rc=1; }
    CTRL=(--control "")
  done
  "$PY" -u "$JOB/run_ssl_wide.py" score "${UC[@]}" --pred-dir "$FD/preds" \
    --methods "$LABELS,$RM" --reference "$REF" --split tune \
    --seed-group "ssl_plain_band=$LABELS" --out "$OUT/score_unseen_$F" || rc=1
done
fi  # PROBES_FROM

PROBE_GO=0; [ "$PROBES" = 1 ] && [ "$rc" = 0 ] && PROBE_GO=1
if [ "$PROBE_GO" = 1 ]; then
  echo "=== 8. injection probe (tune cells, $PRED_BANDS, model and $REF control) ==="
  "$PY" -u "$JOB/run_ssl_wide.py" inject --ckpt "$CK" --target-bands "$PRED_BANDS" \
    --n-inject "$N_INJECT" --mags 22,27 --betas=-1,0,1 --sizes 0,0.3 --device "$DEVICE" \
    --max-pairs "$PRED_MAX_PAIRS" --control-fit "$CTRL_FIT" \
    --out "$OUT/inject" --log-every 50 || rc=1
fi
if [ "$PROBE_GO" = 1 ] && [ "$EMBED_PROBES" = 1 ]; then
  echo "=== 9. position leak: grid embeddings of train and tune cells, untrained control ==="
  for M in ssl rand; do
    X=(); [ "$M" = rand ] && X=(--random-init)
    "$PY" -u "$JOB/run_ssl_wide.py" embed --ckpt "$CK" --grid-split train,tune \
      --grid-step "$GRID_STEP" --device "$DEVICE" "${EMB[@]}" "${X[@]}" \
      --out "$OUT/embed/grid_$M.npz" || rc=1
  done
  "$PY" -u "$JOB/run_ssl_wide.py" probe-leak --embed "ssl=$OUT/embed/grid_ssl.npz" \
    --embed "rand=$OUT/embed/grid_rand.npz" --features ssl:centre,ssl:tokens,rand:centre,ap \
    --ap-min-frac 0.9 --out "$OUT/probes/leak.json" || rc=1
  if [ -n "$EXTRA_FIELDS" ]; then
    echo "=== 9b. field identity: grid embeddings of every field on the bands they all have ==="
    MANS=("$OUT/region.json"); for F in $EXTRA_FIELDS; do MANS+=("$OUT/fields/$F/region.json"); done
    DROP=$("$PY" - "${MANS[@]}" <<'PYEOF'
import json, sys
sets = [{r["band"] for r in json.load(open(p))["records"]} for p in sys.argv[1:]]
print(",".join(sorted(set.union(*sets) - set.intersection(*sets))))
PYEOF
    ) || rc=1
    echo "bands left out of the field probe: ${DROP:-none}"
    FL=()
    for F in "$FIELD" $EXTRA_FIELDS; do
      MAN="$OUT/region.json"; [ "$F" = "$FIELD" ] || MAN="$OUT/fields/$F/region.json"
      for M in ssl rand; do
        X=(); [ "$M" = rand ] && X=(--random-init)
        "$PY" -u "$JOB/run_ssl_wide.py" embed --ckpt "$CK" --manifest "$MAN" \
          --grid-split train,tune --grid-step "$GRID_STEP" --drop-bands "$DROP" \
          --device "$DEVICE" "${EMB[@]}" "${X[@]}" --out "$OUT/embed/field_${F}_$M.npz" || rc=1
      done
      FL+=(--field "$F:ssl=$OUT/embed/field_${F}_ssl.npz,rand=$OUT/embed/field_${F}_rand.npz")
    done
    "$PY" -u "$JOB/run_ssl_wide.py" probe-field "${FL[@]}" --features ssl:centre,rand:centre,ap \
      --ap-min-frac 0.9 --device "$DEVICE" --out "$OUT/probes/field.json" || rc=1
  fi
  ZW=()
  if [ "$USE_ZENSUS" = 1 ]; then
    photoz_wait || rc=1
    echo "=== 10a. zensus redshifts on the coadds (read only here) ==="
    if [ -d "$ZENSUS" ]; then
      H=(--hats "merged_specz=$ZENSUS")
      [ -d "$ZENSUS_HOLDOUT" ] && H+=(--hats "merged_specz_holdout=$ZENSUS_HOLDOUT")
      specz() {
        "$PY" -u "$JOB/run_ssl_wide.py" specz --manifest "$OUT/region.json" "${H[@]}" \
          --columns "$SPECZ_COLS" "$@" --out "$OUT/specz/zensus.parquet"
      }
      # Photo-z references are optional to the probe: if their match fails, go on without.
      if specz "${PZA[@]}"; then
        SPECZ=$OUT/specz/zensus.parquet
      elif [ "${#PZA[@]}" -gt 0 ] && echo "specz with photo-z failed; again without" \
        && PZN="" && specz; then
        SPECZ=$OUT/specz/zensus.parquet; rc=1
      else
        rc=1
      fi
      [ -n "$SPECZ" ] && ZW=(--fit-where "specz_set==0")
    else
      echo "zensus not found: $ZENSUS"; rc=1
    fi
  fi
  if [ -n "$SPECZ" ]; then
    echo "=== 10. redshift probe (labels used only here) ==="
    # Only objects the probe fits or scores are embedded: train and tune cells (never the
    # sealed untouched ones), with SPECZ_WHERE.
    W=(); for w in $SPECZ_WHERE; do W+=(--where "$w"); done
    SEL=(--splits train,tune "${W[@]}")
    for M in ssl rand; do
      X=(); [ "$M" = rand ] && X=(--random-init)
      "$PY" -u "$JOB/run_ssl_wide.py" embed --ckpt "$CK" --positions "$SPECZ" \
        --ra-col "$SPECZ_RA" --dec-col "$SPECZ_DEC" --keep-cols "$SPECZ_KEEP" \
        "${SEL[@]}" --sample "$SPECZ_SAMPLE" --device "$DEVICE" "${EMB[@]}" "${X[@]}" \
        --out "$OUT/embed/specz_$M.npz" || rc=1
    done
    XE=0
    if [ -n "$EXT_BACKBONE" ]; then
      "$PY" -u "$JOB/run_ssl_wide.py" embed --ckpt "$CK" --positions "$SPECZ" \
        --ra-col "$SPECZ_RA" --dec-col "$SPECZ_DEC" --keep-cols "$SPECZ_KEEP" \
        "${SEL[@]}" --sample "$SPECZ_SAMPLE" --device "$DEVICE" --external "$EXT_BACKBONE" \
        --out "$OUT/embed/specz_ext.npz" && XE=1 || rc=1
    fi
    zprobes "$XE" || rc=1
  fi
fi
"$PY" -u "$JOB/run_ssl_wide.py" digest --run-dir "$OUT" --out "$OUT/digest.md" > /dev/null \
  || echo "digest failed"
[ "$rc_extra" = 0 ] || rc=1
echo "rc=$rc end=$(date -u +%FT%TZ)"
[ "$rc" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit "$rc"
