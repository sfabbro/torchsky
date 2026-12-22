# Restart safely · 14 December 2026

The handoff lives under the private lab. Links assume the three sibling checkouts under `/Users/fabbros/src/astroai`. This is a map to the live files, with content hashes for drift detection. It does not replace a backup, raw datasets, software environments or the original discussion. Keep this directory and all OneSky research private.

## Local state at capture

| Repository | Branch and base revision | What matters beyond the commit |
|---|---|---|
| [Torchsky](../../../../torchsky) | main · `b1ff21c095e2a811e79c327047d1369b355c9dd8` | 12 status entries. Crowded temporal fitting, stellar calibration, background, tests, PSF conventions, generated docs and an unrelated research plan. |
| [torchsky-harness](../../../../torchsky-harness) | main · `7d7167ca22f8d448b7cd485a2dcbb75867457a09` | 73 status entries. Many Dec 12–13 scripts, protocols, tests and scorecards untracked. Concurrent work includes unrelated CANFAR and other changes. |
| [torchsky-lab](../../../) | onesky · `5f116b7789f4153d4e350c9d174b150eedd44515` | Seven status entries before this handoff. Modified candidate_b_freeform.py, new tiled support test, bridge and response solver with tests, merge roadmap. |

Always run `git status --short --branch` in each checkout and look at the relevant diffs and untracked files before editing. A git diff alone misses many files. Preserve the working trees. No blanket staging, resets, new worktrees, commits or pushes as part of this handoff. Read each repo's AGENTS.md. The old request to commit earlier work is historical. Keep ongoing development separate. The user has asked to use Sol 6.2 High for implementation work as well as Astra when available.

### Entry points

- [Research plan](../../../../torchsky/torchsky_psf_research_plan.md), [public conventions](../../../../torchsky/docs/models/psf-conventions.md), [OneSky v7](../onesky.md) and [private merge decisions](../TORCHSKY_MERGE_ROADMAP.md). Keep the private material local even where the path is in a public checkout. Avoid copying private history or algorithms wholesale into Torchsky.
- [Harness guide](../../../../torchsky-harness/docs/psf-benchmarks.md), [comparison definitions](../../../../torchsky-harness/campaigns/continuous_sky/psf_comparisons.toml), [protocol inputs](../../../../torchsky-harness/campaigns/continuous_sky/protocol/in), [CANFAR instructions](../../../../torchsky-harness/docs/canfar.md), [WIRCam plan](../../../../torchsky-harness/benchmarks/scorecards/20261213_psf_wircam_repeat/plan.md).
- [Harness work log](../../../../torchsky-harness/.cursor/harness/trajectories), [core work log](../../../../torchsky/.cursor/harness/trajectories), [private work log](../../../.cursor/harness/trajectories). Historical checks recorded there include 8 core background tests, 12 private response/bridge tests and groups of 40 WIRCam, 33 reciprocal-camera and 27 NIRCam harness tests. They overlap. The core background change also had preflight, type, API and docs checks. These were prior runs. The handoff did not rerun those tests.

## Evidence check from this handoff

Ran the saved-product scorer in the harness Pixi test environment with the previously installed subject and no PYTHONPATH. The installed module resolved under `/private/tmp/psf-repeat.vfGXfIdb/subject/lib/python3.13/site-packages/torchsky`. The audit exited 1 for incomplete coverage. **22 scored, 127 missing, zero invalid.** The [track inventory](tracks.json) retains observables, roles, status and paired file hashes. It omits bulky result payloads. The [table](COMPARISONS.md) links the files. The scorer is authoritative if work has changed since this snapshot.

To check file identities from the parent of the checkouts, use the following commands. A mismatch may be subsequent work. Inspect it before deciding whether it changes the interpretation.

```sh
cd /Users/fabbros/src/astroai
shasum -a 256 -c torchsky-lab/experiments/onesky_v7/psf_handoff_20261214/files.sha256
```

The list contains 929 files from 94 saved PSF entries and 309 selected source, test, protocol or guide files. It excludes unrelated spectroscopy studies, the raw archives, virtual environments and ephemeral jobs. Do not count scorecard directories as independent scientific comparisons.

## Bounded checks for the next change

Use Pixi for all Python invocations. From the harness checkout make sure the test environment has an explicit noneditable installation of the intended Torchsky revision. Rebuild only if needed, with no concurrent job using that environment. Confirm the installed version and import path. The following commands are for resumption, not a record of commands executed in the handoff.

```sh
cd /Users/fabbros/src/astroai/torchsky-harness
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -c 'import torchsky; print(torchsky.__file__)'
V7=../torchsky-lab/experiments/onesky_v7
pixi run -e test -- python -m pytest -q -p no:cacheprovider \
  "$V7/test2_solver/test_torchsky_bridge.py" \
  "$V7/test2_solver/test_fit_response.py" \
  "$V7/test1_f6/test_tiled_support.py"
```

Add the new test to the same focused invocation. For a transfer-study change, use the corresponding harness checks. The final command audits stored results only and deliberately reports incomplete coverage until required tracks are filled.

```sh
pixi run preflight
pixi run -e test -- python -m pytest -q \
  tests/test_psf_cross_camera.py tests/test_psf_nircam_camera_holdout.py \
  tests/test_psf_wircam_predictive.py
pixi run -e test -- python -m benchmarks.score_psf_campaign
```

For core changes use targeted bounded tests in Torchsky, `pixi run preflight-push` before a push, `typecheck` and `api-manifest-check` where applicable, `docs-contract` when changing its docs. Avoid tree-wide formatting and full local suites. At most two local pytest workers and two OpenMP threads on this Mac. Use torchfits for FITS at the boundary. Core code stays tensor-native. No import of lab or harness code into the public package. Never launch a full benchmark campaign automatically.

## Jobs and data

**Archived successes.** [WIRCam receipts](../../../../torchsky-harness/benchmarks/scorecards/20261213_psf_wircam_repeat/runs.json) record `k89c9txe` for stars and `cj0mr4cs` for reversed roles, both exit 0. [NIRCam receipt](../../../../torchsky-harness/benchmarks/scorecards/20261213_psf_nircam_camera_holdout/runs.json) records `z16w7np6` exit 0. The frozen [NIRCam protocol](../../../../torchsky-harness/benchmarks/scorecards/20261213_psf_nircam_camera_holdout/protocol.json) SHA-256 is `2aa9bb331953b7547e654e220c63a78b987cd5f0435c75d69001b627ace1cdd5`. The recorded Torchsky 0.6.0 wheel is `4bdff81c68d817afbd6074c79a186004bcd2890346c2cbc1df528427c5e486d6`. Local and remote output hashes can differ even where the metrics agree.

**Unresolved historical launches.** [Full-plane status](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_full_plane/status.json) records scheduler failures with pending replacements `e1vgn297` DECam griz and `o3gvad47` MegaCam as of 12 December. Earlier `fq4217em` and `sf7ld5o4` failed the GPU environment solve for missing `__cuda`. `ch3js5nz`, `ou1spby1` and `cejedxup` have unknown outcomes. On 14 December a fresh `canfar ps --all -o json` returned 166 entries with no PSF name matches and none of the queried replacement, WIRCam or NIRCam IDs. An absent ID is not evidence of success, failure or current scheduling. No jobs were launched, restarted or stopped. Before retrying inventory durable reports and verify unique job names, running sessions and source identities. Never disturb unrelated work.

| Asset | Locator at capture |
|---|---|
| WIRCam pairs | `torchsky-harness/data/wircam/15AD91-OGLE-2008-BLG-270-H` and [manifest](../../../../torchsky-harness/campaigns/continuous_sky/protocol/in/psf_wircam_bulge_20261213.json) |
| DECam development pairs | `/private/tmp/torchsky-fullplane.NB8WWK/r-repeat`, [replay](../../../../torchsky-harness/benchmarks/scorecards/20261211_decam_r_repeat/README.md) |
| M92 inputs | `/private/tmp/psf-third.FiqLH4wt/inputs` and [manifest](../../../../torchsky-harness/campaigns/continuous_sky/protocol/in/psf_m92_f277w_inputs.json) |
| Subject wheel | `/private/tmp/psf-repeat.vfGXfIdb/bundle/torchsky-0.6.0-py3-none-any.whl` |
| Ground transfer | [Full fit and smaller draws](../../../../torchsky-harness/benchmarks/scorecards/20261213_psf_cross_camera/README.md) |
| CANFAR | `/scratch` for staging and computation. Keep compact products and receipts durable. Private OneSky work under `/arc/projects/astroai/torchsky/`. Gaia spectra under `/arc/projects/hats`. |

All temporary paths can disappear. Verify manifests, source hashes, selected stars and the subject before reusing anything. The recent real-data jobs used `images.canfar.net/astroai/improc:latest`. Record a digest and peer versions for a new comparison. Confirm actual executable availability, mounted inputs, working GPU and disk before a large batch. Keep source snapshots, launch receipts, checkpoints, per-CCD failure rows, logs, exit markers and output hashes. Do not use a shared public path for the private solver.
