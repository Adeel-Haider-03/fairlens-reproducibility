# Reference environment, full recipes and gated executor — 17–18 November 2026

This increment continues the recorded checkpoint without rerunning the saved
German/Adult smoke. All D8–D19 approvals remain recorded. The protocol is not
frozen and the full campaign has not been launched.

**Completed verification on 18 November:** the fresh 74-package environment
passed validation; **144 tests passed**; **all 37 full-recipe fixture stages
succeeded**. The bound graph has 32,468 controlled identities and 600 blocked
historical tasks. All 609 pre-existing smoke/policy/notebook files are unchanged.

## Implementation

`research.campaign` binds the reviewed planning graph to existing dataset and
split manifests, complete code/configuration provenance and a reference
environment identity. Binding is read-only with respect to data and training.
The original planning export remains unchanged. Historical tasks stay blocked.

Execution requires explicit node selection. Dependencies are processed in graph
order; missing saved dependencies are not implicitly fitted. The optional
`--with-dependencies` flag explicitly selects the prerequisite nodes. Completed
or failed artifacts are checksum-verified on resume. Experiment membership is
separate from scientific identity, while repeat IDs remain part of that identity.

`research.campaign_stages` connects the full reviewed recipes to existing
adapters. Postprocessors fit on validation scores from saved actual parents.
Policies retain the existing validation-only selection boundary and resolve test
outputs after selection. Raw failures and policy fallback outcomes remain distinct.

`research.frozen` saves sufficient decision state for the fixed validation/test
observations. EG/TO replay their saved positive-decision probabilities with the
inspected Fairlearn random-uniform comparison. CEO replays saved parent scores,
raw mixing/base rates, group-0-then-group-1 draws and the upstream `<=` comparison.
It preserves the separately labelled legacy invalid-rate behavior. This supports
P without serializing arbitrary fitted objects, loading pickle, retraining a
parent or fitting a postprocessor. It does not support unseen observations.

Infrastructure retries are explicit directives containing the previous attempt
ID, reason and hashed evidence. They create a new attempt identity and new
descendant identities while retaining all prior bytes. Numerical, dependency and
implementation/input failures are not automatically retryable. Interrupted fits
require an explicit record that the previous process is stopped. A sequential
store lease prevents concurrent executors from claiming the same store; a stale
lease needs deliberate inspection, not automatic removal.

## Reference environment work

The complete installed research dependency closure is 74 packages, including
pip/setuptools/wheel. The chosen reference is CPython 3.11.0, Windows AMD64, CPU,
six threads and oneDNN disabled, matching the existing validated adapter platform.
The existing `backend/venv` is preserved. `pandas==3.0.1` is the installed and
directly pinned version; PLAN's earlier 2.2.3 was only a candidate. AIF360 0.6.1,
TensorFlow 2.15.1 and Fairlearn 0.14.0 remain unchanged.

`scripts/build_reference_lock.py` exports the exact transitive dependency closure
and hashes wheel archives. `scripts/download_reference_wheels.py` retrieves exact
compatible wheels from official PyPI URLs, verifies PyPI SHA-256 values and keeps
the URL/hash inventory. A new `.venvs/fairlens-reference` environment is isolated
from the historical venv. The wheelhouse and venv are ignored local artifacts.

All 74 exact wheels were downloaded, checked against official PyPI SHA-256 values
and installed offline in the fresh venv with `--require-hashes`. The exact lock is
`research/environments/windows-cp311.lock.txt`; wheel identities and the official
URL inventory are alongside it. All four records (candidate pins, lock, wheel
manifest, PyPI inventory) were independently checked for 74-package agreement,
compatible wheel tags and matching direct pins. No legacy environment packages
were copied into the new venv.

The complete installed-file audit passed: **33,980 distinct hashed files** were
verified, with 13,814 bytecode entries and 74 unhashed RECORD entries counted
separately. Pip check, scientific import probes, live import origins, exact
package/platform identity and the pinned EG source check passed. Evidence:
[`environment-e73d630ffcd54022.json`](environment-e73d630ffcd54022.json).
The environment ID is
`fa7fe2a6ed71f2d9873130128810a4dec63a5e073a79ecca2496b8faa6b23c51`.

Two normal installation details required precise handling: the NumPy wheel ships
one bytecode cache that pip regenerates, and TensorBoard/TensorFlow both generate
the same `tensorboard.exe` entry point. The NumPy source is byte-identical to the
wheel and its installed bytecode matches compilation of that source. Bytecode
entries are counted separately from immutable source/native-library checks. The
shared launcher is accepted only under the current venv's Scripts directory,
with identical entry-point declarations and a matching owner's recorded hash;
the overlap is recorded explicitly. Complete RECORD inventories remain hashed.

The first validator attempt used a namespace package's absent `__file__`; the
probe was corrected to `pytorch_tabnet.tab_model`. No model recipes ran during
these environment checks. Direct pin validation and live import-isolation checks
were strengthened following independent code review.

## Full-recipe correctness contract

`scripts/validate_full_recipes.py` requires the passed environment report. It uses
1,024 synthetic training rows and distinct 128-row validation/test fixtures.
This executes four full AIF360 batches and one full TabNet batch per epoch.
Recipes retain 100-tree boosters/RF, LR max_iter=2000, TabNet 50 epochs with its
declared dimensions/batches, NN/ADB 50 epochs and EG max_iter=50. EG may converge
before its cap; actual iterations/oracle fits are retained.

The audit also includes the complete ADB epoch/weight settings, NN-150, D17's two
matched resampling paths and the full-recipe ADB weight-invariance check with a
weighted-LR positive control. It observes actual estimator sample weights and
the actual TabNet weighted sampler. Thirty prediction seeds are checked against
upstream outputs. Core postprocessors operate after parents are closed; an
independent validation-only postprocessor fit supplies the replay comparison.
That duplicate audit fit is not a campaign request or a base-model refit.

Expected raw CEO numerical failures remain recorded and do not certify valid
mixing parameters. Unexpected failures fail the audit. These are bounded
correctness checks, not a measured campaign pilot or comparative paper findings.

The executed audit recorded **25 parent/audit stages and 12 core postprocessor
stages, all successful**, with all 30 prediction seeds checked. The 25 include
the 16 primary configurations, seven additional ADB epoch/weight settings,
NN-150 and the full-recipe ADB nonunit-weight invariance audit. No raw numerical
failure occurred on this synthetic fixture; the original smoke's numerical
failures remain unchanged and are not contradicted by that result.

Evidence: [`full-recipes-e68eb285569a3a1d.json`](full-recipes-e68eb285569a3a1d.json),
with immutable stages in `artifacts/full-recipes/`. The complete recipe audit
uses distinct stage identities and does not retrain the earlier smoke runs.

## Gates and commands

Gate evidence lives in `docs/phase1/campaign-gates.json`, outside the hashed
research source/configuration tree to avoid a circular evidence hash. Every
evidence file is checksummed; full recipes and later protocol gates are bound to
the code/configuration and environment they actually validated. Campaign freeze
also binds the exact manifest and evidence set. Missing/stale evidence fails closed.

`pilot` mode is limited to 32 parent fits and 256 explicitly selected nodes per
invocation and requires environment/full-recipe evidence. Its total allowed
scope is primary one-hot/A-in s0/m0 (including G repeats); m1/m2 only for
ADB, EG-LR/RF and B/RW-TabNet timing representatives; and m0 NN/ADB-150 at weight
0.1. Prediction/postprocessing/policy descendants must have allowed ancestors.
This is an execution allowance, not a selected or executed pilot. Other splits,
training seeds, representations and sensitivity weights require campaign gates,
so splitting A/B into small batches cannot bypass the freeze. Campaign mode additionally requires
same-configuration repeatability, cross-machine evidence, instrumented
runtime/memory/storage pilot, statistics fixtures, independent data review,
legacy accounting, analysis plan and a recorded protocol-v1 freeze. No command
automatically creates those attestations.

The CLI defaults to binding/status inspection, not execution:

```powershell
.venvs/fairlens-reference/Scripts/python.exe -m research.campaign --bind
.venvs/fairlens-reference/Scripts/python.exe -m research.campaign --manifest <saved-manifest.json>
```

The executed binding is
`data/prepared/campaign/manifest-61dbdf39bc035559.json`; its complete identity is
`61dbdf39bc035559e76018f4a3f7c8f6fa5376e5265a3c0793a793624ebca50d`.
It contains 33,068 nodes, including 32,468 controlled scientific identities and
600 explicitly blocked historical tasks (580 legacy tasks plus 20 D18 branches).
The original planning export and its counts were not regenerated or overwritten.
The gate ledger now references only the two actually passed environment/recipe
reports; every later evidence gate and protocol freeze remains open.

The real bound executor was then invoked against that unfrozen ledger. It
accepted environment/full-recipe evidence and rejected execution on all seven
remaining evidence gates plus protocol freeze. **Zero model fits occurred and
no artifact store was created.** This supplements the mocked gate fixtures with
a check of the actual bound manifest and installed environment. Evidence:
[`campaign_gate_check_2026-11-18.json`](campaign_gate_check_2026-11-18.json).

Execution, when the relevant gates actually pass, requires `--execute --nodes`
and the exact saved manifest. P-only requests should name prediction nodes and
reuse the saved dependencies. Do not add `--with-dependencies` when the intent is
prediction-only reuse.

## Verification and remaining work

The initial 18 executor/frozen-state tests passed in the existing environment. They
include an actual bounded full LR fit and TO fit in a temporary store, no-refit
prediction replay, failure-preserving fallback, missing dependency rejection,
repeat separation, immutable resume, explicit infrastructure/interruption retries
and stale/missing evidence rejection. The final fresh-environment suite passed
**144 tests**, including seven environment tests, the bounded pilot-scope checks,
and the shared-launcher boundary. The exact tested source/test identities are in
[`executor_tests_2026-11-18.json`](executor_tests_2026-11-18.json).
An optimized-Python invocation was correctly
rejected before recipe training, so `-O/-OO` cannot disable audit assertions.

The final artifact audit verified every new stage's checksums, all 30 replay-seed
records and the exact current code/environment binding. The original 609-file
inventory, including file membership and notebook bytes, remains unchanged.
Evidence: [`checkpoint_integrity_2026-11-18.json`](checkpoint_integrity_2026-11-18.json).
Historical ladder/D18 execution, statistics, independent student
checks, cross-machine checks, the measured pilot and protocol freeze remain open.
Peak memory remains explicitly unmeasured by the stage artifact runner; no pilot
or runtime/storage estimate is claimed here. No email, publication, commit or push
has been performed.

Current NPZ stages retain aligned context and some repeated score arrays for
auditability. Storage planning must measure this actual layout; no deduplicated
release size or reusable model for unseen observations is claimed.
