# Phase 1 method and artifact increment — 17 November 2026

Latest continuation, verified 18 November: [reference environment, full recipes and
gated executor](environment_executor_2026-11-17.md). The fresh environment passed
144 tests and all 37 full-recipe fixture stages. Existing smoke/policy artifacts
and the modified notebook are unchanged. The record below describes the earlier
method smoke, whose numerical failures remain preserved.

The core model adapters, supporting-model fixture coverage, matched resampling,
validation-fitted postprocessors, immutable per-stage artifacts, guard policies
and planning registry are implemented. The latest
[policy/registry increment](policies_registry_2026-11-17.md) passed 117 tests and
verified 26 derived stages without retraining base models. The sections below
record the preceding method smoke. The complete Phase 1 gate and protocol freeze
are still open.

## Executed verification

- **76 tests passed**, including all earlier data/preprocessing/split/metric
  tests and new method, artifact and runner fixtures. The final suite used the
  runner's CPU thread settings with oneDNN disabled.
- The German/Adult smoke accounted for **44 stages: 40 successes and 4 failures**.
  This comprises 20 parent/EG training requests and 24 postprocessor attempts;
  EG's internal oracle fits are recorded separately.
- Every completed stage's metrics were recomputed from its raw predictions.
  File checksums, row/label/group alignment, training/validation/test separation,
  actual parent scores and matched D17 draws passed the artifact audit.
- `--resume` reused the same 44 recorded identities and left **380 stage files
  unchanged**. Completed parents were not retrained to supply postprocessors.
- At the method checkpoint, the recorded research implementation/configuration
  hashes matched the files used for verification. Subsequent policy work changed
  code hashes; the old artifacts remain verified under their saved identities.

Execution summary: `artifacts/phase1-smoke/summary-4da85fa38274eddd.json`.
Machine-readable integrity results: [smoke_integrity.json](smoke_integrity.json).
Artifacts are local and gitignored. Comparative test metrics were not printed,
used to select settings, or interpreted as campaign findings.

## Four retained CEO failures

The following fixed weighted-CEO fits returned a mixing probability outside
the valid interval [0, 1]:

- German: CEO(B-RF), CEO(NN), CEO(ADB).
- Adult: CEO(ADB).

Their raw mixing/base rates, exception details and parent IDs are preserved in
`failure.json`. Values were not clamped, algorithms were not replaced, and the
failed rows remain in the execution summary. The CLI exits with code 1 while
any recorded stage has failed, including when `--resume` reuses that record.
That status is intentional; it is not a claim that all 44 algorithms succeeded.

This smoke uses **2 neural epochs and EG max_iter=5**, versus the proposed main
recipes of 50 epochs and max_iter=50. Architecture, batch size and the declared
split/seed structure are explicit in the config. These short runs check plumbing
and numerical failure handling. They are neither a runtime pilot nor evidence
about the methods' comparative performance. The full test suite ran concurrently
with part of the smoke, so elapsed times are not scheduling estimates.

## Implementation evidence

| Component | Implemented behavior |
|---|---|
| LR/RF baseline and Reweighing | Training-only weights, explicit seed/thread settings, resolved estimator parameters, controlled favorable score >=0.5 decision rule |
| XGBoost/LightGBM/TabNet | Supporting adapters exercised on fixtures; CPU and training seed routed explicitly; TabNet uses no outer-validation early stopping, with RW through its weighted sampler |
| NN and ADB | AIF360 0.6.1 / TensorFlow 2.15.1; isolated CPU graph/session; exact predictor view and separate protected metadata; explicit batch/epoch settings |
| F06 weight test | Same data, groups, order and random state gave exactly equal ADB scores under different instance weights; a weighted LR positive control changed scores |
| D17 | Weighted/uniform inverse-CDF draws share uniforms over stable source IDs; aligned fit sample IDs, labels, groups, probabilities and multiplicities saved |
| EG-LR/RF | EqualizedOdds; inspected/pinned probability adapter; public seeded decisions; weighted oracle audits, iteration/gap/mixture and internal-fit diagnostics |
| CEO/TO | Fitted on validation only, using exactly the recorded parent scores; no parent refit; raw numerical failures retained; probability/score semantics saved |
| Run artifacts | Full data/split/config/code/environment/parent identity; primitive NPZ arrays; full-precision JSON metrics; warnings/logs; checksums; explicit failures and incomplete-run rejection |

The [pinned AIF360 ADB source](https://raw.githubusercontent.com/Trusted-AI/AIF360/v0.6.1/aif360/algorithms/inprocessing/adversarial_debiasing.py)
does not consume instance weights and drops incomplete batches after each epoch's
shuffle. The adapter preserves that implementation behavior and records omitted
row counts and optimizer steps. It restores NumPy's global state after upstream
calls that reseed it. Its retained upstream loss log is a sampled batch trace
printed to six decimals, not a full-precision per-epoch loss history.

CEO stores its sampled postprocessed scores and analytical decision probabilities
separately. EG/TO scores are probabilities of a positive decision, not assumed
calibrated outcome probabilities. The result schema preserves this distinction.

## Commands

From `D:/FairLearn`, using the already validated local environment:

```powershell
backend/venv/Scripts/python.exe scripts/verify_smoke_artifacts.py artifacts/phase1-smoke/summary-4da85fa38274eddd.json
backend/venv/Scripts/python.exe -m unittest discover -s tests -v
```

The smoke has already been executed; rerunning it manually is unnecessary.
Because research code hashes have changed, the ordinary training runner would
now create new identities. Use the explicit saved summary for offline policies
as documented in the latest increment.
`--resume` never automatically retries a failed or incomplete attempt. An
incomplete attempt is rejected explicitly. Retry policy for infrastructure
failures remains a campaign-executor requirement, preserving prior attempts.

## Remaining gates

1. The bound executor, full transitive environment lock and full-recipe fixtures
   now pass their implementation checks; see the latest record above.
2. Same-configuration repeats, cross-machine checks and
   instrumented peak-memory/storage/runtime pilot. Peak memory currently remains
   explicitly unmeasured in the artifact status.
3. Legacy correction ladder, paired statistical procedures and one-command
   paper reconstruction; independent student verification before freezing.

No full campaign, publication, email, git commit or push was performed.
