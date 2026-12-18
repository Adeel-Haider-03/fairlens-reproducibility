# Guard policies and experiment registry — 17 November 2026

The validation-only guard policies, the separately named adaptive CEO sensitivity,
and the planning registry are implemented. **117 tests pass**. This completes the
policy/registry increment; it does not freeze the protocol or execute the campaign.

## Executed policy verification

The offline command reused the explicit German/Adult smoke summary
`artifacts/phase1-smoke/summary-4da85fa38274eddd.json`. It verified those artifacts
using their saved configurations, rather than rebuilding identities with current
code. No base model was trained. The source runs still use the previously
documented two-epoch neural and five-iteration EG smoke recipes.

The new summary is `artifacts/phase1-policies/summary-a858a60b59d55fba.json`:

- 18 guard stages: OFF plus four support thresholds with each of RW-RF/RW-LR
  fallbacks, for both datasets. OFF is shared because it has no fallback input.
- Six adaptive CEO candidate fits: fnr/fpr/weighted for each saved ADB parent.
- Two adaptive selections with the declared RW-RF fallback.
- **24 successes and two retained failures**. Both failures are OFF preserving
  the original failed CEO(ADB) outcome; no raw failure was overwritten.

The artifact audit reproduced all 20 policy decisions from validation outputs,
verified exact copying of selected predictions, checked fitting IDs and partition
separation, and recomputed stored metrics. The original 380 stage files remained
unchanged. Resume left all 227 derived files unchanged, including the summary.
Evidence: [policy integrity](policy_integrity.json) and
[resume integrity](policy_resume_integrity.json).

These are correctness checks. Neither selected settings nor comparative paper
claims were drawn from these test outcomes. Both CLI executions intentionally
returned exit code 1 because failed OFF outcomes remain in the summary.

## Policy semantics

The policy API accepts validation arrays only. Threshold zero disables support
alone; OFF disables all gates and does not inspect a fallback. The other gates
use accuracy at least the validation majority baseline, balanced accuracy at
least 0.55, and positive prediction fraction within the inclusive [0.02, 0.98]
interval. Undefined balanced accuracy rejects the candidate. Every available
failed gate and raw failure is retained. An unused failed fallback does not
invalidate an accepted candidate; a selected failed fallback fails the policy.

Source checks match dataset definitions, split identities, seeds, representation,
provenance, actual method configurations and exact validation IDs/labels/groups.
The orchestrator loads selected test outputs after the decision and then checks
their alignment. Tests demonstrate that changing test labels changes evaluation
but cannot change selection. Validation/test ID overlap is rejected.

The adaptive sensitivity is **the legacy selector on corrected ADB parents**,
with RW-RF as its explicit fallback. It preserves parent score clipping to
[0.001, 0.999], the minimum-group-50 gate, the original 1e-9 accuracy tolerance,
four-decimal SPD rounding and fnr/fpr/weighted tie order. It is not an execution
of the historical correction ladder or its family-specific fallbacks.

An independent review exposed an additional historical distinction: AIF360's
original prediction code compares uniform draws with raw mixing rates even
when those rates are invalid. The adaptive candidate mode explicitly preserves
that library behavior, including NaN comparisons, without editing the rates.
Its diagnostics record invalid parameters; analytical decision probabilities
are omitted when the mixing domain is invalid. Five of these six smoke
candidates had invalid raw mixing parameters. A successful historical-mode
execution therefore does not certify valid CEO mixing probabilities. The main
raw CEO mode retains the strict numerical failure gate. Tests cover both modes,
including a rate of 2 and NaN.

## Planning registry

`research.registry` exports a dependency graph and a CSV manifest without
training. Scientific identity is independent of experiment membership, allowing
identical A/B/C/F/G reference requests to be reused. Data/configuration and
environment hashes still need to be bound by the campaign executor before these
planning identities become executable artifact identities.

| Coverage | Unique nominal requests |
|---|---:|
| A–D parent fits, including D17 | 6,036 |
| A–D parent fits, excluding D17 | 5,484 |
| A–D core postprocessor fits | 5,904 |
| Additional F parent / postprocessor fits beyond A–D | 320 / 560 |
| Additional G parent / core postprocessor fits | 128 / 96 |
| P prediction requests on 56 frozen fitted systems | 1,680 |
| Adult-only D18 historical baseline branches | 20 |

The full graph contains 33,068 nodes: 6,484 controlled parent fits, 7,028
postprocessor fits, 15,136 prediction requests, 3,820 policies, 580 legacy
reconstruction tasks and 20 D18 branches. A legacy task can contain multiple
fits; these task counts are not runtime or total-training estimates. EG's internal
oracle fits are excluded from the nominal parent counts. No claim of independent
stochastic LR fits is implied.

The planning interpretations recorded for freeze review are:

- G means three total repetitions, numbered 0–2; the matching reference can
  serve as repetition zero. Repeat identity prevents merging repetitions 1/2.
- Main guards cover A/B/C/D and G; F and P add no guard grid. RW-LR fallback
  and adaptive selection are A/B sensitivities.
- F fits postprocessors for ADB's tuning grid. NN at 50/150 epochs is its
  control; there is no extra NN-150 postprocessor grid.
- P makes 30 seeded predictions from each frozen system, without parent or
  postprocessor refits.
- Non-German datasets reuse the unchanged German-only correction rung.
  Historical environment, adapter and exact corrected RNG/split mapping remain
  unresolved and explicitly block the legacy tasks.

Coverage is recomputed from the graph; stale counts, duplicate identities,
missing dependencies and non-prediction P requests are rejected. Fourteen
registry tests cover the grids, overlaps, modes and blocked execution status.
The export is `data/prepared/registry/nodes-a59ade2dc9241c02.jsonl` with SHA-256
`a59ade2dc9241c0235b80ab3cdf0bb43671eea25b7fac17ed1736a8dc2f76d15`.
The compact [coverage report](registry_coverage.json) is retained with this record.

## Commands and next gate

No manual rerun is needed. These commands inspect/reuse the recorded work:

```powershell
backend/venv/Scripts/python.exe -m research.registry
backend/venv/Scripts/python.exe -m research.apply_policies --from-summary artifacts/phase1-smoke/summary-4da85fa38274eddd.json --resume
backend/venv/Scripts/python.exe scripts/verify_policy_artifacts.py artifacts/phase1-policies/summary-a858a60b59d55fba.json
```

The ordinary training runner hashes all research code/configuration. Its current
identity differs from the older smoke, so invoking that runner now would create
new training requests rather than reuse the old 44 stages. Use explicit source
summaries for offline derivation. Code changes similarly produce new derived
identities; integrity auditing existing artifacts does not require refitting.

Next: validate the complete reference environment and full recipes, implement
the gated campaign executor and explicit infrastructure retry identities, then
measure repeatability and the runtime/memory/storage pilot. Historical ladder
execution, statistical analysis, cross-machine checks and independent student
review remain open. No campaign launch, commit, push or message was performed.
