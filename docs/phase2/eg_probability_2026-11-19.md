# EG probability-contract correction — 19 November 2026

The first COMPAS reference cell exposed an EG-RF output-contract failure. Its
original failed attempt and all completed German/COMPAS artifacts are preserved.
The correction changes EG score representation at the upper endpoint; it does
not change training, weights, recipes, upstream randomized decisions, the global
probability validator, CEO validity rules or G's score-comparison tolerance.

## Observed evidence

Original failed campaign attempt:
`e8e1e8f72cb3240fb350858c2d7973d8fd0c4e746dc678deafb03a6c4b3aa882`.
It saved the contract error but no raw probability extrema or oracle count.

A single separate gated diagnostic fit used the identical configuration and
seed, retaining the original failure. Diagnostic attempt:
`851e944548ff6b4fab1e0f172a00cc3f4ac27f1b335e2429caf93f7abf704c44` in
`artifacts/phase2-probability-diagnostic/`. It reproduced the failure and observed:

- Three positive mixture weights: `0.9709207602332587`,
  `0.014644144874548588`, `0.014435094892197187`; all other weights zero.
- Accurate `math.fsum` and NumPy sum both give `1.0000000000000044`.
- 528 of 1,443 validation probabilities equal that value, 20 representable
  float64 steps above 1; hexadecimal `0x1.0000000000014p+0`.
- Both unchanged upstream PMF calls returned byte-identical arrays. The eight
  reconstructed offending rows had all active oracle predictions equal to 1;
  their accurately summed products match the reported upper value.
- The diagnostic recorded 23 oracle calls and six iterations. The original
  failed attempt's oracle count remains unknown; it is not filled retroactively
  from this separate fit.

The learned weight sum itself has the residual. This is not merely a final
dot-product summation error. Pinned Fairlearn 0.14.0 obtains LP weights directly
from SciPy `linprog(method="highs-ds")` with an equality requiring their sum to
equal one and without an options override. Installed SciPy 1.17.1 documents a
default primal feasibility tolerance of `1e-7`, consistent with the
[official SciPy documentation](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs-ds.html).
The observed sum is consistent with an approximate LP equality solution; the
diagnostic did not capture a solver termination record.

Machine-readable facts/hashes: `eg_probability_diagnostic_2026-11-19.json`.

## Fixed rule, chosen before comparative test analysis

`research/methods/classical.py` declares an EG-only feasibility budget of `1e-7`,
based on that independent solver contract, not selected to equal the observed
20-step residual. The budget is much wider than the observed value; its meaning
is solver feasibility, not machine precision. G retains its separate initial
absolute score-comparison tolerance of `1e-6`.

The adapter requires finite nonnegative scores and weights, with
`abs(math.fsum(weights) - 1) <= 1e-7`. Probabilities must also stay below `1+1e-7`
and an outward-rounded accumulation bound `S*(1+gamma_n)`, where `S` is the sum
of nonnegative weights and `gamma_n = n*eps/(1-n*eps)`. That separate summation
allowance is scaled by the weight sum; it does not substitute for the LP bound.
Malformed shapes remain implementation errors. Invalid numeric contracts are
retained as explicit numerical failures with diagnostics.

For an eligible value above 1, the effective Bernoulli probability is stored as
1. Every in-range value is unchanged; weights are never renormalized. Fairlearn
uses `p >= uniform`, with uniform draws in `[0,1)`, so this upper replacement
preserves every possible decision. A corresponding lower replacement is not
made: it could change the result when the uniform draw is exactly zero.

The adapter still obtains labels from unchanged upstream `predict` and checks
that replay from the saved effective probabilities produces exactly those
labels at the requested seed. Raw probabilities and correction masks are saved
as primitive NPZ extra arrays and survive prediction-only replay. Weight-sum
residuals, raw bounds/hashes, correction counts and the declared rule are saved
in diagnostics; resolved parameters identify the rule. Thus the numerical
adjustment is explicit and auditable, including its effect on stored scores.

## Validation and source identity

Eleven focused tests pass without fitting a model. They include the observed
case, acceptance elsewhere inside the independently defined budget, rejection
of negative/nonfinite/oversized values, unchanged global strict validation,
bitwise preservation of in-range values, and installed Fairlearn prediction
versus frozen replay for all 30 seeds using static binary oracle fixtures.

The complete corrected-source suite passed **196 tests** in 81.038 seconds.
Evidence: `eg_fix_tests_2026-11-19-v2.json` (supersedes an initial metadata capture
whose reporting process omitted CPU configuration; the actual test command
configured six threads correctly). Independent code review found no actionable
correctness issue. Label invariance does not imply AUROC/AUPRC invariance:
upper-endpoint correction can introduce score ties, and those metrics use the
explicitly saved effective probabilities.

Full-recipe validation for the corrected source completed **37/37 successful
stages** in the separate `artifacts/full-recipes-eg-contract/` store, including
all 30 replay seeds per stage. Report:
`../phase1/full-recipes-61453c34ec464939.json`; its SHA-256 is
`040aab58f313a4b64838a193af1a531470ebfd170a833d7d064c3ccec06bd397`.
Stage integrity/current code/environment bindings were checked in
`corrected_recipe_integrity_2026-11-19.json`. The original fixture artifacts
remain untouched.

On 20 November, the focused regression runner passed 11 additional nontraining
tests, then **all 31 real-data stages passed** through the new gate ledger:
exactly one COMPAS EG-RF parent and 30 prediction seeds. All saved artifacts
verified; the raw validation PMF exactly matches the original diagnostic hash.
The numerical defect therefore recurred unchanged in the raw fitted output,
while the explicit effective-probability rule allowed valid saved outputs.
Raw arrays/masks remain bitwise unchanged through all 30 frozen predictions,
and decisions agree with both raw and effective probability replay.

Evidence: `eg_probability_regression_2026-11-20.json`; summary:
`artifacts/phase2-eg-contract/summary-589971439590a18f.json`. The corrected parent
is `665c042076a225619e913bb4c86d6d0175e95afd4f3d20ef9d9bcccff69f7651` and
recorded 23 oracle calls. The original failure and diagnostic remain untouched.
No full G or runtime-pilot gate is inferred from this focused check.

Before changing the one scientific source file,
all 72 snapshot files were archived and verified in
`artifacts/source-snapshots/reference-1674edcd56ad922a.zip`; inventory and archive
hash are in `reference_source_snapshot_2026-11-19.json`.

The actual old manifest was rejected after the source change with zero handler
calls and no store created. Evidence:
`stale_binding_check_after_eg_fix_2026-11-19.json`. The old environment remains
valid, but old full-recipe/G/pilot reports belong to the archived scientific
source. Corrected-source recipe evidence and a new bound manifest are required
before another pilot fit. No old smoke attempt is retrained or overwritten.
