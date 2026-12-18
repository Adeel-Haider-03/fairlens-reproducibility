# FairLens analysis plan — v1.0 (protocol-v1 candidate)

**Status.** Approved on 28 November 2026 by delegation. Adeel Haider (author)
delegated the remaining design decisions and plan approval to Claude in chat.
Co-author Abu Zar Farid and supervisor Dr. Imran Khalil have not yet reviewed
this version. The plan governs protocol-v1 once the freeze is recorded in the
gate ledger. The freeze is still blocked by the independent student data
review (§12).

This plan puts [PLAN.md §9](../PLAN.md#9-metrics-estimands-and-statistical-procedure)
into operation and does not replace it. It records decisions D20–D22 (§13).
Where the two documents differ, PLAN.md governs, and the difference is a
defect to be logged under change control.

## 1. Binding

| Item | Value |
|---|---|
| Campaign manifest ID | `0b2a403dd197c243037a95715e35d2b2cd671bdc254fca455be4f06636b2f750` |
| Manifest file SHA-256 | `c26db2024a4925ed2780a890931f6f5b1c61987a094d00657744d8ad956be293` |
| Registry SHA-256 | `04522601a1f438ab1d3db2c5acf0b8bb1511c3d66cf31ef7c17e604c45cb118d` |
| Environment ID | `fa7fe2a6ed71f2d9873130128810a4dec63a5e073a79ecca2496b8faa6b23c51` |
| Reference machine (laptop A) `machine_id` | `d7db9972979f3ca954a73b3665df1a2c3ebd4952a9b9a0f0b98b075d49fc4dbf` |
| `scripts/paired_statistics.py` | `5d57749ef17c4c472b87893d6810b7c68650d7ba7c0b912e25a93dcd6ae554c2` |
| `scripts/bootstrap_metrics.py` | `6d0b3b52b4597feec9431f794a403c34c50080db26982f570693c5c750132a1d` |
| `research/evaluation.py` (inside the binding) | `c04d3a585114fbe3b808fb6e9a3a33fd05dfd01721021878cc2fa9371a3db421` |

On 28 November 2026, `python -m research.campaign --manifest … --gates …`
re-bound the registry from current code, data and splits and reproduced
this manifest exactly. It ran no fits.

The two statistics scripts are outside the code binding. Their hashes above
pin the analysis implementation. Changing them after freeze requires a
logged reason (§11).

## 2. Masking until freeze

1. Until protocol-v1 is recorded, nobody inspects comparative test results
   from the controlled study. That covers method-versus-method summaries,
   rankings and plots of any test endpoint.
2. The s0/m0 reference cells and the G repeats already hold test predictions
   on real data. They have been used only for equality audits and masked
   digests. The registry already places these cells in A, B, G and P. The
   campaign may reuse the saved artifacts by exact identity or recompute them;
   G established exact repeatability on laptop A. Either way, their inclusion
   was fixed before any comparison and does not depend on their values.
3. The bootstrap timing pilot (24 TabNet parents) produced timings and masked
   digests only. Its comparative values are not inspected before freeze.
4. The Track L Adult timing pilots at seed 42 were used for timing and replay
   verification. Their values do not change any specification here.
5. Validation outputs may be inspected for engineering diagnostics only:
   failures, constant predictions and convergence.

## 3. Runs and deterministic arms

A **run** is one fitted system's saved predictions for one cell (dataset,
split seed, training seed, encoding, protected-attribute access, repeat)
at prediction seed p0 = 3000. Experiment P is the only experiment that
varies the prediction seed (3000–3029).

The registry deliberately refits deterministic recipes at every training
seed (`deterministic_lr_reuse: false`). A system whose saved test scores
and decisions are identical across the training seeds of a split has zero
training-seed variability. It is reported with its count of distinct outputs
and never described as 30 independent stochastic fits. Determinism is
established from the saved arrays, not assumed. Likely candidates are B/RW-LR
and EG-LR, and possibly XGBoost and LightGBM under their default
non-subsampling recipes. In Experiment A the fixed-test interval of a contrast
between two deterministic arms collapses to a point. Only the combined view
then carries uncertainty, and that uncertainty comes from the test sample.

## 4. Endpoints

All endpoints are computed from saved per-run predictions by
`research/evaluation.py`. Favorable label is y = 1, reference group is A = 1,
and every gap is group 0 minus group 1.

**Co-primary**
- **BA**: overall balanced accuracy (higher is better).
- **EO gap**: max(|TPR gap|, |FPR gap|) (lower is better).

**Secondary** (all reported; none used to select a method): accuracy,
precision, recall, F1, specificity, AUROC and average precision (continuous
scores only, with recorded score semantics), signed SPD, DI, signed EOD
(= TPR gap), AOD, the separate TPR and FPR gaps, and per-group selection
rate, TPR, FPR, precision and recall. Adverse-class precision and recall are
labelled supplementary diagnostics. For the six CEO parents, per-group Brier
scores of the input scores are reported on validation and test for every run
of A. Ten-bin reliability diagrams are drawn for s0/m0.

**Undefined values** stay undefined with their recorded reason. In the
bootstrap, any undefined sampled run invalidates that replicate. When every
replicate is valid, the headline `interval` is reported. Otherwise only the
`valid_only_interval` is shown, labelled, with its valid-replicate count. DI
uses no epsilon. Log-DI intervals require positive rates in every run, and
zero or infinite cases are counted through `di_rate_cases`.

## 5. Comparison family

Each contrast is left minus right, estimated separately per dataset. Both
co-primary endpoints are headline results. Every secondary endpoint is
reported in the supplement.

**Main family: 39 contrasts per dataset.** This matches the A comparisons
priced in the resource estimate (`scripts/campaign_statistics_cost.py`).

| ID | Contrast | Count | Pairing in A |
|---|---|---:|---|
| C1 | RW-M − B-M, M ∈ {LR, RF, XGBoost, LightGBM, TabNet} | 5 | matched (same cell) |
| C2 | ADB − NN (50 epochs, weight 0.1) | 1 | matched (same cell and seed assignment) |
| C3 | RRS-ADB − URS-ADB; RRS-ADB − ADB; URS-ADB − ADB | 3 | matched (common uniforms, r0 = 5000) |
| C4 | EG-M − B-M; EG-M − RW-M, M ∈ {LR, RF} | 4 | independent (different fitted systems) |
| C5 | CEO(P) − P; TO(P) − P, P ∈ {B-LR, RW-LR, B-RF, RW-RF, NN, ADB} | 12 | matched (child of actual parent) |
| C6 | CEO(P) − TO(P), same six parents | 6 | matched (shared parent) |
| C7 | Guard[τ] − CEO(ADB); Guard[τ] − RW-RF, τ ∈ {0, 25, 50, 100} | 8 | matched (same cell) |

Guard OFF reports the raw candidate CEO(ADB), including its failures, so it
is not a separate contrast. The RW-RF-fallback guard is the main guard.

**Sensitivity family (A and B only, as in the registry)**

| ID | Contrast | Count | Pairing |
|---|---|---:|---|
| S1 | Guard with RW-LR fallback [τ] − Guard with RW-RF fallback [τ], τ ∈ {0, 25, 50, 100} | 4 | matched |
| S2 | Legacy adaptive CEO policy − CEO(ADB) | 1 | matched |

A matched block is the parent's cell key. Integer seed labels never create a
pair on their own.

## 6. Procedures by experiment

All bootstraps use 10,000 replicates, bootstrap seed 4000, NumPy PCG64 and
pointwise 95% percentile intervals. Every result records its pairing,
resampling unit, conditioning and valid-replicate count.

**A (s0 × 30 training seeds).**
- Main and sensitivity contrasts in two views. `view="fixed_test"` gives
  training-run uncertainty on the fixed test set. `view="combined"` applies
  one common test multiplicity vector per replicate to every run.
- Main-family contrasts report all endpoints in both views. S1 and S2 report
  all endpoints in the fixed-test view and co-primary endpoints in the
  combined view.
- Each system's mean uses `pairing="single"`: fixed-test view for all
  endpoints and combined view for co-primary endpoints.
- Test resampling is stratified by A×y. Adult's identical-record blocks are
  resampled whole, and the reported conditioning reflects that.

**B (10 splits × m0).** Every main-family and sensitivity contrast uses
`bootstrap_split_differences`, and all ten paired split differences are
shown. Each system's mean uses `bootstrap_scalar_runs(pairing="single")`
over the ten split values. The interval is conditional on this dataset's
partition mechanism. The test sets are not independent cohorts.

**C (10 splits × 10 seeds; NN, ADB, B-RF, RW-RF, EG-LR, CEO/TO on the four
non-EG parents, and the RW-RF guards).** The following are reported for
co-primary endpoints of each system:
- split means;
- within-split seed SD;
- the full split × seed matrix.

The same quantities are reported for the paired differences C1-RF, C2, and
C5/C6 on the four non-EG parents. As a supplementary result, balanced two-way
method-of-moments (ANOVA) variance components are estimated with split and
seed as random intercepts. The residual is labelled "interaction plus
remaining implementation variation". Negative estimates are shown as
computed and also truncated at zero. If any of the 100 cells lacks a
valid value, that system and endpoint get descriptives only. No variance
from A or B is added.

**D (three alternative conditions × 10 splits × m0).**
1. Within each condition, every main-family contrast uses the B procedure.
2. The four edges of the 2×2 design use `bootstrap_split_differences` for each
   system on the same split, system and seed: access within one-hot, access
   within ordinal, encoding with A included, and encoding with A excluded.
   The B cell supplies one-hot with A included.
3. RQ5 is answered by difference-in-differences for co-primary endpoints.
   For each main-family contrast and each alternative condition, the
   per-split value is (contrast in the alternative condition) − (contrast
   in the primary condition), bootstrapped over split blocks.

**F (s0 × 10 seeds; ADB at weights {0.01, 0.1, 0.5, 1.0} × epochs {50, 150};
NN at 50 and 150 epochs).** For each of the eight ADB cells:
- ADB(e, w) − NN(e);
- CEO(ADB(e, w)) − ADB(e, w);
- TO(ADB(e, w)) − ADB(e, w);
- CEO − TO on ADB(e, w).

In addition, ADB(e, w) − ADB(50, 0.1) is computed for the seven non-primary
cells. All pairs are matched by training seed and use the fixed-test view
with all endpoints, 39 contrasts per dataset. Every cell is reported. No cell
replaces the primary recipe.

**P (14 frozen s0/m0 systems × 30 prediction seeds: EG-LR, EG-RF and the 12
core postprocessors).** `describe_runs` gives per-system mean, sample SD,
median, 2.5% and 97.5% empirical quantiles, and range. The §7 reliability
events get Wilson intervals with n = 30. These are prediction-only variation,
conditional on each fitted system, and are never pooled with training runs.

**G.** Repeatability diagnostic. It passed on laptop A on 20 November 2026
(732 stages; exact decisions; maximum deviation 8.604228440844963e-16).
It is reported as such and is not a training-seed sample.

**L (Track L).**
- For each ladder step, dataset and family (RF, XGBoost, LightGBM, TabNet):
  the five values, their mean and their range.
- Step-to-step differences for co-primary and thesis-reported endpoints are
  matched on legacy split index. They use `bootstrap_scalar_runs` and are
  labelled exploratory.
- From the joint 60/20/20 step onward, partitions change. Differences across
  that step are therefore paired by index, not by observation.
- Historical-rung values are shown beside the archived FYP aggregates and
  the original paper's values. A value counts as matched only when it agrees
  at the archived reporting precision. Otherwise the difference is shown.
- The required wording applies: "We did not reproduce the reported
  approximately 96% result under our specified protocol."
- D18 (Adult only): balanced − unbalanced per family. Five paired values,
  exploratory interval.

## 7. Reliability summaries

These are computed for every main-family contrast relative to its right-hand
system (the actual parent for C5). Matched contrasts compare within each
block. For C4, whose arms are independent in A, each EG run is compared with
the comparator's mean over its runs.

- **Joint improvement:** EO gap improved and BA loss ≤ 0.02. The 0.02 margin
  is a declared study margin, not a safety threshold.
- **Group recall deterioration:** either group's recall is more than 0.02
  below the comparator's.
- **Constant and near-constant predictions:** `diagnostics.constant_predictions`
  and `near_constant_predictions`.
- **Guards:** validation acceptance followed by test deterioration in either
  co-primary endpoint, plus acceptance and fallback frequencies per τ.
- **Failures:** raw failures, policy fallbacks and fallback failures.

Wilson 95% intervals apply to the seed trials in A, F and P, conditional on
their split and fitted systems. When both systems in a contrast are
deterministic across seeds (§3), the event is a single observation and no
Wilson interval is shown. The ten-split frequencies in B, C and D are
descriptive. On German,
the comparison group has 38 validation rows in every split. τ = 50 and
τ = 100 therefore always reject the candidate there. The legacy adaptive
CEO policy has a fixed support minimum of 50, so it always falls back on
German too. Both are reported as structural properties, not as findings
about ADB+CEO.

## 8. Failures and exclusions

- No run is removed because it looks unfavorable.
- Numerical failures, such as strict CEO mixing probability >1, count as
  failed attempts in every summary.
- A matched contrast uses blocks in which both arms produced predictions. An
  independent contrast uses each arm's completed runs. Each arm's attempted,
  completed and failed counts are reported with the number of runs used. Any
  contrast that loses a run to failure is labelled valid-only.
- A guard's fallback is part of the policy. The policy fails only when its
  fallback fails.
- Infrastructure failures are retried only under the executor's explicit
  retry identities, and earlier attempts are preserved.

## 9. COMPAS cohort (D21)

The primary COMPAS cohort stays the 7,214-row FYP file. The data review of
28 November 2026 found two source properties, both reported as limitations:

1. `age` (and `age_cat`) matches age around 1 April 2016, 1–4 years after
   screening. It is not strictly a screening-time value.
2. None of the 998 people screened after 1 April 2014 is a recorded
   non-recidivist. The file's 45.1% recidivism rate falls to 36.25% when
   restricted to screenings on or before 2014-04-01 (6,216 rows). This matches
   Barenstein's account of an asymmetric two-year cutoff
   ([arXiv:1906.04711](https://arxiv.org/abs/1906.04711)).

**Prespecified evaluation-only sensitivity.** COMPAS co-primary endpoints and
the main-family contrasts are recomputed on test rows with
`compas_screening_date` ≤ 2014-04-01. The cutoff is the last screening date
of any recorded non-recidivist in the file. Rows are joined by source ID.
The procedures are A's fixed-test view and B's split blocks.

- Fitted systems, postprocessors and guard decisions are not changed or refit.
- The restricted test set excludes only recorded recidivists, so its
  composition changes.
- The results form one supplementary table beside the full-cohort results.
  Primary conclusions remain those of the full cohort.
- If a co-primary point estimate changes sign between the two, the text says so.
- A retrained sensitivity cohort was considered and declined. It would need
  new split manifests and a new registry binding, and the paper does not
  study the COMPAS label itself.

## 10. Multiplicity and inference (D22)

No confirmatory significance tests are performed. All intervals are pointwise
95% intervals, labelled as such, with no simultaneous coverage across the
comparison family. Paired differences and intervals are the evidence. There
is no p-value leaderboard, no omnibus test and no Nadeau–Bengio correction.
An interval that includes zero does not establish equivalence or fairness.
Any test added after freeze is exploratory.

## 11. Machine assignment (D20) and change control

**All primary campaign and Track L nodes run on laptop A.** The bound
manifest's provenance contains laptop A's `machine_id`, and `verify_manifest`
rejects execution on any other host. So the rule is enforced mechanically,
not only by procedure. The post-campaign audit confirms that every stage
artifact carries the scientific identities of this manifest.

The shared 37-stage synthetic check found differences between laptops A and B
in six stages ([comparison](../artifacts/manual-checks/returns/2b371ed542744f399abfbd442ad534ce/comparison.json)):
- B-TabNet and RW-TabNet: up to 28 and 32 label differences out of 256, with
  a maximum score difference of 0.851;
- ADB at 150 epochs with weights 0.01, 0.5 and 1.0;
- NN at 150 epochs.

The 50-epoch neural stages agreed within tolerance, with differences up to
8.3e-7. The LR, RF, XGBoost, LightGBM and EG stages matched exactly. The paper
reports this as a scoped implementation-reproducibility finding, with the
cause unconfirmed. Any later laptop-B work is a separately bound environment
block, labelled exploratory and never pooled with the primary results.

After freeze, PLAN §13 applies:
- every change to code, configuration or this plan is logged with a reason
  and a new version;
- affected comparisons are identified and rerun in full;
- old artifacts are preserved.

Changes to the two statistics scripts are logged the same way. Affected
summaries are recomputed from saved predictions, without retraining.

## 12. Gates

| Gate | State on 28 November 2026 |
|---|---|
| Reference environment, full recipes, G, resource pilot, statistics fixtures, legacy accounting | passed (earlier ledgers) |
| Cross-machine | passed under the single-reference-machine disposition D20 |
| Analysis plan | passed with this v1.0 |
| Independent data review | **open**: a student independent of the dataset mappings must sign `artifacts/manual-checks/data-review-20261128-184144/review.md` |
| Protocol-v1 freeze | blocked until the data-review gate passes |

## 13. Decisions

| ID | Decision | Basis |
|---|---|---|
| D20 | Laptop A runs all primary campaign and Track L work. Laptop B results never enter primary analyses. | Six-stage cross-machine divergence. ADB/NN and the training-seed estimands are central. The manifest is bound to laptop A. Estimated serial cost: 140.73 hours with 50% contingency for the controlled stages and A bootstraps. Track L execution is not yet priced. |
| D21 | 7,214-row COMPAS cohort stays primary. Limitations are reported. An evaluation-only sensitivity on screenings ≤ 2014-04-01 is added. A retrained sensitivity cohort is declined. | §9 |
| D22 | No confirmatory tests; pointwise intervals only | PLAN §9; avoids an unplanned multiplicity burden |

## 14. Planned outputs

| Output | Answers |
|---|---|
| T1: datasets, cohorts and splits, including the data-review limitations | context |
| T2: Track L ladder and D18, with the "not reproduced" statement | RQ1 |
| T3: interface and lineage evidence (weight transmission, ADB weight invariance, C3) | RQ2 |
| F1: A distributions and intervals (both views); F2: B per-split differences, for the main family | RQ3, RQ4 |
| F3: C split × seed matrices and variance components; T4: P prediction-only spread | RQ3 |
| T5, F4: EG, CEO and TO trade-offs on identical parents (C4–C6) | RQ4 |
| T6, F5: D edges and difference-in-differences; guard τ sensitivity (C7, S1, S2) | RQ5 |
| T7: all eight F grid cells | RQ4 sensitivity |
| S-tables: all secondary endpoints, per-group rates, validity counts, failures, deterministic-arm flags, the COMPAS evaluation-only sensitivity, cross-machine evidence | completeness |

Each output is regenerated from raw artifacts by `research.reproduce`, which
is still to be implemented. `paper/claim_evidence.csv` links each manuscript
claim to its source.

## 15. Change log

| Date | Change |
|---|---|
| 2026-11-28 | v0.1 draft. |
| 2026-11-28 | v1.0. Comparison family aligned with the 39 priced A contrasts. Deterministic-arm, undefined-replicate and C variance-component rules added. D20–D22 decided under Adeel Haider's delegation. Approved for protocol-v1 by delegation. |
