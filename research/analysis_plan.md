# FairLens analysis plan — v1.1 (protocol-v1 candidate)

**Status.** On 28 November 2026 Claude recorded v1.0 and decisions D20–D22
under Adeel Haider's delegation. On 4 December 2026 Adeel requested the
pre-freeze corrections in v1.1. The November approval applies to the
archived v1.0 bytes. Neither revision carries a review by Abu Zar Farid or
Dr. Imran Khalil. Protocol-v1 takes effect when the independent student
review passes and the freeze is recorded (§12).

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
| `scripts/paired_statistics.py`, `scripts/bootstrap_metrics.py` | Exact SHA-256 digests in the versioned v1.1 analysis-plan report |
| `research/evaluation.py` (inside the binding) | `c04d3a585114fbe3b808fb6e9a3a33fd05dfd01721021878cc2fa9371a3db421` |

On 28 November 2026, `python -m research.campaign --manifest … --gates …`
re-bound the registry from current code, data and splits and reproduced
this manifest exactly. It ran no fits.

The two statistics scripts are outside the training-code binding. Run
`python -m scripts.verify_analysis_snapshot` to verify the approved analysis
files, then use `python -m scripts.controlled_campaign` for controlled
campaign checks and execution. For publication analysis first run
`python -m scripts.verify_analysis_snapshot --require-frozen`. The statistical
entry points verify the registered bytes when the freeze exists. Revisions
after freeze follow §11.

## 2. Masking until freeze

1. Until protocol-v1 is recorded, nobody inspects comparative test results
   from the controlled study. That covers method-versus-method summaries,
   rankings and plots of any test endpoint.
2. The s0/m0 reference cells and the G repeats already hold test predictions
   on real data. They have been used only for equality audits and masked
   digests. The registry already places these cells in A, B, G and P. The
   campaign may reuse the saved artifacts by exact identity or recompute them;
   G found exact decision agreement and score agreement within the registered
   tolerance on laptop A. Their inclusion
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

The registry fits each training-seed assignment (`deterministic_lr_reuse` is
false). Report the count of distinct saved scores and decisions and the
observed SD on each split. Identical outputs across the sampled seeds give
an observed SD of zero for defined metrics. To classify a system as
seed-insensitive, document from its pinned implementation why the entire
fit and prediction path is invariant to the seed varied in that experiment,
and check that its artifacts agree. A postprocessor can be insensitive to
training seeds in A and stochastic across prediction seeds in P.
For documented training-seed-insensitive arms, the A fixed-test estimate
is a single conditional value. Its combined interval reflects test-sample
uncertainty. A constant observed bootstrap distribution for a stochastic
arm is reported as such, with its finite seed count.

## 4. Endpoints

All endpoints are computed from saved per-run predictions by
`research/evaluation.py`. Favorable label is y = 1, reference group is A = 1,
and every signed group gap is group 0 minus group 1.

**Co-primary**
- **BA**: overall balanced accuracy (higher is better).
- **EO gap**: max(|TPR gap|, |FPR gap|) (lower is better).

**Predictive endpoints.** Report accuracy, balanced accuracy, precision,
recall, F1, specificity, AUROC and average precision both overall and for
each group. Overall balanced accuracy is co-primary. The other predictive
endpoints are secondary.
AUROC and average precision use continuous scores with recorded score semantics.
Also report signed SPD, DI, signed EOD (= TPR gap), AOD, separate TPR and FPR
gaps, and per-group selection rate, TPR, FPR, confusion counts and denominators.
Adverse-class precision and recall are supplementary risk-task diagnostics.
For the six CEO parents, report per-group Brier scores of the input scores on
validation and test for every run of A. Draw ten-bin reliability diagrams for s0/m0.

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
| C4 | EG-M − B-M; EG-M − RW-M, M ∈ {LR, RF} | 4 | RF matched by split and shared forest seed. LR uses the same cell blocks at fixed p0 and the full-path check in §3. |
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

Use a common cell key for deliberately matched training runs, and verify the
actual parent identity for children and policies. In C4 the EG-RF reduction
clones the same seeded RF recipe used by B-RF and RW-RF. Resample the two
arms together to preserve their shared RF randomization. In C4-LR carry the
same cell blocks through estimation and apply §3 to the full paths. With
fixed p0 and invariant outputs on verified seed-insensitive paths the
fixed-test difference is a single value. Matching on a seed requires this
documented shared design or lineage.

## 6. Procedures by experiment

All bootstraps use 10,000 replicates, bootstrap seed 4000, NumPy PCG64 and
pointwise 95% percentile intervals. Every result records its pairing,
resampling unit, conditioning and valid-replicate count.

For each applicable system, endpoint and condition in A/B/D/F/P/L, show the
metric-valid count, mean, sample SD (at least two observations), median,
2.5% and 97.5% empirical quantiles, and range. Report planned, attempted,
completed, failed and dependency-blocked counts (§8). For a mean interval,
use `bootstrap_scalar_runs(pairing="single")` with completed seeds or
splits and the undefined-replicate rule in §4, except where A specifies
its two views.
Identify valid-only summaries and their denominators. With zero evaluable
trials report the reason only, and with one report the observed value.
The C crossed design and G repeated executions have their own summaries below.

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
valid value, that system and endpoint get descriptives only. Report the
observed spread across the ten levels of each factor and label components
exploratory. C supplies no iid interval over the 100 crossed cells.
No variance from A or B is added.

**D (three alternative conditions × 10 splits × m0).**
1. Within each condition, every system mean and main-family contrast uses the B procedure.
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
cells. All system means and contrasts use the fixed-test view for all
endpoints. Pair the 39 contrasts per dataset by training seed. Every cell is reported. No cell
replaces the primary recipe.

**P (14 requested s0/m0 fits × 30 planned prediction seeds).** These are
EG-LR, EG-RF and the 12 core postprocessors. For each successful fit,
summarize metrics over prediction seeds at fixed split, training seed and
fitted state. For a mean interval, resample evaluable prediction seeds with the
single-system scalar bootstrap. Report metric-valid and blocked counts. For
joint improvement and group recall deterioration, compare each postprocessor
to its actual fixed parent, CEO to TO on their shared parent, and each EG
system to its corresponding fixed B and RW baselines. Compare the two
randomized children within prediction seed. Also report each system's
constant and near-constant decisions. P has no validation guard decisions.
Use the event-specific evaluable count (§7). A failed shared fit can leave
all 30 requests blocked, as for German CEO(B-RF) at the reference cell.
Record one failed fit, 30 blocked prediction requests, zero prediction trials
and no prediction interval. [German reference audit](../docs/phase2/README.md)

**G.** Repeatability diagnostic. It passed on laptop A on 20 November 2026
(732 stages; exact decisions; maximum deviation 8.604228440844963e-16).
It is reported as such and is not a training-seed sample.

**L (Track L).**
- For each ladder step, dataset and family (RF, XGBoost, LightGBM, TabNet):
  show the five assignments and the §6 descriptives. The mean interval
  uses legacy-index blocks and is labelled exploratory.
- Step-to-step differences for co-primary and thesis-reported endpoints are
  matched on legacy split index. They use `bootstrap_scalar_runs` and are
  labelled exploratory.
- From the joint 60/20/20 step onward, partitions change. Differences across
  that step are therefore paired by index, not by observation.
- Historical-rung values are shown beside the archived FYP aggregates and
  the original paper's values. A value counts as matched only when it agrees
  at the archived reporting precision. Otherwise the difference is shown.
- For the earlier paper's approximately 96% result, identify the comparable
  dataset, method, endpoint, aggregation and precision from the source.
  Report which comparable cells match at that precision and the observed
  differences for the others. Report partial agreement when only some match.
  If the comparison cannot be reconstructed, identify the missing detail.
  Attribute any statement about the archived FYP explicitly to that work.
- D18 (Adult only): balanced − unbalanced per family. Five paired values,
  exploratory interval.

## 7. Reliability summaries

In A and B compute the events below for every applicable main-family contrast
relative to its right-hand system (the actual parent for C5). Use evaluable
matched blocks, including the C4 RF seed blocks. Apply F and P to their own
specified contrast sets. Compute guard events only where policies are evaluated.

- **Joint improvement:** EO gap improved and BA loss ≤ 0.02. The 0.02 margin
  is a declared study margin, not a safety threshold.
- **Group recall deterioration:** either group's recall is more than 0.02
  below the comparator's.
- **Constant and near-constant predictions:** `diagnostics.constant_predictions`
  and `near_constant_predictions`.
- **Guards:** among accepted candidates with evaluable test outcomes on both
  candidate and fallback, count a deterioration if test BA is lower or EO gap
  higher than the declared fallback's. Report acceptance and fallback
  frequencies over all policy decisions per τ.
- **Failures:** raw failures, policy fallbacks and fallback failures.

For each event give the numerator, the number of independent evaluable seed
trials and exclusions with reasons. Wilson 95% intervals use that denominator:
training seeds conditional on the split and fixed p0 in A/F, or prediction
seeds conditional on the successful frozen fit(s) in P. At zero evaluable
trials omit the event rate and interval. At zero successes in positive trials
report the Wilson interval, including when a stochastic recipe happened to
give identical outputs throughout. Where the event is structurally invariant
to the varied seed (§3), report its single value without a Wilson interval.
The ten-split frequencies in B, C and D are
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
- A matched contrast uses blocks in which both arms produced predictions.
  Each arm's attempted,
  completed and failed counts are reported with the number of runs used. Any
  contrast that loses a run to failure is labelled valid-only.
- An active guard returns its selected candidate or fallback. If it selects
  a failed fallback, the policy fails. OFF returns the raw candidate's status.
- Infrastructure failures are retried only under the executor's explicit
  retry identities, and earlier attempts are preserved.
- Count distinct failed upstream fits once, and separately count each
  dependent prediction request they blocked. Report failures, blocked requests
  and completed-but-metric-undefined predictions separately. For each event
  include only completed predictions with all required metrics defined on
  both arms (one arm for a single-system event). Define a failure rate at the
  stage where a failure could independently occur, using attempted stages as
  its denominator. Dependency-blocked children carry their upstream failure ID.

## 9. COMPAS cohort (D21)

The primary COMPAS cohort stays the 7,214-row FYP file. Source checks on
28 November and 4 December 2026 identified the following limitations.

1. All 7,214 recorded ages equal completed years since birth on 19 April
   2016 (6,888 agree on 1 April). This agreement establishes a reference
   date consistent with the values. The source does not document the
   extraction date. Recorded ages exceed age at screening by 1–4 whole years.
   Recomputing the source's age categories at screening changes 1,097 rows.
2. Of the 7,214 records, 3,251 have `two_year_recid=1` (45.07%).
   All 998 screenings after 1 April 2014 have that label, compared with
   2,253 of the 6,216 on or before that date (36.25%). ProPublica's
   6,172-row analysis filter retains 868 later screenings, all labelled 1.
   Barenstein attributes this pattern to asymmetric follow-up selection and
   reports the same counts by screening period. [Barenstein (2019), Tables 4–6](https://arxiv.org/pdf/1906.04711)

**Prespecified evaluation-only sensitivity.** COMPAS co-primary endpoints and
the main-family contrasts are recomputed on test rows with
`compas_screening_date` ≤ 2014-04-01. The cutoff is the last screening date
of any recorded non-recidivist in the file. Rows are joined by source ID.
The procedures are A's fixed-test view and B's split blocks.

- Fitted systems, postprocessors and guard decisions are not changed or refit.
- Publish retained test counts by group and outcome for each split. Training
  and validation still use the historical cohort and both age columns still
  reflect the later date. Both evaluations describe retrospective benchmark
  performance. Prospective screening-time performance and effects of training
  on an earlier cohort are outside the scope of these estimates.
- The results form one supplementary table beside the full-cohort results.
  Primary conclusions remain those of the full cohort.
- Report a sign reversal in any co-primary contrast between the two cohorts.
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

**D20 assigns controlled execution and future Track L work to laptop A.**
The bound controlled manifest contains laptop A's `machine_id`. Verification
checks the current machine and environment against the saved provenance.
The controlled launcher covers 32,468 stages in A/B/C/D/F/G/P. The 580
historical ladder tasks and 20 D18 tasks have blocked registry entries
and no bound scientific identity. Track L and its D18
branch require their own executable integration and laptop-A provenance
checks. A passing controlled preflight cannot certify their execution.

The estimate of 140.73 serial wall hours includes a 50% scheduling allowance
for the controlled stages and 39 A contrasts per dataset. Full Track L/D18
execution, other analysis, tables, figures and release reproduction have
no complete cost estimate.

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

| Gate | State for the 4 December 2026 revision |
|---|---|
| Reference environment, full recipes, G, resource pilot, statistics fixtures, legacy accounting | passed (earlier ledgers) |
| Cross-machine | passed under the single-reference-machine disposition D20 |
| Analysis plan | v1.0 approval archived. The v1.1 report and current-file snapshot cover this revision. |
| Independent data review | **open**: a student independent of the dataset mappings must sign `artifacts/manual-checks/data-review-20261128-184144/review.md` |
| Protocol-v1 freeze | blocked until the data-review gate passes |

## 13. Decisions

| ID | Decision | Basis |
|---|---|---|
| D20 | Laptop A is assigned all controlled and future Track L work. | Six-stage cross-machine divergence. The controlled launcher verifies laptop-A provenance. Track L integration and machine enforcement remain outstanding. See §11 for the scope of the 140.73-hour estimate. |
| D21 | 7,214-row COMPAS cohort stays primary. Limitations are reported. An evaluation-only sensitivity on screenings ≤ 2014-04-01 is added. A retrained sensitivity cohort is declined. | §9 |
| D22 | No confirmatory tests; pointwise intervals only | PLAN §9; avoids an unplanned multiplicity burden |

## 14. Planned outputs

| Output | Answers |
|---|---|
| T1: datasets, cohorts and splits, including the data-review limitations | context |
| T2: Track L ladder and D18, with agreement, discrepancies and unavailable comparisons identified | RQ1 |
| T3: interface and lineage evidence (weight transmission, ADB weight invariance, C3) | RQ2 |
| F1: A distributions and intervals (both views); F2: B per-split differences, for the main family | RQ3, RQ4 |
| F3: C split × seed matrices and variance components; T4: P prediction-only spread | RQ3 |
| T5, F4: EG against its own base family and CEO/TO on identical parents (C4–C6) | RQ4 |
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
| 2026-12-04 | v1.1. Adeel requested these pre-freeze corrections. C4 RF pairing follows the shared forest seed. P uses actual evaluable trials. Seed insensitivity, subgroup reporting, conditional intervals and historical comparisons have explicit rules. D20 execution scope and D21 retrospective interpretation are clarified. These corrections used no comparative test results or new fits. [Archived v1.0](../docs/phase2/analysis-plan-v1.0-2026-11-28.md) |
