# FairLens journal paper: finalized research plan and tracker (v3.1)

Final author proposal reviewed on **2026-09-27**. On **2026-11-16**, Adeel confirmed that the supervisor approved all recommendations D8–D19. Phase 1 implementation has started; the protocol is not yet frozen. Authors: Adeel Haider and Abu Zar Farid. Supervisor: Dr. Imran Khalil.

This document records the approved design, not completed experiments. Approval is recorded from Adeel's confirmation, not from an independently inspected supervisor message. The incoming v3 and its Phase 0 documents are preserved in [the pre-review archive](docs/planning/v3-before-final-review-2026-09-27/PLAN.md); the earlier v2 is preserved in [the v2 archive](docs/planning/PLAN.v2.2026-09-25.md). The protocol is frozen only after implementation passes the stated correctness gates (Phase 2); a written plan cannot certify untested code or invent measured runtimes. The initial implementation record is [here](docs/phase0/implementation_start_2026-11-16.md).

Team/resources: two students, each with a 12-thread laptop; optional Kaggle access with the session/quota limits described by the team; no submission deadline. Purpose: a credible research publication and a stronger scholarship profile. Q1 is an aspiration, not a strict departmental or scholarship requirement stated by the team. Choose for contribution and journal fit; verify any relevant quartile in the month of submission (D15). Acceptance is not guaranteed.

## 1. Honest review and decisions

**Final verdict: the revised direction is sound, and the corrections in v3.1 make it a concrete proposal ready for supervisor review and the implementation gates.** No further expansion of datasets, algorithms or fairness objectives is needed. The new resampling condition requires a uniform-resampling control; class balancing is a bounded historical sensitivity check; neither establishes what caused another paper's results. After agreement, start Phase 1 rather than another design rewrite.

**Earlier v2 review.** Its most consequential problems were:

| v2 issue | Final correction |
|---|---|
| “Nobody has checked whether stages compose” | Remove. Cascaded Debiasing already studied combinations of fairness interventions. Our proposed distinction is exact implementation lineage, independently controlled randomness and validation-policy effects in this specific framework. Novelty must be established against that work. |
| Prediction seed tied to model seed | Fix prediction seed in training/split studies. Add a separate prediction-only experiment. |
| Corrected runner expected to reproduce buggy thesis numbers | Preserve a legacy execution path and compare implementations under matched legacy settings; then use an explicit correction ladder. Agreement is investigated, never forced. |
| Complete split/seed/interaction decomposition from one observation per cell | Report conditional variability and label the remaining interaction plus residual nondeterminism together. Do not claim separately identified residual and interaction variances. |
| All estimators × all fairness objectives × all postprocessors | Use the fixed core/supporting matrix below. EG uses LR/RF and equalized odds; boosted trees and TabNet remain supporting baseline/Reweighing coverage. |
| About 30 CPU hours and under 2 GB stated as usable budgets | Withdraw as unverified projections. Measure the actual one-hot matrix, internal EG fits, storage and bootstrap cost before scheduling the campaign. |
| Automatic Nadeau–Bengio/Brown–Forsythe tests and loosely specified bootstrap | Use the explicit conditional, paired resampling procedure below; effect sizes and intervals are primary. No default omnibus significance campaign. |
| Training a better ADB after inspecting main results | Freeze the main recipe and the entire sensitivity grid before unmasking comparative test results. Report every prespecified grid condition. |
| “git pull, then tag” to archive the FYP | Preserve the actual current working tree, untracked thesis files, caches and metadata before any synchronization. A tag alone does not preserve uncommitted files. |
| Q1/impact-factor claims from third-party trackers and an artificial February deadline | Remove. Choose by demonstrated fit and verify bibliometrics only if they matter to a target scholarship. Use relative milestones. |

**Approved scope** (D8–D19 approval reported by Adeel on 2026-11-16; implementation gates still apply)

- Four tabular datasets: Adult, COMPAS, German Credit and Taiwan Credit.
- Main question: what this multistage implementation actually does and how reliable its utility/fairness changes are.
- Dashboard: accompanying artifact, not a separately claimed research contribution.
- Images: excluded from this manuscript, including numerical exploratory claims. Preserve the notebook as FYP history; repairing it is outside this paper's critical path.
- SMOTE: excluded from this manuscript.
- Primary representation: one-hot nominal features, one copy of the binary protected attribute included in predictive X. This is a declared comparison condition, not a claim that inclusion is universally preferable or required by the original authors.
- Primary split: 60/20/20 train/validation/test; joint group × label stratification, subject to entity separation and documented feasibility checks.
- Complementary protected-excluded and ordinal-encoded conditions: mandatory paired ablations.
- Primary outcome orientation: y=1 means the stated favorable outcome for every dataset. Save original labels as well.
- Main in-processing comparator: Fairlearn EG with EqualizedOdds, using LR and RF. EqualizedOdds is a related comparison objective: in AIF360 0.6.1 the ADB adversary receives the true label alongside the prediction (`_adversary_model`: `tf.concat([s, s * true_labels, s * (1.0 - true_labels)])`), which motivates an equalized-odds comparison. This does not make the adversarial loss and EG's moment constraints identical or guarantee the same achieved fairness.
- Main postprocessors: CEO with the weighted cost constraint; ThresholdOptimizer with equalized odds.
- No new mitigation algorithm, new tabular dataset, full DP optimization study or EG on boosted trees/TabNet is required.

**Decision record**

Adeel reported approval of D8–D19 on 2026-11-16. Claude recorded the later D20–D22 decisions under Adeel's delegation on 2026-11-28. Adeel requested the pre-freeze analysis-plan v1.1 corrections on 2026-12-04. The contribution statement and message drafts in `docs/phase0/` preserve the earlier proposal wording. Approval of D16 is separate from sending the email.

| # | Decision | Recommendation | Status |
|---|---|---|---|
| D8 | Image experiment | Excluded from this manuscript; the final notebook's sample-alignment bug is confirmed (errata E13) | Approved (reported 2026-11-16) |
| D9 | TabNet | Supporting coverage: Baseline and Reweighing only; no EG, no postprocessor grid | Approved (reported 2026-11-16) |
| D10 | SMOTE | Excluded to keep the paper focused; earlier reports of harm under particular settings do not establish universal harm | Approved (reported 2026-11-16) |
| D11 | Primary representation | One-hot, one copy of A included; A-excluded and ordinal as paired ablations (Exp D) | Approved (reported 2026-11-16) |
| D12 | Split | 60/20/20, joint group × label stratification | Approved (reported 2026-11-16) |
| D13 | Base models and EG | LR and RF core; XGBoost, LightGBM and TabNet supporting; EG with EqualizedOdds on LR and RF only | Approved (reported 2026-11-16) |
| D14 | CEO cost constraint | `weighted` (AIF360 default; the original paper states none) | Approved (reported 2026-11-16) |
| D15 | Target journal | Assess Empirical Software Engineering for an implementation/audit contribution; TMLR and Machine Learning are scope-based alternatives. Fit takes priority; verify indexing, fees and any relevant quartile at submission | Approved (reported 2026-11-16) |
| D16 | Contact the original authors | Yes; draft in `docs/phase0/email_original_authors.md`; progress does not depend on a reply | Approved; not sent by this work |
| D17 | Resampling-composition diagnostic | Include weighted-resampled ADB (RRS-ADB) and uniform-resampled ADB (URS-ADB) in A/B/D, with G repeat checks. Fixed separate sampler seed; compare weighted vs uniform sampling. An operational alternative, not an exact repair or a causal estimate of ignored weights | Approved (reported 2026-11-16) |
| D18 | Class-balanced legacy side branch | Adult only: four original baseline families × five legacy seeds = 20 additional fits, training-only random oversampling. Motivated by the original paper's unspecified balancing step, not diagnosed from BA exceeding accuracy | Approved (reported 2026-11-16) |
| D19 | German age threshold | Track L uses the legacy mapping recovered from raw UCI ages; the controlled protocol uses AIF360's GermanDataset convention (age > 25 privileged) | Approved (reported 2026-11-16) |
| D20 | Machine assignment | Reference laptop A for controlled execution and future Track L work. The shared fixture differed on 6 of 37 stages. The controlled launcher verifies laptop-A provenance. Track L/D18 require separate executable integration and machine enforcement. | Decided 2026-11-28 by Claude under Adeel's delegation ([analysis plan §11](research/analysis_plan.md)) |
| D21 | COMPAS cohort | Historical 7,214-row primary cohort. Recorded ages match ages on 19 April 2016 for all rows, and all 998 later screenings after 1 April 2014 are recorded recidivists. Re-score existing test predictions on screenings on or before the cutoff. Both estimates describe retrospective benchmark performance. | Decided 2026-11-28 by Claude under Adeel's delegation ([analysis plan §9](research/analysis_plan.md)) |
| D22 | Confirmatory testing | None. Pointwise 95% intervals and paired differences only | Decided 2026-11-28 by Claude under Adeel's delegation ([analysis plan §10](research/analysis_plan.md)) |

## 2. Contribution and limits

Working title: **“Reproducibility and Reliability of a Multistage Fairness Pipeline: Implementation Semantics, Randomness and Validation Safeguards.”**

| RQ | Question | Evidence that answers it |
|---|---|---|
| RQ1 | Which reported results can be reconstructed, and which differ under the corrected protocol? | Original-protocol reconstruction, archived FYP reproduction and correction ladder |
| RQ2 | Which interventions actually transmit weights, models or scores to later stages? | Pinned source inspection, executable interface checks, parent/child provenance, standalone comparisons and the controlled resampling diagnostic (D17) |
| RQ3 | How do training seeds, partition choice and randomized decisions affect results? | Experiments A, B, C and P, with same-configuration repeatability checks |
| RQ4 | Are observations specific to ADB/CEO under these settings? | Matched neural control, EG-LR/RF and CEO/TO on identical parent models |
| RQ5 | Which conclusions depend on representation, protected-feature access or the guard? | Experiment D and explicit validation-policy evaluations |

The defensible contribution is an implementation-grounded replication plus a reusable audit procedure, supported by controlled experiments. **Do not claim first-ever pipeline composition research, universal instability, universal superiority, or a proven explanation for the original 96% result.**

The closest mandatory comparison is [Ghai, Mishra and Mueller, Cascaded Debiasing, CIKM 2022](https://arxiv.org/abs/2202.03734), which studies 60 intervention combinations across four datasets. [Hort et al.'s survey](https://arxiv.org/abs/2207.07068) supports the relevance of combined interventions, but its “70 of 341” figure includes combinations within a stage; it is not a count of 70 three-stage pipelines. [Ganesh et al. 2025](https://proceedings.mlr.press/v279/ganesh25a.html) and [FFB](https://proceedings.iclr.cc/paper_files/paper/2024/hash/ead13878cd158f013becb6a559a60364-Abstract-Conference.html) already cover broad fairness-benchmark sensitivity.

Phase 0 must produce a comparison table against these papers (drafted: `docs/phase0/related_work_matrix.md`). If the proposed work adds only another noisy benchmark table, stop expanding experiments and revise the contribution with the supervisor. A known API behavior alone is not a new scientific method.

The exact [AIF360 0.6.1 ADB source](https://raw.githubusercontent.com/Trusted-AI/AIF360/v0.6.1/aif360/algorithms/inprocessing/adversarial_debiasing.py) constructs its own classifier and has an unweighted classification loss. Assert weight insensitivity only with X, y, group metadata, order and random state held fixed. Reweighing can influence an algorithm through resampling or other transformations in different implementations. [Issue #281](https://github.com/Trusted-AI/AIF360/issues/281) concerns PrejudiceRemover; it is related precedent, not direct evidence about ADB.

## 3. Required correctness work before the campaign

The source locations below refer to the reviewed FYP checkout. Exact hashes and line locations enter the audit report before refactoring.

| ID | Finding/evidence | Acceptance condition |
|---|---|---|
| F01 | Full-data imputation before split, fairness_engine.py:78–81 | Imputer learns only from training; validation/test perturbations cannot change it |
| F02 | Full-data LabelEncoder fitting, lines 226–234; incorrect claim that AIF360 AdultDataset uses that encoding | Train-only encoders; nominal one-hot primary; unknown-category behavior tested. AIF360 StandardDataset uses one-hot encoding |
| F03 | Split/training seed coupled in engine and main.py:440–466 | Independently stored split, training, prediction and bootstrap seeds; saved split IDs |
| F04 | TabNet constant seed at line 491 | Declared model seed reaches every training path |
| F05 | Protected feature appended to X and appended again in AIF360 data | Final estimator feature names/arrays inspected: included condition exactly one A, excluded condition no A; protected metadata remains available |
| F06 | ADB does not continue the fitted base model and does not read instance weights in 0.6.1 | Dedicated ADB arm; weight-invariance test with positive control; no duplicate ADB fits under base-model headings; D17 checks verify sampled row/label/group alignment and fixed sampling provenance |
| F07 | Epochs chosen by a size rule; cached Adult training size 29,304 misses the >30,000 branch | Explicit epochs/batch size in every configuration; remove inaccurate 150-epoch historical claim |
| F08 | All four inspected cache configs use favorable_value=null; numeric 0/1 targets pass through, then AIF360 treats 1 as favorable | Validate source-to-local target mapping; explicitly map favorable outcomes. Recompute metrics from predictions, not transformations of averaged DI |
| F09 | CEO constraint selected using validation absolute SPD | Fixed weighted CEO in the controlled study; adaptive selection is a separately named legacy policy |
| F10 | Guard substitutes RW but stores it under a CEO stage name | Raw results immutable; policy result records chosen method, parent and trigger |
| F11 | Missing per-run predictions; aggregates round early, retain first-run confusion counts and omit invalid values | Full-precision per-run predictions/metrics; sample SD; valid/failed/undefined counts; no first-run subgroup data masquerading as averages |
| F12 | Partial dataset cache fingerprint and incomplete config key | Research cache keyed by full data/config/code/environment identity; no dashboard-cache reuse |
| F13 | Majority-accuracy and BA thresholds called “degeneracy” | Constant-prediction, low utility and guard-policy flags separated; never delete a run because it looks unfavorable |
| F14 | Dataset acquisition/preparation is not executable from a fresh clone | Public-source preparation scripts, checksums, schemas, exclusions, licenses and count reconciliation |
| F15 | Image notebook: Reweighing weights computed in shuffled order and applied in dataset order; re-extracted features paired with labels from another shuffle. Confirmed 2026-09-25 in `notebook/Image_Dataset.ipynb` (the final notebook, renamed), cell 28 (errata E13) | Excluded from current manuscript; retained as FYP history with the defect documented |

Review evidence: local cached configurations identify Adult income, COMPAS two_year_recid, German credit_risk and Taiwan default-payment targets. The code makes adverse-event coding materially consequential. Source mapping is a gate: original UCI German labels are 1=good, 2=bad, whereas the local CSV is 0/1. Never infer that translation solely from class counts. On 2026-11-16, full alignment of all 1,000 source rows verified local credit_risk = source_credit - 1 (0=good, 1=bad); see `docs/phase0/dataset_verification.md`. Under simultaneous outcome/prediction complementing, EOD changes to the negative old FPR gap; it is not merely the negative old EOD.

Repository state (checked 2026-09-27): local `main` was fast-forwarded to origin/main (`eacfb4c`) on 2026-09-25. That pull only deleted the six dataset CSVs; the four used here were copied first to `data/raw/` with SHA-256 checksums. Tag `v1.0-fyp` (local, not pushed) marks `3d36838`, the last commit with the FYP code and datasets. Git and the tag do **not** hold `backend/cache/` (gitignored; it contains the four `results.json` files behind every thesis number), the modified working copy of `notebook/Image_Dataset.ipynb`, the thesis .docx and PDF, or the downloaded plan HTML files; archiving them is a Phase 0 task. No push, tag, email, publication or training command is authorized merely by appearing in this plan.

## 4. Dataset and feature specification

| Dataset | Starting legacy count, to verify | Reference group | Favorable target |
|---|---:|---|---|
| Adult | 48,842 | White vs other recorded races | Income >50K |
| COMPAS | 7,214 | Caucasian vs other recorded races | No recorded two-year recidivism |
| German Credit | 1,000 | Controlled: age >25 vs age <=25; L preserves observed legacy age_binary | Good credit risk |
| Taiwan Credit | 30,000 | SEX=1 vs SEX=2 in source coding | No next-month default |

These are comparison/reference labels, not claims that social privilege is established by sample frequency. Keep the legacy binary race groupings for the core replication; document who is combined and limit interpretation accordingly.

Preparation rules:

1. Retrieve authoritative source data and preserve immutable source records with stable IDs/checksums. Reconcile local rows and fields; report retained counts rather than forcing the table's counts.
2. For German, the local CSV holds only `age_binary` (851 vs 149), so recovering the legacy threshold needs the raw UCI ages. Track L preserves the observed legacy `age_binary`; establish its meaning by matching raw records, not marginal counts. The controlled protocol follows D19 ([AIF360 0.6.1: age >25](https://raw.githubusercontent.com/Trusted-AI/AIF360/v0.6.1/aif360/datasets/german_dataset.py)). If the definitions differ, include the explicit German-only mapping step in Section 7. This is a protocol convention, not evidence that a different historical cutoff was a bug. Freeze it before results; never infer it from the median.
3. Enforce the cached feature lists in versioned YAML. COMPAS uses sex, age, age_cat, juvenile felony/misdemeanor/other counts, priors_count and c_charge_degree. Add binary A only in included conditions. Exclude IDs, names, assessment scores, follow-up/outcome fields and label duplicates. The two retained age fields reflect a later reference date, and charge timing is unverifiable on some records. D21 retains these historical inputs and limits interpretation accordingly.
4. Adult uses the documented legacy predictors plus A; treat fnlwgt as a predictor in this bounded replication, not silently as survey weights. Taiwan excludes ID; its education/marital codes get explicit categorical handling and documented handling of unusual codes.
5. In protected-excluded conditions remove every direct representation of the chosen A. Original race categories must not survive beside a removed race binary. German raw age does not remain as an exact source of an “excluded” age binary. Other demographic variables remain as declared predictors; this is not proxy removal.
6. Drop records with missing target/group labels only by a fixed, reported rule; never mode-impute unknown targets or group identity. Numeric feature imputation: training median. Categorical feature imputation: training most-frequent category. Compare ordinal vs one-hot using identical imputation.
7. One-hot nominal variables; retain documented ordinal/numeric meanings. Fit numeric scaling on train for LR/NN/ADB; use the same model-specific preprocessing across baseline/mitigated counterparts. Binary A stays binary.
8. Separate repeated entities and confirmed duplicate records across partitions; report handling and any departure from row stratification. Do not merge unrelated people merely because their feature vectors coincide.
9. Save train/validation/test row IDs and group-by-label counts. Each group's TPR/FPR-based metrics require both labels; an infeasible condition is reported, not fixed by seed shopping.

All ten split manifests use the same preparation rules and 60/20/20 allocation. The 60/10/30 target-only-stratified protocol is confined to the legacy study.

## 5. Fixed method matrix and training recipes

“Parent” means the exact fitted predictor supplying scores to a postprocessor.

| ID/family | Required models | Scope |
|---|---|---|
| B-M / RW-M | LR, RF | Core baseline and corresponding Reweighing |
| NN / ADB | Same AIF360 network, debias=False / True | Matched architecture and optimization control |
| RRS-ADB / URS-ADB (D17) | ADB on RW-weighted / uniformly resampled training rows | Matched resampling diagnostic in A/B/D/G; no postprocessor grid |
| EG-M | LR, RF; EqualizedOdds only | Core estimator-aware comparator; no claim about other base families |
| CEO(parent) | Each of B-LR, RW-LR, B-RF, RW-RF, NN, ADB | Weighted-cost CEO, fitted on outer validation |
| TO(parent) | The same six parents | Equalized-odds ThresholdOptimizer, fitted on outer validation |
| Supporting B-M / RW-M | XGBoost, LightGBM, TabNet | Original-family coverage; no EG or full postprocessor grid required |
| Guards | Explicit ADB+CEO candidate with RW-RF fallback | Separate systems; defined in Section 8 |

This is 12 ordinary parent fits plus two resampled ADB fits and two EG fits (16 total with D17) in a complete training cell, followed by 12 core postprocessor fits. The model families share dataset/split/feature conditions. Reuse actual parents; do not retrain a parent separately for each postprocessor.

**D17 sampling protocol:** fit preprocessing and Reweighing on the original training partition only. Freeze preprocessing, then draw exactly N_train rows with replacement once per split, retaining aligned X, y and A. RRS uses probabilities w_i / sum(w); URS uses 1/N_train. Both use the same vector of random uniforms (inverse-CDF draws over a stable row-ID order), sampler seed r0=5000, sample size, training seed, epoch count and optimizer settings. Reuse the sampled IDs across training seeds and the four representation conditions; validation/test remain unchanged. Pass unit instance weights to ADB so the intervention is explicitly sampling. Save the probabilities, source IDs, draw order, multiplicities, group/label counts and unique-row count.

RRS vs URS isolates the weighting rule within this fixed resampling procedure; compare both with original-row ADB for context. The draw is held fixed, so A/B/D do not estimate resampling-seed variability. Sampling changes the inputs to both the classifier and adversary and changes duplicate exposure; it is not equivalent to modifying only a weighted classifier loss. [An, Ying and Zhu (ICLR 2021)](https://arxiv.org/abs/2009.13447) motivates studying optimization differences, not equivalence or guaranteed improvement for ADB. No additional sampler-seed campaign or D17 postprocessing grid is required.

Main fixed-recipe experiment:

- LR: L2 logistic regression, C=1, lbfgs, max_iter=2000. No automatic class balancing.
- RF: 100 trees, default unconstrained depth, explicit thread limit and seed; write all resolved parameters into the manifest.
- XGBoost/LightGBM: 100 estimators, explicit binary objectives and seed; remaining resolved defaults frozen to the validated package versions. This is supporting fixed-recipe coverage, not a best-tuned leaderboard.
- TabNet: n_d=n_a=16, n_steps=3, Adam learning rate 0.02, 50 epochs, batch size 1024, virtual batch size 128. No test/outer-validation early stopping. Make the effective training and sampling behavior explicit. RW-TabNet uses sampler weights and is labelled accordingly.
- NN/ADB: 200 hidden units, 50 epochs, batch size 256, learning-rate schedule from the pinned AIF360 0.6.1 implementation, ADB adversary weight 0.1. Same preprocessing and training-seed assignment for the neural control. Record losses/convergence diagnostics.
- EG: EqualizedOdds(difference_bound=0.01), eps=0.01, max_iter=50, LR/RF weighted estimators above. Save optimization gap, support weights, iterations and internal fit count. The bound is the library constraint, not a promised 0.01 pairwise test EO gap. Fix each oracle estimator's seed and record cloning/weight routing.
- CEO: cost_constraint=weighted, decision threshold=0.5. Preserve mixing rates and invalid/failure diagnostics; do not silently clamp/repair an algorithm and call it the same method.
- TO: constraints=equalized_odds, objective=accuracy_score, prefit=True, predict_method=predict_proba, grid_size=1000. Use an adapter for ADB scores. Do not refit the parent when fitting thresholds.
- Baseline decision rule: favorable-class score >=0.5; record any library-specific boundary behavior in the legacy path. No test-selected thresholds.

CEO targets a generalized error-cost constraint and depends on calibration assumptions; EG/TO hard-label EO objectives are not identical. Interpret their achieved trade-offs, not their names, as evidence. EG refits the supplied estimator family; it does not continue a previously fitted baseline.

The recipes are intentionally fixed so main variability has a clear interpretation. Do not conclude that any method is inherently inferior under every tuning budget. The predefined ADB sensitivity study below tests two prominent alternative explanations. Additional tuning is a separate future extension.

## 6. Experiment registry

Seed values are arbitrary reproducibility identifiers, never selected for favorable results:

- Split seeds s0..s9 = 2000..2009.
- Training seeds m0..m29 = 1000..1029.
- Fixed prediction seed p0 = 3000.
- Prediction-only seeds = 3000..3029.
- Bootstrap seed = 4000; D17 sampler seed r0 = 5000; D18 oversampling seed = 6000; legacy seeds = 42..46.
- Any additional RNG (sampler/framework/internal procedure) is derived deterministically from its declared seed namespace and recorded. CPU/GPU/environment identity is a block, not another unrecorded random factor.

| Experiment | Exact design | Coverage | Purpose |
|---|---|---|---|
| A | s0 × 30 training seeds, p0 fixed; D17 draw fixed | All core, supporting and D17 methods | Training variability conditional on one partition |
| B | 10 splits × m0, p0 fixed; D17 r0 fixed | All core, supporting and D17 methods | Partition variability for the fixed recipe |
| C | 10 splits × first 10 training seeds, p0 fixed | NN, ADB, B-RF, RW-RF, EG-LR; CEO/TO on those four non-EG parents | Split-dependent training variability and interaction evidence |
| D | Other three cells of {A in/out} × {one-hot/ordinal}, on B's 10 splits at m0,p0 | Same coverage as A/B | Paired representation/access ablations |
| P | Frozen s0,m0 fitted systems × 30 prediction seeds | EG-LR/RF and all 12 core postprocessors | Randomized decision variability; no retraining |
| F | s0, first 10 training seeds; adversary weight {0.01,0.1,0.5,1.0} × epochs {50,150}; p0 fixed | ADB and CEO/TO on its outputs; NN at 50/150 epochs as control | Prespecified optimization sensitivity |
| G | s0,m0,p0 repeated three times | Every required method on all four datasets | Same-configuration repeatability |
| L | Legacy settings and seeds 42..46; D18 adds the Adult-only class-balanced baseline side branch | Original four base families and their recorded stage outputs | Historical reconstruction and correction ladder |

A/B share one cell: 39 unique requests per method/condition. C adds 81 cells for its selected methods: 100 grid cells plus 20 remaining A seeds =120 total, not 139. D adds 30 cells per dataset/method. Reuse F/G overlaps when the entire config and repeat identity permit it.

For scale, A/B/D plus C imply **6,036 nominal parent/EG fit requests with both D17 arms**: 4 × [(39+30) × 16 + 81 × 5]. Without D17 the corresponding count is 5,484; the two arms add 552 across four datasets before deterministic reuse, F/G/L and EG's internal estimator fits. This is a scheduling count, not a runtime measurement. Deterministic LR outputs can be reused for identical fixed-split configurations, but must not be portrayed as 30 independent stochastic fits.

A/B/C/D/P/F/G and the main L ladder cover all four datasets; only L's D18 side branch is Adult-only. Main training-randomness conclusions concern one-hot, A-in conditions; D alone does not establish the full seed distribution for A-out or ordinal conditions. Thirty training seeds support empirical distribution estimates, not guaranteed precision, statistical power or detection of rare failures. State these limits without changing run counts after seeing results.

**F is a sensitivity study, not a search that rewrites the primary method.** Freeze all its settings before comparative test inspection; run and report the whole grid. Do not select a winning grid configuration as a new primary method. Any later optimization study is a separately declared extension.

**G acceptance:** repeat decisions and method-selection metadata must agree on the reference environment, with score deviations reported against an initial absolute tolerance of 1e-6. If they do not, investigate deterministic settings before A/B. Never discard differing repeats. If residual nondeterminism cannot be removed, report A/B as training-run variability and C's residual as interaction plus implementation variation; do not claim pure seed effects. Record any tolerance revision before unmasking results.

## 7. Legacy reconstruction and claims audit

Use two deliberately distinct tracks:

1. **Historical reconstruction:** archive actual source, local changes, cached configurations/results, dataset hashes, environment metadata and available model artifacts. Execute the legacy source in an isolated environment if possible. Compare the new runner's explicit legacy-compatibility mode on identical inputs; record differences. Missing historical versions or outputs mean exact reconstruction may be unavailable.
2. **Controlled study:** apply all correctness fixes and the new declared protocol. It has no obligation to reproduce old numbers.

For the five legacy seeds, build a labelled cumulative correction ladder on the original four datasets/families: legacy behavior; explicit outcome semantics; training-only transformations; single protected-feature copy and truthful method/fallback labels; separated RNG; German-only protected-group definition change if D19 differs from legacy; new split/stratification; one-hot representation. At the German-only step keep the current partition IDs and original rows fixed and rerun affected methods. Only the subsequent split step changes partition IDs/stratification. Preserve raw unguarded outputs at every applicable step. D18 is a side branch at the legacy step, not a correction rung: Adult only, RF/XGBoost/LightGBM/TabNet × legacy seeds 42..46 (20 additional baseline fits). After the legacy preprocessing and split, retain every original training row and randomly sample additional minority-class rows with replacement until both labels have the majority-class count. Use sampler seed 6000, a stable source-row order and a recorded final shuffle; save multiplicities. Do not balance validation/test, add mitigation branches or alter the matched legacy configuration. Compare against the corresponding unbalanced baseline on the same partition/model seed. This historical branch retains explicitly labelled legacy preprocessing defects; it is not controlled-study evidence.

The original paper mentions class balancing without specifying how. D18 tests one plausible implementation; BA > accuracy alone does not identify balancing, and matching a metric pattern cannot establish what the original authors did.

The ladder is an ordered sensitivity analysis. Changing one item at a time in that order does not identify unique, order-independent causal contributions. Keep sample-ID alignment; state when partition changes prevent an observation-paired comparison. Never infer a corrected mean DI from an old mean DI.

The original cited work is [Loganathan et al., TENSYMP 2025](https://doi.org/10.1109/TENSYMP63728.2025.11145004). Status: the IEEE PDF has been read and the specified / reconstructed / unavailable table drafted in `docs/phase0/protocol_reconstruction.md` (open: check IEEE Xplore for supplementary material; find a citable reference accuracy for Adult). A draft email to the authors is in `docs/phase0/email_original_authors.md`; do not make progress depend on a reply.

For the reported approximately 96% result, identify the original dataset, method, endpoint, aggregation and reporting precision. Compare each corresponding value at the source precision. Report matches and numerical discrepancies, and identify partial agreement or a missing specification when applicable. Attribute any conclusion about the earlier FYP to its archived results. Draw the current study's conclusion after the comparison. A discrepancy cannot establish its cause or demonstrate leakage in the original work.

## 8. Guard and adaptive-policy experiment

Do not introduce an unvalidated new “no-harm” algorithm. Evaluate explicit policies derived from the existing implementation.

Main policy family: **Guard[tau; ADB+CEO-weighted; fallback=RW-RF]**. All inputs are validation outputs:

- If candidate generation fails, mark the raw method failed and record policy fallback separately.
- Otherwise accept the candidate only if minimum group count >=tau, validation accuracy >=validation majority-class accuracy, balanced accuracy >=0.55, and prediction-positive rate lies in [0.02,0.98].
- Use tau in {0,25,50,100}. Tau=0 disables only the support gate.
- **OFF** disables the entire guard and reports the raw candidate, including failures. OFF is not equivalent to tau=0.
- A fallback failure makes the policy fail when the policy selects that fallback. An accepted candidate supplies its own result.
- Save candidate/fallback IDs, every trigger, validation scores and final test decisions.
- Report an additional RW-LR fallback as a fixed sensitivity policy for A/B; original family-specific fallbacks remain in L.

The legacy adaptive CEO policy additionally fits fnr/fpr/weighted candidates on validation, filters by the original quality checks and selects smallest validation absolute SPD; fix tie order fnr, fpr, weighted. Run this on A/B ADB outputs and name it separately. It requires candidate postprocessor fits and stored validation/test scores, though no new base-model fits.

Judge policy acceptance, fallback frequency and held-out outcomes on test. Because validation is used to fit postprocessors and choose among their outputs, validation improvements are optimistic; this is an evaluated policy, not an independent validation certificate. No test labels participate in fitting, selection or fallback.

Report threshold sensitivity for every dataset. German's actual group counts come from manifests; do not assert a threshold “always fires” without checking all ten splits. Meeting a group-count threshold does not ensure adequate positive and negative support.

## 9. Metrics, estimands and statistical procedure

**Co-primary endpoints:** Balanced Accuracy (higher better) and max absolute TPR/FPR group gap (lower better). This matches the main EO comparison more closely than selecting SPD/DI alone. Report all professor-requested metrics regardless of outcome.

Per run, globally and by group: Accuracy, Balanced Accuracy, precision, recall, F1, specificity, AUROC and **average precision** (our declared AUPRC convention). Also save signed SPD, directional DI, signed AOD/EOD, separate signed TPR/FPR gaps, selection rates, confusion counts and denominator counts. Between-group fairness gaps are aggregate comparisons; per-group rates supply their components. Define A=1 as the table's reference group and all signed gaps as A=0 minus A=1: SPD is the selection-rate difference, DI is selection_rate_0 / selection_rate_1, EOD is the TPR difference, and AOD is half the sum of TPR and FPR differences. The co-primary EO gap is max(abs(TPR gap), abs(FPR gap)). Primary positive class is favorable y=1; supply adverse-class recall/precision as clearly labelled supplementary diagnostics for risk tasks.

Save continuous parent scores, postprocessed scores/decision probabilities and sampled decisions separately. AUROC/AP use continuous scores. EG and TO positive-decision probabilities are not assumed to be calibrated probabilities of the outcome. Implement a version-pinned, verified probability adapter; never silently replace scores by sampled hard labels. If a metric is not meaningfully defined, emit an explicit reason and valid-count field. CEO evaluation also includes group reliability diagrams and Brier scores for its input scores, with calibration assumptions discussed.

Use full precision in artifacts. Undefined values remain undefined. A single-class group cannot have valid AUROC/TPR/FPR for all definitions; DI with zero selection rates must not be repaired with an undisclosed epsilon. Log-DI intervals are secondary and valid only when the required rates are positive; zero/infinite cases are reported, not filtered to create a clean interval.

For each system and condition in A/B/D/F/P/L report metric-valid mean, sample SD, median, 2.5% and 97.5% empirical quantiles and range. Give planned, attempted, completed, failed, dependency-blocked and metric-valid counts separately. Report a pointwise mean interval with the experiment's resampling unit below. At zero evaluable trials show the reason, and at one show the observed value. Report intervals based on partial data as valid-only. C uses its crossed-factor summaries. G reports repeatability and retained failures. Empirical quantiles describe observed run variability.

**Prespecified paired comparisons**

- RW-M vs B-M for each base family.
- ADB vs NN.
- RRS-ADB vs URS-ADB, with each vs original-row ADB as secondary context, paired on split/training seed and common sampling uniforms.
- EG-LR/RF vs its corresponding B-M and RW-M. In A, C4-RF is paired by split and training seed because the EG reduction clones the same seeded forest recipe used by B/RW-RF. Resample those blocks jointly. C4-LR uses the same cells at fixed prediction seed and applies the seed-insensitivity rule to each full fit/prediction path.
- CEO(parent) and TO(parent) vs their actual parent; CEO(parent) vs TO(parent).
- Guard vs raw ADB+CEO and vs its RW-RF fallback.
- The four D conditions compared on the same split, method and seed.

**Bootstrap, 10,000 final replicates**

Use percentile intervals (2.5th and 97.5th percentiles) for the stated mean or mean paired difference. Report the resampling unit, conditioning, valid replicate count and interval method alongside each result; CIs are pointwise, not simultaneous across all comparisons.

A has two separate reported uncertainty views:
1. Training-seed-only interval on the fixed test set. Preserve parent/child pairs and deliberately matched same-family runs. For independently trained different families, resample runs independently; matching integer seed labels alone is not a natural pair.
2. Combined run-and-test-sample interval. Resample test observation IDs once per bootstrap replicate and apply those IDs to every sampled method/run. Resample independent training runs independently; resample lineage/matched blocks jointly. Recompute metrics per run, then average and take differences. Do not draw unrelated test rows for the two methods or flatten person × run records into independent observations.

With independent rows, test resampling is stratified by A×y and conditional on the observed stratum proportions. If repeated entities require clusters, resample whole entities; use joint stratification only if each entity belongs to one A×y cell. Otherwise keep the cluster intact, omit incompatible row-level stratification and explicitly report the changed conditioning and variable group/label counts. Track undefined replicates and show them rather than silently accepting unstable ratios. Train/test resampling does not refit models and is not a CI for an entirely new population-training pipeline.

B (and the split-based comparisons in D): compute paired per-split method differences; bootstrap the ten split blocks for a conditional interval over this finite dataset's partition mechanism. Show all ten values. Overlapping test sets do not turn this into ten independent cohorts. No automatic Nadeau–Bengio correction is applied to arbitrary nonlinear fairness metrics or substituted for a justified estimand.

C: show split means, within-split seed distributions and the split-by-seed matrix. For supplemental crossed-effects estimates, fit split and seed random intercepts and call the residual **interaction plus remaining implementation variation**. With one realization per cell there is no separately identified interaction/residual decomposition. Uncertainty and small numbers of factor levels must be stated. Do not add A variance to B variance and call the sum total variance.

F uses fixed-test training-seed blocks within each prespecified grid condition. L reports its five paired legacy-index values and exploratory mean and difference intervals. G reports same-configuration repeatability.

P quantifies prediction-only variation conditional on a successful fixed fit. Resample prediction seeds for its mean intervals. Count each failed prerequisite fit once, list blocked prediction requests separately and exclude them from event denominators. German CEO(B-RF) s0/m0 has one failed fit and all 30 requests blocked. Its prediction-trial count is zero and its prediction metrics and intervals are unavailable.

For each applicable contrast report joint EO improvement and BA loss ≤0.02, group recall deterioration, and constant predictions. For guards compare accepted candidates with their declared fallback on test and report acceptance, deterioration and fallback frequencies. Show numerators, event-specific evaluable denominators and exclusions. Use Wilson intervals for independent seed trials in A/F/P, including zero successes in positive trials. Zero evaluable trials have no interval. Classify a system as seed-insensitive only with a documented invariant fit/prediction path and agreeing artifacts for the varied seed. Identical outputs alone establish zero observed SD and do not suppress a stochastic event interval. Report split frequencies descriptively. [Analysis plan §§3–8](research/analysis_plan.md)

D22 specifies paired differences and pointwise 95% intervals with no confirmatory significance testing. Report each interval's unit and conditioning. Any later test is exploratory. A CI including zero does not establish equivalence or fairness.

## 10. Artifacts, environment and compute

Required artifacts: D17/D18 sampled row IDs, probabilities/multiplicities and sampler seeds; dataset YAML and source hashes; exact resolved model/experiment YAML; split manifests; code/environment hashes; predictions and metrics per run; parent/child IDs; optimizer/constraint diagnostics; policy decisions; warnings/failures; elapsed time and peak memory; a run-status registry.

Proposed paths:
- research/configs/datasets/ and research/configs/experiments/
- research/data/, methods/, evaluation/ and tests/
- artifacts/<run_id>/config.json, provenance.json, predictions.parquet, metrics.json, diagnostics.json, logs.txt
- paper/tables/, paper/figures/ and paper/claim_evidence.csv
- research/analysis_plan.md and research/run_manifest.csv

Stable IDs and minimal required metadata belong in released predictions; do not publish names/identifiers copied from raw COMPAS. Respect data redistribution conditions. Store reusable parent scores once and reference them from postprocessor artifacts.

Validated reference (18 November 2026): CPython 3.11.0 / Windows AMD64 CPU, numpy 1.26.4, pandas 3.0.1, TensorFlow 2.15.1, AIF360 0.6.1 and Fairlearn 0.14.0, with all 74 exact transitive packages and wheel hashes in `research/environments/windows-cp311.lock.txt`. The earlier pandas 2.2.3 proposal was a candidate; validation retained the installed adapter platform's 3.0.1 pin. A fresh isolated installation passed import/file-integrity checks, 144 tests and 37 full-recipe fixture stages. See `docs/phase1/environment_executor_2026-11-17.md`. This does not establish Linux/Colab/GPU or cross-machine compatibility.

Use one validated CPU reference environment on laptop A for the primary experiments. Start one process with 6 threads and measure memory and wall time before changing concurrency. Fix framework/BLAS/estimator thread settings to avoid nested oversubscription.

G passed on laptop A. The shared synthetic check differed across laptops on 6 of 37 stages. Under D20, all controlled stages use laptop A's bound machine identity. Any laptop-B experiment gets a separate exploratory environment block. D20 also assigns future Track L/D18 execution to A, but those entries are blocked in the controlled executor. Historical pilots establish only their recorded tasks.

Kaggle and other environments can support separately labelled exploratory work or independent reproduction. Save durable outputs after every controlled run and resume only from artifacts with matching complete fingerprints. If an interrupted fit cannot restore optimizer/RNG state reliably, restart that fit.

**Withdraw the 30-hour/2-GB budget.** Phase 2 measures:
- one complete s0,m0 cell for each dataset;
- additional representative ADB/EG/TabNet cells to assess timing spread;
- actual EG internal fit counts;
- peak RAM and serialized artifact sizes;
- final-analysis bootstrap time on representative saved outputs.

The 140.73 serial wall-hour estimate covers the controlled stages and 39 A bootstrap contrasts per dataset, including 50% contingency. Full Track L/D18 execution, the other analyses, figures, tables and release reproduction are unpriced. Report their costs separately when measured. If the workload is large, extend the schedule without cutting seeds after inspecting results.

Reviewer commands to implement:
- python -m research.reproduce --from-results artifacts/release
- python -m research.campaign --bind (implemented; no training)
- python -m scripts.verify_analysis_snapshot (pre-freeze file verification)
- python -m scripts.controlled_campaign (verified controlled-campaign entry point; see its CLI for explicit node selection)
- python -m scripts.verify_analysis_snapshot --require-frozen (publication analysis precheck)
- python -m research.run --config research/configs/experiments/smoke.yaml

The first command remains to be implemented. It will regenerate paper tables and figures from raw results. Controlled execution requires the independent review and a bound freeze. Track L/D18 require a separate execution path. Retraining uses documented dataset access and the pinned environment. A second student must reproduce a dataset and all figures/tables in a fresh environment.

## 11. Milestones, owners and acceptance gates

Week numbers are relative estimates, not deadlines. Allow roughly **14–18 weeks**, adjusting after measured runtime. Writing methods/related work proceeds alongside implementation; abstract/conclusions come last.

| Phase | Owner | Required work | Exit gate |
|---|---|---|---|
| 0: scope/provenance, weeks 1–2 | Both; Z leads literature | Drafts done (checklist below). Remaining: archive of files git does not hold, dataset specifications, sending the author email and cover message | Supervisor accepts the bounded question and contribution and settles D8 to D19; unavailable original details explicitly listed |
| 1: runner/correctness, weeks 2–5 | A implementation; Z tests/data | Resolve F01–F14; implement fixed adapters; raw artifact schema; fail-explicit runner; candidate environment validation | German and Adult smoke runs pass correctness/lineage checks; environment lock exported |
| 2: audit/pilot/freeze, weeks 5–6 | Both | L reconstruction as available; G repeatability; runtime/storage pilot; all manifests; statistics fixture checks; analysis-plan registration/tag | protocol-v1 frozen, run count known, test comparisons masked and runtime measured |
| 3: full campaign, weeks 7–10 or longer if needed | Both; all execution on reference laptop A (D20) | A/B/C/D/P/F and complete L; resumable execution; cross-machine checks; failures recorded | Every manifest row accounted for; only infrastructure-failed jobs retried under declared rules |
| 4: analysis/claim challenge, weeks 10–12 | Z analysis; A generation | Reproducible statistics/plots; claim–evidence table; sensitivity/failure audit; peer challenge | Every claim supported within scope; supervisor reviews experimental completeness; external reviewer's sign-off requested |
| 5: release/manuscript, weeks 12–18 | Both + supervisor | Fresh reproduction; final manuscript; venue fit/policy check; immutable artifact release and submission package | Checklist in Section 13 passes; authors/supervisor approve submission |

The external reviewer named his sign-off on the experiments as the condition for moving to writing, so the Phase 4 results go to him through the supervisor and his sign-off is the target gate. If no reply arrives within three weeks, the supervisor decides; an unavailable reply is not an indefinite stop. Messages and public uploads are separate actions for the team to carry out deliberately.

**Phase 0 checklist** (updated 2026-11-16; deliverables in `docs/phase0/`, index in `docs/phase0/README.md`)

- [x] Tag the FYP code: `v1.0-fyp` on `3d36838` (local, not pushed)
- [x] Back up the four datasets with SHA-256 checksums (`data/raw/`) before the 2026-09-25 pull removed them
- [x] Archive what git and the tag do not hold: cached results, notebook working copy and thesis documents, plus datasets, code and plans. Verified 65 files in `D:/FairLearn-archives/fairlens-pre-research-2026-11-16.zip`; SHA-256 manifest stored alongside it (2026-11-16).
- [x] Original paper read; protocol reconstruction drafted (`protocol_reconstruction.md`). Open: supplementary material; citable Adult reference accuracy
- [x] Closest-work matrix including Cascaded Debiasing (`related_work_matrix.md`); team PDF folder reviewed (`paper_folder_review.md`). Open: search for work newer than Ghai et al. 2022
- [x] Errata list (`errata.md`, 13 items)
- [x] Image notebook checked: alignment bug confirmed (errata E13)
- [x] Contribution statement drafted (`contribution_statement.md`), aligned with v3.1 on 2026-09-27
- [x] Dataset specifications in `research/configs/datasets/`, exact four-source reconstruction and German label/age alignment verified by executable checks (2026-11-16). See `docs/phase0/dataset_verification.md`; independent student review remains a freeze gate.
- [ ] Email to the original authors sent (draft ready; D16)
- [ ] Cover message and plan sent to the supervisor and reviewer (`cover_message.md`)
- [x] Supervisor settles D8 to D19 (all recommendations approved, as reported by Adeel on 2026-11-16)

After the gate: A scaffolds the research runner; Z writes hand-calculated metric and sample-alignment fixtures. Phase 1 must not start with 30 dashboard reruns.

## 12. Publication and reporting policy

Working first venue to assess: **Empirical Software Engineering**, whose [official scope](https://link.springer.com/journal/10664/aims-and-scope) includes replicated studies and empirical research infrastructure. It is suitable only if the manuscript makes a substantive software-engineering contribution through executable composition checks and evidence about pipeline construction/validation. Calling a model comparison an “API hazard” is not sufficient.

Scope-based alternatives: [TMLR](https://jmlr.org/tmlr/) for technically sound ML research, and [Machine Learning](https://link.springer.com/journal/10994/aims-and-scope) for methodology. TOSEM is a possible later stretch assessment, not a reason to add experiments now. The shortlist is not a verified current-Q1 list.

At Phase 4, the supervisor and authors choose the actual target after checking three close recent articles, scope, article type, current indexing, fees and prior-publication policies. The team has no strict quartile requirement. If Q1 status matters for the selected scholarship or venue decision, check the chosen journal's JCR/SJR category, quartile and year in the month of submission; the ranking systems are not interchangeable. Do not impose an HEC rule the user has not stated or reject a scientifically suitable journal solely because of an unverified tracker entry.

Write the contribution around the results obtained. No acceptance, scholarship outcome or “Q1-ready” claim is guaranteed by completing this checklist. A permitted preprint, clear authorship contribution and reproducible artifact can make the work assessable before a journal decision; publishing them requires the authors' normal approval.

## 13. Definition of done and change control

Experimental completion requires:
- [ ] F01–F14 resolved with evidence, or explicit scientifically justified exclusions recorded before freeze.
- [ ] Dataset/label/group meanings and split manifests independently checked.
- [ ] A/B required 30/10 coverage complete on all four datasets; C/D/P/F/G/L accounted for.
- [ ] All requested metrics and subgroup denominators available, with score semantics and undefined cases recorded.
- [ ] Paired comparisons preserve actual lineage and shared observations.
- [ ] Raw algorithms, adaptive selection and fallback policies have distinct identities.
- [ ] Every attempted run retained as success/failure; no favorable-seed selection.
- [ ] A source-to-claim table supports every manuscript result; negative/mixed evidence remains visible.
- [ ] Fresh-environment reproduction regenerates all figures/tables and at least one dataset's training.
- [ ] Closest prior work, original-study uncertainties and historical benchmark reuse are disclosed.
- [ ] Supervisor reviews experimental completeness before final submission.

After protocol-v1, bug fixes require a logged reason, a new protocol/code version, identification of every affected cell and rerunning the entire affected comparison. Preserve old artifacts. A new hypothesis or test after results are visible is labelled exploratory. Do not silently adjust thresholds, drop a dataset, increase only promising seeds or substitute a fallback.

Completion is defined by coverage, validity and reproducibility, not by reaching 96% accuracy, DI=1, a significant p-value or a desired ranking.

## 14. Key primary references and review log

- [Original study, Loganathan et al., TENSYMP 2025](https://doi.org/10.1109/TENSYMP63728.2025.11145004): obtain exact protocol before reconstruction.
- [Cascaded Debiasing, CIKM 2022](https://arxiv.org/abs/2202.03734): direct prior work on combined interventions.
- [Hort et al., comprehensive survey](https://arxiv.org/abs/2207.07068): scope and prevalence of combined mitigation approaches.
- [Friedler et al., FAT* 2019](https://doi.org/10.1145/3287560.3287589): earlier comparative sensitivity evidence.
- [Qian et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/fdda6e957f1e5ee2f3b311fe4f145ae1-Abstract.html): same-seed software variability.
- [Ganesh et al., FAccT 2023](https://doi.org/10.1145/3593013.3594116): ML randomness and group fairness.
- [Ganesh et al., 2025](https://proceedings.mlr.press/v279/ganesh25a.html): method rankings and evaluation choices.
- [Cerrato et al., 2025](https://proceedings.mlr.press/v294/cerrato25a.html): randomized fairness interventions.
- [FFB, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/ead13878cd158f013becb6a559a60364-Abstract-Conference.html): standardized fairness benchmarking.
- [AIF360 0.6.1 ADB](https://raw.githubusercontent.com/Trusted-AI/AIF360/v0.6.1/aif360/algorithms/inprocessing/adversarial_debiasing.py), [StandardDataset](https://raw.githubusercontent.com/Trusted-AI/AIF360/v0.6.1/aif360/datasets/standard_dataset.py), [CEO](https://github.com/Trusted-AI/AIF360/blob/v0.6.1/aif360/algorithms/postprocessing/calibrated_eq_odds_postprocessing.py): version-specific semantics.
- [Pleiss et al., On Fairness and Calibration](https://proceedings.neurips.cc/paper/2017/hash/b8b9c74ac526fffbeb2d39ab038d1cd7-Abstract.html): CEO assumptions and constraints.
- [EG API](https://fairlearn.org/main/api_reference/generated/fairlearn.reductions.ExponentiatedGradient.html), [ThresholdOptimizer API](https://fairlearn.org/main/api_reference/generated/fairlearn.postprocessing.ThresholdOptimizer.html): verify the installed implementation before freezing adapters.
- [An, Ying and Zhu, ICLR 2021](https://arxiv.org/abs/2009.13447): resampling and reweighting can have different stochastic optimization behavior; not an ADB equivalence result.
- [AIF360 0.6.1 GermanDataset](https://raw.githubusercontent.com/Trusted-AI/AIF360/v0.6.1/aif360/datasets/german_dataset.py): exact age >25 reference convention.
- [Bouthillier et al., MLSys 2021](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf): benchmark variation and inference.

| Date | Update |
|---|---|
| 2026-09-25 | Reviewer feedback received. Plan v1 (`D:\PLAN.md`, outside the repository) and a single-run timing pilot. |
| 2026-09-25 | Plan v2: code audit (12 problems), extended design, journal shortlist. Archived verbatim in `docs/planning/PLAN.v2.2026-09-25.md`; its pilot and timing claims remain unverified. |
| 2026-09-25 | Phase 0 started: FYP tagged `v1.0-fyp` (local), repository fast-forwarded to origin/main, datasets backed up with checksums; drafts in `docs/phase0/` (protocol reconstruction, author email, related-work matrix, contribution statement, errata). |
| 2026-09-25 | Team PDF folder reviewed (Blow et al. 2024 raised a weight-routing question, not a verified second failure; prior SMOTE findings noted; D17 proposed); final image notebook identified and its alignment bug confirmed; cover message drafted. The v2 archive dates this work 2026-09-26; the correct date is 2026-09-25. |
| 2026-09-27 | v3 rewrite: corrected novelty claims, separated prediction RNG (Exp P), fixed core/supporting matrix and recipes, legacy track and correction ladder, explicit bootstrap procedure; withdrew unmeasured compute and bibliometric assertions. |
| 2026-09-27 | v3 patched: repository state updated; Phase 0 checklist and progress log restored with links to `docs/phase0/`; decisions D8 to D19 listed as pending the supervisor (D17 to D19 added); EG-EqualizedOdds justified by ADB's label-conditioned adversary; reviewer sign-off restored as the target gate with a three-week fallback; archive task added; German threshold aligned with AIF360 pending D19; F15 marked confirmed. Phase 0 documents aligned with v3. |
| 2026-09-27 | v3.1 final author proposal: D17 fixed as weighted vs uniform resampling with independent sampler seed; 6,036 A/B/C/D fit requests; D18 bounded to 20 Adult legacy fits; D19 explicit mapping sensitivity; unsupported cross-paper causal claims removed; companion documents aligned. Incoming v3 and Phase 0 files archived. No research experiments run or messages sent. |
| 2026-11-16 | Adeel confirmed approval of all D8–D19 recommendations. Verified external legacy archive (65 files), four dataset specifications with exact public-source reconstruction, training-only preprocessing, saved split manifests and metric fixtures implemented. See `research/README.md` for checks and remaining gates; no model-comparison results or messages generated. |
| 2026-11-17 | Implemented core/supporting model adapters, matched D17 sampling, validation-only CEO/TO and immutable stage artifacts. 76 tests passed. German/Adult shortened training smoke accounted for 44 stages: 40 successes and four invalid CEO fits retained as failures. Raw-prediction metrics/lineage verified; resume left all 380 stage files unchanged. See `docs/phase1/README.md`. No campaign conclusions; protocol remains unfrozen. |
| 2026-11-17 | Guard policies, explicitly separated legacy adaptive CEO behavior and the planning registry implemented; 117 tests passed. Offline German/Adult derivation: 26 stages, 24 successes, two OFF failures preserving raw failures, no base-model refits. All 20 policy decisions reproduced; 380 source files and 227 derived files unchanged through resume. Registry confirms 6,036 A–D nominal parent fits; legacy tasks and campaign execution remain blocked. See `docs/phase1/policies_registry_2026-11-17.md`. |
| 2026-11-17 | Continuation in progress: 74-package reference closure exported; isolated environment/wheel validation underway; bound campaign executor, frozen prediction replay and explicit infrastructure retry identities implemented. Eighteen new executor tests passed in the existing environment. See `docs/phase1/environment_executor_2026-11-17.md` for live evidence and remaining gates. No full campaign launched. |
| 2026-11-18 | Fresh Windows CPU reference validated from 74 hash-verified official wheels; 33,980 installed files verified. Final suite: 144 tests passed. Full-recipe fixture: 37/37 successful stages, including sensitivities, weighted paths, parent reuse and 30-seed frozen replay. Bound 33,068 registry nodes (600 historical tasks blocked); gated executor and explicit retry identities implemented. All 609 original artifact/notebook files unchanged. Protocol unfrozen; no full campaign. See `docs/phase1/environment_executor_2026-11-17.md`. |
| 2026-11-19 | Measured pilot/auditors implemented. Under the archived source, all three German repeats matched across 61 G groups / 183 G stages with zero score deviation. COMPAS exposed an EG-RF probability-contract failure; one separate diagnostic established a 20-step float64 weight-sum residual. Explicit EG-only solver-feasibility handling now preserves labels/in-range scores and retains raw values. Corrected-source suite: 196 tests passed. Old binding fails closed; new manifest `0b2a403dd197c243` created. Corrected-source full-recipe validation is in progress before a focused COMPAS regression. Prior reports/artifacts remain preserved history; global G/pilot/freeze gates remain incomplete. See `docs/phase2/eg_probability_2026-11-19.md`. |
| 2026-11-20 | Corrected-source recipe validation completed: 37/37 successful stages, all 30 replay seeds. A separate gate ledger now references this evidence. The focused COMPAS EG-RF regression passed 31 stages (one parent and 30 frozen predictions), with an exact raw validation PMF match to the original diagnostic and bitwise raw-array retention. Its runner passed 11 additional nontraining tests. Original artifacts/notebook and archived source remain preserved. No training worker remains active; full campaign and remaining current-source gates are still open. See `docs/phase2/eg_probability_regression_2026-11-20.json`. |
| 2026-11-20 | Corrected-source COMPAS reference and both independent G repeats completed. All 194 selected stages succeeded, including two exact EG-RF artifact reuses. All 61 COMPAS groups passed across three repeats with exact decisions and a maximum score-or-auxiliary deviation of 8.604228440844963e-16. The global G audit covers 183/732 stages. Three workers measured and audited, 50 targeted tests passed. See [COMPAS pilot and repeatability evidence](docs/phase2/README.md). |
| 2026-11-20 | All 194 corrected-source Taiwan stages succeeded in three fresh workers. The 61 G configurations passed across all repeat pairs with exact decisions and a maximum score-or-auxiliary difference of 2.220446049250313e-16. Taiwan and COMPAS together cover 366/732 G stages. All 1,911 prior COMPAS files matched the preservation baseline. [Taiwan pilot and cumulative audits](docs/phase2/README.md) |
| 2026-11-20 | All 194 corrected-source Adult stages succeeded across three workers. The 61 G configurations passed across all repeat pairs with exact decisions and a maximum score-or-auxiliary difference of 5.551115123125783e-17. Adult, Taiwan and COMPAS cover 549/732 G stages. All 3,590 prior evidence files matched the preservation baseline. [Adult pilot and cumulative audits](docs/phase2/README.md) |
| 2026-11-20 | Experiment G passed on the reference machine across all 732 stages and 244 configurations. German reproduced one strict CEO numerical failure and one dependent prediction failure per repeat. Six stage failures are retained. The maximum absolute score-or-auxiliary deviation across datasets was 8.604228440844963e-16. Twelve completed workers supplied the four reference cells and G repeats. One interrupted German controller left zero stage artifacts and no resource measurement. [Four-dataset audit and German evidence](docs/phase2/README.md) |
| 2026-11-21 | All 40 representative ADB, EG and TabNet fits succeeded at seeds 1001 and 1002 across all four datasets. Eight workers ran sequentially. The cumulative audit reproduced all 776 earlier stage records. [Timing results](docs/phase2/README.md#representative-training-seed-timings) |
| 2026-11-21 | The paired statistical procedures passed 32 fixtures. The two 10,000-replicate bootstrap views ran on 24 saved TabNet parents across four datasets, with 112.302 seconds total for the eight calls. All eight masked statistical digests reproduced. [Bootstrap timing and evidence](docs/phase2/README.md#paired-bootstrap-and-representative-analysis-cost) |
| 2026-11-21 | Audited 580 distinct legacy ladder tasks and 20 Adult D18 baselines, totaling 1,760 predictor requests. Reconstructed validation support makes 180 CEO candidate requests eligible on the historical rung. Corrected-rung calibration remains conditional. All 30 focused tests passed. The audit ran zero fits. [Legacy workload and evidence](docs/phase2/README.md#legacy-workload-accounting) |
| 2026-11-21 | Estimated 140.73 serial wall hours including 50% contingency for 32,468 controlled stages and 39 A bootstrap comparisons per dataset, or 108.40 hours with fuller batches across training contexts. Projected 6.10 GB of logical controlled artifacts. Legacy execution and remaining analysis costs are open. [Resource estimate](docs/phase2/README.md#campaign-resource-estimate) |
| 2026-11-23 | Implemented historical and D18 compatibility paths and measured the matched Adult RF pair at seed 42. All four predictor fits and eight stages succeeded. Historical pipeline 40.115 s and 806,865 payload bytes, D18 baseline 2.012 s and 2,670,804 bytes. A fresh process verified the outputs. All 58 focused tests passed. The seed mapping and raw CEO identities resolve all 580 ladder tasks' validation support, including 480 raw-only requests below the guard threshold. [Pilot and partition evidence](docs/phase2/README.md#historical-adult-and-d18-timing-pilot) |
| 2026-11-23 | Implemented the favorable-label rung. All 20 archived dataset/split pairs matched the original rows, features and protected groups, and all 80 family pairs retained their seed assignments. Source verification established favorable totals of 11,687 Adult, 3,963 COMPAS, 700 German and 23,364 Taiwan rows. A genuine end-to-end synthetic RF/RW/ADB/CEO and guard check passed. Real-data verification at this checkpoint covered preparation. [Evidence and replay command](docs/phase2/README.md#favorable-outcomes-on-the-historical-partitions) |
| 2026-11-23 | Implemented training-only median/mode imputation and ordinal encoding on the historical partitions with favorable labels. Checked 20 real dataset/split pairs and 80 family assignments. All 40 held-out perturbations preserved the training state and unedited partitions. Four Adult splits had changed inputs. A full synthetic RF/RW/ADB/CEO and guard check passed. [Evidence and replay command](docs/phase2/README.md#training-only-preprocessing-on-the-historical-partitions) |
| 2026-11-23 | Verified the single protected predictor on all 60 ADB input partitions across 20 dataset/split pairs. All 80 family assignments retained their seed settings. A synthetic run traced the actual RF, reweighted RF, ADB and raw CEO predictions through validation-only guard selection. Real-data verification covered inputs only. [Evidence and replay command](docs/phase2/README.md#one-protected-predictor-and-verified-prediction-sources) |
| 2026-11-23 | Implemented separated RNG on the historical partitions. The 80 family assignments use training seeds 1000–1004 and CEO prediction seed 3000 across splits 42–46. A synthetic run observed the seeds at the RF, ADB and CEO calls and independently replayed all six raw CEO prediction arrays. The research-data checks cover inputs and assignments. [Evidence and replay command](docs/phase2/README.md#separated-training-and-ceo-prediction-seeds) |
| 2026-11-23 | Applied the German Credit age >25 reference definition on the five historical splits. The same 41 people changed group in each split, bringing the reference total to 810. All 20 German family assignments retained their seeds. The other 60 assignments reuse their preceding tasks. Real-data checks covered preparation, and a synthetic RF pipeline exercised all seven stages. [Evidence and replay command](docs/phase2/README.md#german-credit-reference-group) |
| 2026-11-23 | Applied the reviewed joint 60/20/20 split manifests for seeds 2000–2004 on all four datasets. Checked the order, entity separation, group-by-outcome counts and refitted ordinal preprocessing on 60 partitions. The 80 family assignments retain training seeds 1000–1004 and CEO prediction seed 3000. [Evidence and replay command](docs/phase2/README.md#joint-602020-splits) |
| 2026-11-23 | Completed the final one-hot correction on the 20 reviewed dataset/split pairs. Verified training-only vocabularies, all 60 partition matrices, the single protected ADB predictor and the same 80 family seed assignments. One Adult test row exercised the unseen-category rule on two splits. Research-data checks covered preparation. [Evidence and replay command](docs/phase2/README.md#final-one-hot-representation) |
| 2026-11-26 | Completed the final one-hot Adult RF timing cell at legacy seed 42. Three predictors fitted and all seven stages passed. The adapter took 27.22 s and the measured workload took 350.86 s. The worker peaked at 785,752,064 resident bytes. Six retained files occupy 917,782 bytes. A fresh process replayed the result without refitting. [Measurement and replay](docs/phase2/README.md#corrected-adult-rf-timing) |
| 2026-11-27 | Completed the corrected Adult TabNet task on the same one-hot rows and seeds as RF. Three predictors fitted and all seven stages succeeded. The adapter took 194.30 s and the measured workload took 532.76 s. The largest sampled working-set sum for the worker and its descendants was 995.44 MiB. Six files occupy 1,008,416 bytes. Fresh-process replay verified the saved outputs. [Measurement and replay](docs/phase2/README.md#corrected-adult-tabnet-timing) |
| 2026-11-27 | Completed corrected Adult XGBoost and LightGBM on the same one-hot rows and seeds as RF and TabNet. Both had three predictor fits and seven successful stages. Adapter times were 60.77 s for XGBoost and 44.20 s for LightGBM. Fresh processes verified both outputs. [Four-family timing, memory, storage and replay](docs/phase2/README.md#corrected-adult-timing-across-four-families) |
| 2026-11-28 | Two-laptop fixture: 31 of 37 stages agreed. B/RW-TabNet and the 150-epoch ADB/NN cells differed, so the cross-machine gate stays open. The data-review worksheet was run and pre-filled with independent source recomputation. All counts, mappings and 40 splits matched. Two COMPAS source properties were found: `age` is measured about April 2016 rather than at screening, and everyone screened after about April 2014 is a recorded recidivist (Barenstein 2019). The analysis plan was drafted (`research/analysis_plan.md` v0.1), proposing D20 machine assignment, D21 COMPAS cohort handling and D22 no confirmatory tests. The student's signature, the D20–D22 decisions, plan approval and the freeze remain open. [Worksheet](artifacts/manual-checks/data-review-20261128-184144/review.md) |
| 2026-11-28 | Adeel delegated the remaining decisions. D20: single reference machine. D21: COMPAS cohort kept, with an evaluation-only sensitivity. D22: no confirmatory tests. Analysis plan v1.0 approved by delegation. Cross-machine and analysis-plan gate reports written, with a new ledger, `docs/phase2/campaign-gates-after-analysis-plan.json`. The launcher re-verified the binding with zero fits. The independent data review is the only evidence gate still open, and it blocks the freeze. The optional German Credit timing cell was skipped. [Analysis plan](research/analysis_plan.md) |
| 2026-12-04 | Pre-freeze analysis plan v1.1 corrects RF pairing, prediction-trial denominators, seed-insensitivity criteria, subgroup reporting, replication wording, COMPAS interpretation and the scope of controlled execution. The prior approval remains available with the [archived v1.0 bytes](docs/phase2/analysis-plan-v1.0-2026-11-28.md). |
| Next checkpoint | An eligible student completes the independent review. The recorder verifies the revised snapshot and signed worksheet before recording a passing gate and freeze. The verified controlled campaign can then run on laptop A. Track L/D18 still require separate integration and costing. |

## Appendix A. Public edition

Reviewer correspondence has been withheld from this public copy. See [the publication record](docs/PUBLICATION.md) for the scope of verification and the original registration hashes.
