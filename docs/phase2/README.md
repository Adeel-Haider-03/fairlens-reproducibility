# Phase 2 pilot and repeatability — 18–27 November 2026

The controlled campaign finished on 6 December 2026. The [completion record](campaign_completion_2026-12-06.json) gives the verified counts for all four datasets. The [registered analysis plan v1.1](analysis_plan_2026-12-04.json) binds the governing plan, statistical code, correction to the COMPAS feature description and admission tools. The checkpoints below describe the measurements available on their respective dates.

## Corrected Adult timing across four families

XGBoost and LightGBM each completed seven stages in a separate CPU worker
at legacy seed 42. The baseline and reweighted estimators and the separate
ADB classifier each fitted once. Both reweighted estimators received the
training weights through `sample_weight`. Three raw calibrated equalized
odds candidates and the validation-only guard also completed.
[XGBoost measurement](legacy_onehot_adult_xgboost_timing_2026-11-27.json) · [LightGBM measurement](legacy_onehot_adult_lightgbm_timing_2026-11-27.json)

| Family | Adapter time | Full workload | Worker peak | Largest sampled tree working set | Retained bytes |
|---|---:|---:|---:|---:|---:|
| RF | 27.22 s | 350.86 s | 749.35 MiB | Unavailable | 917,782 |
| TabNet | 194.30 s | 532.76 s | 730.64 MiB | 995.44 MiB | 1,008,416 |
| XGBoost | 60.77 s | 552.13 s | 686.42 MiB | 789.95 MiB | 1,014,361 |
| LightGBM | 44.20 s | 532.62 s | 694.77 MiB | 1,003.43 MiB | 1,160,644 |

The adapter includes training, prediction, calibration and guard selection.
The full workload also includes the reference checks, input preparation,
payload writes and in-worker audit. Each family has one observation.
For XGBoost the baseline and reweighted stages took 0.52 s and 0.37 s,
and ADB took 56.30 s. For LightGBM the corresponding stages took 0.78 s,
0.24 s and 39.96 s. These stage timers include prediction.
[RF measurement](legacy_onehot_adult_rf_timing_2026-11-26.json) · [TabNet measurement](legacy_onehot_adult_tabnet_timing_2026-11-27.json)

The worker peak is its native lifetime peak through the final snapshot. The
tree measurement sums the worker and descendant working sets observed in
one poll during the adapter call. Shared pages can count more than once and
peaks between polls can be missed. The first RF pilot sampled only the worker
and directly launched ADB child. Each row's retained bytes cover six files,
including predictions, private metrics, diagnostics, log, request and
measurement. [Timing runner](../../scripts/run_boosted_pilot.py)

All four families used the same verified 101-column preparation with 29,305
training, 9,768 validation and 9,769 test rows. Each used split seed 2000,
predictor training seed 1000 and CEO prediction seed 3000. Across the four
saved prediction archives, all 16 input array hashes matched. They cover
ordered row IDs, groups and three label vectors on each partition, plus the
training weights. Fresh processes verified both new runs, replaying
the raw CEO predictions and guard and recomputing the private metrics without
refitting. All 41 focused tests passed. The 24 files from earlier Adult pilots
matched their pre-run hashes. [Replay checks](../../scripts/verify_boosted_pilot.py)

Verify the two saved runs from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.run_boosted_pilot --family XGBoost --verify
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.run_boosted_pilot --family LightGBM --verify
```

## Corrected Adult TabNet timing

The corrected TabNet task at legacy seed 42 completed all seven stages on
the same Adult one-hot inputs as RF. Split seed 2000 supplied 29,305
training, 9,768 validation and 9,769 test rows with 101 predictors. Baseline
TabNet, reweighted TabNet and the separate ADB classifier each fitted once
with seed 1000. Reweighted TabNet used the training weights for sampling.
The three raw calibrated equalized odds candidates used prediction seed 3000,
and the guard selected its source on validation. PyTorch reported six
intra-op and six inter-op CPU threads. [Masked timing report](legacy_onehot_adult_tabnet_timing_2026-11-27.json)

| Measured interval | Corrected RF | Corrected TabNet |
|---|---:|---:|
| Baseline fit and prediction | 1.20 s | 82.65 s |
| Reweighted fit and prediction | 0.87 s | 82.17 s |
| ADB fit and prediction | 22.58 s | 26.81 s |
| Entire adapter call | 27.22 s | **194.30 s** |
| Full measured workload | 350.86 s | **532.76 s** |

The two TabNet family stages together took 164.82 seconds. Their timers
exclude construction of the reweighing weights, which took another 0.90 s.
The full workload also covers live reference checks, input preparation,
payload writes and the in-worker audit. Each column records one run on the
reference machine. [Paired RF measurement](legacy_onehot_adult_rf_timing_2026-11-26.json)

The worker's native lifetime peak working set was **766,132,224 bytes**
(730.64 MiB). During the adapter call, 384 process-tree polls recorded a
maximum sum of **1,043,795,968 bytes** (995.44 MiB). At that poll the worker
accounted for 544,632,832 bytes, the ADB launcher for 4,456,448 bytes and
its descendant for 494,706,688 bytes. The largest polling gap was 0.724 s.
Working sets are read successively within each poll and can count shared
pages more than once. Peaks between polls can be missed. The RF run recorded
only the worker and the directly launched ADB child. [Process-tree sampler](../../scripts/pilot_tree_memory.py)

The four payload files occupy 981,837 logical bytes. The request and timing
report bring the six-file total to **1,008,416 bytes**. A fresh process
reconstructed the inputs, checked the artifact hashes and storage, replayed
the CEO candidates and guard, and recomputed the private metrics from saved
predictions without fitting a predictor. All 30 focused tests passed. All
18 files from the earlier corrected RF and historical/D18 pilots matched
their pre-run hashes. [Replay checks](../../scripts/verify_tabnet_pilot.py)

Verify the saved run from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.run_tabnet_pilot --verify
```

## Corrected Adult RF timing

The final one-hot Track L task at legacy seed 42 completed on the Adult data
with six CPU threads. Split seed 2000 supplied 29,305 training, 9,768
validation and 9,769 test rows, each with 101 predictors. The baseline RF,
reweighted RF and archived adversarial debiasing (ADB) classifier each fitted
once with seed 1000. All three raw calibrated equalized odds candidates used
prediction seed 3000. The validation-only guard completed, bringing the total
to seven successful stages. [Masked timing report](legacy_onehot_adult_rf_timing_2026-11-26.json)

| Adult RF task at legacy seed 42 | Adapter wall time | Logical bytes in four payload files |
|---|---:|---:|
| Historical | 40.115 s | 806,865 |
| Final one-hot | 27.222 s | 895,929 |

Each row is one observation. The tasks use different partitions,
preprocessing and seed assignments, so the difference cannot isolate the cost
of encoding. The corrected ADB stage took 22.578 seconds of the 27.222-second
adapter call. [Historical timing report](legacy_adult_rf_timing_2026-11-23.json)

The corrected workload took **350.86 seconds** including live reference
checks, input reconstruction, the adapter, payload writes and the in-worker
audit. The worker's native peak working set was **785,752,064 bytes**
(749.35 MiB). The directly launched ADB child PID reported a peak of
5,083,136 bytes through its last live sample. Descendant memory was outside
the probe's scope, so neither the ADB tree peak nor the simultaneous total
can be derived from these observations. The complete attempt occupies
**917,782 logical bytes** across six files, including the request and
measurement. [Measurement and artifact writer](../../scripts/run_onehot_pilot.py)

A fresh reference process reconstructed the published inputs, checked the
payload hashes, replayed the raw CEO candidates and guard selection, and
recomputed the private metrics from saved predictions with zero predictor fits.
All 26 focused tests passed. All 12 files from the earlier historical/D18
pilot matched their pre-run hashes. To verify the saved corrected run locally,
run this command from the repository root. [Replay checks](../../scripts/verify_onehot_pilot.py)

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.run_onehot_pilot --verify
```

## Final one-hot representation

The final Track L correction replaces each nominal predictor's ordinal code
with one indicator per category observed in training. Indicators occupy the
source predictor's position and follow its fitted vocabulary order. Numeric
predictors keep their imputed values. The protected group is the last column.
The five split seeds 2000–2004 retain their paired model and ADB seeds
1000–1004 and the CEO prediction seed of 3000. [Preparation evidence](legacy_onehot_2026-11-23.json)

| Dataset | Ordinal predictors | One-hot predictors, including the protected group |
|---|---:|---:|
| Adult | 14 | 100–101 |
| COMPAS | 9 | 13 |
| German Credit | 20 | 61 |
| Taiwan Credit | 23 | 32 |

The same Adult record accounts for both unseen-category occurrences. Its
`native_country` value, `Holand-Netherlands` in the source, appeared only in
test on split seeds 2001 and 2002. On those splits the unscaled country block
had all zeroes for that row. Missing categories were imputed with the training
mode before encoding. Every validation category and all remaining test
categories had a training indicator. [Partition and vocabulary audit](../../scripts/check_onehot.py)

Across 20 dataset/split pairs, the audit independently rebuilt each training
vocabulary, imputation statistic and indicator block. It checked the 60
ordinary and ADB input matrices in their reviewed row order. For ADB, the
adapter standardizes the expanded nonprotected predictors using training
statistics and supplies a single raw group predictor alongside its protected
metadata. The baseline and reweighted family models receive the ordinary matrix.

All 162 focused tests passed. Research-data verification used zero predictor
fits. A synthetic RF pipeline
traced the expanded inputs through both family fits and the archived ADB
worker, then replayed all three CEO candidates and validation-only guard
selection. [Fixture evidence](legacy_onehot_fixtures_2026-11-23.json)

Replay the checkpoint from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.check_onehot --verify docs/phase2/legacy_onehot_2026-11-23.json
```

## Joint 60/20/20 splits

Track L now uses the reviewed train, validation and test assignments stratified
by protected group and favorable outcome. Historical seed 42 maps to split
seed 2000 and training seed 1000. Each of the next four pairs advances both
seeds by one. Every raw CEO candidate uses prediction seed 3000. The audit
verified all 20 split files against the bound campaign manifest, matched their
ordered sample IDs to the source rows and checked all 80 family assignments.
[Preparation evidence](legacy_joint_split_2026-11-23.json)

| Dataset | Training rows | Validation rows | Test rows | Smaller validation group |
|---|---:|---:|---:|---:|
| Adult | 29,304–29,305 | 9,768–9,769 | 9,768–9,769 | 1,416 |
| COMPAS | 4,328 | 1,443 | 1,443 | 491 |
| German Credit | 600 | 200 | 200 | 38 |
| Taiwan Credit | 18,000 | 6,000 | 6,000 | 2,377 |

Adult's 48,842 rows represent 48,790 distinct complete records. All copies of
each record stay in one partition within a split. All 60 partitions contain
all four group-by-outcome combinations. For each German validation set, the
age-25-or-younger group has 38 people and the over-25 group has 162. The
historical guard requires at least 50 per group, so the other three datasets
account for all 60 of the 80 family assignments meeting its support threshold.
[Split and preprocessing audit](../../scripts/check_joint_split.py)

The audit reconstructed each training set's numeric medians, categorical modes,
ordinal codes and scaler. It compared the resulting matrices on all three
partitions, including the archived ADB input with one raw protected predictor.
In a separate regression, editing values on former training rows that moved to
validation or test left the new training state intact. A synthetic RF pipeline
used 960 training rows for fitting and the 320 validation rows for CEO
calibration and guard selection. All six randomized CEO outputs matched
seeded replay. All 154 focused tests passed. Research-data checks used zero
predictor fits.
[Fixture evidence](legacy_joint_split_fixtures_2026-11-23.json)

Replay the checkpoint from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.check_joint_split --verify docs/phase2/legacy_joint_split_2026-11-23.json
```

## German Credit reference group

Track L now assigns German Credit records to the reference group when source
age is strictly greater than 25. The 19 archived predictors and the credit
outcome matched the UCI source in row order for all 1,000 records. Exactly
41 people were aged 25. Moving them to the comparison group changed its size
from 149 to 190 and the reference group from 851 to 810.
[Preparation evidence](legacy_german_group_2026-11-23.json)

Each row of the table accounts for the same 41 people on a different historical
split. Their train, validation and test assignments and favorable labels were
preserved. Even after the change, all five validation splits fall below the
historical guard's minimum of 50 people in each group.

| Split seed | Aged 25 in train | Aged 25 in validation | Aged 25 in test | Validation comparison group after correction |
|---:|---:|---:|---:|---:|
| 42 | 26 | 8 | 7 | 17 |
| 43 | 25 | 4 | 12 | 17 |
| 44 | 21 | 4 | 16 | 24 |
| 45 | 24 | 3 | 14 | 19 |
| 46 | 23 | 3 | 15 | 24 |

The four model families and ADB retain training seeds 1000–1004. Raw CEO
candidates retain prediction seed 3000. The check verified 20 distinct German
family assignments and the exact reuse of all 60 preceding tasks on Adult,
COMPAS and Taiwan. For German, the adapter updates the raw group predictor
and its training-only scaler. ADB receives that group once as a predictor and
uses it as protected metadata. Every nonprotected predictor matched the
preceding rung. [Adapter](../../scripts/legacy_german_group.py)

All 125 focused tests passed. A synthetic RF pipeline verified the corrected groups at both family fits,
the archived ADB fit and predictions, all three raw CEO candidates and the
validation guard. Seeded replay reproduced CEO labels and scores on both
held-out partitions. Research-data verification used zero predictor fits.
The effect on predictive performance and fairness metrics remains unmeasured.
[Fixture evidence](legacy_german_group_fixtures_2026-11-23.json)

Replay the preparation and assignment checks from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.check_german_group --verify docs/phase2/legacy_german_group_2026-11-23.json
```

## Separated training and CEO prediction seeds

The `separated_rng` rung keeps the historical split and assigns explicit
seeds to fitting and randomized prediction. Baseline and reweighted models
use the same training seed within each pair. TabNet now receives that seed
in its constructor. The archived ADB worker uses it to initialize NumPy and
TensorFlow. Each CEO candidate uses seed 3000 when producing validation
and test predictions. [Runner](../../scripts/legacy_separated_rng.py)

| Historical split seed | Family and ADB training seed | CEO prediction seed |
|---:|---:|---:|
| 42 | 1000 | 3000 |
| 43 | 1001 | 3000 |
| 44 | 1002 | 3000 |
| 45 | 1003 | 3000 |
| 46 | 1004 | 3000 |

The four datasets and five historical splits give 20 matched cases and
80 family assignments. The preparation check compares each case against
the preceding rung's input hashes, including row order, ordinary
predictors, the ADB matrix, favorable outcomes and protected groups on all
60 train, validation and test partitions. Each training seed is still paired
with one split in this ladder. The fixed-split and fixed-training-seed
experiments in the study design address the two sources of variance.
[Preparation evidence](legacy_separated_rng_2026-11-23.json)

All 118 focused tests passed with zero skips. A synthetic end-to-end run
observed seed 1000 at both RF fits and inside
the archived ADB worker. It verified the TensorFlow graph seed and the four
optimization seeds ADB drew from NumPy. For all three CEO cost constraints,
independent replay with seed 3000 reproduced the validation and test scores.
The guard referenced its validation-selected source. Research-data model
performance and fairness effects remain unmeasured at this rung.
[Fixture evidence](legacy_separated_rng_fixtures_2026-11-23.json)

Replay the input and assignment checks from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.check_separated_rng --verify docs/phase2/legacy_separated_rng_2026-11-23.json
```

## One protected predictor and verified prediction sources

On this Track L rung, ADB receives the same scaled nonprotected predictors as
before and one raw protected predictor. AIF360 also receives the same group
values as protected metadata. The archived worker previously appended the raw
group to a matrix that already contained its scaled copy. The baseline and
reweighted family estimators keep their training-only input matrices.
[Adapter](../../scripts/legacy_single_protected.py)

Verification covered train, validation and test for each dataset and legacy
seed 42–46. All 60 AIF360 feature matrices matched the preceding estimator
input with exactly its scaled protected column removed. All 80 family
assignments retained their seeds, source rows, favorable labels and groups.
[Preparation evidence](legacy_single_protected_2026-11-23.json)

| Dataset | ADB predictors before | ADB predictors after |
|---|---:|---:|
| Adult | 15 | 14 |
| COMPAS | 10 | 9 |
| German Credit | 21 | 20 |
| Taiwan Credit | 24 | 23 |

Each completed stage now identifies the source of its validation and test
labels and scores. The record distinguishes a fitted family model, a
training-majority substitution, the standalone ADB classifier and each of
the three raw ADB+CEO candidates. The guard points to the candidate or
family-specific fallback it selected on validation. Failed and blocked stages
retain their cause. In the pinned AIF360 implementation, the worker supplies
training instance weights to the dataset and the ADB classifier computes an
unweighted loss. [Output provenance](../../scripts/legacy_truthful_outputs.py)

All 107 focused tests passed with zero skips. The synthetic end-to-end check
observed the matrices at both RF fits and inside
the archived ADB worker at its fit and two predictions. It also checked the
returned predictions, all three raw CEO candidates and the guard's source
references. The four research datasets were used for input verification only.
Performance and fairness effects on those datasets remain unmeasured.
[Fixture evidence](legacy_single_protected_fixtures_2026-11-23.json)

Separate fixtures checked the zero-fit majority record for single-class
training and forced a family fit error, ADB failure, CEO failure and a tie
between eligible candidates. They verified the selected source and rejected
altered prediction references. Successful raw CEO records preserve the fitted
group rates and flag values outside the unit interval. [Fallback tests](../../tests/test_legacy_truthful_outputs.py)

Replay the input checks from the repository root in the reference environment.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.check_single_protected --verify docs/phase2/legacy_single_protected_2026-11-23.json
```

## Training-only preprocessing on the historical partitions

Track L now fits numeric medians, categorical modes and ordinal vocabularies
using training rows alone. Missing categorical values receive the training
mode. Previously unseen categories receive `-1`; an entirely missing
training column fails explicitly. The runner restores the historical column
order and fits the archived ADB scaler on the complete transformed training
matrix. The protected column and ADB's extra protected metadata still follow
the historical recipe at this rung. [Adapter](../../scripts/legacy_training_preprocessing.py)

All 20 dataset/split pairs and 80 family assignments retained their favorable
outcomes, ordered rows, groups and seeds. An independent implementation
rebuilt the transformed matrices from source predictors. On each split we
also perturbed validation and test separately, changing one numeric and one
categorical predictor and introducing missing values. All 40 probes changed
held-out inputs while preserving the fitted parameters and the matrices for
the other two partitions. [Preparation evidence](legacy_training_preprocessing_2026-11-23.json)

| Dataset and legacy seeds | Change in model inputs relative to the favorable-label rung |
|---|---|
| Adult 42 | All matrix values matched. |
| Adult 43, 44 and 46 | On each split the new training mode changed all 2,809 missing occupation entries. Seeds 43 and 44 used `Exec-managerial`; seed 46 used `Craft-repair`. The archived full-data mode was `Prof-specialty`. |
| Adult 45 | One validation row contained the country value `Holand-Netherlands`, absent from training. It received `-1`. Excluding that value shifted the ordinal codes of categories following it in sorted order. In total, 47,401 rows had a different country code. |
| COMPAS, German Credit and Taiwan Credit, all five seeds | All model and ADB matrix values matched. Taiwan's declared categorical predictors, education and marital status, had contiguous training codes starting at zero on every split. |

The counts above describe model inputs across the original train, validation
and test rows within a split. Performance and fairness effects require
matched model runs. All 94 focused tests passed. The integration test used synthetic rows to exercise the
full RF, reweighted RF, ADB, three raw CEO candidates and validation-only
guard with missing observations and an unseen validation category.
[Test evidence](legacy_training_fixtures_2026-11-23.json) · [Independent audit](../../scripts/legacy_training_audit.py)

To replay the preparation evidence without fitting predictors, run from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.check_training_preprocessing --verify docs/phase2/legacy_training_preprocessing_2026-11-23.json
```

## Favorable outcomes on the historical partitions

The first Track L correction uses the verified favorable outcome as the
positive class for training, calibration, guard selection and evaluation.
It retains the archived CSV target value and the historical binary label
on every row. Across the five historical seeds, all 20 dataset/split pairs
kept their ordered row IDs, predictors, scaled predictors and protected
groups. All 80 corresponding model-family pairs retained their seed
assignments. A fresh reference process rebuilt the full preparation report.
[Preparation evidence](legacy_favorable_labels_2026-11-23.json) · [Adapter](../../scripts/legacy_favorable_labels.py)

| Dataset | Positive outcome on this rung | Archived positive rows | Favorable positive rows |
|---|---|---:|---:|
| Adult | Income above $50K | 11,687 | 11,687 |
| COMPAS | No recorded two-year recidivism | 3,251 | 3,963 |
| German Credit | Good credit risk | 300 | 700 |
| Taiwan Credit | No next-month default | 6,636 | 23,364 |

These counts describe each dataset once. German Credit at seed 42 illustrates
the correction on the same 599 training, 101 validation and 300 test rows.
The favorable positive counts are 419, 71 and 210, respectively. All 41
people aged 25 keep their historical reference-group assignment on this
rung. The age-definition change belongs to the later German-only rung.

All 70 focused tests passed. One end-to-end check fitted RF, reweighted RF
and the archived ADB worker on 1,600 synthetic rows with an adverse target.
The three raw CEO candidates and the validation-only guard completed, giving
seven successful stages. Replay verified the favorable outcomes and guard
selection, and rejected a deliberately altered historical label. The four
research datasets supplied preparation evidence only. The earlier Adult
timing artifacts also passed a fresh replay.
[Fixture evidence](legacy_favorable_fixtures_2026-11-23.json) · [Output audit](../../scripts/legacy_favorable_audit.py)

The preparation evidence can be replayed from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.check_favorable_labels --verify docs/phase2/legacy_favorable_labels_2026-11-23.json
```

## Historical Adult and D18 timing pilot

All four authorized predictor fits completed on Adult at legacy seed 42 in
one six-thread Windows reference worker. The historical task also retained
three successful raw CEO candidates and the validation-only guard decision.
The D18 baseline used the same RF recipe and held-out rows as its unbalanced
comparator. A separate process verified artifact checksums, replayed the
guard selection and recomputed each saved metric. Comparative outcomes remain
masked. [Measured timings and checksums](legacy_adult_rf_timing_2026-11-23.json)

| Task | Training rows | Predictor fits | Adapter wall time | Retained payload |
|---|---:|---:|---:|---:|
| Historical RF, reweighted RF and ADB, followed by CEO and the guard | 29,304 | 3 | 40.115 s | 806,865 bytes |
| D18 class-balanced RF baseline | 44,584 | 1 | 2.012 s | 2,670,804 bytes |

Historical ADB accounted for 34.116 seconds. The RF baseline's stage took
2.122 seconds and the D18 RF stage took 1.514 seconds. Both stage timers
include prediction. They are single observations. All twelve files together,
including request and timing sidecars, occupy 3,489,579 logical bytes. The
D18 payload includes the complete replacement draws, multiplicities and
final shuffle. Its 15,280 added rows all come from the minority class in
the original training set. [Sampler](../../scripts/legacy_balancing.py)

The measured workload took **442.73 seconds** including the live package
and manifest checks, shared preparation, both branches, persistence and
in-worker audits. The reference worker peaked at 730,349,568 resident bytes.
The ADB subprocess ran separately. The resource probe sampled only its
directly launched PID, so the peak of the complete ADB process tree is
unknown. This cell gives a timing and storage observation for one family,
dataset and seed. The legacy campaign budget remains open.

The compatibility adapter reconstructs the archived recipe in the validated
reference environment. On Adult at seed 42 the tagged preparation code and
the adapter produced identical predictors, scaled predictors, labels and
groups in all three partitions. The original training environment and its
per-seed predictions are unavailable. The 58 focused tests covered the
adapter, sampler, partition and candidate identities, failed stages,
masked audit, timing driver and existing accounting and registry.
[Compatibility adapter](../../scripts/legacy_compatibility.py) · [Audit](../../scripts/legacy_pilot_audit.py)

To verify the saved pair without fitting models, run this from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.run_legacy_pilot --verify
```

## Track L partition and CEO assignments

The ladder keeps the original row membership and order through the RNG and
German age-definition corrections. For legacy seed `42+i`, the joint-split
rung switches to saved 60/20/20 partition `s_i` (seed `2000+i`). The one-hot
rung reuses that partition. Starting at the separated-RNG rung, all training
paths use `1000+i` and CEO predictions use the fixed seed 3000. Before that
rung TabNet retains model seed 42 and the other training paths use the legacy
seed. These assignments were chosen before examining comparative results.
The five matched cases do not independently estimate split and training
variance. [Executable assignments](../../scripts/legacy_rung_protocol.py)

Across the 580 distinct ladder tasks, 420 meet the historical guard's
50-row minimum in both validation groups and 160 fall below it. Each task
requests three raw CEO candidates on the same ADB parent, with the archived
score clipping and library behavior. The guard can consume those exact
candidate fits for 1,260 requests. The other 480 requests supply raw
diagnostic outputs below the historical guard's support threshold. The total
of 1,740 assumes all parents reach calibration. Candidate identities include
the actual parent output, ordered partition, label and group coding, constraint,
prediction seed and implementation. A fresh reference process reproduced the
report for all 20 legacy and 20 corrected partitions without fitting a model.
[Partition and workload evidence](legacy_rung_protocol_2026-11-23.json)

## Historical task bindings

**13 December 2026.** The [version 1 task inventory](legacy_bindings_2026-12-13.json)
connects the [archived workload](legacy_accounting_2026-11-21.json) and
[ordered partitions](legacy_rung_protocol_2026-11-23.json) to the frozen
campaign, the reference machine and the current historical adapters. It
records requests only. No predictor or postprocessor ran during binding.

The 640 ladder entries map to **580 distinct tasks**. The German age change
leaves the other three datasets unchanged. For those datasets its 60 entries
reuse the separated-seed task. German retains a separate task with the same
row order and new group labels. Each of the **20 Adult D18** tasks points to
the matching unbalanced historical baseline by family, legacy seed and
partition. Replaying all five sampling plans reproduced the archived draw
order, multiplicities and final shuffle. The planned total is 1,760 predictor
requests. The 1,740 raw CEO requests depend on usable parents.

To verify the inventory on laptop A, use the reference environment and
preserved archive. The [binding script](../../scripts/legacy_bind.py)
reconstructs the controlled manifest against the current machine and package
identity, checks the source archive, then rebuilds the historical assignments.
The command compares every field with the saved record.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.legacy_bind --verify docs/phase2/legacy_bindings_2026-12-13.json
```

Two fresh builds produced identical files. All 160 joint-split and one-hot
tasks matched the [T1 split IDs](../../paper/tables/experiment-t1-splits.tsv).
The request IDs cover partition,
seed roles, source hashes and the comparator where applicable. Future run
records must additionally identify the actual implementation, attempt and
parent outputs. The controlled launcher still blocks historical tasks. The
earlier Adult pilots cover only their named cases. Full execution, measured
costs and the historical comparisons for T2 remain open.

## Campaign resource estimate

**Budget about 141 wall-clock hours for the controlled stages and the specified
Experiment A bootstrap comparisons** under the reference batching scenario.
This is a gross reproduction estimate for one serial worker configured with
six CPU threads and zero GPU hours. It includes the plan's 50% scheduling
contingency. Legacy execution and the rest of the statistical analysis have
additional costs that the pilot does not measure. [Reproducible calculation](campaign_resource_estimate_2026-11-21.json)

| Component | Keep each training context together | Fill batches within each dataset |
|---|---:|---:|
| Controlled stage timers, 32,468 unique stages | 15.82 h | 15.82 h |
| Time outside stage timers | 65.84 h (672 launches) | 44.28 h (452 launches) |
| Selected A bootstraps, 39 contrasts per dataset | 12.17 h | 12.17 h |
| Subtotal before contingency | 93.82 h | 72.27 h |
| **Subtotal with 50% contingency** | **140.73 h** | **108.40 h** |

**Batching is the largest cost in both schedules.** The 20 completed pilot
workers averaged 352.70 seconds per launch beyond freshly executed stage
timers, with a median of 312.64 seconds and an observed spread of 228.15 to
765.12 seconds. The residual includes verification, process startup,
artifact I/O and pilot instrumentation. Both scenarios cap batches at 72
stages, the largest measured worker. The first preserves 608 combinations
of dataset, split, encoding, protected-feature setting, training seed and
repeat. It subdivides the larger combinations. The second fills batches
in dependency order across contexts within a dataset. Both assume the
same average time outside stage timers per launch. Neither batch schedule
has been timed end to end. [Pilot worker measurements](representative_seed_timing_2026-11-21.json)

| Controlled stage | Registered | Estimated hours |
|---|---:|---:|
| Parent fits, including internal EG oracle fits | 6,484 | 15.37 |
| Postprocessor fits | 7,028 | 0.18 |
| Predictions | 15,136 | 0.19 |
| Policy decisions | 3,820 | 0.08 |
| **Total** | **32,468** | **15.82** |

Stage time includes 816 recorded durations once each, including six retained
failures and the original durations of two reused artifacts. The other
31,652 stages use timings from the same dataset. For 22,305 the method and
representation match. The rest use proxies for representation, changed
neural recipes or a successful German CEO path. Of the 15.82 hours, 1.43
hours cover 320 Experiment F fits under an explicit assumption that loss
weight leaves cost unchanged and a 150-epoch stage takes three times the
50-epoch stage time. Applying the fastest or slowest successful peer timings
to every projected stage changes stage time alone to 14.99 or 22.69 hours.
These scenarios include the G repeats and share overlapping experiment
stages. No separate multiplier is needed for EG's internal oracle calls.
[Timing model and per-stratum assumptions](../../scripts/campaign_training_cost.py)

The A analysis estimate starts with 112.302 seconds measured for both
10,000-replicate views of one three-seed TabNet contrast on four datasets.
Scaling linearly to 30 seeds gives 18.72 minutes for the same contrast
across all four datasets. Applying that rate to 31 named comparisons per
dataset gives 9.67 hours. Including eight guard comparisons raises this
to 12.17 hours. This assumes 30 usable outputs per arm and separate
calls without shared cached metrics. Single-method intervals, ten-split
analyses, the other experiment summaries, calibration and publication
outputs still need timings. [Bootstrap pilot](bootstrap_2026-11-21/runtime_memory_storage_pilot.json)

**Controlled stage artifacts account for an estimated 6.10 GB (5.68 GiB)
in 277,055 files.** This uses measured logical sizes for the 816 observed
directories and successful peer artifacts for future stages. Filesystem
allocation, working space, inputs, environment, backups, worker logs outside
these directories, analysis outputs and legacy artifacts require additional
disk space. The highest measured training-worker resident memory was
1.04 GiB and private commit was 1.46 GiB. The three-seed bootstrap process
peaked at 0.48 GiB resident. Full-scale bootstrap and legacy RAM remain
unmeasured. [Storage and memory calculation](../../scripts/campaign_storage_cost.py)

**The full-campaign total remains open.** The legacy ladder and Adult D18
add 1,760 planned predictor fits, 580 reweighing transformations and
conditional CEO work. The historical guard yields 180–1,680 candidate
requests across the ladder if pipelines reach calibration. A raw-output
scenario budgets 1,740 candidates shared between matching raw and guarded
views. Historical recipes, partitions and output formats still need
representative time and byte measurements. The 50% contingency above
applies only to the priced subtotal. [Legacy accounting](legacy_accounting_2026-11-21.json)

All 16 focused estimation tests passed. A fresh reference process reproduced
the complete report from the saved evidence. To repeat that check, run the
following command from the repository root.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.estimate_campaign_resources --verify docs/phase2/campaign_resource_estimate_2026-11-21.json
```

## Legacy workload accounting

The registered correction ladder and Adult D18 side branch request **1,760
predictor fits**. Each distinct ladder task requests one baseline, one
reweighted model of the same family and one adversarial-debiasing fit. Each
D18 task requests one additional baseline. The bound graph maps all 640
dataset, family, seed and rung combinations to 580 ladder tasks. The
German group-definition rung adds 20 tasks on German and reuses the
preceding rung for the other 60 combinations. [Per-task accounting](legacy_accounting_2026-11-21.json)

| Dataset | Distinct ladder tasks | Ladder predictor requests | D18 baseline requests | Total predictor requests |
|---|---:|---:|---:|---:|
| Adult | 140 | 420 | 20 | 440 |
| COMPAS | 140 | 420 | 0 | 420 |
| German | 160 | 480 | 0 | 480 |
| Taiwan | 140 | 420 | 0 | 420 |
| **Total** | **580** | **1,740** | **20** | **1,760** |

There are also 580 reweighing weight-estimation requests. The historical
guard copies the fitted reweighted model's result when it falls back, so
it adds zero predictor fits. The tagged backend can retry an ADB subprocess
in-process after a failure. Failed or skipped fits and such retries make
the actual number of physical fit attempts execution-dependent.

**CEO calibration depends on validation support.** The original code tries
the FNR, FPR and weighted constraints when both validation groups have at
least 50 rows. Reconstructing the original splits at seeds 42–46 in the
reference environment put all 20 German family/seed combinations below
that threshold and all other 60 above it. This yields 180 requested
candidate fits on the historical rung if all pipelines reach calibration.
The archive confirms partition sizes and aggregate group counts. It does
not contain the original per-seed row lists or candidate execution logs.

For the 500 corrected tasks, the eventual partition and raw-output
contracts still affect the count. Conditional on reaching calibration,
the historical guard rule gives a total of 180–1,680 candidate requests
across the ladder. For budgeting raw outputs, retaining all three
candidates at every task gives 1,740 candidate fits **in total** when
raw and guarded views share identical fitted candidates. This is a
scheduling assumption pending the compatibility adapter.

**Adult D18 shares five sampling plans across four model families.** At
each legacy split, the 29,304 training rows contain 22,292 majority and
7,012 minority examples. Keeping all original rows and drawing 15,280
additional minority rows yields 44,584 rows per balanced fit. Validation
and test membership stay fixed. The evidence records the row, draw and
multiplicity fingerprints for a seed-6000 PCG64 realization. Each of the
20 branches references an existing unbalanced historical comparator.
Historical baseline TabNet uses model seed 42 across all five split
seeds. The three tree families use the engine seed.

A separate original-source comparison, if run over the 80 historical
cells alongside the compatibility runner, adds 240 predictor requests,
80 reweighing transforms and 180 support-eligible CEO candidate calls.
Replaying all four cached dashboard jobs would also request four
feature-importance forests and up to 64 SMOTE/model fits. These extras
are outside the registered ladder.

The audit reads the preserved ZIP, verifies its 65 inventoried payloads
and the tagged backend source, and reconstructs the accounting against
the bound manifest. All 30 accounting, partition and registry tests
passed. To reproduce the report without fitting models, run the following
from the repository root. Use `--archive` to specify another location
for the preserved ZIP.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.legacy_accounting --verify docs/phase2/legacy_accounting_2026-11-21.json
```

A fresh process reproduced every field in the accounting report. The
campaign executor accepted six evidence entries. The 580 ladder tasks
and 20 D18 tasks still require a compatibility adapter before execution.
[Current ledger](campaign-gates-after-legacy-accounting.json) · [Executor gate check](campaign_gate_check_after_legacy_accounting_2026-11-21.json)

## Paired bootstrap and representative analysis cost

The timed contrast was reweighted TabNet minus baseline TabNet. Each dataset
supplied both arms at training seeds 1000, 1001 and 1002 on the same split s0
test partition, for 24 verified parents in total. These fits were available on
all four datasets for a prespecified same-family comparison. The loader checks
each fit against the bound A graph and training audit, aligns predictions to
split sample IDs, verifies labels and groups, and obtains entity IDs from the
verified data. Each estimate and interval remains masked in the published
pilot evidence. [Timing procedure](../../scripts/run_bootstrap_pilot.py)

| Dataset | Test rows | Test resampling units | Fixed test, seconds | Runs and test sample, seconds |
|---|---:|---:|---:|---:|
| German | 200 | 200 rows | 0.057 | 1.674 |
| COMPAS | 1,443 | 1,443 rows | 0.077 | 6.281 |
| Taiwan | 6,000 | 6,000 rows | 0.125 | 40.712 |
| Adult | 9,769 | 9,758 complete-record blocks | 0.171 | 63.206 |

The eight calls took 112.302 seconds in total on the six-thread reference
machine. Each duration includes metric preparation, resampling and interval
calculation. Loading and verifying inputs occurred before the timers started.
The lifetime peak resident memory of the serial process was 515,153,920 bytes,
including earlier setup and retained allocations. The two co-primary endpoints
were defined in every draw. In the German combined view, adverse precision
was undefined in 309 group-0 draws and five group-1 draws because a sampled
run had no predicted adverse outcomes in that group. The evidence retains
both denominators. [Timing evidence](bootstrap_2026-11-21/runtime_memory_storage_pilot.json) · [German validity counts](bootstrap_2026-11-21/german.json)

Each dataset received 10,000 percentile-bootstrap replicates at bootstrap seed
4000 in each of two views. The fixed-test view resamples matched training runs.
The combined view also draws a single shared test sample for all six runs
in each replicate. It recomputes 80 metric, rate and count quantities within
each run, then takes the mean paired difference. The sample contains whole
entities where records repeat. For Adult this means complete-record duplicate
blocks. Row resampling on the other datasets preserves the observed group by
outcome stratum counts. Percentiles use linear interpolation at 2.5% and
97.5%. [Statistical procedures](../../scripts/paired_statistics.py) · [Metric definitions](../../scripts/bootstrap_metrics.py)

The fixture suite checks tied-score AUROC and average precision against
explicitly duplicated rows, group and class denominators, matched and
independent run draws, shared observations after row reordering, intact
mixed-stratum clusters, split-block differences, sample SD and Wilson
intervals. An undefined sampled run makes its replicate undefined. When
some draws are undefined the implementation withholds the unconditional
interval and labels any interval based on valid draws. For log-DI it also
withholds the valid-only interval when positivity fails.
[Fixture evidence](bootstrap_2026-11-21/statistics_fixtures.json) · [Test log](bootstrap_2026-11-21/fixture_tests.txt)

A fresh process repeated all 32 fixture tests and reproduced the eight
masked statistical digests from the saved inputs. The executor accepted the
statistics-fixture and runtime/memory/storage entries in the post-bootstrap ledger.
Cross-machine evidence, independent data review, legacy accounting, the
analysis plan and protocol freeze were still open at that checkpoint.
[Executor gate check](campaign_gate_check_after_bootstrap_2026-11-21.json)

To replay both views from the saved artifacts and verify the masked digests,
run this command from the repository root. To obtain fresh timings, supply
`--output-dir` with a new directory in place of `--verify`.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -B -m scripts.run_bootstrap_pilot --verify docs/phase2/bootstrap_2026-11-21
```

## Representative training-seed timings

All **40 additional parent fits succeeded**. Eight six-thread CPU workers ran
one at a time on the reference machine, one for each dataset and training
seed. German and Taiwan ran seed 1001 first, and COMPAS and Adult ran seed
1002 first. All used split s0, repeat 0, one-hot encoding and the protected
feature included. The table gives elapsed seconds for each parent stage, including
data preparation, fitting and prediction checks. Seed 1000 comes from the
earlier, broader reference workers. B-TabNet is the baseline and RW-TabNet
uses reweighing. [Cumulative resource audit](representative_seed_timing_2026-11-21.json)

| Dataset | Parent fit | Seed 1000 (s) | Seed 1001 (s) | Seed 1002 (s) | EG oracle calls at 1000 / 1001 / 1002 |
|---|---|---:|---:|---:|---|
| Adult | ADB | 26.88 | 14.81 | 14.72 | |
| Adult | EG-LR | 16.39 | 10.94 | 11.81 | 26 / 26 / 26 |
| Adult | EG-RF | 44.23 | 43.24 | 41.72 | 34 / 38 / 38 |
| Adult | B-TabNet | 106.95 | 79.56 | 77.90 | |
| Adult | RW-TabNet | 96.38 | 77.62 | 78.41 | |
| COMPAS | ADB | 3.57 | 3.26 | 3.33 | |
| COMPAS | EG-LR | 1.69 | 0.99 | 1.00 | 26 / 26 / 26 |
| COMPAS | EG-RF | reused | 5.97 | 5.72 | reused / 23 / 23 |
| COMPAS | B-TabNet | 15.00 | 12.05 | 12.33 | |
| COMPAS | RW-TabNet | 13.05 | 9.29 | 8.91 | |
| German | ADB | 0.70 | 4.44 | 1.65 | |
| German | EG-LR | 0.85 | 2.17 | 0.84 | 23 / 23 / 23 |
| German | EG-RF | 47.39 | 128.03 | 45.46 | 254 / 254 / 254 |
| German | B-TabNet | 4.27 | 12.53 | 4.18 | |
| German | RW-TabNet | 1.88 | 4.18 | 1.74 | |
| Taiwan | ADB | 13.50 | 8.65 | 9.22 | |
| Taiwan | EG-LR | 9.66 | 5.73 | 5.37 | 47 / 47 / 47 |
| Taiwan | EG-RF | 40.62 | 36.13 | 36.18 | 34 / 34 / 34 |
| Taiwan | B-TabNet | 49.42 | 38.77 | 42.75 | |
| Taiwan | RW-TabNet | 47.82 | 38.73 | 39.16 | |

The COMPAS reference worker reused its seed-1000 EG-RF parent from the
focused regression. That original fit recorded 6.640 seconds and 23 oracle
calls. The timing ranges in the audit include only fresh fits in the
listed measurement workers. [Focused regression](eg_probability_regression_2026-11-20.json)

All five German methods took 2.41–3.00 times as long at seed 1001 as at
1002. EG-RF had the largest absolute difference, 82.56 seconds. Across
Adult, COMPAS and Taiwan, the largest relative difference between these
seeds was 10.3%, for baseline TabNet on Taiwan. EG recorded the same oracle
count at both additional seeds for every dataset and estimator. One run per
seed on a shared machine leaves seed effects and worker conditions confounded.

The 40 new stages took 979.506 seconds in total. The eight controllers
recorded 3,887.090 seconds including setup and verification. Peak worker
RSS was 1,119,252,480 bytes. The new stage artifacts occupied 7,876,947
logical bytes in 360 files. The 16 EG fits made 942 oracle calls, 244 for
EG-LR and 698 for EG-RF. The audit contains per-fit artifact sizes and
per-worker memory measurements. It reproduced all 12 earlier worker
records and all 776 earlier stage records using the archived wrapper and
each worker's recorded ledger. The 35 focused tool tests passed.

To verify the saved report again, use its explicit worker list in the
reference environment. The auditor checks the existing output for equality.

```powershell
$pilotReport = 'docs/phase2/representative_seed_timing_2026-11-21.json'
$pilotResults = Get-Content -Raw -LiteralPath $pilotReport | ConvertFrom-Json
$workerArgs = foreach ($cell in $pilotResults.cells) {
    '--measurement'
    $cell.directory
}
.venvs/fairlens-reference/Scripts/python.exe -m scripts.summarize_measured_pilot --manifest $pilotResults.manifest_path @workerArgs --output $pilotReport
```

## Four-dataset repeatability and the German pilot

All 244 configurations passed the same-configuration repeatability audit on
the reference machine. The 12 completed worker summaries cover 732 G stages
and 44 additional reference stages. Among G stages, 726 produced successful
outputs and six retained failures. Across all three repeat pairs, successful
decisions and normalized policy selections matched exactly. The maximum
absolute score or auxiliary array difference was 8.604228440844963e-16
(COMPAS), below 1e-6. German's corresponding maximum was zero.
[Full G evidence](four_dataset_repeatability_eg_contract_2026-11-20.json)

The executor accepted the G report in the new ledger together with the
environment and full recipes. The full campaign remains blocked by six
outstanding evidence requirements and protocol freeze. The completed workers
retain their original ledger hash. [Current ledger](campaign-gates-after-g.json) · [Gate check](campaign_gate_check_after_g_2026-11-20.json)

| German selection | Success / failure | Worker wall seconds | Scientific summary | Measurement directory |
|---|---:|---:|---|---|
| Reference, repeat 0 | 70 / 2 | 373.083 | `summary-519e15a21f245dec.json` | `german-r0-12dc21b6a9c5` |
| G, repeat 1 | 59 / 2 | 361.875 | `summary-13eaafa3ec2b6314.json` | `german-r1-8062c5fdf95c` |
| G, repeat 2 | 59 / 2 | 556.833 | `summary-2d7d29bb607ed2c2.json` | `german-r2-4ae36b979d28` |

The German baseline random forest fitted successfully in all three repeats.
Its strict weighted Calibrated Equalized Odds postprocessor fitted a group-1
mixing probability of 1.0017813318359838 each time. Each raw fit failed the
probability check, and its seed-3000 prediction recorded a dependency failure.
The auditor matched the exception and normalized diagnostics across repeats.

The three completed German controllers recorded 1,297.816 seconds, including
setup and verification, and 231.437 seconds of saved stage work. All 48 parent
fits succeeded. EG-LR recorded 23 internal oracle calls per repeat and EG-RF
recorded 254. Peak worker RSS was 746,561,536 bytes. The 194 stage directories
held 6,957,029 logical bytes in 1,638 files. The original German repeat-2
controller left a request and log, with no selected stage artifacts, exit
record or measured duration. The totals cover the twelve completed workers.
All 5,268 prior evidence files matched their baseline. [Resource audit](four_dataset_reference_and_g_pilot_2026-11-20.json) · [Interruption](german_repeat2_interruption_2026-11-20.json) · [Preservation](german_preservation_2026-11-20.json)

## Adult repeatability and measured pilot

All 61 Adult configurations passed the same-configuration G check on the
reference machine. Decisions and normalized policy selections matched in all
183 pairwise comparisons across the three repeats. The maximum absolute
difference across scores and auxiliary arrays was 5.551115123125783e-17,
below the 1e-6 tolerance. The three workers completed 183 G stages plus 11
reference stages outside G. All 194 stages were fresh and succeeded. The
cumulative audit verifies 183 groups across Adult, COMPAS and Taiwan, covering
549 of the 732 required G stages. [Cumulative G evidence](cumulative_repeatability_after_adult_2026-11-20.json)

| Adult selection | Stages | Worker wall seconds | Peak worker RSS (bytes) | Scientific summary | Measurement directory |
|---|---:|---:|---:|---|---|
| Reference, repeat 0 | 72 | 838.197 | 858,931,200 | `summary-fb25ca451eb0e884.json` | `adult-r0-e401fff026bc` |
| G, repeat 1 | 61 | 601.292 | 985,903,104 | `summary-525ae6d04dc3f9d1.json` | `adult-r1-5a386c068021` |
| G, repeat 2 | 61 | 576.080 | 953,049,088 | `summary-6b7b60fd781af4f0.json` | `adult-r2-8308f3517125` |

Adult recorded 48 parent fits and 180 internal EG oracle calls. Each repeat
recorded 26 for EG-LR and 34 for EG-RF. Saved stage work summed to 972.766
seconds and the controllers recorded 2,022.440 seconds including environment
checks, imports and verification. The maximum private commit of an Adult worker
was 1,467,473,920 bytes. The 194 stage directories held 89,242,584 logical
bytes across 1,659 files. The cumulative resource report verifies nine workers
across the three datasets. [Resource evidence](cumulative_pilot_after_adult_2026-11-20.json)

The cumulative G and resource reports list the nine input summaries and
measurement directories respectively. Scientific summaries live in
`artifacts/phase2-eg-contract/` and worker evidence in
`artifacts/phase2-measurements-eg-contract/`. The post-run inventory matched
all 3,590 prior COMPAS and Taiwan evidence files. [Baseline](adult_preservation_before_2026-11-20.json) · [Preservation audit](adult_preservation_2026-11-20.json)

## Taiwan repeatability and measured pilot

Taiwan passed all 61 same-configuration G checks on the reference machine.
Across all three repeat pairs, decisions and normalized policy selections
matched exactly. The largest absolute difference in scores or auxiliary
arrays was 2.220446049250313e-16, below the 1e-6 limit. Taiwan supplied 183 G
stages plus 11 reference stages outside G. All 194 stages were fresh and
successful. The cumulative audit at that checkpoint verified 122 groups and 366 of the 732
required stages across Taiwan and COMPAS. [Cumulative G evidence](cumulative_repeatability_after_taiwan_2026-11-20.json)

| Taiwan selection | Stages | Worker wall seconds | Peak worker RSS (bytes) | Scientific summary | Measurement directory |
|---|---:|---:|---:|---|---|
| Reference, repeat 0 | 72 | 554.316 | 865,828,864 | `summary-da496894b4b5a086.json` | `taiwan-r0-ac9a0010e509` |
| G, repeat 1 | 61 | 521.484 | 858,578,944 | `summary-23bc5c96a00850a2.json` | `taiwan-r1-0858389d6f6c` |
| G, repeat 2 | 61 | 537.794 | 866,603,008 | `summary-879ec0c613650da1.json` | `taiwan-r2-adffc2f72e2f` |

The Taiwan workers recorded 48 fresh parent fits, 243 internal EG oracle calls
and 678.343 seconds of saved stage work. Controller wall time summed to
1,619.848 seconds including imports, gate checks and verification. Maximum
worker private commit was 1,306,656,768 bytes. The stage directories contained
55,077,533 logical bytes in 1,659 files. The resource auditor verified all six
COMPAS and Taiwan workers. Taiwan is the first reference cell with every stage
fresh under the corrected binding. [Cumulative resource evidence](cumulative_pilot_after_taiwan_2026-11-20.json)

Scientific summaries are under `artifacts/phase2-eg-contract/` and worker
evidence under `artifacts/phase2-measurements-eg-contract/`. The cumulative
audits use the three Taiwan cells above and the three COMPAS cells below. The
preservation check matched the 1,911 preexisting COMPAS files by path and
SHA-256 and verified the corrected manifest and ledger. [Preservation report](taiwan_preservation_2026-11-20.json)

## Corrected-source COMPAS repeatability and measured pilot

All three COMPAS workers completed under manifest `0b2a403dd197c243` and
`campaign-gates-eg-contract.json` using the saved reference split, recipes
and CPU settings. The reference cell directly exercised the previously
failing configuration. Its EG-RF parent and seed-3000 prediction came from the
verified regression store. Repeats 1 and 2 used independent attempt identities
for the same configuration, including fresh EG-RF fits.

| COMPAS selection | Successful stages | New / reused | Worker wall seconds | Peak worker RSS (bytes) | Scientific summary |
|---|---:|---:|---:|---:|---|
| Reference, repeat 0 | 72 | 70 / 2 | 491.206 | 714,244,096 | `summary-b3ba1e596557d0d2.json` |
| G, repeat 1 | 61 | 61 / 0 | 454.704 | 971,886,592 | `summary-298f9e14656aac30.json` |
| G, repeat 2 | 61 | 61 / 0 | 320.561 | 968,060,928 | `summary-998f382b7536db04.json` |

The read-only G audit verified all 183 required COMPAS stages. Decisions and
normalized policy selections matched across all three pairs in all 61 groups.
The maximum absolute score difference was 4.440892098500626e-16. Including
auxiliary arrays, the maximum was 8.604228440844963e-16 in the CEO decision
probabilities on the reweighted RF parent, below the prespecified 1e-6
tolerance. Eleven additional reference stages fall outside G. No stage failed.
At the COMPAS checkpoint, 549 stages were outstanding across Adult, German and Taiwan.
[Repeatability evidence](compas_repeatability_eg_contract_2026-11-20.json)

The three workers recorded 47 fresh parent fits, 124 new internal EG oracle
calls and 183.901 seconds of new stage work. Total controller wall time was
1,272.714 seconds, including reference checks and imports. Maximum worker
private commit was 1,407,930,368 bytes. The 194 unique stage directories held
18,101,101 logical bytes in 1,659 files. The resource summary counts COMPAS in
`verified_reference_datasets` and reports the two reuses separately. Its
remaining requirements include other reference datasets, representative-seed
timings and the final bootstrap. [Resource evidence](compas_pilot_eg_contract_2026-11-20.json)

The summaries are under `artifacts/phase2-eg-contract/`. Measurement directories
under `artifacts/phase2-measurements-eg-contract/` are `compas-r0-27a11a8a5123`,
`compas-r1-6ab59213a574` and `compas-r2-e01449b4a187`. Supply the three table
summaries to `scripts.verify_repeatability` with the corrected manifest and
`--dataset compas`. The focused regression summary overlaps repeat zero and
belongs in its separate regression audit. Supply the three worker directories
to `scripts.summarize_measured_pilot`. Both audits read saved artifacts.

All 250 files from the focused regression matched the pre-worker inventory.
The original failure and diagnostic also verified. Fifty targeted tests passed
for measurement, resource accounting, repeatability and the focused regression
runner. [Preservation report](compas_preservation_2026-11-20.json) · [Tool tests](compas_pilot_tests_2026-11-20.json)

## Previous checkpoint and historical evidence

The [EG probability-contract correction](eg_probability_2026-11-19.md) preceded
the current-source COMPAS pilot.
The COMPAS failure below was diagnosed and an explicit EG-only correction is
implemented. **196 tests passed**, and the corrected-source full-recipe
validation completed **37/37 successful stages** in
`artifacts/full-recipes-eg-contract/`. Report:
`../phase1/full-recipes-61453c34ec464939.json`; verified by
`corrected_recipe_integrity_2026-11-19.json`.
The focused COMPAS EG-RF regression **passed all 31 stages** (one parent/30 frozen
predictions) through `campaign-gates-eg-contract.json`. Its raw validation PMF
exactly matches the original diagnostic; raw arrays remain bitwise unchanged
through all frozen predictions. Evidence: `eg_probability_regression_2026-11-20.json`.
Summary: `artifacts/phase2-eg-contract/summary-589971439590a18f.json`.
No training worker is left running. Preserve/reuse these exact corrected identities.
Its runner's 11 additional nontraining tests passed. The new bound manifest is
`data/prepared/campaign/manifest-0b2a403dd197c243.json`. The measured results below
belong to the archived pre-correction source; do not use them as current G gates.

The focused worker recorded 351.811 seconds total, 7.339 seconds summed stage
time, peak RSS 742,580,224 bytes and peak private commit 1,281,470,464 bytes.
It saved 1,444,315 logical stage bytes and observed 23 oracle calls in its one
new parent fit. This is a focused regression, not a complete-cell resource
pilot or campaign budget. Final preservation/artifact audit:
`checkpoint_integrity_2026-11-20.json`.

This checkpoint continues the validated reference/executor work recorded in
`../phase1/environment_executor_2026-11-17.md`. Protocol freeze is still open.
No old smoke run or completed recipe fixture is scheduled for retraining.

## Implemented measurement and audit tools

New measurement and audit tools live under `scripts/`, outside the validated
scientific source tree. They record their own source hashes and bind reports to
the unchanged manifest, scientific source, environment and gate ledger.

`python -m scripts.run_measured_pilot --dataset german` inspects the explicit
reference selection without fitting. `--execute` starts one fresh worker, six
configured CPU threads, through the unchanged executor's `pilot` gates. It does
not bypass the installed-file audit. Each invocation selects exactly one cell:

- Reference repeat 0: 72 nodes (16 parents, 15 postprocessors, 31 predictions,
  10 policies), including A/B reference sensitivities.
- `--scope g --repeat 0|1|2`: 61 G nodes (16 parents, 12 postprocessors,
  28 predictions, 5 policies).
- `--scope representative --training-seed 1001|1002` selects one main-recipe
  parent each for ADB, EG-LR, EG-RF, B-TabNet and RW-TabNet on split s0,
  repeat 0, with one-hot encoding and the protected feature included.

For example, this command inspects the five German fits without starting a worker.
Add `--execute` to measure that cell. Run cells sequentially in the reference
environment. The defaults use the corrected manifest, the post-G pilot ledger
and the existing corrected-source scientific and measurement stores.

```powershell
.venvs/fairlens-reference/Scripts/python.exe -m scripts.run_measured_pilot --dataset german --scope representative --training-seed 1001
```

Repeat zero is shared where the full scientific identity matches. P-labelled
nodes that also belong to the reference cell remain included. The wrapper does
not implement automatic retries, full-grid scheduling or model overrides.
The executor verifies and reuses existing artifacts; measurement sidecars label
these as reused rather than claiming a fresh fit.

Measurements go to unique `artifacts/phase2-measurements/` directories; scientific
artifacts go to `artifacts/phase2-pilot/`. Each measurement retains request/source
hashes, worker log, exit status, summary hash, stage status hashes and logical
file sizes. Scientific artifact statuses remain untouched.

Windows native working-set/commit peaks apply to the worker's lifetime through
its final self-snapshot, including imports, gates and retained allocations.
Sampled stage RSS includes retained allocations and is a lower bound with
uncertain file-read boundaries; short stages can have no samples. CPU time sums
thread execution time and is distinct from wall time. Child-process memory is
excluded. These meanings follow Microsoft's [memory counter documentation](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex)
and [process time documentation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesstimes).

The complete reference suite passed **171 tests** (70.949 seconds): the original
144, four resource tests, eight wrapper tests and 15 repeatability-auditor tests.
The new tests exercise native allocation measurement, failure-report retention,
closed gates, full cell selection, immutable resume, exact decisions, bounded
score deviations, normalized selection metadata and incomplete coverage.
Source/test/log identities: `tests_2026-11-19.json`.

The separate resource-accounting summarizer passed 11 additional lightweight
tests (2.205 seconds), recorded in `pilot_summary_tests_2026-11-19.json`. It
verifies measurement/log/request hashes, worker identity and endpoint counters,
stage identities/storage and EG diagnostics. Duplicate worker evidence cannot
inflate elapsed totals; reused stages contribute no new fitting time. Its output
deliberately remains `incomplete` for the full runtime/memory/storage gate.

`scripts/verify_repeatability.py` audits explicit saved summaries without fitting.
It verifies the current full manifest, checks every artifact and dependency,
compares all three pairs of repeats and preserves numerical failures. It never
updates the gate ledger. The actual reference-zero summary passed its integrity
and schema checks; the single-repeat audit correctly remains incomplete.

## Executed German reference zero

Measurement directory: `artifacts/phase2-measurements/german-r0-51eed0011798/`.
Saved summary: `artifacts/phase2-pilot/summary-7506bb6eb92d9b56.json`.
All **72 stages** verified: **70 successes, two retained failures** (one raw CEO
invalid-mixing-parameter failure and its dependent prediction). All 16 parent
fits completed. No numerical failure was retried.

- Whole worker: 388.866 seconds measured; controller wall time 390.736 seconds.
- Sum of saved stage elapsed times: 69.472 seconds. These include stage work and
  preprocessing; they exclude most startup/gate overhead and final serialization.
- Native worker lifetime peak RSS: 730,771,456 bytes (696.918 MiB).
- Native peak private commit: 1,158,275,072 bytes (1,104.617 MiB).
- Stage payloads: 2,554,982 logical bytes (2.437 MiB); 72 stage directories.
- EG-LR: 23 oracle calls; EG-RF: 254. These are observed internal counts, not
  additional nominal registry parent requests.
- Requested RSS interval: 0.2 seconds; 1,694 samples, maximum observed gap
  1.420 seconds. Sampling is not an exact per-stage peak measurement.

The worker included installed-file validation and imports. Its total duration
must not be substituted for a per-model fit cost. Other datasets, runtime spread,
bootstrap analysis and full-campaign storage have not been measured by this cell.
Only execution status/resources were printed; comparative test metrics stay masked.

German repeats 1 and 2 completed 61 stages each (59 successes, two retained
failures each) in `artifacts/phase2-measurements/german-r1-5f93f2d3a1b3/` and
`artifacts/phase2-measurements/german-r2-733d1f6de783/`.
All three repeats agree across **61 G groups / 183 G stages**: exact decisions,
normalized selection metadata and failure diagnostics, with maximum absolute
score-or-extra deviation **0.0**. All three pairwise comparisons were checked.
The six failed stages remain intact. Evidence:
`german_repeatability_2026-11-19.json`. Its global status is **incomplete**, with
549 required G nodes still missing from Adult, COMPAS and Taiwan.

`german_pilot_measurements_2026-11-19.json` verifies all three workers and 194
unique scientific stages (including 11 reference sensitivity stages outside G):
48 parent fits, 209.389 saved stage seconds, 1,204.499 controller seconds,
831 observed EG oracle calls, 6,921,077 logical stage bytes in 1,638 files.
Maximum observed worker RSS was 730,771,456 bytes; peak private commit across
workers was 1,168,547,840 bytes. No peaks were summed and no comparative test
metrics were exposed. The full pilot gate remains **incomplete**.

The COMPAS reference cell completed in
`artifacts/phase2-measurements/compas-r0-364f2fb1d9ec/`; summary
`artifacts/phase2-pilot/summary-314ef65804a32933.json`. All 72 stage artifacts
verified: 70 successes and two failures. **These are different failures from
German:** EG-RF failed the strict `[0,1]` probability contract, and its prediction
failed because that parent failed. The original exception is `ValueError`,
classified as `implementation_or_input`; it must not pass the G gate as an
expected raw CEO numerical failure.

The failed EG-RF run is
`e8e1e8f72cb3240fb350858c2d7973d8fd0c4e746dc678deafb03a6c4b3aa882`.
It did not save raw offending values or final model diagnostics, so its EG
internal oracle count is **unknown**, not zero. Recorded stage elapsed sum:
43.428 seconds; whole-worker time 381.140 seconds; peak RSS 979,574,784 bytes;
peak private commit 1,436,430,336 bytes; stage payload 6,560,146 bytes.

At the diagnosis checkpoint, further pilot cells were held. The pinned
Fairlearn implementation calculates a dot product of binary predictions and
mixture weights without clipping. The later diagnostic established the weight
sum residual recorded in the correction note above. `scripts/diagnose_eg_probability.py` performed one separate,
immutable, gated diagnostic fit with the exact failed configuration and seed.
It records untouched upstream PMF bounds/hex values, weights, oracle counts and
accurately summed reconstructions of up to eight offending rows. Three targeted
tests passed, including unchanged values and a closed gate. The original
campaign failure is never replaced or retried; the diagnostic store is
`artifacts/phase2-probability-diagnostic/`. Its active log is
`.checkpoint-eg-probability-diagnostic.log`. Scientific source changed only after
this diagnostic and the following archive were complete.

Before any possible correction, the exact validated scientific source, tools,
tests, environment records, bound manifest and passed gate evidence were saved
in `artifacts/source-snapshots/reference-1674edcd56ad922a.zip` (72 files,
4,449,327 bytes). Every extracted member hash was checked. Archive SHA-256:
`363f8ff8e28d7c2be34c4f96c8f7b7db6ecf5ed6aae608ea3ed38f40e8cee60b`.
The full inventory is `reference_source_snapshot_2026-11-19.json`; this preserves
the source needed to interpret the completed artifacts even if a fix is needed.

Measured host available RAM before the first two workers was 1,589,501,952 and
673,542,144 bytes respectively. These are occupied-host measurements, not an
isolated benchmark. No concurrency increase or campaign extrapolation is made.

Saved foundation preprocessing shapes were reused without reconstructing data
or fitting models; all recorded source hashes and s0 split identities still
match. `matrix_payload_2026-11-19.json` derives float64 dense array payloads:
German 488,000 bytes, COMPAS 750,256, Taiwan 7,680,000, Adult 39,464,336 for the
three partitions together in each scaling condition. These exclude model state,
temporaries, copies, library allocations and object overhead; they are not peak
RAM measurements or a campaign budget.

## Remaining evidence

The four-dataset G check, four reference cells, representative training-seed
timings and representative bootstrap timings are complete. The paired
procedures have passed statistical fixtures. Adult RF supplies one resource
measurement each for the historical, D18 and final one-hot tasks. Adult
also has final one-hot measurements for TabNet, XGBoost and LightGBM on the same split.
Favorable outcomes, training-only
preprocessing, ADB's single protected predictor and the separated seed
assignments have been verified for each historical partition. The German
Credit group correction has been verified on those same rows. All four datasets
now have verified joint 60/20/20 splits and both ordinal and one-hot inputs
on those splits. The optional German Credit RF timing cell was skipped on
28 November 2026. Track L still needs a general execution route for 600 historical nodes. Its full duration remains unpriced.

On 28 November 2026 the cross-machine gate passed under the
single-reference-machine disposition D20, and analysis plan v1.0 was
recorded. The two-laptop fixture differed on 6 of 37 stages.
[Cross-machine report](cross_machine_2026-11-28.json) ·
[Analysis-plan report](analysis_plan_2026-11-28.json) ·
[Ledger](campaign-gates-after-analysis-plan.json) ·
[Admission check](campaign_gate_check_after_analysis_plan_2026-11-28.json) ·
[Archived analysis plan v1.0](analysis-plan-v1.0-2026-11-28.md)

The independent student data review is the remaining evidence gate. The
worksheet was run and pre-filled with independently recomputed counts, and
it awaits a signature from a student who did not author the mappings. The
protocol-v1 freeze follows that review.
[Public review form](manual-data-review.md) and [recorded decisions](independent_data_review_protocol-v1.json)
