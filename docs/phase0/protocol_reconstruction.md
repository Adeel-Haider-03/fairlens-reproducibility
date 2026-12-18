# Protocol reconstruction: Loganathan et al. (2025)

**17–18 December 2026.** The [source update](literature_update_2026-12-17.md) adds the first author’s thesis, an alternative use of ADB predictions relevant to O1 and a UCI accuracy reference for O3. The thesis does not resolve how Table II was produced. The following table records the September reading of the conference paper.

Source: M. Loganathan, H. Sharifzadeh, A. Keivanmarz, "Towards Improving Fairness in AI Systems: A Framework for Bias Mitigation", IEEE TENSYMP 2025, doi:10.1109/TENSYMP63728.2025.11145004. Our copy: `D:\New folder\FYP\Research Paper\` (IEEE Xplore download via UET, 14 Oct 2025). Read in full on 25 Sep 2026.

Purpose: record exactly what the original paper specifies, what we had to assume, and what is unknown. The paper will include a condensed version of this table, so every "specified" entry cites a section of the original.

Status legend: **Specified** (stated in the paper), **Partial** (mentioned without the detail needed to reproduce it), **Unknown** (not stated).

## 1. Protocol table

| Item | Original paper says | Status | FYP (v1.0-fyp) did | Journal protocol will do |
|---|---|---|---|---|
| Dataset | Adult Census Income, UCI (Sec. III-A, ref. [20]) | Specified | UCI Adult, 48,842 rows (train + test files combined) | Same file, with checksum. Also COMPAS, German, Taiwan as extensions. |
| Rows used, missing values | "cleaning the data" (Sec. III-B-1) | Unknown | Mode imputation, all rows kept | Training-only imputation; row count reported |
| Protected attribute | Race; privileged White, unprivileged non-white (Sec. IV-A, "non-white individuals") | Specified | race, White = privileged | Same |
| Favorable label | Income > $50K (Sec. IV-A) | Specified | Same (correct for Adult) | Same |
| Features | "selecting relevant features" (Sec. III-B-1) | Unknown which | 13 features incl. sex and fnlwgt, plus race | The FYP feature lists from the cached configs, frozen in versioned YAML (PLAN v3.1, Section 4); sensitivity to feature set not studied |
| Categorical encoding | Not stated | Unknown | Label encoding (fitted before the split) | One-hot primary, label encoding as ablation (both fitted on training only) |
| Class balancing | "balancing class distributions" during preprocessing (Sec. III-B-1) | Partial: method and position in the pipeline not stated | None in the main pipeline | Not applied in the main pipeline. See observation O2. |
| Split | "A stratified data splitting approach is used to ensure that demographic groups are proportionally represented in both training and evaluation datasets" (Sec. III-B-3) | Partial: ratio unknown; stratified on group, label unclear | 60/10/30, stratified on label | 60/20/20, stratified on label x group |
| Validation set | Not mentioned | Unknown | 10% validation, used to fit CEO | 20% validation, used to fit every post-processor |
| Models | RF, XGBoost, LightGBM, TabNet (Sec. III-B-3) | Specified | Same | Same, plus logistic regression |
| Model hyperparameters | Not stated | Unknown | Library defaults, 100 trees; TabNet n_d = n_a = 16, 50 epochs | Exact fixed recipes in PLAN section 5, including matched neural control and separate sensitivity grid |
| Reweighing | AIF360 Reweighing, "adjusting instance weights" (Sec. III-B-3) | Specified | AIF360 Reweighing, weights passed as sample_weight | Same |
| ADB | AIF360 Adversarial Debiasing, applied after Reweighing (Sec. III-B-3) | Partial: how it is combined with each base model is not stated | AIF360 ADB, 200 hidden units, 50 epochs in practice (see errata E3), weights passed but ignored | AIF360 ADB as its own method; settings declared; sensitivity study (Exp F) |
| ADB hyperparameters | Not stated | Unknown | adversary weight 0.1 (AIF360 default), batch 256 | Declared; AIF360 defaults are adversary weight 0.1, 50 epochs, batch 128, 200 hidden units |
| CEO | AIF360 Calibrated Equalized Odds, "adjust the model's decision thresholds" (Sec. III-B-3) | Partial: fitting data and cost constraint not stated | Fitted on validation; constraint chosen by validation SPD | Fitted on validation; constraint fixed to `weighted` (the AIF360 default) |
| Input to CEO | Not stated (ADB scores, or base-model scores) | Unknown | ADB scores | ADB scores for the "ADB + CEO" row; base-model scores in the extra arms |
| SMOTE | Standard, Borderline, ADASYN, K-Means (Sec. III-B-1, Table I) | Partial: parameters and which model Table I refers to are not stated | Four variants on training data only | Dropped from the paper (decision D10) |
| Metrics | SPD, DI, EOD (defined as TPR gap, Eq. 3), AOD, accuracy, BA (Sec. III-B-2) | Specified | Same, via AIF360 | Same plus the reviewer's full list |
| Fair thresholds | DI in [0.8, 1.25] (Sec. III-B-2) | Specified | Same | Historical tolerance shown only as context; continuous gaps and uncertainty are primary, with no claim that a tolerance certifies fairness |
| Seeds, number of runs | Not stated; tables report single values without spread | Unknown | 5 coupled seeds (42 to 46) | Exp A (30 training seeds), B (10 splits), C (crossed panel), P (prediction seeds), G (repeats), L (legacy seeds 42 to 46) |
| Software versions | Python, scikit-learn, TensorFlow, AIF360 (Sec. III-B-3); no versions | Partial | aif360 0.6.1, TF 2.15.1, sklearn 1.8.0 | Exact lock file |
| Code availability | Not stated | Unknown | Public GitHub repo | Public repo, Zenodo DOI |

## 2. Observations from the original tables

These are arithmetic facts about the published numbers. They go in the paper only as neutral descriptions of what we could and could not match. None of them is evidence of a specific cause, and the paper must not present them that way.

**O1. The ADB rows differ between base models.** Table II reports a different "Reweigh + ADB" result for each model (accuracy 0.9631, 0.9701, 0.9689, 0.9620 for RF, XGBoost, LightGBM, TabNet). AIF360's `AdversarialDebiasing` trains its own classifier and never reads instance weights, so with identical X, y, group metadata, row order, seed and environment its predictions should not depend on an unused base model. Our FYP runs confirmed this: once seeded, the four ADB rows were identical. Separate ADB runs, different inputs or a different integration could produce differences; the table cannot identify which occurred. We cannot tell which explanation applies, so this is question 1 for the authors.

**O2. BA above accuracy has a conditional arithmetic interpretation, not a training-procedure diagnosis.** RF Table II reports accuracy 0.7955 and BA 0.8202. If the test positive prevalence were 23.9%, the equations imply TPR ≈ 0.87 and TNR ≈ 0.77. The paper does not establish that test prevalence. More generally, when positive prevalence is below 50%, BA > accuracy implies TPR > TNR; it does not identify resampling, class weights or a decision threshold. The reason to examine class balancing is the explicitly mentioned but unspecified preprocessing step (Sec. III-B-1). Question 2 asks the authors how and where it was applied.

**O3. The post-ADB rows imply very high true-positive and true-negative rates together.** RF "Reweigh + ADB": accuracy 0.9631, balanced accuracy 0.9684, which under the same assumption gives TPR ≈ 0.98 and TNR ≈ 0.96. Under our protocol ADB reached about 0.84 accuracy. For context the paper should cite a reference accuracy for strong classifiers on Adult under a standard train/test evaluation. **To do:** pick a citable source (candidates: the benchmark list in the UCI `adult.names` file; a tabular-learning benchmark paper) and check its numbers before quoting any.

**O4. Internal inconsistencies between tables and text.** Recorded so we know which numbers to treat as the reproduction target. We will describe any we mention neutrally, and we treat Table II as the primary target.

| # | Where | What differs |
|---|---|---|
| a | Table I "Original Data" vs Table II RF "Original" | Same BA (0.8202), SPD (-0.1410), DI (0.6513) and EOD (-0.0640), but accuracy 0.8200 vs 0.7955 and AOD -0.0896 vs -0.0768 |
| b | Table I vs Table II SMOTE rows | Table I "Standard" (0.8598, DI 0.4827) matches no model's SMOTE row in Table II, nor their average. Which model Table I reports is not stated. |
| c | Sec. IV-A text vs Table II | Text: baseline BA 81.69% to 82.66%. Table II baseline BA: 0.8025 to 0.8301. |
| d | Sec. IV-A text vs Table II | Text: XGBoost baseline SPD -0.1746, DI 0.5718. Table II: SPD -0.1550, DI 0.6215. The text may refer to Figure 2, which we cannot read numerically. |
| e | Sec. IV-C text vs Table II | "XGBoost achieved the highest accuracy of 97.01% after bias mitigation": 0.9701 is XGBoost's "Reweigh + ADB" row; its final row is 0.9657. |
| f | Sec. IV-C text vs Table II | "LightGBM maintained the lowest EOD of 0.0093": RF's final EOD is 0.0060. |
| g | Sec. III-B-2 | EOD is named "Equalised Odds Difference" and described as covering TPR and FPR, but Eq. 3 defines it as the TPR gap only (equal opportunity difference, as in AIF360). We use the Eq. 3 definition. |

**O5. Reweighing alone reaches near-exact parity on every model.** Table II Reweigh rows: SPD 0.0112 to 0.0145, DI 1.029 to 1.040 across all four models. This is a useful target: our Reweighing results can be compared directly.

## 3. What this changes in the plan

- D14 (CEO constraint): the paper does not state one, so we recommend AIF360's default, `weighted`, and keep the FYP's SPD-based selection as a named legacy policy (pending the supervisor with the other decisions).
- The replication target for RQ1 is Table II. Table I and the text numbers are not used as targets because of O4.
- Class balancing gets an Adult-only side branch in L (D18): the four original baseline families × five legacy seeds, 20 additional fits. Keep every original training row and oversample the minority with replacement to equal the majority count, after the existing legacy preprocessing/split, using sampler seed 6000 and saved multiplicities. Validation/test and the corresponding unbalanced baseline stay matched. No mitigation branches. This tests one plausible protocol; reproducing a BA/accuracy pattern would not establish the original authors' procedure.
- Questions for the authors are in `email_original_authors.md`.
