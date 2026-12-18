# Related-work matrix

**17–18 December 2026.** The [literature and source update](literature_update_2026-12-17.md) extends the search through 2026, confirms the Krčo et al. publication and gives the current limits on novelty. The September matrix below records the earlier assessment.

Drafted 25 Sep 2026; aligned with final plan v3.1 on 27 Sep 2026. Every entry below was checked against the paper itself or its publisher page, except where marked "not checked". The last column is how the journal paper will use the work.

## 1. Closest work: studies of stacked (cascaded) mitigation

These are the papers a reviewer will compare us to first. The paper's related-work section must address each by name.

| Paper | What it does | Base models, datasets | Randomness handling | How it relates to us |
|---|---|---|---|---|
| Ghai, Mishra, Mueller. *Cascaded Debiasing: Studying the Cumulative Effect of Multiple Fairness-Enhancing Interventions.* CIKM 2022. [arXiv:2202.03734](https://arxiv.org/abs/2202.03734) | 60 combinations of 9 AIF360 interventions: OP, DIR (pre); Gerry Fair, Prejudice Remover, EG, Grid Search (in); CEO, Equalized Odds post-processing, Reject Option (post). Finds cascades improve fairness at a utility cost, more stages do not always help, and privileged groups can be harmed. | Logistic regression only. Adult, German, COMPAS, Bank. | 70/30 split, 3 random splits, means reported. No separate validation set is described; interventions are fitted on the training split. No seed analysis. | **Closest prior work; must be cited and differentiated.** Their pre-processing methods transform the data rather than supplying Reweighing's instance weights; their intervention set does not include Reweighing or ADB. This is a different interface question, not a guarantee against implementation defects. We study the case where the hand-off fails silently (instance weights dropped by ADB), use several base learners, fit post-processors on validation data, and separate seed and split variance with 30 seeds, 10 splits and a crossed panel. |
| Hort, Chen, Zhang, Harman, Sarro. *Bias Mitigation for Machine Learning Classifiers: A Comprehensive Survey.* ACM J. Responsible Computing 1(2), 2024. [doi:10.1145/3631326](https://dl.acm.org/doi/10.1145/3631326) | Survey of 341 publications. Sec. 4.4: 70 of them apply several mitigation techniques together; only four combine pre- and post-processing. | n/a | n/a | Motivation: stacking is common, so checking whether stacks compose matters beyond one paper. |
| Chen, Zhang, Sarro, Harman. *A Comprehensive Empirical Study of Bias Mitigation Methods for Machine Learning Classifiers.* ACM TOSEM 32(4), 2023. [doi:10.1145/3583561](https://dl.acm.org/doi/10.1145/3583561) | 17 methods, 8 decision tasks, 11 performance and 4 fairness metrics, Fairea trade-off analysis. Methods reduce performance in 53% of scenarios and improve fairness in 46%. Includes Fairway (a pre + in combination). | LR, SVM, RF (scikit-learn defaults) and four DNNs. Adult, COMPAS, German, Bank, MEPS (AIF360 versions). | 50 runs per method; Mann-Whitney U tests. | Methodological template for SE venues (repeated runs, non-parametric tests). Not about composition of AIF360 stages. |
| Biswas, Rajan. *Fair Preprocessing: Towards Understanding Compositional Fairness of Data Transformers in Machine Learning Pipeline.* ESEC/FSE 2021. [doi:10.1145/3468264.3468536](https://dl.acm.org/doi/10.1145/3468264.3468536) | Causal method to measure the fairness impact of individual preprocessing stages (scalers, imputers, encoders) in real pipelines. | Kaggle pipelines on 5 datasets (not checked in detail). | Not checked. | Cited by the original paper itself (its ref. [10]). Shows stage-level fairness effects matter; we go from data transformers to mitigation stages. |
| Blow, Qian, Gibson, Obiomon, Dong. *Comprehensive Validation on Reweighting Samples for Bias Mitigation via AIF360.* Applied Sciences 14(9):3826, 2024. [doi:10.3390/app14093826](https://doi.org/10.3390/app14093826) | AIF360 Reweighing with five scikit-learn classifiers on Adult and COMPAS. | DT, GNB, k-NN, LR, RF. | Single run. | Reported Adult k-NN metrics are unchanged. That and the ordinary API's lack of sample-weight support raise a routing question, but do not prove an ignored-weight defect without code inspection. See `paper_folder_review.md`. |
| Rashed, Kallich, Eltayeb. *Analyzing Fairness of Classification Machine Learning Model with Structured Dataset.* arXiv:2412.09896, 2024. | Fairlearn, AIF360 and What-If Tool on Adult; methods applied singly and in series (EG then ThresholdOptimizer; Reweighing then equalized-odds post-processing), reported as synergy. | Adult (sex). | Single run. | Another single-run stacking claim; preprint. |
| Dwork, Ilvento. *Fairness Under Composition.* ITCS 2019. [doi:10.4230/LIPIcs.ITCS.2019.33](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ITCS.2019.33) | Theory: classifiers that are fair in isolation need not compose into a fair system. | n/a | n/a | Theoretical backdrop for "do stacked pipelines compose?". Different sense of composition (systems of classifiers), so cite as motivation only. |

## 2. Variance and reliability of fairness results

| Paper | Finding | How it relates to us |
|---|---|---|
| Friedler et al. *A comparative study of fairness-enhancing interventions in machine learning.* FAT* 2019. [doi:10.1145/3287560.3287589](https://dl.acm.org/doi/10.1145/3287560.3287589) | Algorithms run over 10 random train/test splits; fairness measures vary surprisingly across splits, and trade-offs depend on preprocessing. | Our Exp B is the same idea with more metrics and paired comparisons. Cite for split sensitivity and preprocessing sensitivity (Exp D). |
| Qian et al. *Are My Deep Learning Systems Fair? An Empirical Study of Fixed-Seed Training.* NeurIPS 2021. [link](https://proceedings.neurips.cc/paper/2021/hash/fdda6e957f1e5ee2f3b311fe4f145ae1-Abstract.html) | Up to 12.6% fairness variance across identical runs with the same seed; debiasing often increases variance. | Motivates Exp G (same-seed repeatability) and the claim that ADB's variance must be measured, not assumed. |
| Ganesh, Chang, Strobel, Shokri. *On The Impact of Machine Learning Randomness on Group Fairness.* FAccT 2023 (best paper). [doi:10.1145/3593013.3594116](https://doi.org/10.1145/3593013.3594116) | Group fairness metrics vary widely across training runs; data order is the dominant source, acting through under-represented groups. | Direct support for C3. Our NN control (ADB without adversary) separates adversarial instability from ordinary neural-network variance, which their result predicts will be non-trivial. |
| Cooper et al. *Arbitrariness and Social Prediction: The Confounding Role of Variance in Fair Classification.* AAAI 2024. [link](https://ojs.aaai.org/index.php/AAAI/article/view/30203) | Prediction variance across bootstrapped models makes many decisions arbitrary; most benchmarks are close to fair once this is accounted for. | Supports reporting distributions rather than single runs; their self-consistency metric is an optional extra analysis. |
| Ganesh, Gohar, Cheng, Farnadi. *Different Horses for Different Courses: Comparing Bias Mitigation Algorithms in ML.* PMLR 279, 2025. [link](https://proceedings.mlr.press/v279/ganesh25a.html) | Seeds, hyperparameters and feature choices change fairness enough that comparisons in one setting can favour particular algorithms; with tuning, most methods perform comparably. | Main reason our Exp F (ADB tuning check) exists. Also warns against ranking methods from one configuration. |
| Bouthillier et al. *Accounting for Variance in Machine Learning Benchmarks.* MLSys 2021. [pdf](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf) | Separates variance sources (data sampling, initialisation, hyperparameter choice) and recommends randomising them. | Methodological citation for Exp A/B/C design and the variance decomposition. |
| Black, Raghavan, Barocas. *Model Multiplicity: Opportunities, Concerns, and Solutions.* FAccT 2022. (not checked) | Many equally accurate models can differ in individual predictions and fairness. | Framing for why seed-to-seed differences matter for fairness claims. |
| Krco, Laugel, Loubes, Detyniecki. *When mitigating bias is unfair: multiplicity and arbitrariness.* arXiv:2302.07185, 2023. [link](https://arxiv.org/abs/2302.07185) | Methods with similar group metrics change different individuals, and so do repeated runs of the same method. | Supports C3 at the level of individual predictions. Check whether it has since been published. |
| Shrestha, Kafle, Kanan. *An Investigation of Critical Issues in Bias Mitigation Techniques.* WACV 2022. | Re-evaluating 7 deep-learning methods under one protocol: tuning on the test distribution is common, results are hyperparameter-sensitive, minority-group accuracy varies widely. ("Bias" = spurious correlations.) | Precedent for a controlled re-evaluation overturning reported gains; supports validation-only tuning and Exp F. |
| Malhotra, Thulal. *A Comparative Analysis of Bias Mitigation Methods in Machine Learning.* ICRITO 2024. | AIF360 Reweighing, ADB and Reject Option on Adult with LR; 5 repeats; paired tests. Reported p = 0.0313 needs its exact test settings verified. | Five nonzero pairs give minimum exact one-sided p = 1/32 (two-sided 1/16); finite-sample resolution motivates more runs, but does not by itself invalidate that paper. |
| Han et al. *FFB: A Fair Fairness Benchmark for In-Processing Group Fairness Methods.* ICLR 2024. [link](https://proceedings.iclr.cc/paper_files/paper/2024/hash/ead13878cd158f013becb6a559a60364-Abstract-Conference.html) | Large standardized benchmark of in-processing methods. | Shows benchmark scale is covered elsewhere; our contribution is an audit, not a bigger benchmark. |

## 3. Features and the protected attribute

| Paper | Finding | How it relates to us |
|---|---|---|
| Zhang, Harman. *"Ignorance and Prejudice" in Software Fairness.* ICSE 2021. [link](https://conf.researchr.org/details/icse-2021/icse-2021-papers/128/-Ignorance-and-Prejudice-in-Software-Fairness) | Extending the feature set improves fairness (by 38% on average) and accuracy together. | Context for Exp D (protected attribute in or out, encoding). |
| Lipton, McAuley, Chouldechova. *Does mitigating ML's impact disparity require treatment disparity?* NeurIPS 2018. (not checked) | Excluding the protected attribute while mitigating on proxies can be harmful. | Context for the "protected attribute excluded" condition and ThresholdOptimizer's need for the attribute at prediction time. |

## 4. Methods and tools (definitions only)

| Method | Reference |
|---|---|
| Reweighing | Kamiran, Calders. Data preprocessing techniques for classification without discrimination. KAIS 33, 2012. |
| Adversarial Debiasing | Zhang, Lemoine, Mitchell. Mitigating unwanted biases with adversarial learning. AIES 2018. |
| Calibrated Equalized Odds | Pleiss et al. On fairness and calibration. NeurIPS 2017. |
| ThresholdOptimizer | Hardt, Price, Srebro. Equality of opportunity in supervised learning. NeurIPS 2016. |
| ExponentiatedGradient | Agarwal et al. A reductions approach to fair classification. ICML 2018. |
| AIF360 | Bellamy et al. AI Fairness 360. IBM J. Res. Dev. 63(4/5), 2019. |
| Fairlearn | Weerts et al. Fairlearn: Assessing and improving fairness of AI systems. JMLR 24, 2023. |
| Resampling vs reweighting under SGD | An, Ying, Zhu. Why resampling outperforms reweighting for correcting sampling bias with stochastic gradients. ICLR 2021. Motivates weighted vs uniform resampling (D17) and explicit sampler/loss semantics; not proof of equivalence or guaranteed improvement for these models. |
| Setting-specific SMOTE/fairness evidence | Chakraborty, Majumder, Menzies. Bias in machine learning software: why? how? what to do? ESEC/FSE 2021. |
| Weights ignored by AIF360 in-processing | AIF360 GitHub issue #281 (Reweighing followed by Prejudice Remover). [link](https://github.com/Trusted-AI/AIF360/issues/281) |
| Corrected resampled t-test | Nadeau, Bengio. Inference for the generalization error. Machine Learning 52, 2003. |

## 5. Dataset caveats a reviewer may raise

| Paper | Point | Our response |
|---|---|---|
| Ding, Hardt, Miller, Schmidt. *Retiring Adult: New Datasets for Fair Machine Learning.* NeurIPS 2021. | Adult has known problems as a fairness benchmark (income threshold, age of the data). | We keep Adult because the original paper used it; the paper states the limitation and does not generalise to deployment. |

## 6. The gap, in one paragraph (for the paper's introduction)

Stacking pre-, in- and post-processing methods is common (Hort et al. 2024), and one large study has measured the cumulative effect of cascades (Ghai et al. 2022). Separately, fairness metrics are known to vary with seeds, splits and hyperparameters (Friedler et al. 2019; Qian et al. 2021; Ganesh et al. 2023, 2025; Cooper et al. 2024). Within the reviewed set, our proposed distinction is a combined audit of executable stage interfaces, reconstruction of this particular published framework, and separately controlled training, split and prediction randomness. The pinned AIF360 ADB implementation ignores instance weights, but the original authors' exact integration remains unknown. Unchanged k-NN aggregate metrics in Blow et al. (2024) raise a separate question and cannot establish a second ignored-weight defect. Keep novelty bounded to this contribution until the final literature update.

To check before writing: search once more (Google Scholar, "cascaded" / "stacked" / "sequential" bias mitigation, 2023 to 2026) for anything newer than Ghai et al. that audits stage hand-offs.
