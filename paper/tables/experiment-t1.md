# Table T1 · Cohorts, group definitions and split support

All **87,056 source rows** had a recorded outcome and group, so the four controlled cohorts had zero exclusions. Imputation for missing predictors used training data only.

[Cohort counts](experiment-t1.tsv) · [All 120 partitions with split IDs and checksums](experiment-t1-splits.tsv) · [Aggregate evidence and source hashes](experiment-t1-d2491322f14101b3.json)

## Who is counted

A1 denotes the reference group and A0 the comparison group. The favorable outcome is y1. It corresponds to income above $50,000 on Adult and local target code 0 on all three risk datasets. The four count columns show the joint distribution before splitting.

| Source | Source rows | Retained | Favorable outcome (y1) | Reference (A1) | A0 y0 | A0 y1 | A1 y0 | A1 y1 |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| [Adult Census](https://archive.ics.uci.edu/dataset/2/adult) | 48,842 | 48,842 | income above $50K | White | 6,000 | 1,080 | 31,155 | 10,607 |
| [COMPAS](https://github.com/propublica/compas-analysis) | 7,214 | 7,214 | no recorded two-year recidivism | Caucasian | 2,285 | 2,475 | 966 | 1,488 |
| [German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) | 1,000 | 1,000 | good credit risk (UCI source class 1, local class 0) | age > 25 from aligned UCI source | 80 | 110 | 220 | 590 |
| [Taiwan Credit](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 30,000 | 30,000 | no default next month | SEX=1 (male in UCI source coding) | 3,763 | 14,349 | 2,873 | 9,015 |

Adult pools Amer-Indian-Eskimo (470), Asian-Pac-Islander (1,519), Black (4,685), Other (406) in A0. COMPAS pools African-American (3,696), Asian (32), Hispanic (637), Native American (18), Other (377). These source categories can have different outcomes within each pool. The binary gaps cannot describe differences between the pooled categories. German A0 covers ages ≤25 and Taiwan A0 is SEX=2 (female in the source).

## Support across ten splits per dataset

Each split targets 60% training, 20% validation and 20% test, stratified by group and outcome. Entries give the observed size or range across seeds 2000–2009. The minimum column gives the smallest group-by-outcome cell for each partition. Test overlap counts rows shared by two test sets across the 45 pairs of splits within each dataset.

| Dataset | Training | Validation | Test | Minimum cell, train / validation / test | Test overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adult Census | 29,304–29,305 | 9,768–9,769 | 9,768–9,769 | 648 / 216 / 216 | 1,889–2,044 |
| COMPAS | 4,328 | 1,443 | 1,443 | 579 / 193 / 193 | 262–320 |
| German Credit | 600 | 200 | 200 | 48 / 16 / 16 | 31–49 |
| Taiwan Credit | 18,000 | 6,000 | 6,000 | 1,724 / 574 / 575 | 1,150–1,260 |

All 480 cells contained observations. Each row appeared exactly once within each split. No declared identity block crossed partitions. The ten test sets overlap, so results across splits describe partition variability within each dataset.

**German Credit has only 38 validation rows aged 25 or younger in every split.** This forces fallback at thresholds 50 and 100 under the [validation guard](experiment-a-c7.md).

## Identity and coding limitations

**German Credit.** The 19 non-age fields uniquely aligned every row to the UCI file. UCI class 1 maps to local `credit_risk=0` and favorable y1. Changing the historical age ≥25 rule to age >25 moves 41 rows from A1 to A0, including 22 good risks. A1 falls from 851 to 810. The features retain personal status and sex. Raw age and the historical binary flag are excluded.

**Adult Census.** The pooled source files contain 49 repeated blocks (46 pairs and 3 triples). Their 101 rows include 52 extra copies. Matching uses every recorded field, including missingness. There is no verified person identifier. Five grouped folds keep these blocks intact, with three folds for training and one each for validation and test. The other datasets use two stratified shuffles.

Adult has 3,620 rows with missing predictors. The missing values include 2,799 for workclass, 2,809 for occupation and 857 for native country. The predictors include sex and the survey weight `fnlwgt`. Each row contributes equally to the reported cohort counts.

**Taiwan Credit.** Distinct source IDs define distinct blocks. Of 35 pairs matching on every other field, including outcome, 16–25 straddle partitions per split. Of 52 groups matching on predictors and sex, 21 contain different outcomes. ID is excluded from predictors.

Taiwan education codes 0, 5 and 6 and marriage code 0 remain separate categories. The six repayment fields retain the numerical order −2 < −1 < 0. UCI gives no meaning for −2 or 0 in its short dictionary. `PAY_0` contains 2,759 and 14,737 such entries, respectively.

## COMPAS and the screening-date sensitivity

The primary analysis uses all 7,214 unique source IDs. Among 6,216 screenings through 1 April 2014, 2,253 carry `two_year_recid=1` (y0). All 998 later screenings carry that label. [Barenstein (2019)](https://arxiv.org/pdf/1906.04711) attributes this pattern to different follow-up selection for people with and without recorded recidivism.

The eight historical predictors include age and its category. Every recorded age matches completed years on 19 April 2016, one to four years above age at screening. The extraction date is unknown. Using age at screening would change 1,097 age categories. Both incident dates are absent for 22 rows, leaving charge timing uncertain. For 46 recorded recidivists the recorded reoffence date lies more than 730 days after screening. Identifiers, assessment scores and outcome fields were excluded from the predictors.

[D21](compas-d21.md) kept 1,226–1,263 test rows per split through the cutoff. The same fitted models, historical age fields, training and validation rows, postprocessors and guard decisions were used. Both evaluations describe retrospective benchmark performance. Neither estimates performance at screening or the effect of training on an earlier cohort.

## Verification

The [source audit and COMPAS erratum](../../docs/phase0/dataset_verification.md), [dataset specifications](../../research/configs/datasets/README.md) and [independent review](../../docs/phase2/independent_data_review_protocol-v1.json) define the inputs. The split export gives counts before resampling. Its D21 columns apply only to COMPAS test rows. Individual records and row IDs remain local.

Run `python -B -m scripts.experiment_t1` in the reference environment to recheck the source files, the two signed audit files and the 40 campaign manifests. To render the tables from the linked aggregate evidence alone, add `--from-report` followed by the JSON path.
