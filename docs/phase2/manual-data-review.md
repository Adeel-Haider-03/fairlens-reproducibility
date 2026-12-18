# Independent student review of the four study datasets

Complete this worksheet before protocol freeze. One student independent of the original mappings can review all four datasets on laptop A. Compare the evidence with the linked source files and enter your own decisions. The source observations for COMPAS and Taiwan were corrected on 4 December 2026. [Project review requirement](../../PLAN.md#11-milestones-owners-and-acceptance-gates)

| Reviewer information | Your entry |
|---|---|
| Name and role | |
| Review date and time, including time zone | |
| Which parts of the reviewed work did you author, if any? | |
| Independent of the dataset mappings (yes/no) | |
| Machine label and project location | |

## 1. Make a working copy and run the checks

On laptop A, open PowerShell. On another prepared copy, change the first line to its project root. Keep this page open for the source links and fill in the working copy created below. The checked inputs include the four dataset specifications, pinned upstream files, historical CSVs, reviewed campaign manifest and its 40 saved splits. The commands reconstruct historical CSV bytes in memory, check the saved split assignments and run dataset and split tests. They do not train models.

```powershell
Set-Location 'D:\FairLearn'
$python = '.\.venvs\fairlens-reference\Scripts\python.exe'
$reviewDir = Join-Path 'artifacts\manual-checks' ('data-review-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $reviewDir -ErrorAction Stop | Out-Null
Copy-Item 'docs\phase2\manual-data-review.md' (Join-Path $reviewDir 'review.md')

& $python -m research.prepare_data --verify-only --output (Join-Path $reviewDir 'data-audit.json')
if ($LASTEXITCODE -ne 0) { throw 'Dataset audit failed. Record the error in review.md.' }
& $python -m scripts.review_split_inputs --output (Join-Path $reviewDir 'split-audit.json')
if ($LASTEXITCODE -ne 0) { throw 'Saved split check failed. Record the error in review.md.' }
& $python -m unittest discover -s tests -p test_data.py -v 2>&1 | Tee-Object (Join-Path $reviewDir 'data-tests.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dataset tests failed. Record the failing test.' }
& $python -m unittest discover -s tests -p test_splits.py -v 2>&1 | Tee-Object (Join-Path $reviewDir 'split-tests.txt')
if ($LASTEXITCODE -ne 0) { throw 'Split tests failed. Record the failing test.' }
Get-FileHash -Algorithm SHA256 -Path (Join-Path $reviewDir '*-audit.json')
$reviewDir
```

If a fresh copy lacks public source files or historical CSVs, use the following command after setting the variables above. Once it succeeds, resume at the `--verify-only` command. If the reviewed campaign manifest or split files are missing, use laptop A or obtain those exact input files from the project owner. They are local generated files. [Dataset preparation guide](../phase0/dataset_verification.md#commands-and-artifacts)

```powershell
& $python -m research.prepare_data --download --reconstruct --output (Join-Path $reviewDir 'acquisition.json')
if ($LASTEXITCODE -ne 0) { throw 'Public source acquisition or reconstruction failed.' }
```

## 2. Review the source definitions

For each dataset, open the linked source and specification. Compare the upstream field or dictionary entry with the specification’s `target`, `protected`, `feature_columns`, `protected_source_columns` and `entity_policy`. Check the file digests, retained rows, missing values and group-by-outcome counts in your own `data-audit.json`. Enter the source field or passage you used and your observed result in the response table. An automated PASS establishes reproducibility of the implementation. Your decision establishes whether it represents the intended definitions. [Full reconstruction evidence and pinned hashes](../phase0/dataset_verification.md)

| Dataset | Expected evidence to challenge | Primary material |
|---|---|---|
| Adult | The historical cohort appends the original test file to the training file, strips the trailing period from test labels and keeps 48,842 rows. Favorable means income above $50K. White is the reference group. Check 13 non-group predictors, `fnlwgt` as a predictor and the three `?`-coded fields with missing values. Exact complete duplicate records share a split block: 101 rows form 49 groups of identical records, which is 52 copies beyond the first of each group. | [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) · [Adult spec](../../research/configs/datasets/adult.yaml) |
| COMPAS | Verify 7,214 rows, favorable `two_year_recid=0`, Caucasian as the reference group and the source ID as the split identity. Check which of the eight historical predictors were known at screening. For all rows, `age` matches completed age on 19 April 2016 and exceeds age at screening by one to four years. The recorded `age_cat` uses the recorded age, with 45 in the highest category. Both incident-date fields are empty for 22 rows. Of 6,216 people screened on or before 1 April 2014, 2,253 were recorded recidivists. Of the 998 screened later, all 998 were recorded recidivists. The 6,172-row ProPublica filter retains 868 of those later rows. | [ProPublica source](https://github.com/propublica/compas-analysis) · [Barenstein 2019](https://arxiv.org/abs/1906.04711) · [COMPAS spec](../../research/configs/datasets/compas.yaml) · [Specification erratum v1](../phase0/dataset_verification.md#compas-specification-erratum-v1) |
| German Credit | Verify original class 1 = good and 2 = bad. Local 0 means good and maps to favorable 1. In `german_alignment`, look for all 1,000 rows aligned by all 19 non-age features, with 1,000 unique tuples. Legacy age ≥25 gives 851 reference rows. Controlled age >25 gives 810. The same 41 people aged exactly 25 move to comparison. Raw age and legacy age_binary are excluded from the 19 non-group predictors. | [UCI Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) · [AIF360 age convention](https://raw.githubusercontent.com/Trusted-AI/AIF360/v0.6.1/aif360/datasets/german_dataset.py) · [German spec](../../research/configs/datasets/german.yaml) |
| Taiwan Credit | Verify all 30,000 source rows. Favorable is next-month default = 0. Source SEX = 1 (male) is the reference group. Check the 22 non-group predictors and the categorical treatment of education and marriage, including unusual codes. UCI documents −1 as “pay duly” and 1 as a one-month delay. The model uses the observed numerical order, −2 < −1 < 0 < 1. UCI does not define the behavior represented by −2 and 0. Source ID defines the split identity and is excluded from predictors. The 35 groups of coincident non-ID records each retain their distinct IDs. | [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [Taiwan spec](../../research/configs/datasets/taiwan.yaml) |

Expected full-cohort counts follow. `A=1` denotes the reference group and `Y=1` the favorable outcome. All four cohorts have zero missing label/group rows. Look for direct target or protected-variable leakage into the non-group predictors, and confirm how the loader handles missing and unexpected values. [Preparation rules](../../PLAN.md#4-dataset-and-feature-specification) · [Loader](../../research/data.py)

| Cohort | A0/Y0 | A0/Y1 | A1/Y0 | A1/Y1 |
|---|---:|---:|---:|---:|
| Adult | 6,000 | 1,080 | 31,155 | 10,607 |
| COMPAS | 2,285 | 2,475 | 966 | 1,488 |
| German, age >25 | 80 | 110 | 220 | 590 |
| Taiwan | 3,763 | 14,349 | 2,873 | 9,015 |

## 3. Review the split assignments

Open the aggregate split evidence with the following commands. Each line shows train, validation and test row counts for one saved seed. The JSON also contains entity counts and the four recomputed group-by-label counts per partition.

```powershell
$splitReview = Get-Content -Raw (Join-Path $reviewDir 'split-audit.json') | ConvertFrom-Json
$splitReview | Format-List campaign_manifest_id, split_manifests_checked, partitions_checked
foreach ($cohort in $splitReview.datasets.PSObject.Properties) {
    foreach ($split in $cohort.Value) {
        [pscustomobject]@{
            Dataset = $cohort.Name
            Seed = $split.split_seed
            BlockedByEntity = $split.entity_blocking_used
            Train = $split.partitions.train.row_count
            Validation = $split.partitions.validation.row_count
            Test = $split.partitions.test.row_count
        }
    }
}
```

Expect 40 reviewed split files and 120 partitions. Each dataset uses seeds 2000–2009. Check that each seed’s row counts sum to the source cohort and that each partition has observations in all four cells. Adult prioritizes complete-record duplicate blocks, so its 60/20/20 proportions can vary. The other three datasets use joint stratified shuffle with integer rounding. German should have 600/200/200 rows. The checker binds each saved file’s SHA-256 and manifest ID to the reviewed campaign, resolves its stored sample IDs against the source-derived dataset and verifies that rows are exhaustive, partitions disjoint and entities confined to one partition. [Saved-split checker](../../scripts/review_split_inputs.py) · [Split implementation](../../research/splits.py) · [Reviewed campaign file digest](campaign_gate_check_after_legacy_accounting_2026-11-21.json)

## 4. Record and return your decision

Enter **agree**, **dispute** or **unable to verify** for each dataset. Record the source field you checked, your observations, and any discrepancy with the expected values. For an unresolved discrepancy, identify the evidence and what would resolve it.

In the reviewer information table, enter your full name and role, your mapping independence (yes/no), any work you authored, and the review time with its UTC offset (`YYYY-MM-DDTHH:MM:SS±HH:MM`). In the final row sign with your full name and the same local date, in the form `Full name, YYYY-MM-DD`.

| Dataset | Source field or passage checked | Observed counts, mappings and split checks | Decision and discrepancies |
|---|---|---|---|
| Adult | | | |
| COMPAS | | | |
| German Credit | | | |
| Taiwan Credit | | | |

| Review record | Your entry |
|---|---|
| Data audit SHA-256 | |
| Split audit SHA-256 | |
| Tests run, observed outcome and any command errors | |
| Outstanding concerns or limitations | |
| Overall decision (pass / changes required / unable to verify) | |
| Reviewer name and date confirming this decision | |

Return your completed `review.md` and the two aggregate audit JSON files privately to the project owner. Include relevant test output or a redacted error excerpt for a failed check. Keep person-level records, raw COMPAS names and IDs, saved split sample lists, predictions and comparative test results on the working machine. If a failure or unexpected exclusion puts individual IDs into an audit, keep the original locally and return its hash and a redacted excerpt. If a check is unresolved, return the available evidence with that decision.

The project owner can record an explicit independent pass in a versioned gate report, cross-referencing the signed worksheet and audit hashes. The campaign reads `kind=independent_data_review`, `status=passed`, `code_and_config_sha256`, `registry_sha256` and `environment_id`, plus the gate report’s file path and SHA-256 in the ledger. The split audit supplies these identity hashes for the reviewed campaign. Completing the commands alone leaves the human decision open. [Gate evidence checks](../../research/campaign.py)
