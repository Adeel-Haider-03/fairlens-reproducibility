# Dataset provenance and preparation verification

Verified on 2026-11-16 after the user confirmed approval of D8–D19. All four
historical CSVs were reconstructed **byte for byte from authoritative public
sources**, and all four reconstructed SHA-256 digests match the dataset backup.
No model was fitted and no historical CSV or cached result was changed.

## Commands and artifacts

From the project root, using the validated research Python environment:

```powershell
backend/venv/Scripts/python.exe -m research.prepare_data --verify-only
backend/venv/Scripts/python.exe -m unittest discover -s tests -p test_data.py -v
```

Fresh acquisition and preparation:

```powershell
backend/venv/Scripts/python.exe -m research.prepare_data --download --reconstruct
```

`--download` acquires hash-pinned files into ignored `data/sources/`;
`--reconstruct` creates missing historical CSVs in `data/raw/`. Existing files
with different contents cause an explicit error and are never overwritten.
`--verify-only` uses existing local sources, performs no acquisition, and writes
an audit report. Optional arguments: `--root PATH`, repeated `--dataset ID`, and
`--output PATH`. The default report is ignored `data/prepared/audit.json`.

Definitions live in `research/configs/datasets/{adult,compas,german,taiwan}.yaml`.
They use JSON syntax, valid YAML 1.2, so the loader requires no YAML parser.
`research/data.py` returns separate predictors, favorable labels, binary groups,
stable sample IDs, declared identity blocks, and provenance metadata.

The nine dataset tests passed. The offline integration test constructed all four
raw files in a fresh temporary directory containing only source files and specs,
then loaded each dataset and checked the historical byte hashes. It copied no raw
CSV or cached configuration into that temporary directory. Tests also cover the
German age boundary and source misalignment, altered source bytes, missing
labels/groups, unknown label/group values, duplicate handling and refusal to
overwrite changed files. This validates dataset reconstruction; it is not the
later full environment/training reproduction gate.

## Source-to-local transformations

| Dataset | Rows verified | Non-group predictors | Exact historical reconstruction |
|---|---:|---:|---|
| Adult | 48,842 | 13 | Join `adult.data` then `adult.test`; use local underscore names; strip the final period from test labels; convert `?` to empty CSV fields; CRLF line endings |
| COMPAS | 7,214 | 8 | Preserve all source rows and columns; reproduce float serialization of three nullable numeric columns; CRLF line endings |
| German | 1,000 | 19 | Preserve source order; map source credit `1/2` to local `0/1`; derive legacy `age_binary` with `age>=25`; omit original age; CRLF line endings |
| Taiwan | 30,000 | 22 | Rename UCI `X1`–`X23`, `Y` to named local columns; preserve ID and every cell; UTF-8 BOM and CRLF line endings |

Adult comes from the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult).
Income above $50K is favorable; White is the reference group and the other
recorded races form the comparison group. All original rows are retained. The
source missing markers account for 2,799 workclass, 2,809 occupation and 857
native-country values. They remain missing in the returned predictors until a
training-only imputer is fitted. The Adult source is distributed by UCI under
CC BY 4.0.

COMPAS comes from [ProPublica's published source repository](https://github.com/propublica/compas-analysis),
specifically `compas-scores-two-years.csv`. The local file agrees on every cell
after formatting `days_b_screening_arrest`, `c_days_from_compas` and
`r_days_from_arrest` as floats where nonempty. The research task maps
`two_year_recid=0` to favorable and Caucasian to reference. The loader retains the
eight cached historical predictors and excludes identifiers, outcome fields, scores,
dates and the second priors-count field. Both age predictors use age after screening.
The source also lacks both incident dates for 22 rows, which prevents verifying
the timing of their charge-degree predictor. The study retains the FYP's 7,214-row
cohort. See the [COMPAS specification erratum](#compas-specification-erratum-v1).
No explicit dataset licence was found in the repository;
the tooling downloads from the publisher and does not bundle these records for
redistribution. Release permissions remain a release-stage check.

Taiwan comes from [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
The official dataset metadata identifies
`https://archive.ics.uci.edu/static/public/350/data.csv` as its data resource.
All 30,000 rows and 25 columns match after header renaming. The documented
response is `1=default`, `0=no default`; `0` is favorable. Source SEX `1=male`
is reference, `2=female` comparison. UCI lists CC BY 4.0. EDUCATION and MARRIAGE
are categorical, including observed codes not described in the short source
dictionary (education 0/5/6 and marriage 0); they are retained as separate
categories. The six repayment-status fields retain their numerical values.
UCI documents −1 as paying duly and 1 as a one-month delay. The numeric ordering
places the undocumented −2 below −1 and the undocumented 0 between −1 and 1.
The dictionary supplies no payment behavior for either undocumented code.
No predictor or target/group missingness was observed.

## COMPAS specification erratum v1

**4 December 2026.** This erratum supersedes the phrase “eight cached
assessment-time predictors” in the second `exclusion_notes` entry of the
hash-bound COMPAS specification (SHA-256
`a9713aee3a47aecfd85c8a0451c908eaea738182c4adbf7557b768e12c9a9161`).
The correct description is **eight cached historical predictors**. [Bound COMPAS specification](../../research/configs/datasets/compas.yaml)

For all 7,214 records, `age` equals completed calendar years from `dob` to
19 April 2016. For any reference date, subtract the birth year from the reference
year, then subtract one if the birthday falls after that date in the calendar
year. Applying this calculation to each `compas_screening_date` gives differences
of one, two, three and four years in 336, 2,743, 3,845 and 290 records,
respectively. The recorded `age_cat` uses cut points of 25 and 45, with age 45
in the highest category. Using age at screening would move 1,097 rows to a
different category. The agreement identifies a common reference date. The
source file alone cannot establish when the publisher computed the field.

The primary replication uses the archived age values. D21 filters test rows by
screening date when re-scoring the same fitted systems, so the age fields retain
their historical meaning in both evaluations. [D21 in the analysis plan](../../research/analysis_plan.md#9-compas-cohort-d21)

## German mapping: full evidence, not inference from counts

[UCI German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
defines source class `1=good`, `2=bad` and attribute 13 as age. It lists CC BY 4.0.
The original `german.data` was acquired and hash-pinned. Comparing every value of
the 19 retained non-age features gives equality for all 1,000 rows in original
order, and all 1,000 feature tuples are unique. This establishes an unambiguous
row alignment for recovering the missing raw age.

For every aligned row:

- Local `credit_risk = source_credit - 1`: local `0` means good, `1` means bad.
  Controlled favorable labels are therefore `1 - local_credit_risk`.
- Legacy `age_binary` is exactly `age >=25`, with 851 reference and 149 comparison
  rows. For integer ages this is also equivalent to `age >24`; the equality
  check establishes the grouping, not the historical code's spelling.
- The approved controlled grouping is `age >25`, matching the
  [AIF360 0.6.1 GermanDataset convention](https://raw.githubusercontent.com/Trusted-AI/AIF360/v0.6.1/aif360/datasets/german_dataset.py).
  It yields 810 reference and 190 comparison rows. The 41 age-25 records move to
  the comparison group.

The loader requires the original source, verifies its hash and checks alignment
before deriving the controlled group. It never substitutes the legacy binary
column for a missing source age. Neither raw age nor legacy age_binary appears
in predictive features. The selected binary group is added downstream only when
the experiment includes the protected feature.

## Corrected counts and identity handling

`A=1` denotes the reference group and `Y=1` the favorable outcome.

| Dataset | A0/Y0 | A0/Y1 | A1/Y0 | A1/Y1 |
|---|---:|---:|---:|---:|
| Adult | 6,000 | 1,080 | 31,155 | 10,607 |
| COMPAS | 2,285 | 2,475 | 966 | 1,488 |
| German (>25) | 80 | 110 | 220 | 590 |
| Taiwan | 3,763 | 14,349 | 2,873 | 9,015 |

All four retained their full row counts: zero missing target/group rows.
The general preparation rule drops missing labels or groups, records their
sample IDs, and never imputes them. Unexpected nonmissing label/group values
fail explicitly. Predictor missingness remains available for train-only fitting.

Adult has 52 repeated complete-record rows; identical complete observed records
receive one conservative duplicate block. This does not establish that they are
the same person. COMPAS source `id` and Taiwan source `ID` are unique and form
their identity blocks. Taiwan has 35 repeated records when ID is excluded;
distinct source IDs remain separate. German uses its uniquely aligned source
row. Predictive-feature coincidence alone does not merge people.

## Pinned hashes

| Source artifact | SHA-256 |
|---|---|
| adult.data | `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d` |
| adult.test | `a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05` |
| compas-scores-two-years.csv | `c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d` |
| german.data | `b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871` |
| taiwan-uci.csv | `45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0` |

The specs also pin the four historical output hashes from
`data/raw/SHA256SUMS.txt`. Adult acquisition uses the smaller official UCI ZIP
whose digest is recorded separately, then verifies each extracted file before
writing it. No archive paths are extracted wholesale.

This closes the source-mapping uncertainty behind F08 for the new dataset
boundary and establishes reproducible dataset preparation for F14. The legacy
dashboard still uses its historical behavior, and the other experimental
correctness gates remain independent work. The protocol is not yet frozen.
