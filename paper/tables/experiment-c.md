# Experiment C · data splits and training seeds

[Registered design](../../research/analysis_plan.md#6-procedures-by-experiment) · [Full matrices](experiment-c-matrices.tsv) · [Variance components and spreads](experiment-c-components.tsv)

Each dataset uses ten partitions (s0–s9, split seeds 2000–2009) crossed with the same ten training seeds (m0–m9, seeds 1000–1009). Prediction seed 3000, one-hot encoding and access to the protected attribute are fixed. Each contrast subtracts the second system from the first in the same cell. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system.

These estimates are exploratory. Each factor has only ten levels, the test sets overlap and each cell has one realization. The residual combines **interaction plus remaining implementation variation**. Their separate contributions cannot be identified. The cells share splits and seeds, so there is no independent-trials interval for the grid. Experiments A and B supply overlap checks only.

**Figure 3** · [Reweighing in random forests](../figures/experiment-c-c1-rf.png) · [Adversarial debiasing](../figures/experiment-c-c2.png) · [Variance components for all systems and differences](../figures/experiment-c-components.png)

| Dataset | System outputs | Paired differences | Complete endpoint matrices | Failed fits | Blocked predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-c.md) | 1,507/1,700 | 1,014/1,400 | 38/62 | 193 | 193 |
| [COMPAS](compas-c.md) | 1,700/1,700 | 1,400/1,400 | 62/62 | 0 | 0 |
| [Taiwan Credit](taiwan-c.md) | 1,700/1,700 | 1,400/1,400 | 62/62 | 0 | 0 |
| [Adult Census](adult-c.md) | 1,700/1,700 | 1,400/1,400 | 62/62 | 0 | 0 |

Each dataset page includes all 17 systems and 14 paired comparisons. Of 248 endpoint matrices, 24 had missing cells and receive descriptive summaries only. All affected matrices involved strict calibrated equalized odds on German Credit. Failed fits by parent were B-RF (70), RW-RF (66), NN (24), ADB (33). A failed fit can affect more than one paired comparison.

## What changed across training seeds?

**COMPAS.** For adversarial debiasing versus the neural control, the mean BA difference across splits was +0.06 points at m0, the training seed used in Experiment B. Across all ten training seeds the mean was **−2.24 points**. Seed-specific means ranged from −9.37 to +0.09 points for BA and −16.75 to +21.95 points for the EO gap. The seed component was the largest of the three estimated variance components for both differences.

On the same dataset the reweighted forest narrowed the EO gap on average in all ten splits. It met the joint-improvement criterion in 99/100 cells. At least one group's recall still fell by more than two points in 70/100 cells. The criterion limits BA loss to two points and requires a narrower gap.

**German Credit.** Reweighing changed the forest's mean BA by +1.60 points at m0 and +0.20 points across the grid. The residual was the largest component of both forest differences on all four datasets. The change associated with a training seed can therefore depend on the split. The residual also includes any remaining implementation variation.

For each comparison below, the split range spans the ten means over seeds. The seed range spans the ten means over splits. All changes are in percentage points. The final three columns show variance components in squared percentage points (pp²). Negative estimates are followed by their zero-truncated values.

### C1 · Reweighted forest − baseline forest

| Dataset | Endpoint | Grid mean | Split range | Seed range | Median SD within split | Split pp² | Seed pp² | Residual pp² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| German Credit | BA | +0.20 | −0.76 to +1.05 | −1.90 to +1.60 | 2.28 | −0.148 → 0 | 0.744 | 4.950 |
| German Credit | EO gap | −1.67 | −7.61 to +1.61 | −5.09 to +1.02 | 6.68 | 1.283 | −2.345 → 0 | 58.314 |
| COMPAS | BA | −0.17 | −0.71 to +0.49 | −0.39 to +0.14 | 0.49 | 0.110 | 0.009 | 0.250 |
| COMPAS | EO gap | −4.57 | −7.10 to −2.85 | −5.36 to −3.24 | 1.65 | 1.603 | 0.099 | 2.901 |
| Taiwan Credit | BA | +0.02 | −0.20 to +0.20 | −0.12 to +0.16 | 0.34 | 0.008 | −0.00161 → 0 | 0.118 |
| Taiwan Credit | EO gap | −0.44 | −1.34 to +0.17 | −0.87 to +0.35 | 0.92 | 0.142 | 0.046 | 1.215 |
| Adult Census | BA | +0.02 | −0.09 to +0.16 | −0.05 to +0.12 | 0.22 | 0.000683 | −0.0019 → 0 | 0.048 |
| Adult Census | EO gap | −0.24 | −1.49 to +0.29 | −0.65 to +0.43 | 0.65 | 0.319 | 0.020 | 1.105 |

### C2 · Adversarial debiasing − neural control

| Dataset | Endpoint | Grid mean | Split range | Seed range | Median SD within split | Split pp² | Seed pp² | Residual pp² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| German Credit | BA | −1.46 | −2.94 to +1.12 | −11.06 to +1.94 | 4.62 | 1.589 | 15.742 | 5.449 |
| German Credit | EO gap | +12.19 | +2.80 to +21.23 | −5.69 to +45.31 | 19.69 | 22.428 | 304.431 | 103.825 |
| COMPAS | BA | −2.24 | −2.78 to −1.69 | −9.37 to +0.09 | 3.19 | 0.038 | 10.287 | 0.686 |
| COMPAS | EO gap | −1.60 | −5.35 to +1.60 | −16.75 to +21.95 | 13.41 | 2.392 | 165.531 | 20.543 |
| Taiwan Credit | BA | −0.04 | −0.19 to +0.10 | −0.25 to +0.26 | 0.30 | −0.000301 → 0 | 0.010 | 0.107 |
| Taiwan Credit | EO gap | +1.27 | −1.93 to +4.42 | −1.76 to +6.14 | 4.00 | 3.901 | 4.587 | 13.130 |
| Adult Census | BA | −1.04 | −1.47 to −0.59 | −1.41 to −0.53 | 0.48 | 0.055 | 0.030 | 0.257 |
| Adult Census | EO gap | +5.49 | −3.63 to +15.55 | −2.68 to +8.63 | 3.86 | 33.130 | 8.995 | 7.259 |

## Calculation and interpretation

B-RF and RW-RF are the baseline and reweighted random forests. ADB is adversarial debiasing, NN its neural-network control and EG-LR the Exponentiated Gradient reduction with a logistic oracle. CEO and TO denote calibrated equalized odds and threshold optimization on the indicated parent. Guard[t] chooses CEO(ADB) or RW-RF using validation data and a group support threshold of t.

For a complete grid the balanced two-way method of moments estimates a random intercept for each factor. Subtract the residual mean square from the corresponding factor mean square, then divide by the ten levels of the other factor. The residual component is the residual mean square. The degrees of freedom are 9 for splits, 9 for seeds and 81 for the residual. The inputs use exact fractions from the registered evaluator's confusion counts.

The raw calculation yielded 61 negative component estimates. Sampling variation can produce negative estimates with only ten observed levels. Both the raw estimates and a separate version truncated at zero are provided. No cells were filled in. Quantities based on available observations in an incomplete grid can reflect which runs completed.

The matrix file contains ten rows per endpoint matrix. The component file includes the observed spread of split means, seed means and within-split SDs. Both files use proportions and their differences on the original scale. Multiply by 100 for percentage points and by 10,000 for variance in pp². An empty numeric field marks an unavailable value. The per-dataset JSON records the source checksums, reasons, split summaries and event denominators.

## Reproduction

Run from the project root on laptop A with the campaign outputs and the linked A and B reports present. The first command verifies the saved attempts and shared cells. The second reads the linked C evidence and produces the three figures. Add `--all-matrices` to the second command to draw each system and comparison.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_c
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_c
```
