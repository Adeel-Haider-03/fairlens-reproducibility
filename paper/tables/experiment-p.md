# T4 · How much can predictions change with the model held fixed?

[All systems in one figure](../figures/experiment-p-spread.png) · [BA and gap by seed](experiment-p-primary.tsv) · [Event counts and intervals](experiment-p-events.tsv) · [Paired differences](experiment-p-differences.tsv) · [Registered design](../../research/analysis_plan.md#6-procedures-by-experiment)

**On Adult Census, threshold optimization after reweighted logistic regression improved balanced accuracy on all 30 seeds but narrowed the equalized-odds gap on only 15.** Seed 3000, used for Experiments A and B, was one of those 15. A single set of decisions would miss this variation.

Experiment P holds the split (s0, seed 2000), training seed (1000), fitted states and test rows fixed. Only the prediction seed changes, from 3000 through 3029. The first seed is also the shared observation in Experiments A and B. Each dataset has 14 requested fits and six fixed comparators. No validation guard is used.

B and RW denote baseline and reweighted training. LR is logistic regression, RF a random forest, NN the neural control and ADB adversarial debiasing. EG denotes Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent.

## Spread across prediction seeds

Balanced accuracy (BA) and the equalized-odds gap (EO gap) are percentages. The gap is the larger absolute difference in group true-positive or false-positive rates. Higher BA and a smaller gap are preferable under the study criteria. Sample standard deviations (SDs) are in percentage points. Ranges show the smallest and largest observed values. Brackets on means show pointwise 95% percentile intervals from 10,000 draws of prediction seeds with replacement (NumPy PCG64, seed 4000). They condition on the successful fit and test sample and exclude training and split variation.

The table shows the system with the largest observed gap SD in each dataset. These are descriptive extremes among the tested fits. The intervals have no adjustment for selecting these examples.

| Dataset | System | Mean BA | BA SD | BA range | Mean EO gap | Gap SD | Gap range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-p.md) | TO(ADB) | 57.17 [56.84, 57.56] | 1.02 | 55.95–60.36 | 19.13 [16.97, 21.04] | 5.76 | 5.08–25.00 |
| [COMPAS](compas-p.md) | CEO(B-LR) | 64.30 [64.17, 64.42] | 0.37 | 63.42–65.12 | 30.44 [29.76, 31.15] | 1.98 | 27.42–35.15 |
| [Taiwan Credit](taiwan-p.md) | CEO(B-RF) | 62.84 [62.75, 62.93] | 0.25 | 62.41–63.52 | 15.49 [15.15, 15.81] | 0.93 | 13.07–17.06 |
| [Adult Census](adult-p.md) | CEO(B-RF) | 76.85 [76.80, 76.89] | 0.12 | 76.59–77.05 | 37.84 [36.95, 38.77] | 2.61 | 33.65–43.83 |

On German Credit, TO(ADB) had one vector of decision probabilities. Its 30 seeds produced 27 different decision vectors, and 23 of 200 test rows changed labels at least once. The largest BA SD in Experiment P was 1.53 points for German CEO(RW-LR).

## How often did the conclusion change?

**Joint improvement** requires a strictly smaller gap and at most two percentage points of BA loss. **Recall loss** means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Each cell shows events / evaluable seeds, the percentage and a pointwise 95% Wilson interval. A dash means no evaluable trial. A dagger (†) marks partial coverage. Fixed outcomes show the single guaranteed value and the number of checks, without a Wilson interval.

The last two columns count comparisons in which the event occurred on some seeds and was absent on others. Systems share observations, parents and seeds. The comparisons are dependent.

| Dataset | Evaluable comparisons | Joint outcome varied | Recall outcome varied |
| --- | ---: | ---: | ---: |
| [German Credit](german-p.md) | 20 | 9 | 7 |
| [COMPAS](compas-p.md) | 22 | 11 | 2 |
| [Taiwan Credit](taiwan-p.md) | 22 | 1 | 2 |
| [Adult Census](adult-p.md) | 22 | 1 | 0 |
| **Total** | 86 | 22 | 11 |

Two examples show why both criteria matter. On Adult Census, TO(RW-LR) raised BA by 1.13 to 1.63 points relative to its parent, while the gap difference ranged from −1.24 to +3.80 points. On Taiwan Credit, TO(RW-RF) met the joint criterion on every seed. On 23 of those same seeds, group 0 recall fell by more than two points.

| Dataset | System | Fixed parent | Joint improvement | Recall loss |
| --- | --- | --- | ---: | ---: |
| Adult Census | TO(RW-LR) | RW-LR | 15/30 · 50.0% [33.2, 66.8] | 0/30 · 0.0% [0.0, 11.4] |
| Taiwan Credit | TO(RW-RF) | RW-RF | 30/30 · 100.0% [88.6, 100.0] | 23/30 · 76.7% [59.1, 88.2] |

## Identical outputs and fixed events

Four fits produced identical decisions across all 30 seeds. These were EG-RF on German Credit, Taiwan Credit and Adult Census, and EG-LR on Taiwan Credit. They have zero observed spread. Within each of the 1,650 completed runs, each label appeared on at least 2% of test rows.

The frozen rules compare a uniform draw with the score (EG and TO) or the mixing rate (CEO), including equality. A draw of zero is allowed. Evaluating both ends of the draw range gives lower and upper labels for each row. These yield conservative bounds on confusion counts, recall, BA and gap. An event is labelled fixed only when its value follows from those bounds for every draw. An inconclusive bound leaves seed sensitivity unresolved, even if all 30 decision vectors agree.

For 23 comparisons the bounds rule out recall loss. For example, on German Credit the frozen CEO rule for RW-LR can only preserve or raise the recall of each group relative to that parent. The dataset tables identify all such cases.

## Coverage and downloads

Each dataset page gives all 14 systems and 22 comparisons. EG uses its fixed baseline and reweighted comparators. CEO and TO each use their actual fixed parent and are paired with one another by prediction seed on that parent. Each of the six comparators per dataset contributes just one saved prediction. The counts below exclude those comparator runs.

| Full results | Successful fits | Completed requests | Blocked | Paired seeds | 80 endpoints |
| --- | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-p.md) | 13/14 | 390/420 | 30 | 600/660 | [TSV](german-p-endpoints.tsv) |
| [COMPAS](compas-p.md) | 14/14 | 420/420 | 0 | 660/660 | [TSV](compas-p-endpoints.tsv) |
| [Taiwan Credit](taiwan-p.md) | 14/14 | 420/420 | 0 | 660/660 | [TSV](taiwan-p-endpoints.tsv) |
| [Adult Census](adult-p.md) | 14/14 | 420/420 | 0 | 660/660 | [TSV](adult-p-endpoints.tsv) |

German CEO(B-RF) failed once because its fitted mixing probability exceeded one. This blocked 30 predictions and left two comparisons unavailable. All attempted predictions succeeded. No event rate or interval is reported for an empty denominator.

The supplements distinguish blocked predictions from undefined metrics. On German Credit, group 1 adverse-class precision was defined for 18 CEO(ADB) seeds and 16 CEO(RW-RF) seeds. Neither had a fully defined bootstrap draw. EG and TO emit decision probabilities, so outcome Brier scores are unavailable for these systems.

## Reproduction

Run in the reference environment from the repository root with the saved campaign, A reliability reports and B results in place. The first command verifies the attempts, replays predictions on both saved partitions and checks the shared cell before reusing a matching report. Add `--recompute` for fresh bootstrap calculations.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_p
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_p
```
