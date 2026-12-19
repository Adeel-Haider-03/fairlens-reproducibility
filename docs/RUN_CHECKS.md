# Check the reported means from individual runs

From the repository root, run the following commands with the interpreter from the [reproduction guide](REPRODUCE.md). The checks use the standard library and the files in this repository. They require no datasets or private predictions.

```powershell
& $python -B -m scripts.run_results
if ($LASTEXITCODE -ne 0) { throw 'Run inventory verification failed' }
& $python -B -m scripts.run_checks
if ($LASTEXITCODE -ne 0) { throw 'Run calculations differ from the published reports' }
```

The [inventory verifier](../scripts/run_results.py) checks the released stage files. The [calculation checker](../scripts/run_checks.py) reads [controlled.tsv.gz](../paper/runs/controlled.tsv.gz) and joins prediction records to the saved input references in the [A and B reports](../paper/README.md). It checks the fit and prediction run IDs, node IDs, dataset, system, experiment membership, seeds, repetition and completion status. Using IDs matters because several calibrated equalized odds (CEO) rules share the same system label.

## Expected results

The checker identifies **4,368 distinct prediction records** across Adult, COMPAS, German Credit and Taiwan Credit. It uses 4,310 successful predictions. The remaining 58 were blocked by numerical fit failures and have no score. The counts cover the C1–C6 comparisons only. A and B share split seed 2000 at training seed 1000. That run contributes to each design's own estimate and appears once in the distinct record count.

For each dataset and design, the check covers **28 systems and 31 paired comparisons**. It recalculates the mean test accuracy, balanced accuracy, AUROC, average precision and F1 score. For each comparison it computes the left system's score minus the right system's score on every mutually available assignment, then averages those differences. Experiment A uses 30 training seeds. Experiment B uses ten splits. The check compares every B split value, including missing values, and compares reported means and effects with an absolute tolerance of 10⁻¹².

| Adult test accuracy | Experiment A | Experiment B |
| --- | ---: | ---: |
| Adversarial debiasing (ADB) | 85.17% | 85.68% |
| CEO after ADB | 84.79% | 85.27% |

The checker compares the Adult results with entries RQ1-09 and RQ1-03 in the [claim register](../paper/claim_evidence.csv). The [Table II source records](../paper/tables/experiment-t2-sources.tsv) give a range of **96.20% to 97.01%** for Adult reweighing followed by ADB across four model families. Neither controlled design recovered that range. The discrepancy does not establish leakage or any other cause.

## Limits

The public scores summarize each test partition. These calculations do not rebuild people’s predictions, subgroup fairness gaps, policy comparisons, bootstrap intervals or the fitted models. Experiment A reports summary values, so the check compares means, valid counts, matched seeds and paired effects. Experiment B additionally exposes the per-split values. See the [publication record](PUBLICATION.md) for the underlying evidence and its limits.
