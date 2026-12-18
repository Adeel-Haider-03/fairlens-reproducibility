# Historical FairLens source

These three files preserve the implementation from the authors’ [final-year project (FYP)](https://github.com/Adeel-Haider-03/Fairlens). They document the system examined in [Track L](../paper/tables/experiment-t2.md). The controlled experiments use the separate [research package](../research/README.md).

## Provenance

The source revision is [`3d36838fe9c99b507c936658b66c9e04b1bc5c82`](https://github.com/Adeel-Haider-03/Fairlens/tree/3d36838fe9c99b507c936658b66c9e04b1bc5c82/backend). The study records refer to it by the authors’ **local** tag `v1.0-fyp`. Use the commit link to inspect the historical code on GitHub.

| File in this release | Role | Comparison with the FYP commit |
| --- | --- | --- |
| [main.py](main.py) | Iterates over seeds and model families, then aggregates results | Byte-identical |
| [fairness_engine.py](fairness_engine.py) | Preprocesses rows, trains classifiers, postprocesses predictions and applies the validation guard | Same source text after line-ending normalization. The research copy has 921 CRLF endings where the original Git blob uses LF. |
| [_run_adb_subprocess.py](_run_adb_subprocess.py) | Fits AIF360 adversarial debiasing in a separate process | Byte-identical |

The repository’s [Git attributes](../.gitattributes) preserve the released bytes. The [historical workload inventory](../scripts/legacy_accounting.py) records the source revision and the relevant code locations.

## How to inspect the reconstruction

1. Read the [implementation errata](../docs/phase0/errata.md) for differences between project descriptions and the historical code.
2. Follow the [correction sequence](../scripts/legacy_rung_protocol.py) and the [historical comparison](../paper/tables/experiment-t2.md). Corrections accumulate in a fixed order.
3. Inspect the [source comparison export](../paper/tables/experiment-t2-sources.tsv). It distinguishes earlier project means from Table II in the conference paper.

This directory is a source extract. Running the historical application requires additional project files, and the complete reconstruction depends on private records. Use the [public reproduction procedure](../docs/REPRODUCE.md) to check the released results.
