# Experiment configurations

Each JSON file selects one registered experiment. Use it to inspect the design or export the exact stages, seeds, preprocessing settings, model recipes and dependencies for a subset of the study. All eight configurations share the [campaign manifest](../data/prepared/campaign/manifest-0b2a403dd197c243.json) and [environment lock](../research/environments/windows-cp311.lock.txt). The historical experiment also uses the [Track L bindings](../docs/phase2/legacy_bindings_2026-12-13.json).

The [planner](../scripts/experiment_configs.py) runs locally with the Python 3.11 standard library and the repository files. It needs no downloads, datasets, private stores or trained models. **It exports a plan and never runs training.** See the [reproduction guide](../docs/REPRODUCE.md) for the separate commands and prerequisites for reproducing outputs, rebuilding analyses and retraining.

## Check or export a plan

From the repository root, with `$python` set to the Python executable as described in [setup](../docs/REPRODUCE.md), run the following PowerShell commands.

```powershell
& $python -B -m scripts.experiment_configs --check
if ($LASTEXITCODE -ne 0) { throw 'Configuration verification failed' }

# Summarize all of Experiment F without creating files.
& $python -B -m scripts.experiment_configs --config configs/F.json

# Save a single Adult cell of Experiment A.
& $python -B -m scripts.experiment_configs --config configs/A.json --dataset adult --training-seed 1000 --output rebuilt/adult-a.json
if ($LASTEXITCODE -ne 0) { throw 'Plan export failed' }
$plan = Get-Content -Raw rebuilt/adult-a.json | ConvertFrom-Json
$plan.total_by_kind
$plan.nodes | Where-Object { $_.kind -eq 'fit' } | Select-Object -First 1 -ExpandProperty spec
```

Expect **8 configurations covering 33,068 distinct nodes**. The Adult example has 72 targets, including 16 fits, 15 postprocessor fits, 31 predictions and 10 policy decisions. A target is a registered stage or historical task selected for this experiment. The planner adds any prerequisites outside that selection, deduplicates them by node ID and places them before their consumers. It refuses to overwrite an existing file. Inside the checkout, use a fresh JSON filename under `rebuilt/`.

## Choose a configuration

| File | Design | Targets | Additional dependencies for the full file |
| --- | --- | ---: | ---: |
| [A.json](A.json) | 30 training seeds, split seed 2000 | 8,640 | 0 |
| [B.json](B.json) | Ten splits, training seed 1000 | 2,880 | 0 |
| [C.json](C.json) | Ten splits crossed with ten training seeds on selected systems | 12,400 | 0 |
| [D.json](D.json) | Three alternative encoding and protected-attribute conditions across ten splits | 7,320 | 0 |
| [F.json](F.json) | Two training durations and four adversary weights with matched neural controls | 2,080 | 0 |
| [G.json](G.json) | Three repetitions of 244 stage configurations | 732 | 0 |
| [P.json](P.json) | Thirty prediction seeds on each of 56 fixed fits | 1,680 | 104 |
| [L.json](L.json) | 580 historical reconstruction tasks plus 20 Adult D18 balanced baselines | 600 | 0 |

**Do not add the rows.** Several experiments share the same stages. The union is 32,468 controlled stages plus 600 historical tasks. One historical task can contain multiple stages. The [results index](../paper/README.md) reports execution outcomes, including failures. Membership in a plan alone does not imply success.

- **D** covers the three alternatives recorded under D. The paired fourth condition, one-hot encoding with the protected attribute included, comes from [B](B.json). For the representation analysis, inspect both files with the same dataset and split seed.
- **P** applies new prediction seeds to fitted parents and postprocessors. The planner preserves the original fits and their input predictions as prerequisites. No additional training is implied.
- **L** covers the original workflow, seven cumulative corrections and D18. Where two corrections produce identical assignments, the same task can carry two rung names. D18 applies oversampling only to the Adult training set. A D18-only plan includes the corresponding historical baseline for each selected task.

## Select a subset

| Applies to | Filter options |
| --- | --- |
| All files | `--dataset adult`, `compas`, `german` or `taiwan` |
| A through P, excluding L | `--split-seed`, `--training-seed`, `--repeat-id` with integer values from the selected design |
| P only | `--prediction-seed` from 3000 through 3029 |
| L only | `--legacy-seed` from 42 through 46, `--family` from the JSON list, `--rung` from the listed corrections or `d18` |

```powershell
& $python -B -m scripts.experiment_configs --config configs/P.json --dataset compas --prediction-seed 3029 --output rebuilt/compas-p.json
& $python -B -m scripts.experiment_configs --config configs/L.json --family TabNet --legacy-seed 43 --rung d18 --output rebuilt/tabnet-d18.json
```

The P example includes 14 target predictions and 26 prerequisite records. The D18 example includes one target and its one comparator. Each record carries a `role`, `node_id`, `kind`, original `spec` and ordered dependency IDs. For controlled stages, inspect `context` and `split_seed`. For historical tasks, use `historical_binding.seed_roles` for the actual split, model, ADB, prediction or sampler seeds applicable to that task. The legacy seed is an index into these assignments. For example, the original TabNet comparator uses training seed 42 even when the legacy seed is 43.

To save a reusable selection, copy a configuration to a new JSON file and edit only its `select` object. For example, in a copy of A use `"select": {"dataset": "adult", "training_seed": 1000}`. Pass the copy to `--config`. Keys use underscores. Filters combine by intersection. The planner rejects unsupported filters, conflicting values, empty selections, duplicate JSON keys and changes to the registered design.

## Scope of the check

The planner checks the pinned manifest, bindings, lock and registered source hashes. It regenerates the graph from the original [planning settings](../research/configs/experiments/paper.yaml) and [registry](../research/registry.py), then compares every node ID, kind, specification, dependency and membership with the release. It checks each configuration against the corresponding design and verifies that the separate historical bindings cover each Track L and D18 task once.

These files live outside `research/` to preserve the recorded code identity. The original planning labels in the exported specs, such as `environment_block` and the historical `blocked_by` list, describe the state at planning time. The [publication record](../docs/PUBLICATION.md) explains the later freeze and public edition. The planner checks recorded inputs. It does not validate the installed packages, predictions, statistical estimates or training outcomes. Use [the evidence checks](../docs/REPRODUCE.md#2-verify-the-released-results) for the published outputs.
