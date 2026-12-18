"""Verify the saved neural sensitivity grid and both postprocessors in Experiment F."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from research import registry
from research.artifacts import canonical_hash
from research.frozen import decision_state
from scripts import c3_predictions as c3, c4_predictions as c4, c5_predictions as c5, c7_predictions as c7
from scripts import campaign_predictions as reader, check_campaign_progress as progress
from scripts.controlled_campaign import MANIFEST
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


TRAINING_SEEDS = tuple(range(1000, 1010))
EPOCHS = (50, 150)
WEIGHTS = (.01, .1, .5, 1.)
# Source of AdversarialDebiasing in the reference AIF360 0.6.1 installation.
NEURAL_SOURCE = "ebc654f00c8b3b5c3f101fc4919686c944fa729584f3d2052ab73fbf80866c3d"


def _plan(dataset, seed):
    """Use a single matched NN for the four weights at each epoch count."""
    builder = registry._Builder(progress.read_json(ROOT / "research/configs/experiments/paper.yaml"))
    cell = builder.cell(dataset, 0, seed - 1000)
    pairs = {}
    for epochs in EPOCHS:
        pairs[f"NN-{epochs}"] = builder.parent("NN", cell, "F", epochs)
        for weight in WEIGHTS:
            name = f"ADB-{epochs}-{weight}"
            pairs[name] = builder.parent("ADB", cell, "F", epochs, weight)
            for method in ("CEO", "TO"):
                pairs[f"{method}({name})"] = builder.post(method, pairs[name], "F")
    return builder.nodes, pairs


def _select(controlled, dataset, seed):
    expected, pairs = _plan(dataset, seed)
    if len(expected) != 52 or len(pairs) != 26 or not expected.keys() <= controlled.keys():
        raise ValueError(f"{dataset} {seed}: missing F stage")
    context = controlled[pairs["NN-50"][0]]["context"]
    for key, planned in expected.items():
        node = controlled[key]
        if ("F" not in node["experiments"] or node["context"] != context
                or any(node[k] != planned[k] for k in ("node_id", "kind", "spec", "dependencies"))):
            raise ValueError(f"{dataset} {seed}: incompatible F stage or lineage for {key}")
    for k in ("dataset", "training_seed", "encoding", "include_protected", "repeat_id", "threads"):
        if context[k] != expected[pairs["NN-50"][0]]["spec"][k]:
            raise ValueError(f"{dataset} {seed}: inconsistent F context for {k}")
    return ({n: (controlled[fit], controlled[pred]) for n, (fit, pred) in pairs.items()}, context, set(expected))


def _receipts(store, datasets, pool):
    progress.require(not (store / ".executor-lease").exists(), store, "campaign executor lease is present")
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    progress.require(sha256(raw).hexdigest() == reg["manifest_sha256"], MANIFEST, "manifest checksum differs")
    manifest = json.loads(raw)
    del raw
    progress.require(manifest["manifest_id"] == reg["manifest_id"], MANIFEST, "manifest identity differs")
    gates = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    cells, contexts, wanted = {}, {}, set()
    for dataset in datasets:
        for seed in TRAINING_SEEDS:
            pairs, context, keys = _select(controlled, dataset, seed)
            base = contexts.setdefault(dataset, context)
            if context != {**base, "training_seed": seed} or keys & wanted:
                raise ValueError(f"{dataset} {seed}: inconsistent split or duplicate F stage")
            wanted.update(keys)
            cells[dataset, seed] = pairs
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], gates, controlled, wanted, False)
    progress.require(rows.keys() == wanted and len({r["run_id"] for r in rows.values()}) == len(wanted),
                     store, "missing or reused F attempt")

    def verify(key):
        row = rows[key]
        return row["run_id"], progress.read_attempt(store, row, controlled[key], manifest, rows)

    failures = {run: failure for run, failure in pool.map(verify, rows) if failure is not None}
    kinds = progress.failure_types(failures, rows, controlled, store)
    roots = c5._failure_roots(failures, kinds, rows, controlled)
    return cells, contexts, rows, kinds, roots, failures, manifest["manifest_id"], gates


def _verify_neural(spec, params, diag, n_train):
    """Check resolved settings, batch accounting, predictor access and implementation."""
    recipe = spec["recipe"]
    expected = {"debias": recipe["debias"], "training_seed": spec["training_seed"],
                "num_epochs": recipe["num_epochs"], "adversary_loss_weight": recipe["adversary_loss_weight"],
                "classifier_num_hidden_units": 200, "batch_size": 256, "decision_comparison": ">=",
                "decision_threshold": .5, "threads": 6, "device": "CPU", "optimizer": "pinned AIF360 Adam",
                "learning_rate": {"initial": .001, "decay_steps": 1000, "decay_rate": .96, "staircase": True}}
    if params["adapter"] != expected:
        raise ValueError("Resolved neural model differs from its F assignment")
    proc = params["preprocessing"]
    features = proc["feature_names"]
    if (proc["encoding"] != "onehot" or proc["include_protected"] is not True
            or proc["fit_partition"] != "train" or proc["scale_numeric"] is not True
            or features.count("protected_attribute") != 1 or features[-1] != "protected_attribute"
            or diag["actual_feature_names"] != features or diag["actual_feature_count"] != len(features)
            or diag["protected_metadata_count"] != 1):
        raise ValueError("F neural inputs differ from the one-hot, protected-included recipe")
    batches, omitted = divmod(n_train, 256)
    if (diag["instance_weights_consumed"] or diag["weights_nonunit_supplied"] or diag["sampling"] is not None
            or diag["batches_per_epoch"] != batches or diag["rows_omitted_per_epoch"] != omitted
            or diag["optimizer_steps"] != batches * recipe["num_epochs"]
            or diag["aif360_version"] != "0.6.1" or diag["tensorflow_version"] != "2.15.1"
            or diag["implementation_sha256"] != NEURAL_SOURCE
            or diag["frozen_state"] != decision_state(spec["system"], {})
            or diag["score_semantics"] != dict.fromkeys(("validation", "test"), "outcome_probability")):
        raise ValueError("F training, batch count, implementation or prediction state differs")


def _parent_output(store, spec, fit, pred, population, training, item):
    if fit["status"] != "success":
        return None
    c3._verify_fit(store, fit, (training, None))
    params = c5._checked_json(store, fit, "resolved_params.json")
    diag = c5._checked_json(store, fit, "diagnostics.json")
    _verify_neural(spec, params, diag, len(training["fit_sample_ids"]))
    adapter = params["adapter"]
    item.update(preprocessing_sha256=canonical_hash(params["preprocessing"]),
                paired_settings_sha256=canonical_hash({k: v for k, v in adapter.items() if k != "debias"}),
                num_epochs=adapter["num_epochs"], debias=adapter["debias"],
                adversary_loss_weight=adapter["adversary_loss_weight"], optimizer_steps=diag["optimizer_steps"])
    if pred["status"] != "success":
        return None
    if c5._prediction_state(store, pred, fit, spec["system"]) != diag["frozen_state"]:
        raise ValueError(f"{pred['run_id']}: F neural prediction state differs from fit")
    output = c5._part_arrays(store, pred, population)
    for fields in output.values():
        if not np.array_equal(fields["labels"], fields["scores"] >= .5):
            raise ValueError(f"{pred['run_id']}: neural decisions differ from the registered threshold")
    return output


def _verify_ceo(validation, scores, diag, failed, item):
    """Reconstruct the weighted cost directly, including for strict CEO failures.

    With unit weights, cost is half the mean absolute error in the group.
    The corresponding constant base-rate predictor costs p * (1 - p).
    """
    _, labels, groups, _ = validation
    errors = np.abs(np.asarray(scores, dtype=float) - labels)
    costs = [.5 * np.mean(errors[groups == g]) for g in (0, 1)]
    rates = [np.mean(labels[groups == g]) for g in (0, 1)]
    g = int(costs[0] > costs[1])
    mixing = [0., 0.]
    denom = rates[g] * (1 - rates[g]) - costs[g]
    if denom == 0:
        raise ValueError("Indeterminate F CEO mixing rate")
    mixing[g] = (costs[1-g] - costs[g]) / denom
    actual = [diag["mix_rates"][k] for k in ("0", "1")]
    if (not np.array_equal(rates, [diag["base_rates"][k] for k in ("0", "1")])
            or not np.allclose(mixing, actual, rtol=0., atol=1e-12)
            or failed != any(not 0 <= x <= 1 for x in actual)):
        raise ValueError("F CEO rates or status disagree with weighted validation cost")
    if failed:
        item.update(failed_mix_rates=diag["mix_rates"], failed_base_rates=diag["base_rates"])


def _read_cell(store, seed, pairs, rows, kinds, roots, failures, population, training):
    inputs, runs, parents = {}, {}, {}
    for name, pair in pairs.items():
        item, fit, pred = c5._record(name, seed, pair, rows, kinds, roots)
        item["split_seed"] = 2000
        inputs[name] = item
        if pair[0]["kind"] == "fit":
            method = None
            output = _parent_output(store, pair[0]["spec"], fit, pred, population, training, item)
            parents[name] = output
        else:
            method, parent = name[:-1].split("(")
            for k in c7.PARENT_IDS:
                item["parent_" + k] = inputs[parent][k]
            if (parents[parent] is None) != (kinds.get(fit["run_id"]) == "dependency"):
                raise ValueError(f"{name}: F calibration disagrees with parent status")
            output = c5._child_output(store, method, fit, pred, inputs[parent], parents[parent], population, item)
            if method == "CEO" and parents[parent] is not None:
                failed = fit["status"] == "failed"
                diag = (failures[fit["run_id"]]["diagnostics"] if failed
                        else c5._checked_json(store, fit, "diagnostics.json"))
                _verify_ceo(population["validation"], parents[parent]["validation"]["scores"], diag, failed, item)
        if output is not None:
            # The fit saves its own p0 replay. Check its bytes against the verified prediction request.
            reader._checked_bytes(store, fit, "predictions.npz")
            if fit["checksums"]["predictions.npz"] != item["predictions_sha256"]:
                raise ValueError(f"{name}: F prediction differs from the fitted p0 payload")
            runs[name] = c5._run(item, output["test"], population["test"], method)
    completed = {n: i["prediction_run_id"] for n, i in inputs.items() if i["prediction_status"] == "completed"}
    if (len(inputs) != 26 or completed != {n: r.run_id for n, r in runs.items()}
            or any(r.block_id != seed for r in runs.values())):
        raise ValueError(f"{seed}: F prediction inventory disagrees with receipts")
    return runs, inputs


def iter_f_cells(store, datasets=reader.DATASETS, *, workers=4):
    """Yield dataset, training seed, completed runs, all receipts and s0 binding, in order."""
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cells, contexts, rows, kinds, roots, failures, manifest_id, gates = _receipts(store, datasets, pool)
        for dataset in datasets:
            context = contexts[dataset]
            population = c5._populations(dataset, context)
            training = c4._training_arrays(population["train"][:3], "ADB")
            binding = {"manifest_id": manifest_id, "gates_sha256": gates,
                       "split_manifest_id": context["split_manifest_id"], "split_sha256": context["split_file_sha256"],
                       "test_rows": len(population["test"][0]), "test_entities": len(set(population["test"][3]))}

            def read(seed):
                return _read_cell(store, seed, cells[dataset, seed], rows, kinds, roots, failures, population, training)

            processors = set()
            for seed, (runs, inputs) in zip(TRAINING_SEEDS, pool.map(read, TRAINING_SEEDS), strict=True):
                processors.update(i["preprocessing_sha256"] for i in inputs.values() if "preprocessing_sha256" in i)
                if len(processors) > 1:
                    raise ValueError(f"{dataset}: preprocessing differs across F fits")
                yield dataset, seed, runs, inputs, binding
