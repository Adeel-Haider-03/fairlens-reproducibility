"""Verify the frozen Experiment P systems, their actual fixed parents and all prediction requests."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research import registry
from research.artifacts import canonical_hash
from research.data import load_spec
from research.frozen import decision_state, replay
from research.methods import classical
from scripts import c3_predictions as c3, c4_predictions as c4, c5_predictions as c5, c7_predictions as c7
from scripts import campaign_predictions as reader, check_campaign_progress as progress
from scripts import d_predictions, f_predictions
from scripts.controlled_campaign import MANIFEST
from scripts.paired_statistics import PredictionRun
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


PREDICTION_SEEDS = tuple(range(3000, 3030))
EG = ("EG-LR", "EG-RF")
CHILDREN = {f"{m}({p})": (m, p) for p in registry.CORE for m in ("CEO", "TO")}
SYSTEMS = (*EG, *CHILDREN)
PARTS = ("validation", "test")


def _plan(dataset):
    """Fit nodes belong to B. Only the fourteen systems' prediction requests have P membership."""
    builder = registry._Builder(progress.read_json(ROOT / "research/configs/experiments/paper.yaml"))
    cell = builder.cell(dataset, 0, 0)
    fixed = {name: builder.parent(name, cell, "B") for name in registry.CORE}
    systems = {name: builder.parent(name, cell, "B") for name in EG}
    for name, (method, parent) in CHILDREN.items():
        systems[name] = builder.post(method, fixed[parent], "B")
    requests = {name: (fit, {s: builder.predict(fit, "P", s) for s in PREDICTION_SEEDS})
                for name, (fit, _) in systems.items()}
    return builder.nodes, fixed, requests


def _select(controlled, dataset):
    expected, fixed, requests = _plan(dataset)
    if len(expected) != 446 or not expected.keys() <= controlled.keys():
        raise ValueError(f"{dataset}: missing P system, comparator or prediction request")
    context = controlled[fixed["ADB"][0]]["context"]
    for key, planned in expected.items():
        node = controlled[key]
        if (node["context"] != context or set(node["experiments"]) & {"B", "P"} != set(planned["experiments"])
                or any(node[k] != planned[k] for k in ("node_id", "kind", "spec", "dependencies"))):
            raise ValueError(f"{dataset}: incompatible P assignment or lineage for {key}")
    for k in ("dataset", "training_seed", "encoding", "include_protected", "repeat_id", "threads"):
        if context[k] != expected[fixed["ADB"][0]]["spec"][k]:
            raise ValueError(f"{dataset}: inconsistent P context for {k}")
    return ({name: (controlled[a], controlled[b]) for name, (a, b) in fixed.items()},
            {name: (controlled[fit], {s: controlled[k] for s, k in preds.items()})
             for name, (fit, preds) in requests.items()}, context, set(expected))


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
    cells, wanted = {}, set()
    for dataset in datasets:
        fixed, requests, context, keys = _select(controlled, dataset)
        if keys & wanted:
            raise ValueError(f"{dataset}: P stage repeated across datasets")
        wanted.update(keys)
        cells[dataset] = fixed, requests, context
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], gates, controlled, wanted, False)
    progress.require(rows.keys() == wanted and len({r["run_id"] for r in rows.values()}) == len(wanted),
                     store, "missing or reused P attempt")

    def verify(key):
        row = rows[key]
        return row["run_id"], progress.read_attempt(store, row, controlled[key], manifest, rows)

    failures = {run: failure for run, failure in pool.map(verify, rows) if failure is not None}
    kinds = progress.failure_types(failures, rows, controlled, store)
    roots = c5._failure_roots(failures, kinds, rows, controlled)
    return cells, rows, kinds, roots, failures, manifest["manifest_id"], gates


def _direct(store, name, node, fit, item, training, schema, eg_source):
    """Check the actual design, weights, seed and feature names for every direct fit."""
    params = c5._checked_json(store, fit, "resolved_params.json")
    diag = c5._checked_json(store, fit, "diagnostics.json")
    proc, adapter = params["preprocessing"], params["adapter"]
    features = d_predictions._feature_names(schema, proc["categories"], "onehot", True)
    if (proc["encoding"] != "onehot" or proc["include_protected"] is not True
            or proc["scale_numeric"] is not node["spec"]["recipe"]["scale_numeric"]
            or proc["fit_partition"] != "train" or proc["feature_names"] != features):
        raise ValueError(f"{name}: wrong P preprocessing or predictor access")
    item.update(preprocessing_sha256=canonical_hash(proc))
    n = len(training["fit_sample_ids"])
    if name in ("NN", "ADB"):
        f_predictions._verify_neural(node["spec"], params, diag, n)
        item["paired_settings_sha256"] = canonical_hash({k: v for k, v in adapter.items() if k != "debias"})
    else:
        weighted = name.startswith("RW-")
        weights = classical._weight_summary(training["fit_instance_weights"]) if weighted else None
        if adapter["feature_names"] != features or diag["fit_rows"] != n or diag["input_sample_weights"] != weights:
            raise ValueError(f"{name}: inconsistent P predictor or training evidence")
        if name in EG:
            c3._verify_fit(store, fit, (training, None))
            c4._verify_recipe(name, 1000, adapter, diag, eg_source)
            item["estimator_sha256"] = canonical_hash(adapter["estimator"])
        else:
            route = "estimator.fit(sample_weight)" if weighted else "none"
            if diag["weight_routing"] != route:
                raise ValueError(f"{name}: wrong weighting path for P comparator")
            item.update(weight_routing=route, input_sample_weights=weights,
                        paired_settings_sha256=canonical_hash({k: adapter[k] for k in ("estimator", "feature_names", "fit")
                                                              if k in adapter}))
    return diag


def _fixed(store, fixed, rows, kinds, roots, population, schema):
    runs, inputs, outputs = {}, {}, {}
    for name, pair in fixed.items():
        item, fit, pred = c5._record(name, 1000, pair, rows, kinds, roots)
        item.update(split_seed=2000, prediction_seed=3000)
        training = c4._training_arrays(population["train"][:3], name)
        if fit["status"] == "success":
            _direct(store, name, pair[0], fit, item, training, schema, None)
        output = c5._parent_output(store, name, 1000, fit, pred, population, training, item)
        inputs[name], outputs[name] = item, output
        if output is not None:
            reader._checked_bytes(store, fit, "predictions.npz")
            if fit["checksums"]["predictions.npz"] != item["predictions_sha256"]:
                raise ValueError(f"{name}: P comparator disagrees with fit output")
            runs[name] = replace(c5._run(item, output["test"], population["test"], None), block_id=3000)
    for a, b in (("NN", "ADB"), ("B-LR", "RW-LR"), ("B-RF", "RW-RF")):
        if (inputs[a]["fit_status"] == inputs[b]["fit_status"] == "success"
                and inputs[a]["paired_settings_sha256"] != inputs[b]["paired_settings_sha256"]):
            raise ValueError(f"{a}, {b}: unmatched P comparator settings")
    return runs, inputs, outputs


def _arrays(store, row):
    with np.load(BytesIO(reader._checked_bytes(store, row, "predictions.npz")), allow_pickle=False) as payload:
        return {k: payload[k] for k in payload.files}


def _verify_frozen(arrays, population, name, diag):
    """Validate both frozen partitions. EG must retain its raw mixture and endpoint correction."""
    for part in PARTS:
        ids, truth, groups, _ = population[part]
        for k, ref in (("sample_ids", ids), ("y_true", truth), ("groups", groups)):
            if not np.array_equal(arrays[f"{part}_{k}"], ref):
                raise ValueError(f"{name}: frozen {part} {k} differ from s0")
        if name in EG:
            raw = arrays[f"{part}_extra_raw_eg_decision_probabilities"]
            effective, audit = classical.canonicalize_eg_decision_probabilities(raw, list(diag["mixture_weights"].values()))
            if (effective.shape != ids.shape or not np.array_equal(effective, arrays[f"{part}_scores"])
                    or not np.array_equal(raw > 1., arrays[f"{part}_extra_eg_upper_endpoint_correction"])
                    or audit != diag["eg_probability_observations"].get(audit["raw_sha256"])):
                raise ValueError(f"{name}: EG {part} scores or correction differ from the frozen mixture")


def _check_replay(frozen, actual, state, semantics, seed):
    """Replay each partition with a fresh prediction RNG and check every saved array."""
    expected = dict(frozen)
    for part in PARTS:
        out = replay(state, frozen, part, seed, semantics)
        expected[f"{part}_scores"] = out.scores
        expected[f"{part}_labels"] = out.labels
        for k, values in out.extra.items():
            expected[f"{part}_extra_{k}"] = values
    if actual.keys() != expected.keys():
        raise ValueError(f"Prediction seed {seed}: unexpected frozen array inventory")
    for k, values in expected.items():
        if not np.array_equal(values, actual[k]):
            raise ValueError(f"Prediction seed {seed}: {k} differs from frozen replay")


def _prediction(store, pred, fit, frozen, diag, seed, semantics, test):
    params = c5._checked_json(store, pred, "resolved_params.json")
    saved = c5._checked_json(store, pred, "diagnostics.json")
    if (params != {"prediction_seed": seed, "fitted_run_id": fit["run_id"], "refits": 0}
            or saved["fitted_run_id"] != fit["run_id"] or saved["refits"] != 0
            or saved["frozen_observations_only"] is not True or saved["frozen_state"] != diag["frozen_state"]
            or saved["score_semantics"] != diag["score_semantics"]
            or saved["score_semantics"] != dict.fromkeys(PARTS, semantics)):
        raise ValueError(f"{pred['run_id']}: incompatible P state, fit, seed or score semantics")
    actual = _arrays(store, pred)
    _check_replay(frozen, actual, diag["frozen_state"], semantics, seed)
    ids, truth, groups, entities = test
    return PredictionRun(run_id=pred["run_id"], block_id=seed, observation_ids=ids, y_true=truth,
                         groups=groups, entity_ids=entities, decisions=actual["test_labels"],
                         scores=actual["test_scores"], score_semantics=semantics)


def _system(store, name, request, rows, kinds, roots, failures, population, schema, fixed_inputs, parents, eg_source):
    node, predictions = request
    records, runs, common = {}, {}, {}
    fit = rows[node["node_id"]]
    p0 = rows[predictions[3000]["node_id"]]
    semantics = "decision_probability"
    if name in EG:
        if fit["status"] == "success":
            training = c4._training_arrays(population["train"][:3], name)
            diag = _direct(store, name, node, fit, common, training, schema, eg_source)
    else:
        method, parent = CHILDREN[name]
        semantics = c5.SEMANTICS[method]
        source = fixed_inputs[parent]
        common.update({"parent_" + k: source[k] for k in c7.PARENT_IDS})
        if (parents[parent] is None) != (kinds.get(fit["run_id"]) == "dependency"):
            raise ValueError(f"{name}: child fit disagrees with P parent status")
        # This checks the saved calibration rows, scored validation input, and p0 outputs
        # against the actual fitted parent's scores and the recorded CEO/TO rules.
        c5._child_output(store, method, fit, p0, source, parents[parent], population, common)
        if fit["status"] == "success":
            diag = c5._checked_json(store, fit, "diagnostics.json")
        if method == "CEO" and parents[parent] is not None:
            failed = fit["status"] == "failed"
            rates = failures[fit["run_id"]]["diagnostics"] if failed else diag
            f_predictions._verify_ceo(population["validation"], parents[parent]["validation"]["scores"],
                                      rates, failed, common)
    if fit["status"] == "success":
        frozen = _arrays(store, fit)
        _verify_frozen(frozen, population, name, diag)
        if p0["status"] == "success" and fit["checksums"]["predictions.npz"] != p0["checksums"]["predictions.npz"]:
            raise ValueError(f"{name}: fitted payload differs from prediction seed 3000")
    for seed, pred_node in predictions.items():
        item, _, pred = c5._record(name, 1000, (node, pred_node), rows, kinds, roots)
        item.update(split_seed=2000, prediction_seed=seed, **common)
        records[seed] = item
        if pred["status"] == "success":
            runs[seed] = _prediction(store, pred, fit, frozen, diag, seed, semantics, population["test"])
    return runs, records


def iter_p_datasets(store, datasets=reader.DATASETS, *, workers=4):
    """Yield dataset, prediction-seed runs and receipts, fixed runs and receipts, and s0 binding."""
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cells, rows, kinds, roots, failures, manifest_id, gates = _receipts(store, datasets, pool)
        eg_source = classical._check_eg_source()
        for dataset in datasets:
            fixed, requests, context = cells[dataset]
            schema = load_spec(dataset, ROOT)
            population = c5._populations(dataset, context)
            fixed_runs, fixed_inputs, parents = _fixed(store, fixed, rows, kinds, roots, population, schema)

            def read(name):
                return _system(store, name, requests[name], rows, kinds, roots, failures, population, schema,
                               fixed_inputs, parents, eg_source)

            runs, inputs = {}, {}
            for name, (outputs, records) in zip(SYSTEMS, pool.map(read, SYSTEMS), strict=True):
                runs[name], inputs[name] = outputs, records
            for family in ("LR", "RF"):
                items = [fixed_inputs[f"{arm}-{family}"] for arm in ("B", "RW")] + [inputs[f"EG-{family}"][3000]]
                if len({i["preprocessing_sha256"] for i in items if i["fit_status"] == "success"}) > 1:
                    raise ValueError(f"{dataset}: P preprocessing differs within {family}")
            binding = {"manifest_id": manifest_id, "gates_sha256": gates,
                       "split_manifest_id": context["split_manifest_id"], "split_sha256": context["split_file_sha256"],
                       "test_rows": len(population["test"][0]), "test_entities": len(set(population["test"][3]))}
            yield dataset, runs, inputs, fixed_runs, fixed_inputs, binding


def decision_support(store, name, item, run):
    """Return conservative row bounds for the verified frozen comparison.

    RandomState draws lie on the binary64 grid from 0 through 1 - 2**-53.
    The comparisons are inclusive even at 0. These bounds cannot establish
    that combinations of labels are jointly reachable by an integer seed.
    """
    if (name not in SYSTEMS or item["system"] != name or item["prediction_status"] != "completed"
            or item["prediction_seed"] != 3000 or run.block_id != 3000 or run.run_id != item["prediction_run_id"]):
        raise ValueError("Expected the verified P system at prediction seed 3000")
    maximum = np.nextafter(1., 0.)
    if name.startswith("CEO("):
        fit = {"run_id": item["fit_run_id"], "checksums": {"diagnostics.json": item["fit_diagnostics_sha256"]}}
        row = {"run_id": run.run_id, "checksums": {"predictions.npz": item["predictions_sha256"]}}
        state = c5._checked_json(Path(store), fit, "diagnostics.json")["frozen_state"]
        with np.load(BytesIO(reader._checked_bytes(Path(store), row, "predictions.npz")), allow_pickle=False) as arrays:
            original = arrays["test_extra_parent_scores"] >= .5
            if not np.array_equal(arrays["test_groups"], run.groups):
                raise ValueError("P support groups disagree with the verified test partition")
        mixed = np.asarray([state["base_rates"][str(g)] for g in run.groups]) >= .5
        rates = np.asarray([state["mix_rates"][str(g)] for g in run.groups])
        at_zero = np.where(0. <= rates, mixed, original)
        at_max = np.where(maximum <= rates, mixed, original)
    else:
        at_zero, at_max = run.scores >= 0., run.scores >= maximum
    low, high = np.minimum(at_zero, at_max).astype(int), np.maximum(at_zero, at_max).astype(int)
    if np.any(run.decisions < low) or np.any(run.decisions > high):
        raise ValueError("Observed P decision outside its frozen bounds")
    return low, high
