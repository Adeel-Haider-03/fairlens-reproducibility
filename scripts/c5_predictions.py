"""Read the registered C5 raw child and its actual parent, including failed lineage."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from research.data import load_dataset, sha256_file
from research.frozen import decision_state, replay
from research.methods.postprocessing import _scored_validation_hash
from research.registry import CORE
from research.splits import split_indices
from scripts import c3_predictions, c4_predictions, campaign_predictions as reader, check_campaign_progress as progress
from scripts.controlled_campaign import MANIFEST
from scripts.paired_statistics import PredictionRun
from scripts.review_split_inputs import check_split
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


C5_ARMS = {f"{method.lower()}-{parent.lower()}": (f"{method}({parent})", parent)
           for parent in CORE for method in ("CEO", "TO")}
TRAINING_SEEDS = reader.TRAINING_SEEDS
PARAMS = {"CEO": {"cost_constraint": "weighted", "threshold": .5},
          "TO": {"constraints": "equalized_odds", "objective": "accuracy_score", "prefit": True,
                 "predict_method": "predict_proba", "grid_size": 1000, "flip": False}}
SEMANTICS = {"CEO": "outcome_probability", "TO": "decision_probability"}
# Source files in the registered AIF360 0.6.1 and Fairlearn 0.14.0 environment.
POSTPROCESSOR_SOURCE = {
    "CEO": {"implementation_sha256": "abc2fa37763850fcb6cb11b35a8ffed1cd37fa8afe2ccf8ad1c86e9cdeff57fe"},
    "TO": {"implementation_sha256": "85196d9cde5d25489ffeb01b0830b3f2b8f6f4a444187dc12318b7d7107c0e09",
           "probability_adapter_sha256": "0229ee3d1ac01f16afcec321e708ad9033e5ad82ffcaac002afe38e8dd83bdab"},
}


def _selected_nodes(controlled, datasets, tags):
    parents = {C5_ARMS[tag][1] for tag in tags}
    cells = c4_predictions._selected_nodes(controlled, datasets, parents)
    by_prediction = {pred["node_id"]: (dataset, arm, seed, fit, pred) for dataset, selected in cells.items()
                     for (arm, seed), (fit, pred) in selected.items()}
    posts = {}
    for node in controlled.values():
        if node["kind"] != "postprocess_fit" or "A" not in node["experiments"]:
            continue
        spec = node["spec"]
        if spec["parent_prediction_id"] not in by_prediction or spec["parent_score_transform"] != "none":
            continue
        dataset, parent, seed, fit, pred = by_prediction[spec["parent_prediction_id"]]
        method = spec["method"]
        tag = f"{method.lower()}-{parent.lower()}"
        if tag not in tags or spec["parameters"] != PARAMS[method]:
            continue
        if (spec["parent_fit_id"] != fit["node_id"] or spec["fit_partition"] != "validation"
                or spec["fit_prediction_seed"] != 3000 or node["dependencies"] != [pred["node_id"]]
                or node["context"] != pred["context"] or method == "CEO" and spec["ceo_validity"] != "strict"):
            raise ValueError(f"{node['node_id']}: C5 fitted parent or postprocessor recipe differs")
        posts[node["node_id"]] = dataset, C5_ARMS[tag][0], seed, node
    for node in controlled.values():
        spec = node["spec"]
        if (node["kind"] != "prediction" or "A" not in node["experiments"] or spec["fitted_id"] not in posts
                or spec["prediction_seed"] != 3000):
            continue
        dataset, arm, seed, fit = posts[spec["fitted_id"]]
        if ((arm, seed) in cells[dataset] or node["dependencies"] != [fit["node_id"]]
                or node["context"] != fit["context"] or spec["partitions"] != ["validation", "test"]):
            raise ValueError(f"{node['node_id']}: ambiguous C5 child prediction or incompatible fit")
        cells[dataset][arm, seed] = fit, node
    expected_posts = {(C5_ARMS[tag][0], seed) for tag in tags for seed in TRAINING_SEEDS}
    if (len(posts) != len(datasets) * len(expected_posts)
            or any(not expected_posts.issubset(selected) for selected in cells.values())):
        raise ValueError("Missing registered C5 fit or p0 prediction")
    return cells


def _receipts(store, datasets, tags):
    if (store / ".executor-lease").exists():
        raise ValueError(f"Campaign executor lease is present in {store}")
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    progress.require(sha256(raw).hexdigest() == registration["manifest_sha256"], MANIFEST, "manifest checksum differs")
    manifest = json.loads(raw)
    del raw
    progress.require(manifest["manifest_id"] == registration["manifest_id"], MANIFEST, "manifest identity differs")
    ledger_sha = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    cells = _selected_nodes(controlled, datasets, tags)
    wanted = {n["node_id"] for selected in cells.values() for pair in selected.values() for n in pair}
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], ledger_sha, controlled, wanted, False)
    progress.require(rows.keys() == wanted, store, "missing C5 stage receipt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    kinds = progress.failure_types(failures, rows, controlled, store)
    roots = _failure_roots(failures, kinds, rows, controlled)
    return cells, rows, kinds, roots, manifest["manifest_id"], ledger_sha


def _failure_roots(failures, kinds, rows, controlled):
    """Resolve saved dependency chains after the campaign verifier checks every edge."""
    failed_ids = {r["run_id"]: key for key, r in rows.items() if r["status"] == "failed"}
    roots = {}
    for run_id in failed_ids:
        root = run_id
        while kinds[root] == "dependency":
            root = failures[root]["diagnostics"]["parent_id"]
        key = failed_ids[root]
        roots[run_id] = {"node_id": key, "run_id": root, "stage": controlled[key]["kind"],
                         "exception_type": failures[root]["exception_type"], "message": failures[root]["message"],
                         "failure_sha256": rows[key]["checksums"]["failure.json"]}
    return roots


def _populations(dataset, ctx):
    data = load_dataset(dataset, root=ROOT)
    check_split(data, 2000, ctx)
    for name, digest in ctx["source_sha256"].items():
        path = ROOT / "data/sources" / name
        progress.require(sha256_file(path) == digest, path, "source differs from the registered split")
    split = progress.read_json(ROOT / ctx["split_path"])
    progress.require(split["manifest_id"] == ctx["split_manifest_id"], dataset, "split identity differs")
    partitions = split_indices(split, data)
    vectors = data.sample_ids, data.labels, data.groups, data.entity_ids
    return {part: tuple(np.asarray(v)[indices] for v in vectors) for part, indices in partitions.items()}


def _record(arm, seed, pair, rows, kinds, roots):
    fit_node, pred_node = pair
    fit, pred = rows[fit_node["node_id"]], rows[pred_node["node_id"]]
    item = {"system": arm, "training_seed": seed, "fit_node_id": fit_node["node_id"], "fit_run_id": fit["run_id"],
            "fit_status": fit["status"], "prediction_node_id": pred_node["node_id"], "prediction_run_id": pred["run_id"]}
    if fit["status"] == "failed":
        if kinds.get(pred["run_id"]) != "dependency":
            raise ValueError(f"{pred['run_id']}: successful or independent prediction following a failed fit")
        item.update(fit_failure_class=kinds[fit["run_id"]], fit_failure_sha256=fit["checksums"]["failure.json"])
    else:
        item.update(fit_training_sha256=fit["checksums"]["training.npz"],
                    fit_resolved_params_sha256=fit["checksums"]["resolved_params.json"],
                    fit_diagnostics_sha256=fit["checksums"]["diagnostics.json"])
    if pred["status"] == "success":
        item.update(prediction_status="completed", predictions_sha256=pred["checksums"]["predictions.npz"])
    else:
        kind = kinds[pred["run_id"]]
        item.update(prediction_status="blocked" if kind == "dependency" else "failed", prediction_failure_class=kind,
                    failure_sha256=pred["checksums"]["failure.json"], root_failure=roots[pred["run_id"]])
    return item, fit, pred


def _checked_json(store, row, key):
    return json.loads(reader._checked_bytes(store, row, key))


def _part_arrays(store, row, population):
    with np.load(BytesIO(reader._checked_bytes(store, row, "predictions.npz")), allow_pickle=False) as arrays:
        out = {}
        for part in ("validation", "test"):
            ids, truth, groups, _ = population[part]
            for field, expected in (("sample_ids", ids), ("y_true", truth), ("groups", groups)):
                if not np.array_equal(arrays[f"{part}_{field}"], expected):
                    raise ValueError(f"{row['run_id']}: {part} {field} differs from registered row order")
            fields = {k[len(part)+1:]: arrays[k] for k in arrays.files
                      if k.startswith(part + "_") and (k.endswith(("_scores", "_labels", "_probabilities"))
                                                        and "_original_" not in k)}
            scores, labels = fields["scores"], fields["labels"]
            if (scores.shape != ids.shape or labels.shape != ids.shape or not np.isin(labels, [0, 1]).all()
                    or not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all()):
                raise ValueError(f"{row['run_id']}: invalid {part} predictions")
            out[part] = fields
        return out


def _prediction_state(store, pred, fit, method):
    diag = _checked_json(store, pred, "diagnostics.json")
    resolved = _checked_json(store, pred, "resolved_params.json")
    semantics = SEMANTICS.get(method, "outcome_probability")
    if (diag["fitted_run_id"] != fit["run_id"] or diag["refits"] != 0
            or diag["score_semantics"] != dict.fromkeys(("validation", "test"), semantics)
            or resolved != {"prediction_seed": 3000, "fitted_run_id": fit["run_id"], "refits": 0}):
        raise ValueError(f"{pred['run_id']}: wrong fitted parent, seed or score semantics")
    return diag["frozen_state"]


def _parent_output(store, arm, seed, fit, pred, population, training_arrays, item):
    if fit["status"] == "success":
        diag = _checked_json(store, fit, "diagnostics.json")
        resolved = _checked_json(store, fit, "resolved_params.json")
        c3_predictions._verify_fit(store, fit, (training_arrays, None))
        if arm.endswith(("-LR", "-RF")):
            c4_predictions._verify_recipe(arm, seed, resolved["adapter"], diag, None)
        else:
            expected = {"debias": arm == "ADB", "training_seed": seed, "num_epochs": 50, "adversary_loss_weight": .1,
                        "classifier_num_hidden_units": 200, "batch_size": 256, "decision_comparison": ">=",
                        "decision_threshold": .5, "threads": 6, "device": "CPU"}
            if any(resolved["adapter"].get(k) != v for k, v in expected.items()):
                raise ValueError(f"{arm} seed {seed}: resolved neural parent differs from the C5 recipe")
        item["preprocessing_sha256"] = canonical_hash(resolved["preprocessing"])
    if pred["status"] != "success":
        return None
    if _prediction_state(store, pred, fit, arm) != decision_state(arm, {}) or diag["frozen_state"] != decision_state(arm, {}):
        raise ValueError(f"{pred['run_id']}: incompatible direct parent state")
    out = _part_arrays(store, pred, population)
    for fields in out.values():
        if not np.array_equal(fields["labels"], fields["scores"] >= .5):
            raise ValueError(f"{pred['run_id']}: parent decisions differ from its threshold")
    return out


def _threshold_probabilities(rules, scores, groups):
    result = np.empty_like(scores, dtype=float)
    for g in (0, 1):
        rule = rules[str(g)]
        use = groups == g
        def operation(key):
            op = rule[key]
            if op["operator"] != ">":
                raise ValueError("Unexpected TO comparison operator with flip=False")
            return scores[use] > float(op["threshold"])
        mix = rule["p0"] * operation("operation0") + rule["p1"] * operation("operation1")
        result[use] = rule["p_ignore"] * rule["prediction_constant"] + (1 - rule["p_ignore"]) * mix
    return result


def _replay_part(method, state, diag, parent, fields, groups):
    source = parent["scores"]
    if not np.array_equal(fields["extra_parent_scores"], source):
        raise ValueError(f"{method}: saved parent scores differ from the actual p0 parent")
    if method == "TO":
        scores = _threshold_probabilities(diag["interpolation_rules"], source, groups)
        labels = scores >= np.random.RandomState(3000).rand(len(scores))
    else:
        for key in ("mix_rates", "base_rates"):
            rates = np.asarray([state[key][str(g)] for g in (0, 1)], dtype=float)
            if not np.isfinite(rates).all() or not ((0 <= rates) & (rates <= 1)).all():
                raise ValueError(f"CEO fitted invalid {key}")
        replayed = replay(state, {"test_groups": groups, "test_scores": fields["scores"],
                                  "test_extra_parent_scores": source}, "test", 3000, SEMANTICS[method])
        scores, labels = replayed.scores, replayed.labels
        if not np.array_equal(fields["extra_decision_probabilities"], replayed.extra["decision_probabilities"]):
            raise ValueError("CEO decision probabilities differ from the fitted mixing rates")
    if not np.array_equal(fields["scores"], scores) or not np.array_equal(fields["labels"], labels):
        raise ValueError(f"{method}: p0 scores or decisions differ from the fitted validation rule")


def _child_output(store, method, fit, pred, parent_inputs, parent, population, item):
    if fit["status"] != "success":
        return None
    diag = _checked_json(store, fit, "diagnostics.json")
    params = _checked_json(store, fit, "resolved_params.json")
    val_ids, labels, groups, _ = population["validation"]
    val_sha = _scored_validation_hash(parent["validation"]["scores"], labels, groups)
    parent_id = parent_inputs["prediction_run_id"]
    expected = {**PARAMS[method], **POSTPROCESSOR_SOURCE[method], "parent_id": parent_id, "method": method,
                "validation_prediction_seed": 3000, "fit_partition": "validation"}
    if method == "CEO":
        expected.update(ceo_validity="strict", aif360_version="0.6.1")
    else:
        expected.update(fairlearn_version="0.14.0")
    if (any(params.get(key) != value for key, value in expected.items())
            or diag["parent_prediction_id"] != parent_id or diag["parent_refitted"] is not False
            or diag["parent_outputs_reused"] is not True or diag["parent_score_semantics"] != "outcome_probability"
            or diag["validation_rows"] != len(val_ids) or diag["scored_validation_sha256"] != val_sha
            or diag["score_semantics"] != dict.fromkeys(("validation", "test"), SEMANTICS[method])):
        raise ValueError(f"{fit['run_id']}: incompatible C5 parent, validation calibration, recipe or score semantics")
    with np.load(BytesIO(reader._checked_bytes(store, fit, "training.npz")), allow_pickle=False) as training:
        if training.files != ["fit_sample_ids"] or not np.array_equal(training["fit_sample_ids"], val_ids):
            raise ValueError(f"{fit['run_id']}: calibration inputs differ from the validation partition")
    state = decision_state(method, diag)
    if diag["frozen_state"] != state:
        raise ValueError(f"{fit['run_id']}: calibration state differs from fitted parameters")
    item.update(scored_validation_sha256=val_sha, calibration_rule_sha256=canonical_hash(
        diag["interpolation_rules"] if method == "TO" else state))
    if pred["status"] != "success":
        return None
    if _prediction_state(store, pred, fit, method) != state:
        raise ValueError(f"{pred['run_id']}: p0 state differs from the actual child fit")
    out = _part_arrays(store, pred, population)
    for part in out:
        _replay_part(method, state, diag, parent[part], out[part], population[part][2])
    return out


def _run(item, fields, test, method):
    ids, truth, groups, entities = test
    return PredictionRun(run_id=item["prediction_run_id"], block_id=item["training_seed"], observation_ids=ids,
                         y_true=truth, groups=groups, entity_ids=entities, decisions=fields["labels"],
                         scores=fields["scores"], score_semantics=SEMANTICS.get(method, "outcome_probability"))


def _stability(parent, method, runs, records, parent_stability=None):
    if parent.endswith(("-LR", "-RF")):
        stability = c4_predictions._stability(parent, runs)
        if method is None:
            stability["training_seed_insensitivity_verified"] &= len({r.get("preprocessing_sha256") for r in records}) == 1
    else:
        stability = {"training_seeds_observed": len(runs), "distinct_score_vectors": len({r.scores.tobytes() for r in runs}),
                     "distinct_decision_vectors": len({r.decisions.astype(np.int8).tobytes() for r in runs}),
                     "training_seed_insensitivity_verified": False,
                     "path_evidence": "The neural training recipe uses the assigned training seed.",
                     "sources": ["research/methods/neural.py", "research/campaign_stages.py"]}
    if method:
        stability["training_seed_insensitivity_verified"] &= (
            parent_stability["training_seed_insensitivity_verified"]
            and len({(i.get("scored_validation_sha256"), i.get("calibration_rule_sha256")) for i in records}) == 1)
        explanation = ("CEO computes group base rates and mixing rates from fixed validation scores, labels and groups. "
                       "The transformation uses the separate prediction seed 3000 for the groupwise random draws."
                       if method == "CEO" else
                       "TO chooses the accuracy-maximizing point on its equalized-odds grid from fixed validation "
                       "scores, labels and groups. Its interpolated decision probabilities use prediction seed 3000.")
        stability["path_evidence"] += " " + explanation
        stability["sources"] += ["research/methods/postprocessing.py", "research/frozen.py",
                                 "aif360/algorithms/postprocessing/calibrated_eq_odds_postprocessing.py" if method == "CEO"
                                 else "fairlearn/postprocessing/_threshold_optimizer.py"]
    return stability


def _counts(items):
    counts = {s: sum(i["prediction_status"] == s for i in items) for s in ("completed", "failed", "blocked")}
    return {**counts, "planned": len(items), "attempted": counts["completed"] + counts["failed"],
            "failed_fits": sum(i.get("fit_failure_class") == "numerical" for i in items),
            "blocked_fits": sum(i.get("fit_failure_class") == "dependency" for i in items)}


def iter_c5_pairs(store, datasets=reader.DATASETS, tags=None):
    """Yield completed arms before intersecting seeds; both children reuse their actual parent."""
    store, datasets = Path(store), tuple(datasets)
    tags = tuple(C5_ARMS if tags is None else tags)
    for chosen, allowed in ((datasets, reader.DATASETS), (tags, C5_ARMS)):
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(allowed):
            raise ValueError(f"Expected distinct selections from {tuple(allowed)}")
    cells, rows, kinds, roots, manifest_id, ledger_sha = _receipts(store, datasets, tags)
    for dataset, selected in cells.items():
        context = next(iter(selected.values()))[0]["context"]
        population = _populations(dataset, context)
        test = population["test"]
        for parent in dict.fromkeys(C5_ARMS[tag][1] for tag in tags):
            children = {tag: C5_ARMS[tag][0] for tag in tags if C5_ARMS[tag][1] == parent}
            records = {arm: [] for arm in (parent, *children.values())}
            runs = {arm: [] for arm in records}
            training_arrays = c4_predictions._training_arrays(population["train"][:3], parent)
            for seed in TRAINING_SEEDS:
                if selected[parent, seed][0]["context"] != {**context, "training_seed": seed}:
                    raise ValueError(f"{parent} seed {seed}: incompatible C5 contexts")
                item, fit, pred = _record(parent, seed, selected[parent, seed], rows, kinds, roots)
                output = _parent_output(store, parent, seed, fit, pred, population, training_arrays, item)
                if output is not None:
                    runs[parent].append(_run(item, output["test"], test, None))
                records[parent].append(item)
                for tag, child in children.items():
                    method = tag.split("-")[0].upper()
                    receipt, child_fit, child_pred = _record(child, seed, selected[child, seed], rows, kinds, roots)
                    for key in ("fit_node_id", "fit_run_id", "prediction_node_id", "prediction_run_id"):
                        receipt["parent_" + key] = item[key]
                    if output is None and kinds.get(child_fit["run_id"]) != "dependency":
                        raise ValueError(f"{child_fit['run_id']}: child fit disagrees with failed parent prediction")
                    post = _child_output(store, method, child_fit, child_pred, item, output, population, receipt)
                    if post is not None:
                        runs[child].append(_run(receipt, post["test"], test, method))
                    records[child].append(receipt)
            stable = _stability(parent, None, runs[parent], records[parent])
            for tag, child in children.items():
                method = tag.split("-")[0].upper()
                paired = sorted({r.block_id for r in runs[child]} & {r.block_id for r in runs[parent]})
                account = {"arms": {a: _counts(records[a]) for a in (child, parent)}, "paired_seeds": paired,
                           "excluded_seeds": sorted(set(TRAINING_SEEDS) - set(paired)),
                           "inputs": records[child] + records[parent], "seed_stability": {parent: stable, child:
                               _stability(parent, method, runs[child], records[child], stable)},
                           "manifest_id": manifest_id, "gates_sha256": ledger_sha, "split_manifest_id": context["split_manifest_id"],
                           "split_sha256": context["split_file_sha256"], "test_rows": len(test[0]), "test_entities": len(set(test[3]))}
                yield dataset, tag, runs[child], runs[parent], account
