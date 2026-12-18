"""Verify C4 matched oracle/comparator fits and their p0 decisions on s0."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from research.frozen import decision_state
from research.methods import classical
from research.registry import recipe
from scripts import c3_predictions, campaign_predictions as reader, check_campaign_progress as progress
from scripts.controlled_campaign import MANIFEST
from scripts.paired_statistics import PredictionRun
from scripts.run_bootstrap_pilot import align_test_output
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


C4_ARMS = {f"eg-{family.lower()}-{arm.lower()}": (f"EG-{family}", f"{arm}-{family}")
           for family in ("LR", "RF") for arm in ("B", "RW")}
TRAINING_SEEDS = reader.TRAINING_SEEDS
REDUCTION = {"constraint": "EqualizedOdds", "difference_bound": .01, "eps": .01, "max_iter": 50,
             "nu": None, "eta0": 2., "run_linprog_step": True, "sample_weight_name": "sample_weight"}


def _selected_nodes(controlled, datasets, arms):
    fits = {}
    cells = {dataset: {} for dataset in datasets}
    for node in controlled.values():
        spec = node["spec"]
        if (node["kind"] == "fit" and "A" in node["experiments"] and spec["system"] in arms
                and spec["dataset"] in cells and spec["split_seed"] == 2000 and spec["repeat_id"] == 0
                and spec["encoding"] == "onehot" and spec["include_protected"] is True):
            if spec["recipe"] != recipe(spec["system"]) or node["dependencies"] or spec["threads"] != 6:
                raise ValueError(f"{node['node_id']}: C4 fit recipe differs")
            fits[node["node_id"]] = node
    for node in controlled.values():
        spec = node["spec"]
        if (node["kind"] != "prediction" or "A" not in node["experiments"]
                or spec["prediction_seed"] != 3000 or spec["fitted_id"] not in fits):
            continue
        fit = fits[spec["fitted_id"]]
        parent = fit["spec"]
        selected = cells[parent["dataset"]]
        key = parent["system"], parent["training_seed"]
        if (key in selected or node["dependencies"] != [fit["node_id"]]
                or node["context"] != fit["context"] or "test" not in spec["partitions"]):
            raise ValueError(f"{node['node_id']}: C4 prediction parent or context differs")
        selected[key] = fit, node
    expected = {(arm, seed) for arm in arms for seed in TRAINING_SEEDS}
    if len(fits) != len(cells) * len(expected) or any(selected.keys() != expected for selected in cells.values()):
        raise ValueError("Expected one C4 fit and one p0 prediction per dataset, arm and seed")
    return cells


def _receipts(store, datasets, arms):
    if (store / ".executor-lease").exists():
        raise ValueError(f"Campaign executor lease is present in {store}")
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    progress.require(sha256(raw).hexdigest() == registration["manifest_sha256"], MANIFEST, "manifest checksum differs")
    manifest = json.loads(raw)
    progress.require(manifest["manifest_id"] == registration["manifest_id"], MANIFEST, "manifest identity differs")
    ledger_bytes = (json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    ledger_sha = sha256(ledger_bytes).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    cells = _selected_nodes(controlled, datasets, arms)
    wanted = {n["node_id"] for selected in cells.values() for pair in selected.values() for n in pair}
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], ledger_sha, controlled, wanted, False)
    progress.require(rows.keys() == wanted, store, "missing C4 fit or prediction receipt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    kinds = progress.failure_types(failures, rows, controlled, store)
    return cells, rows, kinds, manifest["manifest_id"], ledger_sha


def _training_arrays(training, arm):
    ids, labels, groups = training
    weights = classical.reweighing_weights(labels, groups) if arm.startswith("RW-") else np.ones(len(ids))
    return {"source_sample_ids": ids, "source_labels": labels, "source_groups": groups,
            "fit_sample_ids": ids, "fit_labels": labels, "fit_groups": groups, "fit_instance_weights": weights}


def _verify_recipe(arm, seed, adapter, diagnostics, eg_source):
    method, family = arm.split("-")
    expected_method = {"EG": "eg", "B": "baseline", "RW": "reweighing"}[method]
    estimator = classical._make_estimator(family, seed, 6, {}).get_params(deep=False)
    if (adapter["model_name"] != family or adapter["method"] != expected_method or adapter["training_seed"] != seed
            or adapter["estimator"] != estimator or adapter["threads"] != 6 or adapter["sklearn_version"] != "1.8.0"
            or diagnostics["frozen_state"] != decision_state(arm, {}) or diagnostics["validation_or_test_used_for_training"]):
        raise ValueError(f"{arm} {seed}: estimator recipe, training seed or frozen prediction path differs")
    if method == "EG" and (adapter["reduction"] != REDUCTION or adapter["probability_adapter"] != eg_source
                           or adapter["eg_probability_contract"] != classical.EG_PROBABILITY_POLICY
                           or diagnostics["oracle_cloning"] != "sklearn.base.clone; each oracle receives identical declared estimator seed"):
        raise ValueError(f"{arm} {seed}: reduction or oracle estimator path differs")


def _eg_run(store, row, fit_id, seed, test, fit_diag):
    diag = json.loads(reader._checked_bytes(store, row, "diagnostics.json"))
    semantics = diag["score_semantics"]["test"]
    if (diag["fitted_run_id"] != fit_id or semantics != "decision_probability"
            or semantics != fit_diag["score_semantics"]["test"] or diag["frozen_state"] != fit_diag["frozen_state"]):
        raise ValueError(f"{row['run_id']}: EG fitted parent, frozen state or score semantics differ")
    ids, truth, groups, entities = test
    with np.load(BytesIO(reader._checked_bytes(store, row, "predictions.npz")), allow_pickle=False) as arrays:
        labels, scores = align_test_output(arrays, ids, truth, groups)
        raw = arrays["test_extra_raw_eg_decision_probabilities"]
        effective, audit = classical.canonicalize_eg_decision_probabilities(raw, list(fit_diag["mixture_weights"].values()))
        if (not np.array_equal(arrays["test_sample_ids"], ids)
                or not np.array_equal(arrays["test_extra_eg_upper_endpoint_correction"], raw > 1.)
                or audit != fit_diag["eg_probability_observations"].get(audit["raw_sha256"])
                or not np.array_equal(scores, effective)
                or not np.array_equal(labels, effective >= np.random.RandomState(3000).rand(len(scores)))):
            raise ValueError(f"{row['run_id']}: EG effective probabilities or p0 decisions differ from replay")
    return PredictionRun(run_id=row["run_id"], block_id=seed, observation_ids=ids, y_true=truth, groups=groups,
                         entity_ids=entities, decisions=labels, scores=scores, score_semantics=semantics)


def _stability(arm, runs):
    distinct_scores = len({r.scores.tobytes() for r in runs})
    distinct_decisions = len({np.asarray(r.decisions, dtype=np.int8).tobytes() for r in runs})
    lr = arm.endswith("-LR")
    sources = ["research/campaign_stages.py", "research/methods/classical.py", "research/frozen.py"]
    if lr:
        sources.append("sklearn/linear_model/_logistic.py")
        path = ("The s0 rows and preprocessing are fixed. In scikit-learn 1.8.0 the registered "
                "lbfgs logistic estimator starts at zero and calls L-BFGS-B without drawing from its training seed. ")
    else:
        path = "The registered 100-tree random forest uses the paired training seed as its random_state. "
    if arm.startswith("EG-"):
        sources += ["fairlearn/reductions/_exponentiated_gradient/exponentiated_gradient.py",
                    "fairlearn/reductions/_exponentiated_gradient/_lagrangian.py"]
        path += ("Fairlearn 0.14.0 sets the oracle targets and weights from signed costs. It clones the declared "
                 "estimator, or uses a constant classifier for single-class targets. The dual updates and HiGHS "
                 "linear programs receive no training seed. The mixture produces positive-decision probabilities. "
                 "Bernoulli decisions use the separate fixed prediction seed 3000.")
    else:
        if arm.startswith("RW-"):
            path += "Reweighing uses the fixed training group's and label's joint and marginal counts. "
        path += "The saved favorable-class probabilities use a fixed decision threshold of 0.5."
    return {"training_seeds_observed": len(runs), "distinct_score_vectors": distinct_scores,
            "distinct_decision_vectors": distinct_decisions, "training_seed_insensitivity_verified":
            lr and len(runs) == 30 and distinct_scores == distinct_decisions == 1,
            "path_evidence": path, "sources": sources}


def _read_arms(store, selected, rows, kinds, context, arms, training, test, eg_source):
    records = {arm: [] for arm in arms}
    runs = {arm: {} for arm in arms}
    preprocessors = {}
    for arm in arms:
        training_arrays = _training_arrays(training, arm)
        for seed in TRAINING_SEEDS:
            fit, pred = selected[arm, seed]
            if fit["context"] != {**context, "training_seed": seed}:
                raise ValueError(f"{arm} {seed}: incompatible C4 cell contexts")
            parent, row = rows[fit["node_id"]], rows[pred["node_id"]]
            fit_id, run_id = parent["run_id"], row["run_id"]
            item = {"system": arm, "training_seed": seed, "fit_node_id": fit["node_id"], "fit_run_id": fit_id,
                    "fit_status": parent["status"], "prediction_node_id": pred["node_id"], "prediction_run_id": run_id}
            if parent["status"] == "success":
                resolved = json.loads(reader._checked_bytes(store, parent, "resolved_params.json"))
                diag = json.loads(reader._checked_bytes(store, parent, "diagnostics.json"))
                _verify_recipe(arm, seed, resolved["adapter"], diag, eg_source)
                c3_predictions._verify_fit(store, parent, (training_arrays, None))
                family = arm.split("-")[1]
                processor = canonical_hash([resolved["preprocessing"], resolved["adapter"]["feature_names"]])
                if preprocessors.setdefault(family, processor) != processor:
                    raise ValueError(f"{arm} seed {seed}: fitted preprocessing differs within family")
                item.update(fit_training_sha256=parent["checksums"]["training.npz"],
                            fit_diagnostics_sha256=parent["checksums"]["diagnostics.json"],
                            fit_resolved_params_sha256=parent["checksums"]["resolved_params.json"],
                            estimator_sha256=canonical_hash(resolved["adapter"]["estimator"]))
            elif kinds.get(run_id) != "dependency":
                raise ValueError(f"{run_id}: prediction disagrees with failed parent")
            if row["status"] == "success":
                if arm.startswith("EG-"):
                    run = _eg_run(store, row, fit_id, seed, test, diag)
                else:
                    run = reader._completed_run(store, row, fit_id, seed, *test)
                runs[arm][seed] = run
                item.update(prediction_status="completed", predictions_sha256=row["checksums"]["predictions.npz"])
            else:
                item.update(prediction_status="blocked" if kinds[run_id] == "dependency" else "failed",
                            failure_sha256=row["checksums"]["failure.json"])
            records[arm].append(item)
    return runs, records


def iter_c4_pairs(store, datasets=reader.DATASETS, tags=None):
    """Yield matched comparisons while verifying each selected arm only once."""
    store, datasets = Path(store), tuple(datasets)
    tags = tuple(C4_ARMS if tags is None else tags)
    for chosen, allowed in ((datasets, reader.DATASETS), (tags, C4_ARMS)):
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(allowed):
            raise ValueError(f"Expected distinct selections from {tuple(allowed)}")
    arms = sorted({arm for tag in tags for arm in C4_ARMS[tag]})
    eg_source = classical._check_eg_source()
    cells, rows, kinds, manifest_id, ledger_sha = _receipts(store, datasets, arms)
    for dataset, selected in cells.items():
        context = selected[arms[0], TRAINING_SEEDS[0]][0]["context"]
        training, test = c3_predictions._populations(dataset, context)
        runs, records = _read_arms(store, selected, rows, kinds, context, arms, training, test, eg_source)
        stats = {arm: _stability(arm, list(runs[arm].values())) for arm in arms}
        counts = {arm: {"planned": len(items), "failed_fits": sum(i["fit_status"] == "failed" for i in items),
                        **{s: sum(i["prediction_status"] == s for i in items) for s in ("completed", "blocked", "failed")}}
                  for arm, items in records.items()}
        for tag in tags:
            left, right = C4_ARMS[tag]
            paired = sorted(runs[left].keys() & runs[right].keys())
            account = {"arms": {arm: counts[arm] for arm in (left, right)}, "paired_seeds": paired,
                       "excluded_seeds": sorted(set(TRAINING_SEEDS) - set(paired)), "inputs": records[left] + records[right],
                       "seed_stability": {arm: stats[arm] for arm in (left, right)},
                       "manifest_id": manifest_id, "gates_sha256": ledger_sha, "split_manifest_id": context["split_manifest_id"],
                       "split_sha256": context["split_file_sha256"], "test_rows": len(test[0]), "test_entities": len(set(test[3]))}
            yield dataset, tag, list(runs[left].values()), list(runs[right].values()), account
