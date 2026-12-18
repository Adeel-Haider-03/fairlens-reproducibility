"""Read registered Experiment A, s0, p0 predictions for C1 and C2 comparisons."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from research.data import load_dataset, sha256_file
from research.registry import FAMILIES, recipe
from research.splits import split_indices
from scripts import check_campaign_progress as progress
from scripts.controlled_campaign import MANIFEST
from scripts.paired_statistics import PredictionRun
from scripts.review_split_inputs import check_split
from scripts.run_bootstrap_pilot import align_test_output
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


DATASETS = ("german", "compas", "taiwan", "adult")
TRAINING_SEEDS = range(1000, 1030)


def _arms(family):
    return ("ADB", "NN") if family == "NN" else (f"RW-{family}", f"B-{family}")


def _selected_nodes(controlled, dataset="german", family="RF"):
    """Identify each direct prediction through its registered parent fit."""
    arms = _arms(family)
    neural_recipes = {arm: recipe(arm, epochs=50, adversary_weight=.1) for arm in arms} if family == "NN" else {}
    fits = {}
    for node in controlled.values():
        spec = node["spec"]
        if (node["kind"] == "fit" and "A" in node["experiments"]
                and spec["dataset"] == dataset and spec["split_seed"] == 2000
                and spec["repeat_id"] == 0 and spec["system"] in arms
                and spec["encoding"] == "onehot" and spec["include_protected"] is True
                and (not neural_recipes or spec["recipe"] == neural_recipes[spec["system"]])):
            fits[node["node_id"]] = node

    cells = {}
    for prediction in controlled.values():
        spec = prediction["spec"]
        if (prediction["kind"] != "prediction" or "A" not in prediction["experiments"]
                or spec["prediction_seed"] != 3000 or spec["fitted_id"] not in fits):
            continue
        fit = fits[spec["fitted_id"]]
        key = (fit["spec"]["system"], fit["spec"]["training_seed"])
        if (key in cells or fit["dependencies"] or prediction["dependencies"] != [fit["node_id"]]
                or prediction["context"] != fit["context"] or "test" not in spec["partitions"]):
            raise ValueError(f"Ambiguous or incompatible Experiment A prediction for {key}")
        cells[key] = (fit, prediction)
    expected = {(arm, seed) for arm in arms for seed in TRAINING_SEEDS}
    if set(cells) != expected or len(fits) != len(expected):
        raise ValueError("Expected exactly one fit and one p0 prediction per arm for all 30 seeds")
    return cells


def _checked_bytes(store, row, name):
    path = store / row["run_id"] / name
    content = path.read_bytes()
    progress.require(sha256(content).hexdigest() == row["checksums"][name], path, "checksum differs")
    return content


def _completed_run(store, row, fit_id, seed, ids, truth, groups, entities):
    diagnostics = json.loads(_checked_bytes(store, row, "diagnostics.json"))
    semantics = diagnostics["score_semantics"]["test"]
    if diagnostics["fitted_run_id"] != fit_id or semantics != "outcome_probability":
        raise ValueError(f"{row['run_id']}: incompatible parent or test score semantics")
    with np.load(BytesIO(_checked_bytes(store, row, "predictions.npz")), allow_pickle=False) as arrays:
        decisions, scores = align_test_output(arrays, ids, truth, groups)
    valid_probabilities = (scores.dtype.kind in "fiu" and np.isfinite(scores).all()
                           and ((0 <= scores) & (scores <= 1)).all())
    if not valid_probabilities or not np.array_equal(decisions, scores >= 0.5):
        raise ValueError(f"{row['run_id']}: invalid decision or probability")
    return PredictionRun(run_id=row["run_id"], block_id=seed, observation_ids=ids, y_true=truth,
                         groups=groups, entity_ids=entities, decisions=decisions, scores=scores,
                         score_semantics=semantics)


def _verified_inputs(store, datasets, families):
    if (store / ".executor-lease").exists():
        raise ValueError(f"Campaign executor lease is present in {store}")
    ledger, report = verified_ledger(FROZEN, require_frozen=True)
    manifest = progress.read_json(MANIFEST)
    body = {key: value for key, value in manifest.items() if key != "manifest_id"}
    progress.require(canonical_hash(body) == manifest["manifest_id"] == report["manifest_id"], MANIFEST,
                     "manifest differs from frozen registration")
    ledger_bytes = (json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    ledger_sha = sha256(ledger_bytes).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    selections = {(dataset, family): _selected_nodes(controlled, dataset, family)
                  for dataset in datasets for family in families}
    wanted = {node["node_id"] for cells in selections.values() for pair in cells.values() for node in pair}
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], ledger_sha, controlled, wanted, False)
    progress.require(rows.keys() == wanted, store, "missing selected fit or prediction receipt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    kinds = progress.failure_types(failures, rows, controlled, store)
    return selections, rows, kinds, manifest["manifest_id"], ledger_sha


def _test_population(dataset, base_context):
    data = load_dataset(dataset, root=ROOT)
    checked_split = check_split(data, 2000, base_context)
    for name, digest in base_context["source_sha256"].items():
        source = ROOT / "data/sources" / name
        progress.require(sha256_file(source) == digest, source, "source differs from frozen registration")
    split = progress.read_json(ROOT / base_context["split_path"])
    if split["manifest_id"] != checked_split["split_manifest_id"]:
        raise ValueError(f"Registered {dataset} split changed during verification")
    indices = split_indices(split, data)["test"]
    return tuple(np.asarray(vector)[indices] for vector in
                 (data.sample_ids, data.labels, data.groups, data.entity_ids))


def _load_comparison(store, family, cells, rows, kinds, base_context, population, manifest_id, ledger_sha):
    arms = _arms(family)
    ids, truth, groups, entities = population
    runs = {arm: {} for arm in arms}
    counts = {arm: {"planned": len(TRAINING_SEEDS), "completed": 0, "failed": 0, "blocked": 0,
                    "failed_fits": 0} for arm in arms}
    inputs = []
    for seed in TRAINING_SEEDS:
        for arm in arms:
            fit, prediction = cells[arm, seed]
            if fit["context"] != {**base_context, "training_seed": seed}:
                raise ValueError(f"{arm} seed {seed}: experiment contexts differ")
            parent = rows[fit["node_id"]]
            row = rows[prediction["node_id"]]
            fit_id, run_id = parent["run_id"], row["run_id"]
            if parent["status"] == "failed":
                counts[arm]["failed_fits"] += 1
                if kinds.get(run_id) != "dependency":
                    raise ValueError(f"{run_id}: prediction disagrees with its failed fit")
            item = {"system": arm, "training_seed": seed, "fit_node_id": fit["node_id"],
                    "fit_run_id": fit_id, "fit_status": parent["status"],
                    "prediction_node_id": prediction["node_id"], "prediction_run_id": run_id}
            if row["status"] == "success":
                state = "completed"
                runs[arm][seed] = _completed_run(store, row, fit_id, seed, ids, truth, groups, entities)
                item["predictions_sha256"] = row["checksums"]["predictions.npz"]
            else:
                state = "blocked" if kinds[run_id] == "dependency" else "failed"
                item["failure_sha256"] = row["checksums"]["failure.json"]
            counts[arm][state] += 1
            inputs.append({**item, "prediction_status": state})
    left, right = (runs[arm] for arm in arms)
    paired = sorted(left.keys() & right.keys())
    accounting = {"arms": counts, "paired_seeds": paired,
                  "excluded_seeds": sorted(set(TRAINING_SEEDS) - set(paired)), "inputs": inputs,
                  "manifest_id": manifest_id, "gates_sha256": ledger_sha,
                  "split_manifest_id": base_context["split_manifest_id"], "split_sha256": base_context["split_file_sha256"],
                  "test_rows": len(ids), "test_entities": len(set(entities))}
    return list(left.values()), list(right.values()), accounting


def _iter_pairs(store, datasets, families, allowed_families):
    store = Path(store)
    datasets, families = tuple(datasets), tuple(families)
    for selection, allowed in ((datasets, DATASETS), (families, allowed_families)):
        if not selection or len(set(selection)) != len(selection) or set(selection) - set(allowed):
            raise ValueError(f"Expected a nonempty selection of distinct values from {allowed}")
    selections, rows, kinds, manifest_id, ledger_sha = _verified_inputs(store, datasets, families)
    for dataset in datasets:
        first = selections[dataset, families[0]]
        base_context = first[_arms(families[0])[0], TRAINING_SEEDS[0]][0]["context"]
        population = _test_population(dataset, base_context)
        for family in families:
            left, right, accounting = _load_comparison(
                store, family, selections[dataset, family], rows, kinds,
                base_context, population, manifest_id, ledger_sha)
            yield dataset, family, left, right, accounting


def iter_c1_pairs(store, datasets=DATASETS, families=FAMILIES):
    """Yield dataset, family, completed RW and B runs, and matched-seed accounting."""
    yield from _iter_pairs(store, datasets, families, FAMILIES)


def iter_c2_pairs(store, datasets=DATASETS):
    """Yield dataset, 'NN', completed ADB and NN runs, and matched-seed accounting."""
    yield from _iter_pairs(store, datasets, ("NN",), ("NN",))


def load_german_rf_pairs(store):
    """Return matched German RW-RF and B-RF runs for the original comparison."""
    _, _, left, right, accounting = next(iter_c1_pairs(store, datasets=("german",), families=("RF",)))
    paired = set(accounting["paired_seeds"])
    return ([run for run in left if run.block_id in paired],
            [run for run in right if run.block_id in paired], accounting)
