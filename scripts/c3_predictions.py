"""Verify Experiment A C3 predictions and replay the D17 training-row draws."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from research.data import load_dataset, sha256_file
from research.methods.classical import reweighing_weights
from research.methods.resampling import make_resampling_pair
from research.registry import recipe
from research.splits import split_indices
from scripts import campaign_predictions as reader
from scripts import check_campaign_progress as progress
from scripts.controlled_campaign import MANIFEST
from scripts.review_split_inputs import check_split
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


C3_ARMS = {"rrs-urs": ("RRS-ADB", "URS-ADB"), "rrs-adb": ("RRS-ADB", "ADB"), "urs-adb": ("URS-ADB", "ADB")}
SAMPLING = {"RRS-ADB": "weighted", "URS-ADB": "uniform", "ADB": None}
SAMPLER_SEED = 5000
TRAINING_SEEDS = reader.TRAINING_SEEDS


def _selected_nodes(controlled, datasets):
    fits, cells = {}, {d: {} for d in datasets}
    recipes = {arm: recipe(arm, epochs=50, adversary_weight=.1) for arm in SAMPLING}
    for node in controlled.values():
        spec = node["spec"]
        if (node["kind"] != "fit" or "A" not in node["experiments"] or spec["dataset"] not in cells
                or spec["split_seed"] != 2000 or spec["repeat_id"] != 0 or spec["encoding"] != "onehot"
                or spec["include_protected"] is not True or spec["system"] not in recipes):
            continue
        arm = spec["system"]
        if (spec["recipe"] != recipes[arm] or node["dependencies"]
                or ("sampler_seed" in spec) != bool(SAMPLING[arm])
                or (SAMPLING[arm] and spec["sampler_seed"] != SAMPLER_SEED)):
            raise ValueError(f"{node['node_id']}: incompatible C3 recipe or sampler")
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
            raise ValueError(f"{node['node_id']}: ambiguous C3 prediction or incompatible parent")
        selected[key] = fit, node
    expected = {(arm, seed) for arm in SAMPLING for seed in TRAINING_SEEDS}
    if len(fits) != len(expected) * len(cells) or any(selected.keys() != expected for selected in cells.values()):
        raise ValueError("Expected one C3 fit and p0 prediction per dataset, arm and training seed")
    return cells


def _verified_inputs(store, datasets):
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
    cells = _selected_nodes(controlled, datasets)
    wanted = {n["node_id"] for selected in cells.values() for pair in selected.values() for n in pair}
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], ledger_sha, controlled, wanted, False)
    progress.require(rows.keys() == wanted, store, "missing C3 fit or prediction receipt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    return cells, rows, progress.failure_types(failures, rows, controlled, store), manifest["manifest_id"], ledger_sha


def _populations(dataset, context):
    data = load_dataset(dataset, root=ROOT)
    check_split(data, 2000, context)
    for name, digest in context["source_sha256"].items():
        path = ROOT / "data/sources" / name
        progress.require(sha256_file(path) == digest, path, "source differs from frozen registration")
    split = progress.read_json(ROOT / context["split_path"])
    progress.require(split["manifest_id"] == context["split_manifest_id"], dataset, "split identity differs")
    partitions = split_indices(split, data)
    vectors = data.sample_ids, data.labels, data.groups
    training = tuple(np.asarray(v)[partitions["train"]] for v in vectors)
    test = tuple(np.asarray(v)[partitions["test"]] for v in (*vectors, data.entity_ids))
    return training, test


def _sampling_expectations(training):
    ids, labels, groups = training
    draws = make_resampling_pair(ids, labels, groups, reweighing_weights(labels, groups), sampler_seed=SAMPLER_SEED)
    expected = {}
    for arm, condition in SAMPLING.items():
        draw = draws[condition] if condition else None
        indices = draw.indices if draw else np.arange(len(ids))
        arrays = {"source_sample_ids": ids, "source_labels": labels, "source_groups": groups,
                  "fit_sample_ids": ids[indices], "fit_labels": labels[indices], "fit_groups": groups[indices],
                  "fit_instance_weights": np.ones(len(indices))}
        if draw:
            arrays.update(draw_source_ids=ids[indices], draw_indices=indices)
        expected[arm] = arrays, draw.metadata if draw else None
    return expected


def _verify_fit(store, parent, expected):
    arrays, sampling = expected
    diagnostics = json.loads(reader._checked_bytes(store, parent, "diagnostics.json"))
    if diagnostics["sampling"] != sampling:
        raise ValueError(f"{parent['run_id']}: D17 sampling metadata differs from the registered draw")
    with np.load(BytesIO(reader._checked_bytes(store, parent, "training.npz")), allow_pickle=False) as saved:
        if set(saved.files) != arrays.keys():
            raise ValueError(f"{parent['run_id']}: training array inventory differs")
        for key, expected_values in arrays.items():
            if not np.array_equal(saved[key], expected_values):
                raise ValueError(f"{parent['run_id']}: training array {key} differs from the registered draw")


def _read_arms(store, cells, rows, kinds, context, test, expected):
    records = {arm: [] for arm in SAMPLING}
    runs = {arm: {} for arm in SAMPLING}
    for (arm, seed), (fit, prediction) in sorted(cells.items()):
        if fit["context"] != {**context, "training_seed": seed}:
            raise ValueError(f"{arm} seed {seed}: experiment contexts differ")
        parent, row = rows[fit["node_id"]], rows[prediction["node_id"]]
        fit_id, run_id = parent["run_id"], row["run_id"]
        item = {"system": arm, "training_seed": seed, "fit_node_id": fit["node_id"], "fit_run_id": fit_id,
                "fit_status": parent["status"], "prediction_node_id": prediction["node_id"], "prediction_run_id": run_id}
        if parent["status"] == "success":
            _verify_fit(store, parent, expected[arm])
            item.update(fit_training_sha256=parent["checksums"]["training.npz"],
                        fit_diagnostics_sha256=parent["checksums"]["diagnostics.json"])
        elif kinds.get(run_id) != "dependency":
            raise ValueError(f"{run_id}: prediction disagrees with failed parent")
        if row["status"] == "success":
            runs[arm][seed] = reader._completed_run(store, row, fit_id, seed, *test)
            item.update(prediction_status="completed", predictions_sha256=row["checksums"]["predictions.npz"])
        else:
            state = "blocked" if kinds[run_id] == "dependency" else "failed"
            item.update(prediction_status=state, failure_sha256=row["checksums"]["failure.json"])
        records[arm].append(item)
    return records, runs


def iter_c3_pairs(store, datasets=reader.DATASETS):
    """Yield three comparisons per dataset, reading each fit and prediction once."""
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    cells, rows, kinds, manifest_id, ledger_sha = _verified_inputs(store, datasets)
    for dataset, selected in cells.items():
        context = selected["ADB", TRAINING_SEEDS[0]][0]["context"]
        training, test = _populations(dataset, context)
        expected = _sampling_expectations(training)
        records, runs = _read_arms(store, selected, rows, kinds, context, test, expected)
        weighted = expected["RRS-ADB"][1]
        sampling = {"sampler_seed": SAMPLER_SEED, "training_rows": len(training[0]),
                    "common_uniforms_sha256": canonical_hash(weighted["common_uniforms"]),
                    "source_identity_sha256": weighted["source_identity_sha256"]}
        arm_counts = {arm: {"planned": len(items), "failed_fits": sum(i["fit_status"] == "failed" for i in items),
                            **{state: sum(i["prediction_status"] == state for i in items)
                               for state in ("completed", "failed", "blocked")}}
                      for arm, items in records.items()}
        for comparison, (left, right) in C3_ARMS.items():
            paired = sorted(runs[left].keys() & runs[right].keys())
            accounting = {"arms": {arm: arm_counts[arm] for arm in (left, right)}, "paired_seeds": paired,
                          "excluded_seeds": sorted(set(TRAINING_SEEDS) - set(paired)),
                          "inputs": records[left] + records[right], "sampling": sampling,
                          "manifest_id": manifest_id, "gates_sha256": ledger_sha,
                          "split_manifest_id": context["split_manifest_id"], "split_sha256": context["split_file_sha256"],
                          "test_rows": len(test[0]), "test_entities": len(set(test[3]))}
            yield dataset, comparison, list(runs[left].values()), list(runs[right].values()), accounting
