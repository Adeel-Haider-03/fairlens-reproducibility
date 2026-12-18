"""Read the validation and test predictions supplied to Experiment A's strict CEO fits."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from research.artifacts import canonical_hash
from research.data import load_spec
from research.methods.postprocessing import _scored_validation_hash
from research.registry import CORE
from scripts import c4_predictions as c4, c5_predictions as c5, c7_predictions as c7
from scripts import campaign_predictions as reader, f_predictions, p_predictions
from scripts.verify_analysis_snapshot import ROOT


SEEDS = tuple(reader.TRAINING_SEEDS)
TAGS = tuple(f"ceo-{parent.lower()}" for parent in CORE)
PARTS = ("validation", "test")


def _check_cell(dataset, parent, seed, context, pair, child):
    """Require actual C5 lineage and the unmodified s0, p0 parent scores."""
    expected = {**context, "training_seed": seed}
    if (expected["dataset"] != dataset or expected["encoding"] != "onehot"
            or expected["include_protected"] is not True or expected["repeat_id"] != 0
            or any(n["context"] != expected for n in (*pair, *child))):
        raise ValueError(f"{dataset} {parent} {seed}: inconsistent calibration context")
    fit, prediction = pair
    post, output = child
    spec = post["spec"]
    if (fit["spec"]["system"] != parent or fit["spec"]["training_seed"] != seed
            or fit["spec"]["split_seed"] != 2000 or spec["parent_fit_id"] != fit["node_id"]
            or spec["parent_prediction_id"] != prediction["node_id"]
            or post["dependencies"] != [prediction["node_id"]] or spec["method"] != "CEO"
            or spec["fit_partition"] != "validation" or spec["parent_score_transform"] != "none"
            or spec["ceo_validity"] != "strict" or spec["fit_prediction_seed"] != 3000):
        raise ValueError(f"{dataset} {parent} {seed}: wrong calibration parent or rule")
    for source, request in ((fit, prediction), (post, output)):
        if (request["dependencies"] != [source["node_id"]]
                or request["spec"] != {"fitted_id": source["node_id"], "prediction_seed": 3000,
                                       "partitions": list(PARTS)}):
            raise ValueError(f"{dataset} {parent} {seed}: wrong calibration prediction assignment")


def _fit_copy(store, fit, item):
    """Each successful p0 request must reproduce the fit's stored reference payload."""
    reader._checked_bytes(store, fit, "predictions.npz")
    if fit["checksums"]["predictions.npz"] != item["predictions_sha256"]:
        raise ValueError(f"{item['system']}: p0 output differs from fit")


def _read(store, dataset, parent, seed, selected, context, rows, kinds, roots, population, training, schema):
    name = f"CEO({parent})"
    pair, child = selected[parent, seed], selected[name, seed]
    _check_cell(dataset, parent, seed, context, pair, child)
    item, fit, pred = c5._record(parent, seed, pair, rows, kinds, roots)
    receipt, child_fit, child_pred = c5._record(name, seed, child, rows, kinds, roots)
    for obj in (item, receipt):
        obj.update(split_seed=2000, prediction_seed=3000)
    receipt.update({"parent_" + k: item[k] for k in c7.PARENT_IDS})
    if item["prediction_status"] != "completed":
        raise ValueError(f"{dataset} {parent} {seed}: missing registered calibration input")

    diag = p_predictions._direct(store, parent, pair[0], fit, item, training, schema, None)
    if diag["score_semantics"] != dict.fromkeys(PARTS, "outcome_probability"):
        raise ValueError(f"{parent}: unsupported calibration score type")
    if parent.endswith(("-LR", "-RF")):
        params = c5._checked_json(store, fit, "resolved_params.json")
        item["estimator_sha256"] = canonical_hash(params["adapter"]["estimator"])
    output = c5._parent_output(store, parent, seed, fit, pred, population, training, item)
    _fit_copy(store, fit, item)
    parts = {}
    for part in PARTS:
        run = c5._run(item, output[part], population[part], None)
        item[f"scored_{part}_sha256"] = _scored_validation_hash(run.scores, run.y_true, run.groups)
        parts[part] = run

    # A failed child has no calibration payload. Its rates are still checkable
    # against its parent's saved validation output, and both parent partitions count.
    c5._child_output(store, "CEO", child_fit, child_pred, item, output, population, receipt)
    failed = child_fit["status"] == "failed"
    if failed:
        if (receipt["fit_failure_class"] != "numerical" or receipt["prediction_status"] != "blocked"
                or receipt["root_failure"]["run_id"] != child_fit["run_id"]):
            raise ValueError(f"{name} {seed}: inconsistent calibration failure chain")
        rates = c5._checked_json(store, child_fit, "failure.json")["diagnostics"]
    else:
        if receipt["scored_validation_sha256"] != item["scored_validation_sha256"]:
            raise ValueError(f"{name} {seed}: CEO scored a different validation input")
        rates = c5._checked_json(store, child_fit, "diagnostics.json")
        if receipt["prediction_status"] == "completed":
            _fit_copy(store, child_fit, receipt)
    f_predictions._verify_ceo(population["validation"], parts["validation"].scores, rates, failed, receipt)
    return dataset, parent, seed, item, receipt, parts


def iter_calibration(store, datasets=reader.DATASETS, *, workers=4):
    """Yield dataset, parent, training seed, parent and CEO receipts, parent runs by part, and A binding."""
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    cells, rows, kinds, roots, manifest_id, gates = c5._receipts(store, datasets, TAGS)
    expected = len(datasets) * len(CORE) * len(SEEDS) * 4
    if len(rows) != expected or len({r["run_id"] for r in rows.values()}) != expected:
        raise ValueError("Missing or duplicate calibration attempt")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for dataset in datasets:
            selected = cells[dataset]
            context = selected[CORE[0], SEEDS[0]][0]["context"]
            population, schema = c5._populations(dataset, context), load_spec(dataset, ROOT)
            binding = {"manifest_id": manifest_id, "gates_sha256": gates,
                       "split_manifest_id": context["split_manifest_id"], "split_sha256": context["split_file_sha256"],
                       "test_rows": len(population["test"][0]), "test_entities": len(set(population["test"][3]))}
            for parent in CORE:
                training = c4._training_arrays(population["train"][:3], parent)

                def read(seed):
                    return _read(store, dataset, parent, seed, selected, context, rows, kinds, roots,
                                 population, training, schema)

                for row in pool.map(read, SEEDS):
                    yield (*row, binding)
