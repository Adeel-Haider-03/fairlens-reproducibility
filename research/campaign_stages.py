"""Adapters from bound registry nodes to immutable stage payloads."""
from pathlib import Path

import numpy as np

from research.apply_policies import SavedRun, selection_payload, _metrics
from research.frozen import decision_state, replay
from research.run import FrozenScoresParent, _preprocessing_state, _record_predictions


def method_spec(spec):
    """Translate only reviewed recipes, never silently accept arbitrary overrides."""
    from research.registry import recipe
    name, declared = spec["system"], spec["recipe"]
    epochs = declared.get("num_epochs", 50)
    weight = declared.get("adversary_loss_weight", .1)
    if declared != recipe(name, epochs, weight):
        raise ValueError("Unrecognized registry recipe")
    if name in {"NN", "ADB", "URS-ADB", "RRS-ADB"}:
        return {"id": name, "family": "NN" if name == "NN" else "ADB",
                "method": {"URS-ADB": "uniform_resampling", "RRS-ADB": "weighted_resampling"}.get(name, "neural"),
                "params": {"num_epochs": epochs, "batch_size": 256, "classifier_num_hidden_units": 200,
                           "adversary_loss_weight": weight}}
    arm, family = name.split("-", 1)
    return {"id": name, "family": family, "method": {"B": "baseline", "RW": "reweighing", "EG": "eg"}[arm]}


def fit_payload(node, root):
    from research.data import load_dataset
    from research.splits import load_split_manifest, split_indices
    from research.preprocessing import fit_preprocessor
    from research.methods.classical import fit_classical, reweighing_weights
    from research.methods.neural import fit_neural
    from research.methods.resampling import make_resampling_pair

    spec, context = node["spec"], node["context"]
    request = method_spec(spec)
    data = load_dataset(spec["dataset"], root=Path(root))
    manifest = load_split_manifest(Path(root) / context["split_path"], data)
    if manifest["manifest_id"] != context["split_manifest_id"]:
        raise ValueError("Split changed since binding")
    partitions = split_indices(manifest, data)
    train = partitions["train"]
    processor = fit_preprocessor(data.frame.iloc[train], data.groups[train],
        numeric_features=data.metadata["numeric_features"], categorical_features=data.metadata["categorical_features"],
        protected_source_columns=data.metadata["protected_source_columns"], encoding=spec["encoding"],
        include_protected=spec["include_protected"], scale_numeric=spec["recipe"]["scale_numeric"])
    matrices = {part: processor.transform(data.frame.iloc[rows], data.groups[rows]) for part, rows in partitions.items()}
    fitting_rows, sampling = np.arange(len(train)), None
    training = {"source_sample_ids": data.sample_ids[train], "source_labels": data.labels[train], "source_groups": data.groups[train]}
    if request["method"] in {"weighted_resampling", "uniform_resampling"}:
        pair = make_resampling_pair(data.sample_ids[train], data.labels[train], data.groups[train],
                                   reweighing_weights(data.labels[train], data.groups[train]), sampler_seed=spec["sampler_seed"])
        draw = pair["weighted" if request["method"] == "weighted_resampling" else "uniform"]
        fitting_rows, sampling = draw.indices, draw.metadata
        training.update({"draw_source_ids": data.sample_ids[train][fitting_rows], "draw_indices": fitting_rows})
    weights = reweighing_weights(data.labels[train], data.groups[train]) if request["method"] == "reweighing" else None
    training.update({"fit_sample_ids": data.sample_ids[train][fitting_rows],
                     "fit_labels": data.labels[train][fitting_rows], "fit_groups": data.groups[train][fitting_rows],
                     "fit_instance_weights": np.ones(len(fitting_rows)) if weights is None else weights})
    kwargs = {"feature_names": processor.feature_names_out, "training_seed": spec["training_seed"],
              "threads": spec["threads"], "params": request.get("params", {})}
    model = None
    try:
        if request["family"] in {"NN", "ADB"}:
            model = fit_neural(matrices["train"][fitting_rows], data.labels[train][fitting_rows], data.groups[train][fitting_rows],
                               debias=request["family"] == "ADB", **kwargs)
        else:
            model = fit_classical(request["family"], matrices["train"], data.labels[train], data.groups[train],
                                  method=request["method"], sample_weights=weights, **kwargs)
        arrays, metrics, semantics = _record_predictions(model, matrices, data, partitions, 3000)
        frozen = decision_state(spec["system"], model.diagnostics)
        _verify_reference_prediction(frozen, arrays, semantics)
        return {"resolved_params": {"adapter": model.resolved_params, "preprocessing": _preprocessing_state(processor)},
                "diagnostics": {**model.diagnostics, "sampling": sampling, "score_semantics": semantics,
                                "frozen_state": frozen, "frozen_observations_only": True},
                "predictions": arrays, "metrics": metrics, "training": training}
    finally:
        if model is not None:
            model.close()


def _verify_reference_prediction(state, arrays, semantics):
    for part in ("validation", "test"):
        predicted = replay(state, arrays, part, 3000, semantics[part])
        if not (np.array_equal(predicted.labels, arrays[f"{part}_labels"])
                and np.array_equal(predicted.scores, arrays[f"{part}_scores"])):
            raise ValueError("Frozen decision state fails exact upstream replay")


def _check_source(node, source):
    if source.config.get("context") != node["context"]:
        raise ValueError("Dependency data/split/representation/repeat context differs")
    if source.status != "success":
        raise DependencyFailure(source.run_id, source.failure)


class DependencyFailure(RuntimeError):
    def __init__(self, run_id, failure):
        super().__init__(f"Required dependency failed: {run_id}")
        self.diagnostics = {"failure_class": "dependency", "parent_id": run_id, "parent_failure": failure}


def postprocess_payload(node, source):
    from research.methods.postprocessing import fit_postprocessor
    _check_source(node, source)
    arrays = source.arrays()
    if set(arrays["validation_sample_ids"]) & set(arrays["test_sample_ids"]):
        raise ValueError("Validation/test rows overlap")
    if node["spec"]["parent_score_transform"] == "legacy_clip_0.001_0.999":
        for part in ("validation", "test"):
            arrays[f"{part}_scores"] = np.clip(arrays[f"{part}_scores"], .001, .999)
            arrays[f"{part}_labels"] = (arrays[f"{part}_scores"] >= .5).astype(int)
    frozen = FrozenScoresParent(arrays, source.diagnostics["score_semantics"]["validation"])
    count = len(arrays["validation_sample_ids"])
    method = node["spec"]["method"]
    model = fit_postprocessor(method, frozen, np.arange(count).reshape(-1, 1),
        arrays["validation_y_true"], arrays["validation_groups"], ["saved_parent_row"],
        3000, parent_id=source.run_id,
        cost_constraint=node["spec"]["parameters"].get("cost_constraint"),
        ceo_validity=node["spec"].get("ceo_validity", "strict"))
    output, semantics = {}, {}
    for part in ("validation", "test"):
        n = len(arrays[f"{part}_sample_ids"])
        offset = 0 if part == "validation" else count
        result = model.predict(np.arange(offset, offset+n).reshape(-1, 1), arrays[f"{part}_groups"], 3000)
        for field in ("sample_ids", "y_true", "groups", "original_labels", "original_groups"):
            key = f"{part}_{field}"
            if key in arrays:
                output[key] = arrays[key]
        output[f"{part}_labels"], output[f"{part}_scores"] = result.labels, result.scores
        for key, value in result.extra.items():
            if isinstance(value, np.ndarray):
                output[f"{part}_extra_{key}"] = value
        semantics[part] = result.score_semantics
    state = decision_state(method, model.diagnostics)
    _verify_reference_prediction(state, output, semantics)
    return {"resolved_params": model.resolved_params,
            "diagnostics": {**model.diagnostics, "score_semantics": semantics, "frozen_state": state,
                            "parent_prediction_id": source.run_id, "parent_outputs_reused": True},
            "predictions": output, "metrics": _metrics(output, semantics),
            "training": {"fit_sample_ids": arrays["validation_sample_ids"]}}


def prediction_payload(node, source):
    _check_source(node, source)
    arrays = source.arrays()
    semantics = source.diagnostics["score_semantics"]
    seed = node["spec"]["prediction_seed"]
    for part in ("validation", "test"):
        result = replay(source.diagnostics["frozen_state"], arrays, part, seed, semantics[part])
        arrays[f"{part}_labels"], arrays[f"{part}_scores"] = result.labels, result.scores
        for key, value in result.extra.items():
            arrays[f"{part}_extra_{key}"] = value
    return {"resolved_params": {"prediction_seed": seed, "fitted_run_id": source.run_id, "refits": 0},
            "diagnostics": {"score_semantics": semantics, "frozen_state": source.diagnostics["frozen_state"],
                            "fitted_run_id": source.run_id, "refits": 0, "frozen_observations_only": True},
            "predictions": arrays, "metrics": _metrics(arrays, semantics)}


def policy_payload(node, sources):
    from research.policies import choose_guard, choose_legacy_adaptive
    for source in sources.values():
        if source.config.get("context") != node["context"]:
            raise ValueError("Policy dependencies have different data/split/repeat identities")
    spec = node["spec"]
    if spec["policy"] == "guard":
        candidate = sources[spec["candidate_prediction_id"]]
        fallback = sources.get(spec["fallback_prediction_id"])
        selected = {"candidate": candidate}
        if fallback is not None:
            selected["fallback"] = fallback
        return selection_payload(selected, lambda r: choose_guard(r["candidate"], r.get("fallback"), threshold=spec["threshold"]))
    candidates = {key: sources[value] for key, value in spec["candidates"].items()}
    candidates["fallback"] = sources[spec["fallback_prediction_id"]]
    return selection_payload(candidates, lambda r: choose_legacy_adaptive(
        {key: r[key] for key in spec["tie_order"]}, r["fallback"]))


def execute_stage(node, dependencies, root):
    sources = {key: SavedRun(record["path"]) for key, record in dependencies.items()}
    if node["kind"] == "fit":
        return fit_payload(node, root)
    if node["kind"] == "postprocess_fit":
        return postprocess_payload(node, sources[node["dependencies"][0]])
    if node["kind"] == "prediction":
        return prediction_payload(node, sources[node["dependencies"][0]])
    if node["kind"] == "policy":
        return policy_payload(node, sources)
    raise ValueError("Historical tasks remain explicitly blocked")
