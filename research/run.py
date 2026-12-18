"""Execute explicit research stages; preserve successes and failures separately.

The initial configuration is a correctness smoke, not the frozen campaign.
Console output reports execution status only, without comparative test metrics.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import time
import warnings


ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "experiment_id", "purpose", "datasets", "split_seed", "training_seed",
                "prediction_seed", "sampler_seed", "bootstrap_seed", "threads", "encoding", "include_protected",
                "methods", "postprocessors", "postprocessor_parents", "split_manifest_root", "artifact_root"}
    if set(config) != required or config["schema_version"] != 1:
        raise ValueError("Experiment config keys/schema differ from the declared runner contract")
    if config["purpose"] != "correctness_smoke":
        raise ValueError("The campaign gate is not implemented; this runner currently accepts correctness_smoke only")
    if type(config["threads"]) is not int or not 1 <= config["threads"] <= 6:
        raise ValueError("Initial CPU reference runner supports one through six threads")
    if config["encoding"] not in {"onehot", "ordinal"} or type(config["include_protected"]) is not bool:
        raise ValueError("Invalid representation condition")
    if not config["datasets"] or len(set(config["datasets"])) != len(config["datasets"]) or set(config["datasets"]) - {"adult", "compas", "german", "taiwan"}:
        raise ValueError("Dataset selection must be nonempty, known and unique")
    ids = [item["id"] for item in config["methods"]]
    if not ids or len(ids) != len(set(ids)) or set(config["postprocessor_parents"]) - set(ids):
        raise ValueError("Methods must be unique and postprocessors must reference declared parents")
    if len(set(config["postprocessor_parents"])) != len(config["postprocessor_parents"]):
        raise ValueError("Postprocessor parents must be unique")
    if set(config["postprocessors"]) - {"CEO", "TO"} or len(set(config["postprocessors"])) != len(config["postprocessors"]):
        raise ValueError("Postprocessors must be unique CEO/TO entries")
    for item in config["methods"]:
        if set(item) - {"id", "family", "method", "params"} or not {"id", "family", "method"}.issubset(item):
            raise ValueError("Unknown/incomplete method specification")
        if item["family"] in {"NN", "ADB"}:
            if item["method"] not in {"neural", "weighted_resampling", "uniform_resampling"}:
                raise ValueError("Neural family requires a declared neural/sampling arm")
            if item["family"] == "NN" and item["method"] != "neural":
                raise ValueError("Resampling diagnostics apply to ADB only")
        elif item["family"] not in {"LR", "RF", "XGBoost", "LightGBM", "TabNet"} or item["method"] not in {"baseline", "reweighing", "eg"}:
            raise ValueError("Unsupported model/method pairing")
        if item["method"] == "eg" and item["family"] not in {"LR", "RF"}:
            raise ValueError("EG is restricted to LR and RF in the approved matrix")
        if item["id"] in config["postprocessor_parents"] and (item["method"] in {"eg", "weighted_resampling", "uniform_resampling"} or item["family"] not in {"LR", "RF", "NN", "ADB"}):
            raise ValueError("Postprocessing is limited to the six approved core parents")
    for key in ("training_seed", "prediction_seed", "sampler_seed", "bootstrap_seed", "split_seed"):
        if type(config[key]) is not int or not 0 <= config[key] < 2**31:
            raise ValueError(f"Invalid {key}")
    if config["split_seed"] not in range(2000, 2010):
        raise ValueError("Controlled split seed must be 2000 through 2009")
    return config


def configure_cpu(threads):
    # Set before importing numpy/TensorFlow/PyTorch in this CLI process.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ[key] = str(threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


class FrozenScoresParent:
    """Index-addressed immutable parent predictions, usable after resume.

    Only saved validation/test scores are accessed. No labels are needed and
    no model is refitted to fill a missing child artifact.
    """
    def __init__(self, arrays, semantics):
        import numpy as np
        self.groups = np.concatenate([arrays["validation_groups"], arrays["test_groups"]])
        self.scores = np.concatenate([arrays["validation_scores"], arrays["test_scores"]])
        self.labels = np.concatenate([arrays["validation_labels"], arrays["test_labels"]])
        self.semantics = semantics

    def predict(self, X, groups, prediction_seed=3000):
        import numpy as np
        from research.methods.base import PredictionOutput, check_seed
        check_seed(prediction_seed, "prediction_seed")
        matrix = np.asarray(X)
        if matrix.ndim != 2 or matrix.shape[1] != 1 or not np.isfinite(matrix).all():
            raise ValueError("Frozen parent expects one finite row-index column")
        indices = matrix[:, 0].astype(int)
        if not np.array_equal(indices, matrix[:, 0]) or (indices < 0).any() or (indices >= len(self.groups)).any():
            raise ValueError("Invalid frozen parent row reference")
        if not np.array_equal(np.asarray(groups), self.groups[indices]):
            raise ValueError("Frozen parent row/group alignment mismatch")
        return PredictionOutput(self.labels[indices].copy(), self.scores[indices].copy(), self.semantics).validate(len(X))


def _preprocessing_state(processor):
    return {
        "encoding": processor.encoding, "include_protected": processor.include_protected,
        "scale_numeric": processor.scale_numeric, "fit_partition": "train",
        "feature_names": list(processor.feature_names_out),
        "numeric_medians": None if processor.numeric_imputer is None else processor.numeric_imputer.statistics_,
        "categorical_modes": None if processor.categorical_imputer is None else processor.categorical_imputer.statistics_,
        "categories": None if processor.encoder is None else processor.encoder.categories_,
        "numeric_mean": None if processor.scaler is None else processor.scaler.mean_,
        "numeric_scale": None if processor.scaler is None else processor.scaler.scale_,
    }


def _record_predictions(model, matrices, data, partitions, seed):
    import numpy as np
    from research.evaluation import evaluate_predictions
    arrays, metrics, semantics = {}, {}, {}
    for partition in ("validation", "test"):
        rows = partitions[partition]
        output = model.predict(matrices[partition], data.groups[rows], prediction_seed=seed).validate(len(rows))
        semantics[partition] = output.score_semantics
        arrays.update({f"{partition}_sample_ids": data.sample_ids[rows],
                       f"{partition}_y_true": data.labels[rows], f"{partition}_groups": data.groups[rows],
                       f"{partition}_labels": output.labels, f"{partition}_scores": output.scores,
                       f"{partition}_original_labels": np.asarray(data.metadata["original_labels"])[rows],
                       f"{partition}_original_groups": np.asarray(data.metadata["original_groups"])[rows]})
        for key, value in output.extra.items():
            if isinstance(value, np.ndarray):
                arrays[f"{partition}_extra_{key}"] = value
        metrics[partition] = evaluate_predictions(data.labels[rows], output.labels, data.groups[rows],
                                                  output.scores, score_semantics=output.score_semantics)
    return arrays, metrics, semantics


def _execute(store, identity, callback, resume):
    existing = store.lookup(identity)
    if existing is not None:
        if not resume:
            raise FileExistsError("Run already recorded; use --resume to reuse verified artifacts")
        return existing
    path = store.start(identity)
    started, logs = time.perf_counter(), io.StringIO()
    caught = []
    try:
        with redirect_stdout(logs), redirect_stderr(logs), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            payload = callback()
        diagnostics = payload["diagnostics"]
        diagnostics["warnings"] = [{"category": warning.category.__name__, "message": str(warning.message)} for warning in caught]
        return store.complete(path, **payload, elapsed_seconds=time.perf_counter() - started, logs=logs.getvalue())
    except Exception as error:
        for warning in caught:
            logs.write(f"{warning.category.__name__}: {warning.message}\n")
        return store.fail(path, error, elapsed_seconds=time.perf_counter() - started, logs=logs.getvalue())


def run(config, resume=False):
    import numpy as np
    from research.artifacts import ArtifactStore, canonical_hash, capture_provenance
    from research.data import load_dataset
    from research.methods.classical import fit_classical, reweighing_weights
    from research.methods.neural import fit_neural
    from research.methods.postprocessing import fit_postprocessor
    from research.preprocessing import fit_preprocessor
    from research.splits import load_split_manifest, make_split_manifest, save_split_manifest, split_indices

    store = ArtifactStore(ROOT / config["artifact_root"])
    provenance = capture_provenance(ROOT)
    results = []
    for dataset_id in config["datasets"]:
        data = load_dataset(dataset_id)
        manifest_path = ROOT / config["split_manifest_root"] / dataset_id / f"s{config['split_seed'] - 2000}.json"
        if not manifest_path.exists():
            save_split_manifest(make_split_manifest(data, config["split_seed"]), manifest_path)
        manifest = load_split_manifest(manifest_path, data)
        if manifest["split_seed"] != config["split_seed"]:
            raise ValueError("Split filename and requested seed disagree")
        partitions = split_indices(manifest, data)
        train = partitions["train"]
        prepared = {}
        parents = {}
        common = {"schema_version": 1, "experiment": config, "dataset_id": dataset_id,
                  "dataset_fingerprint": manifest["dataset_fingerprint"], "raw_sha256": data.metadata["raw_sha256"],
                  "dataset_spec_sha256": data.metadata["spec_sha256"], "source_sha256": data.metadata["source_sha256"],
                  "split_manifest_id": manifest["manifest_id"], "provenance": provenance}
        for specification in config["methods"]:
            identity = {**common, "stage": specification, "parent_ids": []}
            def fit_parent(spec=specification):
                scale = spec["family"] in {"LR", "NN", "ADB"}
                if scale not in prepared:
                    processor = fit_preprocessor(data.frame.iloc[train], data.groups[train],
                        numeric_features=data.metadata["numeric_features"], categorical_features=data.metadata["categorical_features"],
                        protected_source_columns=data.metadata["protected_source_columns"], encoding=config["encoding"],
                        include_protected=config["include_protected"], scale_numeric=scale)
                    matrices = {part: processor.transform(data.frame.iloc[rows], data.groups[rows]) for part, rows in partitions.items()}
                    prepared[scale] = processor, matrices
                processor, matrices = prepared[scale]
                fitting_rows = np.arange(len(train))
                training = {"source_sample_ids": data.sample_ids[train], "source_labels": data.labels[train], "source_groups": data.groups[train]}
                sampling = None
                if spec["method"] in {"weighted_resampling", "uniform_resampling"}:
                    from research.methods.resampling import make_resampling_pair
                    pair = make_resampling_pair(data.sample_ids[train], data.labels[train], data.groups[train],
                                               reweighing_weights(data.labels[train], data.groups[train]), sampler_seed=config["sampler_seed"])
                    draw = pair["weighted" if spec["method"] == "weighted_resampling" else "uniform"]
                    fitting_rows = draw.indices
                    sampling = draw.metadata
                    training["draw_source_ids"] = data.sample_ids[train][fitting_rows]
                    training["draw_indices"] = fitting_rows
                weights = reweighing_weights(data.labels[train], data.groups[train]) if spec["method"] == "reweighing" else None
                training.update({"fit_sample_ids": data.sample_ids[train][fitting_rows],
                                 "fit_labels": data.labels[train][fitting_rows], "fit_groups": data.groups[train][fitting_rows],
                                 "fit_instance_weights": np.ones(len(fitting_rows)) if weights is None else weights})
                kwargs = {"feature_names": processor.feature_names_out, "training_seed": config["training_seed"],
                          "threads": config["threads"], "params": spec.get("params", {})}
                model = None
                try:
                    if spec["family"] in {"NN", "ADB"}:
                        model = fit_neural(matrices["train"][fitting_rows], data.labels[train][fitting_rows], data.groups[train][fitting_rows],
                                           debias=spec["family"] == "ADB", **kwargs)
                    else:
                        model = fit_classical(spec["family"], matrices["train"], data.labels[train], data.groups[train],
                                              method=spec["method"], sample_weights=weights, **kwargs)
                    arrays, metrics, semantics = _record_predictions(model, matrices, data, partitions, config["prediction_seed"])
                    return {"resolved_params": {"adapter": model.resolved_params, "preprocessing": _preprocessing_state(processor)},
                            "diagnostics": {**model.diagnostics, "score_semantics": semantics, "sampling": sampling},
                            "predictions": arrays, "metrics": metrics, "training": training}
                finally:
                    if model is not None:
                        model.close()
            record = _execute(store, identity, fit_parent, resume)
            parents[specification["id"]] = record
            results.append({"dataset": dataset_id, "method": specification["id"], **record})
            print(f"{dataset_id} {specification['id']}: {record['status']}", flush=True)
        for parent_name in config["postprocessor_parents"]:
            parent_record = parents[parent_name]
            for method in config["postprocessors"]:
                stage = {"id": f"{method}({parent_name})", "method": method, "fit_partition": "validation"}
                identity = {**common, "stage": stage, "parent_ids": [parent_record["run_id"]]}
                def fit_child(parent_record=parent_record, method=method):
                    if parent_record["status"] != "success":
                        raise RuntimeError(f"Required parent did not succeed: {parent_record['run_id']}")
                    parent_path = Path(parent_record["path"])
                    with np.load(parent_path / "predictions.npz", allow_pickle=False) as archive:
                        arrays = {key: archive[key] for key in archive.files}
                    for part in ("validation", "test"):
                        if not np.array_equal(arrays[f"{part}_sample_ids"], data.sample_ids[partitions[part]]):
                            raise ValueError("Frozen parent sample IDs differ from the requested partition")
                    diagnostic = json.loads((parent_path / "diagnostics.json").read_text(encoding="utf-8"))
                    if diagnostic["score_semantics"]["validation"] != diagnostic["score_semantics"]["test"]:
                        raise ValueError("Parent partition score semantics differ")
                    frozen = FrozenScoresParent(arrays, diagnostic["score_semantics"]["validation"])
                    n_val = len(partitions["validation"])
                    matrices = {"validation": np.arange(n_val).reshape(-1, 1),
                                "test": np.arange(n_val, n_val + len(partitions["test"])).reshape(-1, 1)}
                    model = fit_postprocessor(method, frozen, matrices["validation"], data.labels[partitions["validation"]],
                                               data.groups[partitions["validation"]], ["frozen_parent_row"],
                                               config["prediction_seed"], parent_id=parent_record["run_id"])
                    predictions, metrics, semantics = _record_predictions(model, matrices, data, partitions, config["prediction_seed"])
                    return {"resolved_params": model.resolved_params,
                            "diagnostics": {**model.diagnostics, "score_semantics": semantics, "parent_outputs_reused": True},
                            "predictions": predictions, "metrics": metrics,
                            "training": {"fit_sample_ids": data.sample_ids[partitions["validation"]]}}
                record = _execute(store, identity, fit_child, resume)
                results.append({"dataset": dataset_id, "method": stage["id"], **record})
                print(f"{dataset_id} {stage['id']}: {record['status']}", flush=True)
    summary = {"experiment_id": config["experiment_id"], "purpose": config["purpose"], "runs": results,
               "success_count": sum(row["status"] == "success" for row in results),
               "failure_count": sum(row["status"] != "success" for row in results)}
    summary_path = ROOT / config["artifact_root"] / f"summary-{canonical_hash([row['run_id'] for row in results])[:16]}.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Execution summary: {summary_path}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse verified completed artifacts; failed stages remain failed")
    args = parser.parse_args()
    config = load_config(args.config)
    configure_cpu(config["threads"])
    summary = run(config, args.resume)
    return 1 if summary["failure_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
