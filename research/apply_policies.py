"""Derive correctness-smoke policies from explicit immutable saved runs.

No base-model training entry point is imported or invoked. Historical inputs
are verified against their saved identities, not the current source hashes.
Selections receive validation outputs only; held-out outputs are resolved after
the decision. The separately named adaptive candidates fit CEO on validation.
"""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_KEYS = ("schema_version", "experiment", "dataset_id", "dataset_fingerprint", "raw_sha256",
                "dataset_spec_sha256", "source_sha256", "split_manifest_id", "provenance")
PARTITION_FIELDS = ("sample_ids", "y_true", "groups", "labels", "scores")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class SavedRun:
    """Checksum-verified outcome; prediction arrays are loaded only on demand."""

    def __init__(self, path):
        from research.artifacts import ArtifactStore

        self.path = Path(path).resolve()
        self.config = read_json(self.path / "config.json")
        self.record = ArtifactStore(self.path.parent).lookup(self.config)
        if self.record is None or Path(self.record["path"]) != self.path:
            raise ValueError("Saved run path and scientific identity disagree")
        self.run_id, self.status = self.record["run_id"], self.record["status"]
        self.diagnostics = read_json(self.path / "diagnostics.json") if self.status == "success" else None
        self.failure = read_json(self.path / "failure.json") if self.status == "failed" else None

    def arrays(self, partition=None):
        import numpy as np

        if self.status != "success":
            raise ValueError("A failed source has no usable predictions")
        if partition not in {None, "validation", "test"}:
            raise ValueError("Unknown prediction partition")
        with np.load(self.path / "predictions.npz", allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files
                    if partition is None or key.startswith(partition + "_")}

    def validation_result(self):
        from research.policies import SystemResult, ValidationOutput

        if self.status == "failed":
            return SystemResult(self.run_id, "failed", failure=self.failure)
        arrays = self.arrays("validation")
        return SystemResult(self.run_id, "success", ValidationOutput(
            **{key: arrays[f"validation_{key}"] for key in PARTITION_FIELDS},
            score_semantics=self.diagnostics["score_semantics"]["validation"]))


def load_sources(summary_path):
    """Verify every explicit source before starting any derived stages."""
    summary_path = Path(summary_path).resolve()
    summary = read_json(summary_path)
    if summary.get("purpose") != "correctness_smoke":
        raise ValueError("This offline executor only accepts a correctness-smoke summary")
    indexed = {}
    for row in summary["runs"]:
        # Resolve within the summary's store, independent of an absolute path
        # saved on another machine. A row may never address a different store.
        run_id = row["run_id"]
        if not isinstance(run_id, str) or len(run_id) != 64 or any(c not in "0123456789abcdef" for c in run_id):
            raise ValueError("Invalid source run ID")
        source = SavedRun(summary_path.parent / run_id)
        key = (row["dataset"], row["method"])
        if key in indexed:
            raise ValueError("Ambiguous duplicate source dataset/method")
        if (source.config["dataset_id"] != row["dataset"] or source.config["stage"]["id"] != row["method"]
                or source.status != row["status"] or source.config["experiment"]["purpose"] != "correctness_smoke"):
            raise ValueError("Source summary metadata and verified artifact disagree")
        indexed[key] = source
    if not indexed:
        raise ValueError("Source summary contains no stages")
    for dataset in sorted({key[0] for key in indexed}):
        required = [indexed[dataset, name] for name in ("ADB", "CEO(ADB)", "RW-RF", "RW-LR")]
        for name, family, method in (("ADB", "ADB", "neural"), ("RW-RF", "RF", "reweighing"),
                                     ("RW-LR", "LR", "reweighing")):
            source = indexed[dataset, name]
            if (source.config["stage"].get("family") != family or source.config["stage"].get("method") != method
                    or source.config["parent_ids"]):
                raise ValueError("Saved parent/fallback stage name does not match its scientific configuration")
        if required[1].config["stage"] != {"id": "CEO(ADB)", "method": "CEO", "fit_partition": "validation"}:
            raise ValueError("Raw CEO source configuration is not the fixed validation-fitted method")
        if required[1].status == "success":
            resolved = read_json(required[1].path / "resolved_params.json")
            if (resolved.get("cost_constraint") != "weighted" or resolved.get("threshold") != .5
                    or resolved.get("parent_id") != required[0].run_id
                    or resolved.get("ceo_validity", "strict") != "strict"):
                raise ValueError("Raw CEO must use strict fixed weighted costs and the declared ADB parent")
        context = {key: required[0].config[key] for key in CONTEXT_KEYS}
        for source in required[1:]:
            if {key: source.config[key] for key in CONTEXT_KEYS} != context:
                raise ValueError("Policy source dataset/split/seed/representation/provenance contexts differ")
        if required[1].config["parent_ids"] != [required[0].run_id]:
            raise ValueError("CEO source is not a child of the declared saved ADB")
        # Exact validation ID/label/group agreement is a prerequisite, including
        # when a candidate fails and another saved system supplies the context.
        _check_alignment([source.validation_result() for source in required])
    return indexed


def _check_alignment(results):
    import numpy as np

    reference = None
    for result in results:
        if result.status == "success":
            current = result.validation
            if reference is not None:
                for name in ("sample_ids", "y_true", "groups"):
                    if not np.array_equal(getattr(reference, name), getattr(current, name)):
                        raise ValueError(f"Validation {name} alignment differs")
            reference = current


def _metrics(arrays, semantics):
    from research.evaluation import evaluate_predictions

    return {part: evaluate_predictions(arrays[f"{part}_y_true"], arrays[f"{part}_labels"],
                                      arrays[f"{part}_groups"], arrays[f"{part}_scores"],
                                      score_semantics=semantics[part]) for part in ("validation", "test")}


class PolicySelectionError(RuntimeError):
    def __init__(self, diagnostics):
        super().__init__("The selected raw source failed; policy failure retained without substitution")
        self.diagnostics = diagnostics


def selection_payload(sources, decision_function):
    """Resolve held-out data only after the validation-only function returns."""
    import numpy as np

    results = {name: source.validation_result() for name, source in sources.items()}
    decision = decision_function(results)
    if decision.status != "success":
        raise PolicySelectionError(decision.diagnostics)
    selected = next(source for source in sources.values() if source.run_id == decision.selected_run_id)
    arrays = selected.arrays()
    if set(arrays["validation_sample_ids"]) & set(arrays["test_sample_ids"]):
        raise ValueError("Validation and test sample IDs overlap")
    # This check happens after selection; truth is never passed to its function.
    for source in sources.values():
        if source.status != "success":
            continue
        test = source.arrays("test")
        for field in ("sample_ids", "y_true", "groups"):
            if not np.array_equal(arrays[f"test_{field}"], test[f"test_{field}"]):
                raise ValueError(f"Selected test {field} alignment differs from a policy input")
    semantics = selected.diagnostics["score_semantics"]
    return {"resolved_params": {"selection_rule": decision.diagnostics["selection_rule"],
                                "decision_partition": "validation", "base_model_refitted": False},
            "diagnostics": {**decision.diagnostics, "score_semantics": semantics,
                            "predictions_copied_from": selected.run_id, "test_access_after_selection": True},
            "predictions": arrays, "metrics": _metrics(arrays, semantics),
            "training": {"fit_sample_ids": arrays["validation_sample_ids"]}}


class ClippedSavedParent:
    """Lazy row references into saved scores with the explicit legacy transform."""

    def __init__(self, source):
        self.source = source
        self.validation = source.arrays("validation")
        self.n_validation = len(self.validation["validation_scores"])

    def predict(self, X, groups, prediction_seed=3000):
        import numpy as np
        from research.methods.base import PredictionOutput, check_seed

        check_seed(prediction_seed, "prediction_seed")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != 1 or not len(X) or not np.isfinite(X).all():
            raise ValueError("Saved parent requires finite row references")
        indices = X[:, 0].astype(int)
        if not np.array_equal(indices, X[:, 0]) or (indices < 0).any():
            raise ValueError("Saved parent row references must be nonnegative integers")
        if (indices < self.n_validation).all():
            part, arrays = "validation", self.validation
        elif (indices >= self.n_validation).all():
            part, arrays = "test", self.source.arrays("test")
            indices = indices - self.n_validation
        else:
            raise ValueError("Saved parent cannot mix validation and test in a prediction call")
        if (indices >= len(arrays[f"{part}_scores"])).any():
            raise ValueError("Saved parent row reference out of bounds")
        if not np.array_equal(np.asarray(groups), arrays[f"{part}_groups"][indices]):
            raise ValueError("Saved parent groups do not match row references")
        if self.source.diagnostics["score_semantics"][part] != "outcome_probability":
            raise ValueError("Legacy clipping requires outcome-probability scores")
        scores = np.clip(arrays[f"{part}_scores"][indices], .001, .999)
        return PredictionOutput((scores >= .5).astype(int), scores, "outcome_probability").validate(len(X))


def adaptive_candidate_payload(parent, constraint, seed):
    import numpy as np
    from research.methods.postprocessing import fit_postprocessor

    if parent.status != "success":
        raise PolicySelectionError({"parent_id": parent.run_id, "parent_failure": parent.failure})
    frozen = ClippedSavedParent(parent)
    validation = frozen.validation
    model = fit_postprocessor("CEO", frozen, np.arange(frozen.n_validation).reshape(-1, 1),
                              validation["validation_y_true"], validation["validation_groups"],
                              ["saved_parent_row"], seed, parent_id=parent.run_id, cost_constraint=constraint,
                              ceo_validity="legacy_library_comparison")
    arrays, semantics = {}, {}
    for part in ("validation", "test"):
        original = validation if part == "validation" else parent.arrays("test")
        if part == "test" and set(validation["validation_sample_ids"]) & set(original["test_sample_ids"]):
            raise ValueError("Adaptive candidate validation and test sample IDs overlap")
        count = len(original[f"{part}_sample_ids"])
        offset = 0 if part == "validation" else frozen.n_validation
        output = model.predict(np.arange(offset, offset + count).reshape(-1, 1),
                               original[f"{part}_groups"], prediction_seed=seed).validate(count)
        for field in ("sample_ids", "y_true", "groups", "original_labels", "original_groups"):
            key = f"{part}_{field}"
            if key in original:
                arrays[key] = original[key]
        arrays[f"{part}_labels"], arrays[f"{part}_scores"] = output.labels, output.scores
        for key, value in output.extra.items():
            if isinstance(value, np.ndarray):
                arrays[f"{part}_extra_{key}"] = value
        semantics[part] = output.score_semantics
    return {"resolved_params": {**model.resolved_params, "parent_score_transform": "legacy_clip_0.001_0.999"},
            "diagnostics": {**model.diagnostics, "score_semantics": semantics,
                            "scope": "legacy_candidate_generation_on_corrected_parent", "parent_outputs_reused": True},
            "predictions": arrays, "metrics": _metrics(arrays, semantics),
            "training": {"fit_sample_ids": validation["validation_sample_ids"]}}


def run(summary_path, output, resume=False):
    from research.artifacts import ArtifactStore, canonical_hash, capture_provenance
    from research.policies import choose_guard, choose_legacy_adaptive
    from research.run import _execute

    indexed = load_sources(summary_path)
    provenance, store, records = capture_provenance(ROOT), ArtifactStore(output), []
    for dataset in sorted({key[0] for key in indexed}):
        parent, raw, rf, lr = [indexed[dataset, name] for name in ("ADB", "CEO(ADB)", "RW-RF", "RW-LR")]
        old_context = {key: parent.config[key] for key in CONTEXT_KEYS}
        common = {"schema_version": 1, "purpose": "derived_correctness_smoke", "dataset_id": dataset,
                  "source_context_sha256": canonical_hash(old_context), "provenance": provenance}

        def execute(name, stage, sources, callback):
            identity = {**common, "stage": stage, "parent_ids": [source.run_id for source in sources.values()]}
            record = _execute(store, identity, callback, resume)
            records.append({"dataset": dataset, "method": name, **record})
            print(f"{dataset} {name}: {record['status']}", flush=True)
            return SavedRun(record["path"])

        for threshold, fallback in [("off", None)] + [(t, f) for f in (rf, lr) for t in (0, 25, 50, 100)]:
            sources = {"candidate": raw} if fallback is None else {"candidate": raw, "fallback": fallback}
            fallback_name = None if fallback is None else fallback.config["stage"]["id"]
            name = f"Guard[{threshold};fallback={fallback_name}]"
            execute(name, {"policy": "guard", "threshold": threshold, "fallback": fallback_name}, sources,
                    lambda sources=sources, threshold=threshold: selection_payload(sources,
                        lambda values: choose_guard(values["candidate"], values.get("fallback"), threshold)))
        candidates = {}
        for cost in ("fnr", "fpr", "weighted"):
            candidates[cost] = execute(f"LegacyCandidate[{cost};ADB]",
                {"method": "CEO", "cost_constraint": cost, "fit_partition": "validation",
                 "parent_score_transform": "legacy_clip_0.001_0.999",
                 "ceo_validity": "legacy_library_comparison"}, {"ADB": parent},
                lambda cost=cost: adaptive_candidate_payload(parent, cost, parent.config["experiment"]["prediction_seed"]))
        sources = {**candidates, "fallback": rf}
        execute("LegacyAdaptiveCEO[corrected-ADB;fallback=RW-RF]",
                {"policy": "legacy_adaptive_ceo_on_corrected_parent", "fallback": "RW-RF",
                 "support_threshold": 50, "tie_order": ["fnr", "fpr", "weighted"], "spd_round_digits": 4}, sources,
                lambda: selection_payload(sources, lambda values: choose_legacy_adaptive(
                    {cost: values[cost] for cost in ("fnr", "fpr", "weighted")}, values["fallback"])))
    summary = {"purpose": "derived_correctness_smoke", "source_summary": str(Path(summary_path).resolve()),
               "source_run_ids": [source.run_id for source in indexed.values()], "base_model_fits": 0,
               "runs": records, "success_count": sum(row["status"] == "success" for row in records),
               "failure_count": sum(row["status"] == "failed" for row in records)}
    target = store.root / f"summary-{canonical_hash([row['run_id'] for row in records])[:16]}.json"
    content = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if target.exists() and target.read_text(encoding="utf-8") != content:
        raise ValueError("Derived summary already exists with different content")
    if not target.exists():
        target.write_text(content, encoding="utf-8")
    print(f"Policy summary: {target}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase1-policies")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from research.run import configure_cpu
    configure_cpu(6)
    summary = run(args.from_summary, args.output, args.resume)
    return 1 if summary["failure_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
