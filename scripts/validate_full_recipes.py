"""Bounded synthetic correctness audit of unshortened recipes, never a campaign.

1024 training rows give four AIF360 batches and one full TabNet batch per epoch.
Validation/test each have 128 different observations. No performance rankings
or runtime forecasts are emitted. All attempted stages are retained.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.run import configure_cpu
configure_cpu(6)

import numpy as np
from research.artifacts import ArtifactStore, canonical_hash, capture_provenance, _file_hash
from research.campaign import _write_immutable
from research.campaign_stages import method_spec
from research.environment import check_environment_report
from research.frozen import decision_state, replay
from research.methods.classical import fit_classical, reweighing_weights, _make_estimator
from research.methods.neural import fit_neural
from research.methods.postprocessing import PostprocessingFitError, fit_postprocessor
from research.methods.resampling import make_resampling_pair
from research.preprocessing import PROTECTED_FEATURE
from research.registry import PARENTS, CORE, recipe
from research.run import FrozenScoresParent, _execute
from research.apply_policies import SavedRun


def fixture():
    rng = np.random.RandomState(818)
    groups = np.tile([0, 1], 640)
    X = rng.normal(size=(1280, 5))
    y = (X[:, 0] + .6*X[:, 1] + 1.5*(groups-.5) + rng.normal(size=1280) > 0).astype(int)
    X = np.column_stack([X, groups])
    return X, y, groups, [f"x{i}" for i in range(5)] + [PROTECTED_FEATURE]


@contextmanager
def observe_weights(family, weights, audit):
    """Observe the actual library fit/sampler call while delegating unchanged."""
    if weights is None:
        yield
    elif family == "TabNet":
        import pytorch_tabnet.utils as utils
        original = utils.create_sampler
        def sampler(received, y):
            shuffle, actual = original(received, y)
            np.testing.assert_array_equal(actual.weights.numpy(), weights)
            assert actual.replacement and actual.num_samples == len(weights) and not shuffle
            audit.update({"verified": True, "path": "actual WeightedRandomSampler", "replacement": True})
            return shuffle, actual
        with patch.object(utils, "create_sampler", sampler):
            yield
        assert audit.get("verified"), "Weighted sampler was never constructed"
    else:
        cls = type(_make_estimator(family, 1000, 6, {}))
        original = cls.fit
        def fit(estimator, *args, **kwargs):
            np.testing.assert_array_equal(kwargs["sample_weight"], weights)
            audit.update({"verified": True, "path": f"{cls.__name__}.fit(sample_weight)"})
            return original(estimator, *args, **kwargs)
        with patch.object(cls, "fit", fit):
            yield
        assert audit.get("verified"), "Weighted estimator fit was never called"


def outputs(model, X, y, groups, state):
    arrays, semantics = {}, {}
    for part, rows in (("validation", np.arange(1024, 1152)), ("test", np.arange(1152, 1280))):
        prediction = model.predict(X[rows], groups[rows], 3000)
        arrays.update({f"{part}_sample_ids": np.array([f"fixture-{i:04}" for i in rows]),
                       f"{part}_y_true": y[rows], f"{part}_groups": groups[rows],
                       f"{part}_labels": prediction.labels, f"{part}_scores": prediction.scores})
        for key, value in prediction.extra.items():
            if isinstance(value, np.ndarray):
                arrays[f"{part}_extra_{key}"] = value
        semantics[part] = prediction.score_semantics
        for seed in range(3000, 3030):
            actual = model.predict(X[rows], groups[rows], seed)
            frozen = replay(state, arrays, part, seed, prediction.score_semantics)
            np.testing.assert_array_equal(actual.labels, frozen.labels)
            np.testing.assert_array_equal(actual.scores, frozen.scores)
    return arrays, semantics


def main():
    if sys.flags.optimize:
        raise RuntimeError("Full-recipe validation must run without -O/-OO so all audit assertions execute")
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-report", type=Path, required=True)
    parser.add_argument("--store", type=Path, default=ROOT / "artifacts/full-recipes")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    environment = check_environment_report(args.environment_report)
    provenance = capture_provenance(ROOT)
    X, y, groups, names = fixture()
    weights = reweighing_weights(y[:1024], groups[:1024])
    pair = make_resampling_pair(np.array([f"train-{i:04}" for i in range(1024)]), y[:1024], groups[:1024], weights)
    store, records, parents = ArtifactStore(args.store), [], {}
    common = {"purpose": "full_recipe_fixture", "fixture_version": 1, "training_rows": 1024,
              "validation_rows": 128, "test_rows": 128, "provenance": provenance,
              "validator_sha256": _file_hash(Path(__file__)), "environment_id": canonical_hash(environment)}
    requests = [(name, 50, .1, False) for name in PARENTS]
    requests += [("ADB", epochs, weight, False) for epochs in (50, 150) for weight in (.01, .1, .5, 1.) if (epochs, weight) != (50, .1)]
    requests += [("NN", 150, .1, False), ("ADB", 50, .1, True)]
    for name, epochs, weight, nonunit in requests:
        declared = {"system": name, "recipe": recipe(name, epochs, weight)}
        spec = method_spec(declared)
        identity = {**common, "request": declared, "weight_invariance_audit": nonunit}
        def fit(spec=spec, name=name, nonunit=nonunit):
            rows = pair["uniform" if name == "URS-ADB" else "weighted"].indices if name in {"URS-ADB", "RRS-ADB"} else np.arange(1024)
            supplied = weights if spec["method"] == "reweighing" else None
            kwargs = {"feature_names": names, "training_seed": 1000, "threads": 6, "params": spec.get("params", {})}
            model, audit = None, {}
            try:
                if spec["family"] in {"NN", "ADB"}:
                    model = fit_neural(X[rows], y[rows], groups[rows], debias=spec["family"] != "NN",
                                       sample_weights=weights if nonunit else None, **kwargs)
                    assert model.diagnostics["optimizer_steps"] == spec["params"]["num_epochs"]*4
                else:
                    with observe_weights(spec["family"], supplied, audit):
                        model = fit_classical(spec["family"], X[rows], y[rows], groups[rows],
                                              sample_weights=supplied, method=spec["method"], **kwargs)
                    if spec["family"] == "TabNet":
                        assert model.diagnostics["epochs_completed"] == 50
                    if spec["method"] == "eg":
                        assert model.resolved_params["reduction"]["max_iter"] == 50
                        assert model.diagnostics["internal_fit_count"] > 0
                        assert any(v is not None for v in model.diagnostics["support_weight_audits"].values())
                        audit = {"verified": True, "path": "actual cloned weighted EG oracles"}
                state = decision_state(name, model.diagnostics)
                arrays, semantics = outputs(model, X, y, groups, state)
                if nonunit:
                    reference = SavedRun(parents["ADB"]["path"]).arrays()
                    for part in ("validation", "test"):
                        np.testing.assert_array_equal(arrays[f"{part}_scores"], reference[f"{part}_scores"])
                    audit = {"verified": True, "path": "ADB nonunit weights leave full-recipe scores exactly unchanged"}
                if name == "RW-LR":
                    reference = SavedRun(parents["B-LR"]["path"]).arrays()
                    assert np.max(np.abs(arrays["test_scores"]-reference["test_scores"])) > .01
                return {"resolved_params": model.resolved_params,
                        "diagnostics": {**model.diagnostics, "score_semantics": semantics, "frozen_state": state,
                                        "weight_path_audit": audit, "replay_seeds_checked": list(range(3000, 3030)),
                                        "sampling": None if name not in {"URS-ADB", "RRS-ADB"} else pair["uniform" if name == "URS-ADB" else "weighted"].metadata},
                        "predictions": arrays, "metrics": {},
                        "training": {"fit_indices": rows, "fit_labels": y[rows], "fit_groups": groups[rows]}}
            finally:
                if model is not None:
                    model.close()
        result = _execute(store, identity, fit, args.resume)
        records.append({"system": name, "epochs": epochs, "weight": weight, "nonunit_audit": nonunit, **result})
        if epochs == 50 and weight == .1 and not nonunit:
            parents[name] = result
        print(f"{name} epochs={epochs} weight={weight} audit={nonunit}: {result['status']}", flush=True)
    # Postprocessors operate on saved scores after every actual parent is closed.
    # FrozenScoresParent has no fit method; fitting/replaying cannot retrain it.
    from research.campaign_stages import postprocess_payload
    for name in CORE:
        for method in ("CEO", "TO"):
            source = SavedRun(parents[name]["path"])
            node = {"context": None, "spec": {"method": method, "parent_score_transform": "none",
                    "parameters": {"cost_constraint": "weighted"} if method == "CEO" else {}}}
            identity = {**common, "postprocessor": method, "parent_id": source.run_id}
            def post(node=node, source=source, method=method):
                payload = postprocess_payload(node, source)
                # Compare all seed replays with an independently restored upstream
                # postprocessor on the same frozen parent scores (fit validation only).
                raw = source.arrays()
                parent = FrozenScoresParent(raw, "outcome_probability")
                n = len(raw["validation_scores"])
                fitted = fit_postprocessor(method, parent, np.arange(n).reshape(-1, 1),
                    raw["validation_y_true"], raw["validation_groups"], ["saved_parent_row"], parent_id=source.run_id)
                for part in ("validation", "test"):
                    offset = 0 if part == "validation" else n
                    count = len(raw[f"{part}_scores"])
                    for seed in range(3000,3030):
                        actual = fitted.predict(np.arange(offset,offset+count).reshape(-1,1), raw[f"{part}_groups"], seed)
                        saved = replay(payload["diagnostics"]["frozen_state"], payload["predictions"], part, seed,
                                       payload["diagnostics"]["score_semantics"][part])
                        np.testing.assert_array_equal(actual.labels, saved.labels)
                        np.testing.assert_array_equal(actual.scores, saved.scores)
                payload["diagnostics"]["replay_seeds_checked"] = list(range(3000,3030))
                return payload
            result = _execute(store, identity, post, args.resume)
            records.append({"system": f"{method}({name})", **result})
            print(f"{method}({name}): {result['status']}", flush=True)
    unexpected, numerical = [], []
    for row in records:
        if row["status"] == "failed":
            failure = json.loads((Path(row["path"]) / "failure.json").read_text())
            allowed = row["system"].startswith("CEO(") and failure["exception_type"] == "research.methods.postprocessing.PostprocessingFitError"
            (numerical if allowed else unexpected).append(row["run_id"])
    report = {"schema_version": 1, "kind": "full_recipes", "status": "failed" if unexpected else "passed",
              "code_and_config_sha256": provenance["code_and_config_sha256"], "environment_id": canonical_hash(environment),
              "validator_sha256": common["validator_sha256"], "rows": {"train": 1024, "validation": 128, "test": 128},
              "runs": records, "retained_numerical_failures": numerical, "unexpected_failures": unexpected,
              "runtime_pilot": False, "cross_machine_validated": False, "campaign_launched": False}
    path = ROOT / "docs/phase1" / f"full-recipes-{canonical_hash(report)[:16]}.json"
    _write_immutable(path, report)
    print(path)
    raise SystemExit(bool(unexpected))


if __name__ == "__main__":
    main()
