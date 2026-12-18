"""Trace the live RF, ADB and CEO RNGs in one synthetic separated-seed pipeline."""
import hashlib
import json
from pathlib import Path
import sys


def observe_worker_seeds():
    """Observe the archived process without changing its imports, setters, RNGs or model calls."""
    import runpy

    destination, worker, *arguments = sys.argv[2:]
    if hashlib.sha256(Path(worker).read_bytes()).hexdigest() != (
            "125f75ebdeaf0bf03a58d269ed1d62e76bb676e08e1968afb91c5c5eb32ad24e"):
        raise AssertionError("Expected the verified archived ADB program")
    sys.argv = [worker, *arguments]
    observed = {"numpy_seed_calls": [], "tf_seed_calls": [], "fit_calls": [], "predict_calls": []}

    def observe(frame, event, value):
        name = frame.f_code.co_name
        if name == "main" and event == "c_return" and frame.f_code.co_filename == worker:
            np = frame.f_globals.get("np")
            if np is not None and value is np.random.seed:
                state = np.random.get_state()
                observed["numpy_seed_calls"].append({
                    "payload": int(frame.f_locals["p"]["seed"]), "algorithm": state[0],
                    "mt_state_sha256": hashlib.sha256(state[1].astype("<u4").tobytes()).hexdigest(),
                    "position": state[2]})
        if name == "set_random_seed" and event == "call":
            if frame.f_back.f_code.co_filename == worker:
                observed["tf_seed_calls"].append(int(frame.f_locals["seed"]))
        if name not in ("fit", "predict") or event not in ("call", "return"):
            return
        if frame.f_globals.get("__name__") != "aif360.algorithms.inprocessing.adversarial_debiasing":
            return
        model = frame.f_locals["self"]
        if event == "call":
            data = frame.f_locals["dataset"]
            entry = {"graph_seed": model.sess.graph.seed, "constructor_seed": model.seed,
                     "row_count": len(data.features), "features": list(data.feature_names)}
            if name == "fit":
                # AIF360 draws four int32 seeds from the live NumPy stream
                # before it builds the graph. Preview those from a private clone.
                np = frame.f_globals["np"]
                copied = np.random.RandomState(0)
                copied.set_state(np.random.get_state())
                i32 = np.iinfo(np.int32)
                entry["expected_draws"] = copied.randint(i32.min, i32.max, size=4).tolist()
            observed[name + "_calls"].append(entry)
        elif name == "fit":
            observed["fit_calls"][-1]["actual_draws"] = [int(getattr(model, f"seed{i}")) for i in range(1, 5)]

    sys.setprofile(observe)
    try:
        runpy.run_path(worker, run_name="__main__")
    finally:
        sys.setprofile(None)
    Path(destination).write_text(json.dumps(observed), encoding="utf-8")


if __name__ == "__main__" and sys.argv[1:2] == ["--observe-seeds"]:
    observe_worker_seeds()
    raise SystemExit(0)


import os
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.run import configure_cpu
configure_cpu(6)

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from scripts.legacy_single_protected import apply_single_protected
from scripts.legacy_training_preprocessing import apply_training_preprocessing
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor


class SeparatedRNGPipelineTests(unittest.TestCase):
    def test_actual_training_and_ceo_seeds_with_historical_rows_and_guard(self):
        from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing as CEO
        from scripts.legacy_separated_rng import apply_separated_rng, run_separated_rng
        from scripts.legacy_rng_audit import verify_rng_outputs

        prior, data, spec, *_ = synthetic_favorable_predecessor()
        single = apply_single_protected(apply_training_preprocessing(prior, data.frame, spec))
        separated = apply_separated_rng(single)
        self.assertEqual(separated.metadata["partition_id"], single.metadata["partition_id"])
        self.assertEqual(separated.metadata["adb_boundary_id"], single.metadata["adb_boundary_id"])
        for part in single.parts:
            np.testing.assert_array_equal(separated.parts[part].rows, single.parts[part].rows)

        rf_calls, ceo_fits, ceo_predictions = [], [], []
        rf_fit, ceo_fit, ceo_predict = RandomForestClassifier.fit, CEO.fit, CEO.predict
        def record_rf(model, x, y, **kwargs):
            rf_calls.append((model.random_state, kwargs.get("sample_weight")))
            return rf_fit(model, x, y, **kwargs)

        def record_ceo_fit(model, truth, scored):
            ceo_fits.append((model.cost_constraint, model.seed, truth.labels.ravel().copy(), scored.scores.ravel().copy()))
            return ceo_fit(model, truth, scored)

        def record_ceo_predict(model, scored, threshold=.5):
            result = ceo_predict(model, scored, threshold=threshold)
            # Replay the original library's two group draws, including <= for
            # fitted rates outside the usual probability interval. The source
            # RNG restarts at 3000 for each predict call, regardless of subset.
            rng = np.random.RandomState(3000)
            expected = scored.scores.ravel().copy()
            group = scored.protected_attributes.ravel()
            for a, rate, base in ((0, model.unpriv_mix_rate, model.base_rate_unpriv),
                                  (1, model.priv_mix_rate, model.base_rate_priv)):
                indices = np.flatnonzero(group == a)
                expected[indices[rng.random(len(indices)) <= rate]] = base
            ceo_predictions.append((model.cost_constraint, model.seed, group.copy(), expected,
                                    result.scores.ravel().copy(), result.labels.ravel().copy()))
            return result

        popen = subprocess.Popen
        with TemporaryDirectory() as directory:
            evidence = Path(directory) / "worker_seeds.json"
            def traced_popen(args, *other, **kwargs):
                if (isinstance(args, list) and len(args) == 4 and isinstance(args[1], str)
                        and Path(args[1]).name == "_run_adb_subprocess.py"):
                    args = [args[0], str(Path(__file__).resolve()), "--observe-seeds", str(evidence), *args[1:]]
                return popen(args, *other, **kwargs)
            with (patch.dict(os.environ, {"LOKY_MAX_CPU_COUNT": "6"}), threadpool_limits(limits=6),
                  patch.object(subprocess, "Popen", new=traced_popen),
                  patch.object(RandomForestClassifier, "fit", new=record_rf),
                  patch.object(CEO, "fit", new=record_ceo_fit), patch.object(CEO, "predict", new=record_ceo_predict)):
                original_state = np.random.get_state()
                try:
                    meta, arrays = run_separated_rng(separated, "RF")
                    after = np.random.get_state()
                    np.testing.assert_array_equal(after[1], original_state[1])
                    self.assertEqual((after[0], *after[2:]), (original_state[0], *original_state[2:]))
                finally:
                    np.random.set_state(original_state)
                failures = {n: s.get("error", s.get("reason")) for n, s in meta["stages"].items() if s["status"] != "success"}
                self.assertEqual(failures, {})
                metrics, audit = verify_rng_outputs(meta, arrays, single)
            observed = json.loads(evidence.read_bytes())

        self.assertEqual([seed for seed, _ in rf_calls], [1000, 1000])
        self.assertIsNone(rf_calls[0][1])
        np.testing.assert_array_equal(rf_calls[1][1], arrays["reweighing_weights"])
        state = np.random.RandomState(1000).get_state()
        self.assertEqual(observed["numpy_seed_calls"], [{
            "payload": 1000, "algorithm": state[0], "position": state[2],
            "mt_state_sha256": hashlib.sha256(state[1].astype("<u4").tobytes()).hexdigest()}])
        self.assertEqual(observed["tf_seed_calls"], [1000])
        fit, = observed["fit_calls"]
        self.assertEqual(fit["actual_draws"], fit["expected_draws"])
        visits = [fit, *observed["predict_calls"]]
        self.assertEqual([v["row_count"] for v in visits], [len(single.parts[p].rows) for p in ("train", "test", "validation")])
        for v in visits:
            self.assertEqual(v["graph_seed"], 1000)
            self.assertIsNone(v["constructor_seed"])
            self.assertEqual(v["features"], single.metadata["adb_feature_names"])

        constraints = ("fnr", "fpr", "weighted")
        self.assertEqual([(c, s) for c, s, *_ in ceo_fits], [(c, 3000) for c in constraints])
        for _, _, labels, scores in ceo_fits:
            np.testing.assert_array_equal(labels, arrays["validation_y"])
            np.testing.assert_array_equal(scores, np.clip(arrays["adb_validation_scores"], .001, .999))
        self.assertEqual([(c, s) for c, s, *_ in ceo_predictions], [(c, 3000) for c in constraints for _ in range(2)])
        for i, (cost, _, group, expected, actual, labels) in enumerate(ceo_predictions):
            part = ("validation", "test")[i % 2]
            np.testing.assert_array_equal(group, arrays[f"{part}_a"])
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(arrays[f"ceo_{cost}_{part}_scores"], expected)
            np.testing.assert_array_equal(arrays[f"ceo_{cost}_{part}_labels"], labels)
        self.assertEqual(audit["status_counts"], {"success": 7})
        self.assertEqual(audit["predictor_fit_attempts"], 3)
        self.assertEqual(meta["seed_roles"]["split_seed"], 42)
        guard = meta["stages"]["historical_guard"]
        self.assertEqual(meta["truthful_outputs"]["historical_guard"]["source_run_id"], guard["selected_run_id"])
        self.assertIn("validation", metrics[guard["selected_stage"]])


if __name__ == "__main__":
    unittest.main()
