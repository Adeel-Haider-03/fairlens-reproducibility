"""Observe the actual ADB fit and predictions on a synthetic single-protected rung."""
from pathlib import Path
import sys


def observe_archived_worker():
    """Profile three genuine estimator calls; capture their inputs and returned predictions."""
    import hashlib
    import runpy

    destination, worker, *arguments = sys.argv[2:]
    if hashlib.sha256(Path(worker).read_bytes()).hexdigest() != (
            "125f75ebdeaf0bf03a58d269ed1d62e76bb676e08e1968afb91c5c5eb32ad24e"):
        raise AssertionError("Expected the archived ADB working-copy program")
    sys.argv = [worker, *arguments]
    seen = []
    arrays = {}

    def observe(frame, event, result):
        # Checking at method entry sees BinaryLabelDataset after the archived
        # constructor, including the column AIF360 makes available to ADB.
        method = frame.f_code.co_name
        if event not in ("call", "return") or method not in ("fit", "predict"):
            return
        if frame.f_globals.get("__name__") != "aif360.algorithms.inprocessing.adversarial_debiasing":
            return
        if event == "call":
            seen.append(method)
            data = frame.f_locals["dataset"]
            prefix = str(len(seen))
            for field in ("features", "protected_attributes", "labels", "instance_weights"):
                arrays[f"{prefix}_{field}"] = getattr(data, field).copy()
            arrays[prefix + "_feature_names"] = list(data.feature_names)
            arrays[prefix + "_protected_names"] = list(data.protected_attribute_names)
        elif method == "predict":
            arrays[f"{len(seen)}_returned_labels"] = result.labels.copy()
            arrays[f"{len(seen)}_returned_scores"] = result.scores.copy()

    # Do not import TensorFlow, NumPy or AIF360 ahead of the archived program.
    # It retains its own import order and RNG initialization.
    sys.setprofile(observe)
    try:
        runpy.run_path(worker, run_name="__main__")
    finally:
        sys.setprofile(None)
    import numpy as np
    np.savez(destination, **arrays, calls=seen)


if __name__ == "__main__" and sys.argv[1:2] == ["--observe-adb"]:
    observe_archived_worker()
    raise SystemExit(0)


from copy import deepcopy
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

from scripts import legacy_compatibility as legacy
from scripts.legacy_rung_protocol import resolve_rung
from scripts.legacy_single_protected import apply_single_protected, run_single_protected
from scripts.legacy_training_preprocessing import apply_training_preprocessing
from scripts.legacy_truthful_outputs import verify_truthful_outputs
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor


class SingleProtectedPipelineTests(unittest.TestCase):
    def test_real_estimator_inputs_and_truthful_selected_predictions(self):
        prior, data, spec, *_ = synthetic_favorable_predecessor()
        training = apply_training_preprocessing(prior, data.frame, spec)
        single = apply_single_protected(training)
        # Mixed held-out numeric/missing/category perturbations must not move
        # any row, alter training inputs or advance the RNG correction.
        perturbed = data.frame.copy()
        val = training.parts["validation"]
        perturbed.loc[val.rows[:7], "signal"] = np.nan
        perturbed.loc[training.parts["test"].rows[:9], "sector"] = "new_holdout"
        changed = apply_single_protected(apply_training_preprocessing(prior, perturbed, spec))
        self.assertEqual(single.metadata["fit_state_id"], changed.metadata["fit_state_id"])
        for p, part in single.parts.items():
            np.testing.assert_array_equal(part.rows, changed.parts[p].rows)
            np.testing.assert_array_equal(part.y, changed.parts[p].y)
            np.testing.assert_array_equal(part.a, changed.parts[p].a)
        np.testing.assert_array_equal(single.parts["train"].x, changed.parts["train"].x)

        forest_inputs = []
        fit = RandomForestClassifier.fit
        def observe_forest(model, x, y, **kwargs):
            forest_inputs.append((x.copy(), y.copy(), kwargs.get("sample_weight")))
            return fit(model, x, y, **kwargs)

        popen = subprocess.Popen
        with TemporaryDirectory() as directory:
            record = Path(directory) / "observed.npz"
            def launch_observed(args, *other, **kwargs):
                if (isinstance(args, list) and len(args) == 4 and isinstance(args[1], str)
                        and Path(args[1]).name == "_run_adb_subprocess.py"):
                    args = [args[0], str(Path(__file__).resolve()), "--observe-adb", str(record), *args[1:]]
                return popen(args, *other, **kwargs)

            with (patch.dict(os.environ, {"LOKY_MAX_CPU_COUNT": "6"}), threadpool_limits(limits=6),
                  patch.object(legacy.subprocess, "Popen", new=launch_observed),
                  patch.object(RandomForestClassifier, "fit", new=observe_forest)):
                meta, arrays = run_single_protected(single, "RF")
                failures = {name: stage.get("error", stage.get("reason")) for name, stage in meta["stages"].items()
                            if stage["status"] != "success"}
                self.assertEqual(failures, {})
                from scripts.check_single_protected import audit_single_outputs
                metrics, audit = audit_single_outputs(meta, arrays, training)
                verify_truthful_outputs(meta, arrays)
                wrong_weights = arrays["reweighing_weights"].copy()
                wrong_weights[0] += .125
                with self.assertRaisesRegex(ValueError, "Weights differ"):
                    audit_single_outputs(meta, {**arrays, "reweighing_weights": wrong_weights}, training)

            self.assertEqual(len(forest_inputs), 2)
            for x, y, _ in forest_inputs:
                np.testing.assert_array_equal(x, training.parts["train"].x)
                np.testing.assert_array_equal(y, training.parts["train"].y)
            self.assertIsNone(forest_inputs[0][2])
            np.testing.assert_array_equal(forest_inputs[1][2], arrays["reweighing_weights"])
            with np.load(record, allow_pickle=False) as observed:
                self.assertEqual(observed["calls"].tolist(), ["fit", "predict", "predict"])
                for index, name in enumerate(("train", "test", "validation"), 1):
                    part = training.parts[name]
                    expected = np.column_stack([part.scaled[:, :-1], part.a])
                    actual = observed[f"{index}_features"]
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(observed[f"{index}_feature_names"].tolist(), ["x0", "x1", "race"])
                    self.assertEqual(observed[f"{index}_protected_names"].tolist(), ["race"])
                    np.testing.assert_array_equal(observed[f"{index}_protected_attributes"].ravel(), part.a)
                    np.testing.assert_array_equal(observed[f"{index}_labels"].ravel(), part.y)
                    if name == "train":
                        np.testing.assert_array_equal(observed["1_instance_weights"], arrays["reweighing_weights"])
                    else:
                        # The archived program intentionally clips its returned
                        # scores before passing them on to the raw CEO candidates.
                        np.testing.assert_array_equal(observed[f"{index}_returned_labels"].ravel(),
                                                      arrays[f"adb_{name}_labels"])
                        raw = observed[f"{index}_returned_scores"].ravel()
                        np.testing.assert_array_equal(np.clip(raw, .001, .999), arrays[f"adb_{name}_scores"])

        before = resolve_rung("compas", "RF", 42, "training_only_preprocessing")
        for role in ("training_seed", "adb_training_seed", "split_seed", "prediction_seed"):
            self.assertEqual(before[role], meta["seed_roles"][role])
        self.assertEqual(audit["predictor_fit_attempts"], 3)
        self.assertEqual(audit["status_counts"], {"success": 7})
        self.assertEqual(set(metrics["adb"]), {"validation", "test"})
        guard = meta["stages"]["historical_guard"]
        chosen = guard["selected_stage"]
        output = meta["truthful_outputs"]["historical_guard"]
        self.assertEqual(output["source_stage"], chosen)
        self.assertEqual(output["source_run_id"], meta["stages"][chosen]["run_id"])
        for part in ("validation", "test"):
            for field in ("labels", "scores"):
                pointer = output["predictions"][part][field]
                self.assertEqual(pointer["array"], f"{chosen}_{part}_{field}")
                self.assertEqual(pointer["sha256"], meta["stages"][chosen]["output_sha256"][pointer["array"]])
        altered = deepcopy(meta)
        altered["truthful_outputs"]["historical_guard"]["source_stage"] = (
            "ceo_fnr" if chosen == "reweighing" else "reweighing")
        with self.assertRaises(ValueError):
            verify_truthful_outputs(altered, arrays)


if __name__ == "__main__":
    unittest.main()
