"""Exercise the age correction at actual estimator, calibration, guard and evaluation boundaries."""
from copy import deepcopy
import os
from pathlib import Path
import pickle
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.run import configure_cpu
configure_cpu(6)

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from scripts.legacy_german_group import apply_german_group, run_german_group
from scripts.legacy_german_group_audit import describe_german_outputs, verify_german_outputs
from tests.test_legacy_german_group import synthetic_german_predecessor


class GermanGroupPipelineTests(unittest.TestCase):
    def test_source_age_at_rf_adb_ceo_guard_and_evaluation(self):
        from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing as CEO

        prior, data = synthetic_german_predecessor()
        prepared = apply_german_group(prior, data)
        ages = np.asarray(data.metadata["source_ages"])
        groups = {p: (ages[v.rows] > 25).astype(float) for p, v in prior.parts.items()}
        ordinary, adb = {}, {}
        for part, old in prior.parts.items():
            self.assertGreater(np.count_nonzero(old.a != groups[part]), 0)
            ordinary[part] = np.column_stack((old.x[:, :-1], groups[part]))
            adb[part] = np.column_stack((old.scaled[:, :-1], groups[part]))
        seed = prior.metadata["rng_seeds"]["training_seed"]
        prediction_seed = prior.metadata["rng_seeds"]["prediction_seed"]
        self.assertEqual(prior.metadata["rng_seeds"], prepared.metadata["rng_seeds"])
        rf_fits, rf_predictions, ceo_fits, ceo_predictions, adb_seeds = [], [], [], [], []
        fit, predict, calibrate, perturb = RandomForestClassifier.fit, RandomForestClassifier.predict, CEO.fit, CEO.predict

        def observe_fit(model, x, y, **kwargs):
            rf_fits.append((model.random_state, x.copy(), y.copy(), kwargs.get("sample_weight")))
            return fit(model, x, y, **kwargs)

        def observe_predict(model, x):
            rf_predictions.append(x.copy())
            return predict(model, x)

        def observe_calibration(model, truth, scored):
            ceo_fits.append((model.cost_constraint, model.seed, truth.protected_attributes.ravel().copy(),
                             truth.labels.ravel().copy(), scored.protected_attributes.ravel().copy(),
                             scored.scores.ravel().copy()))
            return calibrate(model, truth, scored)

        def observe_perturbation(model, scored, *args, **kwargs):
            ceo_predictions.append((model.cost_constraint, model.seed, scored.protected_attributes.ravel().copy()))
            return perturb(model, scored, *args, **kwargs)

        launcher = subprocess.Popen
        with TemporaryDirectory() as directory:
            record = Path(directory) / "adb.npz"
            observer = Path(__file__).with_name("test_legacy_single_protected_pipeline.py").resolve()

            def observed_worker(args, *other, **kwargs):
                if isinstance(args, list) and len(args) == 4 and Path(args[1]).name == "_run_adb_subprocess.py":
                    with Path(args[2]).open("rb") as handle:
                        adb_seeds.append(pickle.load(handle)["seed"])
                    args = [args[0], str(observer), "--observe-adb", str(record), *args[1:]]
                return launcher(args, *other, **kwargs)

            with (patch.dict(os.environ, {"LOKY_MAX_CPU_COUNT": "6"}), threadpool_limits(limits=6),
                  patch.object(subprocess, "Popen", new=observed_worker),
                  patch.object(RandomForestClassifier, "fit", new=observe_fit),
                  patch.object(RandomForestClassifier, "predict", new=observe_predict),
                  patch.object(CEO, "fit", new=observe_calibration), patch.object(CEO, "predict", new=observe_perturbation)):
                meta, arrays = run_german_group(prepared, "RF")
                failures = {k: v.get("error", v.get("reason")) for k, v in meta["stages"].items()
                            if v["status"] != "success"}
                self.assertEqual(failures, {})
                metrics, audit = verify_german_outputs(meta, arrays, prior, data)
                with self.assertRaisesRegex(ValueError, "test_a"):
                    verify_german_outputs(meta, {**arrays, "test_a": prior.parts["test"].a}, prior, data)

            with np.load(record, allow_pickle=False) as observed:
                self.assertEqual(observed["calls"].tolist(), ["fit", "predict", "predict"])
                for i, part in enumerate(("train", "test", "validation"), 1):
                    np.testing.assert_array_equal(observed[f"{i}_features"], adb[part])
                    self.assertEqual(observed[f"{i}_protected_names"].tolist(), ["age_binary"])
                    np.testing.assert_array_equal(observed[f"{i}_protected_attributes"].ravel(), groups[part])
                    np.testing.assert_array_equal(observed[f"{i}_labels"].ravel(), prior.parts[part].y)
                np.testing.assert_array_equal(observed["1_instance_weights"], arrays["reweighing_weights"])
        self.assertEqual(adb_seeds, [seed])
        self.assertEqual(len(rf_fits), 2)
        for observed_seed, x, y, _ in rf_fits:
            self.assertEqual(observed_seed, seed)
            np.testing.assert_array_equal(x, ordinary["train"])
            np.testing.assert_array_equal(y, prior.parts["train"].y)
        self.assertIsNone(rf_fits[0][-1])
        np.testing.assert_array_equal(rf_fits[1][-1], arrays["reweighing_weights"])
        self.assertEqual(len(rf_predictions), 4)
        for x, part in zip(rf_predictions, ("test", "validation") * 2):
            np.testing.assert_array_equal(x, ordinary[part])
        costs = ("fnr", "fpr", "weighted")
        self.assertEqual([(c, s) for c, s, *_ in ceo_fits], [(c, prediction_seed) for c in costs])
        for _, _, true_groups, labels, scored_groups, scores in ceo_fits:
            np.testing.assert_array_equal(true_groups, groups["validation"])
            np.testing.assert_array_equal(scored_groups, groups["validation"])
            np.testing.assert_array_equal(labels, prior.parts["validation"].y)
            np.testing.assert_array_equal(scores, np.clip(arrays["adb_validation_scores"], .001, .999))
        self.assertEqual([(c, s) for c, s, _ in ceo_predictions], [(c, prediction_seed) for c in costs for _ in range(2)])
        for (_, _, group), p in zip(ceo_predictions, ("validation", "test") * 3):
            np.testing.assert_array_equal(group, groups[p])
        reference_min = min(np.count_nonzero(prior.parts["validation"].a == g) for g in (0, 1))
        self.assertLess(reference_min, 50)
        self.assertTrue(meta["stages"]["historical_guard"]["diagnostics"]["support_gate"]["passed"])
        self.assertEqual(audit["status_counts"], {"success": 7})
        self.assertEqual(audit["predictor_fit_attempts"], 3)
        self.assertEqual(audit["raw_prediction_stages"], 6)
        for result in metrics.values():
            for part, scores in result.items():
                for g in (0, 1):
                    self.assertEqual(scores["by_group"][str(g)]["counts"]["n"], np.count_nonzero(groups[part] == g))
        fake = deepcopy(meta)
        fake["stages"]["ceo_fpr"]["identity"]["partition_id"] = prior.metadata["partition_id"]
        with self.assertRaisesRegex(ValueError, "ceo_fpr identity"):
            describe_german_outputs(fake, arrays)
        fake = deepcopy(meta)
        fake["stages"]["ceo_fpr"]["ceo_parameters"]["base_rates"]["0"] += .01
        with self.assertRaisesRegex(ValueError, "base rate"):
            describe_german_outputs(fake, arrays)


if __name__ == "__main__":
    unittest.main()
