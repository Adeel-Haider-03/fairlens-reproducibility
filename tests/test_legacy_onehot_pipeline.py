"""Observe the actual expanded estimator inputs and score lineage of a synthetic one-hot task."""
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
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from research.splits import split_indices
from scripts.legacy_onehot import apply_onehot, run_onehot
from scripts.legacy_onehot_pipeline import describe_onehot_outputs, verify_onehot_outputs
from tests.test_legacy_onehot import synthetic_joint_predecessor


class OneHotPipelineTests(unittest.TestCase):
    def test_actual_estimators_use_onehot_inputs_and_replay_raw_score_lineage(self):
        from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing as CEO

        previous, data, spec, manifest = synthetic_joint_predecessor()
        rows = split_indices(manifest, data)
        new = apply_onehot(previous, data, spec, manifest)
        self.assertEqual(new.metadata["partition_id"], previous.metadata["partition_id"])
        self.assertEqual(new.metadata["rng_seeds"], previous.metadata["rng_seeds"])
        self.assertNotEqual(new.prepared_id, previous.prepared_id)
        train = data.frame.iloc[rows["train"]]
        vocabulary = sorted(train["sector"].dropna().unique())
        sector = data.frame["sector"].fillna(train["sector"].mode().iloc[0])
        # A held-out category is unknown to every fitted indicator. Missing
        # observations take the independently computed training mode first.
        block = np.column_stack([sector == value for value in vocabulary])
        signal = data.frame["signal"].fillna(train["signal"].median())
        whole = np.column_stack((block, signal, data.groups))
        matrices = {p: np.asfortranarray(whole[ix]) for p, ix in rows.items()}
        self.assertTrue(np.all(block[rows["train"]].sum(axis=1) == 1))
        for name in ("validation", "test"):
            heldout = rows[name][~sector.iloc[rows[name]].isin(vocabulary).to_numpy()]
            self.assertGreater(len(heldout), 0)
            np.testing.assert_array_equal(block[heldout], np.zeros((len(heldout), len(vocabulary))))
        self.assertGreater(whole.shape[1], previous.parts["train"].x.shape[1])
        self.assertEqual(new.metadata["feature_names"], [*(f"categorical__sector_{v}" for v in vocabulary), "signal", "race"])
        scale = StandardScaler().fit(matrices["train"])
        adb_inputs = {p: np.column_stack((scale.transform(matrix)[:, :-1], data.groups[rows[p]]))
                      for p, matrix in matrices.items()}
        fits, predictions, calibrations, perturbations, adb_seeds = [], [], [], [], []
        fit, predict, calibrate, perturb = RandomForestClassifier.fit, RandomForestClassifier.predict, CEO.fit, CEO.predict

        def observe_fit(model, x, y, **kwargs):
            fits.append((model.random_state, x.copy(), y.copy(), kwargs.get("sample_weight")))
            return fit(model, x, y, **kwargs)

        def observe_predict(model, x):
            predictions.append(x.copy())
            return predict(model, x)

        def observe_calibration(model, truth, scored):
            calibrations.append((model.cost_constraint, model.seed, truth.labels.ravel().copy(),
                                 truth.protected_attributes.ravel().copy(), scored.scores.ravel().copy()))
            return calibrate(model, truth, scored)

        def observe_perturbation(model, scored, *args, **kwargs):
            perturbations.append((model.cost_constraint, model.seed, scored.protected_attributes.ravel().copy()))
            return perturb(model, scored, *args, **kwargs)

        popen = subprocess.Popen
        with TemporaryDirectory() as work:
            record = Path(work) / "adb.npz"
            observer = Path(__file__).with_name("test_legacy_single_protected_pipeline.py").resolve()

            def observe_popen(args, *other, **kwargs):
                if isinstance(args, list) and len(args) == 4 and Path(args[1]).name == "_run_adb_subprocess.py":
                    with Path(args[2]).open("rb") as stream:
                        adb_seeds.append(pickle.load(stream)["seed"])
                    args = [args[0], str(observer), "--observe-adb", str(record), *args[1:]]
                return popen(args, *other, **kwargs)

            with (patch.dict(os.environ, {"LOKY_MAX_CPU_COUNT": "6"}), threadpool_limits(limits=6),
                  patch.object(subprocess, "Popen", new=observe_popen), patch.object(RandomForestClassifier, "fit", new=observe_fit),
                  patch.object(RandomForestClassifier, "predict", new=observe_predict), patch.object(CEO, "fit", new=observe_calibration),
                  patch.object(CEO, "predict", new=observe_perturbation)):
                meta, arrays = run_onehot(new, "RF")
                failures = {k: v.get("error", v.get("reason")) for k, v in meta["stages"].items() if v["status"] != "success"}
                self.assertEqual(failures, {})
                metrics, audit = verify_onehot_outputs(meta, arrays, previous, data, spec, manifest)
                with self.assertRaisesRegex(ValueError, "validation_ordinals"):
                    verify_onehot_outputs(meta, {**arrays, "validation_ordinals": arrays["validation_ordinals"][::-1]},
                                         previous, data, spec, manifest)
            with np.load(record, allow_pickle=False) as observed:
                self.assertEqual(observed["calls"].tolist(), ["fit", "predict", "predict"])
                for i, part in enumerate(("train", "test", "validation"), 1):
                    np.testing.assert_array_equal(observed[f"{i}_features"], adb_inputs[part])
                    np.testing.assert_array_equal(observed[f"{i}_labels"].ravel(), data.labels[rows[part]])
                    np.testing.assert_array_equal(observed[f"{i}_protected_attributes"].ravel(), data.groups[rows[part]])
                    self.assertEqual(observed[f"{i}_feature_names"].tolist(),
                                     [*(f"x{col}" for col in range(whole.shape[1] - 1)), "race"])
                    self.assertEqual(observed[f"{i}_protected_names"].tolist(), ["race"])
                    if part != "train":
                        scores = observed[f"{i}_returned_scores"].ravel()
                        np.testing.assert_array_equal(np.clip(scores, .001, .999), arrays[f"adb_{part}_scores"])
                        np.testing.assert_array_equal(observed[f"{i}_returned_labels"].ravel(), arrays[f"adb_{part}_labels"])
                np.testing.assert_array_equal(observed["1_instance_weights"], arrays["reweighing_weights"])
        self.assertEqual(adb_seeds, [1000])
        self.assertEqual(len(fits), 2)
        for seed, x, y, _ in fits:
            self.assertEqual(seed, 1000)
            np.testing.assert_array_equal(x, matrices["train"])
            np.testing.assert_array_equal(y, data.labels[rows["train"]])
        self.assertIsNone(fits[0][-1])
        np.testing.assert_array_equal(fits[1][-1], arrays["reweighing_weights"])
        self.assertEqual(len(predictions), 4)
        for x, part in zip(predictions, ("test", "validation") * 2):
            np.testing.assert_array_equal(x, matrices[part])
        costs = ("fnr", "fpr", "weighted")
        self.assertEqual([(c, s) for c, s, *_ in calibrations], [(c, 3000) for c in costs])
        for _, _, truth, group, parent in calibrations:
            np.testing.assert_array_equal(truth, data.labels[rows["validation"]])
            np.testing.assert_array_equal(group, data.groups[rows["validation"]])
            np.testing.assert_array_equal(parent, np.clip(arrays["adb_validation_scores"].astype(float), .001, .999))
        self.assertEqual([(c, s) for c, s, _ in perturbations], [(c, 3000) for c in costs for _ in range(2)])
        for (_, _, group), part in zip(perturbations, ("validation", "test") * 3):
            np.testing.assert_array_equal(group, data.groups[rows[part]])
        self.assertEqual(audit["status_counts"], {"success": 7})
        self.assertEqual(audit["raw_prediction_stages"], 6)
        self.assertEqual(audit["predictor_fit_attempts"], 3)
        self.assertEqual(audit["split_manifest_id"], manifest["manifest_id"])
        self.assertEqual(meta["rung"], "onehot")
        for name in ("baseline", "reweighing", "adb", "historical_guard"):
            self.assertEqual(meta["stages"][name]["identity"]["rung"], "onehot")
            self.assertEqual(meta["stages"][name]["identity"]["preparation_id"], new.prepared_id)
        guard = meta["stages"]["historical_guard"]
        self.assertEqual(guard["diagnostics"]["validation"]["sample_ids"], rows["validation"].astype(str).tolist())
        self.assertEqual(meta["truthful_outputs"]["historical_guard"]["predictions"],
                         meta["truthful_outputs"][guard["selected_stage"]]["predictions"])
        for metric in metrics.values():
            for part, result in metric.items():
                for g in (0, 1):
                    self.assertEqual(result["by_group"][str(g)]["counts"]["n"], np.count_nonzero(data.groups[rows[part]] == g))
        corrupted = deepcopy(meta)
        corrupted["stages"]["baseline"]["identity"]["preparation_id"] = previous.prepared_id
        with self.assertRaisesRegex(ValueError, "baseline identity"):
            describe_onehot_outputs(corrupted, arrays)
        corrupted = deepcopy(meta)
        corrupted["stages"]["historical_guard"]["diagnostics"]["validation"]["sample_ids"] = rows["test"].astype(str).tolist()
        with self.assertRaisesRegex(ValueError, "Guard used different validation rows"):
            describe_onehot_outputs(corrupted, arrays)


if __name__ == "__main__":
    unittest.main()
