"""Check C4 oracle matching, Bernoulli prediction replay and seed-invariance claims."""
from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.artifacts import ArtifactStore
from research.frozen import decision_state
from research.methods import classical
from scripts import c4_predictions as reader
from scripts.paired_statistics import PredictionRun


class C4PredictionTests(unittest.TestCase):
    def test_eg_uses_shared_forest_recipe_including_seed_and_reduction(self):
        seed = 1022
        source = {"fairlearn_version": "fixture"}
        diag = {"frozen_state": decision_state("EG-RF", {}), "validation_or_test_used_for_training": False,
                "oracle_cloning": "sklearn.base.clone; each oracle receives identical declared estimator seed"}
        params = {"model_name": "RF", "method": "eg", "training_seed": seed, "threads": 6, "sklearn_version": "1.8.0",
                  "estimator": classical._make_estimator("RF", seed, 6, {}).get_params(deep=False),
                  "eg_probability_contract": classical.EG_PROBABILITY_POLICY, "probability_adapter": source,
                  "reduction": reader.REDUCTION}
        reader._verify_recipe("EG-RF", seed, params, diag, source)
        for field, key, value in (("estimator", "random_state", seed+1), ("estimator", "n_estimators", 101),
                                  ("reduction", "max_iter", 10)):
            with self.subTest(key=key):
                modified = deepcopy(params)
                modified[field][key] = value
                with self.assertRaisesRegex(ValueError, "differs"):
                    reader._verify_recipe("EG-RF", seed, modified, diag, source)

    def test_p0_decisions_use_the_effective_mixture_probability_and_uniforms(self):
        ids = np.array(["row-a", "row-b", "row-c", "row-d"])
        truth, groups = np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])
        weights = [1.0 + 1e-15]
        raw = np.array([.5, .5, .5, weights[0]])
        effective, audit = classical.canonicalize_eg_decision_probabilities(raw, weights)
        replay = effective >= np.random.RandomState(3000).rand(len(ids))
        self.assertFalse(np.array_equal(replay, effective >= .5))
        fit_id = "fit-42"
        fit_diag = {"frozen_state": decision_state("EG-LR", {}), "mixture_weights": {"0": weights[0]},
                    "eg_probability_observations": {audit["raw_sha256"]: audit}, "score_semantics": {"test": "decision_probability"}}
        pred_diag = {"frozen_state": fit_diag["frozen_state"], "fitted_run_id": fit_id, "score_semantics": fit_diag["score_semantics"]}
        arrays = {"test_sample_ids": ids, "test_labels": replay, "test_scores": effective, "test_y_true": truth,
                  "test_groups": groups, "test_extra_raw_eg_decision_probabilities": raw,
                  "test_extra_eg_upper_endpoint_correction": raw > 1}
        with TemporaryDirectory() as temp:
            store = ArtifactStore(temp)
            def check(tag, payload, diag=pred_diag):
                row = store.complete(store.start({"fixture": tag}), elapsed_seconds=.1, resolved_params={}, metrics={},
                                     predictions=payload, diagnostics=diag)
                return reader._eg_run(store.root, row, fit_id, 1000, (ids, truth, groups, ids), fit_diag)
            run = check("good", arrays)
            self.assertEqual(run.score_semantics, "decision_probability")
            np.testing.assert_array_equal(run.decisions, replay)
            with self.assertRaisesRegex(ValueError, "p0 decisions"):
                check("threshold", {**arrays, "test_labels": effective >= .5})
            with self.assertRaisesRegex(ValueError, "probabilities"):
                check("mask", {**arrays, "test_extra_eg_upper_endpoint_correction": np.zeros(len(ids), dtype=bool)})
            with self.assertRaisesRegex(ValueError, "semantics"):
                check("semantics", arrays, {**pred_diag, "score_semantics": {"test": "outcome_probability"}})

    def test_only_complete_and_constant_lr_paths_can_be_reported_as_invariant(self):
        decisions = np.array([0, 1])
        runs = [PredictionRun(run_id=seed, block_id=seed, decisions=decisions, scores=decisions.astype(float),
                              observation_ids=["a", "b"], y_true=decisions, groups=decisions) for seed in range(1000, 1030)]
        self.assertTrue(reader._stability("EG-LR", runs)["training_seed_insensitivity_verified"])
        for arm, batch in (("EG-RF", runs), ("EG-LR", runs[1:])):
            self.assertFalse(reader._stability(arm, batch)["training_seed_insensitivity_verified"])
        runs[0].scores[0] = .01
        self.assertFalse(reader._stability("EG-LR", runs)["training_seed_insensitivity_verified"])
