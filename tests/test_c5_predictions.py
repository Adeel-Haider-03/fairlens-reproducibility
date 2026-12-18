"""C5 follows the actual p0 parent and retains numerical root/blocked stage accounting."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from research.frozen import decision_state
from scripts import c5_predictions as reader


class C5PredictionTests(unittest.TestCase):
    def test_post_selection_checks_parent_fit_and_avoids_clipped_sensitivity(self):
        context = {"training_seed": 1000}
        base = {"node_id": "fit", "context": context}
        raw = {"node_id": "base-p0", "context": context}
        post = {"node_id": "post", "kind": "postprocess_fit", "experiments": ["A"],
                "context": context, "dependencies": ["base-p0"], "spec": {
                    "parent_prediction_id": "base-p0", "parent_fit_id": "fit", "parent_score_transform": "none",
                    "method": "CEO", "fit_partition": "validation", "parameters": reader.PARAMS["CEO"],
                    "fit_prediction_seed": 3000, "ceo_validity": "strict"}}
        child = {"node_id": "post-p0", "kind": "prediction", "experiments": ["A"], "context": context,
                 "dependencies": ["post"], "spec": {"fitted_id": "post", "prediction_seed": 3000,
                                                    "partitions": ["validation", "test"]}}
        clipped = deepcopy(post)
        clipped.update(node_id="clipped")
        clipped["spec"]["parent_score_transform"] = "legacy_clip_0.001_0.999"
        nodes = {n["node_id"]: n for n in (post, child, clipped)}
        def bases(*args):
            return {"german": {("B-LR", 1000): (base, raw)}}
        with patch.object(reader, "TRAINING_SEEDS", [1000]), patch.object(
            reader.c4_predictions, "_selected_nodes", side_effect=bases
        ):
            cells = reader._selected_nodes(nodes, ["german"], ["ceo-b-lr"])
            self.assertEqual(cells["german"]["CEO(B-LR)", 1000], (post, child))
            post["spec"]["parent_fit_id"] = "wrong-fit"
            with self.assertRaisesRegex(ValueError, "fitted parent"):
                reader._selected_nodes(nodes, ["german"], ["ceo-b-lr"])

    def test_to_reconstructs_probabilities_from_actual_parent_and_replays_p0(self):
        parent = {"scores": np.array([.7, .2, .7, .7])}
        groups = np.array([0, 0, 1, 1])
        rule = {"p0": .5, "operation0": {"operator": ">", "threshold": .5},
                "p1": .5, "operation1": {"operator": ">", "threshold": "+Infinity"},
                "p_ignore": .2, "prediction_constant": .5}
        diag = {"interpolation_rules": {"0": rule, "1": rule}}
        scores = np.array([.5, .1, .5, .5])
        labels = scores >= np.random.RandomState(3000).rand(4)
        fields = {"extra_parent_scores": parent["scores"], "scores": scores, "labels": labels}
        reader._replay_part("TO", decision_state("TO", {}), diag, parent, fields, groups)
        with self.assertRaisesRegex(ValueError, "actual p0 parent"):
            reader._replay_part("TO", {}, diag, {"scores": parent["scores"][::-1]}, fields, groups)
        with self.assertRaisesRegex(ValueError, "p0 scores or decisions"):
            reader._replay_part("TO", {}, diag, parent, {**fields, "labels": scores >= .5}, groups)

    def test_ceo_replays_scores_and_rejects_invalid_mix_even_with_binary_decisions(self):
        parent = {"scores": np.array([.6, .25, .1, .75])}
        groups = np.array([0, 1, 0, 1])
        state = decision_state("CEO", {"mix_rates": {"0": 1., "1": 0.}, "base_rates": {"0": .4, "1": .3}})
        fields = {"extra_parent_scores": parent["scores"], "scores": np.array([.4, .25, .4, .75]),
                  "labels": np.array([0, 0, 0, 1]), "extra_decision_probabilities": np.array([0., 0., 0., 1.])}
        reader._replay_part("CEO", state, {}, parent, fields, groups)
        state["mix_rates"]["0"] = 1.1
        with self.assertRaisesRegex(ValueError, "invalid mix_rates"):
            reader._replay_part("CEO", state, {}, parent, fields, groups)

    def test_numerical_root_and_multistage_dependency_are_counted_separately(self):
        kinds = {"r0": "numerical", "r1": "dependency", "r2": "dependency", "r3": "dependency"}
        failures = {"r0": {"message": "bad probability", "exception_type": "NumericalError", "diagnostics": {}}}
        failures.update({f"r{i}": {"diagnostics": {"parent_id": f"r{i-1}"}} for i in (1, 2, 3)})
        nodes = {f"n{i}": {"node_id": f"n{i}", "kind": kind}
                 for i, kind in enumerate(("fit", "prediction", "postprocess_fit", "prediction"))}
        rows = {f"n{i}": {"run_id": f"r{i}", "status": "failed", "checksums": {"failure.json": f"sha{i}"}}
                for i in range(4)}
        roots = reader._failure_roots(failures, kinds, rows, nodes)
        for i in (0, 1, 2, 3):
            self.assertEqual(roots[f"r{i}"]["run_id"], "r0")
            self.assertEqual(roots[f"r{i}"]["failure_sha256"], "sha0")
        base, _, _ = reader._record("B-LR", 1000, (nodes["n0"], nodes["n1"]), rows, kinds, roots)
        post, _, _ = reader._record("CEO(B-LR)", 1000, (nodes["n2"], nodes["n3"]), rows, kinds, roots)
        self.assertEqual(base["fit_failure_class"], "numerical")
        self.assertEqual(post["fit_failure_class"], "dependency")
        self.assertEqual(post["root_failure"], base["root_failure"])
        self.assertEqual(reader._counts([post]), {"planned": 1, "attempted": 0, "completed": 0, "failed": 0,
                                                  "blocked": 1, "failed_fits": 0, "blocked_fits": 1})
        stability = reader._stability("B-LR", "CEO", [], [post], {"training_seed_insensitivity_verified": False})
        self.assertEqual(stability["distinct_score_vectors"], 0)
        self.assertFalse(stability["training_seed_insensitivity_verified"])
