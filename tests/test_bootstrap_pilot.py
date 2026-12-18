"""Input integrity and masking at the saved-output timing entry point."""
import unittest
from unittest.mock import patch

import numpy as np

from research.registry import recipe
from scripts import run_bootstrap_pilot as pilot
from scripts.run_measured_pilot import expected_attempts


class BootstrapPilotTests(unittest.TestCase):
    def test_reordered_predictions_align_by_id_and_verify_source_labels(self):
        arrays = {"test_sample_ids": np.array(["b", "a"]), "test_labels": np.array([0, 1]),
                  "test_scores": np.array([.2, .8]), "test_y_true": np.array([1, 0]),
                  "test_groups": np.array([0, 1])}
        inputs = (np.array(["a", "b"]), np.array([0, 1]), np.array([1, 0]))
        decisions, scores = pilot.align_test_output(arrays, *inputs)
        np.testing.assert_array_equal(decisions, [1, 0])
        np.testing.assert_array_equal(scores, [.8, .2])
        for field, bad in (("test_sample_ids", ["a", "a"]), ("test_sample_ids", ["a", "c"]),
                           ("test_groups", [1, 0]), ("test_y_true", [0, 1]), ("test_scores", [.4])):
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                pilot.align_test_output({**arrays, field: np.array(bad)}, *inputs)

    def test_selection_is_bound_to_all_24_parents_and_their_audited_run_ids(self):
        nodes = []
        for dataset in pilot.DATASETS:
            for seed in pilot.SEEDS:
                for arm in pilot.ARMS:
                    key = f"{dataset}-{seed}-{arm}"
                    nodes.append({"kind": "fit", "node_id": key, "scientific_id": key,
                                  "experiments": ["A"], "dependencies": [], "blocked_by": [],
                                  "context": {"dataset": dataset, "repeat_id": 0, "training_seed": seed,
                                              "include_protected": True, "encoding": "onehot"},
                                  "spec": {"system": arm, "recipe": recipe(arm), "split_seed": 2000}})
        manifest = {"nodes": nodes, "environment_id": "env", "provenance_id": "source"}
        attempts = expected_attempts(manifest, [n["node_id"] for n in nodes])
        rows = [{"node_id": n["node_id"], "run_id": attempts[n["node_id"]]["run_id"],
                 "kind": "fit", "status": "success", "execution": "new", "status_sha256": "status",
                 "system": n["spec"]["system"], **n["context"]} for n in nodes]
        self.assertEqual(len(pilot.reviewed_selection(manifest, {"stages": rows})), 24)
        for change in ({"status": "failed"}, {"run_id": rows[-1]["run_id"]}, {"repeat_id": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                pilot.reviewed_selection(manifest, {"stages": [{**rows[0], **change}, *rows[1:]]})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            pilot.reviewed_selection({**manifest, "nodes": nodes[:-1]}, {"stages": rows})

    def test_timer_emits_design_counts_and_digest_with_comparative_results_masked(self):
        ids = ["a", "b", "c", "d"]
        truth, groups = [0, 1, 0, 1], [0, 0, 1, 1]
        def run(name, decisions, scores):
            return pilot.PredictionRun(name, ids, truth, groups, decisions, block_id="block",
                                       entity_ids=ids, scores=scores, score_semantics="outcome_probability")
        arms = {pilot.ARMS[0]: [run("rw", truth, [.1, .8, .3, .55])],
                pilot.ARMS[1]: [run("b", [1, 0, 0, 0], [.6, .3, .1, .4])]}
        pop = {"test_rows": 4, "test_entities": 4}
        with patch.object(pilot, "REPLICATES", 24), patch.object(pilot, "load_arms", return_value=(arms, [], pop)), \
                patch.object(pilot, "check_cell_resources"), \
                patch.object(pilot, "ResourceMonitor") as resource:
            resource.return_value.__enter__.return_value.result = {"status": "passed"}
            cell = pilot.measured_dataset("fixture", {})
        for view in ("fixed_test", "combined"):
            measured = cell["views"][view]
            self.assertEqual(set(measured), {"elapsed_seconds", "process_cpu_seconds", "statistics_sha256",
                             "valid_replicates_by_endpoint", "test_resampling", "di_rate_cases_pooled_across_arms"})
            self.assertEqual(measured["valid_replicates_by_endpoint"]["balanced_accuracy"], 24)
            self.assertEqual(len(measured["statistics_sha256"]), 64)
            self.assertEqual(measured["test_resampling"]["unit"], "fixed" if view == "fixed_test" else "row")

    def test_serial_wall_and_cpu_durations_fit_the_enclosing_worker(self):
        cell = {"resources": {"elapsed_seconds": 10., "cpu_seconds": 4.},
                "monitored_workload_wall_seconds": 12.,
                "views": {v: {"elapsed_seconds": 4., "process_cpu_seconds": 2.} for v in ("fixed_test", "combined")}}
        with patch.object(pilot, "_resource_checks"):
            pilot.check_cell_resources(cell)
            for field, excess in (("elapsed_seconds", 7.), ("process_cpu_seconds", 3.)):
                bad = {**cell["views"]["combined"], field: excess}
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "exceed"):
                    pilot.check_cell_resources({**cell, "views": {**cell["views"], "combined": bad}})
