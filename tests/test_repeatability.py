import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import ArtifactStore, ArtifactIntegrityError, canonical_hash
from research.campaign import _attempt_identity
from research.campaign_stages import DependencyFailure
from research.apply_policies import PolicySelectionError
from research.methods.postprocessing import PostprocessingFitError
from scripts.verify_repeatability import audit_repeatability, normalized_nodes, DATASETS


class RepeatabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = {"schema_version": 1, "purpose": "bound_campaign_plan", "provenance_id": "provenance",
                         "environment_id": "environment", "registry_sha256": "registry", "nodes": [],
                         "provenance": {"code_and_config_sha256": {"research/example.py": "hash"}}}
        for dataset in sorted(DATASETS):
            for repeat in (0, 1, 2):
                context = {"dataset": dataset, "repeat_id": repeat, "training_seed": 1000}
                previous = None
                for kind in ("fit", "prediction", "policy"):
                    spec = ({"dataset": dataset, "repeat_id": repeat, "system": "B-LR"} if kind == "fit"
                            else {"fitted_id": previous, "prediction_seed": 3000} if kind == "prediction"
                            else {"candidate_prediction_id": previous, "policy": "guard", "threshold": "off"})
                    node_id = canonical_hash({"kind": kind, "spec": spec})
                    self.manifest["nodes"].append({"node_id": node_id, "kind": kind, "spec": spec,
                        "context": context, "dependencies": [] if previous is None else [previous],
                        "scientific_id": canonical_hash({"node": node_id, "science": True}),
                        "experiments": ["G"], "memberships": [], "blocked_by": []})
                    previous = node_id
        self.manifest["manifest_id"] = canonical_hash(self.manifest)
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def make_summary(self, *, missing=(), change=None, failures=False, failure_class="numerical"):
        store = ArtifactStore(self.root / "runs")
        records = {}
        for node in self.manifest["nodes"]:
            if (node["context"]["dataset"], node["context"]["repeat_id"]) in missing:
                continue
            parents = {parent: records[parent] for parent in node["dependencies"]}
            identity = _attempt_identity(node, self.manifest, parents)
            path = store.start(identity)
            parent_id = next(iter(parents.values()))["run_id"] if parents else None
            if failures(node) if callable(failures) else failures:
                if node["kind"] == "fit":
                    error = PostprocessingFitError("invalid mixing probability", {"mix": 1.25})
                    error.diagnostics["failure_class"] = failure_class
                else:
                    parent_failure = json.loads((Path(next(iter(parents.values()))["path"]) / "failure.json").read_text())
                    if node["kind"] == "prediction":
                        error = DependencyFailure(parent_id, parent_failure)
                    else:
                        error = PolicySelectionError({"selected_run_id": parent_id, "selected_failure": parent_failure})
                        error.diagnostics["failure_class"] = "implementation_or_input"
                if change:
                    change(node, error.diagnostics)
                # Tracebacks deliberately differ between repeats, but scientific
                # diagnostics are unchanged and must compare equal.
                try:
                    if node["context"]["repeat_id"] == 1:
                        raise error
                except Exception as caught:
                    error = caught
                record = store.fail(path, error, elapsed_seconds=0)
            else:
                arrays = {}
                for part in ("validation", "test"):
                    arrays.update({f"{part}_sample_ids": np.array([f"{part}-1", f"{part}-2"]),
                                   f"{part}_y_true": np.array([0, 1]), f"{part}_groups": np.array([0, 1]),
                                   f"{part}_labels": np.array([0, 1]), f"{part}_scores": np.array([.2, .8]),
                                   f"{part}_extra_library_labels": np.array([0., 1.])})
                diagnostics = {"score_semantics": {part: "outcome_probability" for part in ("validation", "test")}}
                if node["kind"] == "policy":
                    diagnostics.update({"selected_run_id": parent_id, "predictions_copied_from": parent_id,
                                        "selected_role": "candidate", "source_run_ids": {"candidate": parent_id},
                                        "selection_rule": "Raw candidate", "warnings": [{"message": str(path)}]})
                if change:
                    change(node, {"arrays": arrays, "diagnostics": diagnostics})
                record = store.complete(path, resolved_params={"selection_rule": "Raw candidate"},
                    diagnostics=diagnostics, predictions=arrays, metrics={}, elapsed_seconds=0,
                    training={"fit_sample_ids": np.array(["train-1", "train-2"])})
            records[node["node_id"]] = record
        summary = {"schema_version": 1, "purpose": "pilot", "manifest_id": self.manifest["manifest_id"],
                   "gates_sha256": "gate-hash", "requested": list(records),
                   "runs": [{"node_id": key, **record} for key, record in records.items()]}
        summary_path = store.root / f"summary-{canonical_hash(summary)[:16]}.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        return summary_path

    def audit(self, summaries, **kwargs):
        # The production API always validates the full reviewed registry/current
        # environment. Synthetic fixtures isolate only that expensive boundary.
        with patch("scripts.verify_repeatability.verify_manifest") as verify:
            report = audit_repeatability(self.manifest_path, summaries, root=self.root, **kwargs)
            verify.assert_called_once_with(self.manifest, root=self.root)
            return report

    def test_normalized_dag_matches_and_audit_is_read_only(self):
        summary = self.make_summary()
        before = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()}
        report = self.audit([summary])
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["counts"]["groups"], 12)
        self.assertTrue(all(len(row["pairs"]) == 3 for row in report["comparisons"]))
        self.assertEqual(report["max_absolute_score_or_extra_deviation"], 0)
        self.assertEqual(report["fit_calls"], 0)
        after = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_score_tolerance_is_absolute_and_all_pairs_are_checked(self):
        def change(node, payload):
            payload["arrays"]["test_scores"] += {0: 0, 1: 0.75e-6, 2: -0.75e-6}[node["context"]["repeat_id"]]
        report = self.audit([self.make_summary(change=change)])
        self.assertEqual(report["status"], "failed")
        self.assertAlmostEqual(report["max_absolute_score_or_extra_deviation"], 1.5e-6)
        self.assertTrue(all(row["pairs"][0]["status"] == "passed" for row in report["comparisons"]))
        self.assertTrue(all(row["pairs"][2]["status"] == "failed" for row in report["comparisons"]))

    def test_score_deviation_below_tolerance_passes(self):
        def change(node, payload):
            if node["context"]["repeat_id"] == 2:
                payload["arrays"]["test_scores"] += 0.5e-6
        report = self.audit([self.make_summary(change=change)])
        self.assertEqual(report["status"], "passed")
        self.assertGreater(report["max_absolute_score_or_extra_deviation"], 0)

    def test_exact_labels_and_policy_metadata_do_not_use_score_tolerance(self):
        def change(node, payload):
            if node["context"]["dataset"] == "adult" and node["context"]["repeat_id"] == 2:
                payload["arrays"]["test_extra_library_labels"][0] += 1e-8
                if node["kind"] == "policy":
                    payload["diagnostics"]["selected_role"] = "fallback"
        report = self.audit([self.make_summary(change=change)])
        self.assertEqual(report["status"], "failed")
        differences = [d for row in report["comparisons"] for pair in row["pairs"] for d in pair["differences"]]
        self.assertIn("test_extra_library_labels:exact_equality", differences)
        self.assertIn("selection_metadata", differences)

    def test_sample_alignment_is_exact(self):
        def change(node, payload):
            if node["context"]["repeat_id"] == 1:
                payload["arrays"]["test_sample_ids"] = payload["arrays"]["test_sample_ids"][::-1]
        report = self.audit([self.make_summary(change=change)])
        self.assertEqual(report["status"], "failed")

    def test_missing_third_repeat_and_subset_cannot_pass(self):
        summary = self.make_summary(missing={("taiwan", 2)})
        report = self.audit([summary])
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(report["coverage"]["missing_node_ids"]), 3)
        subset = self.audit([summary], datasets=["adult"])
        self.assertEqual(subset["status"], "incomplete")
        self.assertEqual(subset["counts"]["group_status"], {"passed": 3})

    def test_complete_inputs_filtered_to_subset_are_still_incomplete(self):
        report = self.audit([self.make_summary()], datasets=["adult"])
        self.assertEqual(report["coverage"]["missing_node_ids"], [])
        self.assertEqual(report["status"], "incomplete")

    def test_numerical_failures_are_retained_and_normalized_through_dependencies(self):
        report = self.audit([self.make_summary(failures=True)])
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["counts"]["retained_failed_stages"], 36)
        self.assertIsNone(report["max_absolute_score_or_extra_deviation"])

    def test_failure_diagnostics_must_match_and_infrastructure_blocks(self):
        def change(node, diagnostics):
            if node["kind"] == "fit" and node["context"]["repeat_id"] == 2:
                diagnostics["mix"] = 1.5
        report = self.audit([self.make_summary(failures=True, change=change, failure_class="infrastructure")])
        self.assertEqual(report["status"], "failed")
        self.assertTrue(all(row["blockers"] for row in report["comparisons"]))
        self.assertTrue(any("failure_diagnostics" in pair["differences"] for row in report["comparisons"] for pair in row["pairs"]))

    def test_success_failure_disagreement_is_retained(self):
        summary = self.make_summary(failures=lambda node: node["context"]["repeat_id"] == 2)
        report = self.audit([summary])
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["counts"]["retained_failed_stages"], 12)
        self.assertTrue(all(any("raw_status" in pair["differences"] for pair in row["pairs"])
                            for row in report["comparisons"]))

    def test_nonfinite_scores_cannot_produce_passing_evidence(self):
        def change(node, payload):
            payload["arrays"]["test_scores"][0] = np.nan
        with self.assertRaisesRegex(ArtifactIntegrityError, "finite"):
            self.audit([self.make_summary(change=change)])

    def test_ambiguous_attempts_and_corrupt_artifacts_are_rejected(self):
        summary = self.make_summary()
        duplicate = json.loads(summary.read_text())
        duplicate["gates_sha256"] = "another-gate-hash"
        duplicate_path = summary.parent / f"summary-{canonical_hash(duplicate)[:16]}.json"
        duplicate_path.write_text(json.dumps(duplicate))
        with self.assertRaisesRegex(ArtifactIntegrityError, "Ambiguous duplicate"):
            self.audit([summary, duplicate_path])
        run = json.loads(summary.read_text())["runs"][0]
        (summary.parent / run["run_id"] / "logs.txt").write_text("modified")
        with self.assertRaisesRegex(ArtifactIntegrityError, "checksum"):
            self.audit([summary])

    def test_summary_binding_is_verified(self):
        summary = self.make_summary()
        data = json.loads(summary.read_text())
        data["manifest_id"] = "different"
        summary.write_text(json.dumps(data))
        with self.assertRaisesRegex(ArtifactIntegrityError, "bound"):
            self.audit([summary])

    def test_empty_evidence_is_incomplete(self):
        report = self.audit([])
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["coverage"]["provided_g_nodes"], 0)
        self.assertFalse((self.root / "runs").exists())

    def test_normalization_preserves_other_recipe_differences(self):
        original = normalized_nodes(self.manifest)
        node = self.manifest["nodes"][3]
        node["spec"]["training_seed"] = 1001
        changed = normalized_nodes(self.manifest)
        self.assertNotEqual(original[node["node_id"]], changed[node["node_id"]])


if __name__ == "__main__":
    unittest.main()
