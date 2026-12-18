import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.apply_policies import (
    ClippedSavedParent, PolicySelectionError, SavedRun, load_sources, run, selection_payload,
)
from research.artifacts import ArtifactIntegrityError, ArtifactStore
from research.policies import choose_guard


def fixture_arrays():
    arrays = {}
    for part in ("validation", "test"):
        y = np.tile([1, 1, 0, 0], 50)
        groups = np.repeat([0, 1], 100)
        scores = np.r_[np.tile([.9, .8, .2, .1], 25), np.tile([.6, .55, .45, .4], 25)]
        arrays.update({f"{part}_sample_ids": np.array([f"{part}-{i}" for i in range(200)]),
                       f"{part}_y_true": y, f"{part}_groups": groups,
                       f"{part}_labels": (scores >= .5).astype(int), f"{part}_scores": scores})
    return arrays


def source_fixture(folder, *, mismatch=None):
    store = ArtifactStore(Path(folder) / "source")
    common = {"schema_version": 1, "dataset_id": "fixture", "dataset_fingerprint": "fingerprint",
              "raw_sha256": "raw", "dataset_spec_sha256": "spec", "source_sha256": "source",
              "split_manifest_id": "split", "provenance": {"historical_code": "saved-only"},
              "experiment": {"purpose": "correctness_smoke", "prediction_seed": 3000,
                             "split_seed": 2000, "training_seed": 1000}}
    records = []
    for name in ("ADB", "RW-RF", "RW-LR", "CEO(ADB)"):
        stage = ({"id": name, "method": "CEO", "fit_partition": "validation"} if name == "CEO(ADB)" else
                 {"id": name, "family": {"ADB": "ADB", "RW-RF": "RF", "RW-LR": "LR"}[name],
                  "method": "neural" if name == "ADB" else "reweighing"})
        if mismatch == "method" and name == "RW-RF":
            stage["method"] = "baseline"
        config = {**common, "stage": stage, "parent_ids": [records[0]["run_id"]] if name == "CEO(ADB)" else []}
        if mismatch == "context" and name == "RW-LR":
            config["split_manifest_id"] = "different-split"
        if mismatch == "parent" and name == "CEO(ADB)":
            config["parent_ids"] = [records[1]["run_id"]]
        path = store.start(config)
        if name == "CEO(ADB)":
            record = store.fail(path, ValueError("raw numerical failure"), 0)
        else:
            arrays = fixture_arrays()
            if mismatch == "validation" and name == "RW-LR":
                arrays["validation_y_true"][0] = 0
            record = store.complete(path, resolved_params={}, diagnostics={
                "score_semantics": {p: "outcome_probability" for p in ("validation", "test")}},
                predictions=arrays, metrics={}, elapsed_seconds=0)
        records.append({"dataset": "fixture", "method": name, **record})
    summary = store.root / "summary-fixture.json"
    summary.write_text(json.dumps({"purpose": "correctness_smoke", "runs": records}), encoding="utf-8")
    return summary


def file_snapshot(folder):
    return {str(path.relative_to(folder)): (path.stat().st_mtime_ns, path.read_bytes())
            for path in Path(folder).rglob("*") if path.is_file()}


class OfflinePolicyTests(unittest.TestCase):
    def test_source_identity_uses_saved_provenance_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = source_fixture(folder)
            sources = load_sources(summary)
            source = sources["fixture", "ADB"]
            self.assertEqual(source.config["provenance"], {"historical_code": "saved-only"})
            (source.path / "logs.txt").write_text("changed", encoding="utf-8")
            with self.assertRaises(ArtifactIntegrityError):
                load_sources(summary)

    def test_source_context_parent_and_validation_must_match(self):
        for mismatch in ("context", "parent", "validation", "method"):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as folder:
                summary = source_fixture(folder, mismatch=mismatch)
                with self.assertRaises(ValueError):
                    load_sources(summary)

    def test_source_summary_cannot_relabel_or_duplicate_a_run(self):
        for mismatch in ("relabel", "duplicate"):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as folder:
                summary = source_fixture(folder)
                content = json.loads(summary.read_text())
                if mismatch == "relabel":
                    content["runs"][0]["method"] = "RW-RF"
                else:
                    content["runs"].append(content["runs"][0])
                summary.write_text(json.dumps(content))
                with self.assertRaises(ValueError):
                    load_sources(summary)

    def test_selection_reads_test_only_after_decision_and_copies_exact_output(self):
        with tempfile.TemporaryDirectory() as folder:
            sources = load_sources(source_fixture(folder))
            selected = sources["fixture", "RW-RF"]
            events = []
            original = selected.arrays

            def read(partition=None):
                events.append(partition)
                return original(partition)

            def decide(results):
                self.assertEqual(events, ["validation"])
                events.append("decision")
                return choose_guard(results["candidate"], None, "off")

            with patch.object(selected, "arrays", side_effect=read):
                payload = selection_payload({"candidate": selected}, decide)
            self.assertEqual(events, ["validation", "decision", None, "test"])
            for key, array in original().items():
                np.testing.assert_array_equal(payload["predictions"][key], array)

    def test_test_labels_cannot_change_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            sources = load_sources(source_fixture(folder))
            candidate, fallback = sources["fixture", "ADB"], sources["fixture", "RW-RF"]
            select = lambda values: choose_guard(values["candidate"], values["fallback"], 50)
            before = selection_payload({"candidate": candidate, "fallback": fallback}, select)
            original = SavedRun.arrays

            def changed(source, partition=None):
                arrays = original(source, partition)
                if "test_y_true" in arrays:
                    arrays["test_y_true"] = 1 - arrays["test_y_true"]
                return arrays

            with patch.object(SavedRun, "arrays", changed):
                after = selection_payload({"candidate": candidate, "fallback": fallback}, select)
            self.assertEqual(before["diagnostics"]["selected_run_id"], after["diagnostics"]["selected_run_id"])
            self.assertEqual(before["diagnostics"]["gates"], after["diagnostics"]["gates"])
            self.assertNotEqual(before["metrics"]["test"], after["metrics"]["test"])

    def test_raw_failure_remains_failed_without_loading_test(self):
        with tempfile.TemporaryDirectory() as folder:
            source = load_sources(source_fixture(folder))["fixture", "CEO(ADB)"]
            with patch.object(source, "arrays", side_effect=AssertionError("No output from failed source")):
                with self.assertRaises(PolicySelectionError) as caught:
                    selection_payload({"candidate": source}, lambda values: choose_guard(values["candidate"], None, "off"))
            self.assertEqual(caught.exception.diagnostics["selected_run_id"], source.run_id)

    def test_overlapping_validation_test_ids_are_rejected_after_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            source = load_sources(source_fixture(folder))["fixture", "ADB"]
            original = source.arrays

            def overlapping(partition=None):
                arrays = original(partition)
                if partition is None:
                    arrays["test_sample_ids"] = arrays["validation_sample_ids"].copy()
                return arrays

            with patch.object(source, "arrays", side_effect=overlapping), self.assertRaisesRegex(ValueError, "overlap"):
                selection_payload({"candidate": source}, lambda values: choose_guard(values["candidate"], None, "off"))

    def test_legacy_parent_clips_explicitly_and_loads_validation_lazily(self):
        with tempfile.TemporaryDirectory() as folder:
            source = load_sources(source_fixture(folder))["fixture", "ADB"]
            original = source.arrays
            events = []

            def read(partition=None):
                events.append(partition)
                arrays = original(partition)
                arrays[f"{partition}_scores"][0:2] = [0, 1]
                return arrays

            with patch.object(source, "arrays", side_effect=read):
                parent = ClippedSavedParent(source)
                output = parent.predict(np.array([[0], [1]]), [0, 0])
                self.assertEqual(events, ["validation"])
                np.testing.assert_array_equal(output.scores, [.001, .999])
                np.testing.assert_array_equal(output.labels, [0, 1])
                with self.assertRaises(ValueError):
                    parent.predict(np.array([[0], [200]]), [0, 0])
                with self.assertRaises(ValueError):
                    parent.predict(np.array([[.5]]), [0])

    def test_offline_execution_and_resume_never_change_sources_or_refit_parents(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = source_fixture(folder)
            output = Path(folder) / "derived"
            before = file_snapshot(summary.parent)
            with patch("research.artifacts.capture_provenance", return_value={"test": "offline"}), \
                    patch("research.run.run", side_effect=AssertionError("Base runner must not execute")), \
                    contextlib.redirect_stdout(io.StringIO()):
                result = run(summary, output)
                first = file_snapshot(output)
                with patch("research.methods.postprocessing.fit_postprocessor", side_effect=AssertionError("Resume must not refit")):
                    resumed = run(summary, output, resume=True)
            self.assertEqual(len(result["runs"]), 13)
            self.assertEqual((result["success_count"], result["failure_count"]), (12, 1))
            self.assertEqual(result["base_model_fits"], 0)
            self.assertEqual(result, resumed)
            self.assertEqual(before, file_snapshot(summary.parent))
            self.assertEqual(first, file_snapshot(output))
            for record in result["runs"]:
                derived = SavedRun(record["path"])
                if derived.status == "success" and record["method"].startswith("Guard"):
                    self.assertEqual(derived.diagnostics["selected_role"], "fallback")


if __name__ == "__main__":
    unittest.main()
