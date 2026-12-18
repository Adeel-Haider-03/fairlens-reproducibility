"""Fit-free regression checks for the bounded TabNet measurement and its masked replay."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import verify_tabnet_pilot as verifier
from scripts.pilot_tree_memory import SCOPE
from scripts.resource_monitor import logical_storage
from scripts.run_measured_pilot import sha, write_new
from scripts.run_onehot_pilot import _write_measurement
from tests.test_verify_onehot_pilot import measurements


def tabnet_fixture():
    meta, scientific, report = measurements()
    meta["family"] = "TabNet"
    meta["seed_roles"] = {"training_seed": 1000}
    meta["truthful_outputs"] = {}
    for name, method in (("baseline", "TabNet"), ("reweighing", "RW-TabNet")):
        meta["truthful_outputs"][name] = {"requested_family": "TabNet", "training_seed": 1000, "status": "success",
                                          "predictor_fit_attempts": 1, "realized_method": method}
    meta["stages"]["reweighing"]["identity"] = {"weight_sha256": "a" * 64}
    meta["truthful_outputs"]["reweighing"]["requested_training_weights"] = {"sha256": "a" * 64, "role": "weighted_sampling"}
    del report["effective_rf_jobs"]
    report["binding"]["family"] = "TabNet"
    worker = {"pid": 12, "parent_pid": None, "creation_filetime_100ns": "99", "resident_bytes": 800}
    child = {"pid": 53, "parent_pid": 12, "creation_filetime_100ns": "100", "resident_bytes": 400}
    tree = {"scope": SCOPE, "worker_pid": 12, "adb_child_pid": 53, "polls": 2, "failed_polls": 0, "unreadable_branches": 0,
            "interval_seconds": .5, "max_poll_gap_seconds": .51,
            "worker_tree_peak": {"poll": 1, "resident_bytes": 1200, "processes": [worker, child]},
            "adb_tree_peak": {"poll": 1, "resident_bytes": 400, "processes": [child]}}
    report.update(kind="representative_tabnet_onehot_legacy_timing", adapter_tree_memory=tree,
                  torch_runtime={"intraop_threads": 6, "interop_threads": 12, "cuda_available": False},
                  audit=verifier.timing_audit(meta, scientific))
    return meta, scientific, report


class TabNetPilotVerificationTests(unittest.TestCase):
    def test_baseline_and_sampler_roles_are_realized_by_the_requested_family(self):
        meta, scientific, report = tabnet_fixture()
        audit = report["audit"]
        self.assertEqual(audit["family_methods"], {"baseline": "TabNet", "reweighing": "RW-TabNet"})
        self.assertEqual(audit["reweighing_weight_role"], "weighted_sampling")
        for field, value in (("role", "sample_weight"), ("sha256", "b"*64)):
            wrong = deepcopy(meta)
            wrong["truthful_outputs"]["reweighing"]["requested_training_weights"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "sampler weights"):
                verifier.timing_audit(wrong, scientific)
        meta["truthful_outputs"]["baseline"]["realized_method"] = "RF"
        with self.assertRaisesRegex(ValueError, "realized baseline method"):
            verifier.timing_audit(meta, scientific)

    def test_failed_fit_and_single_class_fallback_do_not_count_as_realized_tabnet(self):
        meta, scientific, _ = tabnet_fixture()
        meta["stages"]["reweighing"]["majority_fallback"] = {"reason": "single training class"}
        meta["stages"]["reweighing"]["predictor_fit_attempts"] = 0
        meta["truthful_outputs"]["reweighing"].update(predictor_fit_attempts=0, realized_method="training_majority")
        scientific["predictor_fit_attempts"] = meta["predictor_fit_attempts"] = 2
        audit = verifier.timing_audit(meta, scientific)
        self.assertEqual(audit["family_methods"]["reweighing"], "training_majority")
        self.assertEqual(verifier.measured.outcome(audit)["status"], "partial")
        meta["stages"]["reweighing"]["majority_fallback"]["reason"] = "optimizer failed"
        with self.assertRaisesRegex(ValueError, "single-class majority"):
            verifier.timing_audit(meta, scientific)
        del meta["stages"]["reweighing"]["majority_fallback"]
        meta["stages"]["reweighing"]["status"] = "failed"
        meta["truthful_outputs"]["reweighing"].update(status="failed", realized_method=None)
        scientific.update(raw_prediction_stages=5, status_counts={"success": 6, "failed": 1})
        self.assertIsNone(verifier.timing_audit(meta, scientific)["family_methods"]["reweighing"])

    def test_checks_cpu_reference_and_relates_tree_summary_to_actual_pids(self):
        meta, _, report = tabnet_fixture()
        with patch("scripts.pilot_tree_memory.validate_tree_summary") as tree:
            verifier._check_measurement(report, report["audit"], meta)
            tree.assert_called_once_with(report["adapter_tree_memory"], report["resources"]["baseline"]["pid"],
                                         meta["stages"]["adb"]["adb_child_pid"])
            for field, value in (("intraop_threads", 8), ("interop_threads", 0), ("cuda_available", True)):
                wrong = {**report, "torch_runtime": {**report["torch_runtime"], field: value}}
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "CPU reference"):
                    verifier._check_measurement(wrong, report["audit"], meta)
            with self.assertRaisesRegex(ValueError, "timers"):
                verifier._check_measurement({**report, "adapter_elapsed_seconds": .02}, report["audit"], meta)
        for name in ("worker_tree_peak", "adb_tree_peak"):
            bad = deepcopy(report)
            bad["adapter_tree_memory"][name]["processes"][0]["creation_filetime_100ns"] = "98" if name == "worker_tree_peak" else "101"
            with self.subTest(peak=name), self.assertRaisesRegex(ValueError, "creation identity"):
                verifier._check_measurement(bad, report["audit"], meta)

    def test_saved_arrays_and_metrics_replayed_without_a_fit_or_scientific_outcome_in_summary(self):
        meta, scientific, report = tabnet_fixture()
        private = {"reweighing": {"validation": {"metric": 0.7}}}
        scores = np.array([.3, .6])
        def science(raw_meta, arrays, *context):
            self.assertEqual(raw_meta, meta)
            np.testing.assert_array_equal(arrays["test_scores"], scores)
            return private, scientific

        for corrupted in (False, True):
            with self.subTest(corrupted=corrupted), TemporaryDirectory() as temp:
                out = Path(temp)
                payload = out / "payload"
                payload.mkdir()
                (payload / "run.log").write_text("fixture", encoding="utf-8")
                np.savez_compressed(payload / "predictions.npz", test_scores=scores)
                write_new(payload / "stages.json", meta)
                write_new(payload / "metrics.json", {} if corrupted else private)
                write_new(out / "request.json", report["binding"])
                stored = _write_measurement(out, {**report, "checksums": {p.name: sha(p) for p in payload.iterdir()},
                                                  "payload_storage": logical_storage(payload)})
                with (patch("scripts.legacy_tabnet_pilot_inputs.inputs", return_value=report["binding"]),
                      patch("scripts.legacy_tabnet_pilot_inputs.prepare",
                            return_value=(None, None, None, None, SimpleNamespace(metadata=meta["preparation"]))),
                      patch.object(verifier, "verify_onehot_outputs", side_effect=science) as replay,
                      patch("scripts.legacy_onehot.run_onehot", side_effect=AssertionError("verification cannot fit")) as fit):
                    if corrupted:
                        with self.assertRaisesRegex(ValueError, "Private metrics"):
                            verifier.verify(out, Path("unused"))
                    else:
                        result = verifier.verify(out, Path("unused"))
                        self.assertEqual(result, stored)
                        self.assertNotIn("truthful_outputs", result["audit"])
                        self.assertNotIn("metrics", result["audit"])
                    replay.assert_called_once()
                    fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
