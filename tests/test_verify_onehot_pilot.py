"""Exercise immutable timing replay and masked fallback/failure accounting without fitting any predictors."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import canonical_hash
from scripts import verify_onehot_pilot as verify
from scripts.run_onehot_pilot import _write_measurement
from scripts.run_measured_pilot import write_new


def measurements():
    snapshot = {"pid": 53, "creation_filetime_100ns": "100", "resident_bytes": 900, "cpu_seconds": .125,
                "native_lifetime_peak_resident_bytes": 950, "private_commit_bytes": 880,
                "native_lifetime_peak_private_commit_bytes": 970}
    stages = {n: {"status": "success", "predictor_fit_attempts": int(n in verify.PREDICTORS), "elapsed_seconds": .01}
              for n in verify.HISTORICAL}
    stages["reweighing"]["weight_transform_seconds"] = .005
    stages["adb"].update(adb_child_pid=53, adb_child_last_live_sample=snapshot)
    seed_roles = {"split_seed": 2000, "training_seed": 1000, "adb_training_seed": 1000, "prediction_seed": 3000}
    prep = {"partition_rows": {"train": 6, "validation": 2, "test": 2}, "partition_id": "P", "split_manifest_id": "S",
            "rng_seeds": seed_roles}
    meta = {"dataset": "adult", "family": "RF", "rung": "onehot", "legacy_seed": 42, "preparation": prep,
            "stages": stages, "predictor_fit_attempts": 3}
    scientific = {"status_counts": {"success": 7}, "predictor_fit_attempts": 3, "raw_prediction_stages": 6}
    parent = {**snapshot, "pid": 12, "creation_filetime_100ns": "99"}
    resources = {"schema_version": 1, "status": "passed", "errors": [], "sample_count": 10, "max_sample_gap_seconds": .2,
                 "elapsed_seconds": 2., "cpu_seconds": 1., "native_lifetime_peak_resident_bytes": 950,
                 "native_lifetime_peak_private_commit_bytes": 970, "sampled_interval_peak_resident_bytes": 900,
                 "baseline": parent, "final": {**parent, "cpu_seconds": parent["cpu_seconds"] + 1.}}
    binder = {**{k: meta[k] for k in ("dataset", "family", "rung", "legacy_seed")}, "seed_roles": seed_roles,
              "preparation_id": canonical_hash(prep), "partition_id": "P", "split_manifest_id": "S", "threads": 6}
    audit = verify.timing_audit(meta, scientific)
    record = {"schema_version": 1, "kind": "representative_onehot_legacy_timing", "protocol_frozen": False,
              "audit": audit, "outcome": verify.outcome(audit), "binding": binder, "resources": resources, "effective_rf_jobs": 6,
              "started_at": "2026-11-26T01:00:00+00:00", "finished_at": "2026-11-26T01:00:03+00:00",
              "adapter_elapsed_seconds": 1., "measured_workload_seconds": 3., "adb_child_resources": verify.adb_child_resources(meta)}
    return meta, scientific, record


class OneHotPilotReplayTests(unittest.TestCase):
    def test_partial_outcomes_retain_raw_failures_and_estimator_substitutions(self):
        meta, scientific, report = measurements()
        self.assertEqual(report["outcome"]["status"], "complete")
        meta["stages"]["baseline"]["majority_fallback"] = {"exception": "ValueError", "reason": "test"}
        audit = verify.timing_audit(meta, scientific)
        self.assertEqual(audit["majority_fallbacks"], ["baseline"])
        self.assertEqual(verify.outcome(audit)["status"], "partial")
        del meta["stages"]["baseline"]["majority_fallback"]
        meta["stages"]["adb"]["status"] = "failed"
        for name in ("ceo_fnr", "ceo_fpr", "ceo_weighted", "historical_guard"):
            meta["stages"][name]["status"] = "blocked"
        scientific.update(status_counts=dict(Counter(s["status"] for s in meta["stages"].values())), raw_prediction_stages=2)
        partial = verify.timing_audit(meta, scientific)
        self.assertEqual(verify.outcome(partial), {"status": "partial", "predictor_fit_attempts": 3,
                         "stage_status_counts": {"success": 2, "failed": 1, "blocked": 4}})
        scientific["raw_prediction_stages"] = 6
        with self.assertRaisesRegex(ValueError, "accounting differs"):
            verify.timing_audit(meta, scientific)

    def test_child_observation_retains_missing_samples_and_checks_pid_and_memory_bounds(self):
        meta, _, _ = measurements()
        adb = meta["stages"]["adb"]
        self.assertEqual(verify.adb_child_resources(meta)["status"], "sampled")
        adb["adb_child_last_live_sample"]["pid"] += 1
        with self.assertRaisesRegex(ValueError, "sample identity"):
            verify.adb_child_resources(meta)
        adb["adb_child_last_live_sample"]["pid"] -= 1
        adb["adb_child_last_live_sample"]["native_lifetime_peak_resident_bytes"] = 1
        with self.assertRaisesRegex(ValueError, "memory counters"):
            verify.adb_child_resources(meta)
        del adb["adb_child_last_live_sample"]
        adb["adb_child_sampling_error"] = "no live sample"
        observed = verify.adb_child_resources(meta)
        self.assertIsNone(observed["last_live_sample"])
        self.assertEqual(observed["status"], "no_sample")
        adb.update(status="blocked", predictor_fit_attempts=0)
        del adb["adb_child_pid"], adb["adb_child_sampling_error"]
        self.assertEqual(verify.adb_child_resources(meta)["status"], "no_pid_observed")

    def test_worker_and_stage_timers_are_nested_and_reported_child_identity_matches(self):
        meta, _, original = measurements()
        verify._check_measurement(original, original["audit"], meta)
        for field, value in (("adapter_elapsed_seconds", .07), ("adapter_elapsed_seconds", 2.5), ("effective_rf_jobs", 7)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                verify._check_measurement({**original, field: value}, original["audit"], meta)
        bad = deepcopy(original)
        bad["adb_child_resources"]["pid"] += 1
        with self.assertRaisesRegex(ValueError, "ADB child resource evidence"):
            verify._check_measurement(bad, original["audit"], meta)

    def test_saved_payload_is_replayed_without_a_fit_and_metrics_tampering_fails_even_when_rehashed(self):
        meta, scientific, report = measurements()
        scores = np.array([.2, .8])
        private_metrics = {"baseline": {"test": {"fixture_metric": float(scores.mean())}}}

        def science(saved_meta, arrays, *context):
            self.assertEqual(saved_meta, meta)
            np.testing.assert_array_equal(arrays["baseline_test_scores"], scores)
            return private_metrics, scientific

        for tampered in (False, True):
            with self.subTest(tampered=tampered), TemporaryDirectory() as temp:
                store = Path(temp)
                directory = store / "payload"
                directory.mkdir()
                (directory / "run.log").write_text("fixture", encoding="utf-8")
                np.savez_compressed(directory / "predictions.npz", baseline_test_scores=scores)
                write_new(directory / "stages.json", meta)
                write_new(directory / "metrics.json", {} if tampered else private_metrics)
                write_new(store / "request.json", report["binding"])
                checks = {p.name: verify.sha(p) for p in directory.iterdir()}
                measurement = _write_measurement(store, {**report, "checksums": checks, "payload_storage": verify.logical_storage(directory)})
                prepared = SimpleNamespace(metadata=meta["preparation"])
                with (patch("scripts.legacy_onehot_pilot_inputs.inputs", return_value=report["binding"]),
                      patch("scripts.legacy_onehot_pilot_inputs.prepare", return_value=(None, None, None, None, prepared)),
                      patch.object(verify, "verify_onehot_outputs", side_effect=science) as replay,
                      patch("scripts.legacy_onehot.run_onehot", side_effect=AssertionError("verification cannot fit")) as fit):
                    if tampered:
                        with self.assertRaisesRegex(ValueError, "Private metrics"):
                            verify.verify(store, Path("fixture"))
                    else:
                        self.assertEqual(verify.verify(store, Path("fixture")), measurement)
                        wrong_bytes = {**measurement, "retained_storage": {"logical_bytes": 0, "file_count": 6}}
                        with self.assertRaisesRegex(ValueError, "Total retained bytes"):
                            verify._check_files(store, wrong_bytes)
                        (directory / "run.log").write_text("changed", encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "checksums differ"):
                            verify._check_files(store, measurement)
                    fit.assert_not_called()
                    replay.assert_called_once()


if __name__ == "__main__":
    unittest.main()
