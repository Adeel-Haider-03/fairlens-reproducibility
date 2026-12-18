"""Test the one-stage recovery executor in temporary stores with synthetic data only."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.artifacts import ArtifactIntegrityError, canonical_hash
from scripts import legacy_compatibility as legacy
from scripts import legacy_separated_rng as rng
from scripts import retry_legacy_adb as driver
from scripts.pilot_tree_memory import SCOPE
from scripts.run_measured_pilot import read, sha
from tests.test_legacy_adb_recovery import _candidate, _interrupted, _predict


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "recovery"
        task, prepared, original, arrays = _interrupted()
        evidence = read(driver.EVIDENCE)
        self.config = {
            "task": task, "comparator": None,
            "session": {"provenance_id": "synthetic", "runner_sha256": driver.run_legacy._sources()},
            "retry": {"previous_run_id": "f" * 64, "reuse": evidence["reuse"], "retry": evidence["retry"],
                      "failed_stage_run_id": original["stages"]["adb"]["run_id"],
                      "executor_sha256": driver._sources()}}
        self.request = (self.config, prepared, original, arrays)
        self.enterContext(patch.object(rng, "_checked_worker", return_value=prepared))
        self.enterContext(patch("scripts.legacy_results.audit_inputs"))
        self.adb = self.enterContext(patch.object(legacy, "_adversary", side_effect=_predict))
        self.family = self.enterContext(patch.object(rng, "_family_predictions"))
        self.ceo = self.enterContext(patch.object(legacy, "_ceo", side_effect=_candidate))
        monitor = self.enterContext(patch.object(driver, "ProcessTreeMonitor"))
        monitor.return_value.__enter__.return_value.summary.return_value = {
            "scope": SCOPE, "worker_pid": 123, "adb_child_pid": None, "polls": 2,
            "failed_polls": 2, "unreadable_branches": 0, "interval_seconds": .5, "max_poll_gap_seconds": .1,
            "worker_tree_peak": None, "adb_tree_peak": None}

    def test_only_one_new_predictor_and_two_retained_sources_even_on_repeat(self):
        result = driver.recover(*self.request, execute=True, root=self.root)
        self.assertTrue(result["recovery_complete"])
        self.assertEqual(result["additional_predictor_attempts"], 1)
        self.assertEqual(result["new_predictor_attempts"], 1)
        self.assertEqual(result["recovery_attempt_id"], canonical_hash(self.config))
        self.assertEqual(result["stage_attempt_ids"]["reweighing"], "f" * 64)
        self.assertEqual(result["stage_attempt_ids"]["baseline"], "f" * 64)
        for name in self.config["retry"]["retry"]:
            self.assertEqual(result["stage_attempt_ids"][name], result["recovery_attempt_id"])
        hashes = {p: sha(p) for p in self.root.glob("*/*")}
        for execute in (False, True):
            again = driver.recover(*self.request, execute=execute, root=self.root)
            self.assertEqual(again, {**result, "new_predictor_attempts": 0})
            self.assertEqual({p: sha(p) for p in self.root.glob("*/*")}, hashes)
        self.adb.assert_called_once()
        self.family.assert_not_called()
        self.assertEqual(self.ceo.call_count, 3)

    def test_verification_before_execution_never_writes_or_fits(self):
        with self.assertRaisesRegex(ValueError, "No recovery"):
            driver.recover(*self.request, root=self.root)
        self.assertFalse(self.root.exists())
        self.adb.assert_not_called()

    def test_different_or_damaged_receipt_does_not_trigger_a_fit(self):
        driver.recover(*self.request, execute=True, root=self.root)
        self.config["retry"]["changed"] = True
        with self.assertRaisesRegex(ValueError, "Another recovery"):
            driver.recover(*self.request, execute=True, root=self.root)
        self.config["retry"].pop("changed")
        file, = self.root.glob("*/lineage.json")
        file.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ArtifactIntegrityError, "checksum"):
            driver.recover(*self.request, execute=True, root=self.root)
        self.adb.assert_called_once()

    def test_pinned_report_and_evidence_required_before_any_fit(self):
        self.assertEqual(sha(driver.EVIDENCE), driver.EVIDENCE_SHA256)
        with patch.object(driver, "EVIDENCE_SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "evidence"):
            driver._request({}, [])
        self.adb.assert_not_called()

    def test_failed_retry_is_preserved_and_cannot_be_relaunched(self):
        def fail(*args):
            args[-1]["predictor_fit_attempts"] += 1
            raise RuntimeError("new failure")
        self.adb.side_effect = fail
        for _ in range(2):
            result = driver.recover(*self.request, execute=True, root=self.root)
            self.assertFalse(result["recovery_complete"])
            self.assertEqual(result["recovered_stage_statuses"]["adb"], "failed")
            self.assertEqual(list(result["recovered_stage_statuses"].values()).count("blocked"), 4)
        self.adb.assert_called_once()
        self.ceo.assert_not_called()

    def test_default_preview_and_verification_are_read_only(self):
        with (patch.object(driver.run_legacy, "admit", return_value=({}, [])),
              patch.object(driver, "_request", return_value=self.request),
              patch.object(driver, "RECOVERY", self.root),
              redirect_stdout(StringIO()) as log, redirect_stderr(StringIO())):
            self.assertEqual(driver.main([]), 0)
            self.assertEqual(json.loads(log.getvalue().split("\n", 1)[1])["new_predictor_attempts"], 0)
            with patch.object(driver, "recover", return_value={"recovery_complete": True}) as recover:
                self.assertEqual(driver.main(["--verify"]), 0)
                self.assertFalse(recover.call_args.kwargs["execute"])
            self.adb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
