"""Exercise the bounded timing driver and its retained evidence without training a model."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from scripts import run_onehot_pilot as pilot
from scripts.legacy_pilot_audit import HISTORICAL


class OneHotPilotDriverTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "attempt"
        self.archive = Path("fixture.zip")
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.inspect = stack.enter_context(mock.patch.object(pilot, "inputs", return_value={"threads": 6}))
        self.prepare = stack.enter_context(mock.patch.object(pilot, "prepare", return_value=("previous", "data", "spec", "manifest", "prepared")))
        self.monitor = stack.enter_context(mock.patch.object(pilot, "ResourceMonitor")).return_value.start.return_value
        self.monitor.result = None
        self.monitor.stop.return_value = {"status": "passed"}
        stack.enter_context(mock.patch("joblib.effective_n_jobs", return_value=6))
        self.fit = stack.enter_context(mock.patch("scripts.legacy_onehot.run_onehot"))
        self.audit = stack.enter_context(mock.patch("scripts.legacy_onehot_pipeline.verify_onehot_outputs"))
        stages = {name: {"status": "success", "elapsed_seconds": .001,
                         "predictor_fit_attempts": int(name in ("baseline", "reweighing", "adb"))} for name in HISTORICAL}
        stages["reweighing"]["weight_transform_seconds"] = .001
        stages["adb"]["adb_child_pid"] = 999
        self.metadata = {"stages": stages, "predictor_fit_attempts": 3,
                         "preparation": {"partition_rows": {"train": 8, "validation": 3, "test": 3}}}
        self.arrays = {"validation_y": np.array([0, 1, 1])}
        self.fit.return_value = self.metadata, self.arrays
        self.scientific = {"predictor_fit_attempts": 3, "status_counts": {"success": 7}, "raw_prediction_stages": 6}
        self.audit.return_value = ({"private_metric": 0.1234}, self.scientific)

    def test_writes_raw_evidence_before_audit_and_counts_all_retained_bytes(self):
        def inspect_persisted(meta, saved, *context):
            self.assertEqual(meta, self.metadata)
            self.assertEqual(context, ("previous", "data", "spec", "manifest"))
            self.assertIsInstance(saved, np.lib.npyio.NpzFile)
            np.testing.assert_array_equal(saved["validation_y"], self.arrays["validation_y"])
            self.assertTrue((self.output / "payload/stages.json").is_file())
            return {"private_metric": 0.1234}, self.scientific
        self.audit.side_effect = inspect_persisted
        report = pilot.run(self.output, self.archive)
        self.inspect.assert_called_once_with(self.archive, live=True)
        self.prepare.assert_called_once_with(self.archive, self.inspect.return_value)
        self.fit.assert_called_once_with("prepared", "RF")
        self.assertEqual(report, pilot.read(self.output / "measurement.json"))
        self.assertEqual(report["outcome"]["status"], "complete")
        self.assertEqual(report["payload_storage"], pilot.logical_storage(self.output / "payload"))
        self.assertEqual(report["retained_storage"], pilot.logical_storage(self.output))
        self.assertEqual(report["retained_storage"]["file_count"], 6)
        self.assertEqual(report["adb_child_resources"]["status"], "no_sample")
        self.assertNotIn("private_metric", json.dumps(report))
        self.assertEqual(pilot.read(self.output / "payload/metrics.json")["private_metric"], .1234)
        for file, digest in report["checksums"].items():
            self.assertEqual(pilot.sha(self.output / "payload" / file), digest)
        with self.assertRaisesRegex(ValueError, "already exists"):
            pilot.run(self.output, self.archive)
        self.assertEqual(self.inspect.call_count, 1)
        self.assertEqual(self.fit.call_count, 1)

    def test_returned_stage_failures_are_preserved_as_a_partial_attempt(self):
        for name in ("ceo_fnr", "ceo_fpr", "ceo_weighted", "historical_guard"):
            self.metadata["stages"][name].update(status="blocked", reason="ADB failed")
        self.metadata["stages"]["adb"].update(status="failed", error={"type": "ValueError", "message": "fixture failure"})
        self.scientific.update(status_counts={"success": 2, "failed": 1, "blocked": 4}, raw_prediction_stages=2)
        report = pilot.run(self.output, self.archive)
        self.assertEqual(report["outcome"]["status"], "partial")
        self.assertEqual(report["outcome"]["stage_status_counts"], self.scientific["status_counts"])
        self.assertEqual(pilot.read(self.output / "payload/stages.json"), self.metadata)
        self.fit.assert_called_once()

    def test_interrupted_postfit_audit_keeps_fits_and_forbids_implicit_retry(self):
        self.audit.side_effect = ValueError("scientific replay failed")
        with self.assertRaisesRegex(ValueError, "scientific replay failed"):
            pilot.run(self.output, self.archive)
        self.assertEqual(pilot.read(self.output / "payload/stages.json"), self.metadata)
        with np.load(self.output / "payload/predictions.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["validation_y"], self.arrays["validation_y"])
        self.assertFalse((self.output / "measurement.json").exists())
        self.assertEqual(pilot.read(self.output / "interruption.json")["phase"], "adapter and artifact audit")
        self.monitor.stop.assert_called_once()
        with self.assertRaisesRegex(ValueError, "already exists"):
            pilot.run(self.output, self.archive)
        self.fit.assert_called_once()

    def test_reference_check_failure_prevents_preparation_and_fit(self):
        self.inspect.side_effect = ValueError("binding mismatch")
        with self.assertRaisesRegex(ValueError, "binding mismatch"):
            pilot.run(self.output, self.archive)
        self.assertEqual(pilot.read(self.output / "interruption.json")["phase"], "reference checks")
        self.prepare.assert_not_called()
        self.fit.assert_not_called()

    def test_inspection_and_replay_cli_cannot_fit(self):
        self.inspect.return_value.update(node_id="node", dataset="adult", family="RF", rung="onehot", legacy_seed=42, seed_roles={})
        with mock.patch.object(sys, "argv", ["run_onehot_pilot", "--output", str(self.output)]), redirect_stdout(io.StringIO()) as log:
            pilot.main()
        self.assertEqual(json.loads(log.getvalue())["fits_executed"], 0)
        self.assertFalse(self.output.exists())
        self.inspect.reset_mock()
        placeholder = {k: 0 for k in ("report_id", "outcome", "adapter_elapsed_seconds", "measured_workload_seconds",
                                      "payload_storage", "retained_storage")}
        with (mock.patch("scripts.verify_onehot_pilot.verify", return_value=placeholder) as verify,
              mock.patch.object(sys, "argv", ["run_onehot_pilot", "--verify", "--archive", str(self.archive),
                                             "--output", str(self.output)]), redirect_stdout(io.StringIO())):
            pilot.main()
        verify.assert_called_once_with(self.output, self.archive)
        self.inspect.assert_not_called()
        self.fit.assert_not_called()
