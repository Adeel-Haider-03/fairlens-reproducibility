"""Exercise the single-attempt TabNet timing driver without fitting a model."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from scripts import run_tabnet_pilot as pilot
from scripts.legacy_pilot_audit import HISTORICAL


class TabNetPilotDriverTests(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.output = Path(stack.enter_context(TemporaryDirectory())) / "attempt"
        self.archive = Path("fixture.zip")
        self.runtime = {"intraop_threads": 6, "interop_threads": 2, "cuda_available": False}
        stack.enter_context(mock.patch.object(pilot, "torch_runtime", return_value=self.runtime))
        self.binding = {"family": "TabNet", "dataset": "adult", "rung": "onehot", "node_id": "planned",
                        "legacy_seed": 42, "seed_roles": {}, "threads": 6}
        self.inspect = stack.enter_context(mock.patch.object(pilot, "inputs", return_value=self.binding))
        self.prepare = stack.enter_context(mock.patch.object(pilot, "prepare", return_value=("joint", "data", "spec", "manifest", "prepared")))
        self.monitor = stack.enter_context(mock.patch.object(pilot, "ResourceMonitor")).return_value.start.return_value
        self.monitor.result = None
        self.monitor.stop.return_value = {"status": "passed"}
        self.observer = stack.enter_context(mock.patch("scripts.pilot_tree_memory.ProcessTreeMonitor")).return_value
        self.tree = self.observer.__enter__.return_value
        self.tree.summary.return_value = {"worker_pid": 123, "adb_child_pid": 567}
        self.fit = stack.enter_context(mock.patch("scripts.legacy_onehot.run_onehot"))
        self.science = stack.enter_context(mock.patch("scripts.legacy_onehot_pipeline.verify_onehot_outputs"))
        self.truth = {"baseline": "TabNet", "reweighing": "RW-TabNet"}
        stages = {n: {"predictor_fit_attempts": int(n in ("baseline", "reweighing", "adb")), "status": "success",
                      "elapsed_seconds": .001} for n in HISTORICAL}
        stages["adb"]["adb_child_pid"] = 567
        stages["reweighing"].update(identity={"weight_sha256": "digest"}, weight_transform_seconds=.001)
        lineage = {n: {"requested_family": "TabNet", "training_seed": 1000, "status": "success",
                       "predictor_fit_attempts": 1, "realized_method": method} for n, method in self.truth.items()}
        lineage["reweighing"]["requested_training_weights"] = {"sha256": "digest", "role": "weighted_sampling"}
        self.meta = {"family": "TabNet", "seed_roles": {"training_seed": 1000}, "truthful_outputs": lineage,
                     "stages": stages, "predictor_fit_attempts": 3, "preparation": {"partition_rows": {"train": 5, "validation": 2, "test": 2}}}
        self.fit.return_value = self.meta, {"validation_y": np.array([1, 0])}
        self.science.return_value = {"private_metric": .125}, {"predictor_fit_attempts": 3, "status_counts": {"success": 7},
                                                               "raw_prediction_stages": 6}

    def test_observes_one_tabnet_fit_call_and_replays_immutable_raw_outputs(self):
        def audit(meta, saved, *context):
            self.assertEqual(context, ("joint", "data", "spec", "manifest"))
            self.assertEqual(meta, self.meta)
            np.testing.assert_array_equal(saved["validation_y"], [1, 0])
            self.observer.__exit__.assert_called_once()
            self.tree.summary.assert_called_once_with(567)
            self.assertEqual(pilot.read(self.output / "payload/stages.json"), self.meta)
            return self.science.return_value
        self.science.side_effect = audit
        report = pilot.run(self.output, self.archive)
        self.inspect.assert_called_once_with(self.archive, live=True)
        self.fit.assert_called_once_with("prepared", "TabNet")
        self.assertEqual(report["audit"]["family_methods"], self.truth)
        self.assertEqual(report["audit"]["reweighing_weight_role"], "weighted_sampling")
        self.assertEqual(report["torch_runtime"], self.runtime)
        self.assertEqual(report["adapter_tree_memory"], self.tree.summary.return_value)
        self.assertEqual(report["retained_storage"], pilot.logical_storage(self.output))
        self.assertEqual(report["payload_storage"], pilot.logical_storage(self.output / "payload"))
        self.assertEqual(report["retained_storage"]["file_count"], 6)
        self.assertNotIn("private_metric", json.dumps(report))
        self.assertEqual(pilot.read(self.output / "measurement.json"), report)
        with self.assertRaisesRegex(ValueError, "already exists"):
            pilot.run(self.output, self.archive)
        self.assertEqual(self.fit.call_count, 1)

    def test_observer_shutdown_failure_keeps_raw_predictions_and_cannot_retry(self):
        self.observer.__exit__.side_effect = RuntimeError("observer shutdown")
        with self.assertRaisesRegex(RuntimeError, "observer shutdown"):
            pilot.run(self.output, self.archive)
        self.assertEqual(pilot.read(self.output / "payload/stages.json"), self.meta)
        with np.load(self.output / "payload/predictions.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["validation_y"], [1, 0])
        self.assertEqual(pilot.read(self.output / "interruption.json")["phase"], "adapter and artifact audit")
        self.assertFalse((self.output / "measurement.json").exists())
        self.science.assert_not_called()
        with self.assertRaisesRegex(ValueError, "already exists"):
            pilot.run(self.output, self.archive)
        self.fit.assert_called_once()

    def test_runtime_failure_prevents_any_model_call(self):
        with (mock.patch.object(pilot, "torch_runtime", side_effect=ValueError("incorrect thread limit")),
              self.assertRaisesRegex(ValueError, "incorrect thread limit")):
            pilot.run(self.output, self.archive)
        self.prepare.assert_not_called()
        self.fit.assert_not_called()
        self.assertEqual(pilot.read(self.output / "request.json"), self.binding)
        self.monitor.stop.assert_called_once()

    def test_inspect_and_fresh_verify_cli_do_not_fit(self):
        with mock.patch.object(sys, "argv", ["run_tabnet_pilot"]), redirect_stdout(io.StringIO()) as message:
            pilot.main()
        self.assertEqual(json.loads(message.getvalue())["fits_executed"], 0)
        self.inspect.assert_called_once()
        self.inspect.reset_mock()
        placeholder = dict.fromkeys(("report_id", "outcome", "adapter_elapsed_seconds", "measured_workload_seconds",
                                     "payload_storage", "retained_storage"))
        with (mock.patch("scripts.verify_tabnet_pilot.verify", return_value=placeholder) as verify,
              mock.patch.object(sys, "argv", ["run_tabnet_pilot", "--verify", "--output", str(self.output),
                                             "--archive", str(self.archive)]), redirect_stdout(io.StringIO())):
            pilot.main()
        verify.assert_called_once_with(self.output, self.archive)
        self.inspect.assert_not_called()
        self.fit.assert_not_called()
