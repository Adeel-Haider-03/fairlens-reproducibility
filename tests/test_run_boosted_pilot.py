"""Test both independently selected booster timing attempts without training an estimator."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from scripts import run_boosted_pilot as pilot
from scripts.legacy_pilot_audit import HISTORICAL


def fixture(family):
    library = family.lower()
    native = {"xgboost_global_nthread": 0} if family == "XGBoost" else {"lightgbm_resolved_num_threads": 6}
    settings = {"omp_num_threads": 6, "loky_max_cpu_count": 6, "estimator_n_jobs": None, **native}
    binding = {"node_id": family, "dataset": "adult", "rung": "onehot", "legacy_seed": 42, "seed_roles": {},
               "family": family, "threads": 6, "family_recipe": {"libraries": {library: "fixture"}}, "thread_settings": settings}
    runtime = {"family": family, "library_version": "fixture", "cuda_visible_devices": "-1", "thread_settings": settings,
               "native_pools": [{"user_api": "openmp", "internal_api": "openmp", "prefix": "vcomp", "num_threads": 6}]}
    statuses = {k: {"elapsed_seconds": .001, "predictor_fit_attempts": int(k in ("baseline", "reweighing", "adb")),
                    "status": "success"} for k in HISTORICAL}
    statuses["reweighing"].update(identity={"weight_sha256": "digest"}, weight_transform_seconds=.001)
    statuses["adb"]["adb_child_pid"] = 321
    methods = {"baseline": family, "reweighing": f"RW-{family}"}
    rows = {k: {"requested_family": family, "training_seed": 1000, "status": "success", "majority_fallback": None,
                "predictor_fit_attempts": 1, "realized_method": method} for k, method in methods.items()}
    rows["reweighing"]["requested_training_weights"] = {"sha256": "digest", "role": "sample_weight"}
    meta = {"family": family, "seed_roles": {"training_seed": 1000}, "truthful_outputs": rows,
            "stages": statuses, "predictor_fit_attempts": 3, "preparation": {"partition_rows": {"train": 5, "validation": 2, "test": 2}}}
    return binding, runtime, meta


class BoostedPilotDriverTests(TestCase):
    def test_each_family_gets_one_fit_call_own_artifacts_and_masked_measurement(self):
        with TemporaryDirectory() as directory:
            for family in pilot.FAMILIES:
                with self.subTest(family=family), ExitStack() as stack:
                    binding, runtime, meta = fixture(family)
                    output = Path(directory) / pilot.default_output(family).name
                    archive = Path("fixture.zip")
                    inspect = stack.enter_context(mock.patch.object(pilot, "inputs", return_value=binding))
                    stack.enter_context(mock.patch.object(pilot, "boosted_runtime", return_value=runtime))
                    prepare = stack.enter_context(mock.patch.object(pilot, "prepare", return_value=(1, 2, 3, 4, "prepared")))
                    monitor = stack.enter_context(mock.patch.object(pilot, "ResourceMonitor")).return_value.start.return_value
                    monitor.stop.return_value = {"status": "passed"}
                    tree = stack.enter_context(mock.patch("scripts.pilot_tree_memory.ProcessTreeMonitor")).return_value.__enter__.return_value
                    tree.summary.return_value = {"adb_child_pid": 321}
                    fit = stack.enter_context(mock.patch("scripts.legacy_onehot.run_onehot", return_value=(meta, {"validation_y": np.array([0, 1])})))
                    def audit(saved_meta, saved_arrays, *context):
                        self.assertEqual(context, (1, 2, 3, 4))
                        self.assertEqual(saved_meta, meta)
                        tree.summary.assert_called_once_with(321)
                        np.testing.assert_array_equal(saved_arrays["validation_y"], [0, 1])
                        return {"private_metric": .25}, {"predictor_fit_attempts": 3, "status_counts": {"success": 7}, "raw_prediction_stages": 6}
                    stack.enter_context(mock.patch("scripts.legacy_onehot_pipeline.verify_onehot_outputs", side_effect=audit))
                    report = pilot.run(output, archive, family)
                    inspect.assert_called_once_with(archive, family, live=True)
                    prepare.assert_called_once_with(archive, binding)
                    fit.assert_called_once_with("prepared", family)
                    self.assertEqual(report["audit"]["family_methods"], {"baseline": family, "reweighing": f"RW-{family}"})
                    self.assertEqual(report["audit"]["reweighing_weight_role"], "sample_weight")
                    self.assertEqual(report["boosted_runtime"], runtime)
                    self.assertEqual(report["retained_storage"], pilot.logical_storage(output))
                    self.assertEqual(report["retained_storage"]["file_count"], 6)
                    self.assertEqual(report["payload_storage"], pilot.logical_storage(output / "payload"))
                    self.assertNotIn("private_metric", json.dumps(report))
                    self.assertEqual(pilot.read(output / "measurement.json"), report)
                    with self.assertRaisesRegex(ValueError, "already exists"):
                        pilot.run(output, archive, family)
                    self.assertEqual(fit.call_count, 1)
            self.assertEqual(len(list(Path(directory).iterdir())), 2)

    def test_wrong_family_or_runtime_stops_before_fit(self):
        binding, runtime, _ = fixture("XGBoost")
        pilot.validate_runtime(runtime, binding)
        for field, wrong in (("family", "LightGBM"), ("library_version", "other"), ("cuda_visible_devices", ""),
                             ("thread_settings", {}), ("native_pools", [])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                pilot.validate_runtime({**runtime, field: wrong}, binding)
        over = deepcopy(runtime)
        over["native_pools"][0]["num_threads"] = 12
        with self.assertRaisesRegex(ValueError, "native pools"):
            pilot.validate_runtime(over, binding)
        with TemporaryDirectory() as directory, ExitStack() as stack:
            output = Path(directory) / "attempt"
            monitor = stack.enter_context(mock.patch.object(pilot, "ResourceMonitor")).return_value.start.return_value
            monitor.result = None
            monitor.stop.return_value = {"status": "passed"}
            stack.enter_context(mock.patch.object(pilot, "inputs", return_value=binding))
            fit = stack.enter_context(mock.patch("scripts.legacy_onehot.run_onehot"))
            with self.assertRaisesRegex(ValueError, "Bound family"):
                pilot.run(output, Path("fixture.zip"), "LightGBM")
            fit.assert_not_called()
            self.assertEqual(pilot.read(output / "interruption.json")["phase"], "reference checks")
            with self.assertRaisesRegex(ValueError, "already exists"):
                pilot.run(output, Path("fixture.zip"), "LightGBM")

    def test_cli_requires_family_and_routes_verification_without_fitting(self):
        with (mock.patch.object(sys, "argv", ["run_boosted_pilot"]), redirect_stderr(io.StringIO()),
              self.assertRaises(SystemExit)):
            pilot.main()
        for family in pilot.FAMILIES:
            with self.subTest(family=family), ExitStack() as stack:
                fit = stack.enter_context(mock.patch("scripts.legacy_onehot.run_onehot"))
                inspect = stack.enter_context(mock.patch.object(pilot, "inputs", return_value=fixture(family)[0]))
                argv = ["run_boosted_pilot", "--family", family]
                stack.enter_context(mock.patch.object(sys, "argv", argv))
                with redirect_stdout(io.StringIO()) as log:
                    pilot.main()
                result = json.loads(log.getvalue())
                self.assertEqual(result["fits_executed"], 0)
                self.assertEqual(result["output"], str(pilot.default_output(family)))
                self.assertEqual(result["family"], family)
                inspect.assert_called_once_with(pilot.ARCHIVE, family)
                argv.append("--verify")
                fields = ("report_id", "outcome", "adapter_elapsed_seconds", "measured_workload_seconds",
                          "payload_storage", "retained_storage")
                verify = stack.enter_context(mock.patch("scripts.verify_boosted_pilot.verify", return_value=dict.fromkeys(fields)))
                with redirect_stdout(io.StringIO()):
                    pilot.main()
                verify.assert_called_once_with(pilot.default_output(family), pilot.ARCHIVE, family)
                fit.assert_not_called()
