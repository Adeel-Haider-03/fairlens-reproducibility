"""Verify family distinctions, weighting, fallbacks and fit-free storage replay for boosted timing attempts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import verify_boosted_pilot as replay
from scripts.resource_monitor import logical_storage
from scripts.run_measured_pilot import sha, write_new
from scripts.run_onehot_pilot import _write_measurement
from tests.test_verify_tabnet_pilot import tabnet_fixture


def boosted_fixture(family):
    meta, science, report = tabnet_fixture()
    meta["family"] = report["binding"]["family"] = family
    for name, method in (("baseline", family), ("reweighing", f"RW-{family}")):
        meta["truthful_outputs"][name].update(requested_family=family, realized_method=method, majority_fallback=None)
    meta["truthful_outputs"]["reweighing"]["requested_training_weights"]["role"] = "sample_weight"
    del report["torch_runtime"]
    report.update(kind="representative_boosted_onehot_legacy_timing", boosted_runtime={"family": family},
                  audit=replay.timing_audit(meta, science))
    return meta, science, report


class BoostedPilotVerificationTests(unittest.TestCase):
    def test_family_and_estimator_sample_weight_role_and_digest(self):
        for family in replay.FAMILIES:
            meta, science, report = boosted_fixture(family)
            audit = report["audit"]
            self.assertEqual(audit["family_methods"], {"baseline": family, "reweighing": f"RW-{family}"})
            self.assertEqual(audit["reweighing_weight_role"], "sample_weight")
            for field, value in (("role", "weighted_sampling"), ("sha256", "b"*64)):
                corrupted = deepcopy(meta)
                corrupted["truthful_outputs"]["reweighing"]["requested_training_weights"][field] = value
                with self.subTest(family=family, field=field), self.assertRaisesRegex(ValueError, "estimator sample weights"):
                    replay.timing_audit(corrupted, science)
            meta["truthful_outputs"]["baseline"]["realized_method"] = "RF"
            with self.assertRaisesRegex(ValueError, "realized baseline"):
                replay.timing_audit(meta, science)

    def test_fit_error_and_single_training_class_substitutions_are_counted_separately(self):
        meta, scientific, _ = boosted_fixture("XGBoost")
        raw, declared = meta["stages"]["baseline"], meta["truthful_outputs"]["baseline"]
        for attempts, reason in ((1, {"exception": "ValueError", "reason": "test substitute"}),
                                 (0, {"reason": "single training class"})):
            raw.update(majority_fallback=reason, predictor_fit_attempts=attempts)
            declared.update(majority_fallback={"requested_method": "XGBoost", **reason},
                            predictor_fit_attempts=attempts, realized_method="training_majority")
            scientific["predictor_fit_attempts"] = meta["predictor_fit_attempts"] = 2 + attempts
            audit = replay.timing_audit(meta, scientific)
            self.assertEqual(audit["family_methods"]["baseline"], "training_majority")
            self.assertEqual(audit["majority_fallbacks"], ["baseline"])
            self.assertEqual(replay.measured.outcome(audit)["status"], "partial")
            self.assertNotIn("test substitute", str(audit))
        raw["majority_fallback"] = {"exception": "ZeroDivisionError", "reason": "test"}
        with self.assertRaisesRegex(ValueError, "Unsupported baseline majority"):
            replay.timing_audit(meta, scientific)

    def test_resource_replay_checks_family_runtime_stage_bounds_and_process_identity(self):
        meta, _, report = boosted_fixture("LightGBM")
        with patch("scripts.run_boosted_pilot.validate_runtime") as runtime:
            replay._check_resources(report, report["audit"], meta)
            runtime.assert_called_once_with(report["boosted_runtime"], report["binding"])
            with self.assertRaisesRegex(ValueError, "pilot times"):
                replay._check_resources({**report, "adapter_elapsed_seconds": .02}, report["audit"], meta)
            changed = deepcopy(report)
            changed["adapter_tree_memory"]["adb_tree_peak"]["processes"][0]["creation_filetime_100ns"] = "101"
            with self.assertRaisesRegex(ValueError, "creation identities"):
                replay._check_resources(changed, report["audit"], meta)

    def test_fit_free_replay_authenticates_the_explicit_family_and_catches_rehashed_metrics(self):
        for family in replay.FAMILIES:
            meta, science, report = boosted_fixture(family)
            private = {"fixture": {"validation": {"private_metric": .75}}}
            scores = np.array([.3, .6])

            def scientific(saved, arrays, *context):
                self.assertEqual(saved["family"], family)
                np.testing.assert_array_equal(arrays["baseline_test_scores"], scores)
                return private, science

            for tampered in (False, True):
                with self.subTest(family=family, tampered=tampered), TemporaryDirectory() as temp:
                    out = Path(temp)
                    payload = out / "payload"
                    payload.mkdir()
                    (payload / "run.log").write_text("fixture", encoding="utf-8")
                    np.savez_compressed(payload / "predictions.npz", baseline_test_scores=scores)
                    write_new(payload / "stages.json", meta)
                    write_new(payload / "metrics.json", {} if tampered else private)
                    write_new(out / "request.json", report["binding"])
                    stored = _write_measurement(out, {**report, "checksums": {p.name: sha(p) for p in payload.iterdir()},
                                                      "payload_storage": logical_storage(payload)})
                    with (patch("scripts.legacy_boosted_pilot_inputs.inputs", return_value=report["binding"]) as bind,
                          patch("scripts.legacy_boosted_pilot_inputs.prepare",
                                return_value=(None, None, None, None, SimpleNamespace(metadata=meta["preparation"]))),
                          patch("scripts.run_boosted_pilot.validate_runtime"),
                          patch.object(replay, "verify_onehot_outputs", side_effect=scientific) as verify,
                          patch("scripts.legacy_onehot.run_onehot", side_effect=AssertionError("verification cannot fit")) as fit):
                        if tampered:
                            with self.assertRaisesRegex(ValueError, "Private metrics"):
                                replay.verify(out, Path("unused"), family)
                        else:
                            result = replay.verify(out, Path("unused"), family)
                            self.assertEqual(result, stored)
                            self.assertEqual(result["retained_storage"]["file_count"], 6)
                            self.assertNotIn("private_metric", str(result))
                        bind.assert_called_once_with(Path("unused"), family)
                        fit.assert_not_called()
                        verify.assert_called_once()
                        other = next(f for f in replay.FAMILIES if f != family)
                        with self.assertRaisesRegex(ValueError, "requested Adult family"):
                            replay.verify(out, Path("unused"), other)
                        verify.assert_called_once()


if __name__ == "__main__":
    unittest.main()
