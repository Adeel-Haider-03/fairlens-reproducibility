"""Synthetic no-fit checks for the exact archived estimator boundary and corrected routing."""
from dataclasses import replace
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from scripts import legacy_single_protected as single
from tests.test_legacy_training_preprocessing import fixture


def predecessor():
    old, frame, spec = fixture()
    # Same worker bytes used by the archived historical fit. No model is trained here.
    script = (single.ROOT / "backend/_run_adb_subprocess.py").read_bytes()
    meta = {**old.metadata, "target_column": "income", "adb_subprocess_sha256": hashlib.sha256(script).hexdigest()}
    return single.training.apply_training_preprocessing(replace(old, metadata=meta, adb_script=script), frame, spec)


class SingleProtectedTests(unittest.TestCase):
    def test_exact_worker_dataset_has_one_raw_group_in_original_ordinal_order(self):
        old = predecessor()
        p = single.apply_single_protected(old)
        self.assertIs(p.parts, old.parts)
        self.assertEqual(p.metadata["training_preparation_id"], single.canonical_hash(old.metadata))
        self.assertEqual(p.metadata["fit_state_id"], old.metadata["fit_state_id"])
        boundary = p.metadata["adb_boundary"]
        self.assertEqual(p.metadata["adb_boundary_id"], single.canonical_hash(boundary))
        self.assertEqual(boundary["source_feature_names"], ["job", "age", "code", "race"])
        self.assertEqual(boundary["estimator_feature_names"], ["x0", "x1", "x2", "race"])
        self.assertEqual(boundary["payload_feature_names"], ["job", "age", "code"])
        self.assertEqual(boundary["protected_feature_index"], 3)
        for name, part in old.parts.items():
            expected = np.column_stack((part.scaled[:, :-1], part.a))
            observed = boundary["partitions"][name]
            self.assertEqual(observed["estimator_shape"], list(part.x.shape))
            self.assertEqual(observed["estimator_sha256"], single.legacy._array_hash(expected))
            self.assertEqual(observed["protected_metadata_sha256"], single.legacy._array_hash(part.a.astype(float)))
            self.assertEqual(observed["labels_sha256"], single.legacy._array_hash(part.y.astype(float)))
            self.assertEqual(observed["payload_sha256"], single.legacy._array_hash(part.scaled[:, :-1]))
            self.assertEqual(observed["payload_shape"], [len(part.rows), 3])

    def test_verified_input_can_only_execute_the_archived_dataset_builder(self):
        old = predecessor()
        # Both the supplied bytes and the recorded identity changed together.
        script = b"raise RuntimeError('unexpected payload')"
        altered = replace(old, adb_script=script, metadata={**old.metadata, "adb_subprocess_sha256": hashlib.sha256(script).hexdigest()})
        with self.assertRaisesRegex(ValueError, "preserved ADB worker"):
            single.apply_single_protected(altered)
        with self.assertRaisesRegex(ValueError, "preceding rung"):
            single.apply_single_protected(single.apply_single_protected(old))

    def test_run_refuses_mutated_inputs_before_model_calls(self):
        for field in ("payload", "group", "matrix", "worker", "feature_names"):
            with self.subTest(field=field):
                p = single.apply_single_protected(predecessor())
                if field == "payload":
                    p.metadata["adb_boundary"]["partitions"]["test"]["payload_sha256"] = "0" * 64
                elif field == "group":
                    p.parts["train"].a[0] = 1 - p.parts["train"].a[0]
                elif field == "matrix":
                    p.parts["validation"].scaled[0, 1] = 0.123
                elif field == "feature_names":
                    p.metadata["adb_feature_names"] = p.metadata["adb_feature_names"][::-1]
                else:
                    p.adb_script = b"altered"
                with (patch.object(single.legacy, "_run_stage") as base, patch.object(single.legacy, "_run_mitigation") as mitigation):
                    with self.assertRaises(ValueError):
                        single.run_single_protected(p, "RF")
                    base.assert_not_called()
                    mitigation.assert_not_called()

    def test_only_adb_view_changes_and_reporting_consumes_complete_stage_results(self):
        old = predecessor()
        p = single.apply_single_protected(old)
        with (patch.object(single, "capture_provenance", return_value={}),
              patch.object(single.legacy, "_run_stage") as base,
              patch.object(single.legacy, "_run_mitigation") as mitigation,
              patch("scripts.legacy_truthful_outputs.describe_outputs", return_value={"fixture": 1}) as outputs):
            meta, arrays = single.run_single_protected(p, "TabNet")
        self.assertIs(base.call_args.args[4], p)
        worker, family, _, _, common, seeds, _ = mitigation.call_args.args
        self.assertEqual(family, "TabNet")
        self.assertEqual(seeds["training_seed"], 42)
        self.assertEqual(seeds["adb_training_seed"], 44)
        self.assertEqual(seeds["prediction_seed"], 44)
        self.assertEqual(common["preparation_id"], single.canonical_hash(p.metadata))
        self.assertEqual(meta["truthful_outputs"], {"fixture": 1})
        outputs.assert_called_once_with(meta, arrays)
        for key, part in old.parts.items():
            self.assertIs(worker.parts[key].x, part.x)
            self.assertIs(worker.parts[key].y, part.y)
            self.assertIs(worker.parts[key].a, part.a)
            np.testing.assert_array_equal(worker.parts[key].scaled, part.scaled[:, :-1])
            self.assertIs(arrays[f"{key}_source_label"], old.source_labels[key])

    def test_predecessor_seed_and_source_settings_stay_bound_before_fits(self):
        for field, changed in (("legacy_seed", 45), ("target_column", "another_outcome"),
                               ("training_preparation_id", "0" * 64)):
            with self.subTest(field=field):
                prepared = single.apply_single_protected(predecessor())
                captured = prepared.prepared_id
                prepared.metadata[field] = changed
                self.assertNotEqual(single.canonical_hash(prepared.metadata), captured)
                with (patch.object(single.legacy, "_run_stage") as base, patch.object(single.legacy, "_run_mitigation") as mitigation):
                    with self.assertRaisesRegex(ValueError, "verified predecessor"):
                        single.run_single_protected(prepared, "RF")
                    base.assert_not_called()
                    mitigation.assert_not_called()
