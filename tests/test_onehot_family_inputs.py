"""Check the expanded arrays at all four family APIs and preserve an unavailable ADB parent."""
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from research.splits import make_split_manifest
from scripts import legacy_compatibility as legacy
from scripts.legacy_joint_split import apply_joint_split
from scripts.legacy_onehot import apply_onehot, run_onehot
from tests.test_legacy_joint_split import synthetic_predecessor
from tests.test_legacy_separated_rng import CONSTRUCTORS


class OneHotFamilyInputTests(unittest.TestCase):
    def test_baseline_and_weighted_models_receive_expanded_columns_and_retain_adb_failure(self):
        previous, data, spec = synthetic_predecessor()
        manifest = make_split_manifest(data, 2000)
        ordinal = apply_joint_split(previous, data, spec, manifest)
        prepared = apply_onehot(ordinal, data, spec, manifest)
        self.assertGreater(prepared.parts["train"].x.shape[1], ordinal.parts["train"].x.shape[1])
        for family, path in CONSTRUCTORS.items():
            with self.subTest(family=family):
                model = MagicMock()
                model.predict.side_effect = lambda x: x[:, -1].astype(int)
                model.predict_proba.side_effect = lambda x: np.column_stack((1 - x[:, -1], x[:, -1]))
                with (patch(path, return_value=model) as constructor,
                      patch.object(legacy, "_adversary", side_effect=RuntimeError("synthetic ADB failure")),
                      patch.object(legacy, "_ceo") as calibrate):
                    meta, arrays = run_onehot(prepared, family)

                seed_field = "seed" if family == "TabNet" else "random_state"
                self.assertEqual([c.kwargs[seed_field] for c in constructor.call_args_list], [1000, 1000])
                base, weighted = model.fit.call_args_list
                dtype = np.float32 if family == "TabNet" else np.float64
                for call in (base, weighted):
                    matrix, target = call.args
                    self.assertEqual(matrix.dtype, dtype)
                    np.testing.assert_array_equal(matrix, prepared.parts["train"].x.astype(dtype))
                    np.testing.assert_array_equal(target, prepared.parts["train"].y)
                if family == "TabNet":
                    self.assertEqual(base.kwargs["weights"], 0)
                    supplied = weighted.kwargs["weights"]
                else:
                    self.assertNotIn("sample_weight", base.kwargs)
                    supplied = weighted.kwargs["sample_weight"]
                np.testing.assert_array_equal(supplied, arrays["reweighing_weights"])
                for operation in (model.predict, model.predict_proba):
                    self.assertEqual(operation.call_count, 4)
                    for call, part in zip(operation.call_args_list, ("test", "validation") * 2):
                        np.testing.assert_array_equal(call.args[0], prepared.parts[part].x.astype(dtype))

                self.assertEqual(meta["stages"]["adb"]["status"], "failed")
                self.assertEqual(meta["stages"]["adb"]["error"]["message"], "synthetic ADB failure")
                calibrate.assert_not_called()
                for name in ("ceo_fnr", "ceo_fpr", "ceo_weighted", "historical_guard"):
                    output = meta["truthful_outputs"][name]
                    self.assertEqual(output["status"], "blocked")
                    self.assertEqual(output["predictions"], {})
                    self.assertIsNone(output["source_run_id"])
