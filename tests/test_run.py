import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings

import numpy as np

from research.artifacts import ArtifactStore
from research.run import FrozenScoresParent, ROOT, _execute, load_config


class RunnerTests(unittest.TestCase):
    def test_frozen_parent_preserves_exact_saved_scores_and_checks_row_alignment(self):
        arrays = {}
        for part, scores in (("validation", [0.2, 0.8]), ("test", [0.3, 0.7])):
            arrays[f"{part}_groups"] = np.array([0, 1])
            arrays[f"{part}_scores"] = np.array(scores)
            arrays[f"{part}_labels"] = (np.array(scores) >= 0.5).astype(int)
        parent = FrozenScoresParent(arrays, "outcome_probability")
        np.testing.assert_array_equal(parent.predict([[2], [3]], [0, 1]).scores, [0.3, 0.7])
        with self.assertRaisesRegex(ValueError, "alignment"):
            parent.predict([[2], [3]], [1, 0])
        with self.assertRaisesRegex(ValueError, "reference"):
            parent.predict([[0.5]], [0])
        with self.assertRaisesRegex(ValueError, "reference"):
            parent.predict([[-1]], [0])

    def test_verified_resume_does_not_call_fitter(self):
        with TemporaryDirectory() as folder:
            store = ArtifactStore(folder)
            identity = {"stage": "fixture", "training_seed": 1000}
            calls = []
            def fit():
                calls.append(True)
                return {"resolved_params": {}, "diagnostics": {}, "metrics": {},
                        "predictions": {"scores": np.array([0.2, 0.8])}}
            first = _execute(store, identity, fit, False)
            second = _execute(store, identity, fit, True)
            self.assertEqual(first, second)
            self.assertEqual(len(calls), 1)
            with self.assertRaises(FileExistsError):
                _execute(store, identity, fit, False)

    def test_failed_stage_keeps_warnings_and_is_not_automatically_retried(self):
        with TemporaryDirectory() as folder:
            store = ArtifactStore(folder)
            calls = []
            def fail():
                calls.append(True)
                warnings.warn("numerical warning before failure", RuntimeWarning)
                raise ValueError("invalid algorithm output")
            result = _execute(store, {"stage": "failing"}, fail, False)
            self.assertEqual(result["status"], "failed")
            self.assertIn("numerical warning", (Path(result["path"]) / "logs.txt").read_text())
            _execute(store, {"stage": "failing"}, fail, True)
            self.assertEqual(len(calls), 1)

    def test_campaign_and_undeclared_parent_configuration_is_rejected(self):
        valid = load_config(ROOT / "research/configs/experiments/smoke.yaml")
        with TemporaryDirectory() as folder:
            for field, value in (("purpose", "paper"), ("postprocessor_parents", ["EG-LR"]),
                                 ("training_seed", 1000.0), ("postprocessor_parents", ["NN", "NN"])):
                config = copy.deepcopy(valid)
                config[field] = value
                path = Path(folder) / "invalid.json"
                path.write_text(json.dumps(config))
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
