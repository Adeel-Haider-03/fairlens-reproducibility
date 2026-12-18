import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.apply_policies import SavedRun
from research.artifacts import ArtifactStore, canonical_hash
from research.campaign_stages import fit_payload, postprocess_payload, prediction_payload, policy_payload
from research.registry import recipe


class CampaignStageTests(unittest.TestCase):
    """One bounded new LR fit in a temporary store; no historical runs touched."""
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.store = ArtifactStore(cls.temp.name)
        cls.root = Path(__file__).resolve().parents[1]
        path = cls.root / "data/prepared/foundation-smoke/splits/german/s0.json"
        if not path.is_file():
            cls.temp.cleanup()
            raise unittest.SkipTest("Existing German split fixture is unavailable")
        split = json.loads(path.read_text())
        cls.context = {"split_path": path.relative_to(cls.root).as_posix(), "split_manifest_id": split["manifest_id"]}
        cls.parent_node = {"context": cls.context, "spec": {"system": "B-LR", "recipe": recipe("B-LR"),
                "dataset": "german", "encoding": "onehot", "include_protected": True, "training_seed": 1000, "threads": 6}}
        cls.parent_payload = fit_payload(cls.parent_node, cls.root)
        cls.parent = cls.save("parent", cls.parent_payload)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def save(cls, name, payload):
        path = cls.store.start({"fixture": name, "context": cls.context})
        cls.store.complete(path, **payload, elapsed_seconds=0)
        return SavedRun(path)

    def test_fit_uses_full_lr_recipe_and_separate_fitting_ids(self):
        resolved = self.parent_payload["resolved_params"]
        self.assertEqual(resolved["adapter"]["estimator"]["max_iter"], 2000)
        self.assertEqual(resolved["preprocessing"]["fit_partition"], "train")
        fitting = self.parent_payload["training"]["fit_sample_ids"]
        for part in ("validation", "test"):
            self.assertFalse(set(fitting) & set(self.parent_payload["predictions"][f"{part}_sample_ids"]))

    def test_saved_postprocessor_predictions_need_no_fits(self):
        node = {"context": self.context, "spec": {"method": "TO", "parent_score_transform": "none", "parameters": {}}}
        with patch("research.methods.classical.fit_classical", side_effect=AssertionError("parent retrained")):
            post = postprocess_payload(node, self.parent)
        saved = self.save("to", post)
        pred = {"context": self.context, "spec": {"prediction_seed": 3009}}
        with patch("research.methods.postprocessing.fit_postprocessor", side_effect=AssertionError("postprocessor refitted")), \
             patch("research.methods.classical.fit_classical", side_effect=AssertionError("parent retrained")):
            output = prediction_payload(pred, saved)
        self.assertEqual(output["resolved_params"]["refits"], 0)
        np.testing.assert_array_equal(output["predictions"]["test_scores"], post["predictions"]["test_scores"])
        self.assertEqual(post["resolved_params"]["parent_id"], self.parent.run_id)
        np.testing.assert_array_equal(post["training"]["fit_sample_ids"], self.parent.arrays("validation")["validation_sample_ids"])

    def test_failed_candidate_fallback_copies_predictions_and_keeps_failure(self):
        path = self.store.start({"fixture": "failed-candidate", "context": self.context})
        self.store.fail(path, ValueError("numerical fixture"), 0)
        failed = SavedRun(path)
        before = (path / "failure.json").read_bytes()
        node = {"context": self.context, "spec": {"policy": "guard", "threshold": 50,
                "candidate_prediction_id": "candidate", "fallback_prediction_id": "fallback"}}
        result = policy_payload(node, {"candidate": failed, "fallback": self.parent})
        self.assertEqual(result["diagnostics"]["predictions_copied_from"], self.parent.run_id)
        np.testing.assert_array_equal(result["predictions"]["test_scores"], self.parent.arrays("test")["test_scores"])
        self.assertEqual(before, (path / "failure.json").read_bytes())

    def test_prediction_rejects_repeat_or_split_context_mismatch(self):
        with self.assertRaisesRegex(ValueError, "context differs"):
            prediction_payload({"context": {**self.context, "repeat_id": 1}, "spec": {"prediction_seed": 3000}}, self.parent)


if __name__ == "__main__":
    unittest.main()
