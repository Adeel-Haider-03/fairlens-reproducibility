import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.artifacts import ArtifactIntegrityError, ArtifactStore, canonical_hash, capture_provenance, json_safe


def identity():
    return {"data": {"full_sha256": "all-rows"}, "split": "s0-hash", "config": {"seed": 1000},
            "code": {"research/method.py": "abc"}, "environment": {"numpy": "1.26.4"},
            "parent_ids": ["actual-parent"]}


class ArtifactTests(unittest.TestCase):
    def complete(self, store, path):
        return store.complete(path, resolved_params={"seed": np.int64(1000)},
                              diagnostics={"undefined_example": float("nan")},
                              predictions={"sample_ids": np.array(["row0", "row1"]),
                                           "labels": np.array([0, 1]), "scores": np.array([.1, .9])},
                              metrics={"accuracy": 1.0, "undefined": None}, elapsed_seconds=.2,
                              training={"row_ids": np.array(["training-row"]), "weights": np.array([1.5])})

    def test_all_identity_components_affect_run_id(self):
        original = identity()
        base = canonical_hash(original)
        self.assertEqual(len(base), 64)
        for key in original:
            changed = copy.deepcopy(original)
            changed[key] = {"changed": key}
            self.assertNotEqual(canonical_hash(changed), base)
        self.assertEqual(canonical_hash({"b": 2, "a": 1}), canonical_hash({"a": 1, "b": 2}))

    def test_roundtrip_primitive_arrays_and_immutable_success(self):
        with TemporaryDirectory() as folder:
            store = ArtifactStore(folder)
            self.assertIsNone(store.lookup(identity()))
            path = store.start(identity())
            final = self.complete(store, path)
            self.assertEqual(store.lookup(identity()), final)
            with np.load(path / "predictions.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["sample_ids"], ["row0", "row1"])
                np.testing.assert_array_equal(saved["scores"], [.1, .9])
            with self.assertRaises(FileExistsError):
                store.start(identity())
            with self.assertRaises(ArtifactIntegrityError):
                self.complete(store, path)
            self.assertIsNone(final["peak_memory_bytes"])

    def test_failure_is_retained_and_not_retried(self):
        with TemporaryDirectory() as folder:
            store = ArtifactStore(folder)
            path = store.start(identity())
            try:
                raise ValueError("fit failed")
            except ValueError as exc:
                exc.diagnostics = {"mix_rate": float("inf")}
                final = store.fail(path, exc, .01, logs="warning retained")
            self.assertEqual(store.lookup(identity())["status"], "failed")
            failure = json.loads((path / "failure.json").read_text())
            self.assertIn("fit failed", failure["traceback"])
            self.assertEqual(failure["diagnostics"]["mix_rate"], {"nonfinite": "+Infinity"})
            with self.assertRaises(FileExistsError):
                store.start(identity())
            with self.assertRaises(ArtifactIntegrityError):
                store.fail(path, ValueError("again"), .01)
            self.assertEqual(final["status"], "failed")

    def test_corruption_missing_files_and_added_files_are_rejected(self):
        for mutation in ("change", "missing", "extra", "status"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as folder:
                store = ArtifactStore(folder)
                path = store.start(identity())
                self.complete(store, path)
                if mutation == "change":
                    (path / "metrics.json").write_text('{}')
                elif mutation == "missing":
                    (path / "metrics.json").unlink()
                elif mutation == "status":
                    status = json.loads((path / "status.json").read_text())
                    status["elapsed_seconds"] = 99
                    (path / "status.json").write_text(json.dumps(status))
                else:
                    (path / "unexpected.txt").write_text('unexpected')
                with self.assertRaises(ArtifactIntegrityError):
                    store.lookup(identity())

    def test_running_and_partial_attempts_are_not_overwritten(self):
        with TemporaryDirectory() as folder:
            store = ArtifactStore(folder)
            path = store.start(identity())
            with self.assertRaisesRegex(ArtifactIntegrityError, "Incomplete/running"):
                store.lookup(identity())
            with self.assertRaises(FileExistsError):
                store.start(identity())
            (path / "status.json").unlink()
            with self.assertRaises(ArtifactIntegrityError):
                store.lookup(identity())

    def test_object_arrays_and_nonfinite_metrics_are_rejected(self):
        with TemporaryDirectory() as folder:
            store = ArtifactStore(folder)
            with self.assertRaisesRegex(ValueError, "object/pickle"):
                store._arrays(Path(folder) / "invalid.npz", {"objects": np.array([object()])})
            path = store.start(identity())
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                store.complete(path, resolved_params={}, diagnostics={}, predictions={},
                               metrics={"accuracy": float("nan")}, elapsed_seconds=1)
            store.fail(path, ValueError("invalid metric"), 1)
            self.assertEqual(store.lookup(identity())["status"], "failed")

    def test_numpy_json_conversion_and_strict_identity(self):
        self.assertEqual(json_safe({"value": np.float64(.3), "ids": np.array([1, 2])}),
                         {"value": .3, "ids": [1, 2]})
        self.assertEqual(json_safe(dict)["callable"], "builtins.dict")
        with self.assertRaises(ValueError):
            canonical_hash({"seed": float("nan")})
        with self.assertRaises(TypeError):
            canonical_hash({1: "ambiguous key"})

    def test_provenance_hashes_recursive_code_and_config_without_private_env(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "research" / "methods").mkdir(parents=True)
            (root / "research" / "configs").mkdir()
            code = root / "research" / "methods" / "sample.py"
            code.write_text("version=1\n")
            (root / "research" / "configs" / "example.yaml").write_text("seed: 1000\n")
            before = capture_provenance(root)
            code.write_text("version=2\n")
            after = capture_provenance(root)
            self.assertNotEqual(before["code_and_config_sha256"], after["code_and_config_sha256"])
            self.assertIn("research/configs/example.yaml", before["code_and_config_sha256"])
            self.assertIn("numpy", before["environment"]["packages"])
            self.assertNotIn("PATH", before["environment"]["thread_environment"])


if __name__ == "__main__":
    unittest.main()
