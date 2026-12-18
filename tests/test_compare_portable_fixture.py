"""Checks the read-only comparator. Simulated host IDs are confined to temporary test files."""
import copy
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from research.artifacts import ArtifactIntegrityError, ArtifactStore, _write_json, canonical_hash
from research.apply_policies import read_json, SavedRun
from scripts import compare_portable_fixture as audit


def save_native(root, prefix, obj):
    path = root / f"{prefix}-{canonical_hash(obj)[:16]}.json"
    _write_json(path, obj)
    return path


class PortableFixtureTests(unittest.TestCase):
    def test_discrete_counts_and_absolute_threshold(self):
        left = {"test_scores": np.array([0., 0.]), "test_labels": np.array([0, 1]),
                "test_sample_ids": np.array(["r1", "r2"])}
        right = {"test_scores": np.array([1e-6, 5e-7]), "test_labels": np.array([1, 1]),
                 "test_sample_ids": np.array(["r2", "r1"])}
        result = audit.measured_arrays(left, right)
        self.assertEqual(result["max_abs_score_difference"], 1e-6)
        self.assertEqual(result["differences"], ["test_labels:exact_equality", "test_sample_ids:exact_equality"])
        self.assertEqual(result["exact_counts"]["test_sample_ids"], {"compared": 2, "different": 2})
        right["test_scores"][0] = 1.001e-6
        self.assertIn("test_scores:absolute_tolerance", audit.measured_arrays(left, right)["differences"])
        del right["test_labels"]
        self.assertIn("array_inventory", audit.measured_arrays(left, right)["differences"])

    def test_saved_run_detects_missing_or_corrupt_outputs(self):
        for change in ("missing", "corrupt"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                store = ArtifactStore(tmp)
                run = store.start({"unit_test": True})
                store.complete(run, resolved_params={}, diagnostics={}, predictions={"labels": [1]}, metrics={}, elapsed_seconds=0.)
                predictions = run / "predictions.npz"
                if change == "missing":
                    predictions.unlink()
                else:
                    predictions.write_bytes(b"changed")
                with self.assertRaises(ArtifactIntegrityError):
                    SavedRun(run)

    def test_native_environment_requires_complete_record_inventory(self):
        original = audit.native_report(audit.REFERENCE_ENV, "environment", audit.ENV_SHA)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            changed = copy.deepcopy(original)
            del changed["installed_file_integrity"]["installed_record_sha256"]["numpy"]
            path = save_native(root, "environment", changed)
            with self.assertRaisesRegex(ArtifactIntegrityError, "installed-file"):
                audit.verified_environment(path, original)
            save_native(root, "environment", original)
            with self.assertRaisesRegex(ArtifactIntegrityError, "exactly one"):
                audit.other_environment_path(root / "full-recipes-example.json")

    def test_same_host_and_mismatched_scientific_implementations_refused(self):
        env = {"machine_id": "a" * 64, "implementation_sha256": {"method.py": "1"*64},
               "package_record_sha256": {"pkg": "2"*64}, "cpu_count": 6}
        a = {"schema_version": 1, "environment": env, "code_and_config_sha256": {"source": "3"*64}}
        b = copy.deepcopy(a)
        with self.assertRaisesRegex(ArtifactIntegrityError, "same machine"):
            audit.compare_provenance(a, b)
        b["environment"].update(machine_id="b"*64, cpu_count=8, package_record_sha256={"pkg": "4"*64})
        audit.compare_provenance(a, b)
        b["environment"]["implementation_sha256"]["method.py"] = "5"*64
        with self.assertRaisesRegex(ArtifactIntegrityError, "Scientific implementation"):
            audit.compare_provenance(a, b)

    @unittest.skipUnless(audit.REFERENCE_STORE.is_dir(), "Historical reference fixture store unavailable")
    def test_all_37_stages_match_by_logical_recipe_with_changed_host_ids(self):
        # Never write into the real reference or return path. Rebind the existing
        # outputs under invented test IDs to exercise the cross-store joins.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "test-store")
            report = audit.native_report(audit.REFERENCE_REPORT, "full-recipes", audit.REPORT_SHA)
            env = audit.native_report(audit.REFERENCE_ENV, "environment", audit.ENV_SHA)
            ids, rebuilt = {}, []
            for row in report["runs"]:
                old = SavedRun(audit.REFERENCE_STORE / row["run_id"])
                config = old.config
                host = config["provenance"]["environment"]
                host["machine_id"] = canonical_hash("fabricated for this unit test")
                for pkg in host["package_record_sha256"]:
                    host["package_record_sha256"][pkg] = canonical_hash(["simulated installer", pkg])
                if "parent_id" in config:
                    config["parent_id"] = ids[config["parent_id"]]
                path = store.start(config)
                ids[old.run_id] = path.name
                for file in old.path.iterdir():
                    if file.name not in {"config.json", "status.json", "status.sha256", "resolved_params.json"}:
                        shutil.copyfile(file, path / file.name)
                params = read_json(old.path / "resolved_params.json")
                if "parent_id" in params:
                    params["parent_id"] = config["parent_id"]
                _write_json(path / "resolved_params.json", params)
                record = store._finish(path, "success", 0.)
                rebuilt.append({**row, **record, "path": "Z:/different-laptop/original-path"})
            report["runs"] = list(reversed(rebuilt))
            peer = save_native(root, "full-recipes", report)
            for pkg in env["installed_file_integrity"]["installed_record_sha256"]:
                env["installed_file_integrity"]["installed_record_sha256"][pkg] = canonical_hash(["simulated", pkg])
            save_native(root, "environment", env)
            result = audit.compare(peer, store.root)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["stages_checked"], 37)
            self.assertEqual(result["totals"]["replayed_labels_compared"], 37*2*128*30)
            self.assertEqual(result["totals"]["saved_exact_values_different"], 0)
            self.assertEqual(result["totals"]["max_abs_saved_score_difference"], 0.)
            self.assertFalse(result["gate_ledger_modified"])
            for stage in result["stages"]:
                self.assertNotEqual(stage["reference_run_id"], stage["other_run_id"])

            # A report with fresh content addressing still cannot swap two
            # same-method children or their dependencies in the verified store.
            ceo = [r for r in report["runs"] if r["system"].startswith("CEO(")]
            ceo[0]["system"], ceo[1]["system"] = ceo[1]["system"], ceo[0]["system"]
            relabeled = save_native(root, "full-recipes", report)
            with self.assertRaisesRegex(ArtifactIntegrityError, "parent reference"):
                audit.compare(relabeled, store.root)


if __name__ == "__main__":
    unittest.main()
