"""Raw replay readiness, immutable T1 reconstruction and mode isolation."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import rebuild_inputs as inputs, reproduce_paper as rebuild


class AuditRestorationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.folder = self.root / inputs.AUDIT_FOLDER
        self.data = self.folder / "data-audit.json"
        self.split = self.folder / "split-audit.json"
        datasets = [{"id": name} for name in inputs.DATASET_IDS]
        self.review = {}
        data = {"schema_version": 1, "created_utc": inputs.AUDIT_CREATED_UTC, "datasets": datasets, "failures": []}
        for key, path, document in (("data_audit", self.data, data), ("split_audit", self.split, {"splits": 40})):
            expected = (json.dumps(document, indent=2) + "\n").replace("\n", "\r\n").encode()
            digest = sha256(expected).hexdigest()
            self.review[key] = {"path": path.relative_to(self.root).as_posix(), "sha256": digest}
            self.review[key + "_sha256"] = digest
        self.enterContext(patch.object(inputs, "audit_dataset", side_effect=lambda ds, root: {"id": ds}))
        self.splits = self.enterContext(patch.object(inputs.review_split_inputs, "build_report",
                                                     return_value={"splits": 40}))

    def test_regenerates_only_two_aggregate_files_and_preserves_matching_originals(self):
        inputs._restore_audits(self.review, self.root)
        self.assertEqual(set(self.folder.iterdir()), {self.data, self.split})
        before = {p: p.stat().st_mtime_ns for p in (self.data, self.split)}
        inputs._restore_audits(self.review, self.root)
        for path in before:
            self.assertEqual(path.stat().st_mtime_ns, before[path])
        self.assertEqual(json.loads(self.split.read_bytes()), {"splits": 40})
        self.assertIn(b"\r\n", self.data.read_bytes())

    def test_bad_generated_split_hash_creates_neither_file(self):
        self.splits.return_value = {"splits": 39}
        with self.assertRaisesRegex(ValueError, "Regenerated split_audit"):
            inputs._restore_audits(self.review, self.root)
        self.assertFalse(self.folder.exists())

    def test_preserves_unexpected_original_and_does_not_create_counterpart(self):
        self.folder.mkdir(parents=True)
        self.split.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            inputs._restore_audits(self.review, self.root)
        self.assertFalse(self.data.exists())
        self.assertEqual(self.split.read_bytes(), b"other")

    def test_refuses_redirected_audit_or_inconsistent_signature(self):
        for field, changed in (("path", "paper/other.json"), ("sha256", "0" * 64)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Unexpected audit"):
                review = {**self.review, "data_audit": {**self.review["data_audit"], field: changed}}
                inputs._restore_audits(review, self.root)
        self.assertFalse(self.folder.exists())


class PreflightTests(unittest.TestCase):
    def test_summary_coverage_deduplicates_overlap_and_checks_attempt_directories(self):
        with TemporaryDirectory() as directory:
            store = Path(directory)
            for count in (1, 2):
                summary = {"purpose": "campaign", "manifest_id": "registered",
                           "runs": [{"node_id": str(i), "run_id": f"run{i}"} for i in range(count)]}
                filename = f"summary-{inputs.canonical_hash(summary)[:16]}.json"
                (store / filename).write_text(json.dumps(summary))
            (store / "run0").mkdir()
            with self.assertRaisesRegex(ValueError, "missing run directories"):
                inputs._campaign(store, "registered", 2)
            (store / "run1").mkdir()
            inputs._campaign(store, "registered", 2)
            with self.assertRaisesRegex(ValueError, "Unexpected campaign summary"):
                inputs._campaign(store, "different", 2)
            with self.assertRaisesRegex(ValueError, "expected 3"):
                inputs._campaign(store, "registered", 3)
            (store / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "active"):
                inputs._campaign(store, "registered", 2)

    def test_reports_private_dependencies_and_machine_mismatch_together(self):
        from scripts import legacy_bind, t3_fixture

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with (patch.object(inputs, "ROOT", root),
                  patch.object(legacy_bind, "ARCHIVE", root / "archive.zip"),
                  patch.object(t3_fixture.portable, "REFERENCE_STORE", root / "fixture"),
                  patch.object(inputs, "capture_provenance", return_value={"environment": {"machine_id": "other"}})):
                problems = "\n".join(inputs.preflight(root / "custom-campaign"))
            for name in ("data-audit.json", "split-audit.json", "archive.zip", "laptop A",
                         "track-l-v1", "track-l-recovery-v1", "custom-campaign", "fixture"):
                self.assertIn(name, problems)
            self.assertEqual(list(root.iterdir()), [])

    def test_preflight_and_blocked_raw_modes_never_launch_analyses(self):
        with (patch.object(inputs, "preflight") as check, patch.object(rebuild, "run") as run,
              patch.object(rebuild, "render_figures") as figures, redirect_stderr(StringIO()), redirect_stdout(StringIO())):
            check.return_value = []
            self.assertEqual(rebuild.main(["--preflight", "--from-results", "custom"]), 0)
            check.assert_called_once_with(Path("custom"))
            check.return_value = ["missing"]
            for argv in (["--preflight"], [], ["--recompute"]):
                self.assertEqual(rebuild.main(argv), 1)
            run.assert_not_called()
            figures.assert_not_called()

    def test_t1_setup_does_not_require_private_campaign_or_launch_other_analyses(self):
        with (patch.object(inputs, "prepare_t1") as prepare, patch.object(inputs, "preflight") as check,
              patch.object(rebuild, "run") as run):
            self.assertEqual(rebuild.main(["--prepare-t1"]), 0)
            prepare.assert_called_once_with(rebuild.TABLES)
            check.assert_not_called()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
