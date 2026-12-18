"""Ensure the public derivative cannot silently become a new registration."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import reproduce_paper
from scripts import verify_analysis_snapshot as original
from scripts import verify_public_snapshot as public


class PublishedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        approval = "docs/phase2/analysis_plan_2026-12-04.json"
        self.report = json.loads((original.ROOT / approval).read_bytes())
        for name in [approval, public.PUBLIC_PATH, *self.report["analysis_files_sha256"]]:
            target = self.root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            copyfile(original.ROOT / name, target)

    def test_only_public_copy_passes_public_check_and_approval_is_preserved(self):
        before = deepcopy(self.report)
        self.assertEqual(public.check_public_files(self.report, self.root), public.PUBLIC_ZIP)
        self.assertEqual(self.report, before)
        self.assertNotEqual(self.report["snapshot"]["sha256"], public.PUBLIC_ZIP)
        with self.assertRaises(FileNotFoundError):
            public._strict_check(self.report, root=self.root)
        with ZipFile(self.root / public.PUBLIC_PATH) as archive:
            self.assertEqual(len(archive.namelist()), 11)
            self.assertEqual(archive.read("PLAN.md"), (self.root / "PLAN.md").read_bytes())
            self.assertIn(b"Reviewer correspondence has been withheld", archive.read("PLAN.md"))

    def test_rejects_changes_to_public_or_original_inputs(self):
        for name in ("PLAN.md", public.PUBLIC_PATH, "scripts/paired_statistics.py",
                     "scripts/verify_analysis_snapshot.py", "docs/phase2/analysis_plan_2026-12-04.json"):
            with self.subTest(name=name):
                path = self.root / name
                data = path.read_bytes()
                path.write_bytes(data + b" ")
                with self.assertRaises(ValueError):
                    public.check_public_files(self.report, self.root)
                path.write_bytes(data)
        self.report["snapshot"]["sha256"] = public.PUBLIC_ZIP
        with self.assertRaises(ValueError):
            public.check_public_files(self.report, self.root)

    def test_reporting_restores_the_registered_verifier_on_error(self):
        comparator = original.verify_analysis_snapshot
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with public.public_reporting() as result:
                self.assertEqual(result["verification_scope"], "public-redacted")
                self.assertEqual(result["files_verified"], 10)
                raise RuntimeError("interrupted")
        self.assertIs(original.verify_analysis_snapshot, comparator)

    def test_public_copy_refuses_an_original_rebuild(self):
        with patch.object(reproduce_paper, "ROOT", self.root), patch.object(reproduce_paper, "run") as launch:
            for args in ([], ["--recompute"]):
                with redirect_stderr(StringIO()) as log:
                    self.assertEqual(reproduce_paper.main(args), 1)
                self.assertIn("original protocol archive", log.getvalue())
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
