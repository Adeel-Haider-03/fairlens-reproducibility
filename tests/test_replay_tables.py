"""Boundary checks for the public aggregate replay and supplement."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import replay_tables, supplement


class ReplayTests(unittest.TestCase):
    def test_modified_or_duplicate_source_fails(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for body in (b"{}", b"[]"):
                name = hashlib.sha256(body).hexdigest()[:16]
                path = root / f"adult-b-{name}.json"
                path.write_bytes(body)
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                replay_tables.inventory(root)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "content changed"):
                replay_tables.inventory(root)

    def test_only_named_superseded_input_is_ignored(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "german-a-c1-rf-7013b505abb86eaa.json").write_bytes(b"old")
            self.assertEqual(replay_tables.inventory(root), {})
            with self.assertRaisesRegex(ValueError, "219 current reports"):
                replay_tables.replay(root, root / "out")

    def test_conditional_bounds_and_fixed_value(self):
        result = {"interval": None, "valid_only_interval": [0.1, 0.4],
                  "valid_replicates": 9800, "undefined_replicates": 200}
        views = {view: {"endpoints": {"k": result}} for view in ("fixed_test", "combined")}
        fields = dict(supplement._intervals(views, "k", True))
        self.assertEqual(fields["fixed_scope"], "single_value")
        self.assertIsNone(fields["fixed_low"])
        self.assertEqual(fields["combined_scope"], "valid_draws")
        self.assertEqual(fields["combined_low"], 0.1)
        self.assertEqual(fields["combined_undefined_replicates"], 200)
        result.update(valid_only_interval=None, valid_replicates=0, undefined_replicates=10000)
        missing = dict(supplement._intervals(views, "k", True))
        self.assertEqual(missing["fixed_scope"], "unavailable")
        self.assertEqual(missing["fixed_undefined_replicates"], 10000)
        other = dict(supplement._intervals(views, "other", False))
        self.assertEqual(other["combined_scope"], "outside_view")

    def test_short_export_rejected_and_existing_file_preserved(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "expected 2"):
                supplement._write(root, "demo.tsv", [{"k": 1}], 2)
            with self.assertRaises(FileExistsError):
                supplement._write(root, "demo.tsv", [{"k": 2}], 1)
            self.assertEqual((root / "demo.tsv").read_bytes(), b"k\n1\n")
