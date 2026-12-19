"""The paper rebuild runs every table module in dependency order and compares strictly."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import reproduce_paper as rebuild


class ReproducePaperTests(unittest.TestCase):
    def test_compare_reports_missing_extra_and_changed_files(self):
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            new, old = Path(a), Path(b)
            for name, text in {"same.md": "x", "changed.tsv": "1", "extra.json": "{}"}.items():
                (new / name).write_text(text)
            for name, text in {"same.md": "x", "changed.tsv": "2", "gone.md": "y", "old.json": "{}"}.items():
                (old / name).write_text(text)
            problems, matched = rebuild.compare(new, old, allowed_missing={"old.json"})
        self.assertEqual(matched, 2)
        self.assertEqual(problems, ["missing from rebuild: gone.md", "not in paper/: extra.json",
                                    "differs: changed.tsv"])

    @staticmethod
    def _report(folder, stem, payload, code):
        data = json.dumps({**payload, "report_code_sha256": {"scripts/x.py": code}}).encode()
        name = f"{stem}-{hashlib.sha256(data).hexdigest()[:16]}.json"
        (folder / name).write_bytes(data)
        (folder / f"{stem}.md").write_text(f"# {stem}\n\n[evidence]({name})\n")
        return name, hashlib.sha256(data).hexdigest()

    def _tree(self, folder, code, value=1):
        a, a_sha = self._report(folder, "adult-a-c1-lr", {"ba": value}, code)
        self._report(folder, "adult-a-f1", {"source": {"file": a, "sha256": a_sha}}, code)
        (folder / "notes.tsv").write_text("x\t1\n")
        return a

    def test_content_compare_accepts_a_changed_code_fingerprint_only(self):
        with TemporaryDirectory() as x, TemporaryDirectory() as y:
            new, old = Path(x), Path(y)
            self._tree(old, "old")
            superseded, _ = self._report(old, "adult-a-c1-lr", {"ba": 0}, "older")
            self._tree(old, "old")  # relink the md to the current report
            stale = self._tree(new, "old")  # seeded cache copy, later replaced
            self._tree(new, "new")
            self.assertTrue((new / stale).exists())
            problems, identical, fingerprint_only = rebuild.compare_content(new, old, {superseded})
        self.assertEqual(problems, [])
        self.assertEqual((identical, fingerprint_only), (1, 4))

    def test_content_compare_rejects_a_changed_result(self):
        with TemporaryDirectory() as x, TemporaryDirectory() as y:
            new, old = Path(x), Path(y)
            name = self._tree(old, "old")
            self._tree(new, "new", value=2)
            problems, _, _ = rebuild.compare_content(new, old)
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith(f"differs: {name} (rebuilt as adult-a-c1-lr-"))

    def test_content_compare_rejects_identical_report_with_stale_link(self):
        with TemporaryDirectory() as x, TemporaryDirectory() as y:
            new, old = Path(x), Path(y)
            self._tree(old, "old")
            self._tree(new, "old")
            self._report(new, "adult-a-c1-lr", {"ba": 1}, "updated")
            problems, _, _ = rebuild.compare_content(new, old)
        self.assertTrue(any(p.startswith("differs: adult-a-f1-") for p in problems))

    def test_content_compare_rejects_boolean_substituted_for_number(self):
        with TemporaryDirectory() as x, TemporaryDirectory() as y:
            new, old = Path(x), Path(y)
            self._tree(old, "old", value=1)
            self._tree(new, "new", value=True)
            problems, _, _ = rebuild.compare_content(new, old)
        self.assertTrue(any(p.startswith("differs: adult-a-c1-lr-") for p in problems))

    def test_steps_cover_every_table_module_in_dependency_order(self):
        steps = rebuild.table_steps(Path("results"), Path("out"), recompute=False)
        names = [step[0] for step in steps]
        self.assertEqual(names.count("reproduce"), 7)
        for module in ("experiment_t1", "experiment_t2", "reliability_a", "calibration_a", "sensitivity_a",
                       "experiment_a_f1", "experiment_b", "d21", "experiment_c", "experiment_d",
                       "experiment_f", "experiment_p", "experiment_t5", "experiment_t3"):
            self.assertIn(module, names)
        first = {n: names.index(n) for n in names}
        last = {n: max(i for i, m in enumerate(names) if m == n) for n in names}
        for module, inputs in rebuild.DEPENDS.items():
            for source in inputs:
                self.assertGreater(first[module], last[source], f"{module} must follow {source}")
        reads_prior = {step[0] for step in steps if "--prior-dir" in step}
        self.assertEqual(reads_prior, set(rebuild.DEPENDS))
        self.assertTrue(all("--recompute" not in step for step in steps))

    def test_recompute_reaches_every_module_that_caches_bootstraps(self):
        steps = rebuild.table_steps(Path("results"), Path("out"), recompute=True)
        flagged = {step[0] for step in steps if "--recompute" in step}
        self.assertEqual(flagged, {"reproduce", "sensitivity_a", "experiment_b", "experiment_d",
                                   "experiment_f", "experiment_p"})

    def test_keep_refuses_paper_folder(self):
        with self.assertRaises(SystemExit):
            rebuild.main(["--aggregate", "--keep", str(rebuild.ROOT / "paper/rebuilt")])


if __name__ == "__main__":
    unittest.main()
