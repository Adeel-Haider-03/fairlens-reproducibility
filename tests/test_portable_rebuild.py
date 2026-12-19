"""The portable proof must come from a new, isolated, uncached analysis."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import portable_rebuild as rebuild
from scripts import portable_stage as worker


class PortableAnalysisTests(TestCase):
    def test_public_driver_rejects_an_incomplete_run_export_before_rendering(self):
        with patch.object(rebuild.paper.subprocess, "run") as command:
            command.return_value.returncode = 1
            with self.assertRaisesRegex(ValueError, "Public run verification failed"):
                rebuild.paper.check_public_runs()
            self.assertEqual(command.call_count, 1)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name).resolve()
        self.raw = self.work / "artifacts"
        self.out = self.work / "new"
        self.archive = self.work / "original.zip"
        self.schedule = worker.steps(self.raw, self.out / "tables")

    def test_schedule_is_uncached_and_exhaustive(self):
        self.assertEqual(len(self.schedule), 21)
        for key, args in self.schedule.items():
            self.assertNotIn("paper/tables", " ".join(args))
            self.assertEqual(args[args.index("--output-dir") + 1], str(self.out / "tables"))
            if "--prior-dir" in args:
                self.assertEqual(args[args.index("--prior-dir") + 1], str(self.out / "tables"))
            if "--from-results" in args:
                self.assertEqual(args[args.index("--from-results") + 1], str(self.raw / "campaign"))
            if args[0] in {"reproduce", "sensitivity_a", "experiment_b", "experiment_d",
                            "experiment_f", "experiment_p"}:
                self.assertIn("--recompute", args)
        self.assertEqual({k for k in self.schedule if k.startswith("c") and len(k) == 2},
                         {f"c{i}" for i in range(1, 8)})

    def test_scheduling_waits_for_every_required_stage(self):
        deps = rebuild.dependencies(self.schedule)
        self.assertTrue({f"c{i}" for i in range(1, 8)} <= deps["experiment_a_f1"])
        self.assertIn("experiment_p", deps["calibration_a"])
        finished = set()

        def simulate(key, *args):
            self.assertTrue(deps[key] <= finished)
            self.assertNotIn(key, finished)
            finished.add(key)

        with patch.object(rebuild, "run_stage", side_effect=simulate):
            rebuild.dispatch(self.raw, self.archive, self.out, 3)
        self.assertEqual(finished, set(self.schedule))

    def test_missing_prerequisite_cannot_be_silently_skipped(self):
        self.schedule.pop("experiment_b")
        with self.assertRaisesRegex(ValueError, "Missing analysis"):
            rebuild.dependencies(self.schedule)

    def test_store_redirect_is_checked_before_resolving_it_away(self):
        self.raw.mkdir()
        self.assertEqual(worker.artifact_directory(self.raw), self.raw.absolute())
        with patch.object(Path, "resolve", return_value=self.work / "other" / "artifacts"):
            with self.assertRaisesRegex(ValueError, "without redirects"):
                worker.artifact_directory(self.raw)

    def test_cannot_seed_output_or_write_into_saved_inputs(self):
        rebuild.check_destination(self.out, self.raw)
        self.out.mkdir()
        for path in (self.out, self.raw / "new", rebuild.ROOT / "paper/new"):
            with self.assertRaises(ValueError):
                rebuild.check_destination(path, self.raw)

    def test_historical_job_uses_only_read_only_adapter(self):
        with patch("scripts.historical_replay.replay_t2") as reporting:
            with patch.object(worker, "import_module", side_effect=AssertionError):
                worker.calculate("experiment_t2", self.raw, self.archive, self.out)
        reporting.assert_called_once_with(self.out, self.raw, self.archive)

    def test_supplement_renames_are_limited_to_evidence_references(self):
        self.out.mkdir()
        self.raw.mkdir()
        for i in range(5):
            (self.out / f"{i}.tsv").write_bytes(b"1\tfoo-current.json\n")
            (self.raw / f"{i}.tsv").write_bytes(b"1\tfoo-previous.json\n")
        links = {"foo-previous.json": "foo-current.json"}
        self.assertEqual(rebuild.check_supplement(self.out, self.raw, links), 0)
        (self.out / "3.tsv").write_bytes(b"2\tfoo-current.json\n")
        with self.assertRaisesRegex(ValueError, "Supplement differs"):
            rebuild.check_supplement(self.out, self.raw, links)

    def test_driver_writes_no_success_receipt_after_an_error(self):
        self.raw.mkdir()
        self.archive.touch()
        with (patch.object(rebuild, "preflight"), patch.object(rebuild, "inventory_digest"),
              patch.object(rebuild, "dispatch", side_effect=RuntimeError("failed analysis")),
              patch.object(rebuild, "finish") as finish, self.assertRaises(SystemExit)):
            rebuild.main(["--output", str(self.out), "--archive", str(self.archive),
                          "--artifacts", str(self.raw)])
        finish.assert_not_called()
        self.assertFalse((self.out / "verified.json").exists())
