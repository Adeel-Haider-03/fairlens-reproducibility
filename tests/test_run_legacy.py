"""Exercise historical launch, interruption, lineage, corruption and resume without any predictor fits."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.artifacts import ArtifactIntegrityError, ArtifactStore, canonical_hash
from research.run import configure_cpu
from scripts import legacy_attempts, run_legacy as runner
from scripts.pilot_tree_memory import SCOPE
from scripts.run_measured_pilot import read, sha, write_new
from tests.test_legacy_stage_audit import _fixture


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def test_measurement_and_seed_batches_close_d18_dependencies_and_keep_aliases_shared(self):
        tasks = runner.ordered(read(runner.BINDINGS)["tasks"])
        for seed, measure, count, fits in [(None, True, 4, 10), (None, False, 600, 1760),
                                           *((s, False, 120, 352) for s in runner.SEEDS)]:
            selected = runner.selection(tasks, SimpleNamespace(measure=measure, seed=seed))
            self.assertEqual(len(selected), len({t["node_id"] for t in selected}))
            self.assertEqual(len(selected), count)
            self.assertEqual(sum(1 if t["rung"] == "d18" else 3 for t in selected), fits)
            seen = set()
            for t in selected:
                if t["rung"] == "d18":
                    self.assertIn(t["comparator_task_id"], seen)
                seen.add(t["node_id"])
        self.assertEqual(sum(len(t["rungs"]) for t in tasks), 640)

    def test_wrong_machine_fails_even_on_verify_or_resume(self):
        with (patch.object(runner, "capture_provenance", return_value={"environment": {"machine_id": "B"}}),
              patch.object(runner.legacy_bind, "build_report") as rebuild, patch.object(runner, "run") as execute):
            for argv in (["--verify"], ["--execute", "--all"], ["--verify-pilots"]):
                self.assertEqual(runner.main(argv), 1)
            rebuild.assert_not_called()
            execute.assert_not_called()

    def test_cli_requires_explicit_execution_and_batch(self):
        with patch.object(runner, "admit", return_value=({}, [])), patch.object(runner, "run", return_value={}) as run:
            with self.assertRaises(SystemExit):
                runner.main(["--execute"])
            run.assert_not_called()
            self.assertEqual(runner.main(["--all"]), 0)
            self.assertFalse(run.call_args.kwargs["execute"])
            with self.assertRaises(SystemExit):
                runner.main(["--verify", "--execute", "--measure"])


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = {rung: _fixture(d18=rung == "d18") for rung in ("historical", "d18")}
        cls.tasks = [{**t, **cls.fixtures[t["rung"]][0]} for t in read(runner.BINDINGS)["tasks"]
                     if t["dataset"] == "adult" and t["family"] == "RF" and t["legacy_seed"] == 44
                     and t["rung"] in cls.fixtures]
        cls.session = {"runner_sha256": runner._sources(), "provenance_id": "fixture"}

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "historical"
        self.enterContext(redirect_stdout(StringIO()))
        # Only substitute the input boundary and the expensive fits. Exercise
        # the real stage audits, metrics, NPZ round trip, chain and checksums.
        def prepare(task, _archive):
            return self.fixtures[task["rung"]][1]
        self.enterContext(patch.object(runner, "prepare_task", side_effect=prepare))
        self.enterContext(patch.object(legacy_attempts, "prepare_task", side_effect=prepare))
        self.enterContext(patch("scripts.legacy_results.audit_inputs"))
        self.adapter = self.enterContext(patch.object(legacy_attempts, "run_task", side_effect=self.payload))
        monitor = self.enterContext(patch.object(legacy_attempts, "ProcessTreeMonitor"))
        monitor.return_value.__enter__.return_value.summary.return_value = {
            "scope": SCOPE,
            "worker_pid": 123, "adb_child_pid": None, "polls": 2, "failed_polls": 2,
            "unreadable_branches": 0, "interval_seconds": .5, "max_poll_gap_seconds": .1,
            "worker_tree_peak": None, "adb_tree_peak": None}

    def payload(self, task, _prepared):
        return self.fixtures[task["rung"]][2:]

    def batch(self, **kwargs):
        return runner.run(self.session, self.tasks, self.tasks, root=self.root, **kwargs)

    def paths(self):
        return {read(p / "config.json")["task"]["rung"]: p for p in self.root.iterdir()}

    def test_verified_d18_lineage_and_repeated_execution_are_read_only(self):
        empty = self.batch()
        self.assertEqual(empty["outstanding_predictor_requests"], 4)
        self.assertFalse(self.root.exists())
        first = self.batch(execute=True)
        self.assertEqual(first["new_predictor_attempts"], 4)
        self.assertEqual(first["raw_ceo_statuses"], {"success": 3})
        paths = self.paths()
        parent, d18 = paths["historical"], paths["d18"]
        outputs = read(parent / "outputs.json")
        self.assertEqual(outputs["historical_guard"]["source_artifact_id"], outputs["ceo_fnr"]["source_artifact_id"])
        self.assertEqual(read(d18 / "config.json")["comparator"],
                         {"attempt_id": parent.name, "run_id": outputs["baseline"]["run_id"], "status": "success",
                          "artifact_id": outputs["baseline"]["source_artifact_id"]})
        before = {p: sha(p) for p in self.root.glob("*/*")}
        again = self.batch(execute=True)
        self.assertEqual(again["new_predictor_attempts"], 0)
        self.assertEqual(first["costs"], again["costs"])
        self.assertEqual(self.adapter.call_count, 2)
        self.assertEqual(before, {p: sha(p) for p in self.root.glob("*/*")})

    def test_a_failed_predictor_is_terminal_and_never_silently_retried(self):
        failed = _fixture(fail="adb")
        self.adapter.side_effect = [failed[2:], self.fixtures["d18"][2:]]
        result = self.batch(execute=True)
        self.assertEqual(result["stage_statuses"], {"success": 3, "failed": 1, "blocked": 4})
        self.assertEqual(result["raw_ceo_statuses"], {"blocked": 3})
        outputs = read(self.paths()["historical"] / "outputs.json")
        for name in ("ceo_fnr", "historical_guard"):
            self.assertEqual(outputs[name]["failure_ids"], [outputs["adb"]["run_id"]])
        self.assertEqual(self.batch(execute=True)["new_tasks"], 0)

    def test_rejects_corruption_even_if_metric_file_is_rehashed(self):
        self.batch(execute=True)
        folder = self.paths()["historical"]
        metrics = folder / "metrics.json"
        metrics.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ArtifactIntegrityError, "checksum"):
            self.batch(execute=True)
        status = read(folder / "status.json")
        status["checksums"]["metrics.json"] = sha(metrics)
        (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")
        (folder / "status.sha256").write_text(sha(folder / "status.json"), encoding="ascii")
        with self.assertRaisesRegex(ValueError, "metrics replay"):
            self.batch(execute=True)
        self.assertEqual(self.adapter.call_count, 2)

    def test_rejects_lease_and_changed_execution_sources(self):
        self.root.mkdir()
        with runner._lease(ArtifactStore(self.root)), self.assertRaisesRegex(RuntimeError, "lease"):
            self.batch(execute=True)
        with patch.object(runner, "_sources", return_value={}), self.assertRaisesRegex(ValueError, "Runner changed"):
            self.batch(execute=True)
        self.adapter.assert_not_called()

    def test_interrupted_pair_requires_an_explicit_retry_and_preserves_original(self):
        self.adapter.side_effect = [self.fixtures["historical"][2:], KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.batch(execute=True)
        original = self.paths()["d18"]
        evidence = original / "failure.json"
        self.assertEqual(read(evidence)["diagnostics"]["failure_class"], "infrastructure")
        before = {p: sha(p) for p in original.iterdir()}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.batch(execute=True)
        self.adapter.side_effect = self.payload
        retry = {"previous_run_id": original.name, "interrupted": False, "reason": "driver interrupted",
                 "evidence_path": str(evidence), "evidence_sha256": sha(evidence)}
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.batch(execute=True, retry={**retry, "evidence_sha256": "0" * 64})
        resumed = self.batch(execute=True, retry=retry)
        self.assertEqual((resumed["new_tasks"], resumed["new_predictor_attempts"]), (1, 1))
        self.assertEqual(self.batch(execute=True)["new_tasks"], 0)
        self.assertEqual(len(list(self.root.iterdir())), 3)
        self.assertEqual(before, {p: sha(p) for p in original.iterdir()})
        with self.assertRaisesRegex(ValueError, "latest"):
            self.batch(execute=True, retry=retry)

    def test_hard_stop_requires_stopped_process_evidence_and_snapshot_stays_bound(self):
        store = ArtifactStore(self.root)
        config = legacy_attempts.identity(self.session, self.tasks[0], {})
        prior = store.start(config)
        self.assertEqual(prior.name, canonical_hash(config))
        with self.assertRaisesRegex(ArtifactIntegrityError, "Incomplete"):
            self.batch(execute=True)
        evidence = self.root.parent / "stopped.json"
        write_new(evidence, {"previous_run_id": prior.name, "process_confirmed_stopped": True})
        directive = {"previous_run_id": prior.name, "interrupted": True, "reason": "power lost",
                     "evidence_path": str(evidence), "evidence_sha256": sha(evidence)}
        self.assertEqual(self.batch(execute=True, retry=directive)["new_tasks"], 2)
        self.assertEqual(self.batch()["verified_tasks"], 2)
        (prior / "late.txt").touch()
        with self.assertRaisesRegex(ValueError, "retry evidence"):
            self.batch()


@unittest.skipUnless(os.name == "nt" and runner.legacy_bind.ARCHIVE.is_file()
                     and (runner.ROOT / "artifacts/phase2-legacy-adult-rf42").is_dir(), "Laptop A pilots")
class PilotCheckpointTests(unittest.TestCase):
    def test_actual_adult_pair_survives_interruption_and_fresh_replay_without_training(self):
        """Use the pilot files as read-only fixtures for the real store and Windows resource probe."""
        import numpy as np
        inventory = read(runner.BINDINGS)
        pair = [t for t in inventory["tasks"] if t["dataset"] == "adult" and t["legacy_seed"] == 42
                and t["family"] == "RF" and t["rung"] in ("historical", "d18")]
        session = {"runner_sha256": runner._sources(), "provenance_id": inventory["context"]["provenance_id"]}
        pilot = runner.ROOT / "artifacts/phase2-legacy-adult-rf42"

        def recorded(task, prepared):
            folder = pilot / task["rung"]
            with np.load(folder / "predictions.npz", allow_pickle=False) as data:
                return read(folder / "stages.json"), dict(data)

        with (TemporaryDirectory() as tmp, patch.dict(os.environ, LOKY_MAX_CPU_COUNT="6"),
              patch.object(legacy_attempts, "run_task") as adapter, redirect_stdout(StringIO())):
            configure_cpu(6)
            root = Path(tmp).resolve() / "pilot"
            adapter.side_effect = [recorded(pair[0], None), KeyboardInterrupt()]
            with self.assertRaises(KeyboardInterrupt):
                runner.run(session, pair, pair, execute=True, root=root)
            evidence, = root.glob("*/failure.json")
            directive = {"previous_run_id": evidence.parent.name, "reason": "simulated interruption",
                         "interrupted": False, "evidence_path": str(evidence), "evidence_sha256": sha(evidence)}
            adapter.side_effect = recorded
            result = runner.run(session, pair, pair, execute=True, retry=directive, root=root)
            self.assertEqual(result["new_tasks"], 1)
            adapter.reset_mock()
            replay = runner.run(session, pair, pair, root=root)
            adapter.assert_not_called()
            self.assertEqual(replay["verified_tasks"], 2)
            self.assertEqual(result["costs"], replay["costs"])
            for file in root.glob("*/metrics.json"):
                rung = read(file.parent / "config.json")["task"]["rung"]
                self.assertEqual(read(file), read(pilot / rung / "metrics.json"))


if __name__ == "__main__":
    unittest.main()
