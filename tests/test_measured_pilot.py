"""Measurement contracts; mocked stage payloads never fit scientific models."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.campaign import dependency_closure
from scripts.run_measured_pilot import (
    ROOT, SOURCES, StageObserver, expected_attempts, main, measured_execution, read,
    select_cell, sha,
)


MANIFEST = ROOT / "data/prepared/campaign/manifest-0b2a403dd197c243.json"


@unittest.skipUnless(MANIFEST.is_file(), "Locally preserved bound campaign manifest required")
class BoundSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = read(MANIFEST)
        cls.nodes = {node["node_id"]: node for node in cls.manifest["nodes"]}

    def test_all_four_reference_cells_retain_overlap_predictions_and_dependencies(self):
        for dataset in ("german", "compas", "taiwan", "adult"):
            with self.subTest(dataset=dataset):
                targets, counts = select_cell(self.manifest, dataset, 0, "reference")
                self.assertEqual(len(targets), 72)
                self.assertEqual(counts, {"fit": 16, "postprocess_fit": 15, "prediction": 31, "policy": 10})
                self.assertEqual(targets, dependency_closure(self.manifest, targets))
                overlaps = [self.nodes[key] for key in targets if "P" in self.nodes[key]["experiments"]]
                self.assertTrue(overlaps)
                self.assertTrue(all(node["kind"] == "prediction" for node in overlaps))
                self.assertTrue(all(node["spec"]["prediction_seed"] == 3000 for node in overlaps))
                g_targets, _ = select_cell(self.manifest, dataset, 0, "g")
                self.assertTrue(set(g_targets) < set(targets))

    def test_three_g_repeats_have_complete_disjoint_attempts(self):
        all_run_ids = set()
        for dataset in ("german", "compas", "taiwan", "adult"):
            for repeat in (0, 1, 2):
                with self.subTest(dataset=dataset, repeat=repeat):
                    targets, counts = select_cell(self.manifest, dataset, repeat, "g")
                    self.assertEqual(len(targets), 61)
                    self.assertEqual(counts, {"fit": 16, "postprocess_fit": 12, "prediction": 28, "policy": 5})
                    attempts = expected_attempts(self.manifest, targets)
                    run_ids = {attempt["run_id"] for attempt in attempts.values()}
                    self.assertEqual(len(run_ids), 61)
                    self.assertTrue(run_ids.isdisjoint(all_run_ids))
                    all_run_ids.update(run_ids)
                    for key, attempt in attempts.items():
                        self.assertEqual(attempt["identity"]["context"]["repeat_id"], repeat)
                        self.assertEqual(attempt["identity"]["parent_ids"],
                                         [attempts[parent]["run_id"] for parent in self.nodes[key]["dependencies"]])
        self.assertEqual(len(all_run_ids), 732)

    def test_reference_repeat_and_changed_coverage_fail_closed(self):
        with self.assertRaises(ValueError):
            select_cell(self.manifest, "german", 1, "reference")
        with self.assertRaises(ValueError):
            select_cell(self.manifest, "unknown", 0, "g")
        with self.assertRaisesRegex(ValueError, "coverage changed"):
            select_cell({"nodes": []}, "german", 0, "g")

    def test_representative_cells_have_five_disjoint_main_recipe_parents(self):
        systems = {"ADB", "EG-LR", "EG-RF", "B-TabNet", "RW-TabNet"}
        seen = set()
        for dataset in ("adult", "compas", "german", "taiwan"):
            for seed in (1001, 1002):
                with self.subTest(dataset=dataset, seed=seed):
                    targets, counts = select_cell(self.manifest, dataset, 0, "representative", seed)
                    self.assertEqual(counts, {"fit": 5})
                    self.assertEqual({self.nodes[key]["spec"]["system"] for key in targets}, systems)
                    self.assertTrue(seen.isdisjoint(targets))
                    seen.update(targets)
                    for key in targets:
                        node = self.nodes[key]
                        context = node["context"]
                        self.assertEqual((context["dataset"], context["training_seed"], context["repeat_id"]),
                                         (dataset, seed, 0))
                        self.assertTrue(context["split_path"].endswith("/s0.json"))
                        self.assertEqual(context["encoding"], "onehot")
                        self.assertIs(context["include_protected"], True)
                        self.assertEqual(node["dependencies"], [])
                        self.assertIn("A", node["experiments"])
                        if node["spec"]["system"] == "ADB":
                            recipe = node["spec"]["recipe"]
                            self.assertEqual((recipe["sampling"], recipe["num_epochs"], recipe["adversary_loss_weight"]),
                                             ("original_rows", 50, .1))
        self.assertEqual(len(seen), 40)

    def test_representative_cell_rejects_duplicate_arm_even_with_five_fits(self):
        targets, _ = select_cell(self.manifest, "german", 0, "representative", 1001)
        reviewed = [self.nodes[key] for key in targets]
        eg_lr = next(node for node in reviewed if node["spec"]["system"] == "EG-LR")
        changed = [node for node in reviewed if node["spec"]["system"] != "EG-RF"]
        changed.append({**eg_lr, "node_id": "duplicate-eg-lr"})
        with self.assertRaises(ValueError):
            select_cell({"nodes": changed}, "german", 0, "representative", 1001)

    def test_cli_defaults_to_inspection_for_explicit_representative_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            gates = folder/"gates.json"
            gates.write_text("{}", encoding="utf-8")
            args = ["run_measured_pilot", "--manifest", str(MANIFEST), "--gates", str(gates),
                    "--store", str(folder/"store"), "--measurements", str(folder/"measurements"),
                    "--dataset", "german", "--scope", "representative", "--training-seed", "1001"]
            output = StringIO()
            with patch("sys.argv", args), redirect_stdout(output), \
                 patch("scripts.run_measured_pilot.read", return_value=self.manifest), \
                 patch("scripts.run_measured_pilot.subprocess.run") as worker:
                self.assertEqual(main(), 0)
            self.assertEqual(json.loads(output.getvalue())["counts"], {"fit": 5})
            self.assertFalse(json.loads(output.getvalue())["execute"])
            self.assertEqual(set(folder.iterdir()), {gates})
            worker.assert_not_called()


class PilotSeedScopeTests(unittest.TestCase):
    def test_seed_and_repeat_cannot_expand_pilot_scope(self):
        for scope, repeat, seed, message in (
                ("representative", 0, 1000, "training seed"), ("representative", 0, 1003, "training seed"),
                ("representative", 1, 1001, "repeat"), ("g", 1, 1002, "training seed"),
                ("reference", 0, 1001, "training seed")):
            with self.subTest(scope=scope, repeat=repeat, seed=seed), self.assertRaisesRegex(ValueError, message):
                select_cell({"nodes": []}, "german", repeat, scope, seed)


class StageObserverTests(unittest.TestCase):
    def test_partial_reads_and_unobserved_stages_never_invent_memory(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Path(temp)
            observer = StageObserver(store, {"one": {"run_id": "a"}, "two": {"run_id": "b"}})
            observer.sample({"resident_bytes": 100}, 0.)
            self.assertEqual(observer.samples, {})
            (store / "a").mkdir()
            status = store / "a" / "status.json"
            status.write_text('{"status":', encoding="utf-8")
            observer.sample({"resident_bytes": 150}, .1)
            self.assertEqual(observer.transient_reads, 1)
            self.assertEqual(observer.samples, {})
            status.write_text('{"status":"running"}', encoding="utf-8")
            observer.sample({"resident_bytes": 200}, .2)
            observer.sample({"resident_bytes": 175}, .3)
            status.write_text('{"status":"success"}', encoding="utf-8")
            (store / "b").mkdir()
            (store / "b" / "status.json").write_text('{"status":"failed"}', encoding="utf-8")
            observer.sample({"resident_bytes": 999}, .4)
            self.assertEqual(observer.pending, {})
            self.assertNotIn("two", observer.samples)
            self.assertEqual(observer.samples["one"], {"sample_count": 2,
                "sampled_peak_process_resident_bytes": 200,
                "first_observed_offset_seconds": .2, "last_observed_offset_seconds": .3})


class FakeMonitor:
    last = None

    def __init__(self, interval):
        self.callback = None
        type(self).last = self

    def start(self):
        self.thread = object()
        return self

    def stop(self):
        return {"status": "passed", "scope": "synthetic resource fixture"}


class MeasuredExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.store = self.folder / "store"
        context = {"dataset": "german", "repeat_id": 0}
        spec = {"system": "B-LR", "split_seed": 2000, "training_seed": 1000,
                "repeat_id": 0, "encoding": "onehot", "include_protected": True}
        fit = {"node_id": "fit", "kind": "fit", "spec": spec, "context": context,
               "scientific_id": "fit-science", "dependencies": [], "blocked_by": []}
        prediction = {"node_id": "predict", "kind": "prediction", "spec": {"prediction_seed": 3000},
                      "context": context, "scientific_id": "predict-science", "dependencies": ["fit"], "blocked_by": []}
        self.manifest = {"nodes": [fit, prediction], "manifest_id": "fixture-manifest", "registry_sha256": "fixture-registry",
                         "environment_id": "fixture-environment", "provenance_id": "fixture-provenance",
                         "provenance": {"code_and_config_sha256": {"fixture.py": "fixture-sha"}}}
        self.manifest_path = self.folder / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        self.gates_path = self.folder / "gates.json"
        self.gates_path.write_text("{}", encoding="utf-8")
        self.targets, self.counts = ["fit", "predict"], {"fit": 1, "prediction": 1}
        self.request = {"sample_interval_seconds": .2,
            "measurement_sources_sha256": {relative: sha(ROOT / relative) for relative in SOURCES},
            "manifest_path": str(self.manifest_path), "manifest_sha256": sha(self.manifest_path),
            "gate_path": str(self.gates_path), "gates_sha256": sha(self.gates_path),
            "dataset": "german", "repeat_id": 0, "scope": "g", "training_seed": 1000, "targets": self.targets,
            "counts": self.counts, "store_path": str(self.store)}

    def tearDown(self):
        self.temp.cleanup()

    def measured(self, monitor=FakeMonitor):
        with patch("scripts.resource_monitor.ResourceMonitor", monitor), \
             patch("scripts.run_measured_pilot.select_cell", return_value=(self.targets, self.counts)):
            return measured_execution(self.request)

    def test_closed_gates_fit_nothing_and_create_no_scientific_store(self):
        with patch("research.campaign.verify_manifest"), \
             patch("research.campaign_stages.execute_stage") as stage:
            report = self.measured()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["error"]["type"], "GateError")
        self.assertEqual(report["stages"], [])
        stage.assert_not_called()
        self.assertFalse(self.store.exists())

    def test_native_monitor_start_failure_is_retained_without_execution(self):
        class UnavailableMonitor(FakeMonitor):
            def start(self):
                raise OSError("native process counters unavailable")
        with patch("research.campaign.execute") as executor:
            report = self.measured(UnavailableMonitor)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["error"]["type"], "OSError")
        self.assertIn("native process counters", report["error"]["message"])
        self.assertIn("did not start", report["measurement_error"]["message"])
        self.assertNotIn("resources", report)
        self.assertFalse(self.store.exists())
        executor.assert_not_called()

    def test_fresh_and_resumed_artifacts_are_distinguished_without_refitting(self):
        calls = []
        def payload(node, dependencies, root):
            calls.append(node["node_id"])
            if node["node_id"] == "fit":
                FakeMonitor.last.callback({"resident_bytes": 123456}, 1.)
            return {"resolved_params": {}, "diagnostics": {}, "predictions": {"sample": [1, 2]}, "metrics": {}}
        with patch("research.campaign.verify_manifest"), \
             patch("research.campaign.gate_blockers", return_value=[]), \
             patch("research.campaign_stages.execute_stage", side_effect=payload):
            first = self.measured()
            before = {p.relative_to(self.store).as_posix(): (sha(p), p.stat().st_mtime_ns)
                      for p in self.store.rglob("*") if p.is_file()}
            second = self.measured()
            after = {p.relative_to(self.store).as_posix(): (sha(p), p.stat().st_mtime_ns)
                     for p in self.store.rglob("*") if p.is_file()}
        self.assertEqual(first["status"], "measured", first.get("error"))
        self.assertEqual(second["status"], "measured", second.get("error"))
        self.assertEqual(calls, ["fit", "predict"])
        self.assertEqual(before, after)
        self.assertTrue(all(stage["execution"] == "new" for stage in first["stages"]))
        self.assertTrue(all(stage["execution"] == "reused" for stage in second["stages"]))
        self.assertEqual(first["stages"][0]["resource_samples"]["sampled_peak_process_resident_bytes"], 123456)
        self.assertIsNone(first["stages"][1]["resource_samples"])
        self.assertTrue(all(stage["resource_samples"] is None for stage in second["stages"]))
        self.assertEqual([stage["saved_stage_elapsed_seconds"] for stage in first["stages"]],
                         [stage["saved_stage_elapsed_seconds"] for stage in second["stages"]])
        self.assertGreater(first["store_after"]["logical_bytes"], 0)

    def test_mutated_request_evidence_is_rejected_before_executor(self):
        self.gates_path.write_text('{"changed":true}', encoding="utf-8")
        with patch("research.campaign.execute") as executor:
            report = self.measured()
        self.assertEqual(report["status"], "failed")
        self.assertIn("ledger changed", report["error"]["message"])
        executor.assert_not_called()
        self.assertFalse(self.store.exists())

    def test_worker_reselects_explicit_seed_before_execution(self):
        self.request.update(scope="representative", training_seed=1002)
        def reselect(manifest, dataset, repeat_id, scope, training_seed):
            self.assertEqual((dataset, repeat_id, scope, training_seed), ("german", 0, "representative", 1002))
            return ["other"], {"fit": 1}
        with patch("scripts.resource_monitor.ResourceMonitor", FakeMonitor), \
             patch("scripts.run_measured_pilot.select_cell", side_effect=reselect), \
             patch("research.campaign.execute") as executor:
            report = measured_execution(self.request)
        self.assertEqual(report["status"], "failed")
        self.assertIn("selection differs", report["error"]["message"])
        executor.assert_not_called()
        self.assertFalse(self.store.exists())


if __name__ == "__main__":
    unittest.main()
