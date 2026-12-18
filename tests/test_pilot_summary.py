"""Read-only measurement accounting fixtures; no scientific fitting."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from research.artifacts import ArtifactIntegrityError, ArtifactStore, canonical_hash
from research.registry import recipe
from scripts.resource_monitor import logical_storage
from scripts.run_measured_pilot import ROOT, SOURCES, expected_attempts, read, sha, write_new
from scripts.summarize_measured_pilot import _representative_timings, summarize_measurements


LEGACY_ARCHIVE = ROOT / "artifacts/source-snapshots/reference-ad86ad3675c4e2de.zip"
LEGACY_WRAPPER = {
    "scripts/run_measured_pilot.py": "778af254af94baf374f65a5998b437e38557da5c948be2077de3e5c82d562b78",
    "scripts/resource_monitor.py": "17c705e156cab2b260800e4850a014ae66b9e86673b6c968201f83b08bdfe5fd",
}


class PilotSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.store = ArtifactStore(self.folder/"store")
        context = {"dataset": "german", "repeat_id": 0, "training_seed": 1000}
        fit = {"node_id": "fit", "kind": "fit", "spec": {"system": "EG-LR", "recipe": recipe("EG-LR")},
               "experiments": ["A", "B", "G"], "context": context,
               "scientific_id": "fit-science", "dependencies": []}
        prediction = {"node_id": "prediction", "kind": "prediction", "spec": {"prediction_seed": 3000},
                      "experiments": ["A", "B", "G"], "context": context,
                      "scientific_id": "prediction-science", "dependencies": ["fit"]}
        self.manifest = {"nodes": [fit, prediction], "manifest_id": "manifest", "registry_sha256": "registry",
                         "environment_id": "environment", "provenance_id": "provenance",
                         "provenance": {"code_and_config_sha256": {"fixture.py": "fixture-hash"}}}
        self.manifest_path = self.folder/"manifest.json"
        write_new(self.manifest_path, self.manifest)
        self.gates_path = self.folder/"gates.json"
        write_new(self.gates_path, {})
        self.targets, self.counts = ["fit", "prediction"], {"fit": 1, "prediction": 1}
        attempts = expected_attempts(self.manifest, self.targets)
        self.records = []
        for key in self.targets:
            path = self.store.start(attempts[key]["identity"])
            status = self.store.complete(path, resolved_params={},
                diagnostics={"internal_fit_count": 23, "internal_dummy_fit_count": 2, "iterations": 5},
                predictions={"fixture": [1, 2]}, metrics={}, elapsed_seconds=1.25 if key == "fit" else .25)
            self.records.append({"node_id": key, **status})
        self.summary = {"schema_version": 1, "purpose": "pilot", "manifest_id": "manifest",
                        "gates_sha256": sha(self.gates_path), "requested": self.targets, "runs": self.records}
        self.summary_path = self.store.root/f"summary-{canonical_hash(self.summary)[:16]}.json"
        write_new(self.summary_path, self.summary)
        self.first = self.measurement("first")

    def tearDown(self):
        self.temp.cleanup()

    def measurement(self, name, execution="new"):
        folder = self.folder/name
        folder.mkdir()
        request = {"dataset": "german", "repeat_id": 0, "scope": "reference", "training_seed": 1000,
            "manifest_path": str(self.manifest_path), "manifest_sha256": sha(self.manifest_path),
            "gate_path": str(self.gates_path), "gates_sha256": sha(self.gates_path),
            "store_path": str(self.store.root), "targets": self.targets, "counts": self.counts,
            "measurement_sources_sha256": {relative: sha(ROOT/relative) for relative in SOURCES},
            "execution_mode": "pilot", "threads": 6}
        report = {"schema_version": 1, "kind": "measured_pilot_cell", "status": "measured", "request": request,
            **{key: self.manifest[key] for key in ("manifest_id", "environment_id", "registry_sha256")},
            "code_and_config_sha256": self.manifest["provenance"]["code_and_config_sha256"],
            "summary": {"path": str(self.summary_path), "sha256": sha(self.summary_path)}, "stages": [],
            "scientific_outcomes": {"success": 2},
            "resources": {"schema_version": 1, "status": "passed", "errors": [], "elapsed_seconds": 9.,
                "cpu_seconds": 2., "max_sample_gap_seconds": .3, "sample_count": 40,
                "native_lifetime_peak_resident_bytes": 10_000, "native_lifetime_peak_private_commit_bytes": 20_000,
                "sampled_interval_peak_resident_bytes": 9_000,
                "baseline": {"pid": 123, "creation_filetime_100ns": str(len(list(self.folder.iterdir()))),
                    "resident_bytes": 1_000, "cpu_seconds": 1.,
                    "native_lifetime_peak_resident_bytes": 4_000, "native_lifetime_peak_private_commit_bytes": 12_000},
                "final": {"pid": 123, "creation_filetime_100ns": str(len(list(self.folder.iterdir()))),
                    "resident_bytes": 5_000, "cpu_seconds": 3.,
                    "native_lifetime_peak_resident_bytes": 10_000, "native_lifetime_peak_private_commit_bytes": 20_000},
                "host_before": {}, "host_after": {}}}
        for saved, node in zip(self.records, self.manifest["nodes"]):
            path = Path(saved["path"])
            report["stages"].append({"node_id": saved["node_id"], "run_id": saved["run_id"], "kind": node["kind"],
                "status": "success", "execution": execution, "saved_stage_elapsed_seconds": saved["elapsed_seconds"],
                "status_sha256": sha(path/"status.json"), "storage": logical_storage(path),
                "resource_samples": None, "failure_class": None})
        write_new(folder/"request.json", request)
        write_new(folder/"measurement.json", report)
        (folder/"worker.log").write_text("fixture worker\n", encoding="utf-8")
        self.refresh_exit(folder)
        return folder

    def refresh_exit(self, folder):
        exit_record = {"returncode": 0, "controller_elapsed_seconds": 10.,
            "request_sha256": sha(folder/"request.json"), "measurement_sha256": sha(folder/"measurement.json"),
            "worker_log_sha256": sha(folder/"worker.log")}
        (folder/"exit.json").write_text(json.dumps(exit_record), encoding="utf-8")

    def alter_report(self, mutate):
        report = read(self.first/"measurement.json")
        mutate(report)
        (self.first/"measurement.json").write_text(json.dumps(report), encoding="utf-8")
        self.refresh_exit(self.first)

    def rewrite_request(self, request):
        (self.first/"request.json").write_text(json.dumps(request), encoding="utf-8")
        self.alter_report(lambda report: report.update(request=request))

    def summarize(self, folders=None):
        with patch("scripts.summarize_measured_pilot.verify_manifest"), \
             patch("scripts.summarize_measured_pilot.select_cell", return_value=(self.targets, self.counts)):
            return summarize_measurements(self.manifest_path, folders or [self.first])

    def test_verified_resource_totals_remain_incomplete_and_read_only(self):
        before = {p.relative_to(self.folder).as_posix(): (sha(p), p.stat().st_mtime_ns)
                  for p in self.folder.rglob("*") if p.is_file()}
        report = self.summarize()
        after = {p.relative_to(self.folder).as_posix(): (sha(p), p.stat().st_mtime_ns)
                 for p in self.folder.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["totals"]["new_stage_elapsed_seconds"], 1.5)
        self.assertEqual(report["totals"]["new_parent_elapsed_seconds"], 1.25)
        self.assertEqual(report["totals"]["new_eg_internal_fit_count"], 23)
        self.assertEqual(report["totals"]["new_eg_attempts_with_unknown_internal_fit_count"], 0)
        self.assertEqual(report["totals"]["maximum_observed_worker_peak_resident_bytes"], 10_000)
        self.assertEqual(report["cells"][0]["worker_elapsed_seconds"], 9.)
        self.assertEqual(report["fit_calls"], 0)
        self.assertFalse(report["gate_ledger_modified"])
        self.assertNotIn("metrics", json.dumps(report))
        self.assertEqual(report["coverage"]["missing_complete_new_reference_datasets"], ["adult", "compas", "taiwan"])
        self.assertEqual(report["coverage"]["representative_fits"]["fresh_successful"], 0)
        timing, = report["representative_timing"]
        observation, = timing["observations"]
        self.assertEqual((timing["dataset"], timing["system"]), ("german", "EG-LR"))
        self.assertEqual(observation, {"training_seed": 1000, "elapsed_seconds": 1.25,
                                     "eg_internal_fit_count": 23,
                                     "logical_bytes": logical_storage(self.records[0]["path"])["logical_bytes"]})
        self.assertIsNone(timing["elapsed_range_seconds"])

    def test_reuse_is_not_counted_as_new_training_or_duplicate_storage(self):
        reused = self.measurement("resume", execution="reused")
        report = self.summarize([self.first, reused])
        self.assertEqual(report["totals"]["new_stage_count"], 2)
        self.assertEqual(report["totals"]["reused_stage_observations"], 2)
        self.assertEqual(report["totals"]["unique_stage_count"], 2)
        self.assertEqual(report["totals"]["new_stage_elapsed_seconds"], 1.5)
        self.assertEqual(report["totals"]["new_eg_internal_fit_count"], 23)
        self.assertEqual(report["cells"][1]["new_stage_elapsed_seconds"], 0)
        only_reuse = self.summarize([reused])
        self.assertEqual(only_reuse["coverage"]["verified_reference_datasets"], ["german"])
        self.assertEqual(only_reuse["coverage"]["complete_new_reference_datasets"], [])
        self.assertEqual(only_reuse["totals"]["new_parent_fit_count"], 0)
        self.assertEqual(only_reuse["representative_timing"], [])

    def test_mixed_reference_coverage_preserves_fresh_costs(self):
        self.alter_report(lambda report: report["stages"][0].update(execution="reused"))
        report = self.summarize()
        coverage = report["coverage"]
        self.assertEqual(coverage["verified_reference_datasets"], ["german"])
        self.assertEqual(coverage["missing_verified_reference_datasets"], ["adult", "compas", "taiwan"])
        self.assertEqual(coverage["complete_new_reference_datasets"], [])
        self.assertIn("german", coverage["missing_complete_new_reference_datasets"])
        self.assertEqual(report["cells"][0]["execution_counts"], {"reused": 1, "new": 1})
        self.assertEqual(report["cells"][0]["reused_saved_stage_elapsed_seconds"], 1.25)
        self.assertEqual(report["totals"]["new_stage_elapsed_seconds"], .25)
        self.assertEqual(report["totals"]["new_parent_fit_count"], 0)
        self.assertEqual(report["totals"]["new_eg_internal_fit_count"], 0)
        self.assertEqual(report["status"], "incomplete")

    def test_duplicate_new_run_measurements_rejected(self):
        duplicate = self.measurement("duplicate")
        with self.assertRaisesRegex(ArtifactIntegrityError, "Duplicate new"):
            self.summarize([self.first, duplicate])
        with self.assertRaisesRegex(ValueError, "unique"):
            self.summarize([self.first, self.first])

    def test_duplicate_reused_worker_copies_are_not_counted_twice(self):
        reused = self.measurement("resume", execution="reused")
        duplicate = self.folder/"copied_resume"
        shutil.copytree(reused, duplicate)
        with self.assertRaisesRegex(ArtifactIntegrityError, "Duplicate worker"):
            self.summarize([reused, duplicate])

    def test_aggregate_process_counters_must_match_endpoints(self):
        self.alter_report(lambda report: report["resources"].update(cpu_seconds=3.))
        with self.assertRaisesRegex(ArtifactIntegrityError, "CPU time differs"):
            self.summarize()
        self.alter_report(lambda report: report["resources"].update(cpu_seconds=2., native_lifetime_peak_resident_bytes=15_000))
        with self.assertRaisesRegex(ArtifactIntegrityError, "peak differs"):
            self.summarize()

    def test_new_stage_time_cannot_exceed_worker_duration(self):
        self.alter_report(lambda report: report["resources"].update(elapsed_seconds=1.))
        with self.assertRaisesRegex(ArtifactIntegrityError, "stage time exceeds"):
            self.summarize()

    def test_evidence_checksum_mutation_rejected(self):
        (self.first/"worker.log").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ArtifactIntegrityError, "checksum"):
            self.summarize()

    @unittest.skipUnless(LEGACY_ARCHIVE.is_file(), "Locally preserved wrapper archive required")
    def test_historical_seed_uses_archived_wrapper_and_recorded_ledger(self):
        request = read(self.first/"request.json")
        request.pop("training_seed")
        request["measurement_sources_sha256"] = LEGACY_WRAPPER
        self.rewrite_request(request)
        report = self.summarize()
        self.assertEqual(report["cells"][0]["training_seed"], 1000)
        self.assertEqual(report["cells"][0]["measurement_sources_sha256"], LEGACY_WRAPPER)
        self.gates_path.write_text('{"changed":true}', encoding="utf-8")
        with self.assertRaises(ArtifactIntegrityError):
            self.summarize()

    @unittest.skipUnless(LEGACY_ARCHIVE.is_file(), "Locally preserved wrapper archive required")
    def test_historical_wrapper_rejects_seed_and_scope_it_could_not_record(self):
        request = read(self.first/"request.json")
        request["measurement_sources_sha256"] = LEGACY_WRAPPER
        self.rewrite_request(request)
        with self.assertRaises(ArtifactIntegrityError):
            self.summarize()
        request.pop("training_seed")
        request["scope"] = "representative"
        self.rewrite_request(request)
        with self.assertRaises(ArtifactIntegrityError):
            self.summarize()

    def test_unknown_wrapper_hash_and_incomplete_source_inventory_are_rejected(self):
        request = read(self.first/"request.json")
        hashes = request["measurement_sources_sha256"]
        hashes["scripts/run_measured_pilot.py"] = "0" * 64
        self.rewrite_request(request)
        with self.assertRaises(ArtifactIntegrityError):
            self.summarize()
        hashes["scripts/run_measured_pilot.py"] = sha(ROOT/"scripts/run_measured_pilot.py")
        hashes.pop("scripts/resource_monitor.py")
        self.rewrite_request(request)
        with self.assertRaises(ArtifactIntegrityError):
            self.summarize()

    def test_current_wrapper_requires_explicit_seed(self):
        request = read(self.first/"request.json")
        request.pop("training_seed")
        self.rewrite_request(request)
        with self.assertRaises(ArtifactIntegrityError):
            self.summarize()

    def test_historical_source_archive_is_verified_before_use(self):
        archive = self.folder/"historical.zip"
        archive.write_bytes(b"changed")
        request = read(self.first/"request.json")
        request.pop("training_seed")
        request["measurement_sources_sha256"] = LEGACY_WRAPPER
        self.rewrite_request(request)
        with patch("scripts.summarize_measured_pilot.ARCHIVED_WRAPPER_PATH", archive), \
             self.assertRaisesRegex(ArtifactIntegrityError, "archive.*checksum"):
            self.summarize()

    def test_scientific_payload_corruption_rejected(self):
        (Path(self.records[0]["path"])/"logs.txt").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ArtifactIntegrityError, "checksum"):
            self.summarize()

    def test_rehashed_measurement_cannot_invent_stage_duration_or_storage(self):
        self.alter_report(lambda report: report["stages"][0].update(saved_stage_elapsed_seconds=999.))
        with self.assertRaisesRegex(ArtifactIntegrityError, "immutable artifact"):
            self.summarize()

    def test_measurement_binding_and_failed_monitor_rejected(self):
        self.alter_report(lambda report: report.update(environment_id="different"))
        with self.assertRaisesRegex(ArtifactIntegrityError, "environment_id"):
            self.summarize()
        self.alter_report(lambda report: report.update(environment_id="environment"))
        self.alter_report(lambda report: report["resources"].update(status="failed", errors=["probe failed"]))
        with self.assertRaisesRegex(ArtifactIntegrityError, "did not pass"):
            self.summarize()

    def test_impossible_or_nonfinite_memory_and_elapsed_values_rejected(self):
        self.alter_report(lambda report: report["resources"].update(sampled_interval_peak_resident_bytes=11_000))
        with self.assertRaisesRegex(ArtifactIntegrityError, "exceeds"):
            self.summarize()
        self.alter_report(lambda report: report["resources"].update(sampled_interval_peak_resident_bytes=9_000, cpu_seconds=float("nan")))
        with self.assertRaisesRegex(ArtifactIntegrityError, "resource value"):
            self.summarize()


class RepresentativeTimingTests(unittest.TestCase):
    def test_range_and_coverage_exclude_reuse_failures_repeats_and_sensitivities(self):
        main = {"kind": "fit", "experiments": ["A"], "spec": {"system": "ADB", "recipe": recipe("ADB")}}
        sensitivity = {"kind": "fit", "experiments": ["F"],
                       "spec": {"system": "ADB", "recipe": recipe("ADB", epochs=150)}}
        nodes = {"main": main, "sensitivity": sensitivity}
        first = {"node_id": "main", "system": "ADB", "dataset": "german", "repeat_id": 0,
                 "execution": "new", "status": "success", "training_seed": 1000,
                 "storage": {"logical_bytes": 200}, "saved_stage_elapsed_seconds": 3.}
        second = {**first, "training_seed": 1001, "saved_stage_elapsed_seconds": 2.}
        unmeasured = {**first, "training_seed": 1002}
        rows = [second, first, {**unmeasured, "execution": "reused"}, {**unmeasured, "status": "failed"},
                {**first, "repeat_id": 1}, {**unmeasured, "node_id": "sensitivity"}]
        timings, coverage = _representative_timings(rows, nodes)
        entry, = timings
        self.assertEqual(entry["elapsed_range_seconds"], 1.)
        self.assertEqual([obs["training_seed"] for obs in entry["observations"]], [1000, 1001])
        self.assertEqual((coverage["required"], coverage["fresh_successful"]), (40, 1))
        missing = {(c["dataset"], c["training_seed"]): c["systems"] for c in coverage["missing"]}
        self.assertNotIn("ADB", missing["german", 1001])
        self.assertIn("ADB", missing["german", 1002])


if __name__ == "__main__":
    unittest.main()
