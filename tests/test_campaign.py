import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import ArtifactStore, canonical_hash, _file_hash
from research.campaign import (GateError, _attempt_identity, _failure_class, dependency_closure,
                               execute, gate_blockers, REQUIRED_GATES, validate_pilot_scope)
from research.campaign_stages import DependencyFailure, method_spec
from research.methods.postprocessing import PostprocessingFitError
from research.registry import recipe


def fixture_graph():
    context = {"repeat_id": 0}
    fit = {"node_id": "fit", "kind": "fit", "spec": {"system": "B-LR"}, "context": context,
           "scientific_id": "science-fit", "dependencies": [], "blocked_by": [], "experiments": ["A"]}
    predict = {"node_id": "predict", "kind": "prediction", "spec": {"prediction_seed": 3001}, "context": context,
               "scientific_id": "science-prediction", "dependencies": ["fit"], "blocked_by": [], "experiments": ["P"]}
    return {"nodes": [fit, predict], "manifest_id": "manifest", "provenance_id": "provenance",
            "environment_id": "environment", "environment": {"lock": "lock"}, "registry_sha256": "registry",
            "provenance": {"code_and_config_sha256": {"research/example.py": "hash"}}}


def payload():
    return {"resolved_params": {}, "diagnostics": {}, "predictions": {"sample": np.array([1, 2])}, "metrics": {}}


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = fixture_graph()
        self.gates = self.root / "gates.json"
        self.gates.write_text("{}")

    def tearDown(self):
        self.temp.cleanup()

    def run_nodes(self, targets, callback, retries=None, mode="campaign"):
        with patch("research.campaign.verify_manifest"), patch("research.campaign.gate_blockers", return_value=[]), \
             patch("research.campaign_stages.execute_stage", side_effect=callback):
            return execute(self.manifest, targets, store_root=self.root / "runs", gate_path=self.gates,
                           retries=retries, mode=mode)

    def test_closed_gates_call_no_handler_and_create_no_store(self):
        with patch("research.campaign.verify_manifest"), patch("research.campaign_stages.execute_stage") as handler:
            with self.assertRaises(GateError):
                execute(self.manifest, ["fit"], store_root=self.root / "runs", gate_path=self.gates)
            handler.assert_not_called()
            self.assertFalse((self.root / "runs").exists())

    def test_prediction_only_missing_fit_is_never_trained(self):
        calls = []
        with self.assertRaisesRegex(GateError, "Missing saved dependency"):
            self.run_nodes(["predict"], lambda *a: calls.append(a))
        self.assertEqual(calls, [])

    def test_dependency_order_resume_and_prediction_only_reuse(self):
        calls = []
        def callback(node, deps, root):
            calls.append(node["node_id"])
            if node["node_id"] == "predict":
                self.assertEqual(list(deps), ["fit"])
                self.assertEqual(deps["fit"]["status"], "success")
            return payload()
        self.run_nodes(["fit"], callback)
        result = self.run_nodes(["predict"], callback)
        self.assertEqual(calls, ["fit", "predict"])
        before = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in (self.root/"runs").rglob("*") if p.is_file()}
        repeated = self.run_nodes(["predict"], callback)
        self.assertEqual(result, repeated)
        self.assertEqual(calls, ["fit", "predict"])
        after = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in (self.root/"runs").rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_numerical_failure_preserved_without_retry(self):
        calls = []
        def callback(*args):
            calls.append(1)
            raise PostprocessingFitError("invalid", {"mix": 2.0})
        result = self.run_nodes(["fit"], callback)
        self.run_nodes(["fit"], callback)
        self.assertEqual(calls, [1])
        record = result["runs"][0]
        failure = json.loads((Path(record["path"])/"failure.json").read_text())
        self.assertEqual(failure["diagnostics"]["failure_class"], "numerical")
        evidence = self.root / "retry-evidence.json"
        evidence.write_text("{}")
        retry = {"previous_run_id": record["run_id"], "reason": "try again", "evidence_path": str(evidence),
                 "evidence_sha256": _file_hash(evidence), "interrupted": False}
        with self.assertRaisesRegex(ValueError, "Only recorded infrastructure"):
            self.run_nodes(["fit"], callback, {"fit": retry})

    def test_infrastructure_retry_keeps_previous_attempt_and_changes_descendants(self):
        def failure(*args):
            raise MemoryError("resource fixture")
        failed = self.run_nodes(["fit"], failure)["runs"][0]
        original = {p.name: p.read_bytes() for p in Path(failed["path"]).iterdir()}
        evidence = self.root / "resource-fixed.json"
        evidence.write_text('{"action":"released fixture resource"}')
        directive = {"previous_run_id": failed["run_id"], "reason": "resource restored", "evidence_path": str(evidence),
                     "evidence_sha256": _file_hash(evidence), "interrupted": False}
        result = self.run_nodes(["fit", "predict"], lambda *a: payload(), {"fit": directive})
        self.assertNotEqual(result["runs"][0]["run_id"], failed["run_id"])
        config = json.loads((Path(result["runs"][1]["path"])/"config.json").read_text())
        self.assertEqual(config["parent_ids"], [result["runs"][0]["run_id"]])
        self.assertEqual(original, {p.name: p.read_bytes() for p in Path(failed["path"]).iterdir()})
        # Retry declaration can select an already completed dependency during P.
        resumed = self.run_nodes(["predict"], lambda *a: self.fail("must reuse"), {"fit": directive})
        self.assertEqual(resumed["runs"][0]["run_id"], result["runs"][1]["run_id"])

    def test_interrupted_attempt_requires_stopped_process_evidence(self):
        store = ArtifactStore(self.root / "runs")
        identity = _attempt_identity(self.manifest["nodes"][0], self.manifest, {})
        original = store.start(identity)
        evidence = self.root / "interruption.json"
        evidence.write_text(json.dumps({"previous_run_id": original.name, "process_confirmed_stopped": True}))
        directive = {"previous_run_id": original.name, "reason": "process stopped", "evidence_path": str(evidence),
                     "evidence_sha256": _file_hash(evidence), "interrupted": True}
        with self.assertRaises(Exception):
            self.run_nodes(["fit"], lambda *a: payload())
        result = self.run_nodes(["fit"], lambda *a: payload(), {"fit": directive})
        self.assertEqual(result["runs"][0]["status"], "success")
        self.assertEqual(json.loads((original/"status.json").read_text())["status"], "running")

    def test_repeat_identity_and_closure(self):
        first = self.manifest["nodes"][0]
        second = {**first, "context": {"repeat_id": 1}, "scientific_id": "science-repeat"}
        self.assertNotEqual(canonical_hash(_attempt_identity(first, self.manifest, {})),
                            canonical_hash(_attempt_identity(second, self.manifest, {})))
        self.assertEqual(dependency_closure(self.manifest, ["predict"]), ["fit", "predict"])

    def test_recipe_translation_preserves_sensitivity(self):
        spec = method_spec({"system": "ADB", "recipe": recipe("ADB", 150, .5)})
        self.assertEqual(spec["params"]["num_epochs"], 150)
        self.assertEqual(spec["params"]["adversary_loss_weight"], .5)
        bad = recipe("B-RF")
        bad["parameters"]["n_estimators"] = 2
        with self.assertRaises(ValueError):
            method_spec({"system": "B-RF", "recipe": bad})

    def test_failure_taxonomy_is_conservative(self):
        self.assertEqual(_failure_class(ValueError("bad input")), "implementation_or_input")
        self.assertEqual(_failure_class(OSError("unknown")), "implementation_or_input")
        self.assertEqual(_failure_class(DependencyFailure("id", {})), "dependency")

    def test_pilot_cannot_walk_full_campaign_by_small_batches(self):
        fit = self.manifest["nodes"][0]
        fit["spec"].update({"split_seed":2000,"training_seed":1000,"repeat_id":0,
                            "encoding":"onehot","include_protected":True,"recipe":recipe("B-LR")})
        validate_pilot_scope(self.manifest,["predict"])
        fit["spec"]["split_seed"] = 2001
        with self.assertRaisesRegex(GateError,"campaign gates"):
            validate_pilot_scope(self.manifest,["predict"])
        fit["spec"].update({"split_seed":2000,"training_seed":1029})
        with self.assertRaises(GateError):
            validate_pilot_scope(self.manifest,["fit"])

    def test_pilot_supports_g_and_declared_timing_representatives(self):
        fit = self.manifest["nodes"][0]
        fit["spec"] = {"system":"ADB","recipe":recipe("ADB"),"split_seed":2000,
                       "training_seed":1000,"repeat_id":2,"encoding":"onehot","include_protected":True}
        validate_pilot_scope(self.manifest,["fit"])
        fit["spec"].update({"repeat_id":0,"training_seed":1001})
        validate_pilot_scope(self.manifest,["fit"])
        fit["spec"].update({"training_seed":1000,"recipe":recipe("ADB",150,.1)})
        validate_pilot_scope(self.manifest,["fit"])

    def evidence(self):
        refs = {}
        for name in ("reference_environment", *REQUIRED_GATES):
            report = {"kind": name, "status": "passed", "environment_id": "environment",
                      "registry_sha256": "registry", "code_and_config_sha256": {"research/example.py": "hash"}}
            if name == "full_recipes":
                report["validator_sha256"] = _file_hash(Path(__file__).resolve().parents[1]/"scripts/validate_full_recipes.py")
            path = self.root/f"{name}.json"
            path.write_text(json.dumps(report))
            refs[name] = {"path": path.name, "sha256": _file_hash(path)}
        gates = {"evidence": refs, "freeze": {"protocol_version": "protocol-v1", "status": "frozen",
                 "manifest_id": "manifest", "recorded_by": "fixture reviewer", "recorded_at": "fixture date",
                 "evidence_sha256": canonical_hash(refs)}}
        self.gates.write_text(json.dumps(gates))
        return gates

    def test_freeze_requires_all_hashed_bound_evidence(self):
        gates = self.evidence()
        with patch("research.campaign.check_environment_report", return_value=self.manifest["environment"]):
            self.assertEqual(gate_blockers(self.manifest, self.gates), [])
            path = self.root / gates["evidence"]["full_recipes"]["path"]
            report = json.loads(path.read_text())
            report["code_and_config_sha256"] = {"research/example.py": "stale"}
            path.write_text(json.dumps(report))
            self.assertTrue(any("checksum" in b for b in gate_blockers(self.manifest, self.gates)))
            gates["evidence"]["full_recipes"]["sha256"] = _file_hash(path)
            self.gates.write_text(json.dumps(gates))
            blockers = gate_blockers(self.manifest, self.gates)
            self.assertTrue(any("code/config" in b for b in blockers))
            self.assertTrue(any("freeze" in b for b in blockers))

    def test_pilot_does_not_require_or_claim_protocol_freeze(self):
        gates = self.evidence()
        gates["freeze"] = {"status": "not_frozen"}
        gates["evidence"] = {k:v for k,v in gates["evidence"].items() if k in {"reference_environment", "full_recipes"}}
        self.gates.write_text(json.dumps(gates))
        with patch("research.campaign.check_environment_report", return_value=self.manifest["environment"]):
            self.assertEqual(gate_blockers(self.manifest, self.gates, "pilot"), [])
            self.assertTrue(gate_blockers(self.manifest, self.gates, "campaign"))


if __name__ == "__main__":
    unittest.main()
