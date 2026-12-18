import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.artifacts import ArtifactStore, canonical_hash
from research.campaign import _attempt_identity
from research.campaign_stages import DependencyFailure
from research.apply_policies import PolicySelectionError
from scripts import check_campaign_progress as progress


class CampaignProgressTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = ArtifactStore(Path(temporary.name))
        self.nodes = {}
        for key, kind, parents in [("root", "postprocess_fit", []), ("child", "prediction", ["root"]),
                                   ("policy", "policy", ["child"]), ("other", "fit", [])]:
            self.nodes[key] = {"node_id": key, "scientific_id": key, "kind": kind, "context": {},
                               "spec": {}, "dependencies": parents, "blocked_by": []}
        self.manifest = {"nodes": list(self.nodes.values()), "manifest_id": "manifest",
                         "environment_id": "environment", "provenance_id": "provenance"}
        self.runs = {}

    def save(self, key, error=None, retry=None):
        identity = _attempt_identity(self.nodes[key], self.manifest, self.runs, retry=retry)
        path = self.store.start(identity)
        if error:
            status = self.store.fail(path, error, .5)
        else:
            status = self.store.complete(path, resolved_params={}, diagnostics={}, predictions={},
                                         metrics={}, elapsed_seconds=.5)
        self.runs[key] = {"node_id": key, **status}
        return self.runs[key]

    def summary(self, *keys):
        summary = {"schema_version": 1, "purpose": "campaign", "manifest_id": "manifest",
                   "gates_sha256": "gates", "requested": list(keys), "runs": [self.runs[k] for k in keys]}
        path = self.store.root / f"summary-{canonical_hash(summary)[:16]}.json"
        path.write_text(json.dumps(summary))
        return path

    def check(self, targets=None):
        with redirect_stdout(io.StringIO()) as output:
            result = progress.reconcile(self.manifest, self.store.root, "gates", targets)
        return result, output.getvalue()

    def failure(self, key):
        return json.loads((Path(self.runs[key]["path"]) / "failure.json").read_bytes())

    def test_overlap_counts_and_checks_attempts_once(self):
        for key in self.nodes:
            self.save(key)
        self.summary("root", "child")
        self.summary(*self.nodes)
        with patch.object(progress, "read_attempt", wraps=progress.read_attempt) as checked:
            status, result = self.check()
        self.assertEqual(checked.call_count, 4)
        self.assertEqual(status, 0)
        self.assertIn("4 of 4", result)
        self.assertIn("CONTINUE", result)
        self.assertEqual(self.check(["root", "child"])[0], 0)
        self.assertEqual(self.check(["other"])[0], 2)  # covered by a larger receipt only

    def test_missing_summary_unreported_attempt_and_active_lease(self):
        self.assertEqual(self.check()[0], 2)
        self.save("root")
        self.assertIn("no completed batch summary", self.check()[1])
        (self.store.root / ".executor-lease").mkdir()
        with self.assertRaisesRegex(ValueError, "lease"):
            self.check()

    def test_numerical_root_blocked_prediction_and_policy_are_reportable(self):
        root_error = FloatingPointError("numerical fixture")
        root_error.diagnostics = {"failure_class": "numerical"}
        root = self.save("root", root_error)
        child = self.save("child", DependencyFailure(root["run_id"], self.failure("root")))
        self.save("policy", PolicySelectionError({"selected_status": "failed", "selected_run_id": child["run_id"],
                                                  "selected_failure": self.failure("child"),
                                                  "failure_class": "implementation_or_input"}))
        self.summary("root", "child", "policy")
        status, result = self.check(["root", "child", "policy"])
        self.assertEqual(status, 0)
        self.assertIn("Numerical failures: 1", result)
        self.assertIn("Blocked by numerical failures: 2", result)

    def test_infrastructure_and_falsely_linked_dependency_stop(self):
        error = MemoryError("fixture")
        error.diagnostics = {"failure_class": "infrastructure"}
        self.save("root", error)
        self.summary("root")
        with self.assertRaisesRegex(ValueError, "infrastructure"):
            self.check(["root"])
        self.save("child", DependencyFailure("wrong-parent", {}))
        # This parent is missing from both this selection and its immutable dependency evidence.
        self.summary("child")
        with self.assertRaisesRegex(ValueError, "no matching recorded failed parent"):
            self.check(["child"])

    def test_policy_cannot_claim_an_unrelated_numerical_failure(self):
        self.save("root")
        self.save("child")
        error = FloatingPointError("unrelated")
        error.diagnostics = {"failure_class": "numerical"}
        other = self.save("other", error)
        self.save("policy", PolicySelectionError({"selected_status": "failed", "selected_run_id": other["run_id"],
                                                  "selected_failure": self.failure("other"),
                                                  "failure_class": "implementation_or_input"}))
        self.summary(*self.nodes)
        with self.assertRaisesRegex(ValueError, "no matching recorded failed parent"):
            self.check()

    def test_conflicting_retried_attempt_and_corrupt_summary_stop(self):
        self.save("root")
        original = self.summary("root")
        self.save("root", retry={"fixture": "another recorded attempt"})
        self.summary("root")
        with self.assertRaisesRegex(ValueError, "conflicting attempts"):
            self.check(["root"])
        original.write_text("{}")
        with self.assertRaisesRegex(ValueError, "summary checksum"):
            self.check()

    def test_changed_payload_inventory_and_status_checksum_stop(self):
        row = self.save("root")
        self.summary("root")
        folder = Path(row["path"])
        (folder / "predictions.npz").unlink()
        with self.assertRaisesRegex(ValueError, "file inventory"):
            self.check()
        (folder / "status.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "status checksum"):
            self.check()
