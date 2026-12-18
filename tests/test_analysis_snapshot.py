import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from research import campaign
from research.artifacts import canonical_hash
from scripts import controlled_campaign, paired_statistics
from scripts import verify_analysis_snapshot as snapshot


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


class AnalysisSnapshotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.phase = self.root / "docs/phase2"
        self.phase.mkdir(parents=True)
        self.archive = self.phase / "analysis-v1.zip"
        self.frozen_path = self.phase / "campaign-gates-protocol-v1.json"
        self.contents = {}
        for name in snapshot.REQUIRED_FILES:
            content = f"Registered fixture for {name}\r\n".encode()
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)
            self.contents[name] = content
        self.write_archive(self.contents)
        inventory = {name: digest(data) for name, data in self.contents.items()}
        self.bindings = {"manifest_id": "fixture-manifest", "environment_id": "fixture-environment",
                         "registry_sha256": "fixture-registry",
                         "code_and_config_sha256": {"research/evaluation.py": inventory["research/evaluation.py"]}}
        self.approval = {
            **self.bindings, "kind": "analysis_plan", "status": "passed",
            "analysis_files_sha256": inventory,
            "plan": {"path": "research/analysis_plan.md", "version": "1.1", "sha256": inventory["research/analysis_plan.md"]},
            "snapshot": {"path": self.archive.relative_to(self.root).as_posix(),
                         "sha256": digest(self.archive.read_bytes())},
        }
        self.manifest = {"manifest_id": self.bindings["manifest_id"], "registry_sha256": self.bindings["registry_sha256"],
                         "environment": {"machine": "fixture"}, "environment_id": self.bindings["environment_id"],
                         "provenance": {"code_and_config_sha256": self.bindings["code_and_config_sha256"]},
                         "nodes": [{"node_id": "fit", "blocked_by": []}]}

    def write_archive(self, contents):
        with ZipFile(self.archive, "w") as archive:
            for name, data in sorted(contents.items()):
                archive.writestr(name, data)

    def prepare_ledger(self, frozen=True):
        refs = {}
        for name in ("reference_environment", *campaign.REQUIRED_GATES):
            if not frozen and name == "independent_data_review":
                continue
            report = {**self.bindings, "kind": name, "status": "passed"}
            if name == "analysis_plan":
                report = self.approval
            elif name == "independent_data_review":
                report["overall_decision"] = "pass"
            elif name == "full_recipes":
                report["validator_sha256"] = digest((campaign.ROOT / "scripts/validate_full_recipes.py").read_bytes())
            relative = "../phase1/environment.json" if name == "reference_environment" else f"{name}.json"
            path = self.phase / relative
            write_json(path, report)
            refs[name] = {"path": relative, "sha256": digest(path.read_bytes())}
        state = {"status": "not_frozen"}
        if frozen:
            state = {"status": "frozen", "protocol_version": "protocol-v1", "recorded_by": "Fixture author",
                     "recorded_at": "2026-12-01T15:30:00+00:00", "manifest_id": self.manifest["manifest_id"],
                     "evidence_sha256": canonical_hash(refs), "analysis_plan": refs["analysis_plan"]}
        inner = {"schema_version": 1, "evidence": refs, "freeze": state}
        path = self.frozen_path if frozen else self.phase / "candidate.json"
        write_json(path, {"schema_version": 2, "controlled_campaign": inner} if frozen else inner)
        return path, inner

    def test_working_plan_and_statistics_must_keep_the_registered_bytes(self):
        self.assertEqual(snapshot.verify_analysis_snapshot(self.approval, self.root), digest(self.archive.read_bytes()))
        for name in ("PLAN.md", "research/analysis_plan.md", "scripts/paired_statistics.py", "scripts/bootstrap_metrics.py"):
            with self.subTest(name=name):
                path = self.root / name
                path.write_bytes(self.contents[name].replace(b"\r\n", b"\n"))
                with self.assertRaisesRegex(ValueError, "Working analysis file differs"):
                    snapshot.verify_analysis_snapshot(self.approval, self.root)
                path.write_bytes(self.contents[name])

    def test_archive_digest_and_member_content_are_both_checked(self):
        original = self.archive.read_bytes()
        self.archive.write_bytes(original + b"trailing change")
        with self.assertRaisesRegex(ValueError, "archive digest differs"):
            snapshot.verify_analysis_snapshot(self.approval, self.root)
        changed = dict(self.contents)
        changed["scripts/paired_statistics.py"] += b"changed"
        self.write_archive(changed)
        self.approval["snapshot"]["sha256"] = digest(self.archive.read_bytes())
        with self.assertRaisesRegex(ValueError, "Archived analysis file differs"):
            snapshot.verify_analysis_snapshot(self.approval, self.root)

    def test_missing_archive_member_and_missing_required_registration_are_rejected(self):
        missing = "PLAN.md"
        self.write_archive({name: data for name, data in self.contents.items() if name != missing})
        self.approval["snapshot"]["sha256"] = digest(self.archive.read_bytes())
        with self.assertRaisesRegex(ValueError, "archive file inventory differs"):
            snapshot.verify_analysis_snapshot(self.approval, self.root)
        del self.approval["analysis_files_sha256"][missing]
        with self.assertRaisesRegex(ValueError, "no complete registered snapshot"):
            snapshot.verify_analysis_snapshot(self.approval, self.root)

    def test_only_signed_envelope_is_accepted_for_a_frozen_run(self):
        path, candidate = self.prepare_ledger(frozen=False)
        self.assertEqual(snapshot.verified_ledger(path, root=self.root), (candidate, self.approval))
        with self.assertRaisesRegex(ValueError, "freeze is required"):
            snapshot.verified_ledger(path, require_frozen=True, root=self.root)
        path, ledger = self.prepare_ledger()
        self.assertEqual(snapshot.verified_ledger(path, require_frozen=True, root=self.root), (ledger, self.approval))
        write_json(path, ledger)
        with self.assertRaisesRegex(ValueError, "freeze is required"):
            snapshot.verified_ledger(path, require_frozen=True, root=self.root)

    def test_frozen_evidence_cannot_change_after_recording(self):
        path, ledger = self.prepare_ledger()
        signed_review = self.phase / ledger["evidence"]["independent_data_review"]["path"]
        signed_review.write_bytes(signed_review.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest differs"):
            snapshot.verified_ledger(path, require_frozen=True, root=self.root)

    def test_legacy_engine_only_admits_the_temporarily_staged_ledger(self):
        path, ledger = self.prepare_ledger()
        self.assertTrue(campaign.gate_blockers(self.manifest, path))
        with controlled_campaign.engine_ledger(ledger, path, root=self.root) as staged:
            self.assertEqual(json.loads(staged.read_bytes()), ledger)
            for ref in ledger["evidence"].values():
                copied = (staged.parent / ref["path"]).read_bytes()
                self.assertEqual(copied, (path.parent / ref["path"]).read_bytes())
                self.assertEqual(digest(copied), ref["sha256"])
            with patch.object(campaign, "check_environment_report", return_value=self.manifest["environment"]):
                self.assertEqual(campaign.gate_blockers(self.manifest, staged), [])
        self.assertFalse(staged.exists())
        reference = self.phase / ledger["evidence"]["reference_environment"]["path"]
        reference.write_bytes(reference.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest differs"):
            with controlled_campaign.engine_ledger(ledger, path, root=self.root):
                self.fail("A changed report reached the engine")

    def test_campaign_refuses_changed_plan_before_execution(self):
        path, _ = self.prepare_ledger()
        manifest = self.root / "manifest.json"
        write_json(manifest, self.manifest)
        (self.root / "research/analysis_plan.md").write_bytes(b"working revision")
        local_verifier = partial(snapshot.verified_ledger, root=self.root)
        error = io.StringIO()
        with patch.object(controlled_campaign, "verified_ledger", local_verifier), \
                patch.object(controlled_campaign, "execute") as execute, redirect_stderr(error):
            with self.assertRaises(SystemExit) as stopped:
                controlled_campaign.main(["--execute", "--nodes", "fit", "--manifest", str(manifest), "--gates", str(path)])
        self.assertEqual(stopped.exception.code, 1)
        self.assertIn("Working analysis file differs", error.getvalue())
        execute.assert_not_called()

    def test_statistics_calls_check_the_current_frozen_files(self):
        path, _ = self.prepare_ledger()
        local_verifier = partial(snapshot.verified_ledger, root=self.root)
        with patch.object(snapshot, "FROZEN", path), patch.object(snapshot, "verified_ledger", local_verifier):
            lower, upper = paired_statistics.wilson_interval(1, 2)
            self.assertLess(lower, 0.5)
            self.assertGreater(upper, 0.5)
            (self.root / "scripts/paired_statistics.py").write_bytes(b"unregistered statistics")
            with self.assertRaisesRegex(ValueError, "Working analysis file differs"):
                paired_statistics.wilson_interval(1, 2)


if __name__ == "__main__":
    unittest.main()
