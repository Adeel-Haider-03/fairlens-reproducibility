"""Exercise independent review sign-off and publication using synthetic evidence only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.campaign import REQUIRED_GATES
from scripts import record_data_review as recorder


def worksheet(data_hash, split_hash):
    return f"""| Name and role | Test Reviewer, student |
| Review date and time, including time zone | 2026-12-04T10:30:00+05:00 |
| Which parts of the reviewed work did you author, if any? | None |
| Independent of the dataset mappings (yes/no) | yes |
| Machine label and project location | Fixture checkout |
| Dataset | Source field or passage checked | Observed counts, mappings and split checks | Decision and discrepancies |
|---|---|---|---|
| Adult | Fixture source | Observed sample counts | *Student decision:* agree |
| COMPAS | Fixture source | Observed sample counts | agree |
| German Credit | Fixture source | Observed sample counts | agree |
| Taiwan Credit | Fixture source | Observed sample counts | agree |

| Data audit SHA-256 | `{data_hash}` |
| Split audit SHA-256 | `{split_hash}` |
| Tests run, observed outcome and any command errors | Fixture tests passed |
| Outstanding concerns or limitations | None |
| Overall decision (pass / changes required / unable to verify) | pass |
| Reviewer name and date confirming this decision | Test Reviewer, 2026-12-04 |
"""


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = recorder._json_bytes(value)
    path.write_bytes(content)
    return recorder._digest(content)


class WorksheetTests(unittest.TestCase):
    def test_plain_and_annotated_decisions(self):
        form = worksheet("a" * 64, "b" * 64)
        signed = recorder.signed_review(form, "Test Reviewer, student")
        self.assertEqual(set(signed["dataset_decisions"]), set(recorder.DATASET_ROWS))
        self.assertEqual(signed["data_audit_sha256"], "a" * 64)

    def test_require_named_signer_and_explicit_passing_decisions(self):
        form = worksheet("a" * 64, "b" * 64)
        for old, new in [
                ("| yes |", "| no |"), ("| None |", "| |"), ("| pass |", "| changes required |"),
                ("| pass |", "| unable to verify |"), ("| Test Reviewer, 2026-12-04 |", "| |"),
                ("| Test Reviewer, 2026-12-04 |", "| Another Person, 2026-12-04 |"),
                ("| Test Reviewer, 2026-12-04 |", "| Test Reviewer, 2026-12-03 |"),
                ("10:30:00+05:00", "10:30:00"), ("*Student decision:* agree", "*Student decision:* ____"),
                ("| COMPAS |", "| Adult |"), ("| agree |", "| dispute |"), ("| agree |", "| unable to verify |")]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                recorder.signed_review(form.replace(old, new), "Test Reviewer, student")
        with self.assertRaisesRegex(ValueError, "reviewer"):
            recorder.signed_review(form, "Different Reviewer, student")


class ReviewRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.base = self.root / recorder.BASE_LEDGER_PATH
        self.phase = self.base.parent
        self.form = self.root / "signed.md"
        self.data = self.root / "data-audit.json"
        self.splits = self.root / "split-audit.json"
        self.manifest = {"manifest_id": "manifest", "registry_sha256": "registry", "environment_id": "env",
                         "environment": {}, "provenance": {"code_and_config_sha256": {"research/a.py": "code"}}}
        manifest_sha = write_json(self.root / recorder.MANIFEST_PATH, self.manifest)
        self.split_report = {"campaign_manifest_id": "manifest", "campaign_file_sha256": manifest_sha,
                             "split_manifests_checked": 40, "partitions_checked": 120,
                             "datasets": {name: ["bound fixture"] for name in recorder.DATASET_IDS}}
        self.rows = {name: {"dataset_id": name, "status": "passed", "retained_rows": 10} for name in recorder.DATASET_IDS}
        self.data_report = {"schema_version": 1, "datasets": list(self.rows.values()), "failures": []}
        self.sign(self.data_report, self.split_report)

        refs = {}
        for name in ("reference_environment", *REQUIRED_GATES):
            if name == "independent_data_review":
                continue
            gates_path = self.phase / ("../phase1/env.json" if name == "reference_environment" else name + ".json")
            report = {"kind": name, "status": "passed", "environment_id": "env", "registry_sha256": "registry",
                      "code_and_config_sha256": {"research/a.py": "code"}}
            if name == "full_recipes":
                report["validator_sha256"] = recorder._digest((recorder.ROOT / "scripts/validate_full_recipes.py").read_bytes())
            if name == "analysis_plan":
                report.update(manifest_id="manifest", manifest_sha256=manifest_sha)
            refs[name] = {"path": "../phase1/env.json" if name == "reference_environment" else gates_path.name,
                          "sha256": write_json(gates_path, report)}
        write_json(self.base, {"schema_version": 1, "evidence": refs, "freeze": {"status": "not_frozen"}})
        self.before = set(self.phase.iterdir())
        for module, target, options in [
            ("scripts.record_data_review", "audit_dataset", {"side_effect": lambda name, root: self.rows[name]}),
            ("scripts.record_data_review", "regenerate_split_audit", {"return_value": self.split_report}),
            ("scripts.record_data_review", "verify_manifest", {}),
            ("scripts.record_data_review", "verify_analysis_snapshot", {}),
            ("research.campaign", "check_environment_report", {"return_value": {}}),
        ]:
            mocked = patch(f"{module}.{target}", **options)
            setattr(self, target, mocked.start())
            self.addCleanup(mocked.stop)

    def sign(self, data, splits):
        self.form.write_text(worksheet(write_json(self.data, data), write_json(self.splits, splits)), encoding="utf-8")

    def record(self, **opts):
        return recorder.record_review(worksheet=self.form, reviewer="Test Reviewer, student", decision="pass",
                                      recorded_by="Test Recorder", root=self.root, **opts)

    def test_fresh_checks_reject_unsigned_audit_bytes_or_modified_results(self):
        write_json(self.data, {**self.data_report, "failures": ["failure"]})
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.record()
        self.sign({**self.data_report, "failures": ["failure"]}, self.split_report)
        with self.assertRaisesRegex(ValueError, "no failures"):
            self.record()
        self.sign({**self.data_report, "datasets": [*self.rows.values(), self.rows["german"]]}, self.split_report)
        with self.assertRaisesRegex(ValueError, "four reviewed"):
            self.record()
        changed = {**self.data_report, "datasets": [{**row, "retained_rows": 9} for row in self.rows.values()]}
        self.sign(changed, self.split_report)
        with self.assertRaisesRegex(ValueError, "fresh source audit"):
            self.record()
        for key, value in [("split_manifests_checked", 39), ("partitions_checked", 119),
                           ("campaign_manifest_id", "other"), ("datasets", {})]:
            with self.subTest(key=key):
                self.sign(self.data_report, {**self.split_report, key: value})
                with self.assertRaisesRegex(ValueError, "120 verified partitions"):
                    self.record()
        self.assertEqual(set(self.phase.iterdir()), self.before)

    def test_dry_run_validates_and_does_not_issue(self):
        result = self.record(dry_run=True, freeze=True)
        self.assertEqual(result["remaining_blockers"], [])
        self.verify_manifest.assert_called_once_with(self.manifest, root=self.root)
        self.verify_analysis_snapshot.assert_called()
        self.assertEqual(set(self.phase.iterdir()), self.before)
        self.form.write_text(self.form.read_text().replace("| pass |", "| changes required |"))
        with self.assertRaisesRegex(ValueError, "overall decision"):
            self.record(dry_run=True, freeze=True)
        self.assertEqual(set(self.phase.iterdir()), self.before)

    def test_other_blockers_or_drift_never_issue_a_report(self):
        with patch.object(recorder, "gate_blockers", return_value=["stale statistics fixture"]):
            with self.assertRaisesRegex(ValueError, "Staged admission"):
                self.record(freeze=True)
        self.assertEqual(set(self.phase.iterdir()), self.before)
        self.verify_analysis_snapshot.side_effect = ValueError("plan differs")
        with self.assertRaisesRegex(ValueError, "plan differs"):
            self.record(freeze=True)
        self.assertEqual(set(self.phase.iterdir()), self.before)
        self.verify_manifest.side_effect = RuntimeError("different machine")
        with self.assertRaisesRegex(RuntimeError, "different machine"):
            self.record(freeze=True)
        self.assertEqual(set(self.phase.iterdir()), self.before)

    def test_separate_review_then_freeze_and_repeat_preserve_records(self):
        reviewed = self.record()
        self.assertEqual(reviewed["remaining_blockers"], [recorder.FREEZE_BLOCKER])
        review_bytes = Path(reviewed["gate_report"]).read_bytes()
        ledger_bytes = Path(reviewed["ledger"]).read_bytes()
        self.record()
        frozen = self.record(freeze=True)
        result = json.loads(Path(frozen["ledger"]).read_bytes())
        self.assertEqual(set(result), {"schema_version", "controlled_campaign"})
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["controlled_campaign"]["freeze"]["status"], "frozen")
        self.assertEqual(result["controlled_campaign"]["evidence"]["independent_data_review"]["sha256"],
                         recorder._digest(review_bytes))
        self.record(freeze=True)
        self.assertEqual(result, json.loads(Path(frozen["ledger"]).read_bytes()))
        self.assertEqual(Path(reviewed["gate_report"]).read_bytes(), review_bytes)
        self.assertEqual(Path(reviewed["ledger"]).read_bytes(), ledger_bytes)

    def test_recovery_after_interrupted_publication(self):
        publish = recorder._publish
        def interrupted(source, dest):
            if dest.name == recorder.FREEZE_LEDGER:
                raise OSError("interrupted")
            publish(source, dest)
        with patch.object(recorder, "_publish", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.record(freeze=True)
        self.assertFalse((self.phase / recorder.FREEZE_LEDGER).exists())
        retained = (self.phase / recorder.REVIEW_REPORT).read_bytes()
        self.record(freeze=True)
        self.assertEqual((self.phase / recorder.REVIEW_REPORT).read_bytes(), retained)

    def test_existing_conflict_is_immutable(self):
        dest = self.phase / recorder.FREEZE_LEDGER
        write_json(dest, {"controlled_campaign": {"freeze": {"recorded_by": "previous", "recorded_at": "previous"}}})
        original = dest.read_bytes()
        with self.assertRaisesRegex(ValueError, "different immutable ledger"):
            self.record(freeze=True)
        self.assertEqual(dest.read_bytes(), original)
        self.assertFalse((self.phase / recorder.REVIEW_REPORT).exists())


if __name__ == "__main__":
    unittest.main()
