import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import run_controlled_batch as batch


def node(key, dataset="german", split="s0", seed=1003, experiments=("A",), parents=()):
    return {"node_id": key, "kind": "prediction" if parents else "fit", "blocked_by": [],
            "dependencies": list(parents), "experiments": list(experiments),
            "context": {"dataset": dataset, "split_path": f"splits/{dataset}/{split}.json",
                        "training_seed": seed, "repeat_id": 0}}


class ControlledBatchTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"nodes": [
            node("fit"), node("prediction", parents=("fit",)), node("other experiment", experiments=("F",)),
            node("other seed", seed=1000), node("other split", split="s1"), node("other data", dataset="adult"),
            {"node_id": "historical", "context": None, "kind": "legacy_fit", "blocked_by": ["unimplemented"]},
        ]}
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        manifest_path = Path(temporary.name) / "manifest.json"
        manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        replace = patch.object(batch.controlled_campaign, "MANIFEST", manifest_path)
        replace.start()
        self.addCleanup(replace.stop)

    def test_first_batch_and_dataset_partitions(self):
        ids, counts = batch.select_batch(self.manifest)
        self.assertEqual(ids, ["fit", "prediction"])
        self.assertEqual(counts, {"fit": 1, "prediction": 1})
        self.assertEqual(len(batch.select_batch(self.manifest, "german", "s0")[0]), 4)
        self.assertEqual(len(batch.select_batch(self.manifest, "german")[0]), 5)

    def test_outside_dependency_is_rejected(self):
        self.manifest["nodes"][1]["dependencies"] = ["other data"]
        with self.assertRaisesRegex(ValueError, "outside its selection"):
            batch.select_batch(self.manifest)

    def test_preview_returns_blocker_status_without_execution(self):
        with patch.object(batch, "preview", return_value=1) as preview, \
                patch.object(batch.controlled_campaign, "main") as execute, redirect_stdout(io.StringIO()):
            self.assertEqual(batch.main([]), 1)
        preview.assert_called_once_with(self.manifest)
        execute.assert_not_called()

    def test_execute_uses_only_selected_ids_and_signed_ledger(self):
        with patch.object(batch.controlled_campaign, "main", return_value=0) as execute, redirect_stdout(io.StringIO()):
            self.assertEqual(batch.main(["--execute"]), 0)
        execute.assert_called_once_with(["--gates", str(batch.FROZEN), "--execute", "--nodes", "fit", "prediction"])

    def test_existing_retry_directive_and_failure_status_are_forwarded(self):
        with patch.object(batch.controlled_campaign, "main", return_value=1) as execute, redirect_stdout(io.StringIO()):
            self.assertEqual(batch.main(["--execute", "--retries", "reviewed.json"]), 1)
        execute.assert_called_once_with(["--gates", str(batch.FROZEN), "--retries", "reviewed.json",
                                        "--execute", "--nodes", "fit", "prediction"])

    def test_reconcile_after_normal_return_including_failed_stages(self):
        with patch.object(batch.controlled_campaign, "main", return_value=1), redirect_stdout(io.StringIO()), \
                patch("scripts.check_campaign_progress.main", return_value=0) as check:
            self.assertEqual(batch.main(["--execute", "--check-outcome"]), 0)
            check.assert_called_once_with(["--first"])
            check.reset_mock()
            check.return_value = 2
            self.assertEqual(batch.main(["--dataset", "german", "--split", "s0",
                                         "--execute", "--check-outcome"]), 2)
            check.assert_called_once_with(["--dataset", "german", "--split", "s0"])

    def test_reconcile_cannot_override_admission_failure_or_interruption(self):
        for error in (SystemExit(1), KeyboardInterrupt()):
            with self.subTest(error=error), patch.object(batch.controlled_campaign, "main", side_effect=error), \
                    patch("scripts.check_campaign_progress.main") as check, redirect_stdout(io.StringIO()):
                with self.assertRaises(type(error)):
                    batch.main(["--execute", "--check-outcome"])
                check.assert_not_called()

    def test_dataset_scope_must_be_explicit(self):
        with redirect_stderr(io.StringIO()):
            for args in (["--dataset", "german", "--execute"], ["--all-splits", "--execute"], ["--split", "s0"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    batch.main(args)
