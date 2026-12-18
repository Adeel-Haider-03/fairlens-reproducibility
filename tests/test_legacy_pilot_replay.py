"""Check T2 replay against saved pilots without fitting a predictor or writing attempts."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import legacy_pilot_replay as replay


class PilotReplayTests(unittest.TestCase):
    def test_extra_files_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in replay.PAYLOAD | {"interrupted.json"}:
                (root / name).touch()
            with self.assertRaisesRegex(ValueError, "inventory"):
                replay._inventory(root, replay.PAYLOAD)

    def test_timing_report_pins_are_required(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "timing report"):
                next(replay._payloads())

    def test_different_recomputed_metrics_rejected(self):
        stream = BytesIO()
        np.savez(stream, fixture=np.zeros(2))
        blobs = {"stages.json": b'{"stages":{}}', "metrics.json": b'{"saved":1}', "predictions.npz": stream.getvalue()}
        with (patch.object(replay, "_payloads", return_value=[("node", "report", blobs)]),
              patch("scripts.legacy_dispatch.prepare_task"),
              patch("scripts.legacy_results.analyze", return_value=({"saved": 1.000001}, {}))):
            with self.assertRaisesRegex(ValueError, "metrics differ"):
                replay.replay_pilots([{"node_id": "node"}], None)

    @unittest.skipUnless((replay.ROOT / "artifacts/phase2-legacy-adult-rf42").is_dir(), "Private timing pilots")
    def test_private_pilot_checksums_include_logs(self):
        original = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: b"changed" if p.name == "run.log" else original(p)):
            with self.assertRaisesRegex(ValueError, "payload checksums"):
                next(replay._payloads())

    @unittest.skipUnless((replay.ROOT / "artifacts/phase2-legacy-adult-rf42").is_dir(), "Private timing pilots")
    def test_all_saved_outputs_replay_with_fixture_inputs_and_remain_masked(self):
        # Isolate payload replay from the live laptop/archive checks. Use the
        # actual guarded decisions, source identities, predictions and metrics.
        tasks = json.loads((replay.ROOT / "docs/phase2/legacy_bindings_2026-12-13.json").read_bytes())["tasks"]
        fixtures = {}
        for node, _, blobs in replay._payloads():
            meta = json.loads(blobs["stages.json"])
            with np.load(BytesIO(blobs["predictions.npz"]), allow_pickle=False) as saved:
                val = SimpleNamespace(rows=saved["validation_ordinals"], y=saved["validation_y"],
                                      a=saved["validation_a"])
            fixtures[node] = SimpleNamespace(metadata=meta["preparation"], parts={"validation": val})
        with (patch("scripts.legacy_dispatch.prepare_task", side_effect=lambda task, _: fixtures[task["node_id"]]),
              patch("scripts.legacy_results.audit_inputs"), patch("scripts.legacy_dispatch.run_task") as fit):
            result = replay.replay_pilots(tasks, None)
        fit.assert_not_called()
        self.assertEqual((result["payloads_verified"], result["stages_verified"]), (6, 36))
        self.assertEqual(result["predictor_fit_attempts"], 0)
        for pilot in result["pilots"].values():
            for row in pilot["outputs"].values():
                self.assertEqual(set(row), {"run_id", "status", "source_artifact_id", "source_stage"})
                self.assertEqual(row["status"], "success")


if __name__ == "__main__":
    unittest.main()
