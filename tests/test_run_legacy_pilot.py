"""Bounded-pilot checks that must hold before a real predictor is called."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from scripts.legacy_balancing import make_d18_plan
from scripts.legacy_partition_accounting import _row_digest
from scripts.run_legacy_pilot import check_preparation, outcome, run


class PilotTests(TestCase):
    def test_held_out_alignment_and_archived_draws_checked_before_fit(self):
        y = np.array([0, 1, 0, 0, 1, 0])
        a = np.array([1, 1, 0, 0, 1, 0])
        rows = {"train": np.array([1, 0, 3, 2]), "validation": np.array([5]), "test": np.array([4])}
        parts = {k: SimpleNamespace(rows=v, y=y[v], a=a[v]) for k, v in rows.items()}
        cell = {"partition_ordinals_sha256": {k: _row_digest(v) for k, v in rows.items()},
                "d18": {"shuffled_training_rows_sha256": make_d18_plan(parts["train"].rows, parts["train"].y)
                        .metadata["shuffled_training_rows_sha256"]}}
        prepared = SimpleNamespace(parts=parts)
        check_preparation(prepared, cell, (y, a))
        parts["test"].a[0] = 0
        with self.assertRaisesRegex(ValueError, "test row order"):
            check_preparation(prepared, cell, (y, a))
        parts["test"].a[0] = 1
        cell["d18"]["shuffled_training_rows_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sampler disagrees"):
            check_preparation(prepared, cell, (y, a))

    def test_partial_and_substituted_runs_stay_visible(self):
        def row(n):
            return {"audit": {"predictor_fit_attempts": n, "stage_statuses": {"baseline": "success"},
                              "status_counts": {"success": 1}}, "majority_fallbacks": []}
        branches = {"historical": row(3), "d18": row(1)}
        self.assertEqual(outcome(branches)["status"], "complete")
        branches["d18"]["majority_fallbacks"].append("d18_baseline")
        self.assertEqual(outcome(branches)["status"], "partial")
        branches["d18"]["majority_fallbacks"].clear()
        branches["historical"]["audit"]["stage_statuses"]["adb"] = "failed"
        self.assertEqual(outcome(branches)["status"], "partial")

    def test_existing_attempt_cannot_start_another_fit(self):
        with tempfile.TemporaryDirectory() as d, mock.patch("scripts.run_legacy_pilot.inputs") as inspect:
            with self.assertRaisesRegex(ValueError, "already exists"):
                run(Path(d), Path("unused"))
            inspect.assert_not_called()
