"""Exercise all T2 request paths and replay saved pilot inputs without predictor fits."""
from collections import Counter
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from research.registry import LADDER
from research.run import configure_cpu
from scripts import legacy_dispatch as dispatch
from scripts.legacy_accounting import MANIFEST
from scripts.legacy_bind import ARCHIVE
from scripts.run_measured_pilot import ROOT, read


PILOT = ROOT / "artifacts/phase2-legacy-adult-rf42"


class DispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = read(ROOT / "docs/phase2/legacy_bindings_2026-12-13.json")["tasks"]
        cls.by_key = {(t["dataset"], t["legacy_seed"], t["family"], t["rung"]): t for t in cls.tasks}

    def test_bound_assignments_include_shared_aliases_and_d18(self):
        self.assertEqual(set(dispatch.ADAPTERS), set(LADDER))
        recipes = Counter(dispatch._recipe(t)["rung"] for t in self.tasks)
        self.assertEqual(recipes, {**dict.fromkeys(LADDER, 80), "german_group": 20, "historical": 100})
        for t in self.tasks:
            if len(t["rungs"]) == 2:
                self.assertEqual(t["rung"], "separated_rng")
                self.assertNotEqual(t["dataset"], "german")

    def test_noncanonical_alias_and_swapped_seed_roles_are_refused_before_preparation(self):
        alias = self.by_key["taiwan", 43, "TabNet", "separated_rng"]
        with self.assertRaisesRegex(ValueError, "rung"):
            dispatch.prepare_task({**alias, "rung": "german_group"}, None)
        for rung in ("historical", "separated_rng", "d18"):
            task = self.by_key["adult", 43, "TabNet", rung]
            for role in task["seed_roles"]:
                roles = {**task["seed_roles"], role: 999}
                with self.subTest(rung=rung, role=role), self.assertRaisesRegex(ValueError, "RNG roles"):
                    dispatch.prepare_task({**task, "seed_roles": roles}, None)

    def test_preparation_report_chain_is_complete_and_pinned(self):
        for ds in ("adult", "compas", "german", "taiwan"):
            cells = dispatch._evidence(ds, 46)
            self.assertEqual(len(cells), 7)
            self.assertEqual(cells["onehot"]["previous_preparation_id"], cells["joint_split"]["preparation_id"])
        with patch.object(dispatch, "_verified_json", return_value={"datasets": {"adult": {"42": {}}},
                                                                    "preceding_evidence_sha256": "0" * 64}) as pin:
            dispatch._evidence("adult", 42)
            self.assertEqual(pin.call_args_list[1].args[1], "0" * 64)

    @unittest.skipUnless(ARCHIVE.is_file() and MANIFEST.is_file(), "Needs archived data and bound split files")
    def test_all_german_rungs_use_the_bound_preparation_and_reject_data_changes_before_fit(self):
        for rung in LADDER:
            with self.subTest(rung=rung):
                task = self.by_key["german", 46, "TabNet", rung]
                prep = dispatch.prepare_task(task, ARCHIVE)
                prepare, _, sources = dispatch.ADAPTERS[rung]
                run = Mock(return_value=({}, {}))
                with patch.dict(dispatch.ADAPTERS, {rung: (prepare, run, sources)}):
                    dispatch.run_task(task, prep)
                    run.assert_called_once_with(prep, "TabNet")
                    part = prep.parts["test"]
                    for field in ("rows", "y", "a", "x"):
                        original = getattr(part, field)
                        replacement = original.copy()
                        replacement.flat[0] += 1
                        with patch.object(part, field, replacement), self.assertRaises(ValueError):
                            dispatch.run_task(task, prep)
                    self.assertEqual(run.call_count, 1)

    @unittest.skipUnless(ARCHIVE.is_file() and PILOT.is_dir(), "Needs saved RF historical and D18 pilots")
    def test_historical_and_d18_replay_share_inputs_and_reject_changed_draws_or_outputs(self):
        with patch.dict(os.environ, LOKY_MAX_CPU_COUNT="6"):
            configure_cpu(6)
            baseline = self.by_key["adult", 42, "RF", "historical"]
            prepared = dispatch.prepare_task(baseline, ARCHIVE)
            for rung in ("historical", "d18"):
                task = self.by_key["adult", 42, "RF", rung]
                meta = read(PILOT / rung / "stages.json")
                with np.load(PILOT / rung / "predictions.npz", allow_pickle=False) as saved:
                    arrays = dict(saved)
                dispatch.audit_inputs(task, prepared, meta, arrays)
                for key in ("train_ordinals", "test_y", "validation_a"):
                    changed = dict(arrays)
                    changed[key] = arrays[key].copy()
                    changed[key][0] += 1
                    with self.subTest(rung=rung, key=key), self.assertRaisesRegex(ValueError, key):
                        dispatch.audit_inputs(task, prepared, meta, changed)
            with self.assertRaisesRegex(ValueError, "D18"):
                dispatch.audit_inputs(task, prepared, meta, {**arrays, "d18_fit_ordinals": arrays["d18_fit_ordinals"][::-1]})
            meta["d18_sampling"]["training_multiplicities"][0] += 1
            with self.assertRaisesRegex(ValueError, "multiplicities"):
                dispatch.audit_inputs(task, prepared, meta, arrays)
            prepare, _, sources = dispatch.ADAPTERS["historical"]
            run = Mock()
            with patch.dict(dispatch.ADAPTERS, historical=(prepare, run, sources)):
                with self.assertRaisesRegex(ValueError, "accounting"):
                    dispatch.run_task({**task, "sampling_plan_sha256": "0" * 64}, prepared)
                run.assert_not_called()
                dispatch.run_task(task, prepared)
                run.assert_called_once_with(prepared, "RF", d18=True)


if __name__ == "__main__":
    unittest.main()
