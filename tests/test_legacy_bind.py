"""The historical request inventory must preserve assignments without executing any model."""
from copy import deepcopy
import csv
import unittest
from unittest.mock import patch

from scripts import legacy_bind as binder


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.accounting = binder.read(binder.ROOT / binder.legacy_rung_protocol.ACCOUNTING)
        cls.protocol = binder.read(binder.RUNG_PROTOCOL)
        cls.context = "a" * 64
        cls.tasks = binder.bind_tasks(cls.accounting, cls.protocol, cls.context)

    def test_all_memberships_resolve_once_and_identity_includes_context(self):
        self.assertEqual(len(self.tasks), 600)
        self.assertEqual(len({task["binding_id"] for task in self.tasks}), 600)
        self.assertEqual(sum(len(task["rungs"]) for task in self.tasks), 640)
        aliases = [task for task in self.tasks if len(task["rungs"]) > 1]
        self.assertEqual(len(aliases), 60)
        self.assertTrue(all(t["dataset"] != "german" and t["rung"] == "separated_rng" for t in aliases))
        for task in self.tasks:
            self.assertEqual(task["binding_id"], binder.canonical_hash({k: v for k, v in task.items()
                                                                        if k != "binding_id"}))
        shuffled = deepcopy(self.accounting)
        shuffled["workload"]["tasks"].reverse()
        self.assertEqual(self.tasks, binder.bind_tasks(shuffled, self.protocol, self.context))
        changed = binder.bind_tasks(shuffled, self.protocol, "b" * 64)
        self.assertTrue(all(a["binding_id"] != b["binding_id"] for a, b in zip(self.tasks, changed, strict=True)))

    def test_guard_support_is_conditional_on_usable_inputs(self):
        main = [t for t in self.tasks if t["kind"] == "legacy_task"]
        self.assertEqual(sum(t["guard_support_eligible"] for t in main), 420)
        self.assertEqual(sum(t["minimum_validation_group"] < 50 for t in main), 160)
        protocol = deepcopy(self.protocol)
        protocol["ceo_counts"]["raw_candidate_requests"] -= 3
        with self.assertRaisesRegex(ValueError, "CEO support"):
            binder.bind_tasks(self.accounting, protocol, self.context)

    def test_d18_uses_the_same_baseline_recipe_and_one_draw_per_split(self):
        index = {t["node_id"]: t for t in self.tasks}
        branch = [t for t in self.tasks if t["rung"] == "d18"]
        self.assertEqual(len(branch), 20)
        self.assertEqual(len({t["sampling_plan_sha256"] for t in branch}), 5)
        self.assertEqual(len({t["comparator_binding_id"] for t in branch}), 20)
        for task in branch:
            baseline = index[task["comparator_task_id"]]
            self.assertEqual(baseline["rung"], "historical")
            self.assertEqual(task["comparator_binding_id"], baseline["binding_id"])
            for key in ("dataset", "family", "partition_id", "legacy_seed"):
                self.assertEqual(task[key], baseline[key])
            seed = task["legacy_seed"]
            self.assertEqual(task["seed_roles"], {"sampler_seed": 6000, "split_seed": seed,
                                                 "training_seed": 42 if task["family"] == "TabNet" else seed})

    def test_historical_seed_roles_and_partition_transitions(self):
        ladder = {t["rung"]: t for t in self.tasks if t["dataset"] == "german" and
                  t["family"] == "TabNet" and t["legacy_seed"] == 46}
        self.assertEqual(ladder["historical"]["seed_roles"],
                         dict(split_seed=46, training_seed=42, adb_training_seed=46, prediction_seed=46))
        self.assertEqual(ladder["german_group"]["seed_roles"], ladder["separated_rng"]["seed_roles"])
        self.assertNotEqual(ladder["german_group"]["partition_id"], ladder["separated_rng"]["partition_id"])
        records = self.protocol["partitions"]
        self.assertEqual(records[ladder["german_group"]["partition_id"]]["partition_ordinals_sha256"],
                         records[ladder["separated_rng"]["partition_id"]]["partition_ordinals_sha256"])
        self.assertIsNone(ladder["german_group"]["split_manifest_id"])
        self.assertEqual(ladder["onehot"]["partition_id"], ladder["joint_60_20_20_split"]["partition_id"])
        self.assertEqual(ladder["onehot"]["seed_roles"],
                         dict(split_seed=2004, training_seed=1004, adb_training_seed=1004, prediction_seed=3000))

    def test_saved_inventory_links_corrected_rungs_to_the_exact_t1_splits(self):
        report = binder.read(binder.ROOT / "docs/phase2/legacy_bindings_2026-12-13.json")
        self.assertEqual(report["context_id"], binder.canonical_hash(report["context"]))
        self.assertEqual(report["tasks"], binder.bind_tasks(self.accounting, self.protocol, report["context_id"]))
        self.assertEqual(report["report_id"], binder.canonical_hash({k: v for k, v in report.items()
                                                                    if k != "report_id"}))
        with (binder.ROOT / "paper/tables/experiment-t1-splits.tsv").open(encoding="utf-8") as stream:
            splits = {(r["dataset"], int(r["split_seed"])): r["split_manifest_id"]
                      for r in csv.DictReader(stream, delimiter="\t") if r["partition"] == "test"}
        count = 0
        for t in report["tasks"]:
            if t["rung"] in ("joint_60_20_20_split", "onehot"):
                key = t["dataset"], 2000 + t["legacy_seed"] - 42
                self.assertEqual(t["split_manifest_id"], splits[key])
                count += 1
            else:
                self.assertIsNone(t["split_manifest_id"])
        self.assertEqual(count, 160)

    def test_swapped_d18_match_and_model_seed_fail(self):
        for key, value in (("comparator_task_id", None), ("effective_model_seed", 999)):
            changed = deepcopy(self.accounting)
            branch = [t for t in changed["workload"]["tasks"] if t["kind"] == "legacy_fit"]
            branch[0][key] = branch[1][key] if value is None else value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "D18"):
                binder.bind_tasks(changed, self.protocol, self.context)

    def test_duplicate_node_or_alias_on_different_partitions_fails(self):
        changed = deepcopy(self.accounting)
        tasks = changed["workload"]["tasks"]
        tasks[0] = tasks[1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            binder.bind_tasks(changed, self.protocol, self.context)
        protocol = deepcopy(self.protocol)
        cell = protocol["bindings"]["adult/42"]
        cell["german_group"] = cell["onehot"]
        with self.assertRaisesRegex(ValueError, "Aliased"):
            binder.bind_tasks(self.accounting, protocol, self.context)

    def test_failed_environment_check_cannot_issue_bindings(self):
        with (patch.dict(binder.os.environ, LOKY_MAX_CPU_COUNT="6"),
              patch.object(binder.legacy_accounting, "build_report", side_effect=ValueError("machine mismatch")),
              patch.object(binder, "bind_tasks") as bind):
            with self.assertRaisesRegex(ValueError, "machine mismatch"):
                binder.build_report()
            bind.assert_not_called()

    @unittest.skipUnless((binder.ROOT / "data/raw/adult_full_dataset.csv").is_file(), "Needs the pinned Adult CSV")
    def test_d18_draw_order_is_checked_on_all_five_real_partitions(self):
        adult = deepcopy(self.accounting["historical_partitions"]["adult"])
        labels = binder.load_dataset("adult").labels
        binder.verify_d18_draws(adult, labels)
        adult[-1]["d18"]["shuffled_training_rows_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "training order"):
            binder.verify_d18_draws(adult, labels)


if __name__ == "__main__":
    unittest.main()
