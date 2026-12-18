"""Read-only checks of the legacy accounting against the approved L/D18 design."""

from collections import Counter
from copy import deepcopy
from itertools import product
import unittest

from research.artifacts import canonical_hash
from research.registry import _Builder
from scripts.legacy_accounting import account_legacy_nodes, attach_branch_counts


DATASETS = ("adult", "compas", "german", "taiwan")
FAMILIES = ("RF", "XGBoost", "LightGBM", "TabNet")
SEEDS = range(42, 47)
RUNGS = ("historical", "favorable_labels", "training_only_preprocessing",
         "single_protected_and_truthful_labels", "separated_rng", "german_group",
         "joint_60_20_20_split", "onehot")


def bound_legacy_nodes():
    # Use the real planning registry, then apply the campaign's blocked-node
    # representation. These tests need neither local datasets nor model fits.
    builder = _Builder({})
    builder.legacy()
    result = []
    for planned in builder.nodes.values():
        node = {key: planned[key] for key in ("node_id", "kind", "spec", "dependencies", "experiments")}
        node.update(memberships=sorted(planned["memberships"]), context=None, scientific_id=None,
                    blocked_by=planned["execution_blocked_by"].copy())
        result.append(node)
    return result


def rehash(node):
    node["node_id"] = canonical_hash({key: node[key] for key in ("kind", "spec", "dependencies")})


class LegacyAccountingTests(unittest.TestCase):
    def setUp(self):
        self.nodes = bound_legacy_nodes()

    def test_all_cells_rungs_and_noop_aliases_accounted_for_once(self):
        before = deepcopy(self.nodes)
        result = account_legacy_nodes(self.nodes)
        self.assertEqual(self.nodes, before)
        main = [row for row in result["tasks"] if row["kind"] == "legacy_task"]
        self.assertEqual(len(main), 580)
        self.assertEqual(len({row["node_id"] for row in main}), 580)
        memberships = {}
        for row in main:
            cell = (row["dataset"], row["family"], row["legacy_seed"])
            for rung in row["rungs"]:
                key = (*cell, rung)
                self.assertNotIn(key, memberships)
                memberships[key] = row["node_id"]
            if len(row["rungs"]) > 1:
                self.assertIn(row["dataset"], ("adult", "compas", "taiwan"))
                self.assertEqual(row["rungs"], ["separated_rng", "german_group"])
        self.assertEqual(set(memberships), set(product(DATASETS, FAMILIES, SEEDS, RUNGS)))
        for ds, family, seed in product(DATASETS, FAMILIES, SEEDS):
            a = memberships[ds, family, seed, "separated_rng"]
            b = memberships[ds, family, seed, "german_group"]
            self.assertEqual(a == b, ds != "german")
        self.assertEqual(Counter(row["family"] for row in main), dict.fromkeys(FAMILIES, 145))

    def test_workload_counts_separate_predictors_transforms_and_candidate_slots(self):
        result = account_legacy_nodes(self.nodes)
        totals = result["totals"]
        expected = {"main_tasks": 580, "rung_memberships": 640, "aliased_memberships": 60, "d18_tasks": 20,
                    "baseline": 580, "reweighted": 580, "adb": 580, "d18_baseline": 20,
                    "predictor_requests": 1760, "reweighing_transforms": 580, "ceo_candidate_slots": 1740,
                    "guard_refits": 0}
        self.assertEqual({key: totals[key] for key in expected}, expected)
        for ds in DATASETS:
            self.assertEqual(result["by_dataset"][ds]["main_tasks"], 160 if ds == "german" else 140)
            self.assertEqual(result["by_dataset"][ds]["d18_tasks"], 20 if ds == "adult" else 0)

    def test_d18_side_branch_matches_an_unbalanced_historical_comparator(self):
        result = account_legacy_nodes(self.nodes)
        d18 = [row for row in result["tasks"] if row["kind"] == "legacy_fit"]
        self.assertEqual(Counter((row["family"], row["legacy_seed"]) for row in d18),
                         Counter(product(FAMILIES, SEEDS)))
        rows = {row["node_id"]: row for row in result["tasks"]}
        self.assertEqual(len({row["comparator_task_id"] for row in d18}), 20)
        for row in d18:
            self.assertEqual((row["dataset"], row["rungs"]), ("adult", []))
            comparator = rows[row["comparator_task_id"]]
            self.assertEqual((comparator["dataset"], comparator["family"], comparator["legacy_seed"],
                              comparator["kind"], comparator["rungs"]),
                             ("adult", row["family"], row["legacy_seed"], "legacy_task", ["historical"]))

    def test_guard_support_bounds_and_shared_raw_candidates(self):
        # Two seeds per dataset are just below the support cutoff and three
        # are exactly at it. Each historical partition serves four families.
        partitions = {ds: [{"legacy_seed": seed, "minimum_validation_group": 49 if seed < 44 else 50}
                           for seed in SEEDS] for ds in DATASETS}
        work = account_legacy_nodes(self.nodes)
        counts = attach_branch_counts(work, partitions)
        self.assertEqual(counts["historical_support_skip"], 32)
        self.assertEqual(counts["historical_support_pass"], 48)
        self.assertEqual(counts["corrected_tasks_without_verified_partition"], 500)
        self.assertEqual(counts["guarded_candidate_requests_lower"], 144)
        self.assertEqual(counts["guarded_candidate_requests_upper"], 1644)
        raw = counts["raw_candidate_accounting_scenario"]
        self.assertEqual(raw["candidate_requests"], 1740)
        self.assertEqual(raw["extra_over_guarded_lower"], 1740 - 1644)
        self.assertEqual(raw["extra_over_guarded_upper"], 1740 - 144)
        for task in work["tasks"]:
            if task["kind"] == "legacy_fit":
                self.assertEqual(task["operations"]["ceo_candidate_slots"], 0)
                self.assertNotIn("tag_guard_candidate_requests_if_reached", task)
            elif task["rungs"] == ["historical"]:
                self.assertEqual(task["tag_guard_candidate_requests_if_reached"],
                                 3 if task["legacy_seed"] >= 44 else 0)
            else:
                self.assertIsNone(task["tag_guard_candidate_requests_if_reached"])

    def test_missing_leaf_and_equal_size_duplicate_inventory_rejected(self):
        branch = next(node for node in self.nodes if node["kind"] == "legacy_fit")
        missing = [node for node in self.nodes if node is not branch]
        with self.assertRaises(ValueError):
            account_legacy_nodes(missing)
        with self.assertRaises(ValueError):
            account_legacy_nodes(missing + [missing[-1]])

    def test_alias_moved_to_wrong_rung_rejected_even_with_same_total_memberships(self):
        alias = next(node for node in self.nodes if len(node["memberships"]) == 2)
        moved = next(member for member in alias["memberships"] if member.endswith(":german_group"))
        alias["memberships"].remove(moved)
        prefix = moved.rsplit(":", 1)[0]
        historical = next(node for node in self.nodes if f"{prefix}:historical" in node["memberships"])
        historical["memberships"].append(moved)
        with self.assertRaises(ValueError):
            account_legacy_nodes(self.nodes)

    def test_german_change_must_keep_the_pre_split_correction_flags(self):
        rung = next(node for node in self.nodes if node["memberships"] == ["german:42:RF:german_group"])
        rung["spec"]["corrections"]["joint_60_20_20_split"] = True
        rehash(rung)
        with self.assertRaises(ValueError):
            account_legacy_nodes(self.nodes)

    def test_comparator_must_match_even_if_the_id_and_edge_agree(self):
        branch = next(node for node in self.nodes if node["kind"] == "legacy_fit")
        comparator = next(node for node in self.nodes if
                          node["memberships"] == ["adult:46:TabNet:historical"])
        self.assertNotEqual(branch["spec"]["comparator_task_id"], comparator["node_id"])
        branch["spec"]["comparator_task_id"] = comparator["node_id"]
        branch["dependencies"] = [comparator["node_id"]]
        rehash(branch)
        with self.assertRaises(ValueError):
            account_legacy_nodes(self.nodes)

    def test_rehashed_d18_seed_or_sampling_drift_rejected(self):
        index = next(i for i, node in enumerate(self.nodes) if node["kind"] == "legacy_fit")
        for key, value in (("sampler_seed", 42), ("validation_and_test_balanced", True),
                           ("sampling", "replace_training_set_with_balanced_sample")):
            with self.subTest(key=key):
                nodes = self.nodes.copy()
                nodes[index] = deepcopy(nodes[index])
                nodes[index]["spec"][key] = value
                rehash(nodes[index])
                with self.assertRaises(ValueError):
                    account_legacy_nodes(nodes)

    def test_legacy_execution_or_scientific_binding_cannot_be_claimed(self):
        for field, value in (("blocked_by", []), ("context", {"dataset": "adult"}), ("scientific_id", "0" * 64)):
            with self.subTest(field=field):
                nodes = [dict(self.nodes[0], **{field: value}), *self.nodes[1:]]
                with self.assertRaises(ValueError):
                    account_legacy_nodes(nodes)


if __name__ == "__main__":
    unittest.main()
