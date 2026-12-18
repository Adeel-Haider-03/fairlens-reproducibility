"""F1 comparison integrity, including marginals, arm reuse and guard accountability."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np

from scripts import f1_inputs as reader
from scripts.paired_statistics import PredictionRun


def receipt(name, seed):
    key = f"{name}-{seed}"
    return dict(system=name, training_seed=seed, prediction_status="completed", fit_status="success",
                fit_node_id=key + "-fit-node", fit_run_id=key + "-fit-run",
                prediction_node_id=key + "-pred-node", prediction_run_id=key + "-pred-run",
                predictions_sha256=key + "-digest")


def output(item):
    values = np.array([.1, .5, .4, .8])
    semantics = ("decision_probability" if item["system"].startswith(("TO(", "EG-"))
                 else "outcome_probability")
    return PredictionRun(run_id=item["prediction_run_id"], block_id=item["training_seed"],
                         observation_ids=np.arange(4), entity_ids=np.array([0, 0, 1, 2]),
                         groups=np.array([0, 0, 1, 1]), y_true=np.array([0, 0, 0, 1]),
                         decisions=(values >= .5).astype(int), scores=values, score_semantics=semantics)


def comparison(contrast="C1", tag="RF", missing=()):
    a, b = reader.PAIRS[contrast, tag]
    left, right = ([receipt(n, s) for s in reader.SEEDS] for n in (a, b))
    for x, y in zip(left, right):
        if contrast == "C5":
            x.update({"parent_" + k: y[k] for k in reader.c7.PARENT_IDS})
        if x["training_seed"] in missing:
            x.update(prediction_status="blocked", fit_status="failed", fit_failure_class="numerical")
            x.pop("predictions_sha256")
    runs = [[output(i) for i in items if i["prediction_status"] == "completed"] for items in (left, right)]
    account = dict(manifest_id="id", gates_sha256="gates", split_manifest_id="split", split_sha256="sha",
                   test_rows=4, test_entities=3, inputs=left + right,
                   paired_seeds=sorted(set(reader.SEEDS) - set(missing)), excluded_seeds=sorted(missing),
                   arms={a: reader.c5._counts(left), b: reader.c5._counts(right)})
    if contrast != "C1":
        account["seed_stability"] = {name: dict(training_seeds_observed=len(rows), distinct_score_vectors=1,
                                                 distinct_decision_vectors=1, training_seed_insensitivity_verified=False)
                                     for name, rows in zip((a, b), runs)}
    return contrast, tag, *runs, account


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.inventory = reader._Inventory("german", {})

    def test_complete_main_roster_and_preservation_of_marginals(self):
        self.assertEqual(len(reader.PAIRS), 39)
        self.assertEqual(len(reader.SYSTEMS), 32)
        self.assertEqual(sum(n.startswith("Guard[") for n in reader.SYSTEMS), 4)
        self.assertEqual(reader.SEEDS, tuple(range(1000, 1030)))
        c, tag, left, right, account = comparison("C5", "ceo-b-rf", [1000, 1019])
        original = deepcopy(account)
        self.inventory.check(c, tag, left, right, account)
        self.assertEqual((len(left), len(right)), (28, 30))
        self.assertEqual(len(self.inventory.signatures["B-RF"]), 30)
        self.assertEqual(account, original)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.inventory.check(c, tag, left, right, account)

    def test_reject_changed_seed_inventory_or_child_parent(self):
        for field, value in (("paired_seeds", list(reader.SEEDS)), ("excluded_seeds", [])):
            c, tag, left, right, account = comparison("C5", "ceo-b-rf", [1000])
            account[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "matched inventory"):
                reader._Inventory("german", {}).check(c, tag, left, right, account)
        c, tag, left, right, account = comparison("C5", "ceo-b-rf", [1000])
        account["inputs"][0]["parent_fit_run_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "parent lineage"):
            self.inventory.check(c, tag, left, right, account)

    def test_rows_groups_semantics_and_observed_counts_must_agree(self):
        for k, changed in (("groups", np.ones(4)), ("observation_ids", np.arange(4)[::-1]),
                           ("entity_ids", np.arange(4)), ("y_true", np.ones(4)),
                           ("score_semantics", "decision_probability"), ("decisions", np.zeros(4))):
            c, tag, left, right, account = comparison()
            right[-1] = replace(right[-1], **{k: changed})
            with self.subTest(k=k), self.assertRaises(ValueError):
                reader._Inventory("german", {}).check(c, tag, left, right, account)
        c, tag, left, right, account = comparison("C4", "eg-rf-b")
        account["seed_stability"]["EG-RF"]["distinct_score_vectors"] = 2
        with self.assertRaisesRegex(ValueError, "vector counts"):
            self.inventory.check(c, tag, left, right, account)

    def test_reused_system_requires_identical_receipts_and_vectors(self):
        for change in ("receipt", "vector", "split"):
            inv = reader._Inventory("german", {})
            inv.check(*comparison())
            c, tag, left, right, account = comparison("C4", "eg-rf-b")
            if change == "receipt":
                account["inputs"][30]["predictions_sha256"] = "different"
            elif change == "vector":
                right[0].scores[0] = .12
            else:
                account["split_sha256"] = "different"
            with self.subTest(change=change), self.assertRaises(ValueError):
                inv.check(c, tag, left, right, account)

    def test_same_attempt_cannot_be_assigned_to_another_seed_or_dataset(self):
        item = receipt("B-LR", 1000)
        self.inventory._merge("B-LR", 1000, item)
        with self.assertRaisesRegex(ValueError, "attempt reused"):
            self.inventory._merge("B-LR", 1001, item | {"training_seed": 1001})
        with self.assertRaisesRegex(ValueError, "attempt reused"):
            reader._Inventory("adult", self.inventory.attempts)._merge("B-LR", 1000, item)

    def test_guard_selection_must_match_active_source_and_saved_arrays(self):
        a, b, guard = reader.c7.CANDIDATE, reader.c7.FALLBACK, "Guard[25]"
        sources = {name: [receipt(name, s) for s in reader.SEEDS] for name in (a, b)}
        items = {}
        vectors = self.inventory.signatures
        vectors[a], vectors[b], vectors[guard] = {}, {}, {}
        for candidate, fallback in zip(sources[a], sources[b]):
            seed = candidate["training_seed"]
            vectors[a][seed], vectors[b][seed] = ("a", "x"), ("b", "y")
            selected = candidate if seed % 2 else fallback
            vectors[guard][seed] = vectors[selected["system"]][seed]
            item = dict(threshold=25, selected_role="candidate" if seed % 2 else "fallback",
                        gates={"support": {"passed": True}}, triggers=[])
            for role, source in (("candidate", candidate), ("fallback", fallback), ("selected", selected)):
                item[role + "_status"] = "success"
                item[role + "_run_id"] = source["prediction_run_id"]
                item[role + "_node_id"] = source["prediction_node_id"]
            items[seed] = item
        account = {"policy": reader.c7._policy_summary(25, list(items.values())), "policy_sources": sources}
        self.inventory._guard(guard, items, account)
        vectors[guard][1000] = vectors[a][1000]
        with self.assertRaisesRegex(ValueError, "selected source"):
            self.inventory._guard(guard, items, account)
        vectors[guard][1000] = vectors[b][1000]
        items[1000]["selected_run_id"] = sources[a][0]["prediction_run_id"]
        with self.assertRaisesRegex(ValueError, "selected source"):
            self.inventory._guard(guard, items, account)

    def test_incomplete_stream_fails_even_after_yielding_valid_comparison(self):
        c, tag, left, right, account = comparison()
        with patch.object(reader.reliability_a, "comparisons",
                          return_value=[(c, ("german", tag, left, right, account))]):
            stream = reader.iter_pairs(".", ["german"])
            result = next(stream)
            self.assertEqual(result[:3], ("german", c, tag))
            self.assertIs(result[-1], account)
            with self.assertRaisesRegex(ValueError, "Incomplete F1"):
                next(stream)
        for selection in ([], ["german", "german"], ["unknown"]):
            with self.assertRaisesRegex(ValueError, "distinct"):
                next(reader.iter_pairs(".", selection))
