"""P prediction-only inventory, failure propagation, frozen replays and decision bounds."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import p_predictions as reader


def planned(ds):
    nodes, fixed, requests = reader._plan(ds)
    for node in nodes.values():
        node["context"] = dict(dataset=ds, training_seed=1000, encoding="onehot", include_protected=True,
                               repeat_id=0, threads=6)
    return nodes, fixed, requests


class AssignmentTests(unittest.TestCase):
    def test_only_predictions_have_p_membership(self):
        stages = set()
        for ds in reader.reader.DATASETS:
            nodes, _, _ = planned(ds)
            fixed, requests, _, keys = reader._select(nodes, ds)
            self.assertFalse(keys & stages)
            stages.update(keys)
            self.assertEqual(set(fixed), set(reader.registry.CORE))
            self.assertEqual(len(requests), 14)
            self.assertEqual(sum("P" in n["experiments"] for n in nodes.values()), 420)
            for name, (fit, predictions) in requests.items():
                self.assertNotIn("P", fit["experiments"])
                self.assertEqual(set(predictions), set(range(3000, 3030)))
                for seed, request in predictions.items():
                    self.assertEqual(request["spec"]["prediction_seed"], seed)
                    self.assertEqual(request["dependencies"], [fit["node_id"]])
                    self.assertIn("P", request["experiments"])
                    self.assertEqual("B" in request["experiments"], seed == 3000)
                if name.startswith("EG-"):
                    self.assertEqual(fit["spec"]["system"], name)
                    self.assertEqual(fit["spec"]["split_seed"], 2000)
                else:
                    method, parent = name[:-1].split("(")
                    self.assertEqual(fit["spec"]["method"], method)
                    self.assertEqual(fit["spec"]["fit_partition"], "validation")
                    self.assertEqual(fit["spec"]["parent_fit_id"], fixed[parent][0]["node_id"])
                    self.assertEqual(fit["dependencies"], [fixed[parent][1]["node_id"]])
        self.assertEqual(len(stages), 1784)

    def test_missing_request_changed_seed_fit_or_parent_is_rejected(self):
        nodes, fixed, requests = planned("german")
        fit, seeds = requests["CEO(B-RF)"]
        for key, field, value in (
                (fit, "experiments", ["B", "P"]), (seeds[3000], "experiments", ["B"]),
                (fit, "dependencies", [fixed["RW-RF"][1]]),
                (seeds[3007], "dependencies", [requests["TO(B-RF)"][0]]),
                (seeds[3029], "spec", nodes[seeds[3029]]["spec"] | {"prediction_seed": 3028})):
            changed = deepcopy(nodes)
            changed[key][field] = value
            with self.subTest(field=field, key=key), self.assertRaisesRegex(ValueError, "incompatible P"):
                reader._select(changed, "german")
        del nodes[seeds[3009]]
        with self.assertRaisesRegex(ValueError, "missing P"):
            reader._select(nodes, "german")

    def test_one_failed_fit_leaves_thirty_blocked_predictions(self):
        nodes, _, requests = planned("adult")
        name = "EG-RF"
        fit, seeds = requests[name]
        request = nodes[fit], {s: nodes[k] for s, k in seeds.items()}
        rows = {k: {"run_id": k, "status": "failed", "checksums": {"failure.json": k}}
                for k in (fit, *seeds.values())}
        kinds = {fit: "numerical", **dict.fromkeys(seeds.values(), "dependency")}
        roots = {k: {"run_id": fit} for k in rows}

        def collect():
            return reader._system(None, name, request, rows, kinds, roots, {}, {}, {}, {}, {}, None)

        runs, inputs = collect()
        self.assertFalse(runs)
        self.assertEqual(len(inputs), 30)
        self.assertEqual({i["fit_run_id"] for i in inputs.values()}, {fit})
        self.assertEqual({i["root_failure"]["run_id"] for i in inputs.values()}, {fit})
        self.assertEqual({i["prediction_status"] for i in inputs.values()}, {"blocked"})
        self.assertEqual({i["prediction_seed"] for i in inputs.values()}, set(range(3000, 3030)))
        kinds[seeds[3002]] = "numerical"
        with self.assertRaisesRegex(ValueError, "failed fit"):
            collect()

    def test_invalid_requests_and_executor_lease_rejected(self):
        with TemporaryDirectory() as folder:
            for selection in ([], ["compas", "compas"], ["unknown"]):
                with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "distinct"):
                    next(reader.iter_p_datasets(folder, selection))
            (Path(folder) / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "executor lease"):
                next(reader.iter_p_datasets(folder))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.population, self.arrays = {}, {}
        for part, n in (("validation", 6), ("test", 8)):
            ids, labels, groups = np.arange(n), np.arange(n) % 2, np.arange(n) // 2 % 2
            self.population[part] = ids, labels, groups, ids
            for key, values in (("sample_ids", ids), ("y_true", labels), ("groups", groups),
                                ("labels", labels), ("scores", np.linspace(.1, .9, n))):
                self.arrays[f"{part}_{key}"] = values.copy()

    def test_both_eg_partitions_retain_raw_mixture_and_correction(self):
        diag = {"mixture_weights": {"0": 1.}, "eg_probability_observations": {}}
        for part in reader.PARTS:
            raw = self.arrays[f"{part}_scores"].copy()
            raw[-1] = np.nextafter(1., 2.)
            scores, audit = reader.classical.canonicalize_eg_decision_probabilities(raw, [1.])
            diag["eg_probability_observations"][audit["raw_sha256"]] = audit
            self.arrays[f"{part}_scores"] = scores
            self.arrays[f"{part}_extra_raw_eg_decision_probabilities"] = raw
            self.arrays[f"{part}_extra_eg_upper_endpoint_correction"] = raw > 1
        reader._verify_frozen(self.arrays, self.population, "EG-LR", diag)
        for k in ("validation_extra_eg_upper_endpoint_correction", "test_scores", "validation_groups",
                  "test_sample_ids", "validation_y_true"):
            changed = deepcopy(self.arrays)
            changed[k][-1] = 1 - changed[k][-1]
            with self.subTest(key=k), self.assertRaises(ValueError):
                reader._verify_frozen(changed, self.population, "EG-LR", diag)

    def test_bernoulli_replays_both_partitions_and_checks_unchanged_arrays(self):
        state = reader.decision_state("TO", {})
        actual = deepcopy(self.arrays)
        for part in reader.PARTS:
            scores = actual[f"{part}_scores"]
            actual[f"{part}_labels"] = (scores >= np.random.RandomState(3011).rand(len(scores))).astype(int)
        reader._check_replay(self.arrays, actual, state, "decision_probability", 3011)
        for k in ("validation_groups", "test_labels", "validation_labels", "test_scores"):
            changed = deepcopy(actual)
            changed[k][0] = 1 - changed[k][0]
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, k):
                reader._check_replay(self.arrays, changed, state, "decision_probability", 3011)
        with self.assertRaisesRegex(ValueError, "inventory"):
            reader._check_replay(self.arrays, actual | {"extra": np.ones(3)}, state, "decision_probability", 3011)

    def test_ceo_replays_groupwise_draws_and_preserves_parent_scores(self):
        state = reader.decision_state("CEO", dict(mix_rates={"0": .3, "1": 0.}, base_rates={"0": .7, "1": .4}))
        actual = deepcopy(self.arrays)
        for part in reader.PARTS:
            scores, groups = self.arrays[f"{part}_scores"], self.arrays[f"{part}_groups"]
            self.arrays[f"{part}_extra_parent_scores"] = scores.copy()
            actual[f"{part}_extra_parent_scores"] = scores.copy()
            actual[f"{part}_extra_decision_probabilities"] = np.where(groups == 0, .7 * (scores >= .5) + .3,
                                                                       (scores >= .5).astype(float))
            idx = np.flatnonzero(groups == 0)
            selected = idx[np.random.RandomState(3015).random(len(idx)) <= .3]
            actual[f"{part}_scores"][selected] = .7
            actual[f"{part}_labels"] = actual[f"{part}_scores"] >= .5
        reader._check_replay(self.arrays, actual, state, "outcome_probability", 3015)
        actual["test_extra_parent_scores"][0] += .05
        with self.assertRaisesRegex(ValueError, "test_extra_parent_scores"):
            reader._check_replay(self.arrays, actual, state, "outcome_probability", 3015)


class SupportTests(unittest.TestCase):
    def fixture(self, name):
        item = {"system": name, "prediction_status": "completed", "prediction_seed": 3000,
                "prediction_run_id": "pred", "fit_run_id": "fit", "fit_diagnostics_sha256": "diag",
                "predictions_sha256": "output"}
        run = reader.PredictionRun(run_id="pred", block_id=3000, observation_ids=np.arange(4), y_true=np.ones(4),
                                   groups=np.array([0, 1, 0, 1]), scores=np.array([0., .3, np.nextafter(1., 0.), 1.]),
                                   decisions=np.array([0, 0, 1, 1]))
        return item, run

    def test_inclusive_probability_comparison_retains_zero_and_upper_grid_endpoint(self):
        for name in ("TO(NN)", "EG-RF"):
            item, run = self.fixture(name)
            low, high = reader.decision_support(".", name, item, run)
            np.testing.assert_array_equal(low, [0, 0, 1, 1])
            np.testing.assert_array_equal(high, [1, 1, 1, 1])
            with self.assertRaisesRegex(ValueError, "prediction seed 3000"):
                reader.decision_support(".", name, item | {"prediction_seed": 3001}, run)

    def test_ceo_zero_mix_retains_base_rate_at_a_zero_draw(self):
        name = "CEO(ADB)"
        item, run = self.fixture(name)
        state = reader.decision_state("CEO", dict(mix_rates={"0": 0., "1": .2}, base_rates={"0": .6, "1": .4}))
        output = BytesIO()
        np.savez(output, test_groups=run.groups, test_extra_parent_scores=np.array([.1, .2, .6, .8]))
        with patch.object(reader.c5, "_checked_json", return_value={"frozen_state": state}), \
                patch.object(reader.reader, "_checked_bytes", return_value=output.getvalue()):
            low, high = reader.decision_support(".", name, item, run)
            np.testing.assert_array_equal(low, [0, 0, 1, 0])
            np.testing.assert_array_equal(high, [1, 0, 1, 1])
