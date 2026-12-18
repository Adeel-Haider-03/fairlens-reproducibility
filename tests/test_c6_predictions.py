"""C6 pairs raw CEO and TO through the same parent, including blocked seeds."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import c6_predictions as reader
from scripts.paired_statistics import PredictionRun


SEEDS = (1000, 1001, 1002)
IDS = np.array(["a", "b", "c", "d"])
Y = np.array([1, 0, 1, 0])
A = np.array([0, 0, 1, 1])


def fixture(method, *, blocked=()):
    child = f"{method}(B-LR)"
    base_records, child_records, base_runs, child_runs = [], [], [], []
    for seed in SEEDS:
        def record(arm):
            prefix = f"{arm}-{seed}"
            return {"system": arm, "training_seed": seed, "fit_node_id": prefix + "-fn", "fit_run_id": prefix + "-fr",
                    "prediction_node_id": prefix + "-pn", "prediction_run_id": prefix + "-pr", "fit_status": "success",
                    "prediction_status": "completed", "predictions_sha256": prefix + "-checksum"}
        parent = record("B-LR")
        post = record(child)
        post.update({"parent_" + k: parent[k] for k in reader.PARENT_IDS})
        base_records.append(parent)
        child_records.append(post)
        run = PredictionRun(observation_ids=IDS, y_true=Y, groups=A, entity_ids=IDS, decisions=Y, scores=Y.astype(float),
                            score_semantics="outcome_probability", block_id=seed, run_id=parent["prediction_run_id"])
        base_runs.append(run)
        if seed in blocked:
            del post["predictions_sha256"]
            post.update(fit_status="failed", fit_failure_class="numerical", prediction_status="blocked",
                        prediction_failure_class="dependency", root_failure={"run_id": post["fit_run_id"]})
        else:
            post["scored_validation_sha256"] = "validation"
            child_runs.append(replace(run, run_id=post["prediction_run_id"], score_semantics=reader.c5_predictions.SEMANTICS[method]))
    account = {k: "binding" for k in reader.CONTEXT}
    account.update(inputs=child_records + base_records, test_rows=4, test_entities=4,
                   arms={child: reader.c5_predictions._counts(child_records), "B-LR": reader.c5_predictions._counts(base_records)},
                   seed_stability={child: {"training_seed_insensitivity_verified": False}, "B-LR": {}})
    return "german", f"{method.lower()}-b-lr", child_runs, base_runs, account


class C6PredictionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(reader, "TRAINING_SEEDS", SEEDS))
        self.ceo = fixture("CEO", blocked=(1000,))
        self.to = fixture("TO")

    def test_completed_marginals_and_matched_seeds_keep_distinct_denominators(self):
        with patch.object(reader.c5_predictions, "iter_c5_pairs", return_value=iter((self.ceo, self.to))) as source:
            result, = reader.iter_c6_pairs("fixture", ("german",), ("b-lr",))
        source.assert_called_once_with("fixture", ("german",), tags=["ceo-b-lr", "to-b-lr"])
        ds, tag, ceo_runs, to_runs, counts = result
        self.assertEqual((ds, tag, len(ceo_runs), len(to_runs)), ("german", "b-lr", 2, 3))
        self.assertEqual(counts["paired_seeds"], [1001, 1002])
        self.assertEqual(counts["excluded_seeds"], [1000])
        self.assertEqual(counts["arms"]["CEO(B-LR)"], {"planned": 3, "attempted": 2, "completed": 2,
                                                       "failed": 0, "blocked": 1, "failed_fits": 1, "blocked_fits": 0})
        self.assertEqual(counts["shared_parent"]["inputs"], self.ceo[4]["inputs"][3:])
        self.assertEqual([i["system"] for i in counts["inputs"]], ["CEO(B-LR)"]*3 + ["TO(B-LR)"]*3)
        self.assertEqual(counts["inputs"][0]["root_failure"], {"run_id": "CEO(B-LR)-1000-fr"})
        self.assertEqual(counts["seed_stability"]["TO(B-LR)"], self.to[4]["seed_stability"]["TO(B-LR)"])

    def test_all_seeds_require_identical_parent_receipts_and_dependency_ids(self):
        # 1000 has a blocked CEO prediction. Its lineage is still required.
        for key in reader.PARENT_IDS:
            ceo = deepcopy(self.ceo)
            ceo[4]["inputs"][0]["parent_"+key] = "different"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "shared parent"):
                reader._pair("german", "b-lr", ceo, self.to)
        self.to[4]["inputs"][-1]["predictions_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different parent attempts"):
            reader._pair("german", "b-lr", self.ceo, self.to)

    def test_rejects_mismatched_observations_semantics_and_calibration_data(self):
        for field, replacement in (("y_true", 1-Y), ("groups", 1-A), ("entity_ids", IDS[::-1]),
                                   ("observation_ids", IDS[::-1]), ("score_semantics", "outcome_probability")):
            row = deepcopy(self.to)
            row[2][0] = replace(row[2][0], **{field: replacement})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "test population or score semantics"):
                reader._pair("german", "b-lr", self.ceo, row)
        self.to[4]["inputs"][1]["scored_validation_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "validation inputs"):
            reader._pair("german", "b-lr", self.ceo, self.to)

    def test_empty_child_and_invalid_tag(self):
        ceo = fixture("CEO", blocked=SEEDS)
        _, _, left, right, counts = reader._pair("german", "b-lr", ceo, self.to)
        self.assertEqual((len(left), len(right), counts["paired_seeds"]), (0, 3, []))
        self.assertEqual(counts["excluded_seeds"], list(SEEDS))
        with self.assertRaisesRegex(ValueError, "C6 parent tags"):
            list(reader.iter_c6_pairs("fixture", ("german",), ("ceo-b-lr",)))
