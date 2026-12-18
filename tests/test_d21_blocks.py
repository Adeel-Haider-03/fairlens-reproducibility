"""D21 keeps m0 and p0 fixed while pairing on the split, including failed lineage."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import d21_blocks as reader
from scripts.paired_statistics import PredictionRun
from scripts.reliability_a import TAGS
from scripts.reproduce import arm_labels


def fixture(seed):
    nodes, pairs, guards = reader._plan(seed)
    for node in nodes.values():
        node["context"] = {"dataset": "compas", "training_seed": 1000, "encoding": "onehot",
                           "include_protected": True, "repeat_id": 0, "threads": 6, "split_manifest_id": str(seed)}
    return nodes, pairs, guards


class D21BlockTests(unittest.TestCase):
    def test_ten_disjoint_stage_sets_cover_exactly_the_registered_main_comparisons(self):
        names = {arm for c, tags in TAGS.items() for tag in tags for arm in arm_labels(c, tag)[0]}
        seen = set()
        for seed in range(2000, 2010):
            nodes, _, _ = fixture(seed)
            pairs, guards, _ = reader._select(nodes, seed)
            self.assertEqual(set(pairs) | {f"Guard[{t}]" for t in guards}, names)
            self.assertFalse(seen & nodes.keys())
            seen.update(nodes)
            for fit, pred in pairs.values():
                if fit["kind"] == "fit":
                    self.assertEqual((fit["spec"]["split_seed"], fit["spec"]["training_seed"]), (seed, 1000))
                else:
                    self.assertEqual(fit["spec"]["parent_score_transform"], "none")
                self.assertEqual(pred["spec"]["prediction_seed"], 3000)
            self.assertEqual(set(guards), {0, 25, 50, 100})
            for guard in guards.values():
                self.assertEqual(guard["dependencies"], [pairs[arm][1]["node_id"] for arm in ("CEO(ADB)", "RW-RF")])
        self.assertEqual(len(seen), 600)

    def test_reject_missing_cell_changed_policy_dependency_or_incompatible_parent(self):
        nodes, pairs, guards = fixture(2001)
        with self.assertRaisesRegex(ValueError, "missing"):
            reader._select(nodes, 2002)
        for key, field, value in (
                (guards[50], "dependencies", [pairs["CEO(ADB)"][1], pairs["RW-LR"][1]]),
                (pairs["RW-RF"][0], "experiments", ["A"]),
                (pairs["NN"][1], "context", nodes[pairs["NN"][1]]["context"] | {"training_seed": 1001}),
                (pairs["TO(NN)"][0], "spec", nodes[pairs["TO(NN)"][0]]["spec"] | {"fit_partition": "test"})):
            changed = deepcopy(nodes)
            changed[key][field] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "incompatible B"):
                reader._select(changed, 2001)

    def test_only_read_a_quiescent_campaign(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "executor lease"):
                next(reader.iter_b_blocks(tmp))

    def test_pair_on_split_and_keep_a_blocked_child_separate_from_its_successful_parent(self):
        nodes, ids, _ = fixture(2007)
        pairs, guards, _ = reader._select(nodes, 2007)
        checksums = {f: "sha" for f in ("training.npz", "predictions.npz", "diagnostics.json",
                                        "resolved_params.json", "failure.json")}
        rows = {k: {"node_id": k, "run_id": f"run-{k}", "checksums": checksums, "status": "success"} for k in nodes}
        fit_id, pred_id = ids["CEO(NN)"]
        rows[fit_id]["status"] = rows[pred_id]["status"] = "failed"
        kinds = {f"run-{fit_id}": "numerical", f"run-{pred_id}": "dependency"}
        roots = {f"run-{pred_id}": {"run_id": f"run-{fit_id}"}}
        y = np.array([0, 1, 0, 1])
        sample_ids = np.arange(4)
        population = dict.fromkeys(("train", "validation", "test"), (sample_ids, y, y, sample_ids))
        fields = {"labels": y, "scores": y.astype(float)}
        output = {"test": fields, "validation": fields}

        def parent(*args):
            args[-1]["preprocessing_sha256"] = reader.canonical_hash({})
            return output

        def direct(store, row, fit, block_id, *args):
            return PredictionRun(row["run_id"], sample_ids, y, y, y, block_id)

        def guard(store, training_seed, threshold, node, row, *args):
            return {"system": f"Guard[{threshold}]", "training_seed": training_seed,
                    "prediction_run_id": row["run_id"], "prediction_status": "completed"}, fields

        self.enterContext(patch.object(reader.c3, "_sampling_expectations", return_value={}))
        self.enterContext(patch.object(reader.c3, "_verify_fit"))
        self.enterContext(patch.object(reader.c4, "_training_arrays"))
        self.enterContext(patch.object(reader.c4, "_verify_recipe"))
        self.enterContext(patch.object(reader.c4, "_eg_run", side_effect=direct))
        self.enterContext(patch.object(reader.c5, "_checked_json", return_value={"preprocessing": {}, "adapter": {}}))
        self.enterContext(patch.object(reader.c5, "_parent_output", side_effect=parent))
        self.enterContext(patch.object(reader.c5, "_child_output",
                                      side_effect=lambda *args: output if args[2]["status"] == "success" else None))
        self.enterContext(patch.object(reader.c5, "_prediction_state"))
        self.enterContext(patch.object(reader.reader, "_completed_run", side_effect=direct))
        self.enterContext(patch.object(reader.c7, "_guard_record", side_effect=guard))
        runs, inputs = reader._read_block(None, 2007, pairs, guards, rows, kinds, roots, {}, population, None)
        self.assertEqual((len(runs), len(inputs)), (31, 32))
        self.assertEqual({r.block_id for r in runs.values()}, {2007})
        self.assertEqual({(item["training_seed"], item["split_seed"]) for item in inputs.values()}, {(1000, 2007)})
        child = inputs["CEO(NN)"]
        self.assertEqual(child["prediction_status"], "blocked")
        self.assertEqual(child["root_failure"]["run_id"], f"run-{fit_id}")
        self.assertEqual(child["parent_prediction_run_id"], runs["NN"].run_id)
        self.assertEqual(inputs["TO(NN)"]["parent_prediction_run_id"], runs["NN"].run_id)
        self.assertNotIn("CEO(NN)", runs)


if __name__ == "__main__":
    unittest.main()
