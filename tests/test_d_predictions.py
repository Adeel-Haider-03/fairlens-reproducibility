"""Exercise D's registered assignments, shared split identities and predictor access checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import d_predictions as reader
from scripts.reliability_a import TAGS
from scripts.reproduce import arm_labels


def planned(dataset, condition, seed):
    nodes, pairs, guards = reader._plan(dataset, condition, seed)
    encoding, include = reader.ALTERNATIVES[condition]
    for node in nodes.values():
        node["context"] = dict(dataset=dataset, training_seed=1000, encoding=encoding,
                               include_protected=include, repeat_id=0, threads=6)
    return nodes, pairs, guards


class BlockTests(unittest.TestCase):
    def test_complete_disjoint_alternatives_and_reference(self):
        roster = {name for c, tags in TAGS.items() for tag in tags for name in arm_labels(c, tag)[0]}
        self.assertEqual(reader.ALTERNATIVES,
                         {"onehot-out": ("onehot", False), "ordinal-in": ("ordinal", True),
                          "ordinal-out": ("ordinal", False)})
        reference, alternatives = set(), set()
        for dataset in reader.reader.DATASETS:
            for seed in reader.SPLIT_SEEDS:
                reference.update(reader.b_predictions._plan(dataset, seed, False)[0])
                for condition, representation in reader.ALTERNATIVES.items():
                    nodes, _, _ = planned(dataset, condition, seed)
                    pairs, guards, context, keys = reader._select(nodes, dataset, condition, seed)
                    self.assertEqual(set(pairs) | {f"Guard[{t}]" for t in guards}, roster)
                    self.assertEqual(set(guards), {0, 25, 50, 100})
                    self.assertEqual((context["encoding"], context["include_protected"]), representation)
                    self.assertFalse(alternatives & keys)
                    alternatives.update(keys)
                    for fit, prediction in pairs.values():
                        spec = fit["spec"]
                        if fit["kind"] == "fit":
                            self.assertEqual((spec["dataset"], spec["split_seed"], spec["training_seed"]),
                                             (dataset, seed, 1000))
                            self.assertEqual((spec["encoding"], spec["include_protected"]), representation)
                        else:
                            self.assertEqual(spec["fit_partition"], "validation")
                            self.assertEqual(fit["dependencies"], [spec["parent_prediction_id"]])
                        self.assertEqual(prediction["spec"]["prediction_seed"], 3000)
                        self.assertEqual(prediction["dependencies"], [fit["node_id"]])
                    for guard in guards.values():
                        self.assertEqual(guard["dependencies"],
                                         [pairs[n][1]["node_id"] for n in ("CEO(ADB)", "RW-RF")])
        self.assertEqual((len(reference), len(alternatives)), (2400, 7200))
        self.assertFalse(reference & alternatives)

    def test_wrong_condition_or_split_is_rejected(self):
        nodes, _, _ = planned("adult", "onehot-out", 2008)
        for condition, seed in (("ordinal-in", 2008), ("ordinal-out", 2008), ("onehot-out", 2007)):
            with self.subTest(condition=condition, seed=seed), self.assertRaisesRegex(ValueError, "missing"):
                reader._select(nodes, "adult", condition, seed)

    def test_wrong_membership_prediction_seed_or_lineage_is_rejected(self):
        nodes, pairs, guards = planned("adult", "ordinal-out", 2004)
        prediction = pairs["EG-LR"][1]
        for key, field, value in (
                (guards[25], "dependencies", [pairs["CEO(ADB)"][1], pairs["RW-LR"][1]]),
                (pairs["ADB"][0], "experiments", ["B"]),
                (prediction, "spec", nodes[prediction]["spec"] | {"prediction_seed": 3001}),
                (pairs["TO(NN)"][0], "dependencies", [pairs["ADB"][1]])):
            changed = deepcopy(nodes)
            changed[key][field] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "incompatible D"):
                reader._select(changed, "adult", "ordinal-out", 2004)

    def test_inconsistent_representation_context_is_rejected_even_if_shared(self):
        for k, v in (("training_seed", 1001), ("encoding", "onehot"), ("include_protected", False)):
            nodes, _, _ = planned("taiwan", "ordinal-in", 2006)
            for node in nodes.values():
                node["context"][k] = v
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, "inconsistent D context"):
                reader._select(nodes, "taiwan", "ordinal-in", 2006)

    def test_invalid_selections_and_executor_lease_are_rejected(self):
        with TemporaryDirectory() as folder:
            for selection in ([], ["adult", "adult"], ["unknown"]):
                with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "distinct"):
                    next(reader.iter_d_blocks(folder, selection))
            (Path(folder) / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "executor lease"):
                next(reader.iter_d_blocks(folder))


class PredictorSchemaTests(unittest.TestCase):
    def setUp(self):
        self.params, self.diagnostics = {}, {}
        self.config = {"context": {"dataset": "german"}}
        schema = {"numeric_features": ["amount"], "categorical_features": ["code"]}
        self.enterContext(patch.object(reader, "load_spec", return_value=schema))
        self.enterContext(patch.object(reader.progress, "read_json", return_value=self.config))

        def read(store, row, key):
            return (self.params if key == "resolved_params.json" else self.diagnostics)[row["run_id"]]

        self.enterContext(patch.object(reader.c5, "_checked_json", side_effect=read))

    def fixture(self, condition):
        encoding, include = reader.REPRESENTATIONS[condition]
        expected = ["numeric__amount"]
        expected += ["categorical__code_x", "categorical__code_y"] if encoding == "onehot" else ["categorical__code"]
        if include:
            expected.append("protected_attribute")
        inputs = {}
        for name in reader.registry.PARENTS:
            fit = reader.canonical_hash(self.config) if name == "B-LR" else name
            recipe = reader.registry.recipe(name)
            proc = dict(categories=[["x", "y"]], encoding=encoding, include_protected=include,
                        scale_numeric=recipe["scale_numeric"], fit_partition="train", feature_names=expected.copy())
            self.params[fit] = {"adapter": {"feature_names": expected.copy()}, "preprocessing": proc}
            self.diagnostics[fit] = dict(actual_feature_names=expected.copy(), actual_feature_count=len(expected),
                                         protected_metadata_count=1)
            inputs[name] = dict(fit_run_id=fit, fit_status="success", fit_resolved_params_sha256="params",
                                fit_diagnostics_sha256="diag", preprocessing_sha256=reader.canonical_hash(proc))
        return inputs

    def test_all_four_conditions_preserve_receipts(self):
        for condition in reader.REPRESENTATIONS:
            items = self.fixture(condition)
            original = deepcopy(items)
            reader.verify_representation(".", condition, items)
            self.assertEqual(items, original)
            for other in reader.REPRESENTATIONS.keys() - {condition}:
                with self.subTest(condition=condition, other=other), self.assertRaisesRegex(ValueError, "preprocessing"):
                    reader.verify_representation(".", other, items)

    def test_access_means_predictor_access_and_metadata_is_still_required(self):
        for key, value in (("actual_feature_count", 3), ("protected_metadata_count", 0),
                           ("actual_feature_names", ["numeric__amount", "protected_attribute"])):
            items = self.fixture("ordinal-out")
            self.diagnostics["RRS-ADB"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "neural predictors"):
                reader.verify_representation(".", "ordinal-out", items)
        items = self.fixture("ordinal-out")
        self.params["EG-RF"]["adapter"]["feature_names"].append("protected_attribute")
        with self.assertRaisesRegex(ValueError, "classifier predictors"):
            reader.verify_representation(".", "ordinal-out", items)

    def test_altered_encoding_and_training_partition_are_rejected(self):
        for field, value in (("categories", [["x", "x"]]), ("fit_partition", "validation"),
                             ("feature_names", ["numeric__amount", "categorical__code"]),
                             ("scale_numeric", True)):
            items = self.fixture("onehot-out")
            proc = self.params["RW-RF"]["preprocessing"]
            proc[field] = value
            items["RW-RF"]["preprocessing_sha256"] = reader.canonical_hash(proc)
            with self.subTest(field=field), self.assertRaises(ValueError):
                reader.verify_representation(".", "onehot-out", items)
