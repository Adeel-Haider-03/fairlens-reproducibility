"""T3 fixture checks without fitting a model or changing any saved record."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from scripts import t3_fixture as fixture


class FixtureTests(unittest.TestCase):
    def test_earlier_reference_is_rejected_before_loading_any_attempts(self):
        with patch.object(fixture.portable, "REFERENCE_REPORT",
                          fixture.ROOT / "docs/phase1/full-recipes-e68eb285569a3a1d.json"):
            with self.assertRaisesRegex(ValueError, "full_recipes"):
                fixture._registered()

    def test_source_checks_follow_adapter_and_both_unweighted_losses(self):
        source = """class AdversarialDebiasing:
    def fit(self, dataset):
        fields = dataset.features, dataset.labels, dataset.protected_attributes
        fields += dataset.favorable_label, dataset.unfavorable_label, dataset.protected_attribute_names
        pred_labels_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
            labels=self.true_labels_ph, logits=pred_logits))
        pred_protected_attributes_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
            labels=self.protected_attributes_ph, logits=pred_protected_attributes_logits))
"""
        wrapper = "dataset = make_binary_dataset(X, y, groups, feature_names, sample_weights)\nmodel.estimator.fit(dataset)"
        bridge = "dataset.instance_weights = weights.copy()"
        result = fixture._neural_source(source, wrapper, bridge)
        self.assertFalse(result["instance_weights_read"])
        for code, calls, assignment in (
                (source + "        w = dataset.instance_weights\n", wrapper, bridge),
                (source.replace("reduce_mean", "reduce_sum", 1), wrapper, bridge),
                (source.replace("logits=pred_protected_attributes_logits", "logits=other"), wrapper, bridge),
                (source, wrapper.replace("sample_weights", "None"), bridge),
                (source, wrapper, bridge.replace("weights.copy()", "ones"))):
            with self.subTest(change=(code, calls, assignment)), self.assertRaises(ValueError):
                fixture._neural_source(code, calls, assignment)

    def test_weight_path_requires_observation_and_replacement_sampling(self):
        baseline = dict(method="baseline", model_name="TabNet", feature_names=["a"], fit={"batch_size": 1024})
        params = baseline | {"method": "reweighing"}
        weights = {"count": 1024}
        diag = dict(weight_path_audit=dict(verified=True, replacement=True, path="actual WeightedRandomSampler"),
                    weight_routing="TabNet WeightedRandomSampler: replacement, N draws per epoch; not a weighted loss",
                    epochs_completed=50, drop_last=False, fit_rows=1024, input_sample_weights=weights,
                    validation_or_test_used_for_training=False)
        fixture._classical("RW-TabNet", params, diag, ["a"], weights, baseline, {})
        for change in (dict(weight_path_audit={}), dict(input_sample_weights=None),
                       dict(weight_path_audit=diag["weight_path_audit"] | {"replacement": False}),
                       dict(weight_routing="estimator.fit(sample_weight)")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "weight route"):
                fixture._classical("RW-TabNet", params, diag | change, ["a"], weights, baseline, {})

    def test_oracle_calls_are_distinct_from_retained_hypothesis_audits(self):
        item = {"count": 1024, "nonzero_count": 1024, "min": 1., "max": 1., "sum": 1024.,
                "sha256_float64": "0" * 64}
        diag = dict(internal_fit_count=3, internal_dummy_fit_count=0, oracle_execution_seconds=[1., 1., 1.],
                    support_weight_audits={"0": item}, mixture_weights={"0": 1.})
        self.assertEqual(fixture._oracles(diag), dict(oracle_calls=3, retained_audits=1, dummy_calls=0,
                                                    nonunit_retained_audits=0))
        diag["support_weight_audits"]["0"] = item | {"min": .5, "max": 1.5}
        self.assertEqual(fixture._oracles(diag)["nonunit_retained_audits"], 1)
        for change in (dict(support_weight_audits={}), dict(internal_dummy_fit_count=1),
                       dict(support_weight_audits={"0": item | {"sum": 0.}})):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "EG"):
                fixture._oracles(diag | change)

    def test_changed_scores_with_unchanged_labels_count_as_differences(self):
        a = {f"{p}_{k}": np.array(v) for p in fixture.PARTS for k, v in
             (("scores", [.2, .6]), ("labels", [0, 1]))}
        b = {**a, "validation_scores": np.array([np.nextafter(.2, .3), .6]),
             "test_scores": np.array([.7, .6]), "test_labels": np.array([1, 1])}
        change = fixture._differences(a, b)
        self.assertEqual(change["validation"]["changed_scores"], 1)
        self.assertGreater(change["validation"]["max_abs_score_change"], 0)
        self.assertEqual(change["validation"]["changed_labels"], 0)
        self.assertEqual(change["test"]["changed_labels"], 1)

    def test_child_must_reuse_both_saved_score_vectors_and_actual_parent(self):
        raw = dict(validation_scores=np.array([.25, .7]), validation_y_true=np.array([0, 1]),
                   validation_groups=np.array([0, 1]), validation_sample_ids=np.array(["v0", "v1"]),
                   test_scores=np.array([.4, .6]))
        arrays = {p + "_extra_parent_scores": raw[p + "_scores"].copy() for p in fixture.PARTS}
        training = {"fit_sample_ids": raw["validation_sample_ids"]}
        digest = fixture._scored_validation_hash(raw["validation_scores"], raw["validation_y_true"], raw["validation_groups"])
        diag = dict(parent_outputs_reused=True, parent_prediction_id="parent", parent_refitted=False,
                    scored_validation_sha256=digest)
        args = ("CEO(ADB)", SimpleNamespace(diagnostics=diag), dict(method="CEO", fit_partition="validation"),
                arrays, training, SimpleNamespace(run_id="parent"), raw)
        fixture._postprocessor(*args)
        for change in (dict(parent_refitted=True), dict(parent_prediction_id="other"), dict(scored_validation_sha256="0")):
            with patch.dict(diag, change), self.assertRaisesRegex(ValueError, "reused scores"):
                fixture._postprocessor(*args)
        arrays["test_extra_parent_scores"][0] = .3
        with self.assertRaisesRegex(ValueError, "reused scores"):
            fixture._postprocessor(*args)

    @unittest.skipUnless(fixture.portable.REFERENCE_STORE.is_dir(), "Requires local registered fixture artifacts")
    def test_registered_fixture_reverification_does_not_fit(self):
        with patch.object(fixture.validate_full_recipes, "main", side_effect=AssertionError("unexpected training")):
            result = fixture.verify()
        self.assertEqual(result["stages_verified"], 37)
        self.assertEqual(result["postprocessor_links"], 12)
        self.assertEqual(result["weights"]["count"], 1024)
        self.assertLess(result["weights"]["min"], 1)
        self.assertGreater(result["weights"]["max"], 1)
        self.assertEqual(result["implementation"]["aif360_version"], "0.6.1")
        a, b = (result["runs"][k] for k in ("ADB", "ADB-nonunit"))
        self.assertNotEqual(a["run_id"], b["run_id"])
        self.assertEqual(a["predictions_sha256"], b["predictions_sha256"])
        for p in fixture.PARTS:
            self.assertEqual(result["adb"][p], dict(max_abs_score_change=0., changed_labels=0, changed_scores=0))
            self.assertEqual(result["lr"][p]["changed_scores"], 128)
        self.assertAlmostEqual(result["lr"]["test"]["max_abs_score_change"], .19704389192770794)
        self.assertEqual(result["lr"]["test"]["changed_labels"], 17)


if __name__ == "__main__":
    unittest.main()
