"""Synthetic predictor outputs, real historical calibration and validation decisions."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import canonical_hash
from scripts import legacy_compatibility as legacy
from scripts import legacy_separated_rng as rng
from scripts.legacy_rung_protocol import partition_record
from scripts.legacy_stage_audit import audit_stages
from tests.test_legacy_german_group import synthetic_german_predecessor


def _predict(prepared, *args):
    args[-1]["predictor_fit_attempts"] += 1
    return {p: (part.y.copy(), .125 + .75 * part.y) for p, part in prepared.parts.items() if p != "train"}


def _fixture(*, d18=False, support=50, fail=None, invert=False):
    rows = np.arange(32 + 2 * support)
    y, a = (rows // 2) % 2, rows % 2
    y[0] = 1
    splits = {"train": rows[:16], "validation": rows[16:-16], "test": rows[-16:]}
    parts = {k: legacy.Partition(ix, ix[:, None], ix[:, None], y[ix], a[ix]) for k, ix in splits.items()}
    partition = partition_record("c" * 64, splits, y, a)["partition_id"]
    prep = {"dataset": "adult", "legacy_seed": 44, "partition_id": partition,
            "protected_attribute": "a", "target_column": "y", "adb_subprocess_sha256": "a" * 64}
    prepared = legacy.Prepared(parts, prep, b"")
    task = {"dataset": "adult", "family": "RF", "legacy_seed": 44, "partition_id": partition,
            "rung": "d18" if d18 else "historical", "seed_roles": {"split_seed": 44, "training_seed": 44}}
    if d18:
        task["seed_roles"].update(sampler_seed=6000)
    else:
        task["seed_roles"].update(adb_training_seed=44, prediction_seed=44)

    def adversary(*args):
        result = _predict(*args)
        if fail == "adb":
            raise RuntimeError("worker failure")
        if invert:
            for p, (labels, scores) in result.items():
                flip = parts[p].a == 0
                labels[flip], scores[flip] = 1 - labels[flip], 1 - scores[flip]
        return result

    def family(*args):
        result = _predict(*args)
        if fail == "family":
            args[-1]["majority_fallback"] = {"exception": "ValueError", "reason": "synthetic fit error"}
            for labels, scores in result.values():
                labels[:] = 0 if d18 else 1
                scores[:] = .5
        return result

    calibrate = legacy._ceo

    def candidate(prepared, arrays, cost, stage):
        if cost == fail:
            raise ArithmeticError("calibration failure")
        return calibrate(prepared, arrays, cost, stage)

    with (patch.object(legacy, "capture_provenance", return_value={}),
          patch.object(legacy, "_baseline", side_effect=family),
          patch.object(legacy, "_adversary", side_effect=adversary),
          patch.object(legacy, "_ceo", side_effect=candidate)):
        meta, arrays = legacy.run_historical(prepared, "RF", d18=d18)
    return task, prepared, meta, arrays


class LegacyStageAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.success = _fixture()

    def test_guard_and_its_full_support_diagnostics_are_replayed(self):
        task, prep, meta, arrays = deepcopy(self.success)
        with patch.object(legacy, "_ceo", side_effect=AssertionError("no refit during replay")):
            audit_stages(task, prep, meta, arrays)
        guard = meta["stages"]["historical_guard"]
        self.assertEqual(guard["selected_stage"], "ceo_fnr")
        guard["diagnostics"]["validation"]["sample_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "validation-only replay"):
            audit_stages(task, prep, meta, arrays)

    def test_raw_candidates_below_support_retain_out_of_range_rates(self):
        task, prep, meta, arrays = _fixture(support=48, invert=True)
        stages = meta["stages"]
        self.assertEqual(stages["historical_guard"]["selected_stage"], "reweighing")
        rates = stages["ceo_fpr"]["ceo_parameters"]["mix_rates"]
        self.assertGreater(rates["1"], 1)
        audit_stages(task, prep, meta, arrays)
        # Two impossible rates can induce identical historical draws.
        rates["1"] += 1
        with self.assertRaisesRegex(ValueError, "validation rates"):
            audit_stages(task, prep, meta, arrays)

    def test_rehashed_candidate_outputs_and_false_parent_are_rejected(self):
        task, prep, meta, arrays = deepcopy(self.success)
        candidate = meta["stages"]["ceo_weighted"]
        key = "ceo_weighted_test_scores"
        arrays[key][0] += .01
        candidate["output_sha256"][key] = legacy._array_hash(arrays[key])
        with self.assertRaisesRegex(ValueError, "seeded replay"):
            audit_stages(task, prep, meta, arrays)
        candidate["identity"]["parent_id"] = "1" * 64
        candidate["run_id"] = canonical_hash(candidate["identity"])
        with self.assertRaisesRegex(ValueError, "ceo_weighted identity"):
            audit_stages(task, prep, meta, arrays)

    def test_failed_candidate_is_skipped_and_failed_adb_blocks_dependents(self):
        task, prep, meta, arrays = _fixture(fail="fnr")
        self.assertEqual(meta["stages"]["historical_guard"]["selected_stage"], "ceo_fpr")
        audit_stages(task, prep, meta, arrays)
        del meta["stages"]["ceo_fnr"]["error"]
        with self.assertRaisesRegex(ValueError, "failure evidence"):
            audit_stages(task, prep, meta, arrays)
        task, prep, meta, arrays = _fixture(fail="adb")
        audit_stages(task, prep, meta, arrays)
        self.assertEqual(meta["stages"]["historical_guard"]["status"], "blocked")
        with self.assertRaisesRegex(ValueError, "array inventory"):
            audit_stages(task, prep, meta, {**arrays, "adb_test_scores": np.zeros(16)})
        meta["stages"]["ceo_fpr"]["predictor_fit_attempts"] = 1
        with self.assertRaisesRegex(ValueError, "predictor attempts"):
            audit_stages(task, prep, meta, arrays)

    def test_weight_values_and_actual_predictor_seeds_must_match(self):
        task, prep, meta, arrays = deepcopy(self.success)
        rw = meta["stages"]["reweighing"]
        rw["identity"]["training_seed"] = 42
        rw["run_id"] = canonical_hash(rw["identity"])
        with self.assertRaisesRegex(ValueError, "reweighing identity"):
            audit_stages(task, prep, meta, arrays)
        arrays["reweighing_weights"][0] += .01
        with self.assertRaisesRegex(ValueError, "training group and label counts"):
            audit_stages(task, prep, meta, arrays)

    def test_shared_transform_error_blocks_both_predictors_and_all_candidates(self):
        with patch("aif360.algorithms.preprocessing.Reweighing.fit_transform", side_effect=ValueError("fixture")):
            task, prep, meta, arrays = _fixture()
        self.assertEqual(meta["predictor_fit_attempts"], 1)
        audit_stages(task, prep, meta, arrays)
        meta["stages"]["adb"]["reason"] = "unrelated"
        with self.assertRaisesRegex(ValueError, "shared weight transform failure"):
            audit_stages(task, prep, meta, arrays)

    def test_majority_fallback_uses_real_fit_labels_including_d18_multiplicities(self):
        for d18 in (False, True):
            task, prep, meta, arrays = _fixture(fail="family", d18=d18)
            audit_stages(task, prep, meta, arrays)
            stage = "d18_baseline" if d18 else "baseline"
            key = f"{stage}_test_labels"
            arrays[key] = 1 - arrays[key]
            meta["stages"][stage]["output_sha256"][key] = legacy._array_hash(arrays[key])
            with self.assertRaisesRegex(ValueError, "majority fallback"):
                audit_stages(task, prep, meta, arrays)

    def test_d18_request_binds_comparator_and_shuffled_training_order(self):
        task, prep, meta, arrays = _fixture(d18=True)
        audit_stages(task, prep, meta, arrays)
        with self.assertRaisesRegex(ValueError, "comparator"):
            audit_stages(task, prep, {**meta, "comparator_baseline_id": "0" * 64}, arrays)
        arrays["d18_fit_ordinals"] = arrays["d18_fit_ordinals"][::-1]
        with self.assertRaisesRegex(ValueError, "d18_baseline identity"):
            audit_stages(task, prep, meta, arrays)

    def test_separated_prediction_seed_and_realized_method(self):
        prepared, _ = synthetic_german_predecessor()
        with (patch.object(rng, "capture_provenance", return_value={}),
              patch.object(rng, "_family_predictions", side_effect=_predict),
              patch.object(legacy, "_adversary", side_effect=_predict)):
            meta, arrays = rng.run_separated_rng(prepared, "RF")
        task = {**meta["seed_roles"], "seed_roles": prepared.metadata["rng_seeds"],
                "partition_id": prepared.metadata["partition_id"]}
        audit_stages(task, prepared, meta, arrays)
        meta["truthful_outputs"]["historical_guard"]["source_artifact_id"] = "2" * 64
        with self.assertRaisesRegex(ValueError, "output references"):
            audit_stages(task, prepared, meta, arrays)


if __name__ == "__main__":
    unittest.main()
