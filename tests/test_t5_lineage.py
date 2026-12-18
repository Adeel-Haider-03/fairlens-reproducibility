"""Synthetic registered assignments and linked A/B receipts for T5 and F4."""
from copy import deepcopy
import json
import unittest

from research import registry
from research.artifacts import canonical_hash
from research.methods import classical
from scripts import t5_lineage as lineage


def _block(builder, exp, split, seed):
    cell = builder.cell("german", split - 2000, seed - 1000)
    rows = {}
    for name in (*registry.CORE, "EG-LR", "EG-RF"):
        nodes = builder.parent(name, cell, exp)
        rows[name] = _receipt(name, nodes, exp, split, seed)
        if name in registry.CORE:
            for method in ("CEO", "TO"):
                child = f"{method}({name})"
                receipt = _receipt(child, builder.post(method, nodes, exp), exp, split, seed)
                receipt.update({"parent_" + k: rows[name][k] for k in lineage.PARENT_IDS})
                if child == "CEO(B-RF)" and split == 2000 and seed == 1000:
                    for key in lineage.SUCCESS:
                        receipt.pop(key)
                    root = dict(node_id=receipt["fit_node_id"], run_id=receipt["fit_run_id"],
                                stage="postprocess_fit", failure_sha256="c" * 64)
                    receipt.update(fit_status="failed", prediction_status="blocked", fit_failure_class="numerical",
                                   prediction_failure_class="dependency", root_failure=root,
                                   failure_sha256="d" * 64, fit_failure_sha256=root["failure_sha256"])
                else:
                    receipt.update(scored_validation_sha256=canonical_hash(nodes), calibration_rule_sha256="f" * 64)
                rows[child] = receipt
    return rows


def _receipt(name, nodes, exp, split, seed):
    item = dict(system=name, training_seed=seed, fit_status="success", prediction_status="completed",
                fit_node_id=nodes[0], prediction_node_id=nodes[1], fit_run_id=canonical_hash(nodes[0]),
                prediction_run_id=canonical_hash(nodes[1]), preprocessing_sha256="0" * 64)
    item.update(dict.fromkeys(lineage.SUCCESS, "a" * 64))
    if exp == "B":
        item["split_seed"] = split
    if name.endswith(("-LR", "-RF")):
        arm, family = name.split("-")
        if exp == "A":
            item["estimator_sha256"] = canonical_hash(classical._make_estimator(family, seed, 6, {}).get_params())
        elif arm != "EG":
            item.update(paired_settings_sha256="b" * 64, input_sample_weights={"count": 600} if arm == "RW" else None,
                        weight_routing="estimator.fit(sample_weight)" if arm == "RW" else "none")
    return item


def _report(exp):
    builder = registry._Builder(json.loads((lineage.ROOT / "research/configs/experiments/paper.yaml").read_bytes()))
    seeds = list(range(1000, 1030) if exp == "A" else range(2000, 2010))
    common = dict(manifest_id="manifest", gates_sha256="gates")
    r = dict(**common, dataset="german", experiment=exp, prediction_seed=3000, systems={}, comparisons=[], inputs={})
    if exp == "A":
        r.update(training_seeds=seeds, split="s0", split_manifest_id=2000)
    else:
        r.update(split_seeds=seeds, training_seed=1000, splits={str(s): dict(**common, split_manifest_id=s) for s in seeds})
    for s in seeds:
        split, seed = (2000, s) if exp == "A" else (s, 1000)
        for name, row in _block(builder, exp, split, seed).items():
            r["inputs"].setdefault(name, {})[str(s)] = row
    failed = "CEO(B-RF)"
    root_id = r["inputs"][failed][str(seeds[0])]["fit_run_id"]
    reason = f"{failed} prediction blocked (postprocess_fit {root_id})"
    for name in r["inputs"]:
        blocked = int(name == failed)
        skipped = {str(seeds[0]): reason} if blocked else {}
        n = len(seeds) - blocked
        if exp == "A":
            row = dict(completed=n, blocked=blocked, fit_failure=dict(positive_seeds=seeds[:blocked], numerator=blocked),
                       prediction_failure=dict(excluded=skipped, numerator=0))
        else:
            counts = dict(planned=10, failed=0, blocked_fits=0, blocked=blocked, failed_fits=blocked, attempted=n, completed=n)
            row = dict(accounting=counts, completed_splits=seeds[blocked:], excluded=skipped)
        r["systems"][name] = row
    for (contrast, tag), (left, right) in lineage.PAIRS.items():
        row = dict(contrast=contrast, tag=tag, left=left, right=right)
        missing = left == failed
        if exp == "A":
            event = dict(eligible=30, evaluable=30 - missing, excluded={"1000": reason} if missing else {})
            row.update(joint_improvement=event, recall_deterioration=event.copy())
        else:
            row.update(pairing="matched", paired_splits=seeds[int(missing):], valid_only_due_to_run_failures=missing,
                       excluded={"2000": {failed: reason}} if missing else {})
        r["comparisons"].append(row)
    return r


class LineageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = _report("A"), _report("B")

    def setUp(self):
        self.a, self.b = deepcopy(self.reports)

    def check(self):
        return lineage.check("german", self.a, self.b)

    def test_design_counts_and_shared_failed_fit(self):
        result = self.check()
        self.assertEqual(result["A"]["matched_pairs"], {"C4": 120, "C5": 359, "C6": 179})
        self.assertEqual(result["B"]["matched_pairs"], {"C4": 40, "C5": 119, "C6": 59})
        self.assertEqual(result["distinct_fit_attempts"], 780)
        self.assertEqual(result["distinct_prediction_requests"], 780)
        self.assertEqual(result["shared_s0_m0_systems"], 20)
        self.assertEqual(result["shared_failed_fits"], 1)
        self.assertEqual(result["distinct_failed_fits"], 1)
        self.assertEqual(self.reports, (self.a, self.b))

    def test_misassigned_or_reused_attempt(self):
        rows = self.a["inputs"]["EG-RF"]
        for key in ("fit_run_id", "prediction_run_id", "fit_node_id", "prediction_node_id"):
            old = rows["1002"][key]
            rows["1002"][key] = rows["1001"][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity"):
                self.check()
            rows["1002"][key] = old

    def test_c4_common_wrong_forest_seed_is_detectable(self):
        for arm in ("B-RF", "RW-RF", "EG-RF"):
            rows = self.a["inputs"][arm]
            rows["1002"]["estimator_sha256"] = rows["1001"]["estimator_sha256"]
        with self.assertRaisesRegex(ValueError, "C4 estimator"):
            self.check()

    def test_c4_b_eg_preprocessing_must_match(self):
        self.b["inputs"]["EG-RF"]["2001"]["preprocessing_sha256"] = "7" * 64
        with self.assertRaisesRegex(ValueError, "C4 m0"):
            self.check()

    def test_c5_parent_and_c6_validation_must_match(self):
        row = self.a["inputs"]["TO(NN)"]["1001"]
        for key, reason in (("parent_prediction_run_id", "C5 parent"), ("parent_fit_node_id", "C5 parent"),
                            ("scored_validation_sha256", "C6 validation"), ("fit_training_sha256", "C6 validation")):
            old = row[key]
            row[key] = "5" * 64
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                self.check()
            row[key] = old

    def test_c6_cannot_use_to_marginal_coverage(self):
        row = next(r for r in self.b["comparisons"] if r["contrast"] == "C6" and r["tag"] == "b-rf")
        row["paired_splits"].insert(0, 2000)
        with self.assertRaisesRegex(ValueError, "B matched"):
            self.check()

    def test_blocked_prediction_must_name_actual_ceo_fit(self):
        row = self.a["inputs"]["CEO(B-RF)"]["1000"]
        row["root_failure"]["run_id"] = row["parent_fit_run_id"]
        with self.assertRaisesRegex(ValueError, "blocked prediction"):
            self.check()

    def test_s0_m0_disagreement_on_fit_payload(self):
        self.b["inputs"]["ADB"]["2000"]["fit_diagnostics_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "shared s0/m0"):
            self.check()


if __name__ == "__main__":
    unittest.main()
