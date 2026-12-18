import unittest

from scripts.campaign_storage_cost import _project_storage


def node(node_id, kind, dataset, **spec):
    return {"node_id": node_id, "kind": kind, "context": {"dataset": dataset}, "spec": spec}


def sample(n, size, files=9, status="success"):
    return {"node_id": n["node_id"], "run_id": "run-" + n["node_id"], "kind": n["kind"],
            "dataset": n["context"]["dataset"], "status": status,
            "storage": {"logical_bytes": size, "file_count": files}}


def project(nodes, observations):
    totals = {"unique_stage_count": len(observations),
              "unique_stage_logical_bytes": sum(s["storage"]["logical_bytes"] for s in observations),
              "unique_stage_file_count": sum(s["storage"]["file_count"] for s in observations)}
    return _project_storage({n["node_id"]: n for n in nodes}, {"stages": observations, "totals": totals})


class CampaignStorageTests(unittest.TestCase):
    def test_median_prices_outstanding_only_and_legacy_has_no_price(self):
        stage = [node(str(i), "fit", "adult", system="RW-RF") for i in range(5)]
        legacy = node("legacy", "legacy_task", "adult")
        result = project([*stage, legacy], [sample(stage[0], 10), sample(stage[1], 20)])
        self.assertEqual(result["outstanding_logical_bytes"], {"min": 30, "median": 45, "max": 60})
        self.assertEqual(result["gross_priced_logical_bytes"]["median"], 75)
        self.assertEqual(result["gross_priced_file_count"], 45)
        self.assertEqual(result["unpriced_legacy_nodes"], {"legacy_task": 1})

    def test_failed_observation_counts_once_and_never_prices_a_success(self):
        rf = node("rf", "fit", "german", system="B-RF")
        lr = node("lr", "fit", "german", system="B-LR")
        def ceo(name, parent):
            return node(name, "postprocess_fit", "german", method="CEO", parent_fit_id=parent["node_id"],
                        parent_score_transform="none", parameters={"cost_constraint": "weighted"})
        a, b, c = ceo("a", rf), ceo("b", rf), ceo("c", lr)
        result = project([rf, lr, a, b, c], [sample(a, 2, 5, "failed"), sample(c, 99)])
        self.assertEqual(result["outstanding_by_basis"], {"same_dataset_method_proxy": 1, "matching_payload": 0,
                                                          "unpriced": 2})
        self.assertEqual(result["gross_priced_logical_bytes"]["median"], 200)
        self.assertEqual(result["observed_failed_nodes"], 1)
        prediction = node("p", "prediction", "german", fitted_id="a")
        # A fitted-model payload is not a price for its prediction-only child.
        with_prediction = project([rf, lr, a, b, c, prediction], [sample(a, 2, 5, "failed"), sample(c, 99)])
        self.assertEqual(with_prediction["unpriced_controlled_nodes"], 3)

    def test_duplicate_run_cannot_inflate_observed_storage(self):
        a, b = [node(i, "fit", "adult", system="B-LR") for i in ("a", "b")]
        s, t = sample(a, 10), sample(b, 20)
        t["run_id"] = s["run_id"]
        with self.assertRaisesRegex(ValueError, "Repeated pilot run identity"):
            project([a, b], [s, t])

    def test_peers_do_not_cross_dataset_boundary(self):
        a, b = [node(i, "fit", i, system="B-LR") for i in ("adult", "taiwan")]
        result = project([a, b], [sample(a, 20)])
        self.assertEqual(result["unpriced_controlled_nodes"], 1)
        self.assertEqual(result["gross_priced_logical_bytes"]["median"], 20)
