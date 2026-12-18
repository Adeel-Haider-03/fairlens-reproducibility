import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.diagnose_eg_probability import observe_pmf, diagnose
from research.campaign import GateError


class ProbeTests(unittest.TestCase):
    def test_one_ulp_evidence_preserves_raw_scores_and_reconstructs_votes(self):
        high = np.nextafter(1., np.inf)
        model = SimpleNamespace(weights_={0: high}, _hs=[lambda X: np.ones(len(X))], n_oracle_calls_=3, last_iter_=1)
        raw = np.array([[1-high, high], [1., 0.]])
        before = raw.copy()
        report = observe_pmf(model, np.ones((2, 1)), raw)
        np.testing.assert_array_equal(raw, before)
        self.assertEqual(report["out_of_bounds_positive_count"], 1)
        self.assertEqual(report["positive_max"], high)
        self.assertEqual(report["weight_sum_fsum"], high)
        self.assertEqual(report["reconstructed_offending_rows"][0]["math_fsum"], high)
        self.assertEqual(report["positive_max_hex"], high.hex())

    def test_in_range_values_require_no_extra_oracle_predictions(self):
        def unexpected(*args):
            self.fail("Should not reconstruct non-offending rows")
        model = SimpleNamespace(weights_={0: 1.}, _hs=[unexpected], n_oracle_calls_=1, last_iter_=0)
        report = observe_pmf(model, np.ones((2,1)), np.array([[.4,.6],[1.,0.]]))
        self.assertEqual(report["reconstructed_offending_rows"], [])

    def test_closed_gate_stops_before_reading_or_training_failed_source(self):
        with patch("scripts.diagnose_eg_probability._read", return_value={}) as reader, \
             patch("scripts.diagnose_eg_probability.verify_manifest"), \
             patch("scripts.diagnose_eg_probability.gate_blockers", return_value=["fixture closed"]):
            with self.assertRaises(GateError):
                diagnose("manifest", "absent", gates="gates", store_root="must-not-exist")
            self.assertEqual(reader.call_count, 1)


if __name__ == "__main__":
    unittest.main()
