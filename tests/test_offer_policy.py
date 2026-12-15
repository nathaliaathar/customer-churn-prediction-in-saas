import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.offer_policy import (
    break_even_retention_rate,
    campaign_at_k,
    choose_campaign,
    expected_value_at_k,
    feasible_customer_limit,
    two_proportion_sample_size,
)


class OfferPolicyTests(unittest.TestCase):
    def test_campaign_counts_and_f1(self):
        y = np.array([1, 0, 0, 0])
        scores = np.array([0.9, 0.2, 0.1, 0.0])
        top = campaign_at_k(y, scores, 1)
        self.assertEqual(top["true_positives"], 1)
        self.assertEqual(top["false_positives"], 0)
        self.assertEqual(top["false_negatives"], 0)
        self.assertAlmostEqual(top["precision_at_k"], 1)
        self.assertAlmostEqual(top["recall_at_k"], 1)
        self.assertAlmostEqual(top["f1"], 1)
        self.assertAlmostEqual(top["lift_at_k"], 4)
        everyone = campaign_at_k(y, scores, 4)
        self.assertEqual(everyone["true_positives"] + everyone["false_positives"], 4)
        self.assertEqual(everyone["true_positives"] + everyone["false_negatives"], 1)
        self.assertAlmostEqual(everyone["f1"], 0.4)

    def test_profit_uses_the_sum_of_scores(self):
        scores = np.array([0.20, 0.12, 0.09, 0.01])
        priced = expected_value_at_k(scores, 2, cost=20, margin=500, retention_rate=0.40)
        self.assertAlmostEqual(priced["expected_churners"], 0.32)
        self.assertAlmostEqual(priced["expected_retained"], 0.128)
        self.assertAlmostEqual(priced["contribution"], 64)
        self.assertAlmostEqual(priced["cost"], 40)
        self.assertAlmostEqual(priced["profit"], 24)
        self.assertAlmostEqual(priced["roi"], 24 / 40)

    def test_best_list_stops_when_the_next_customer_loses_money(self):
        scores = np.array([0.20, 0.12, 0.09, 0.01])
        chosen = choose_campaign(scores, 20, 500, 0.40, budget=10_000, capacity_fraction=1)
        self.assertEqual(chosen["customers"], 2)
        self.assertAlmostEqual(chosen["profit"], 24)

    def test_negative_campaigns_recommend_nobody(self):
        scores = np.array([0.05, 0.04, 0.03, 0.01])
        chosen = choose_campaign(scores, 20, 500, 0.40, budget=10_000, capacity_fraction=1)
        self.assertEqual(chosen["customers"], 0)
        self.assertAlmostEqual(chosen["profit"], 0)

    def test_budget_and_capacity_bind(self):
        scores = np.array([0.20, 0.12, 0.09, 0.01])
        self.assertEqual(feasible_customer_limit(4, budget=20, cost=20, capacity_fraction=1), 1)
        capped = choose_campaign(scores, 20, 500, 0.40, budget=20, capacity_fraction=1)
        self.assertEqual(capped["customers"], 1)
        self.assertEqual(feasible_customer_limit(4, budget=10_000, cost=20, capacity_fraction=0.25), 1)

    def test_break_even_rate(self):
        rate = break_even_retention_rate(expected_churners=0.5, customers=1, cost=20, margin=500)
        self.assertAlmostEqual(rate, 0.08)

    def test_sample_size_is_a_positive_count(self):
        n_per_arm = two_proportion_sample_size(0.11, 0.09)
        self.assertGreater(n_per_arm, 1000)


if __name__ == "__main__":
    unittest.main()
