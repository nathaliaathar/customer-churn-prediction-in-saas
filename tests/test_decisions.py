import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.decisions import apply_frozen_policy, incremental_value, probability_order, profit_along_order
from src.features import SnapshotPreprocessor, prepare_frame, validate_raw_frame
from src.monitoring import population_stability_index
from src.offer_policy import two_proportion_sample_size


class DecisionTests(unittest.TestCase):
    def test_value_order_prefers_the_expensive_plan_when_risk_ties(self):
        probabilities = np.array([0.2, 0.2])
        charges = np.array([9.99, 99.99])
        values = incremental_value(probabilities, charges, 0.4, 0.7, 20)
        self.assertGreater(values[1], values[0])
        order = np.argsort(-values)
        chosen = profit_along_order(values, order, 20, 10_000, 1)
        self.assertGreaterEqual(chosen["profit"], 0)

    def test_negative_values_contact_nobody(self):
        values = np.array([-5.0, -1.0, -0.2])
        chosen = profit_along_order(values, np.arange(3), 20, 10_000, 1)
        self.assertEqual(chosen["customers"], 0)
        self.assertEqual(chosen["profit"], 0)

    def test_frozen_policy_respects_the_budget(self):
        policy = {
            "offer_cost": 20.0,
            "contribution_rate": 0.7,
            "incremental_retention_rate": 0.4,
            "max_budget": 40.0,
            "max_capacity_fraction": 1.0,
            "rank_by": "expected_value",
            "cutoff": 0.0,
        }
        selected, _ = apply_frozen_policy(
            np.array([0.9, 0.8, 0.7, 0.6]),
            np.array([99.99, 99.99, 99.99, 99.99]),
            policy,
        )
        self.assertLessEqual(int(selected.sum()), 2)

    def test_probability_order_is_descending(self):
        order = probability_order(np.array([0.1, 0.4, 0.2]))
        self.assertEqual(list(order), [1, 2, 0])

    def test_duplicate_customers_are_rejected(self):
        frame = pd.DataFrame({"customer_id": [1, 1]})
        with self.assertRaises(ValueError):
            validate_raw_frame(frame)

    def test_psi_is_zero_for_the_same_sample(self):
        sample = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        self.assertAlmostEqual(population_stability_index(sample, sample), 0.0)

    def test_sample_size_matches_a_two_point_drop(self):
        per_arm = two_proportion_sample_size(0.11, 0.09)
        self.assertGreater(per_arm, 1000)

    def test_unseen_category_does_not_break_inference(self):
        raw = _tiny_raw()
        prepared, _ = prepare_frame(raw, "base")
        features = prepared.drop(columns=["churn"])
        encoder = SnapshotPreprocessor().fit(features.iloc[:1])
        novel = features.iloc[1:].copy()
        novel["gender"] = "Not in the fit"
        transformed = encoder.transform(novel)
        self.assertEqual(transformed.shape[0], 1)
        self.assertTrue(np.isfinite(transformed).all())

    def test_prepare_frame_drops_revenue_without_using_a_new_label_rule(self):
        raw = _tiny_raw()
        prepared, gap = prepare_frame(raw, "no_cancellation")
        self.assertNotIn("total_revenue", prepared.columns)
        self.assertNotIn("cancellation_page_visits", prepared.columns)
        self.assertEqual(gap, 0.0)


def _tiny_raw():
    row = {
        "customer_id": "c1",
        "signup_date": "2024-01-01",
        "age": 30,
        "gender": "Female",
        "country": "US",
        "tenure_months": 10,
        "contract_type": "Monthly",
        "logins_per_month": 4,
        "last_login_days_ago": 3,
        "avg_session_duration_min": 12,
        "feature_usage_score": 40,
        "activity_trend": "Stable",
        "primary_device": "Mobile",
        "has_downloaded_content": 0,
        "subscription_tier": "Basic",
        "monthly_charges": 9.99,
        "discount_percentage": 0,
        "total_revenue": 99.9,
        "payment_method": "Credit Card",
        "payment_failures_count": 0,
        "auto_renew": 1,
        "support_tickets_opened": 1,
        "avg_resolution_time_hours": 5,
        "unresolved_tickets": 0,
        "complaints_filed": 0,
        "csat_score": 4,
        "emails_sent_last_30d": 2,
        "email_open_rate_pct": 50,
        "email_click_rate_pct": 10,
        "nps_score": 8,
        "survey_completed": 1,
        "survey_feedback_sentiment": "Positive",
        "product_feedback_score": 4,
        "cancellation_page_visits": 0,
        "promotional_opt_in": 1,
        "referrals_made": 0,
        "churn": 0,
    }
    other = dict(row)
    other["customer_id"] = "c2"
    other["churn"] = 1
    return pd.DataFrame([row, other])


if __name__ == "__main__":
    unittest.main()
