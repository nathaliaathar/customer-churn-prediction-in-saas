# Title: Verify dashboard-to-copilot numerical consistency and model regression invariants
# Explanation: Guarantee identical numbers across UI and chatbot while preserving validated ML metrics.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.copilot.agent import RevenueIQAgent
from src.copilot.optional_llm import LLMSettings
from src.copilot.finance import compare_targeting_strategies, revenue_exposure_by_segment
from src.copilot.schemas import FinancialAssumptions, SegmentFilters
from src.copilot.store import get_store
from src.copilot.tools import (
    get_customer_churn_prediction,
    get_model_performance,
    get_revenue_at_risk,
    simulate_retention_strategy,
)


@pytest.fixture(scope="module")
def store():
    # Title: Provide shared AnalyticsStore fixture
    # Explanation: Share initialized model and customer scores across consistency checks.
    return get_store()


def test_copilot_matches_dashboard_financial_functions_identically(store):
    # Title: Assert zero discrepancy between AI Copilot outputs and dashboard functions
    # Explanation: Verify identical filters and assumptions produce identical exposure, profit, and ROI.
    filters = SegmentFilters(subscription_tier=["Premium", "Enterprise"], contract_type=["Monthly"], scope="active")
    assumptions = FinancialAssumptions(
        budget=12_000.0,
        offer_cost=20.0,
        intervention_effectiveness=0.35,
        contribution_margin_rate=0.70,
        horizon_months=12,
    )

    cohort = store.filter_frame(filters)
    direct_exposure = revenue_exposure_by_segment(cohort, group_by="subscription_tier", horizon_months=12)
    tool_exposure = get_revenue_at_risk(filters, group_by="subscription_tier", horizon_months=12, store=store)

    assert tool_exposure["customers_analyzed"] == len(cohort)
    assert tool_exposure["total_expected_revenue_at_risk"] == pytest.approx(
        float(direct_exposure["expected_revenue_at_risk"].sum()), abs=1e-2
    )

    direct_sim = compare_targeting_strategies(cohort, assumptions).set_index("strategy")
    tool_sim = simulate_retention_strategy(
        budget=assumptions.budget,
        offer_cost=assumptions.offer_cost,
        intervention_effectiveness=assumptions.intervention_effectiveness,
        contribution_margin_rate=assumptions.contribution_margin_rate,
        horizon_months=assumptions.horizon_months,
        filters=filters,
        store=store,
    )
    tool_strats = {s["strategy"]: s for s in tool_sim["strategy_comparison"]}

    for strat_name, direct_row in direct_sim.iterrows():
        t_row = tool_strats[strat_name]
        assert t_row["customers_selected"] == int(direct_row["customers_selected"])
        assert t_row["intervention_cost"] == pytest.approx(float(direct_row["intervention_cost"]), abs=1e-2)
        assert t_row["expected_retained_revenue"] == pytest.approx(float(direct_row["expected_retained_revenue"]), abs=1e-2)
        assert t_row["expected_incremental_profit"] == pytest.approx(float(direct_row["expected_incremental_profit"]), abs=1e-2)

    agent = RevenueIQAgent(store=store, llm_settings=LLMSettings(api_key=None, model="none", base_url=None))
    chat_res = agent.ask("How much revenue is currently at risk?")
    chat_tool_out = chat_res.raw_tool_outputs[0]["output"]
    full_active = store.filter_frame(SegmentFilters(scope="active"))
    expected_total_risk = float((full_active["churn_probability"] * full_active["monthly_charges"] * 12.0).sum())
    assert chat_tool_out["total_expected_revenue_at_risk"] == pytest.approx(expected_total_risk, abs=1e-2)


def test_customer_prediction_matches_store_frame_exact(store):
    # Title: Verify single-customer tool output matches scored store table
    # Explanation: Ensure customer lookup and financial formulas match row-level scores.
    cid = "CUST-043640"
    row = store.get_customer_row(cid)
    pred = get_customer_churn_prediction(cid, store=store)
    assert pred["churn_probability"] == pytest.approx(float(row["churn_probability"]), abs=1e-6)
    assert pred["financials"]["expected_revenue_at_risk"] == pytest.approx(
        float(row["expected_revenue_at_risk"]), abs=1e-2
    )


def test_validated_model_and_frozen_policy_regression(store):
    # Title: Lock validated churn model artifacts and holdout performance metrics
    # Explanation: Guarantee extending the project did not retrain or alter validated results.
    perf = get_model_performance(store=store)
    assert perf["selected_model"] == "logistic"
    assert perf["calibration_method"] == "sigmoid"
    assert perf["feature_set"] == "base"

    assert perf["validation_metrics"]["average_precision"] == pytest.approx(0.1103, abs=1e-4)
    assert perf["validation_metrics"]["roc_auc"] == pytest.approx(0.7504, abs=1e-4)
    assert perf["test_metrics"]["average_precision"] == pytest.approx(0.1049, abs=1e-4)
    assert perf["test_metrics"]["roc_auc"] == pytest.approx(0.7381, abs=1e-4)
    assert perf["test_metrics"]["brier_score"] == pytest.approx(0.02992, abs=1e-5)

    assert perf["frozen_policy_results"]["validation_contacts"] == 172
    assert perf["frozen_policy_results"]["validation_expected_profit"] == pytest.approx(2245.31, abs=1e-2)
    assert perf["frozen_policy_results"]["test_contacts"] == 267
    assert perf["frozen_policy_results"]["test_observed_churners_in_target_list"] == 30

    val_parquet = store.decision_dir / "scores_validation.parquet"
    import pandas as pd

    saved_val = pd.read_parquet(val_parquet).set_index("customer_id")
    live_val = store.frame.loc[store.frame["split"] == "validation"].set_index("customer_id")
    np.testing.assert_allclose(
        live_val.loc[saved_val.index, "churn_probability"].to_numpy(),
        saved_val["probability"].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
