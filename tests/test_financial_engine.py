# Title: Test financial decision engine math, edge cases, and strategy trade-offs
# Explanation: Verify exposure, retained revenue, profit, ROI, zero-budget, negative-EV, and horizons.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.copilot.finance import (
    budget_frontier,
    compare_targeting_strategies,
    customer_financial_columns,
    effectiveness_sensitivity_grid,
    evaluate_most_expensive_baseline,
    explain_strategy_equivalence,
    revenue_exposure_by_segment,
    select_customers_for_strategy,
)
from src.copilot.schemas import FinancialAssumptions, SegmentUnitEconomics


def _synthetic_cohort() -> pd.DataFrame:
    # Title: Create deterministic synthetic customer cohort for exact math checks
    # Explanation: Mix high-prob/low-ARPU and moderate-prob/high-ARPU accounts to separate strategies.
    return pd.DataFrame(
        {
            "customer_id": ["CUST-000001", "CUST-000002", "CUST-000003", "CUST-000004"],
            "subscription_tier": ["Enterprise", "Premium", "Basic", "Basic"],
            "contract_type": ["Monthly", "Monthly", "Monthly", "Annual"],
            "monthly_charges": [100.0, 50.0, 10.0, 10.0],
            "churn_probability": [0.25, 0.20, 0.40, 0.05],
            "churn": [0, 0, 0, 0],
        }
    )


def test_customer_unit_economics_formulas():
    # Title: Verify exact customer-level revenue at risk, profit, and ROI formulas
    # Explanation: Check deterministic arithmetic on known probabilities and monthly bills.
    df = _synthetic_cohort()
    cfg = FinancialAssumptions(
        budget=100.0,
        offer_cost=20.0,
        intervention_effectiveness=0.40,
        contribution_margin_rate=0.70,
        horizon_months=12,
    )
    econ = customer_financial_columns(df["churn_probability"], df["monthly_charges"], cfg)

    # Row 0: $100 * 12 = $1200 rev; risk = 0.25 * 1200 = $300; retained rev = $120; retained margin = $84; profit = $64; ROI = 3.2
    assert np.isclose(econ.loc[0, "horizon_revenue"], 1200.0)
    assert np.isclose(econ.loc[0, "expected_revenue_at_risk"], 300.0)
    assert np.isclose(econ.loc[0, "expected_retained_revenue"], 120.0)
    assert np.isclose(econ.loc[0, "expected_retained_margin"], 84.0)
    assert np.isclose(econ.loc[0, "expected_incremental_profit"], 64.0)
    assert np.isclose(econ.loc[0, "expected_roi"], 3.2)

    # Row 2 (Basic $10, p=0.40): rev=$120; risk=$48; retained margin = 48 * 0.4 * 0.7 = $13.44; profit = 13.44 - 20 = -$6.56
    assert np.isclose(econ.loc[2, "expected_incremental_profit"], -6.56)
    assert bool(econ.loc[2, "positive_expected_profit"]) is False


def test_zero_budget_scenario():
    # Title: Verify zero-budget scenarios select nobody and incur zero cost
    # Explanation: Ensure ROI is None rather than NaN or division-by-zero when budget is $0.
    df = _synthetic_cohort()
    cfg = FinancialAssumptions(budget=0.0, offer_cost=20.0, intervention_effectiveness=0.40)
    for strat in ("highest_incremental_profit", "highest_revenue_at_risk", "highest_churn_probability"):
        selected, summary = select_customers_for_strategy(df, strat, cfg)
        assert len(selected) == 0
        assert summary["customers_selected"] == 0
        assert summary["intervention_cost"] == 0.0
        assert summary["expected_incremental_profit"] == 0.0
        assert summary["expected_roi"] is None


def test_negative_profit_scenarios_are_gated_by_profit_strategy():
    # Title: Verify negative-profit interventions are blocked under profit targeting
    # Explanation: Confirm expensive offers select 0 customers under profit gating while exposing losses in naive rules.
    df = _synthetic_cohort()
    expensive_cfg = FinancialAssumptions(
        budget=80.0,
        offer_cost=200.0,
        intervention_effectiveness=0.20,
        contribution_margin_rate=0.70,
        max_capacity_fraction=1.0,
    )
    # Budget $80 < offer_cost $200 -> 0 feasible
    _, sum_infeasible = select_customers_for_strategy(df, "highest_incremental_profit", expensive_cfg)
    assert sum_infeasible["customers_selected"] == 0

    # Budget $800 allows 4 offers at $200, all negative-EV (max retained margin is 300 * 0.2 * 0.7 = $42 < $200)
    funded_neg_cfg = expensive_cfg.model_copy(update={"budget": 800.0})
    sel_prof, sum_prof = select_customers_for_strategy(df, "highest_incremental_profit", funded_neg_cfg)
    sel_prob, sum_prob = select_customers_for_strategy(df, "highest_churn_probability", funded_neg_cfg)

    assert len(sel_prof) == 0
    assert sum_prof["expected_incremental_profit"] == 0.0
    assert sum_prof["negative_profit_prevented"] is True

    assert len(sel_prob) == 4
    assert sum_prob["expected_incremental_profit"] < 0.0
    assert sum_prob["negative_profit_customers_selected"] == 4


def test_strategy_divergence_and_budget_constraints():
    # Title: Verify budget caps and strategy ranking differences
    # Explanation: Show probability ranking picks high-churn Basic while profit ranking picks Enterprise.
    df = _synthetic_cohort()
    cfg = FinancialAssumptions(
        budget=20.0,
        offer_cost=20.0,
        intervention_effectiveness=0.40,
        contribution_margin_rate=0.70,
        max_capacity_fraction=1.0,
    )
    cmp = compare_targeting_strategies(df, cfg).set_index("strategy")
    assert (cmp["intervention_cost"] <= 20.0).all()
    assert cmp.loc["highest_incremental_profit", "expected_incremental_profit"] == pytest.approx(64.0)
    assert cmp.loc["highest_churn_probability", "expected_incremental_profit"] == pytest.approx(-6.56)


def test_time_horizon_consistency():
    # Title: Check proportional scaling across 6, 12, and 24 month horizons
    # Explanation: Confirm expected revenue exposure and retained revenue scale linearly with horizon_months.
    df = _synthetic_cohort()
    e6 = customer_financial_columns(df["churn_probability"], df["monthly_charges"], FinancialAssumptions(horizon_months=6))
    e12 = customer_financial_columns(df["churn_probability"], df["monthly_charges"], FinancialAssumptions(horizon_months=12))
    e24 = customer_financial_columns(df["churn_probability"], df["monthly_charges"], FinancialAssumptions(horizon_months=24))

    np.testing.assert_allclose(e12["expected_revenue_at_risk"], 2.0 * e6["expected_revenue_at_risk"])
    np.testing.assert_allclose(e24["expected_revenue_at_risk"], 2.0 * e12["expected_revenue_at_risk"])
    np.testing.assert_allclose(e24["expected_retained_revenue"], 2.0 * e12["expected_retained_revenue"])


def test_frontier_and_sensitivity_and_exposure_tables():
    # Title: Validate budget frontier, sensitivity grid, and segment exposure helpers
    # Explanation: Ensure helper outputs preserve accounting identities and share sums to 1.0.
    df = _synthetic_cohort()
    cfg = FinancialAssumptions(budget=40.0, offer_cost=20.0, intervention_effectiveness=0.40, max_capacity_fraction=1.0)
    frontier = budget_frontier(df, cfg, budgets=[0.0, 20.0, 40.0, 80.0])
    assert set(frontier["strategy"].unique()) == {
        "highest_incremental_profit",
        "highest_revenue_at_risk",
        "highest_churn_probability",
    }
    prof_curve = frontier.loc[frontier["strategy"] == "highest_incremental_profit"].sort_values("budget")
    # Only 2 accounts have positive EV ($64 and +$13.60), so $80 budget still selects only 2 accounts!
    assert list(prof_curve["customers_selected"]) == [0, 1, 2, 2]

    sens = effectiveness_sensitivity_grid(df, cfg, effectiveness_rates=[0.10, 0.40], offer_costs=[10.0, 20.0])
    assert len(sens) == 4

    exp = revenue_exposure_by_segment(df, group_by="subscription_tier", horizon_months=12)
    assert exp["share_of_revenue_at_risk"].sum() == pytest.approx(1.0)


def test_uniform_equivalence_and_segment_override_divergence():
    # Title: Verify affine equivalence under uniform parameters and divergence under tier overrides
    # Explanation: Prove revenue-based and profit-based rankings match uniformly but diverge with tier economics.
    df = pd.DataFrame(
        {
            "customer_id": ["CUST-000001", "CUST-000002", "CUST-000003"],
            "subscription_tier": ["Enterprise", "Premium", "Standard"],
            "contract_type": ["Monthly", "Monthly", "Monthly"],
            "monthly_charges": [100.0, 75.0, 50.0],
            "churn_probability": [0.20, 0.25, 0.30],
            "churn": [0, 0, 0],
        }
    )
    uniform_cfg = FinancialAssumptions(
        budget=20.0,
        offer_cost=20.0,
        intervention_effectiveness=0.40,
        contribution_margin_rate=0.70,
        max_capacity_fraction=1.0,
    )
    cmp_uniform = compare_targeting_strategies(df, uniform_cfg)
    eq_uniform = explain_strategy_equivalence(cmp_uniform, uniform_cfg)
    assert eq_uniform["strategies_coincide"] is True

    # Revenue at risk: CUST-000001 = $240, CUST-000002 = $225, CUST-000003 = $180 -> Revenue-based picks CUST-000001.
    # Give Premium higher margin/effectiveness and lower cost so Profit-based picks CUST-000002 instead!
    adv_cfg = FinancialAssumptions(
        budget=20.0,
        offer_cost=20.0,
        intervention_effectiveness=0.40,
        contribution_margin_rate=0.70,
        max_capacity_fraction=1.0,
        segment_overrides={
            "Enterprise": SegmentUnitEconomics(contribution_margin_rate=0.50, offer_cost=20.0, intervention_effectiveness=0.25),
            "Premium": SegmentUnitEconomics(contribution_margin_rate=0.85, offer_cost=15.0, intervention_effectiveness=0.50),
            "Standard": SegmentUnitEconomics(contribution_margin_rate=0.60, offer_cost=15.0, intervention_effectiveness=0.30),
        },
    )
    sel_rev, sum_rev = select_customers_for_strategy(df, "highest_revenue_at_risk", adv_cfg)
    sel_prof, sum_prof = select_customers_for_strategy(df, "highest_incremental_profit", adv_cfg)
    assert sel_rev.iloc[0]["customer_id"] == "CUST-000001"
    assert sel_prof.iloc[0]["customer_id"] == "CUST-000002"
    assert sum_prof["expected_incremental_profit"] > sum_rev["expected_incremental_profit"]


def test_most_expensive_no_ml_baseline_comparison():
    # Title: Verify ML value ranking outperforms billing-only most-expensive heuristic
    # Explanation: Check retained revenue and paid-offer profit deltas on controlled inputs.
    df = pd.DataFrame(
        {
            "customer_id": ["CUST-000001", "CUST-000002", "CUST-000003"],
            "subscription_tier": ["Enterprise", "Enterprise", "Premium"],
            "monthly_charges": [100.0, 100.0, 80.0],
            "churn_probability": [0.01, 0.02, 0.35],
            "churn": [0, 0, 0],
        }
    )
    cfg = FinancialAssumptions(budget=20.0, offer_cost=20.0, intervention_effectiveness=0.40, contribution_margin_rate=0.70)
    res = evaluate_most_expensive_baseline(df, target_count=1, assumptions=cfg)
    assert res["most_expensive_no_ml"]["paid_offer_expected_profit"] < 0.0
    assert res["ml_profit_gated"]["paid_offer_expected_profit"] > 50.0
    assert res["ml_lift_over_expensive_heuristic"]["retained_revenue_gain_same_k"] > 100.0
