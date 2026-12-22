# Title: Compute customer unit economics, budget allocations, and sensitivity tables
# Explanation: Provide one consistent deterministic financial engine shared by dashboard views and copilot tools.

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_NB_DIR = Path(__file__).resolve().parents[2]
if str(_NB_DIR) not in sys.path:
    sys.path.insert(0, str(_NB_DIR))

from src.copilot.config import DEFAULT_HORIZON_MONTHS
from src.copilot.schemas import FinancialAssumptions, StrategyName
from src.decisions import choose_value_campaign, probability_order
from src.offer_policy import break_even_retention_rate, feasible_customer_limit

STRATEGIES: tuple[StrategyName, ...] = (
    "highest_incremental_profit",
    "highest_revenue_at_risk",
    "highest_churn_probability",
)

STRATEGY_LABELS: dict[str, str] = {
    "highest_incremental_profit": "Highest Expected Incremental Profit (Positive-EV Gated)",
    "highest_revenue_at_risk": "Highest Expected Revenue at Risk",
    "highest_churn_probability": "Highest Predicted Churn Probability",
}

HORIZON_METHODOLOGY_NOTE = (
    "Churn probability is calibrated on a static cross-sectional customer snapshot (3.20% observed exit rate; "
    "no churn timestamps or longitudinal survival window). Revenue exposure multiplies this cross-sectional "
    "propensity by annualized recurring billing (monthly_charges * horizon_months, default 12 months), forming "
    "a probability-weighted annual revenue exposure index rather than a longitudinally validated 12-month churn probability."
)

UNIFORM_EQUIVALENCE_NOTE = (
    "Under uniform margin (m), uniform intervention effectiveness (e), and uniform offer cost (c), customer "
    "expected incremental profit is pi_i = revenue_at_risk_i * (e * m) - c. Because e * m > 0 is a positive "
    "constant and c is a constant shift, pi_i is a strictly increasing affine transformation of revenue_at_risk_i. "
    "Revenue-based and profit-based rankings are therefore identical up to the positive-EV cutoff (pi_i > 0), "
    "diverging only when budget exceeds positive-EV supply or when segment-level margins, costs, or effectiveness differ."
)

METRIC_DEFINITIONS: dict[str, str] = {
    "churn_probability": "Cross-sectional snapshot churn propensity calibrated via sigmoid scaling (not a longitudinal 12-month hazard).",
    "customer_horizon_revenue": "monthly_charges * horizon_months (12 months = annualized recurring billing).",
    "expected_revenue_at_risk": "churn_probability * customer_horizon_revenue (cross-sectional propensity-weighted exposure, not realized loss).",
    "expected_retained_revenue": "churn_probability * intervention_effectiveness * customer_horizon_revenue (scenario estimate, not causal lift).",
    "expected_retained_margin": "expected_retained_revenue * contribution_margin_rate.",
    "intervention_cost": "sum of per-customer offer_cost across targeted accounts.",
    "expected_incremental_profit": "expected_retained_margin - intervention_cost.",
    "expected_roi": "expected_incremental_profit / intervention_cost (None when intervention_cost is $0).",
    "break_even_effectiveness": "intervention_cost / sum(churn_probability * customer_horizon_revenue * contribution_margin_rate).",
}


def _resolve_customer_parameters(
    n: int,
    cfg: FinancialAssumptions,
    segments: np.ndarray | pd.Series | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Title: Resolve per-customer margin, effectiveness, and offer cost arrays
    # Explanation: Apply uniform assumptions by default or tier-specific overrides in advanced scenario mode.
    margins = np.full(n, float(cfg.contribution_margin_rate), dtype=float)
    effects = np.full(n, float(cfg.intervention_effectiveness), dtype=float)
    costs = np.full(n, float(cfg.offer_cost), dtype=float)

    if cfg.segment_overrides and segments is not None and n > 0:
        seg_arr = np.asarray(segments, dtype=str)
        for tier_name, override in cfg.segment_overrides.items():
            mask = seg_arr == tier_name
            if np.any(mask):
                margins[mask] = float(override.contribution_margin_rate)
                effects[mask] = float(override.intervention_effectiveness)
                costs[mask] = float(override.offer_cost)
    return margins, effects, costs


def customer_financial_columns(
    probabilities: np.ndarray | pd.Series,
    monthly_charges: np.ndarray | pd.Series,
    assumptions: FinancialAssumptions | None = None,
    segments: np.ndarray | pd.Series | None = None,
) -> pd.DataFrame:
    # Title: Calculate per-customer revenue exposure and intervention unit economics
    # Explanation: Apply consistent horizon, margin, effectiveness, and offer cost (uniform or per-tier).
    cfg = assumptions or FinancialAssumptions()
    p = np.asarray(probabilities, dtype=float)
    charges = np.asarray(monthly_charges, dtype=float)
    margins, effects, costs = _resolve_customer_parameters(len(p), cfg, segments)

    horizon_revenue = charges * float(cfg.horizon_months)
    horizon_margin = horizon_revenue * margins
    revenue_at_risk = p * horizon_revenue
    margin_at_risk = p * horizon_margin
    retained_revenue = revenue_at_risk * effects
    retained_margin = margin_at_risk * effects
    incremental_profit = retained_margin - costs

    roi = np.full_like(p, np.nan, dtype=float)
    np.divide(incremental_profit, costs, out=roi, where=costs > 0)

    break_even = np.full_like(p, np.nan, dtype=float)
    np.divide(costs, margin_at_risk, out=break_even, where=margin_at_risk > 0)

    return pd.DataFrame(
        {
            "horizon_revenue": horizon_revenue,
            "horizon_margin": horizon_margin,
            "expected_revenue_at_risk": revenue_at_risk,
            "expected_margin_at_risk": margin_at_risk,
            "expected_retained_revenue": retained_revenue,
            "expected_retained_margin": retained_margin,
            "intervention_cost": costs,
            "applied_margin_rate": margins,
            "applied_effectiveness": effects,
            "expected_incremental_profit": incremental_profit,
            "expected_roi": roi,
            "break_even_effectiveness": break_even,
            "positive_expected_profit": incremental_profit > 0.0,
        }
    )


def _select_under_variable_costs(
    order_candidates: np.ndarray,
    costs: np.ndarray,
    budget: float,
    capacity_limit: int,
) -> np.ndarray:
    # Title: Select ranked accounts greedily within budget and capacity limits
    # Explanation: Support heterogeneous tier-specific offer costs without exceeding available budget.
    chosen: list[int] = []
    remaining = float(budget)
    for idx in order_candidates:
        if len(chosen) >= capacity_limit:
            break
        c_i = float(costs[idx])
        if c_i <= remaining + 1e-9:
            chosen.append(int(idx))
            remaining -= c_i
    return np.asarray(chosen, dtype=int)


def select_customers_for_strategy(
    frame: pd.DataFrame,
    strategy: StrategyName,
    assumptions: FinancialAssumptions | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    # Title: Rank and select customers under a targeting strategy and budget
    # Explanation: Respect budget and capacity limits while gating negative-profit offers for profit optimization.
    cfg = assumptions or FinancialAssumptions()
    n = len(frame)
    seg_col = frame["subscription_tier"] if "subscription_tier" in frame.columns else None
    econ = customer_financial_columns(frame["churn_probability"], frame["monthly_charges"], cfg, segments=seg_col)
    econ.index = frame.index
    base = frame.drop(columns=[c for c in econ.columns if c in frame.columns])
    combined = pd.concat([base, econ], axis=1)

    if n == 0 or cfg.budget <= 0:
        empty = combined.iloc[0:0].copy()
        return empty, _summarize_selection(combined, empty, strategy, cfg)

    p = combined["churn_probability"].to_numpy(dtype=float)
    rev_risk = combined["expected_revenue_at_risk"].to_numpy(dtype=float)
    inc_profit = combined["expected_incremental_profit"].to_numpy(dtype=float)
    costs = combined["intervention_cost"].to_numpy(dtype=float)

    if not cfg.has_segment_overrides:
        if cfg.offer_cost > 0 and cfg.budget < cfg.offer_cost:
            empty = combined.iloc[0:0].copy()
            return empty, _summarize_selection(combined, empty, strategy, cfg)

        limit = feasible_customer_limit(
            n_customers=n,
            budget=cfg.budget,
            cost=cfg.offer_cost,
            capacity_fraction=cfg.max_capacity_fraction,
        )
        if limit <= 0:
            empty = combined.iloc[0:0].copy()
            return empty, _summarize_selection(combined, empty, strategy, cfg)

        if strategy == "highest_incremental_profit":
            choice = choose_value_campaign(
                values=inc_profit,
                offer_cost=cfg.offer_cost,
                budget=cfg.budget,
                capacity_fraction=cfg.max_capacity_fraction,
            )
            k = int(choice["customers"])
            order = choice["order"][:k]
        elif strategy == "highest_revenue_at_risk":
            order = np.argsort(-rev_risk, kind="mergesort")[:limit]
        elif strategy == "highest_churn_probability":
            order = probability_order(p)[:limit]
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")
    else:
        capacity_limit = int(np.floor(n * cfg.max_capacity_fraction))
        if capacity_limit <= 0 or float(np.min(costs)) > cfg.budget:
            empty = combined.iloc[0:0].copy()
            return empty, _summarize_selection(combined, empty, strategy, cfg)

        if strategy == "highest_incremental_profit":
            pos_idx = np.flatnonzero(inc_profit > 0.0)
            efficiency = np.where(costs[pos_idx] > 0, inc_profit[pos_idx] / costs[pos_idx], inc_profit[pos_idx])
            ranked_pos = pos_idx[np.argsort(-efficiency, kind="mergesort")]
            order = _select_under_variable_costs(ranked_pos, costs, cfg.budget, capacity_limit)
        elif strategy == "highest_revenue_at_risk":
            ranked = np.argsort(-rev_risk, kind="mergesort")
            order = _select_under_variable_costs(ranked, costs, cfg.budget, capacity_limit)
        elif strategy == "highest_churn_probability":
            ranked = probability_order(p)
            order = _select_under_variable_costs(ranked, costs, cfg.budget, capacity_limit)
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

    selected = combined.iloc[order].copy()
    selected["selection_rank"] = np.arange(1, len(selected) + 1)
    return selected, _summarize_selection(combined, selected, strategy, cfg)


def _summarize_selection(
    eligible: pd.DataFrame,
    selected: pd.DataFrame,
    strategy: StrategyName,
    cfg: FinancialAssumptions,
) -> dict[str, Any]:
    # Title: Aggregate portfolio metrics for one selected target list
    # Explanation: Summarize customers, cost, retained revenue, profit, ROI, and negative-profit flags.
    count = int(len(selected))
    total_eligible = int(len(eligible))
    total_eligible_rev_risk = float(eligible["expected_revenue_at_risk"].sum()) if total_eligible else 0.0
    positive_ev_available = int(eligible["positive_expected_profit"].sum()) if total_eligible else 0

    total_rev = float(selected["horizon_revenue"].sum()) if count else 0.0
    rev_at_risk = float(selected["expected_revenue_at_risk"].sum()) if count else 0.0
    margin_at_risk = float(selected["expected_margin_at_risk"].sum()) if count else 0.0
    retained_rev = float(selected["expected_retained_revenue"].sum()) if count else 0.0
    retained_margin = float(selected["expected_retained_margin"].sum()) if count else 0.0
    total_cost = float(selected["intervention_cost"].sum()) if count else 0.0
    expected_profit = float(retained_margin - total_cost)
    roi = float(expected_profit / total_cost) if total_cost > 0 else None
    expected_churners = float(selected["churn_probability"].sum()) if count else 0.0
    avg_prob = float(selected["churn_probability"].mean()) if count else 0.0
    avg_monthly = float(selected["monthly_charges"].mean()) if count else 0.0
    negative_selected = int((selected["expected_incremental_profit"] <= 0).sum()) if count else 0

    avg_unit_cost = (total_cost / count) if count > 0 else float(cfg.offer_cost)
    avg_margin_per_churner = (margin_at_risk / expected_churners) if expected_churners > 0 else 0.0
    be_rate = break_even_retention_rate(expected_churners, count, avg_unit_cost, avg_margin_per_churner)
    be_clean = None if (be_rate is None or np.isnan(be_rate) or np.isinf(be_rate)) else float(be_rate)

    share_risk_captured = (rev_at_risk / total_eligible_rev_risk) if total_eligible_rev_risk > 0 else 0.0
    min_cost = float(eligible["intervention_cost"].min()) if total_eligible else float(cfg.offer_cost)
    unspent_budget = float(cfg.budget - total_cost)
    neg_prevented = bool(
        strategy == "highest_incremental_profit"
        and cfg.budget > 0
        and unspent_budget >= max(min_cost, 1e-6)
        and count < int(np.floor(total_eligible * cfg.max_capacity_fraction))
    )

    return {
        "strategy": strategy,
        "strategy_label": STRATEGY_LABELS[strategy],
        "eligible_customers": total_eligible,
        "positive_profit_customers_available": positive_ev_available,
        "customers_selected": count,
        "negative_profit_customers_selected": negative_selected,
        "negative_profit_prevented": neg_prevented,
        "budget_available": float(cfg.budget),
        "budget_utilized": total_cost,
        "budget_utilization_pct": float(total_cost / cfg.budget) if cfg.budget > 0 else 0.0,
        "avg_churn_probability": avg_prob,
        "avg_monthly_charges": avg_monthly,
        "expected_churners_targeted": expected_churners,
        "targeted_customer_horizon_revenue": total_rev,
        "expected_revenue_at_risk_targeted": rev_at_risk,
        "share_of_total_revenue_at_risk_captured": float(share_risk_captured),
        "expected_retained_revenue": retained_rev,
        "expected_retained_margin": retained_margin,
        "intervention_cost": total_cost,
        "expected_incremental_profit": expected_profit,
        "expected_roi": roi,
        "break_even_effectiveness": be_clean,
        "horizon_months": int(cfg.horizon_months),
        "advanced_segment_mode": cfg.has_segment_overrides,
    }


def compare_targeting_strategies(
    frame: pd.DataFrame,
    assumptions: FinancialAssumptions | None = None,
) -> pd.DataFrame:
    # Title: Compare all three retention targeting strategies side by side
    # Explanation: Evaluate probability, revenue-at-risk, and incremental-profit rankings under identical assumptions.
    cfg = assumptions or FinancialAssumptions()
    rows = []
    for strategy in STRATEGIES:
        _, summary = select_customers_for_strategy(frame, strategy, cfg)
        rows.append(summary)
    return pd.DataFrame(rows)


def explain_strategy_equivalence(
    comparison_df: pd.DataFrame,
    assumptions: FinancialAssumptions | None = None,
) -> dict[str, Any]:
    # Title: Explain when revenue-based and profit-based strategies coincide or diverge
    # Explanation: Document affine ranking equivalence under uniform parameters and divergence conditions.
    cfg = assumptions or FinancialAssumptions()
    by_strat = comparison_df.set_index("strategy")
    prof = by_strat.loc["highest_incremental_profit"]
    rev = by_strat.loc["highest_revenue_at_risk"]
    coincide = bool(
        int(prof["customers_selected"]) == int(rev["customers_selected"])
        and np.isclose(float(prof["expected_incremental_profit"]), float(rev["expected_incremental_profit"]), atol=1e-2)
    )
    if cfg.has_segment_overrides:
        status_note = (
            "Advanced segment-level economics are active: varying margins, offer costs, or assumed effectiveness "
            "across tiers break the affine link between revenue at risk and incremental profit per dollar spent."
        )
    elif coincide:
        status_note = (
            f"Under uniform parameters ({cfg.contribution_margin_rate:.0%} margin, "
            f"{cfg.intervention_effectiveness:.0%} effectiveness, ${cfg.offer_cost:.2f} offer cost), "
            f"expected profit is a positive linear rescaling of revenue at risk minus ${cfg.offer_cost:.2f}, "
            f"so both rankings pick the exact same {int(prof['customers_selected']):,} positive-EV customers. "
            f"They diverge once budget exceeds the {int(prof['positive_profit_customers_available']):,} positive-EV accounts "
            f"(${int(prof['positive_profit_customers_available']) * cfg.offer_cost:,.0f} spend)."
        )
    else:
        status_note = (
            f"Budget (${cfg.budget:,.0f}) exceeds the {int(prof['positive_profit_customers_available']):,} positive-EV accounts: "
            f"profit-based targeting stops at {int(prof['customers_selected']):,} customers to prevent losses, whereas "
            f"revenue-based targeting funds {int(rev['negative_profit_customers_selected']):,} negative-profit offers."
        )
    return {
        "strategies_coincide": coincide,
        "uniform_assumptions": not cfg.has_segment_overrides,
        "formula_explanation": UNIFORM_EQUIVALENCE_NOTE,
        "active_scenario_explanation": status_note,
    }


def evaluate_most_expensive_baseline(
    frame: pd.DataFrame,
    target_count: int = 500,
    assumptions: FinancialAssumptions | None = None,
) -> dict[str, Any]:
    # Title: Compare ML targeting against contacting the N most expensive customers
    # Explanation: Quantify the incremental value of churn predictions over a billing-only heuristic.
    cfg = assumptions or FinancialAssumptions()
    n = len(frame)
    k = max(0, min(int(target_count), n))
    if k == 0:
        return {"customers_compared": 0}

    seg_col = frame["subscription_tier"] if "subscription_tier" in frame.columns else None
    econ = customer_financial_columns(frame["churn_probability"], frame["monthly_charges"], cfg, segments=seg_col)
    econ.index = frame.index
    base = frame.drop(columns=[c for c in econ.columns if c in frame.columns])
    combined = pd.concat([base, econ], axis=1)

    expensive = combined.sort_values("monthly_charges", ascending=False, kind="mergesort").head(k)
    ml_ranked = combined.sort_values("expected_incremental_profit", ascending=False, kind="mergesort").head(k)
    ml_positive_gated = ml_ranked.loc[ml_ranked["expected_incremental_profit"] > 0.0]

    exp_cost = float(expensive["intervention_cost"].sum())
    exp_ret_rev = float(expensive["expected_retained_revenue"].sum())
    exp_ret_margin = float(expensive["expected_retained_margin"].sum())
    exp_profit = float(exp_ret_margin - exp_cost)

    ml_cost = float(ml_positive_gated["intervention_cost"].sum())
    ml_ret_rev = float(ml_positive_gated["expected_retained_revenue"].sum())
    ml_ret_margin = float(ml_positive_gated["expected_retained_margin"].sum())
    ml_profit = float(ml_ret_margin - ml_cost)

    ml_same_k_ret_rev = float(ml_ranked["expected_retained_revenue"].sum())
    ml_same_k_ret_margin = float(ml_ranked["expected_retained_margin"].sum())

    return {
        "customers_compared": k,
        "most_expensive_no_ml": {
            "customers_selected": k,
            "avg_monthly_charges": round(float(expensive["monthly_charges"].mean()), 2),
            "avg_churn_probability": round(float(expensive["churn_probability"].mean()), 6),
            "expected_churners": round(float(expensive["churn_probability"].sum()), 2),
            "expected_revenue_at_risk": round(float(expensive["expected_revenue_at_risk"].sum()), 2),
            "expected_retained_revenue": round(exp_ret_rev, 2),
            "expected_retained_margin_zero_cost_email": round(exp_ret_margin, 2),
            "paid_offer_cost": round(exp_cost, 2),
            "paid_offer_expected_profit": round(exp_profit, 2),
            "negative_profit_customers": int((expensive["expected_incremental_profit"] <= 0).sum()),
        },
        "ml_profit_gated": {
            "customers_selected": int(len(ml_positive_gated)),
            "avg_monthly_charges": round(float(ml_positive_gated["monthly_charges"].mean()), 2) if len(ml_positive_gated) else 0.0,
            "avg_churn_probability": round(float(ml_positive_gated["churn_probability"].mean()), 6) if len(ml_positive_gated) else 0.0,
            "expected_churners": round(float(ml_positive_gated["churn_probability"].sum()), 2),
            "expected_revenue_at_risk": round(float(ml_positive_gated["expected_revenue_at_risk"].sum()), 2),
            "expected_retained_revenue": round(ml_ret_rev, 2),
            "expected_retained_margin_zero_cost_email": round(round(ml_same_k_ret_margin, 2), 2),
            "ml_same_k_retained_revenue": round(ml_same_k_ret_rev, 2),
            "paid_offer_cost": round(ml_cost, 2),
            "paid_offer_expected_profit": round(ml_profit, 2),
            "negative_profit_customers": 0,
        },
        "ml_lift_over_expensive_heuristic": {
            "retained_revenue_gain_same_k": round(ml_same_k_ret_rev - exp_ret_rev, 2),
            "retained_revenue_multiple_same_k": round(ml_same_k_ret_rev / exp_ret_rev, 2) if exp_ret_rev > 0 else None,
            "zero_cost_email_margin_gain": round(ml_same_k_ret_margin - exp_ret_margin, 2),
            "paid_offer_profit_gain": round(ml_profit - exp_profit, 2),
        },
    }


def budget_frontier(
    frame: pd.DataFrame,
    assumptions: FinancialAssumptions | None = None,
    budgets: list[float] | None = None,
) -> pd.DataFrame:
    # Title: Trace expected profit and retained revenue across budget levels
    # Explanation: Reveal diminishing returns and the exact budget where positive-EV opportunities saturate.
    cfg = assumptions or FinancialAssumptions()
    grid = budgets or [0.0, 2_000.0, 5_000.0, 10_000.0, 15_000.0, 20_000.0, 30_000.0, 50_000.0]
    rows = []
    for b in grid:
        step_cfg = cfg.model_copy(update={"budget": float(b)})
        for strategy in STRATEGIES:
            _, summary = select_customers_for_strategy(frame, strategy, step_cfg)
            rows.append(
                {
                    "budget": float(b),
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    "customers_selected": summary["customers_selected"],
                    "intervention_cost": summary["intervention_cost"],
                    "expected_retained_revenue": summary["expected_retained_revenue"],
                    "expected_incremental_profit": summary["expected_incremental_profit"],
                    "expected_roi": summary["expected_roi"],
                }
            )
    return pd.DataFrame(rows)


def effectiveness_sensitivity_grid(
    frame: pd.DataFrame,
    assumptions: FinancialAssumptions | None = None,
    strategy: StrategyName = "highest_incremental_profit",
    effectiveness_rates: list[float] | None = None,
    offer_costs: list[float] | None = None,
) -> pd.DataFrame:
    # Title: Stress-test retention profit across effectiveness and offer-cost grids
    # Explanation: Quantify downside exposure when intervention effectiveness is lower than assumed.
    cfg = assumptions or FinancialAssumptions()
    eff_grid = effectiveness_rates or [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    cost_grid = offer_costs or [10.0, 20.0, 30.0, 50.0]
    rows = []
    for cost in cost_grid:
        for rate in eff_grid:
            step_cfg = cfg.model_copy(
                update={"offer_cost": float(cost), "intervention_effectiveness": float(rate), "segment_overrides": None}
            )
            _, summary = select_customers_for_strategy(frame, strategy, step_cfg)
            rows.append(
                {
                    "offer_cost": float(cost),
                    "intervention_effectiveness": float(rate),
                    "customers_selected": summary["customers_selected"],
                    "intervention_cost": summary["intervention_cost"],
                    "expected_retained_revenue": summary["expected_retained_revenue"],
                    "expected_incremental_profit": summary["expected_incremental_profit"],
                    "expected_roi": summary["expected_roi"],
                }
            )
    return pd.DataFrame(rows)


def revenue_exposure_by_segment(
    frame: pd.DataFrame,
    group_by: str = "subscription_tier",
    horizon_months: int = DEFAULT_HORIZON_MONTHS,
) -> pd.DataFrame:
    # Title: Break down customer revenue and expected revenue at risk by segment
    # Explanation: Show where ARR and predicted churn exposure concentrate across segments.
    if group_by not in frame.columns:
        raise ValueError(f"Unsupported grouping column: {group_by}")
    if len(frame) == 0:
        return pd.DataFrame(
            columns=[
                "segment",
                "customers",
                "customer_share",
                "avg_churn_probability",
                "monthly_recurring_revenue",
                "horizon_revenue",
                "expected_revenue_at_risk",
                "share_of_revenue_at_risk",
            ]
        )

    work = frame.copy()
    work["_horizon_rev"] = work["monthly_charges"] * float(horizon_months)
    work["_rev_risk"] = work["churn_probability"] * work["_horizon_rev"]
    total_customers = len(work)
    total_risk = float(work["_rev_risk"].sum())

    rows = []
    for key, group in work.groupby(group_by, dropna=False):
        rev_risk = float(group["_rev_risk"].sum())
        rows.append(
            {
                "segment": str(key),
                "customers": int(len(group)),
                "customer_share": float(len(group) / total_customers),
                "observed_churn_rate": float(group["churn"].mean()) if "churn" in group.columns else None,
                "avg_churn_probability": float(group["churn_probability"].mean()),
                "monthly_recurring_revenue": float(group["monthly_charges"].sum()),
                "horizon_revenue": float(group["_horizon_rev"].sum()),
                "expected_revenue_at_risk": rev_risk,
                "share_of_revenue_at_risk": float(rev_risk / total_risk) if total_risk > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("expected_revenue_at_risk", ascending=False).reset_index(drop=True)
