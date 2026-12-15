"""Campaign decisions that do not look at evaluation labels.

A constant margin makes probability order and value order the same.
Customer-specific margins are what can change who is contacted.
The retention rate, contribution rate, and offer cost are assumptions.
"""

from __future__ import annotations

import numpy as np

from src.offer_policy import feasible_customer_limit


def annual_contribution(monthly_charges, contribution_rate):
    """Unmeasured share of one year of the current bill."""
    return np.asarray(monthly_charges, dtype=float) * 12.0 * float(contribution_rate)


def incremental_value(probabilities, monthly_charges, retention_rate, contribution_rate, offer_cost):
    """Expected incremental profit of offering to each customer."""
    margin = annual_contribution(monthly_charges, contribution_rate)
    return np.asarray(probabilities, dtype=float) * float(retention_rate) * margin - float(offer_cost)


def choose_value_campaign(values, offer_cost, budget, capacity_fraction):
    """Contact the positive-value customers the budget and the capacity allow."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(-values, kind="mergesort")
    ranked = values[order]
    limit = feasible_customer_limit(len(ranked), budget, offer_cost, capacity_fraction)
    if limit == 0 or len(ranked) == 0 or ranked[0] <= 0:
        return {"customers": 0, "profit": 0.0, "order": order, "score_cutoff": np.nan}
    prefix = np.cumsum(ranked[:limit])
    positive = np.flatnonzero(prefix > 0)
    if len(positive) == 0:
        return {"customers": 0, "profit": 0.0, "order": order, "score_cutoff": np.nan}
    best_index = int(positive[np.argmax(prefix[positive])])
    k = best_index + 1
    return {
        "customers": k,
        "profit": float(prefix[best_index]),
        "order": order,
        "score_cutoff": float(ranked[k - 1]),
    }


def profit_along_order(values, order, offer_cost, budget, capacity_fraction):
    """Walk a fixed ranking and keep the prefix with the best expected profit."""
    ordered = np.asarray(values, dtype=float)[np.asarray(order)]
    limit = feasible_customer_limit(len(ordered), budget, offer_cost, capacity_fraction)
    if limit == 0 or len(ordered) == 0:
        return {"customers": 0, "profit": 0.0}
    prefix = np.cumsum(ordered[:limit])
    best_index = int(np.argmax(prefix))
    if prefix[best_index] <= 0:
        return {"customers": 0, "profit": 0.0}
    return {"customers": best_index + 1, "profit": float(prefix[best_index])}


def probability_order(probabilities):
    """Highest churn probability first. Ties keep the original order."""
    return np.argsort(-np.asarray(probabilities, dtype=float), kind="mergesort")


def apply_frozen_policy(probabilities, monthly_charges, policy):
    """Apply a policy that was chosen without these customers' labels.

    A score cutoff can admit more people than the budget allows.
    The budget and the capacity cap are applied again on this cohort.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    values = incremental_value(
        probabilities,
        monthly_charges,
        policy["incremental_retention_rate"],
        policy["contribution_rate"],
        policy["offer_cost"],
    )
    if policy["rank_by"] == "probability":
        eligible = probabilities >= policy["cutoff"]
        priority = probabilities
    else:
        eligible = values >= policy["cutoff"]
        priority = values
    priority = np.where(eligible, priority, -np.inf)
    order = np.argsort(-priority, kind="mergesort")
    limit = feasible_customer_limit(
        len(probabilities),
        policy["max_budget"],
        policy["offer_cost"],
        policy["max_capacity_fraction"],
    )
    selected = np.zeros(len(probabilities), dtype=bool)
    taken = 0
    for index in order:
        if taken >= limit or not np.isfinite(priority[index]):
            break
        selected[index] = True
        taken += 1
    selected_profit = float(values[selected].sum()) if taken else 0.0
    return selected, selected_profit
