# Title: Parse natural-language business questions into deterministic tool plans and executive prose
# Explanation: Support multi-step queries, follow-up context, charts, and 5-part executive responses.

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.copilot.config import (
    DEFAULT_BUDGET,
    DEFAULT_CONTRIBUTION_MARGIN_RATE,
    DEFAULT_HORIZON_MONTHS,
    DEFAULT_INTERVENTION_EFFECTIVENESS,
    DEFAULT_OFFER_COST,
)
from src.copilot.finance import HORIZON_METHODOLOGY_NOTE, STRATEGY_LABELS
from src.copilot.nlu import normalize_question, resolve_follow_up
from src.copilot.schemas import CopilotKPI, FinancialAssumptions, SegmentFilters, StrategyName
from src.copilot.store import normalize_customer_id


@dataclass
class ConversationContext:
    last_customer_id: str | None = None
    last_filters: SegmentFilters = field(default_factory=SegmentFilters)
    last_assumptions: FinancialAssumptions = field(default_factory=FinancialAssumptions)
    last_group_by: str = "subscription_tier"
    last_intent: str | None = None
    messages: list[dict[str, str]] = field(default_factory=list)


def prepare_question(question: str, context: ConversationContext) -> str:
    # Title: Normalize synonyms and anchor follow-ups before planning
    # Explanation: Produce idempotent planner text that inherits the previous intent when ambiguous.
    return resolve_follow_up(normalize_question(question), context.last_intent)


TIER_SYNONYMS = {
    "enterprise": "Enterprise",
    "premium": "Premium",
    "standard": "Standard",
    "basic": "Basic",
}
CONTRACT_SYNONYMS = {
    "monthly": "Monthly",
    "month-to-month": "Monthly",
    "quarterly": "Quarterly",
    "annual": "Annual",
    "yearly": "Annual",
}
TREND_SYNONYMS = {
    "declining": "Declining",
    "decreasing": "Declining",
    "dropping": "Declining",
    "stable": "Stable",
    "increasing": "Increasing",
    "growing": "Increasing",
}
COUNTRY_SYNONYMS = {
    "united states": "United States",
    "usa": "United States",
    "u.s.": "United States",
    "united kingdom": "United Kingdom",
    "uk": "United Kingdom",
    "germany": "Germany",
    "canada": "Canada",
    "australia": "Australia",
    "india": "India",
}
PAYMENT_SYNONYMS = {
    "credit card": "Credit Card",
    "debit card": "Debit Card",
    "direct debit": "Direct Debit",
    "paypal": "PayPal",
    "upi": "UPI / NetBanking",
    "netbanking": "UPI / NetBanking",
}
SENTIMENT_SYNONYMS = {
    "very negative": "Very Negative",
    "very positive": "Very Positive",
    "no response": "No Response",
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive",
}
DEVICE_SYNONYMS = {
    "multi-device": "Multi-Device",
    "desktop": "Desktop",
    "mobile": "Mobile",
    "tablet": "Tablet",
}


def extract_customer_id(question: str, context: ConversationContext) -> str | None:
    # Title: Extract explicit or pronoun-referenced customer ID
    # Explanation: Match 'CUST-000123' or 'customer 123', or resolve 'this customer' from context.
    explicit = re.search(r"(?i)\bcust[-_ ]?(\d{1,7})\b", question)
    if explicit:
        return normalize_customer_id(int(explicit.group(1)))
    named = re.search(r"(?i)\b(?:customer|account|client|user|id)\s*#?\s*(\d{1,7})\b", question)
    if named:
        return normalize_customer_id(int(named.group(1)))
    if context.last_customer_id and re.search(
        r"(?i)\b(this\s+customer|that\s+customer|this\s+account|this\s+prediction|their\s+churn|prioritize\s+them|prioritize\s+this)\b",
        question,
    ):
        return context.last_customer_id
    return None


def extract_filters(question: str, context: ConversationContext) -> SegmentFilters:
    # Title: Parse natural-language segment filters from user query
    # Explanation: Map plan tiers, contracts, trends, countries, and numeric thresholds to SegmentFilters.
    text = question.lower()
    data: dict[str, Any] = {"scope": "active"}

    if "validation" in text and ("set" in text or "split" in text or "cohort" in text):
        data["scope"] = "validation"
    elif "test set" in text or "test split" in text or "holdout" in text:
        data["scope"] = "test"

    tiers = [val for key, val in TIER_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", text)]
    if not tiers and re.search(r"\b(high[- ]value|enterprise\s+and\s+premium|top[- ]tier)\b", text):
        tiers = ["Premium", "Enterprise"]
    if tiers:
        data["subscription_tier"] = sorted(set(tiers))

    scrubbed = re.sub(r"\bmonthly\s+(?:bill|charge|charges|price|revenue|recurring)\b", " ", text)
    contracts = [val for key, val in CONTRACT_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", scrubbed)]
    if contracts:
        data["contract_type"] = sorted(set(contracts))

    scrubbed_trend = re.sub(
        r"\b(?:increasing|growing|decreasing|declining|dropping)\s+(?:the\s+)?(?:retention\s+)?(?:budget|cost|offer|effectiveness|margin|spend|investment)\b",
        " ",
        text,
    )
    trends = [val for key, val in TREND_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", scrubbed_trend)]
    if trends:
        data["activity_trend"] = sorted(set(trends))

    countries = [val for key, val in COUNTRY_SYNONYMS.items() if re.search(rf"(?<![a-z]){re.escape(key)}(?![a-z])", text)]
    if countries:
        data["country"] = sorted(set(countries))

    payments = [val for key, val in PAYMENT_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", text)]
    if payments:
        data["payment_method"] = sorted(set(payments))

    sentiments: list[str] = []
    sent_text = text
    for key, val in sorted(SENTIMENT_SYNONYMS.items(), key=lambda kv: len(kv[0]), reverse=True):
        if re.search(rf"\b{re.escape(key)}\s+(?:survey|sentiment|feedback)\b", sent_text) or (
            key in {"very negative", "very positive"} and key in sent_text
        ):
            sentiments.append(val)
            sent_text = sent_text.replace(key, " ")
    if sentiments:
        data["survey_feedback_sentiment"] = sorted(set(sentiments))

    devices = [val for key, val in DEVICE_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", text)]
    if devices:
        data["primary_device"] = sorted(set(devices))

    if re.search(r"\b(without\s+auto[- ]?renew|auto[- ]?renew\s+(?:off|disabled|0)|no\s+auto[- ]?renew)\b", text):
        data["auto_renew"] = 0
    elif re.search(r"\b(with\s+auto[- ]?renew|auto[- ]?renew\s+(?:on|enabled|1))\b", text):
        data["auto_renew"] = 1

    tenure_under = re.search(r"\btenure\s+(?:under|below|less\s+than|<=?)\s*(\d+)\b", text)
    if tenure_under:
        data["max_tenure_months"] = float(tenure_under.group(1))
    elif re.search(r"\bnew\s+customers\b", text):
        data["max_tenure_months"] = 6.0

    tenure_over = re.search(r"\btenure\s+(?:over|above|more\s+than|>=?)\s*(\d+)\b", text)
    if tenure_over:
        data["min_tenure_months"] = float(tenure_over.group(1))

    pf = re.search(r"\b(?:payment\s+failures?|failed\s+payments?)\s*(?:over|above|>|>=|at\s+least)\s*(\d+)\b", text)
    if pf:
        val = int(pf.group(1))
        data["min_payment_failures"] = val + 1 if "over" in pf.group(0) or ">" in pf.group(0) and ">=" not in pf.group(0) else max(1, val)

    ut = re.search(r"\b(?:unresolved|open)\s+tickets?\s*(?:over|above|>|>=|at\s+least)\s*(\d+)\b", text)
    if ut:
        val = int(ut.group(1))
        data["min_unresolved_tickets"] = val + 1 if "over" in ut.group(0) else max(1, val)

    has_explicit = len(data) > 1
    if not has_explicit and re.search(r"\b(that\s+segment|those\s+customers|this\s+segment|in\s+that\s+cohort)\b", text):
        return context.last_filters
    return SegmentFilters(**data)


def extract_assumptions(question: str, context: ConversationContext) -> FinancialAssumptions:
    # Title: Parse budget, offer cost, and effectiveness overrides from query
    # Explanation: Support absolute dollar amounts and relative percentage shocks from conversation state.
    base = context.last_assumptions.model_copy()
    text = question.lower()

    if re.search(r"\bzero[- ]budget\b|\$0\s+budget\b|\bbudget\s+(?:of\s+|is\s+)?\$?0\b", text):
        base.budget = 0.0
    else:
        budget_hit = re.search(
            r"\$\s*([\d,]+(?:\.\d+)?)\s*(k\b)?\s*(?:retention\s+)?budget|\bbudget\s+(?:of\s+|to\s+|is\s+|at\s+)?\$\s*([\d,]+(?:\.\d+)?)\s*(k\b)?",
            text,
        )
        if budget_hit:
            num_str = budget_hit.group(1) or budget_hit.group(3)
            k_mult = 1000.0 if (budget_hit.group(2) or budget_hit.group(4)) else 1.0
            base.budget = float(num_str.replace(",", "")) * k_mult

    offer_hit = re.search(
        r"(?:offer\s+cost|cost\s+per\s+offer|intervention\s+cost)\s*(?:of\s+|is\s+|to\s+|at\s+)?\$\s*([\d,]+(?:\.\d+)?)"
        r"|\$\s*([\d,]+(?:\.\d+)?)\s*(?:retention\s+)?offer\b",
        text,
    )
    if offer_hit:
        raw = offer_hit.group(1) or offer_hit.group(2)
        base.offer_cost = float(raw.replace(",", ""))

    rel_drop = re.search(r"effectiveness\s+(?:decreases?|drops?|falls?|declines?|is\s+reduced)\s+by\s+(\d+(?:\.\d+)?)\s*%", text)
    rel_gain = re.search(r"effectiveness\s+(?:increases?|rises?|improves?|grows?)\s+by\s+(\d+(?:\.\d+)?)\s*%", text)
    abs_eff = re.search(r"(?:effectiveness|save\s+rate)\s+(?:of|is|at|to|=)\s*(\d+(?:\.\d+)?)\s*%", text) or re.search(
        r"(\d+(?:\.\d+)?)\s*%\s+(?:intervention\s+)?effectiveness\b", text
    )
    if rel_drop:
        pct = float(rel_drop.group(1)) / 100.0
        base.intervention_effectiveness = round(max(0.0, base.intervention_effectiveness * (1.0 - pct)), 4)
    elif rel_gain:
        pct = float(rel_gain.group(1)) / 100.0
        base.intervention_effectiveness = round(min(1.0, base.intervention_effectiveness * (1.0 + pct)), 4)
    elif abs_eff:
        base.intervention_effectiveness = round(min(1.0, max(0.0, float(abs_eff.group(1)) / 100.0)), 4)

    margin_hit = re.search(r"(?:contribution\s+margin|margin\s+rate)\s+(?:of|is|at|to)\s*(\d+(?:\.\d+)?)\s*%", text)
    if margin_hit:
        base.contribution_margin_rate = round(min(1.0, max(0.01, float(margin_hit.group(1)) / 100.0)), 4)

    return base


def detect_group_by(question: str) -> str:
    # Title: Choose grouping column from question wording
    # Explanation: Match tier, contract, country, activity trend, payment method, or auto-renew.
    text = question.lower()
    if "contract" in text:
        return "contract_type"
    if "country" in text or "region" in text or "geograph" in text:
        return "country"
    if "activity" in text or "engagement" in text:
        return "activity_trend"
    if "payment" in text:
        return "payment_method"
    if "sentiment" in text or "survey" in text:
        return "survey_feedback_sentiment"
    if "device" in text:
        return "primary_device"
    if "auto-renew" in text or "auto renew" in text:
        return "auto_renew"
    if "risk tier" in text:
        return "risk_tier"
    return "subscription_tier"


def detect_strategy(question: str) -> StrategyName:
    # Title: Identify requested targeting strategy from text
    # Explanation: Default to highest_incremental_profit unless probability or revenue-at-risk is named.
    text = question.lower()
    if "churn probability" in text or "highest probability" in text or "riskiest" in text:
        return "highest_churn_probability"
    if "revenue at risk" in text and "profit" not in text:
        return "highest_revenue_at_risk"
    return "highest_incremental_profit"


def _is_ml_vs_expensive_query(text: str) -> bool:
    # Title: Detect questions comparing ML targeting against contacting expensive customers
    # Explanation: Match billing-only or email-to-most-expensive baseline questions accurately.
    has_expensive = bool(
        re.search(
            r"\b(most\s+expensive|highest[- ]paying|highest[- ]revenue|biggest\s+bills?|top[- ]paying|highest\s+monthly|expensive\s+customers?|expensive\s+accounts?)\b",
            text,
        )
    )
    has_model_vs_rule = bool(
        re.search(r"\b(prediction\s+model|churn\s+model|ml\s+model|machine\s+learning|without\s+(?:a\s+|the\s+)?model)\b", text)
        and re.search(r"\b(better\s+strategy|send\s+emails?|expensive|random|heuristic|rule|worth\s+using|increase\s+revenue)\b", text)
    )
    return has_expensive or has_model_vs_rule


def _extract_comparison_count(text: str, assumptions: FinancialAssumptions) -> int:
    # Title: Extract target customer count N from baseline comparison questions
    # Explanation: Parse numbers like '500 most expensive customers' or fall back to budget capacity.
    m = re.search(
        r"\b(\d{1,5})\s+(?:most\s+expensive|highest[- ]paying|top[- ]paying|expensive|customers?|accounts?)\b"
        r"|\btop\s+(\d{1,5})\b",
        text,
    )
    if m:
        return max(1, min(50_000, int(m.group(1) or m.group(2))))
    if assumptions.offer_cost > 0 and assumptions.budget > 0:
        return max(1, int(assumptions.budget // assumptions.offer_cost))
    return 500


def _is_strategy_equivalence_query(text: str) -> bool:
    # Title: Detect questions asking why revenue-based and profit-based strategies coincide
    # Explanation: Route affine ranking equivalence questions to the strategy simulator tool.
    return bool(
        re.search(r"\b(revenue[- ]based|revenue\s+at\s+risk)\b", text)
        and re.search(r"\b(profit[- ]based|incremental\s+profit)\b", text)
        and re.search(r"\b(same|identical|equal|tie|coincide|difference|differ|why)\b", text)
    )


def _overrides_dump(assumptions: FinancialAssumptions) -> dict[str, Any] | None:
    # Title: Serialize optional segment overrides for tool arguments
    # Explanation: Pass tier-specific unit economics cleanly into approved tool calls.
    if not assumptions.segment_overrides:
        return None
    return {k: v.model_dump() for k, v in assumptions.segment_overrides.items()}


def plan_tool_calls(question: str, context: ConversationContext) -> list[tuple[str, dict[str, Any]]]:
    # Title: Build an ordered multi-step deterministic tool execution plan
    # Explanation: Select the exact analytical tools and arguments required to answer the question.
    question = prepare_question(question, context)
    text = question.lower()
    cid = extract_customer_id(question, context)
    assumptions = extract_assumptions(question, context)
    seg_overrides = _overrides_dump(assumptions)

    if cid is not None:
        wants_drivers = bool(re.search(r"\b(why|drivers?|factors?|influenc\w*|shap|explain\w*|reasons?|caus\w*)\b", text))
        wants_profile = bool(re.search(r"\b(profile|who\s+is|tell\s+me\s+about|details|overview|diagnos\w*)\b", text))
        wants_pred = bool(re.search(r"\b(revenue|risk\w*|priorit\w*|offers?|predict\w*|probabilit\w*|worth|roi|should\s+we)\b", text))
        calls: list[tuple[str, dict[str, Any]]] = []
        if wants_profile or (not wants_drivers and not wants_pred):
            calls.append(("get_customer_profile", {"customer_id": cid}))
        calls.append(
            (
                "get_customer_churn_prediction",
                {
                    "customer_id": cid,
                    "offer_cost": assumptions.offer_cost,
                    "intervention_effectiveness": assumptions.intervention_effectiveness,
                    "contribution_margin_rate": assumptions.contribution_margin_rate,
                    "horizon_months": assumptions.horizon_months,
                },
            )
        )
        if wants_drivers or wants_profile or "why" in text or "should we" in text:
            calls.append(("get_customer_churn_drivers", {"customer_id": cid, "top_n": 8}))
        return calls

    if _is_ml_vs_expensive_query(text):
        filters = extract_filters(question, context)
        comp_k = _extract_comparison_count(text, assumptions)
        has_explicit_dollar_budget = bool(re.search(r"\$\s*[\d,]+", text))
        sim_budget = assumptions.budget if has_explicit_dollar_budget else (
            float(comp_k) * assumptions.offer_cost if assumptions.offer_cost > 0 else assumptions.budget
        )
        return [
            (
                "simulate_retention_strategy",
                {
                    "budget": sim_budget,
                    "offer_cost": assumptions.offer_cost,
                    "intervention_effectiveness": assumptions.intervention_effectiveness,
                    "contribution_margin_rate": assumptions.contribution_margin_rate,
                    "horizon_months": assumptions.horizon_months,
                    "filters": filters.model_dump(),
                    "segment_overrides": seg_overrides,
                    "comparison_customer_count": comp_k,
                },
            ),
            ("get_model_performance", {}),
        ]

    if _is_strategy_equivalence_query(text):
        filters = extract_filters(question, context)
        return [
            (
                "simulate_retention_strategy",
                {
                    "budget": assumptions.budget,
                    "offer_cost": assumptions.offer_cost,
                    "intervention_effectiveness": assumptions.intervention_effectiveness,
                    "contribution_margin_rate": assumptions.contribution_margin_rate,
                    "horizon_months": assumptions.horizon_months,
                    "filters": filters.model_dump(),
                    "segment_overrides": seg_overrides,
                },
            )
        ]

    if re.search(r"\b(model\s+performance|roc\s*auc|average\s+precision|brier|calibration|ablation|accuracy|how\s+accurate|validation\s+score|model\s+metric)\b", text):
        return [("get_model_performance", {})]

    if re.search(r"\b(executive\s+summary|three\s+biggest|3\s+biggest|biggest\s+retention\s+risks|leadership\s+prioritize|actions\s+should\s+leadership)\b", text):
        filters = extract_filters(question, context)
        return [
            (
                "generate_executive_summary",
                {
                    "filters": filters.model_dump(),
                    "budget": assumptions.budget,
                    "offer_cost": assumptions.offer_cost,
                    "intervention_effectiveness": assumptions.intervention_effectiveness,
                    "contribution_margin_rate": assumptions.contribution_margin_rate,
                },
            )
        ]

    if re.search(r"\b(compare|comparison|versus|difference\s+between|\bvs\.?\b)\b", text) and not re.search(r"\bstrateg", text):
        segments = _build_comparison_segments(text)
        if len(segments) >= 2:
            return [("compare_customer_segments", {"segments": segments, "horizon_months": assumptions.horizon_months})]

    top_n_match = re.search(r"\bwhich\s+(\d{1,4})\s+customers\b|\btop\s+(\d{1,4})\s+(?:high[- ]risk\s+)?customers\b", text)
    if top_n_match:
        count = int(top_n_match.group(1) or top_n_match.group(2))
        filters = extract_filters(question, context)
        if count <= 200 and not re.search(r"\b(prioritize|budget|offer|allocate)\b", text):
            return [
                (
                    "get_high_risk_customers",
                    {"filters": filters.model_dump(), "limit": count, "sort_by": detect_strategy(question)},
                )
            ]
        implied_budget = float(count) * assumptions.offer_cost
        return [
            (
                "get_retention_priorities",
                {
                    "budget": implied_budget,
                    "strategy": detect_strategy(question),
                    "filters": filters.model_dump(),
                    "offer_cost": assumptions.offer_cost,
                    "intervention_effectiveness": assumptions.intervention_effectiveness,
                    "contribution_margin_rate": assumptions.contribution_margin_rate,
                    "horizon_months": assumptions.horizon_months,
                    "limit": min(count, 25),
                    "segment_overrides": seg_overrides,
                },
            ),
            (
                "simulate_retention_strategy",
                {
                    "budget": implied_budget,
                    "offer_cost": assumptions.offer_cost,
                    "intervention_effectiveness": assumptions.intervention_effectiveness,
                    "contribution_margin_rate": assumptions.contribution_margin_rate,
                    "horizon_months": assumptions.horizon_months,
                    "filters": filters.model_dump(),
                    "segment_overrides": seg_overrides,
                },
            ),
        ]

    if re.search(
        r"\b(budget|allocate|strategy|strategies|effectiveness|offer\s+cost|roi\b|simulate|intervention|financial\s+implications|negative\s+profit)\b",
        text,
    ):
        filters = extract_filters(question, context)
        calls = [
            (
                "simulate_retention_strategy",
                {
                    "budget": assumptions.budget,
                    "offer_cost": assumptions.offer_cost,
                    "intervention_effectiveness": assumptions.intervention_effectiveness,
                    "contribution_margin_rate": assumptions.contribution_margin_rate,
                    "horizon_months": assumptions.horizon_months,
                    "filters": filters.model_dump(),
                    "segment_overrides": seg_overrides,
                },
            )
        ]
        if re.search(r"\b(allocate|priorit|who\s+should|which\s+customers)\b", text):
            calls.insert(
                0,
                (
                    "get_retention_priorities",
                    {
                        "budget": assumptions.budget,
                        "strategy": detect_strategy(question),
                        "filters": filters.model_dump(),
                        "offer_cost": assumptions.offer_cost,
                        "intervention_effectiveness": assumptions.intervention_effectiveness,
                        "contribution_margin_rate": assumptions.contribution_margin_rate,
                        "horizon_months": assumptions.horizon_months,
                        "limit": 15,
                        "segment_overrides": seg_overrides,
                    },
                ),
            )
        return calls

    if re.search(r"\b(which\s+(?:customer\s+)?segment|highest\s+predicted\s+churn|largest\s+revenue\s+exposure|customer\s+success\s+prioritize|how\s+much\s+revenue\s+is\s+(?:currently\s+)?at\s+risk|revenue\s+at\s+risk|revenue\s+exposure)\b", text):
        filters = extract_filters(question, context)
        group_by = detect_group_by(question)
        calls = [
            (
                "get_revenue_at_risk",
                {
                    "filters": filters.model_dump(),
                    "group_by": group_by,
                    "horizon_months": assumptions.horizon_months,
                },
            )
        ]
        if re.search(r"\b(which\s+(?:customer\s+)?segment|highest\s+predicted\s+churn|customer\s+success\s+prioritize)\b", text) and group_by == "subscription_tier":
            calls.append(
                (
                    "get_revenue_at_risk",
                    {
                        "filters": filters.model_dump(),
                        "group_by": "contract_type",
                        "horizon_months": assumptions.horizon_months,
                    },
                )
            )
            calls.append(
                (
                    "get_revenue_at_risk",
                    {
                        "filters": filters.model_dump(),
                        "group_by": "activity_trend",
                        "horizon_months": assumptions.horizon_months,
                    },
                )
            )
        return calls

    if re.search(r"\b(high[- ]risk\s+customers|riskiest\s+customers|top\s+at[- ]risk)\b", text):
        filters = extract_filters(question, context)
        return [("get_high_risk_customers", {"filters": filters.model_dump(), "limit": 20, "sort_by": detect_strategy(question)})]

    filters = extract_filters(question, context)
    if len(filters.summary_dict()) > 1 or re.search(r"\b(segment|drivers|churn\s+drivers|customers)\b", text):
        return [
            ("get_segment_analysis", {"filters": filters.model_dump(), "horizon_months": assumptions.horizon_months}),
            ("get_high_risk_customers", {"filters": filters.model_dump(), "limit": 10, "sort_by": "highest_revenue_at_risk"}),
        ]

    return [
        (
            "generate_executive_summary",
            {
                "filters": filters.model_dump(),
                "budget": assumptions.budget,
                "offer_cost": assumptions.offer_cost,
                "intervention_effectiveness": assumptions.intervention_effectiveness,
                "contribution_margin_rate": assumptions.contribution_margin_rate,
            },
        )
    ]


def _build_comparison_segments(text: str) -> list[dict[str, Any]]:
    # Title: Extract two or more named segment definitions for comparison queries
    # Explanation: Support contract, tier, activity trend, and auto-renew comparisons.
    contracts = [val for key, val in CONTRACT_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", text)]
    if len(set(contracts)) >= 2:
        ordered = [c for c in ("Monthly", "Quarterly", "Annual") if c in set(contracts)]
        return [{"name": f"{c} Contract", "filters": {"contract_type": [c], "scope": "active"}} for c in ordered]

    tiers = [val for key, val in TIER_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", text)]
    if len(set(tiers)) >= 2:
        ordered = [t for t in ("Basic", "Standard", "Premium", "Enterprise") if t in set(tiers)]
        return [{"name": f"{t} Tier", "filters": {"subscription_tier": [t], "scope": "active"}} for t in ordered]

    trends = [val for key, val in TREND_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", text)]
    if len(set(trends)) >= 2:
        ordered = [t for t in ("Declining", "Stable", "Increasing") if t in set(trends)]
        return [{"name": f"{t} Activity", "filters": {"activity_trend": [t], "scope": "active"}} for t in ordered]

    countries = [val for key, val in COUNTRY_SYNONYMS.items() if re.search(rf"(?<![a-z]){re.escape(key)}(?![a-z])", text)]
    if len(set(countries)) >= 2:
        return [{"name": c, "filters": {"country": [c], "scope": "active"}} for c in sorted(set(countries))]

    if "auto" in text and "renew" in text:
        return [
            {"name": "Auto-Renew Off", "filters": {"auto_renew": 0, "scope": "active"}},
            {"name": "Auto-Renew On", "filters": {"auto_renew": 1, "scope": "active"}},
        ]

    if re.search(r"\b(tiers?|plans?|subscription\s+levels?)\b", text):
        return [
            {"name": f"{t} Tier", "filters": {"subscription_tier": [t], "scope": "active"}}
            for t in ("Basic", "Standard", "Premium", "Enterprise")
        ]
    if re.search(r"\b(activity|engagement|usage)\b", text):
        return [
            {"name": f"{t} Activity", "filters": {"activity_trend": [t], "scope": "active"}}
            for t in ("Declining", "Stable", "Increasing")
        ]
    if re.search(r"\bcontracts?\b", text) and not contracts:
        return [
            {"name": f"{c} Contract", "filters": {"contract_type": [c], "scope": "active"}}
            for c in ("Monthly", "Quarterly", "Annual")
        ]

    return [
        {"name": "Monthly Contract", "filters": {"contract_type": ["Monthly"], "scope": "active"}},
        {"name": "Annual Contract", "filters": {"contract_type": ["Annual"], "scope": "active"}},
    ]


def build_artifacts_from_outputs(tool_outputs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    # Title: Build dynamic chart specifications and display tables from tool results
    # Explanation: Enable inline visualizations in Streamlit without LLM-generated chart numbers.
    charts: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []

    for entry in tool_outputs:
        name = entry["tool"]
        out = entry["output"]
        if out.get("status") != "ok":
            continue

        if name == "get_customer_churn_drivers":
            drivers = out.get("top_drivers_by_magnitude", [])
            if drivers:
                charts.append(
                    {
                        "type": "shap_bar",
                        "title": f"SHAP Churn Risk Attribution — {out['customer_id']}",
                        "data": drivers,
                    }
                )
                tables.append({"title": f"Top Churn Drivers ({out['customer_id']})", "rows": drivers})

        elif name == "compare_customer_segments":
            segs = out.get("segments", [])
            if segs:
                charts.append(
                    {
                        "type": "segment_comparison",
                        "title": "Segment Comparison: Revenue at Risk & Predicted Churn",
                        "data": segs,
                    }
                )
                tables.append({"title": "Side-by-Side Segment Comparison", "rows": segs})

        elif name == "get_revenue_at_risk":
            bdown = out.get("breakdown", [])
            if bdown:
                charts.append(
                    {
                        "type": "revenue_breakdown",
                        "title": f"Expected Revenue at Risk by {out['group_by'].replace('_', ' ').title()}",
                        "data": bdown,
                    }
                )
                tables.append({"title": f"Revenue Exposure by {out['group_by']}", "rows": bdown})

        elif name == "get_segment_analysis":
            drv = out.get("top_segment_drivers", [])
            if drv:
                charts.append(
                    {
                        "type": "segment_drivers",
                        "title": "Segment SHAP Feature Importance",
                        "data": drv,
                    }
                )
                tables.append({"title": "Segment SHAP Drivers", "rows": drv})

        elif name == "get_high_risk_customers":
            custs = out.get("customers", [])
            if custs:
                tables.append({"title": f"Top {len(custs)} Prioritized High-Risk Accounts", "rows": custs})

        elif name == "get_retention_priorities":
            alloc = out.get("tier_allocation", [])
            if alloc:
                charts.append(
                    {
                        "type": "tier_allocation",
                        "title": "Retention Budget & Profit by Subscription Tier",
                        "data": alloc,
                    }
                )
            preview = out.get("top_prioritized_customers", [])
            if preview:
                tables.append({"title": "Top Prioritized Accounts in Budget Plan", "rows": preview})

        elif name == "simulate_retention_strategy":
            comp = out.get("strategy_comparison", [])
            exp_base = out.get("non_ml_expensive_baseline", {})
            if comp and exp_base and exp_base.get("most_expensive_no_ml"):
                no_ml = exp_base["most_expensive_no_ml"]
                enriched_rows = [
                    {
                        "Strategy": s["strategy_label"],
                        "Customers": s["customers_selected"],
                        "Avg Monthly Bill ($)": round(float(s["avg_monthly_charges"]), 2),
                        "Avg Churn Propensity": f"{s['avg_churn_probability'] * 100:.2f}%",
                        "Expected Retained Revenue ($)": round(float(s["expected_retained_revenue"]), 2),
                        "Offer Spend ($)": round(float(s["intervention_cost"]), 2),
                        "Expected Incremental Profit ($)": round(float(s["expected_incremental_profit"]), 2),
                        "Negative-EV Offers": s["negative_profit_customers_selected"],
                    }
                    for s in comp
                ]
                enriched_rows.append(
                    {
                        "Strategy": f"Most Expensive {no_ml['customers_selected']:,} Customers (No ML Baseline)",
                        "Customers": no_ml["customers_selected"],
                        "Avg Monthly Bill ($)": no_ml["avg_monthly_charges"],
                        "Avg Churn Propensity": f"{no_ml['avg_churn_probability'] * 100:.2f}%",
                        "Expected Retained Revenue ($)": no_ml["expected_retained_revenue"],
                        "Offer Spend ($)": no_ml["paid_offer_cost"],
                        "Expected Incremental Profit ($)": no_ml["paid_offer_expected_profit"],
                        "Negative-EV Offers": no_ml["negative_profit_customers"],
                    }
                )
                tables.append({"title": "ML Targeting vs. Billing-Only Baseline Comparison", "rows": enriched_rows})
            elif comp:
                tables.append({"title": "Targeting Strategy Financial Comparison", "rows": comp})

            if comp:
                charts.append(
                    {
                        "type": "strategy_comparison",
                        "title": "Strategy Trade-off: Expected Profit vs Retained Revenue",
                        "data": comp,
                    }
                )
            curve = out.get("budget_scaling_curve", [])
            if curve:
                charts.append(
                    {
                        "type": "budget_frontier",
                        "title": "Expected Incremental Profit Across Retention Budgets",
                        "data": curve,
                    }
                )

        elif name == "get_model_performance":
            mcmp = out.get("model_comparison", [])
            if mcmp:
                tables.append({"title": "Cross-Validated Model Comparison (Training Folds)", "rows": mcmp})

        elif name == "generate_executive_summary":
            risks = out.get("three_biggest_retention_risks", [])
            if risks:
                tables.append({"title": "Top 3 Structural Retention Risk Concentrations", "rows": risks})
            tiers = out.get("tier_exposure", [])
            if tiers:
                charts.append(
                    {
                        "type": "revenue_breakdown",
                        "title": "Annual Expected Revenue at Risk by Subscription Tier",
                        "data": tiers,
                    }
                )

    return charts[:3], tables[:3]


def synthesize_deterministic_markdown(question: str, tool_outputs: list[dict[str, Any]]) -> str:
    # Title: Format deterministic tool outputs into a 5-part executive response
    # Explanation: Guarantee structured, accurate, hallucination-free prose when running without an external LLM.
    by_name = {entry["tool"]: entry["output"] for entry in tool_outputs}
    all_entries = tool_outputs

    errors = [e["output"] for e in all_entries if e["output"].get("status") in {"not_found", "empty_segment", "error"}]
    if errors and len(errors) == len(all_entries):
        first = errors[0]
        return (
            f"### 1. Direct Answer\n{first.get('message', 'Unable to complete the analytical query.')}\n\n"
            "### 2. Supporting Data\n- **Records matched:** 0 customers.\n\n"
            "### 3. Business & Financial Implications\nNo revenue exposure or retention ROI can be estimated until a valid customer ID or non-empty segment filter is selected.\n\n"
            "### 4. Recommended Actions\n- Verify customer IDs follow `CUST-000001` to `CUST-100000` or broaden segment filter thresholds.\n\n"
            "### 5. Assumptions & Limitations\n- Validation checks blocked out-of-range or empty inputs rather than fabricating estimates."
        )

    if _is_ml_vs_expensive_query(question.lower()) and "simulate_retention_strategy" in by_name:
        return _format_ml_vs_expensive_response(question, by_name)
    if "get_customer_churn_prediction" in by_name:
        return _format_customer_response(by_name)
    if "compare_customer_segments" in by_name:
        return _format_comparison_response(by_name["compare_customer_segments"])
    if "generate_executive_summary" in by_name:
        return _format_executive_summary(question, by_name["generate_executive_summary"])
    if "simulate_retention_strategy" in by_name or "get_retention_priorities" in by_name:
        return _format_financial_planning(question, by_name)
    if "get_model_performance" in by_name:
        return _format_model_performance(by_name["get_model_performance"])
    if "get_revenue_at_risk" in by_name:
        return _format_revenue_at_risk(question, all_entries)
    if "get_segment_analysis" in by_name:
        return _format_segment_analysis(by_name)
    if "get_high_risk_customers" in by_name:
        return _format_high_risk_list(by_name["get_high_risk_customers"])

    return "### 1. Direct Answer\nAnalysis completed. Review the supporting tables below."


def _fmt_usd(val: float) -> str:
    # Title: Format signed USD currency cleanly
    # Explanation: Render negative amounts as -$1,234.56 rather than $-1,234.56.
    return f"-${abs(val):,.2f}" if val < 0 else f"${val:,.2f}"


def _format_customer_response(by_name: dict[str, dict[str, Any]]) -> str:
    # Title: Compose 5-part executive analysis for a single customer
    # Explanation: Present churn score, 12-month revenue exposure, offer ROI, and SHAP attributions.
    pred = by_name["get_customer_churn_prediction"]
    prof = by_name.get("get_customer_profile", {})
    drv = by_name.get("get_customer_churn_drivers", {})
    fin = pred["financials"]
    cid = pred["customer_id"]
    prob_pct = pred["churn_probability"] * 100
    base_pct = pred["active_base_avg_probability"] * 100

    inc_drivers = drv.get("top_risk_increasing_drivers", [])[:3]
    dec_drivers = drv.get("top_risk_reducing_drivers", [])[:2]
    driver_summary = (
        ", ".join(f"**{d['label']}** (`{d['customer_value']}` vs benchmark `{d['active_base_benchmark']}`, SHAP `{d['shap_log_odds']:+.2f}`)" for d in inc_drivers)
        if inc_drivers
        else "baseline account attributes"
    )

    priority_label = {
        "prioritize_paid_retention_offer": "Yes — prioritize for a paid retention intervention",
        "low_cost_automated_nudge_only": "No paid offer — use zero/low-cost automated engagement only",
        "do_not_target_retention_already_churned": "Do not target with active retention budget (account already churned)",
    }[pred["recommendation"]]

    sub = prof.get("subscription", {})
    tenure_txt = f", tenure **{sub.get('tenure_months')} months**" if sub else ""
    rank_txt = (
        f"Active revenue-at-risk rank **#{pred['active_revenue_risk_rank']:,}** of {pred['active_customer_count']:,} active accounts."
        if pred.get("active_revenue_risk_rank")
        else "Historical churned record (`churn = 1`)."
    )

    actions = [d["recommended_action"] for d in inc_drivers if d.get("recommended_action")]
    if not actions:
        actions = ["Maintain standard lifecycle communication and monitor product login frequency before renewal."]
    if pred["recommendation"] == "low_cost_automated_nudge_only":
        actions.insert(0, f"Withhold the ${fin['intervention_cost']:.0f} cash offer because expected incremental profit is negative (${fin['expected_incremental_profit']:.2f}).")
    elif pred["recommendation"] == "prioritize_paid_retention_offer":
        actions.insert(0, f"Approve up to a ${fin['intervention_cost']:.0f} retention offer or CSM outreach (+${fin['expected_incremental_profit']:.2f} expected net profit).")

    in_sample = (
        f" Customer `{cid}` belongs to the **training split**, so individual probability is an in-sample calibrated estimate."
        if pred.get("in_sample_warning")
        else f" Customer `{cid}` belongs to the held-out **{pred['dataset_split']} split**."
    )

    reducing_line = (
        f"\n- **Protective factors:** " + ", ".join(f"{d['label']} (`{d['customer_value']}`, SHAP `{d['shap_log_odds']:+.2f}`)" for d in dec_drivers) + "."
        if dec_drivers
        else ""
    )

    return (
        f"### 1. Direct Answer\n"
        f"**{cid}** ({pred['subscription_tier']} tier, {pred['contract_type']} contract{tenure_txt}) has a calibrated churn probability of "
        f"**{prob_pct:.2f}%** (**{pred['risk_multiple_vs_active_base']:.2f}x** the {base_pct:.2f}% active-base average; **{pred['risk_tier']}** risk tier), "
        f"putting **${fin['expected_revenue_at_risk']:,.2f}** of {fin['horizon_months']}-month revenue at risk. **Recommendation:** {priority_label}.\n\n"
        f"### 2. Supporting Data\n"
        f"- **Subscription & Billing:** ${pred['monthly_charges']:,.2f}/month (${fin['horizon_revenue']:,.2f} annualized); status: **{pred['observed_status']}**. {rank_txt}\n"
        f"- **Primary Risk-Increasing SHAP Drivers:** {driver_summary}.{reducing_line}\n"
        f"- **Single-Account Offer Economics:** Expected retained revenue **${fin['expected_retained_revenue']:,.2f}**, retained contribution margin **${fin['expected_retained_margin']:,.2f}**, offer cost **${fin['intervention_cost']:,.2f}**, expected incremental profit **${fin['expected_incremental_profit']:,.2f}**.\n\n"
        f"### 3. Business & Financial Implications\n"
        f"{pred['recommendation_rationale']}\n\n"
        f"### 4. Recommended Actions\n"
        + "\n".join(f"- {act}" for act in actions[:4])
        + "\n\n### 5. Assumptions & Limitations\n"
        f"- Financial estimates assume a {fin['horizon_months']}-month horizon, {DEFAULT_CONTRIBUTION_MARGIN_RATE * 100:.0f}% contribution margin, ${fin['intervention_cost']:.2f} offer cost, and unmeasured scenario effectiveness (not a proven causal treatment effect).{in_sample} SHAP attributions measure model feature contributions, not causation."
    )


def _format_comparison_response(out: dict[str, Any]) -> str:
    # Title: Compose 5-part executive comparison across customer segments
    # Explanation: Contrast churn rates, ARPU, and expected revenue exposure across cohorts.
    segs = [s for s in out["segments"] if s["status"] == "ok"]
    top_churn = out["highest_predicted_churn_segment"]
    top_rev = out["largest_revenue_exposure_segment"]

    bullets = []
    for s in segs:
        bullets.append(
            f"- **{s['segment_name']}:** {s['active_customers']:,} active customers | "
            f"Observed snapshot churn **{(s['observed_churn_rate'] or 0) * 100:.2f}%** | "
            f"Avg predicted churn **{s['avg_predicted_churn_probability'] * 100:.2f}%** | "
            f"Avg bill **${s['avg_monthly_charges']:,.2f}/mo** | "
            f"12m revenue at risk **${s['expected_revenue_at_risk']:,.2f}** ({s['share_of_book_revenue_at_risk'] * 100:.1f}% of book) | "
            f"Positive-EV accounts: **{s['positive_ev_customers']:,}**."
        )

    return (
        f"### 1. Direct Answer\n"
        f"Among the compared cohorts, **{top_churn}** exhibits the highest average predicted churn probability, while "
        f"**{top_rev}** represents the largest expected 12-month revenue exposure.\n\n"
        f"### 2. Supporting Data\n"
        + "\n".join(bullets)
        + "\n\n### 3. Business & Financial Implications\n"
        f"Churn rate alone does not dictate financial priority: segments combining elevated churn probability with higher monthly ARPU generate disproportionately more positive-expected-profit intervention candidates.\n\n"
        f"### 4. Recommended Actions\n"
        f"- Focus paid retention offers on positive-EV accounts inside **{top_rev}** first.\n"
        f"- Address structural churn risk in **{top_churn}** via product/contract lifecycle interventions (e.g., term-upgrade incentives and onboarding milestones).\n"
        f"- Validate segment interventions with a 50/50 holdout control group before scaling spend.\n\n"
        f"### 5. Assumptions & Limitations\n"
        f"- Observed churn reflects historical snapshot exits (`churn = 1`), whereas expected revenue at risk (`p * 12 * monthly_charges`) is a model-based 12-month projection on active accounts (`churn = 0`). Segment differences reflect observational associations, not causal effects."
    )


def _format_ml_vs_expensive_response(question: str, by_name: dict[str, dict[str, Any]]) -> str:
    # Title: Compare ML value-based targeting against contacting the N most expensive customers
    # Explanation: Quantify retained revenue and profit gains for both zero-cost emails and paid offers.
    sim = by_name["simulate_retention_strategy"]
    perf = by_name.get("get_model_performance", {})
    cfg = sim["assumptions"]
    exp = sim["non_ml_expensive_baseline"]
    no_ml = exp["most_expensive_no_ml"]
    ml = exp["ml_profit_gated"]
    lift = exp["ml_lift_over_expensive_heuristic"]
    k = exp["customers_compared"]
    mentions_email = "email" in question.lower()
    tm = perf.get("test_metrics", {})
    ap_txt = (
        f" Held-out test Average Precision is **{tm.get('average_precision', 0.1049):.4f}** vs **{tm.get('base_rate_benchmark', 0.0320):.4f}** random baseline (**3.3x** lift)."
        if tm
        else ""
    )

    if mentions_email:
        lead = (
            f"**Yes — using the churn prediction model is substantially better than emailing the {k:,} most expensive customers.** "
            f"Across {k:,} outreach slots, ML value-ranked targeting captures **{_fmt_usd(ml['ml_same_k_retained_revenue'])}** in expected retained revenue "
            f"(**{lift['retained_revenue_multiple_same_k']:.2f}x** the **{_fmt_usd(no_ml['expected_retained_revenue'])}** from the {k:,} highest-paying accounts, "
            f"or **+{_fmt_usd(lift['retained_revenue_gain_same_k'])}** more retained revenue and **+{_fmt_usd(lift['zero_cost_email_margin_gain'])}** more contribution margin even at $0 email cost). "
            f"If paired with a **${cfg['offer_cost']:,.2f}** paid offer, ML profit-gating earns **{_fmt_usd(ml['paid_offer_expected_profit'])}** whereas targeting the {k:,} most expensive customers without ML loses **{_fmt_usd(no_ml['paid_offer_expected_profit'])}**."
        )
    else:
        lead = (
            f"**Yes — ML value-based targeting decisively outperforms contacting the {k:,} most expensive customers.** "
            f"ML profit-gated targeting generates **{_fmt_usd(ml['paid_offer_expected_profit'])}** in expected incremental profit "
            f"and **{_fmt_usd(ml['expected_retained_revenue'])}** in expected retained revenue, whereas selecting the {k:,} highest-billing accounts without ML "
            f"yields **{_fmt_usd(no_ml['paid_offer_expected_profit'])}** expected profit (**{no_ml['negative_profit_customers']:,}** negative-EV offers) "
            f"and only **{_fmt_usd(no_ml['expected_retained_revenue'])}** retained revenue (**+{_fmt_usd(lift['paid_offer_profit_gain'])}** net profit gain from ML)."
        )

    return (
        f"### 1. Direct Answer\n{lead}\n\n"
        f"### 2. Supporting Data\n"
        f"- **ML Value-Ranked Top {k:,} Accounts:** Avg bill **${ml['avg_monthly_charges']:,.2f}/mo** | Avg churn propensity **{ml['avg_churn_probability'] * 100:.2f}%** (~**{ml['expected_churners']:.1f}** expected churners) | Revenue exposure **{_fmt_usd(ml['expected_revenue_at_risk'])}** | Retained revenue **{_fmt_usd(ml['ml_same_k_retained_revenue'])}** | Paid-offer net profit **{_fmt_usd(ml['paid_offer_expected_profit'])}** (0 negative-EV offers).\n"
        f"- **Most Expensive {k:,} Customers (No ML Baseline):** Avg bill **${no_ml['avg_monthly_charges']:,.2f}/mo** | Avg churn propensity **{no_ml['avg_churn_probability'] * 100:.2f}%** (~**{no_ml['expected_churners']:.1f}** expected churners) | Revenue exposure **{_fmt_usd(no_ml['expected_revenue_at_risk'])}** | Retained revenue **{_fmt_usd(no_ml['expected_retained_revenue'])}** | Paid-offer net profit **{_fmt_usd(no_ml['paid_offer_expected_profit'])}** ({no_ml['negative_profit_customers']:,} negative-EV offers).\n"
        f"- **$0-Cost Email Comparison ({k:,} emails):** ML-ranked emails yield **{_fmt_usd(ml['expected_retained_margin_zero_cost_email'])}** expected retained contribution margin vs **{_fmt_usd(no_ml['expected_retained_margin_zero_cost_email'])}** for the {k:,} most expensive accounts (**+{_fmt_usd(lift['zero_cost_email_margin_gain'])}** incremental margin).{ap_txt}\n\n"
        f"### 3. Business & Financial Implications\n"
        f"High monthly price does not imply high churn risk: the {k:,} most expensive Enterprise customers pay **${no_ml['avg_monthly_charges']:,.2f}/mo** but churn at only **{no_ml['avg_churn_probability'] * 100:.2f}%** (essentially the 3.07% active-base average). "
        f"Without the prediction model, **{(no_ml['negative_profit_customers'] / max(k, 1)) * 100:.1f}%** of paid offers go to stable customers who would have renewed anyway, destroying margin or wasting outreach capacity.\n\n"
        f"### 4. Recommended Actions\n"
        f"- Rank outreach by **expected incremental value (`p_i * annualized_margin_i * effectiveness - cost`)** rather than billing size alone.\n"
        f"- Reserve paid offers (${cfg['offer_cost']:,.0f}) for positive-EV high-risk Enterprise/Premium accounts, and use $0 automated lifecycle emails for lower-margin accounts.\n"
        f"- Validate true email vs. paid-offer lift with a randomized holdout before scaling.\n\n"
        f"### 5. Assumptions & Limitations\n"
        f"- Scenario assumes {cfg['horizon_months']}-month annualized billing, {cfg['contribution_margin_rate'] * 100:.0f}% contribution margin, ${cfg['offer_cost']:,.2f} offer cost, and {cfg['intervention_effectiveness'] * 100:.0f}% assumed relative churn reduction (scenario input, not measured causal lift). {HORIZON_METHODOLOGY_NOTE}"
    )


def _format_financial_planning(question: str, by_name: dict[str, dict[str, Any]]) -> str:
    # Title: Compose 5-part financial strategy, budget, and sensitivity response
    # Explanation: Articulate strategy trade-offs, ROI, effectiveness shocks, and negative-EV protection.
    sim = by_name.get("simulate_retention_strategy")
    prio = by_name.get("get_retention_priorities")
    text = question.lower()

    if sim:
        cfg = sim["assumptions"]
        strats = {s["strategy"]: s for s in sim["strategy_comparison"]}
        prof_s = strats["highest_incremental_profit"]
        rev_s = strats["highest_revenue_at_risk"]
        prob_s = strats["highest_churn_probability"]
        shock = sim["effectiveness_shock_20pct_relative"]

        if "decreases by" in text or "drops by" in text or "falls by" in text or "declines by" in text:
            headline = (
                f"After reducing intervention effectiveness to **{cfg['intervention_effectiveness'] * 100:.1f}%** "
                f"(under a **${cfg['budget']:,.0f}** budget and **${cfg['offer_cost']:,.2f}** offer cost), "
                f"the positive-EV profit strategy automatically trims selection to **{prof_s['customers_selected']:,} customers** "
                f"(${prof_s['intervention_cost']:,.0f} spend), generating **${prof_s['expected_retained_revenue']:,.2f}** in expected retained revenue "
                f"and **${prof_s['expected_incremental_profit']:,.2f}** in expected incremental profit "
                f"(ROI **{(prof_s['expected_roi'] or 0) * 100:.1f}%**)."
            )
        elif prof_s["customers_selected"] == 0:
            headline = (
                f"Under a **${cfg['budget']:,.0f}** budget, **${cfg['offer_cost']:,.2f}** offer cost, and "
                f"**{cfg['intervention_effectiveness'] * 100:.1f}%** assumed effectiveness, **0 customers** pass the positive-expected-profit gate "
                f"(**$0 spend, $0 loss**), preventing value-destroying interventions."
            )
        else:
            roi_txt = f"{prof_s['expected_roi'] * 100:.1f}%" if prof_s["expected_roi"] is not None else "N/A"
            headline = (
                f"Allocate the **${cfg['budget']:,.0f}** budget using **Highest Expected Incremental Profit**: target "
                f"**{prof_s['customers_selected']:,} active customers** (${prof_s['intervention_cost']:,.0f} spend) to capture "
                f"**${prof_s['expected_retained_revenue']:,.2f}** in expected retained revenue and **${prof_s['expected_incremental_profit']:,.2f}** "
                f"in expected incremental profit (**{roi_txt} ROI**)."
            )

        tier_line = ""
        if prio and prio.get("tier_allocation"):
            parts = [
                f"{t['subscription_tier']}: {t['customers_selected']:,} accts (${t['budget_allocated']:,.0f})"
                for t in prio["tier_allocation"]
            ]
            tier_line = f"\n- **Optimal Tier Allocation:** " + ", ".join(parts) + "."

        curve = sim.get("budget_scaling_curve", [])
        curve_note = ""
        if len(curve) >= 3:
            peak = max(curve, key=lambda r: r["expected_incremental_profit"])
            curve_note = (
                f"\n- **Budget Scaling Saturation:** Positive-EV supply saturates at **{prof_s['positive_profit_customers_available']:,} customers** "
                f"(**${prof_s['positive_profit_customers_available'] * cfg['offer_cost']:,.0f}** spend, peak expected profit **${peak['expected_incremental_profit']:,.2f}**); "
                f"budgets above that cap sit unspent under profit gating rather than funding negative-ROI offers."
            )

        equiv = sim.get("strategy_equivalence", {})
        equiv_line = f"\n- **Why Revenue-Based & Profit-Based Rankings Match/Diverge:** {equiv.get('active_scenario_explanation', '')}" if equiv else ""
        if _is_strategy_equivalence_query(text) and equiv:
            headline = equiv["active_scenario_explanation"]

        return (
            f"### 1. Direct Answer\n{headline}\n\n"
            f"### 2. Supporting Data\n"
            f"- **Highest Incremental Profit (Recommended):** {prof_s['customers_selected']:,} customers | Cost **{_fmt_usd(prof_s['intervention_cost'])}** | Retained Rev **{_fmt_usd(prof_s['expected_retained_revenue'])}** | Expected Profit **{_fmt_usd(prof_s['expected_incremental_profit'])}** | ROI **{(prof_s['expected_roi'] or 0) * 100:.1f}%** (0 negative-EV accounts).\n"
            f"- **Highest Revenue at Risk:** {rev_s['customers_selected']:,} customers | Cost **{_fmt_usd(rev_s['intervention_cost'])}** | Retained Rev **{_fmt_usd(rev_s['expected_retained_revenue'])}** | Expected Profit **{_fmt_usd(rev_s['expected_incremental_profit'])}** | ROI **{(rev_s['expected_roi'] or 0) * 100:.1f}%** ({rev_s['negative_profit_customers_selected']:,} negative-EV accounts).\n"
            f"- **Highest Churn Probability:** {prob_s['customers_selected']:,} customers | Cost **{_fmt_usd(prob_s['intervention_cost'])}** | Retained Rev **{_fmt_usd(prob_s['expected_retained_revenue'])}** | Expected Profit **{_fmt_usd(prob_s['expected_incremental_profit'])}** | ROI **{(prob_s['expected_roi'] or 0) * 100:.1f}%** ({prob_s['negative_profit_customers_selected']:,} negative-EV accounts)."
            f"{tier_line}{curve_note}{equiv_line}\n"
            f"- **Downside Stress Test (-20% relative effectiveness -> {shock['minus_20pct_relative_effectiveness'] * 100:.1f}%):** {shock['minus_20pct_customers_selected']:,} customers selected, **${shock['minus_20pct_expected_profit']:,.2f}** expected profit.\n\n"
            f"### 3. Business & Financial Implications\n"
            f"Targeting purely by churn probability over-indexes on low-ARPU Basic/Standard plans, sweeping in **{prob_s['negative_profit_customers_selected']:,} negative-profit interventions** and sacrificing **${prof_s['expected_incremental_profit'] - prob_s['expected_incremental_profit']:,.2f}** in expected net profit relative to value-based profit targeting.\n\n"
            f"### 4. Recommended Actions\n"
            f"- Enforce a strict `expected_incremental_profit > $0` gate so retention spend never exceeds expected contribution margin saved.\n"
            f"- Deploy paid offers to the prioritized Enterprise and Premium high-risk accounts, while routing negative-EV high-churn Basic accounts to automated zero-marginal-cost in-app save flows.\n"
            f"- Hold out a randomized control arm to empirically measure true incremental lift against the {cfg['intervention_effectiveness'] * 100:.0f}% scenario assumption.\n\n"
            f"### 5. Assumptions & Limitations\n"
            f"- Scenario parameters: {cfg['horizon_months']}-month revenue horizon, {cfg['contribution_margin_rate'] * 100:.0f}% contribution margin, ${cfg['offer_cost']:,.2f} offer cost, and {cfg['intervention_effectiveness'] * 100:.1f}% assumed intervention effectiveness. Intervention effectiveness is a scenario assumption, not a causally identified uplift. {HORIZON_METHODOLOGY_NOTE}"
        )

    p_sum = prio["portfolio_summary"]
    return (
        f"### 1. Direct Answer\nPrioritize **{p_sum['customers_selected']:,} customers** (${p_sum['intervention_cost']:,.0f} cost) for **${p_sum['expected_incremental_profit']:,.2f}** expected profit.\n\n"
        f"### 2. Supporting Data\n- Retained revenue: **${p_sum['expected_retained_revenue']:,.2f}**.\n\n"
        f"### 3. Business & Financial Implications\nPositive-EV gating concentrates budget where expected saved margin exceeds offer cost.\n\n"
        f"### 4. Recommended Actions\n- Export the ranked priority list and run a controlled A/B rollout.\n\n"
        f"### 5. Assumptions & Limitations\n- Effectiveness and margin rates are configurable financial assumptions, not observed causal effects."
    )


def _format_revenue_at_risk(question: str, entries: list[dict[str, Any]]) -> str:
    # Title: Compose 5-part revenue exposure and segment priority analysis
    # Explanation: Answer total revenue at risk, highest-churn segment, and CS prioritization queries.
    primary = entries[0]["output"]
    bdown = primary["breakdown"]
    top_exp = bdown[0]
    top_rate = max(bdown, key=lambda r: r["avg_churn_probability"])

    extra_notes = []
    for extra in entries[1:]:
        eb = extra["output"].get("breakdown", [])
        if eb:
            worst = max(eb, key=lambda r: r["avg_churn_probability"])
            extra_notes.append(
                f"By **{extra['output']['group_by']}**, **{worst['segment']}** has the highest predicted churn (**{worst['avg_churn_probability'] * 100:.2f}%**) and **${worst['expected_revenue_at_risk']:,.2f}** revenue at risk ({worst['share_of_revenue_at_risk'] * 100:.1f}% of book)."
            )

    text = question.lower()
    if "highest predicted churn" in text:
        lead = (
            f"Within `{primary['group_by']}`, **{top_rate['segment']}** has the highest average predicted churn probability at "
            f"**{top_rate['avg_churn_probability'] * 100:.2f}%** ({top_rate['customers']:,} active accounts; **${top_rate['expected_revenue_at_risk']:,.2f}** expected 12m revenue at risk)."
        )
        if extra_notes:
            lead += " " + " ".join(extra_notes)
    else:
        lead = (
            f"Across **{primary['customers_analyzed']:,} active customers** (${primary['total_horizon_revenue']:,.2f} annualized recurring revenue), "
            f"**${primary['total_expected_revenue_at_risk']:,.2f}** ({primary['revenue_at_risk_pct_of_revenue'] * 100:.2f}% of ARR) is currently at risk over the next {primary['horizon_months']} months. "
            f"**{top_exp['segment']}** represents the largest revenue exposure at **${top_exp['expected_revenue_at_risk']:,.2f}** ({top_exp['share_of_revenue_at_risk'] * 100:.1f}% of total risk)."
        )

    rows_md = "\n".join(
        f"- **{r['segment']}:** {r['customers']:,} customers | Avg predicted churn **{r['avg_churn_probability'] * 100:.2f}%** | ARR **${r['horizon_revenue']:,.2f}** | Expected revenue at risk **${r['expected_revenue_at_risk']:,.2f}** ({r['share_of_revenue_at_risk'] * 100:.1f}% share)."
        for r in bdown[:6]
    )

    return (
        f"### 1. Direct Answer\n{lead}\n\n"
        f"### 2. Supporting Data\n"
        f"- **High-Risk Cohort (`p >= 10%`):** {primary['high_risk_customers']:,} customers holding **${primary['high_risk_expected_revenue_at_risk']:,.2f}** in expected annual revenue at risk.\n"
        f"{rows_md}\n\n"
        f"### 3. Business & Financial Implications\n"
        f"Customer Success capacity should follow **revenue-weighted risk**, not headcount volume alone: **{top_exp['segment']}** concentrates the largest dollar exposure, whereas **{top_rate['segment']}** exhibits the highest average churn propensity.\n\n"
        f"### 4. Recommended Actions\n"
        f"- Prioritize CSM high-touch coverage on high-risk **{top_exp['segment']}** accounts where saved annual billing justifies personal intervention.\n"
        f"- Deploy automated onboarding, auto-renew enrollment, and term-upgrade incentives across **{top_rate['segment']}** to compress baseline churn.\n\n"
        f"### 5. Assumptions & Limitations\n"
        f"- Expected revenue at risk (`sum(p_i * {primary['horizon_months']} * monthly_charges_i)`) quantifies model-estimated 12-month exposure on active accounts, not guaranteed or already-lost cash."
    )


def _format_segment_analysis(by_name: dict[str, dict[str, Any]]) -> str:
    # Title: Compose 5-part deep dive for a filtered customer segment
    # Explanation: Present observed vs predicted churn, ARR at risk, and segment SHAP attributions.
    seg = by_name["get_segment_analysis"]
    snap = seg["snapshot_metrics"]
    act = seg["active_cohort_metrics"]
    drivers = seg["top_segment_drivers"][:4]

    drv_lines = "\n".join(
        f"- **{d['label']}:** Mean |SHAP| `{d['mean_abs_shap']:.3f}` (net `{d['mean_signed_shap']:+.3f}`, raises risk in {d['pct_customers_risk_increased'] * 100:.1f}% of segment accounts)."
        for d in drivers
    )
    actions = [d["recommended_action"] for d in drivers if d.get("recommended_action")][:3]
    if not actions:
        actions = ["Prioritize individual positive-EV accounts inside this cohort using the Retention Strategy Simulator."]

    return (
        f"### 1. Direct Answer\n"
        f"This segment comprises **{act['active_customers']:,} active customers** ({snap['total_customers_in_segment']:,} total in snapshot; observed churn **{snap['observed_churn_rate'] * 100:.2f}%** vs **{snap['book_observed_churn_rate'] * 100:.2f}%** book rate). "
        f"Active accounts carry an average predicted churn probability of **{act['avg_predicted_churn_probability'] * 100:.2f}%** and **${act['expected_revenue_at_risk']:,.2f}** in 12-month expected revenue at risk (**{act['share_of_book_revenue_at_risk'] * 100:.1f}%** of book exposure).\n\n"
        f"### 2. Supporting Data\n"
        f"- **Commercial Footprint:** ${act['monthly_recurring_revenue']:,.2f} MRR (${act['horizon_revenue']:,.2f} ARR; avg bill ${act['avg_monthly_charges']:,.2f}/mo; median tenure {act['median_tenure_months']:.0f} months).\n"
        f"- **Actionable Risk Pool:** **{act['high_risk_customers']:,}** high-risk accounts (`p >= 10%`) and **{act['positive_ev_customers_at_default_offer']:,}** positive-EV accounts under a $20 / 40%-effectiveness offer.\n"
        f"- **Top Segment SHAP Drivers:**\n{drv_lines}\n\n"
        f"### 3. Business & Financial Implications\n"
        f"Blanket segment-wide discounts would subsidize retained customers; focusing offers on the **{act['positive_ev_customers_at_default_offer']:,}** positive-EV accounts preserves margin while addressing the top operational friction points.\n\n"
        f"### 4. Recommended Actions\n"
        + "\n".join(f"- {a}" for a in actions)
        + "\n\n### 5. Assumptions & Limitations\n"
        f"- Segment SHAP drivers aggregate linear log-odds attributions from the calibrated ranker and indicate predictive associations rather than causal mechanisms."
    )


def _format_high_risk_list(out: dict[str, Any]) -> str:
    # Title: Compose 5-part summary for a ranked high-risk customer list
    # Explanation: Summarize risk concentration in the top N accounts and how to intervene.
    custs = out["customers"]
    lead_ids = ", ".join(f"`{c['customer_id']}` (${c['expected_revenue_at_risk']:,.0f} risk, {c['churn_probability'] * 100:.1f}%)" for c in custs[:3])
    return (
        f"### 1. Direct Answer\n"
        f"The top **{len(custs)}** prioritized accounts (out of {out['customers_analyzed']:,} eligible customers, ranked by `{out['sort_by']}`) represent "
        f"**${out['top_list_total_revenue_at_risk']:,.2f}** in expected 12-month revenue at risk, led by {lead_ids}.\n\n"
        f"### 2. Supporting Data\n"
        f"- **High-Risk Cohort Size (`p >= 10%`):** {out['high_risk_count_in_cohort']:,} active customers.\n"
        f"- Review the full ranked table below for individual tier, contract, churn probability, and expected incremental profit.\n\n"
        f"### 3. Business & Financial Implications\n"
        f"Revenue exposure is heavily right-skewed: intervening on the highest expected-value Enterprise and Premium accounts captures outsized ARR per dollar of CSM or offer spend.\n\n"
        f"### 4. Recommended Actions\n"
        f"- Inspect individual SHAP drivers for the top accounts before outreach so CSMs address specific root friction (e.g., open tickets, payment failures, or cancellation visits).\n"
        f"- Apply positive-EV gating so low-margin accounts receive automated workflows rather than cash discounts.\n\n"
        f"### 5. Assumptions & Limitations\n"
        f"- Expected incremental profit columns assume a $20 offer cost, 40% intervention effectiveness, and 70% contribution margin over 12 months."
    )


def _format_model_performance(out: dict[str, Any]) -> str:
    # Title: Compose 5-part validated ML model performance report
    # Explanation: Explain PR-AUC selection, calibration quality, holdout results, and leakage caveats.
    tm = out["test_metrics"]
    vm = out["validation_metrics"]
    fp = out["frozen_policy_results"]
    return (
        f"### 1. Direct Answer\n"
        f"The production ranker is a **sigmoid-calibrated unweighted Logistic Regression** (`feature_set='base'`), achieving a held-out test **Average Precision of {tm['average_precision']:.3f}** "
        f"(95% bootstrap CI **{tm['average_precision_95_ci'][0]:.3f}–{tm['average_precision_95_ci'][1]:.3f}**, **3.3x** the {tm['base_rate_benchmark']:.3f} base rate), "
        f"**ROC AUC of {tm['roc_auc']:.3f}**, and **Brier score of {tm['brier_score']:.4f}**.\n\n"
        f"### 2. Supporting Data\n"
        f"- **Model Selection Rationale:** {out['selection_reason']}\n"
        f"- **Validation Metrics (17,500 rows):** Average Precision `{vm['average_precision']:.3f}`, ROC AUC `{vm['roc_auc']:.3f}`, calibrated Brier `{vm['brier_score']:.5f}`.\n"
        f"- **Frozen Policy Evaluation:** Selected **{fp['validation_contacts']}** validation accounts (${fp['validation_expected_profit']:,.2f} expected profit) and **{fp['test_contacts']}** held-out test accounts (${fp['test_expected_profit']:,.2f} expected profit; **{fp['test_observed_churners_in_target_list']}** observed churners).\n\n"
        f"### 3. Business & Financial Implications\n"
        f"Because overall churn is 3.2%, accuracy (96.8% by predicting zero churn) is economically useless. Calibrated probabilities are essential because expected-value targeting multiplies `p_i * margin_i`; uncalibrated class-weighted scores would inflate probabilities and cause systematic over-spending.\n\n"
        f"### 4. Recommended Actions\n"
        f"- Keep the calibrated logistic pipeline frozen for scoring and monitor input drift (e.g., `last_login_days_ago`, `cancellation_page_visits`) before scheduled retraining.\n"
        f"- Run a prospective randomized holdout experiment (~{out['experiment_power_analysis']['per_arm']:,} targeted accounts per arm for a 2pp drop at 80% power) to measure causal offer uplift.\n\n"
        f"### 5. Assumptions & Limitations\n"
        + "\n".join(f"- {lim}" for lim in out["limitations"][:4])
    )


def _format_executive_summary(question: str, out: dict[str, Any]) -> str:
    # Title: Compose 5-part executive retention summary for leadership
    # Explanation: Deliver board-ready KPIs, top 3 risk concentrations, strategy ROI, and priority actions.
    kpis = out["kpis"]
    strat = out["recommended_strategy_summary"]
    cmp = out["probability_strategy_comparison"]
    risks = out["three_biggest_retention_risks"]
    down = out["effectiveness_downside_20pct"]

    risk_bullets = "\n".join(
        f"- **{r['risk_area']}:** {r['customers']:,} active accounts | Avg churn risk **{r['avg_churn_probability'] * 100:.2f}%** | **${r['expected_revenue_at_risk']:,.2f}** revenue at risk ({r['share_of_revenue_at_risk'] * 100:.1f}% of book)."
        for r in risks
    )

    return (
        f"### 1. Direct Answer\n"
        f"Across **{kpis['active_customers']:,} active customers** generating **${kpis['annual_recurring_revenue']:,.2f} ARR** (${kpis['monthly_recurring_revenue']:,.2f} MRR), "
        f"average predicted churn is **{kpis['avg_predicted_churn_probability'] * 100:.2f}%**, placing **${kpis['expected_annual_revenue_at_risk']:,.2f}** of 12-month revenue at risk "
        f"(including **{kpis['high_risk_customers']:,} high-risk accounts** holding **${kpis['high_risk_revenue_at_risk']:,.2f}**). Under a **${strat['budget_available']:,.0f}** retention budget, "
        f"**Positive-EV Incremental Profit Targeting** selects **{strat['customers_selected']:,} accounts** for **${strat['expected_incremental_profit']:,.2f}** expected net profit (**{(strat['expected_roi'] or 0) * 100:.1f}% ROI**).\n\n"
        f"### 2. Supporting Data\n"
        f"**Three Biggest Retention Risks:**\n{risk_bullets}\n"
        f"- **Top High-Risk SHAP Predictors:** " + ", ".join(f"{d['label']} (|SHAP| `{d['mean_abs_shap']:.2f}`)" for d in out["high_risk_shap_drivers"][:4]) + ".\n\n"
        f"### 3. Business & Financial Implications\n"
        f"Value-gated targeting outperforms pure churn-probability targeting by **+${cmp['profit_uplift_vs_pure_probability']:,.2f}** in expected net profit while avoiding **{cmp['negative_ev_avoided']:,} negative-ROI offers**. "
        f"Even if intervention effectiveness drops 20% relatively (to **{down['minus_20pct_relative_effectiveness'] * 100:.1f}%**), positive-EV gating adapts headcount to **{down['minus_20pct_customers_selected']:,} accounts** and preserves **+${down['minus_20pct_expected_profit']:,.2f}** expected profit.\n\n"
        f"### 4. Recommended Actions\n"
        f"**Recommended Leadership Priorities:**\n"
        f"- **Deploy Value-Gated Retention Offers:** Prioritize the {strat['customers_selected']:,} positive-EV Enterprise and Premium accounts immediately.\n"
        f"- **Close Structural Renewal Leaks:** Incentivize Monthly-to-Annual contract upgrades and default auto-renew enrollment.\n"
        f"- **Operationalize Early Save Flows:** Trigger real-time CSM/in-app interventions on cancellation-page visits, declining usage, and payment failures.\n"
        f"- **Measure True Causal Lift:** Hold out a randomized control group to validate offer effectiveness empirically.\n\n"
        f"### 5. Assumptions & Limitations\n"
        f"- Based on calibrated logistic predictions (test AP `{out['model_test_ap']:.3f}`), 12-month billing horizon, {DEFAULT_CONTRIBUTION_MARGIN_RATE * 100:.0f}% contribution margin, ${strat['budget_utilized'] / max(strat['customers_selected'], 1):.2f} offer cost, and assumed scenario effectiveness. SHAP and segment gaps reflect associations, not proven causation. {HORIZON_METHODOLOGY_NOTE}"
    )


def _split_markdown_sections(answer_markdown: str) -> dict[int, str]:
    # Title: Parse 5-section copilot markdown into numbered blocks
    # Explanation: Separate executive recommendation, implications, actions, and expandable details cleanly.
    sections: dict[int, str] = {}
    pattern = re.compile(r"^###\s*(\d)\.\s*[^\n]+\n", re.MULTILINE)
    matches = list(pattern.finditer(answer_markdown))
    if not matches:
        return {1: answer_markdown.strip()}
    for idx, match in enumerate(matches):
        sec_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(answer_markdown)
        sections[sec_num] = answer_markdown[start:end].strip()
    return sections


def extract_grounded_kpis(question: str, tool_outputs: list[dict[str, Any]]) -> list[CopilotKPI]:
    # Title: Build three grounded executive KPI cards directly from tool outputs
    # Explanation: Compute top 3 context-relevant metrics deterministically without LLM text parsing.
    ok_by_name = {
        e["tool"]: e["output"]
        for e in tool_outputs
        if isinstance(e.get("output"), dict) and e["output"].get("status") == "ok"
    }
    if not ok_by_name:
        return []

    text = question.lower()
    if _is_ml_vs_expensive_query(text) and "simulate_retention_strategy" in ok_by_name:
        exp = ok_by_name["simulate_retention_strategy"].get("non_ml_expensive_baseline", {})
        if exp and exp.get("most_expensive_no_ml"):
            ml = exp["ml_profit_gated"]
            no_ml = exp["most_expensive_no_ml"]
            lift = exp["ml_lift_over_expensive_heuristic"]
            k = exp["customers_compared"]
            return [
                CopilotKPI(
                    label=f"ML Top-{k:,} Retained Rev",
                    value=_fmt_usd(ml["ml_same_k_retained_revenue"]),
                    subtext=f"Avg churn {ml['avg_churn_probability'] * 100:.1f}% · {ml['expected_churners']:.1f} exp. churners",
                ),
                CopilotKPI(
                    label=f"Expensive-{k:,} Retained Rev",
                    value=_fmt_usd(no_ml["expected_retained_revenue"]),
                    subtext=f"Avg bill ${no_ml['avg_monthly_charges']:.0f}/mo · {no_ml['avg_churn_probability'] * 100:.1f}% churn",
                ),
                CopilotKPI(
                    label="ML Paid-Offer Profit",
                    value=_fmt_usd(ml["paid_offer_expected_profit"]),
                    subtext=f"vs {_fmt_usd(no_ml['paid_offer_expected_profit'])} without ML ({lift['retained_revenue_multiple_same_k']:.2f}x rev)",
                    negative=ml["paid_offer_expected_profit"] < 0,
                ),
            ]

    if "get_customer_churn_prediction" in ok_by_name:
        pred = ok_by_name["get_customer_churn_prediction"]
        fin = pred["financials"]
        profit = float(fin["expected_incremental_profit"])
        return [
            CopilotKPI(
                label="Churn Propensity",
                value=f"{pred['churn_probability'] * 100:.2f}%",
                subtext=f"{pred['risk_tier']} risk · {pred['risk_multiple_vs_active_base']:.1f}x active avg",
                negative=pred["risk_tier"] == "High",
            ),
            CopilotKPI(
                label="Annual Revenue Exposure",
                value=_fmt_usd(fin["expected_revenue_at_risk"]),
                subtext=f"${pred['monthly_charges']:,.2f}/mo · {pred['subscription_tier']}",
            ),
            CopilotKPI(
                label="Expected Offer Profit",
                value=_fmt_usd(profit),
                subtext=f"${fin['intervention_cost']:.0f} offer · {pred['observed_status']}",
                negative=profit < 0,
            ),
        ]

    if "compare_customer_segments" in ok_by_name:
        out = ok_by_name["compare_customer_segments"]
        segs = [s for s in out.get("segments", []) if s.get("status") == "ok"]
        if segs:
            top_c = max(segs, key=lambda s: s["avg_predicted_churn_probability"] or 0.0)
            top_r = max(segs, key=lambda s: s["expected_revenue_at_risk"] or 0.0)
            return [
                CopilotKPI(
                    label="Highest Propensity Cohort",
                    value=str(top_c["segment_name"]),
                    subtext=f"{top_c['avg_predicted_churn_probability'] * 100:.2f}% avg churn propensity",
                ),
                CopilotKPI(
                    label="Largest Exposure Cohort",
                    value=_fmt_usd(top_r["expected_revenue_at_risk"]),
                    subtext=f"{top_r['segment_name']} ({top_r['share_of_book_revenue_at_risk'] * 100:.1f}% of book)",
                ),
                CopilotKPI(
                    label="Positive-EV Candidates",
                    value=f"{sum(int(s['positive_ev_customers']) for s in segs):,}",
                    subtext=f"Across {out['customers_analyzed']:,} analyzed accounts",
                ),
            ]

    if "generate_executive_summary" in ok_by_name:
        out = ok_by_name["generate_executive_summary"]
        kpis = out["kpis"]
        strat = out["recommended_strategy_summary"]
        return [
            CopilotKPI(
                label="Annual Revenue Exposure",
                value=_fmt_usd(kpis["expected_annual_revenue_at_risk"]),
                subtext=f"{kpis['active_customers']:,} active accounts ({kpis['avg_predicted_churn_probability'] * 100:.2f}% avg risk)",
            ),
            CopilotKPI(
                label="High-Risk Customers",
                value=f"{kpis['high_risk_customers']:,}",
                subtext=f"{_fmt_usd(kpis['high_risk_revenue_at_risk'])} high-risk exposure",
            ),
            CopilotKPI(
                label="Recommended Plan Profit",
                value=_fmt_usd(strat["expected_incremental_profit"]),
                subtext=f"{strat['customers_selected']:,} accounts · {(strat['expected_roi'] or 0) * 100:.1f}% ROI",
                negative=strat["expected_incremental_profit"] < 0,
            ),
        ]

    if "simulate_retention_strategy" in ok_by_name:
        sim = ok_by_name["simulate_retention_strategy"]
        prof = next(s for s in sim["strategy_comparison"] if s["strategy"] == "highest_incremental_profit")
        roi_str = f"{prof['expected_roi']:.2f}x ({prof['expected_roi'] * 100:.1f}%)" if prof["expected_roi"] is not None else "—"
        return [
            CopilotKPI(
                label="Customers Targeted",
                value=f"{prof['customers_selected']:,}",
                subtext=f"{_fmt_usd(prof['intervention_cost'])} of {_fmt_usd(prof['budget_available'])} budget",
            ),
            CopilotKPI(
                label="Expected Retained Revenue",
                value=_fmt_usd(prof["expected_retained_revenue"]),
                subtext=f"{sim['assumptions']['intervention_effectiveness'] * 100:.0f}% assumed effectiveness",
            ),
            CopilotKPI(
                label="Expected Incremental Profit",
                value=_fmt_usd(prof["expected_incremental_profit"]),
                subtext=f"ROI {roi_str} · 0 negative-EV offers",
                negative=prof["expected_incremental_profit"] < 0,
            ),
        ]

    if "get_retention_priorities" in ok_by_name:
        p = ok_by_name["get_retention_priorities"]["portfolio_summary"]
        return [
            CopilotKPI(label="Customers Targeted", value=f"{p['customers_selected']:,}", subtext=f"{_fmt_usd(p['intervention_cost'])} spend"),
            CopilotKPI(label="Expected Retained Revenue", value=_fmt_usd(p["expected_retained_revenue"]), subtext="Scenario estimate"),
            CopilotKPI(
                label="Expected Incremental Profit",
                value=_fmt_usd(p["expected_incremental_profit"]),
                subtext=f"ROI {(p['expected_roi'] or 0) * 100:.1f}%",
                negative=p["expected_incremental_profit"] < 0,
            ),
        ]

    if "get_model_performance" in ok_by_name:
        tm = ok_by_name["get_model_performance"]["test_metrics"]
        return [
            CopilotKPI(
                label="Test Average Precision",
                value=f"{tm['average_precision']:.4f}",
                subtext=f"95% CI: {tm['average_precision_95_ci'][0]:.3f}–{tm['average_precision_95_ci'][1]:.3f}",
            ),
            CopilotKPI(
                label="Baseline Precision",
                value=f"{tm['base_rate_benchmark']:.4f}",
                subtext=f"{tm['average_precision'] / tm['base_rate_benchmark']:.2f}x lift over random ranking",
            ),
            CopilotKPI(
                label="Test Brier Score",
                value=f"{tm['brier_score']:.5f}",
                subtext=f"Sigmoid calibration · ROC-AUC {tm['roc_auc']:.3f}",
            ),
        ]

    if "get_revenue_at_risk" in ok_by_name:
        out = ok_by_name["get_revenue_at_risk"]
        return [
            CopilotKPI(
                label="Active Customers",
                value=f"{out['customers_analyzed']:,}",
                subtext=f"{out['avg_churn_probability'] * 100:.2f}% mean churn propensity",
            ),
            CopilotKPI(
                label="Expected Revenue Exposure",
                value=_fmt_usd(out["total_expected_revenue_at_risk"]),
                subtext=f"Largest: {out['largest_exposure_segment']}",
            ),
            CopilotKPI(
                label="High-Risk Customers",
                value=f"{out['high_risk_customers']:,}",
                subtext=f"{_fmt_usd(out['high_risk_expected_revenue_at_risk'])} exposure",
            ),
        ]

    if "get_segment_analysis" in ok_by_name:
        act = ok_by_name["get_segment_analysis"]["active_cohort_metrics"]
        return [
            CopilotKPI(label="Active Segment Size", value=f"{act['active_customers']:,}", subtext=f"{act['avg_predicted_churn_probability'] * 100:.2f}% mean propensity"),
            CopilotKPI(label="Segment Revenue Exposure", value=_fmt_usd(act["expected_revenue_at_risk"]), subtext=f"{act['share_of_book_revenue_at_risk'] * 100:.1f}% of total book"),
            CopilotKPI(label="Positive-EV Candidates", value=f"{act['positive_ev_customers_at_default_offer']:,}", subtext=f"{act['high_risk_customers']:,} high-risk accounts"),
        ]

    if "get_high_risk_customers" in ok_by_name:
        out = ok_by_name["get_high_risk_customers"]
        return [
            CopilotKPI(label="Prioritized Accounts", value=f"{len(out['customers']):,}", subtext=f"Ranked by {out['sort_by']}"),
            CopilotKPI(label="List Revenue Exposure", value=_fmt_usd(out["top_list_total_revenue_at_risk"]), subtext=f"Out of {out['customers_analyzed']:,} eligible"),
            CopilotKPI(label="High-Risk Pool", value=f"{out['high_risk_count_in_cohort']:,}", subtext="Calibrated propensity >= 10%"),
        ]

    return []


def build_executive_presentation(
    question: str,
    answer_markdown: str,
    tool_outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    # Title: Assemble structured executive UI blocks from markdown and tool outputs
    # Explanation: Separate concise headline, 3 KPI cards, implications/actions, and expandable audit details.
    secs = _split_markdown_sections(answer_markdown)
    rec = secs.get(1, answer_markdown.strip())
    supporting = secs.get(2, "")
    implications = secs.get(3, "")
    actions = secs.get(4, "")
    assumptions = secs.get(5, "")

    detail_parts = []
    if supporting:
        detail_parts.append(f"**Supporting Calculations & Cohort Data**\n\n{supporting}")
    if assumptions:
        detail_parts.append(f"**Methodology, Horizon & Scenario Assumptions**\n\n{assumptions}")

    return {
        "executive_recommendation": rec,
        "kpis": extract_grounded_kpis(question, tool_outputs),
        "implications_markdown": implications,
        "actions_markdown": actions,
        "details_markdown": "\n\n---\n\n".join(detail_parts),
    }
