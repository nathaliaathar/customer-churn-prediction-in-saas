# Title: Implement deterministic analytical tools for LLM and dashboard consumption
# Explanation: Compute validated customer, segment, SHAP, model, and financial outputs without LLM math.

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.copilot.config import (
    DEFAULT_BUDGET,
    DEFAULT_CONTRIBUTION_MARGIN_RATE,
    DEFAULT_HORIZON_MONTHS,
    DEFAULT_INTERVENTION_EFFECTIVENESS,
    DEFAULT_OFFER_COST,
    FEATURE_LABELS,
    HIGH_RISK_THRESHOLD,
    RETENTION_PLAYBOOK,
)
from src.copilot.finance import (
    HORIZON_METHODOLOGY_NOTE,
    METRIC_DEFINITIONS,
    STRATEGY_LABELS,
    budget_frontier,
    compare_targeting_strategies,
    customer_financial_columns,
    effectiveness_sensitivity_grid,
    evaluate_most_expensive_baseline,
    explain_strategy_equivalence,
    revenue_exposure_by_segment,
    select_customers_for_strategy,
)
from src.copilot.schemas import (
    FinancialAssumptions,
    GroupByColumn,
    NamedSegment,
    SegmentFilters,
    SegmentUnitEconomics,
    StrategyName,
)
from src.copilot.store import AnalyticsStore, get_store, normalize_customer_id


class CustomerIdArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str | int = Field(..., description="Customer identifier such as 'CUST-000123' or 123.")


class CustomerPredictionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str | int = Field(..., description="Customer identifier such as 'CUST-000123' or 123.")
    offer_cost: float = Field(default=DEFAULT_OFFER_COST, ge=0.0, le=10_000.0)
    intervention_effectiveness: float = Field(default=DEFAULT_INTERVENTION_EFFECTIVENESS, ge=0.0, le=1.0)
    contribution_margin_rate: float = Field(default=DEFAULT_CONTRIBUTION_MARGIN_RATE, gt=0.0, le=1.0)
    horizon_months: int = Field(default=DEFAULT_HORIZON_MONTHS, ge=1, le=60)


class CustomerDriversArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str | int = Field(..., description="Customer identifier such as 'CUST-000123' or 123.")
    top_n: int = Field(default=8, ge=1, le=20)


class SegmentAnalysisArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filters: SegmentFilters = Field(default_factory=SegmentFilters)
    horizon_months: int = Field(default=DEFAULT_HORIZON_MONTHS, ge=1, le=60)


class CompareSegmentsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    segments: list[NamedSegment] = Field(..., min_length=2, max_length=8)
    horizon_months: int = Field(default=DEFAULT_HORIZON_MONTHS, ge=1, le=60)


class RevenueAtRiskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filters: SegmentFilters = Field(default_factory=SegmentFilters)
    group_by: GroupByColumn = Field(default="subscription_tier")
    horizon_months: int = Field(default=DEFAULT_HORIZON_MONTHS, ge=1, le=60)


class HighRiskCustomersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filters: SegmentFilters = Field(default_factory=SegmentFilters)
    limit: int = Field(default=20, ge=1, le=200)
    sort_by: StrategyName = Field(default="highest_revenue_at_risk")


class RetentionPrioritiesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    budget: float = Field(default=DEFAULT_BUDGET, ge=0.0, le=10_000_000.0)
    strategy: StrategyName = Field(default="highest_incremental_profit")
    filters: SegmentFilters = Field(default_factory=SegmentFilters)
    offer_cost: float = Field(default=DEFAULT_OFFER_COST, ge=0.0, le=10_000.0)
    intervention_effectiveness: float = Field(default=DEFAULT_INTERVENTION_EFFECTIVENESS, ge=0.0, le=1.0)
    contribution_margin_rate: float = Field(default=DEFAULT_CONTRIBUTION_MARGIN_RATE, gt=0.0, le=1.0)
    horizon_months: int = Field(default=DEFAULT_HORIZON_MONTHS, ge=1, le=60)
    limit: int = Field(default=20, ge=1, le=200)
    segment_overrides: dict[str, SegmentUnitEconomics] | None = Field(
        default=None,
        description="Optional per-tier unit economics (Basic, Standard, Premium, Enterprise).",
    )


class SimulateStrategyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    budget: float = Field(default=DEFAULT_BUDGET, ge=0.0, le=10_000_000.0)
    offer_cost: float = Field(default=DEFAULT_OFFER_COST, ge=0.0, le=10_000.0)
    intervention_effectiveness: float = Field(default=DEFAULT_INTERVENTION_EFFECTIVENESS, ge=0.0, le=1.0)
    contribution_margin_rate: float = Field(default=DEFAULT_CONTRIBUTION_MARGIN_RATE, gt=0.0, le=1.0)
    horizon_months: int = Field(default=DEFAULT_HORIZON_MONTHS, ge=1, le=60)
    filters: SegmentFilters = Field(default_factory=SegmentFilters)
    segment_overrides: dict[str, SegmentUnitEconomics] | None = Field(
        default=None,
        description="Optional per-tier unit economics (Basic, Standard, Premium, Enterprise).",
    )
    comparison_customer_count: int | None = Field(
        default=None,
        ge=1,
        le=50_000,
        description="Optional customer count N for comparing ML targeting vs N most expensive customers.",
    )


class ModelPerformanceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExecutiveSummaryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filters: SegmentFilters = Field(default_factory=SegmentFilters)
    budget: float = Field(default=DEFAULT_BUDGET, ge=0.0, le=10_000_000.0)
    offer_cost: float = Field(default=DEFAULT_OFFER_COST, ge=0.0, le=10_000.0)
    intervention_effectiveness: float = Field(default=DEFAULT_INTERVENTION_EFFECTIVENESS, ge=0.0, le=1.0)
    contribution_margin_rate: float = Field(default=DEFAULT_CONTRIBUTION_MARGIN_RATE, gt=0.0, le=1.0)


def _clean_scalar(val: Any) -> Any:
    # Title: Convert numpy scalars and NaNs into JSON-safe Python types
    # Explanation: Prevent serialization errors when passing tool outputs to the LLM or UI.
    if val is None:
        return None
    if isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val)):
        return None
    if isinstance(val, np.generic):
        return val.item()
    return val


def get_customer_profile(
    customer_id: str | int,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Retrieve commercial, usage, support, and billing profile for one customer
    # Explanation: Return anonymized account attributes without exposing external PII.
    st = store or get_store()
    args = CustomerIdArgs(customer_id=customer_id)
    cid = normalize_customer_id(args.customer_id)
    row = st.get_customer_row(cid)
    if row is None:
        return {
            "status": "not_found",
            "customer_id": cid,
            "message": f"Customer '{cid}' was not found. Valid IDs span CUST-000001 through CUST-100000.",
            "customers_analyzed": 0,
        }

    return {
        "status": "ok",
        "customers_analyzed": 1,
        "customer_id": cid,
        "observed_status": "churned" if int(row["churn"]) == 1 else "active",
        "observed_churn": int(row["churn"]),
        "dataset_split": str(row["split"]),
        "subscription": {
            "subscription_tier": str(row["subscription_tier"]),
            "contract_type": str(row["contract_type"]),
            "tenure_months": int(row["tenure_months"]),
            "monthly_charges": round(float(row["monthly_charges"]), 2),
            "annualized_revenue": round(float(row["annual_revenue"]), 2),
            "historical_total_revenue": round(float(row["total_revenue"]), 2),
            "discount_percentage": int(row["discount_percentage"]),
            "auto_renew": bool(int(row["auto_renew"]) == 1),
            "payment_method": str(row["payment_method"]),
            "payment_failures_count": int(row["payment_failures_count"]),
        },
        "engagement": {
            "activity_trend": str(row["activity_trend"]),
            "logins_per_month": round(float(row["logins_per_month"]), 2),
            "last_login_days_ago": int(row["last_login_days_ago"]),
            "avg_session_duration_min": round(float(row["avg_session_duration_min"]), 2),
            "feature_usage_score": round(float(row["feature_usage_score"]), 2),
            "primary_device": str(row["primary_device"]),
            "has_downloaded_content": bool(int(row["has_downloaded_content"]) == 1),
            "email_open_rate_pct": round(float(row["email_open_rate_pct"]), 2),
            "email_click_rate_pct": round(float(row["email_click_rate_pct"]), 2),
            "cancellation_page_visits": int(row["cancellation_page_visits"]),
        },
        "support_and_sentiment": {
            "support_tickets_opened": int(row["support_tickets_opened"]),
            "unresolved_tickets": int(row["unresolved_tickets"]),
            "complaints_filed": int(row["complaints_filed"]),
            "avg_resolution_time_hours": round(float(row["avg_resolution_time_hours"]), 2),
            "csat_score": round(float(row["csat_score"]), 2),
            "nps_score": _clean_scalar(row["nps_score"]),
            "survey_feedback_sentiment": str(row["survey_feedback_sentiment"]),
            "product_feedback_score": round(float(row["product_feedback_score"]), 2),
            "country": str(row["country"]),
        },
    }


def get_customer_churn_prediction(
    customer_id: str | int,
    offer_cost: float = DEFAULT_OFFER_COST,
    intervention_effectiveness: float = DEFAULT_INTERVENTION_EFFECTIVENESS,
    contribution_margin_rate: float = DEFAULT_CONTRIBUTION_MARGIN_RATE,
    horizon_months: int = DEFAULT_HORIZON_MONTHS,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Return calibrated churn probability, revenue at risk, and offer economics
    # Explanation: Combine model score with configurable intervention assumptions for one account.
    st = store or get_store()
    args = CustomerPredictionArgs(
        customer_id=customer_id,
        offer_cost=offer_cost,
        intervention_effectiveness=intervention_effectiveness,
        contribution_margin_rate=contribution_margin_rate,
        horizon_months=horizon_months,
    )
    cid = normalize_customer_id(args.customer_id)
    row = st.get_customer_row(cid)
    if row is None:
        return {
            "status": "not_found",
            "customer_id": cid,
            "message": f"Customer '{cid}' was not found. Valid IDs span CUST-000001 through CUST-100000.",
            "customers_analyzed": 0,
        }

    cfg = FinancialAssumptions(
        offer_cost=args.offer_cost,
        intervention_effectiveness=args.intervention_effectiveness,
        contribution_margin_rate=args.contribution_margin_rate,
        horizon_months=args.horizon_months,
    )
    econ = customer_financial_columns([row["churn_probability"]], [row["monthly_charges"]], cfg).iloc[0]
    active_df = st.frame.loc[st.frame["churn"] == 0]
    active_mean_prob = float(active_df["churn_probability"].mean())
    already_churned = int(row["churn"]) == 1

    positive_ev = bool(econ["positive_expected_profit"]) and not already_churned
    if already_churned:
        recommendation = "do_not_target_retention_already_churned"
        rationale = "Customer has already churned in the historical snapshot; route to win-back workflow rather than active retention spend."
    elif positive_ev:
        recommendation = "prioritize_paid_retention_offer"
        rationale = (
            f"Expected incremental profit is +${econ['expected_incremental_profit']:.2f} "
            f"(ROI {econ['expected_roi'] * 100:.1f}%) under a ${cfg.offer_cost:.2f} offer and "
            f"{cfg.intervention_effectiveness * 100:.0f}% assumed effectiveness."
        )
    else:
        recommendation = "low_cost_automated_nudge_only"
        rationale = (
            f"A ${cfg.offer_cost:.2f} paid offer yields negative expected incremental profit "
            f"(${econ['expected_incremental_profit']:.2f}); break-even effectiveness would need to be "
            f"{econ['break_even_effectiveness'] * 100:.1f}%. Use automated product/CSM nudges instead."
        )

    return {
        "status": "ok",
        "customers_analyzed": 1,
        "customer_id": cid,
        "observed_status": "churned" if already_churned else "active",
        "dataset_split": str(row["split"]),
        "in_sample_warning": str(row["split"]) == "train",
        "subscription_tier": str(row["subscription_tier"]),
        "contract_type": str(row["contract_type"]),
        "monthly_charges": round(float(row["monthly_charges"]), 2),
        "churn_probability": round(float(row["churn_probability"]), 6),
        "active_base_avg_probability": round(active_mean_prob, 6),
        "risk_multiple_vs_active_base": round(float(row["churn_probability"] / active_mean_prob), 2),
        "risk_tier": str(row["risk_tier"]),
        "active_risk_percentile": _clean_scalar(
            round(float(row["active_risk_percentile"]), 4) if pd.notna(row["active_risk_percentile"]) else None
        ),
        "active_revenue_risk_rank": int(row["active_revenue_risk_rank"]) if pd.notna(row["active_revenue_risk_rank"]) else None,
        "active_customer_count": int(len(active_df)),
        "financials": {
            "horizon_months": cfg.horizon_months,
            "horizon_revenue": round(float(econ["horizon_revenue"]), 2),
            "horizon_contribution_margin": round(float(econ["horizon_margin"]), 2),
            "expected_revenue_at_risk": round(float(econ["expected_revenue_at_risk"]), 2),
            "expected_retained_revenue": round(float(econ["expected_retained_revenue"]), 2),
            "expected_retained_margin": round(float(econ["expected_retained_margin"]), 2),
            "intervention_cost": round(float(econ["intervention_cost"]), 2),
            "expected_incremental_profit": round(float(econ["expected_incremental_profit"]), 2),
            "expected_roi": _clean_scalar(round(float(econ["expected_roi"]), 4) if pd.notna(econ["expected_roi"]) else None),
            "break_even_effectiveness": _clean_scalar(
                round(float(econ["break_even_effectiveness"]), 4) if pd.notna(econ["break_even_effectiveness"]) else None
            ),
            "positive_expected_profit": positive_ev,
        },
        "recommendation": recommendation,
        "recommendation_rationale": rationale,
    }


def get_customer_churn_drivers(
    customer_id: str | int,
    top_n: int = 8,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Explain individual customer churn prediction with SHAP attributions
    # Explanation: Return top risk-increasing and risk-reducing features plus actionable remedies.
    st = store or get_store()
    args = CustomerDriversArgs(customer_id=customer_id, top_n=top_n)
    explained = st.explain_customer(args.customer_id, top_n=args.top_n)
    if explained is None:
        cid = normalize_customer_id(args.customer_id)
        return {
            "status": "not_found",
            "customer_id": cid,
            "message": f"Customer '{cid}' was not found. Valid IDs span CUST-000001 through CUST-100000.",
            "customers_analyzed": 0,
        }
    return {
        "status": "ok",
        "customers_analyzed": 1,
        **explained,
    }


def get_segment_analysis(
    filters: dict[str, Any] | SegmentFilters | None = None,
    horizon_months: int = DEFAULT_HORIZON_MONTHS,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Analyze churn, revenue exposure, and SHAP drivers for a filtered segment
    # Explanation: Report both historical snapshot churn and forward-looking active risk metrics.
    st = store or get_store()
    parsed_filters = filters if isinstance(filters, SegmentFilters) else SegmentFilters(**(filters or {}))
    args = SegmentAnalysisArgs(filters=parsed_filters, horizon_months=horizon_months)

    all_scope_filters = args.filters.model_copy(update={"scope": "all"})
    snapshot_segment = st.filter_frame(all_scope_filters)
    scoped_segment = st.filter_frame(args.filters)
    active_segment = snapshot_segment.loc[snapshot_segment["churn"] == 0]
    active_book = st.frame.loc[st.frame["churn"] == 0]

    if len(scoped_segment) == 0:
        return {
            "status": "empty_segment",
            "filters_applied": args.filters.summary_dict(),
            "customers_analyzed": 0,
            "message": "No customers matched the requested segment filters.",
        }

    scale = float(args.horizon_months)
    seg_mrr = float(active_segment["monthly_charges"].sum())
    book_mrr = float(active_book["monthly_charges"].sum())
    seg_rev_risk = float((active_segment["churn_probability"] * active_segment["monthly_charges"] * scale).sum())
    book_rev_risk = float((active_book["churn_probability"] * active_book["monthly_charges"] * scale).sum())

    drivers = st.explain_segment(scoped_segment, top_n=6)
    high_risk_count = int((active_segment["churn_probability"] >= HIGH_RISK_THRESHOLD).sum())

    econ_default = customer_financial_columns(
        active_segment["churn_probability"],
        active_segment["monthly_charges"],
        FinancialAssumptions(horizon_months=args.horizon_months),
    )
    pos_ev_count = int(econ_default["positive_expected_profit"].sum())

    return {
        "status": "ok",
        "filters_applied": args.filters.summary_dict(),
        "customers_analyzed": int(len(scoped_segment)),
        "snapshot_metrics": {
            "total_customers_in_segment": int(len(snapshot_segment)),
            "share_of_total_book": round(float(len(snapshot_segment) / len(st.frame)), 4),
            "observed_churned_customers": int(snapshot_segment["churn"].sum()),
            "observed_churn_rate": round(float(snapshot_segment["churn"].mean()), 5) if len(snapshot_segment) else None,
            "book_observed_churn_rate": round(float(st.frame["churn"].mean()), 5),
        },
        "active_cohort_metrics": {
            "active_customers": int(len(active_segment)),
            "high_risk_customers": high_risk_count,
            "positive_ev_customers_at_default_offer": pos_ev_count,
            "avg_predicted_churn_probability": round(float(active_segment["churn_probability"].mean()), 6)
            if len(active_segment)
            else 0.0,
            "book_active_avg_probability": round(float(active_book["churn_probability"].mean()), 6),
            "avg_monthly_charges": round(float(active_segment["monthly_charges"].mean()), 2) if len(active_segment) else 0.0,
            "median_tenure_months": round(float(active_segment["tenure_months"].median()), 1) if len(active_segment) else 0.0,
            "monthly_recurring_revenue": round(seg_mrr, 2),
            "share_of_active_mrr": round(seg_mrr / book_mrr, 4) if book_mrr > 0 else 0.0,
            "horizon_months": args.horizon_months,
            "horizon_revenue": round(seg_mrr * scale, 2),
            "expected_revenue_at_risk": round(seg_rev_risk, 2),
            "share_of_book_revenue_at_risk": round(seg_rev_risk / book_rev_risk, 4) if book_rev_risk > 0 else 0.0,
        },
        "top_segment_drivers": drivers,
    }


def compare_customer_segments(
    segments: list[dict[str, Any] | NamedSegment],
    horizon_months: int = DEFAULT_HORIZON_MONTHS,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Compare two or more customer segments side by side
    # Explanation: Contrast churn probability, observed churn, ARPU, revenue exposure, and top drivers.
    st = store or get_store()
    parsed_segments = [
        s if isinstance(s, NamedSegment) else NamedSegment(**s) for s in segments
    ]
    args = CompareSegmentsArgs(segments=parsed_segments, horizon_months=horizon_months)

    comparison_rows = []
    total_analyzed = 0
    for seg in args.segments:
        analysis = get_segment_analysis(seg.filters, horizon_months=args.horizon_months, store=st)
        if analysis["status"] != "ok":
            comparison_rows.append(
                {
                    "segment_name": seg.name,
                    "status": analysis["status"],
                    "active_customers": 0,
                    "snapshot_customers": 0,
                    "observed_churn_rate": None,
                    "avg_predicted_churn_probability": None,
                    "avg_monthly_charges": None,
                    "horizon_revenue": 0.0,
                    "expected_revenue_at_risk": 0.0,
                    "share_of_book_revenue_at_risk": 0.0,
                    "high_risk_customers": 0,
                    "positive_ev_customers": 0,
                    "primary_shap_driver": None,
                }
            )
            continue

        snap = analysis["snapshot_metrics"]
        act = analysis["active_cohort_metrics"]
        top_drv = analysis["top_segment_drivers"][0]["label"] if analysis["top_segment_drivers"] else None
        total_analyzed += int(analysis["customers_analyzed"])
        comparison_rows.append(
            {
                "segment_name": seg.name,
                "status": "ok",
                "snapshot_customers": snap["total_customers_in_segment"],
                "active_customers": act["active_customers"],
                "observed_churn_rate": snap["observed_churn_rate"],
                "avg_predicted_churn_probability": act["avg_predicted_churn_probability"],
                "avg_monthly_charges": act["avg_monthly_charges"],
                "monthly_recurring_revenue": act["monthly_recurring_revenue"],
                "horizon_revenue": act["horizon_revenue"],
                "expected_revenue_at_risk": act["expected_revenue_at_risk"],
                "share_of_book_revenue_at_risk": act["share_of_book_revenue_at_risk"],
                "high_risk_customers": act["high_risk_customers"],
                "positive_ev_customers": act["positive_ev_customers_at_default_offer"],
                "primary_shap_driver": top_drv,
            }
        )

    valid_rows = [r for r in comparison_rows if r["status"] == "ok" and r["active_customers"] > 0]
    highest_rate = max(valid_rows, key=lambda r: r["avg_predicted_churn_probability"])["segment_name"] if valid_rows else None
    highest_exposure = max(valid_rows, key=lambda r: r["expected_revenue_at_risk"])["segment_name"] if valid_rows else None

    return {
        "status": "ok",
        "customers_analyzed": total_analyzed,
        "horizon_months": args.horizon_months,
        "highest_predicted_churn_segment": highest_rate,
        "largest_revenue_exposure_segment": highest_exposure,
        "segments": comparison_rows,
    }


def get_revenue_at_risk(
    filters: dict[str, Any] | SegmentFilters | None = None,
    group_by: GroupByColumn = "subscription_tier",
    horizon_months: int = DEFAULT_HORIZON_MONTHS,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Quantify total revenue exposure and segment concentration
    # Explanation: Aggregate expected revenue at risk across a consistent billing horizon.
    st = store or get_store()
    parsed_filters = filters if isinstance(filters, SegmentFilters) else SegmentFilters(**(filters or {}))
    args = RevenueAtRiskArgs(filters=parsed_filters, group_by=group_by, horizon_months=horizon_months)

    cohort = st.filter_frame(args.filters)
    if len(cohort) == 0:
        return {
            "status": "empty_segment",
            "filters_applied": args.filters.summary_dict(),
            "customers_analyzed": 0,
            "message": "No customers matched the requested filters.",
        }

    scale = float(args.horizon_months)
    mrr = float(cohort["monthly_charges"].sum())
    horizon_rev = mrr * scale
    rev_risk = float((cohort["churn_probability"] * cohort["monthly_charges"] * scale).sum())
    high_risk_df = cohort.loc[cohort["churn_probability"] >= HIGH_RISK_THRESHOLD]
    high_risk_rev = float((high_risk_df["churn_probability"] * high_risk_df["monthly_charges"] * scale).sum())

    breakdown_df = revenue_exposure_by_segment(cohort, group_by=args.group_by, horizon_months=args.horizon_months)
    by_rate_df = breakdown_df.sort_values("avg_churn_probability", ascending=False)

    return {
        "status": "ok",
        "filters_applied": args.filters.summary_dict(),
        "group_by": args.group_by,
        "horizon_months": args.horizon_months,
        "customers_analyzed": int(len(cohort)),
        "avg_churn_probability": round(float(cohort["churn_probability"].mean()), 6),
        "monthly_recurring_revenue": round(mrr, 2),
        "total_horizon_revenue": round(horizon_rev, 2),
        "total_expected_revenue_at_risk": round(rev_risk, 2),
        "revenue_at_risk_pct_of_revenue": round(rev_risk / horizon_rev, 5) if horizon_rev > 0 else 0.0,
        "high_risk_customers": int(len(high_risk_df)),
        "high_risk_expected_revenue_at_risk": round(high_risk_rev, 2),
        "largest_exposure_segment": str(breakdown_df.iloc[0]["segment"]) if len(breakdown_df) else None,
        "highest_churn_rate_segment": str(by_rate_df.iloc[0]["segment"]) if len(by_rate_df) else None,
        "breakdown": [
            {k: (_clean_scalar(round(v, 5)) if isinstance(v, float) else _clean_scalar(v)) for k, v in rec.items()}
            for rec in breakdown_df.to_dict(orient="records")
        ],
    }


def get_high_risk_customers(
    filters: dict[str, Any] | SegmentFilters | None = None,
    limit: int = 20,
    sort_by: StrategyName = "highest_revenue_at_risk",
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: List top individual churn-risk accounts
    # Explanation: Rank eligible accounts by revenue at risk, churn probability, or incremental profit.
    st = store or get_store()
    parsed_filters = filters if isinstance(filters, SegmentFilters) else SegmentFilters(**(filters or {}))
    args = HighRiskCustomersArgs(filters=parsed_filters, limit=limit, sort_by=sort_by)

    cohort = st.filter_frame(args.filters)
    if len(cohort) == 0:
        return {
            "status": "empty_segment",
            "filters_applied": args.filters.summary_dict(),
            "customers_analyzed": 0,
            "customers": [],
            "message": "No customers matched the requested filters.",
        }

    econ = customer_financial_columns(cohort["churn_probability"], cohort["monthly_charges"])
    econ.index = cohort.index
    work = pd.concat(
        [cohort.drop(columns=[c for c in econ.columns if c in cohort.columns]), econ],
        axis=1,
    )

    sort_col = {
        "highest_revenue_at_risk": "expected_revenue_at_risk",
        "highest_churn_probability": "churn_probability",
        "highest_incremental_profit": "expected_incremental_profit",
    }[args.sort_by]

    top = work.sort_values(sort_col, ascending=False, kind="mergesort").head(args.limit)
    records = []
    for rank_idx, (_, r) in enumerate(top.iterrows(), start=1):
        records.append(
            {
                "rank": rank_idx,
                "customer_id": str(r["customer_id"]),
                "subscription_tier": str(r["subscription_tier"]),
                "contract_type": str(r["contract_type"]),
                "tenure_months": int(r["tenure_months"]),
                "activity_trend": str(r["activity_trend"]),
                "monthly_charges": round(float(r["monthly_charges"]), 2),
                "annual_revenue": round(float(r["horizon_revenue"]), 2),
                "churn_probability": round(float(r["churn_probability"]), 4),
                "risk_tier": str(r["risk_tier"]),
                "expected_revenue_at_risk": round(float(r["expected_revenue_at_risk"]), 2),
                "expected_incremental_profit": round(float(r["expected_incremental_profit"]), 2),
            }
        )

    return {
        "status": "ok",
        "filters_applied": args.filters.summary_dict(),
        "sort_by": args.sort_by,
        "limit": args.limit,
        "customers_analyzed": int(len(cohort)),
        "high_risk_count_in_cohort": int((cohort["churn_probability"] >= HIGH_RISK_THRESHOLD).sum()),
        "top_list_total_revenue_at_risk": round(float(top["expected_revenue_at_risk"].sum()), 2),
        "customers": records,
    }


def get_retention_priorities(
    budget: float = DEFAULT_BUDGET,
    strategy: StrategyName = "highest_incremental_profit",
    filters: dict[str, Any] | SegmentFilters | None = None,
    offer_cost: float = DEFAULT_OFFER_COST,
    intervention_effectiveness: float = DEFAULT_INTERVENTION_EFFECTIVENESS,
    contribution_margin_rate: float = DEFAULT_CONTRIBUTION_MARGIN_RATE,
    horizon_months: int = DEFAULT_HORIZON_MONTHS,
    limit: int = 20,
    segment_overrides: dict[str, Any] | None = None,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Allocate a retention budget to prioritized customers and segments
    # Explanation: Select optimal accounts under explicit cost, effectiveness, and margin assumptions.
    st = store or get_store()
    parsed_filters = filters if isinstance(filters, SegmentFilters) else SegmentFilters(**(filters or {}))
    args = RetentionPrioritiesArgs(
        budget=budget,
        strategy=strategy,
        filters=parsed_filters,
        offer_cost=offer_cost,
        intervention_effectiveness=intervention_effectiveness,
        contribution_margin_rate=contribution_margin_rate,
        horizon_months=horizon_months,
        limit=limit,
        segment_overrides=segment_overrides,
    )

    cohort = st.filter_frame(args.filters)
    assumptions = FinancialAssumptions(
        budget=args.budget,
        offer_cost=args.offer_cost,
        intervention_effectiveness=args.intervention_effectiveness,
        contribution_margin_rate=args.contribution_margin_rate,
        horizon_months=args.horizon_months,
        segment_overrides=args.segment_overrides,
    )
    selected, summary = select_customers_for_strategy(cohort, args.strategy, assumptions)

    tier_allocation = []
    if len(selected) > 0:
        for tier, grp in selected.groupby("subscription_tier"):
            tier_allocation.append(
                {
                    "subscription_tier": str(tier),
                    "customers_selected": int(len(grp)),
                    "budget_allocated": round(float(grp["intervention_cost"].sum()), 2),
                    "expected_revenue_at_risk": round(float(grp["expected_revenue_at_risk"].sum()), 2),
                    "expected_retained_revenue": round(float(grp["expected_retained_revenue"].sum()), 2),
                    "expected_incremental_profit": round(float(grp["expected_incremental_profit"].sum()), 2),
                }
            )
        tier_allocation.sort(key=lambda d: d["expected_incremental_profit"], reverse=True)

    preview = []
    for _, r in selected.head(args.limit).iterrows():
        preview.append(
            {
                "selection_rank": int(r["selection_rank"]),
                "customer_id": str(r["customer_id"]),
                "subscription_tier": str(r["subscription_tier"]),
                "contract_type": str(r["contract_type"]),
                "monthly_charges": round(float(r["monthly_charges"]), 2),
                "churn_probability": round(float(r["churn_probability"]), 4),
                "expected_revenue_at_risk": round(float(r["expected_revenue_at_risk"]), 2),
                "expected_incremental_profit": round(float(r["expected_incremental_profit"]), 2),
            }
        )

    return {
        "status": "ok",
        "filters_applied": args.filters.summary_dict(),
        "customers_analyzed": int(len(cohort)),
        "assumptions": assumptions.model_dump(),
        "portfolio_summary": {k: _clean_scalar(round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()},
        "tier_allocation": tier_allocation,
        "top_prioritized_customers": preview,
    }


def simulate_retention_strategy(
    budget: float = DEFAULT_BUDGET,
    offer_cost: float = DEFAULT_OFFER_COST,
    intervention_effectiveness: float = DEFAULT_INTERVENTION_EFFECTIVENESS,
    contribution_margin_rate: float = DEFAULT_CONTRIBUTION_MARGIN_RATE,
    horizon_months: int = DEFAULT_HORIZON_MONTHS,
    filters: dict[str, Any] | SegmentFilters | None = None,
    segment_overrides: dict[str, Any] | None = None,
    comparison_customer_count: int | None = None,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Simulate and compare retention strategies with sensitivity stress tests
    # Explanation: Evaluate all three targeting rules plus non-ML baseline, shocks, and budget scaling.
    st = store or get_store()
    parsed_filters = filters if isinstance(filters, SegmentFilters) else SegmentFilters(**(filters or {}))
    args = SimulateStrategyArgs(
        budget=budget,
        offer_cost=offer_cost,
        intervention_effectiveness=intervention_effectiveness,
        contribution_margin_rate=contribution_margin_rate,
        horizon_months=horizon_months,
        filters=parsed_filters,
        segment_overrides=segment_overrides,
        comparison_customer_count=comparison_customer_count,
    )

    cohort = st.filter_frame(args.filters)
    assumptions = FinancialAssumptions(
        budget=args.budget,
        offer_cost=args.offer_cost,
        intervention_effectiveness=args.intervention_effectiveness,
        contribution_margin_rate=args.contribution_margin_rate,
        horizon_months=args.horizon_months,
        segment_overrides=args.segment_overrides,
    )

    comparison_df = compare_targeting_strategies(cohort, assumptions)
    strategies_out = [
        {k: _clean_scalar(round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}
        for rec in comparison_df.to_dict(orient="records")
    ]
    equivalence = explain_strategy_equivalence(comparison_df, assumptions)

    default_k = int(args.budget // args.offer_cost) if args.offer_cost > 0 else 500
    compare_k = args.comparison_customer_count or max(1, min(default_k or 500, max(len(cohort), 1)))
    expensive_baseline = evaluate_most_expensive_baseline(cohort, target_count=compare_k, assumptions=assumptions)

    valid_roi = [s for s in strategies_out if s["expected_roi"] is not None]
    best_roi_strategy = max(valid_roi, key=lambda s: s["expected_roi"])["strategy"] if valid_roi else None
    best_profit_strategy = max(strategies_out, key=lambda s: s["expected_incremental_profit"])["strategy"]

    lower_eff = round(max(0.0, args.intervention_effectiveness * 0.80), 4)
    higher_eff = round(min(1.0, args.intervention_effectiveness * 1.20), 4)
    down_overrides = (
        {
            k: v.model_copy(update={"intervention_effectiveness": round(max(0.0, v.intervention_effectiveness * 0.80), 4)})
            for k, v in args.segment_overrides.items()
        }
        if args.segment_overrides
        else None
    )
    up_overrides = (
        {
            k: v.model_copy(update={"intervention_effectiveness": round(min(1.0, v.intervention_effectiveness * 1.20), 4)})
            for k, v in args.segment_overrides.items()
        }
        if args.segment_overrides
        else None
    )
    _, down_20 = select_customers_for_strategy(
        cohort,
        "highest_incremental_profit",
        assumptions.model_copy(update={"intervention_effectiveness": lower_eff, "segment_overrides": down_overrides}),
    )
    _, up_20 = select_customers_for_strategy(
        cohort,
        "highest_incremental_profit",
        assumptions.model_copy(update={"intervention_effectiveness": higher_eff, "segment_overrides": up_overrides}),
    )

    frontier_budgets = sorted({0.0, 2_500.0, 5_000.0, 10_000.0, 15_000.0, 20_000.0, 30_000.0, float(args.budget)})
    frontier_df = budget_frontier(cohort, assumptions, budgets=frontier_budgets)
    profit_frontier = frontier_df.loc[frontier_df["strategy"] == "highest_incremental_profit"].to_dict(orient="records")

    sens_df = effectiveness_sensitivity_grid(
        cohort,
        assumptions,
        effectiveness_rates=sorted({0.10, 0.20, lower_eff, args.intervention_effectiveness, higher_eff, 0.50}),
        offer_costs=sorted({10.0, float(args.offer_cost), 35.0}),
    )

    return {
        "status": "ok",
        "filters_applied": args.filters.summary_dict(),
        "customers_analyzed": int(len(cohort)),
        "assumptions": assumptions.model_dump(),
        "recommended_profit_strategy": best_profit_strategy,
        "highest_roi_strategy": best_roi_strategy,
        "strategy_comparison": strategies_out,
        "strategy_equivalence": equivalence,
        "non_ml_expensive_baseline": expensive_baseline,
        "horizon_methodology": HORIZON_METHODOLOGY_NOTE,
        "effectiveness_shock_20pct_relative": {
            "baseline_effectiveness": args.intervention_effectiveness,
            "minus_20pct_relative_effectiveness": lower_eff,
            "minus_20pct_customers_selected": down_20["customers_selected"],
            "minus_20pct_expected_profit": round(float(down_20["expected_incremental_profit"]), 2),
            "minus_20pct_expected_roi": _clean_scalar(
                round(float(down_20["expected_roi"]), 4) if down_20["expected_roi"] is not None else None
            ),
            "plus_20pct_relative_effectiveness": higher_eff,
            "plus_20pct_customers_selected": up_20["customers_selected"],
            "plus_20pct_expected_profit": round(float(up_20["expected_incremental_profit"]), 2),
        },
        "budget_scaling_curve": [
            {k: _clean_scalar(round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}
            for rec in profit_frontier
        ],
        "sensitivity_grid": [
            {k: _clean_scalar(round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}
            for rec in sens_df.to_dict(orient="records")
        ],
    }


def get_model_performance(*, store: AnalyticsStore | None = None) -> dict[str, Any]:
    # Title: Report validated churn model metrics, calibration, and global SHAP drivers
    # Explanation: Read frozen study artifacts without refitting or altering model results.
    st = store or get_store()
    _ = ModelPerformanceArgs()
    summary = st.summary

    model_cmp = st.load_decision_table("model_comparison.csv").to_dict(orient="records")
    shap_df = st.load_decision_table("shap_importance.csv")
    shap_col = shap_df.columns[0]
    global_shap = [
        {
            "encoded_feature": str(r[shap_col]),
            "mean_abs_shap": round(float(r["mean_abs_shap"]), 4),
        }
        for _, r in shap_df.head(12).iterrows()
    ]

    return {
        "status": "ok",
        "customers_analyzed": int(summary.get("load", {}).get("rows_kept", len(st.frame))),
        "selected_model": summary.get("selected_model"),
        "selection_reason": summary.get("selection_reason"),
        "feature_set": summary.get("feature_set"),
        "feature_reason": summary.get("feature_reason"),
        "calibration_method": summary.get("calibration_method"),
        "validation_metrics": {
            "average_precision": round(float(summary["validation_average_precision"]), 4),
            "roc_auc": round(float(summary["validation_roc_auc"]), 4),
            "brier_score": round(float(summary["calibration_validation"]["sigmoid"]["brier"]), 5),
            "uncalibrated_brier_score": round(float(summary["uncalibrated_validation_brier"]), 5),
        },
        "test_metrics": {
            "average_precision": round(float(summary["test_average_precision"]), 4),
            "average_precision_95_ci": [
                round(float(summary["test_bootstrap_average_precision"]["low"]), 4),
                round(float(summary["test_bootstrap_average_precision"]["high"]), 4),
            ],
            "base_rate_benchmark": round(float(st.frame["churn"].mean()), 4),
            "roc_auc": round(float(summary["test_roc_auc"]), 4),
            "brier_score": round(float(summary["test_brier"]), 5),
            "log_loss": round(float(summary["test_log_loss"]), 5),
        },
        "frozen_policy_results": {
            "validation_contacts": summary["policy"]["validation_customers"],
            "validation_expected_profit": round(float(summary["policy"]["validation_expected_profit"]), 2),
            "test_contacts": summary["test_policy_customers"],
            "test_expected_profit": round(float(summary["test_policy_expected_profit"]), 2),
            "test_observed_churners_in_target_list": summary["test_policy_observed_churners"],
        },
        "experiment_power_analysis": summary.get("experiment"),
        "dataset_disclosure": (
            "Public synthetic SaaS subscription snapshot (`data/subscription_churn_dataset.csv`): "
            "100,000 customers (96,800 active, 3,200 churned = 3.20% base rate), stratified 52.5% train / "
            "17.5% validation / 30.0% test split (`random_state=42`). Contains no confidential company data."
        ),
        "high_risk_threshold_definition": (
            f"Calibrated churn_probability >= {HIGH_RISK_THRESHOLD:.0%} (~{HIGH_RISK_THRESHOLD / float(st.frame['churn'].mean()):.1f}x "
            f"the {float(st.frame['churn'].mean()):.2%} base rate) for diagnostic risk tiering; "
            "financial offer selection uses expected_incremental_profit > $0 rather than a fixed probability cutoff."
        ),
        "horizon_methodology": HORIZON_METHODOLOGY_NOTE,
        "model_comparison": model_cmp,
        "top_global_shap_features": global_shap,
        "limitations": summary.get("limitations", []),
    }


def generate_executive_summary(
    filters: dict[str, Any] | SegmentFilters | None = None,
    budget: float = DEFAULT_BUDGET,
    offer_cost: float = DEFAULT_OFFER_COST,
    intervention_effectiveness: float = DEFAULT_INTERVENTION_EFFECTIVENESS,
    contribution_margin_rate: float = DEFAULT_CONTRIBUTION_MARGIN_RATE,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Generate an executive retention and financial briefing
    # Explanation: Combine customer exposure, top 3 risk concentrations, strategy ROI, and actions.
    st = store or get_store()
    parsed_filters = filters if isinstance(filters, SegmentFilters) else SegmentFilters(**(filters or {}))
    args = ExecutiveSummaryArgs(
        filters=parsed_filters,
        budget=budget,
        offer_cost=offer_cost,
        intervention_effectiveness=intervention_effectiveness,
        contribution_margin_rate=contribution_margin_rate,
    )

    rev_tier = get_revenue_at_risk(args.filters, group_by="subscription_tier", store=st)
    if rev_tier["status"] != "ok":
        return rev_tier
    rev_contract = get_revenue_at_risk(args.filters, group_by="contract_type", store=st)
    rev_trend = get_revenue_at_risk(args.filters, group_by="activity_trend", store=st)
    rev_auto = get_revenue_at_risk(args.filters, group_by="auto_renew", store=st)

    sim = simulate_retention_strategy(
        budget=args.budget,
        offer_cost=args.offer_cost,
        intervention_effectiveness=args.intervention_effectiveness,
        contribution_margin_rate=args.contribution_margin_rate,
        filters=args.filters,
        store=st,
    )

    cohort = st.filter_frame(args.filters)
    high_risk_cohort = cohort.loc[cohort["churn_probability"] >= HIGH_RISK_THRESHOLD]
    top_drivers = st.explain_segment(high_risk_cohort if len(high_risk_cohort) > 0 else cohort, top_n=5)

    monthly_row = next((r for r in rev_contract["breakdown"] if r["segment"] == "Monthly"), None)
    declining_row = next((r for r in rev_trend["breakdown"] if r["segment"] == "Declining"), None)
    autorenew_off_row = next((r for r in rev_auto["breakdown"] if r["segment"] == "0"), None)

    biggest_risks = []
    if monthly_row:
        biggest_risks.append(
            {
                "risk_area": "Monthly Contract Exposure",
                "customers": monthly_row["customers"],
                "avg_churn_probability": monthly_row["avg_churn_probability"],
                "expected_revenue_at_risk": round(float(monthly_row["expected_revenue_at_risk"]), 2),
                "share_of_revenue_at_risk": monthly_row["share_of_revenue_at_risk"],
                "action": RETENTION_PLAYBOOK["contract_type"],
            }
        )
    if declining_row:
        biggest_risks.append(
            {
                "risk_area": "Declining Product Activity",
                "customers": declining_row["customers"],
                "avg_churn_probability": declining_row["avg_churn_probability"],
                "expected_revenue_at_risk": round(float(declining_row["expected_revenue_at_risk"]), 2),
                "share_of_revenue_at_risk": declining_row["share_of_revenue_at_risk"],
                "action": RETENTION_PLAYBOOK["activity_trend"],
            }
        )
    if autorenew_off_row:
        biggest_risks.append(
            {
                "risk_area": "Auto-Renew Disabled Accounts",
                "customers": autorenew_off_row["customers"],
                "avg_churn_probability": autorenew_off_row["avg_churn_probability"],
                "expected_revenue_at_risk": round(float(autorenew_off_row["expected_revenue_at_risk"]), 2),
                "share_of_revenue_at_risk": autorenew_off_row["share_of_revenue_at_risk"],
                "action": RETENTION_PLAYBOOK["auto_renew"],
            }
        )

    profit_strat = next(
        s for s in sim["strategy_comparison"] if s["strategy"] == "highest_incremental_profit"
    )
    prob_strat = next(
        s for s in sim["strategy_comparison"] if s["strategy"] == "highest_churn_probability"
    )

    return {
        "status": "ok",
        "filters_applied": args.filters.summary_dict(),
        "customers_analyzed": rev_tier["customers_analyzed"],
        "kpis": {
            "active_customers": rev_tier["customers_analyzed"],
            "book_observed_churn_rate": round(float(st.frame["churn"].mean()), 4),
            "avg_predicted_churn_probability": rev_tier["avg_churn_probability"],
            "monthly_recurring_revenue": rev_tier["monthly_recurring_revenue"],
            "annual_recurring_revenue": rev_tier["total_horizon_revenue"],
            "expected_annual_revenue_at_risk": rev_tier["total_expected_revenue_at_risk"],
            "high_risk_customers": rev_tier["high_risk_customers"],
            "high_risk_revenue_at_risk": rev_tier["high_risk_expected_revenue_at_risk"],
        },
        "tier_exposure": rev_tier["breakdown"],
        "three_biggest_retention_risks": biggest_risks,
        "high_risk_shap_drivers": top_drivers,
        "recommended_strategy_summary": profit_strat,
        "probability_strategy_comparison": {
            "profit_uplift_vs_pure_probability": round(
                float(profit_strat["expected_incremental_profit"] - prob_strat["expected_incremental_profit"]), 2
            ),
            "negative_ev_avoided": int(prob_strat["negative_profit_customers_selected"]),
        },
        "effectiveness_downside_20pct": sim["effectiveness_shock_20pct_relative"],
        "model_test_ap": round(float(st.summary.get("test_average_precision", 0.0)), 4),
    }


TOOL_REGISTRY: dict[str, tuple[Any, type[BaseModel]]] = {
    "get_customer_profile": (get_customer_profile, CustomerIdArgs),
    "get_customer_churn_prediction": (get_customer_churn_prediction, CustomerPredictionArgs),
    "get_customer_churn_drivers": (get_customer_churn_drivers, CustomerDriversArgs),
    "get_segment_analysis": (get_segment_analysis, SegmentAnalysisArgs),
    "compare_customer_segments": (compare_customer_segments, CompareSegmentsArgs),
    "get_revenue_at_risk": (get_revenue_at_risk, RevenueAtRiskArgs),
    "get_high_risk_customers": (get_high_risk_customers, HighRiskCustomersArgs),
    "get_retention_priorities": (get_retention_priorities, RetentionPrioritiesArgs),
    "simulate_retention_strategy": (simulate_retention_strategy, SimulateStrategyArgs),
    "get_model_performance": (get_model_performance, ModelPerformanceArgs),
    "generate_executive_summary": (generate_executive_summary, ExecutiveSummaryArgs),
}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "get_customer_profile": "Retrieve subscription, engagement, billing, and support attributes for a single customer ID.",
    "get_customer_churn_prediction": "Get calibrated snapshot churn probability, annualized revenue exposure, and single-account offer ROI.",
    "get_customer_churn_drivers": "Get exact SHAP feature attributions explaining why a customer has higher or lower churn risk.",
    "get_segment_analysis": "Analyze customer count, observed churn, predicted churn rate, revenue exposure, and SHAP drivers for a filtered segment.",
    "compare_customer_segments": "Compare two or more named customer segments side by side on churn rate, ARPU, and revenue at risk.",
    "get_revenue_at_risk": "Calculate total expected revenue at risk and break down exposure across a grouping attribute.",
    "get_high_risk_customers": "Retrieve the top N customers ranked by expected revenue at risk, churn probability, or incremental profit.",
    "get_retention_priorities": "Allocate a retention budget under a targeting strategy (uniform or segment-level economics) and return prioritized accounts.",
    "simulate_retention_strategy": "Simulate and compare all three ML targeting strategies, non-ML most-expensive customer baselines, strategy equivalence, budget scaling, and sensitivity.",
    "get_model_performance": "Return validated holdout model performance, calibration Brier scores, model comparison, and limitations.",
    "generate_executive_summary": "Generate an executive briefing covering base KPIs, the 3 biggest retention risks, and recommended budget strategy.",
}


_VALID_SEGMENT_TIERS = ("Basic", "Standard", "Premium", "Enterprise")


def _normalize_tool_schema(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    # Title: Normalize Pydantic JSON schema for OpenAI and Gemini function calling
    # Explanation: Inline $defs/$ref, unwrap nullable anyOf, and strip unsupported schema keywords.
    if "$ref" in node:
        ref_key = str(node["$ref"]).split("/")[-1]
        resolved = dict(defs.get(ref_key, {}))
        if "description" in node and "description" not in resolved:
            resolved["description"] = node["description"]
        return _normalize_tool_schema(resolved, defs)

    if "anyOf" in node:
        non_null = [branch for branch in node["anyOf"] if branch.get("type") != "null"]
        chosen = (
            next((b for b in non_null if b.get("type") == "string"), non_null[0])
            if non_null
            else {"type": "string"}
        )
        merged = dict(chosen)
        if "description" in node and "description" not in merged:
            merged["description"] = node["description"]
        return _normalize_tool_schema(merged, defs)

    cleaned: dict[str, Any] = {}
    for key, val in node.items():
        if key in {"$defs", "additionalProperties", "title", "default"}:
            continue
        if key == "exclusiveMinimum":
            cleaned["minimum"] = 0.01 if float(val) <= 0.0 else float(val)
            continue
        if key == "exclusiveMaximum":
            cleaned["maximum"] = float(val)
            continue
        if key == "properties" and isinstance(val, dict):
            cleaned["properties"] = {
                prop_name: _normalize_tool_schema(prop_schema, defs)
                for prop_name, prop_schema in val.items()
            }
            continue
        if key == "items" and isinstance(val, dict):
            cleaned["items"] = _normalize_tool_schema(val, defs)
            continue
        cleaned[key] = val

    if node.get("type") == "object":
        cleaned["type"] = "object"
        add_props = node.get("additionalProperties")
        if "properties" not in cleaned and isinstance(add_props, dict):
            val_schema = _normalize_tool_schema(add_props, defs)
            cleaned["properties"] = {tier: dict(val_schema) for tier in _VALID_SEGMENT_TIERS}
        elif "properties" not in cleaned:
            cleaned["properties"] = {}

    return cleaned


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    # Title: Export OpenAI- and Gemini-compatible JSON schemas for all approved tools
    # Explanation: Restrict the LLM exclusively to validated Python analytical functions.
    schemas = []
    for name, (_fn, model_cls) in TOOL_REGISTRY.items():
        raw_schema = model_cls.model_json_schema()
        defs = raw_schema.get("$defs", {})
        clean_params = _normalize_tool_schema(raw_schema, defs)
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": TOOL_DESCRIPTIONS[name],
                    "parameters": clean_params,
                },
            }
        )
    return schemas


def execute_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    store: AnalyticsStore | None = None,
) -> dict[str, Any]:
    # Title: Validate arguments and execute an approved analytical tool
    # Explanation: Block unapproved tool names and catch validation errors cleanly.
    if name not in TOOL_REGISTRY:
        return {
            "status": "error",
            "error_type": "unapproved_tool",
            "message": f"Tool '{name}' is not in the approved RevenueIQ tool registry.",
            "customers_analyzed": 0,
        }
    fn, model_cls = TOOL_REGISTRY[name]
    try:
        validated = model_cls(**(arguments or {}))
        kwargs = {
            field_name: getattr(validated, field_name)
            for field_name in model_cls.model_fields
        }
        return fn(**kwargs, store=store)
    except ValidationError as exc:
        return {
            "status": "error",
            "error_type": "validation_error",
            "tool": name,
            "message": str(exc),
            "customers_analyzed": 0,
        }
    except Exception as exc:  # pragma: no cover
        return {
            "status": "error",
            "error_type": "execution_error",
            "tool": name,
            "message": str(exc),
            "customers_analyzed": 0,
        }


__all__ = [
    "METRIC_DEFINITIONS",
    "STRATEGY_LABELS",
    "TOOL_DESCRIPTIONS",
    "TOOL_REGISTRY",
    "compare_customer_segments",
    "execute_tool",
    "generate_executive_summary",
    "get_customer_churn_drivers",
    "get_customer_churn_prediction",
    "get_customer_profile",
    "get_high_risk_customers",
    "get_model_performance",
    "get_openai_tool_schemas",
    "get_retention_priorities",
    "get_revenue_at_risk",
    "get_segment_analysis",
    "simulate_retention_strategy",
]
