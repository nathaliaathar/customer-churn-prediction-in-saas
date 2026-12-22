# Title: Define Pydantic schemas for tools, financials, and copilot responses
# Explanation: Enforce strict parameter validation and consistent structured outputs across UI and LLM tools.

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.copilot.config import (
    DEFAULT_BUDGET,
    DEFAULT_CAPACITY_FRACTION,
    DEFAULT_CONTRIBUTION_MARGIN_RATE,
    DEFAULT_HORIZON_MONTHS,
    DEFAULT_INTERVENTION_EFFECTIVENESS,
    DEFAULT_OFFER_COST,
)

CohortScope = Literal["active", "all", "churned", "validation", "test", "train"]
StrategyName = Literal[
    "highest_incremental_profit",
    "highest_revenue_at_risk",
    "highest_churn_probability",
]
GroupByColumn = Literal[
    "subscription_tier",
    "contract_type",
    "activity_trend",
    "country",
    "payment_method",
    "survey_feedback_sentiment",
    "primary_device",
    "auto_renew",
    "risk_tier",
]

VALID_TIERS = {"Basic", "Standard", "Premium", "Enterprise"}
VALID_CONTRACTS = {"Monthly", "Quarterly", "Annual"}
VALID_TRENDS = {"Declining", "Stable", "Increasing"}
VALID_COUNTRIES = {"Australia", "Canada", "Germany", "India", "United Kingdom", "United States"}
VALID_PAYMENTS = {"Credit Card", "Debit Card", "Direct Debit", "PayPal", "UPI / NetBanking"}
VALID_SENTIMENTS = {"Very Negative", "Negative", "Neutral", "Positive", "Very Positive", "No Response"}
VALID_DEVICES = {"Desktop", "Mobile", "Tablet", "Multi-Device"}
VALID_RISK_TIERS = {"High", "Medium", "Low"}


def _as_list(value: Any) -> list[str] | None:
    # Title: Normalize single strings into a list
    # Explanation: Let callers pass either one category string or a list of categories.
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return list(value)


class SegmentFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subscription_tier: list[str] | None = Field(default=None, description="Filter by plan tier(s): Basic, Standard, Premium, Enterprise.")
    contract_type: list[str] | None = Field(default=None, description="Filter by contract(s): Monthly, Quarterly, Annual.")
    activity_trend: list[str] | None = Field(default=None, description="Filter by activity trend(s): Declining, Stable, Increasing.")
    country: list[str] | None = Field(default=None, description="Filter by country.")
    payment_method: list[str] | None = Field(default=None, description="Filter by payment method.")
    survey_feedback_sentiment: list[str] | None = Field(default=None, description="Filter by survey sentiment.")
    primary_device: list[str] | None = Field(default=None, description="Filter by primary device.")
    risk_tier: list[str] | None = Field(default=None, description="Filter by predicted risk tier: High, Medium, Low.")
    auto_renew: int | None = Field(default=None, description="Filter by auto_renew: 1 (enabled) or 0 (disabled).")
    min_tenure_months: float | None = Field(default=None, ge=0, description="Minimum tenure in months.")
    max_tenure_months: float | None = Field(default=None, ge=0, description="Maximum tenure in months.")
    min_monthly_charges: float | None = Field(default=None, ge=0, description="Minimum monthly bill ($).")
    max_monthly_charges: float | None = Field(default=None, ge=0, description="Maximum monthly bill ($).")
    min_churn_probability: float | None = Field(default=None, ge=0.0, le=1.0, description="Minimum predicted churn probability.")
    max_churn_probability: float | None = Field(default=None, ge=0.0, le=1.0, description="Maximum predicted churn probability.")
    min_payment_failures: int | None = Field(default=None, ge=0, description="Minimum failed payment count.")
    min_unresolved_tickets: int | None = Field(default=None, ge=0, description="Minimum unresolved support tickets.")
    min_cancellation_visits: int | None = Field(default=None, ge=0, description="Minimum cancellation-page visits.")
    scope: CohortScope = Field(default="active", description="Customer cohort scope: active (churn=0), all, churned, validation, test, or train.")

    @field_validator(
        "subscription_tier",
        "contract_type",
        "activity_trend",
        "country",
        "payment_method",
        "survey_feedback_sentiment",
        "primary_device",
        "risk_tier",
        mode="before",
    )
    @classmethod
    def normalize_lists(cls, value: Any) -> list[str] | None:
        # Title: Coerce scalar category inputs to lists
        # Explanation: Accept both single string filters and list filters from tool calls.
        return _as_list(value)

    @field_validator("subscription_tier")
    @classmethod
    def check_tiers(cls, value: list[str] | None) -> list[str] | None:
        # Title: Validate subscription tier names
        # Explanation: Reject unknown tiers early instead of silently returning zero rows.
        if value and (bad := set(value) - VALID_TIERS):
            raise ValueError(f"Unsupported subscription_tier {sorted(bad)}. Valid: {sorted(VALID_TIERS)}")
        return value

    @field_validator("contract_type")
    @classmethod
    def check_contracts(cls, value: list[str] | None) -> list[str] | None:
        # Title: Validate contract terms
        # Explanation: Ensure contract filters match dataset categories.
        if value and (bad := set(value) - VALID_CONTRACTS):
            raise ValueError(f"Unsupported contract_type {sorted(bad)}. Valid: {sorted(VALID_CONTRACTS)}")
        return value

    @field_validator("activity_trend")
    @classmethod
    def check_trends(cls, value: list[str] | None) -> list[str] | None:
        # Title: Validate activity trend values
        # Explanation: Restrict activity_trend to Declining, Stable, or Increasing.
        if value and (bad := set(value) - VALID_TRENDS):
            raise ValueError(f"Unsupported activity_trend {sorted(bad)}. Valid: {sorted(VALID_TRENDS)}")
        return value

    @field_validator("country")
    @classmethod
    def check_countries(cls, value: list[str] | None) -> list[str] | None:
        # Title: Validate country names
        # Explanation: Reject countries not present in the SaaS customer dataset.
        if value and (bad := set(value) - VALID_COUNTRIES):
            raise ValueError(f"Unsupported country {sorted(bad)}. Valid: {sorted(VALID_COUNTRIES)}")
        return value

    @field_validator("payment_method")
    @classmethod
    def check_payments(cls, value: list[str] | None) -> list[str] | None:
        # Title: Validate payment methods
        # Explanation: Restrict payment_method to the five recorded billing methods.
        if value and (bad := set(value) - VALID_PAYMENTS):
            raise ValueError(f"Unsupported payment_method {sorted(bad)}. Valid: {sorted(VALID_PAYMENTS)}")
        return value

    @field_validator("survey_feedback_sentiment")
    @classmethod
    def check_sentiments(cls, value: list[str] | None) -> list[str] | None:
        # Title: Validate survey sentiment categories
        # Explanation: Ensure sentiment filters match recorded survey values.
        if value and (bad := set(value) - VALID_SENTIMENTS):
            raise ValueError(f"Unsupported survey_feedback_sentiment {sorted(bad)}. Valid: {sorted(VALID_SENTIMENTS)}")
        return value

    @field_validator("primary_device")
    @classmethod
    def check_devices(cls, value: list[str] | None) -> list[str] | None:
        # Title: Validate primary device values
        # Explanation: Restrict primary_device to Desktop, Mobile, Tablet, or Multi-Device.
        if value and (bad := set(value) - VALID_DEVICES):
            raise ValueError(f"Unsupported primary_device {sorted(bad)}. Valid: {sorted(VALID_DEVICES)}")
        return value

    @field_validator("risk_tier")
    @classmethod
    def check_risk_tiers(cls, value: list[str] | None) -> list[str] | None:
        # Title: Validate predicted risk tier labels
        # Explanation: Ensure risk_tier is High, Medium, or Low.
        if value and (bad := set(value) - VALID_RISK_TIERS):
            raise ValueError(f"Unsupported risk_tier {sorted(bad)}. Valid: {sorted(VALID_RISK_TIERS)}")
        return value

    @field_validator("auto_renew")
    @classmethod
    def check_auto_renew(cls, value: int | None) -> int | None:
        # Title: Validate binary auto-renew flag
        # Explanation: Accept only 0 or 1 for auto_renew filtering.
        if value is not None and value not in (0, 1):
            raise ValueError("auto_renew must be 0 or 1.")
        return value

    @model_validator(mode="after")
    def check_ranges(self) -> "SegmentFilters":
        # Title: Check min/max numeric filter ordering
        # Explanation: Catch inverted bounds before filtering customer records.
        if self.min_tenure_months is not None and self.max_tenure_months is not None:
            if self.min_tenure_months > self.max_tenure_months:
                raise ValueError("min_tenure_months cannot exceed max_tenure_months.")
        if self.min_monthly_charges is not None and self.max_monthly_charges is not None:
            if self.min_monthly_charges > self.max_monthly_charges:
                raise ValueError("min_monthly_charges cannot exceed max_monthly_charges.")
        if self.min_churn_probability is not None and self.max_churn_probability is not None:
            if self.min_churn_probability > self.max_churn_probability:
                raise ValueError("min_churn_probability cannot exceed max_churn_probability.")
        return self

    def summary_dict(self) -> dict[str, Any]:
        # Title: Export active filter fields
        # Explanation: Keep audit trails concise by omitting unset filter fields.
        return {k: v for k, v in self.model_dump().items() if v is not None}


class NamedSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=80, description="Human-readable label for this segment.")
    filters: SegmentFilters = Field(default_factory=SegmentFilters)


class SegmentUnitEconomics(BaseModel):
    # Title: Configure hypothetical unit economics for one subscription tier
    # Explanation: Allow advanced scenario simulations with segment-specific margins, costs, and effectiveness.
    model_config = ConfigDict(extra="forbid")

    contribution_margin_rate: float = Field(
        default=DEFAULT_CONTRIBUTION_MARGIN_RATE,
        gt=0.0,
        le=1.0,
        description="Hypothetical contribution margin share for this tier (0 < rate <= 1).",
    )
    offer_cost: float = Field(
        default=DEFAULT_OFFER_COST,
        ge=0.0,
        le=10_000.0,
        description="Hypothetical intervention cost ($) per targeted customer in this tier.",
    )
    intervention_effectiveness: float = Field(
        default=DEFAULT_INTERVENTION_EFFECTIVENESS,
        ge=0.0,
        le=1.0,
        description="Assumed relative churn-risk reduction for this tier (scenario input, not observed uplift).",
    )


class FinancialAssumptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    budget: float = Field(default=DEFAULT_BUDGET, ge=0.0, le=10_000_000.0)
    offer_cost: float = Field(default=DEFAULT_OFFER_COST, ge=0.0, le=10_000.0)
    intervention_effectiveness: float = Field(default=DEFAULT_INTERVENTION_EFFECTIVENESS, ge=0.0, le=1.0)
    contribution_margin_rate: float = Field(default=DEFAULT_CONTRIBUTION_MARGIN_RATE, gt=0.0, le=1.0)
    horizon_months: int = Field(default=DEFAULT_HORIZON_MONTHS, ge=1, le=60)
    max_capacity_fraction: float = Field(default=DEFAULT_CAPACITY_FRACTION, gt=0.0, le=1.0)
    segment_overrides: dict[str, SegmentUnitEconomics] | None = Field(
        default=None,
        description="Optional tier-level unit economics keyed by Basic, Standard, Premium, or Enterprise.",
    )

    @field_validator("segment_overrides")
    @classmethod
    def check_override_tiers(
        cls, value: dict[str, SegmentUnitEconomics] | None
    ) -> dict[str, SegmentUnitEconomics] | None:
        # Title: Validate subscription tier keys in segment overrides
        # Explanation: Ensure overrides reference only Basic, Standard, Premium, or Enterprise tiers.
        if value and (bad := set(value) - VALID_TIERS):
            raise ValueError(f"Unsupported segment_overrides tier(s) {sorted(bad)}. Valid: {sorted(VALID_TIERS)}")
        return value

    @property
    def has_segment_overrides(self) -> bool:
        # Title: Check whether heterogeneous segment economics are active
        # Explanation: Distinguish advanced tier-specific scenarios from uniform baseline assumptions.
        return bool(self.segment_overrides)


class CopilotKPI(BaseModel):
    # Title: Represent one executive metric card inside a copilot answer
    # Explanation: Carry grounded label, formatted value, and context subtitle for UI rendering.
    model_config = ConfigDict(extra="forbid")

    label: str
    value: str
    subtext: str
    negative: bool = False


class AuditTrail(BaseModel):
    mode: Literal["llm_tool_calling", "deterministic_copilot", "guardrail_refusal"]
    model_name: str
    tools_used: list[dict[str, Any]] = Field(default_factory=list)
    filters_applied: dict[str, Any] = Field(default_factory=dict)
    customers_analyzed: int = 0
    metric_definitions: dict[str, str] = Field(default_factory=dict)
    financial_assumptions: dict[str, Any] = Field(default_factory=dict)
    intent: str | None = None
    interpreted_question: str | None = None


class CopilotResponse(BaseModel):
    answer_markdown: str
    audit: AuditTrail
    charts: list[dict[str, Any]] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    raw_tool_outputs: list[dict[str, Any]] = Field(default_factory=list)
    executive_recommendation: str = ""
    kpis: list[CopilotKPI] = Field(default_factory=list)
    implications_markdown: str = ""
    actions_markdown: str = ""
    details_markdown: str = ""
