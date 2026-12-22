# Title: Export public RevenueIQ copilot interfaces
# Explanation: Provide clean imports for analytical tools, financial modeling, store, and conversational agent.

from src.copilot.agent import RevenueIQAgent
from src.copilot.config import APP_TITLE, COPILOT_NAME
from src.copilot.schemas import AuditTrail, CopilotResponse, FinancialAssumptions, NamedSegment, SegmentFilters
from src.copilot.store import AnalyticsStore, get_store, normalize_customer_id
from src.copilot.tools import (
    TOOL_DESCRIPTIONS,
    TOOL_REGISTRY,
    compare_customer_segments,
    execute_tool,
    generate_executive_summary,
    get_customer_churn_drivers,
    get_customer_churn_prediction,
    get_customer_profile,
    get_high_risk_customers,
    get_model_performance,
    get_openai_tool_schemas,
    get_retention_priorities,
    get_revenue_at_risk,
    get_segment_analysis,
    simulate_retention_strategy,
)

__all__ = [
    "APP_TITLE",
    "COPILOT_NAME",
    "AnalyticsStore",
    "AuditTrail",
    "CopilotResponse",
    "FinancialAssumptions",
    "NamedSegment",
    "RevenueIQAgent",
    "SegmentFilters",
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
    "get_store",
    "normalize_customer_id",
    "simulate_retention_strategy",
]
