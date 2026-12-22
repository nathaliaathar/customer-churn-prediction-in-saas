# Title: Configure RevenueIQ settings, logging, and business playbooks
# Explanation: Centralize financial defaults, feature labels, and retention actions; no API keys required.

from __future__ import annotations

import logging
import os

from src.config import MODELS_DIR, PROJECT_DIR, RAW_DATA, REPORTS_DIR

APP_TITLE = "RevenueIQ — Revenue & Retention Intelligence"
COPILOT_NAME = "Intelligent Analytics Copilot"
COPILOT_ENGINE = "revenueiq-deterministic-v2"
DECISION_DIR = REPORTS_DIR / "decision"
EVALUATION_DIR = REPORTS_DIR / "evaluation"
PIPELINE_PATH = MODELS_DIR / "retention_pipeline.joblib"

DEFAULT_HORIZON_MONTHS = 12
DEFAULT_OFFER_COST = 20.0
DEFAULT_INTERVENTION_EFFECTIVENESS = 0.40
DEFAULT_CONTRIBUTION_MARGIN_RATE = 0.70
DEFAULT_BUDGET = 10_000.0
DEFAULT_CAPACITY_FRACTION = 0.50

HIGH_RISK_THRESHOLD = 0.10
MEDIUM_RISK_THRESHOLD = 0.05

FEATURE_LABELS: dict[str, str] = {
    "tenure_months": "Customer tenure (months)",
    "cancellation_page_visits": "Cancellation-page visits",
    "last_login_days_ago": "Days since last login",
    "feature_usage_score": "Product feature usage score",
    "email_open_rate_pct": "Email open rate (%)",
    "email_click_rate_pct": "Email click rate (%)",
    "emails_sent_last_30d": "Emails sent (last 30d)",
    "payment_failures_count": "Failed payment count",
    "csat_score": "CSAT score (1-5)",
    "nps_score": "NPS score (1-10)",
    "product_feedback_score": "Product feedback score (1-5)",
    "contract_type": "Contract term",
    "activity_trend": "Recent activity trend",
    "unresolved_tickets": "Unresolved support tickets",
    "complaints_filed": "Formal complaints filed",
    "support_tickets_opened": "Support tickets opened",
    "avg_resolution_time_hours": "Avg ticket resolution time (h)",
    "auto_renew": "Auto-renew enabled",
    "survey_feedback_sentiment": "Survey feedback sentiment",
    "survey_completed": "Survey completed",
    "subscription_tier": "Subscription tier",
    "monthly_charges": "Monthly recurring charge ($)",
    "discount_percentage": "Discount percentage (%)",
    "payment_method": "Payment method",
    "country": "Country",
    "primary_device": "Primary device",
    "has_downloaded_content": "Downloaded content",
    "promotional_opt_in": "Promotional opt-in",
    "referrals_made": "Referrals made",
    "logins_per_month": "Logins per month",
    "avg_session_duration_min": "Avg session duration (min)",
    "age": "Customer age",
    "gender": "Gender",
}

NON_ACTIONABLE_FEATURES = {"age", "gender", "country", "primary_device", "survey_completed"}

RETENTION_PLAYBOOK: dict[str, str] = {
    "tenure_months": "Enroll in structured 30/60/90-day onboarding milestones before the next renewal cycle.",
    "cancellation_page_visits": "Trigger an immediate in-app save flow (plan pause, right-sizing, or CS outreach).",
    "last_login_days_ago": "Launch a re-engagement workflow highlighting unused workflow value, escalated to CS if inactive 14+ days.",
    "feature_usage_score": "Schedule guided product adoption nudges and targeted walkthroughs on sticky core features.",
    "email_open_rate_pct": "Shift outreach from email to in-app notifications or direct CSM contact due to email fatigue.",
    "email_click_rate_pct": "Replace broadcast emails with personalized usage-triggered alerts.",
    "payment_failures_count": "Activate involuntary-churn recovery: smart dunning retries, card updater, and backup payment prompts.",
    "csat_score": "Escalate to Customer Success for a service-recovery call and root-cause follow-up.",
    "nps_score": "Run closed-loop detractor outreach within 48 hours to address product or support friction.",
    "product_feedback_score": "Connect the account with product specialists and share relevant roadmap fixes.",
    "contract_type": "Offer an annual or quarterly term-upgrade incentive to reduce monthly renewal exposure.",
    "activity_trend": "Intervene early on declining usage with a proactive CSM health check.",
    "unresolved_tickets": "Fast-track open support tickets to senior engineering/support before pitching any renewal offer.",
    "complaints_filed": "Assign an executive sponsor to resolve logged complaints prior to commercial outreach.",
    "support_tickets_opened": "Audit recurring ticket themes and provide targeted enablement to eliminate repeat friction.",
    "avg_resolution_time_hours": "Prioritize ticket routing SLA to cut resolution delays.",
    "auto_renew": "Offer a small billing incentive or frictionless one-click enrollment into auto-renew.",
    "survey_feedback_sentiment": "Perform personal CSM follow-up addressing negative survey commentary.",
    "subscription_tier": "Review seat/tier utilization to right-size packaging rather than risking full cancellation.",
    "monthly_charges": "Validate perceived ROI against current plan pricing and consider a targeted loyalty credit if positive-EV.",
    "discount_percentage": "Plan a gradual discount step-down paired with value review before promo expiration.",
    "payment_method": "Encourage migration from higher-friction payment methods to automated direct debit or card auto-pay.",
    "logins_per_month": "Introduce weekly workflow digests to rebuild habitual product logins.",
    "avg_session_duration_min": "Remove UX friction in core workflows where sessions drop off early.",
}



def get_logger(name: str = "revenueiq") -> logging.Logger:
    # Title: Configure package logger
    # Explanation: Emit structured timestamped logs without duplicating handlers across Streamlit reruns.
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(os.getenv("REVENUEIQ_LOG_LEVEL", "INFO").upper())
    return logger
