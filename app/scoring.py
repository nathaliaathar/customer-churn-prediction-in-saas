import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from joblib import load

sys.path.append(str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.config import FINAL_MODEL, TREATED_DATA  # noqa: E402

TARGET = "churn"
ID_COLUMN = "customer_id"
DEFAULT_CAPACITY = 10_000

FEATURE_GROUPS = {
    "Customer profile": [
        "tenure_months",
        "contract_type",
        "subscription_tier",
        "signup_date",
        "country",
        "age",
        "gender",
    ],
    "Routine": [
        "last_login_days_ago",
        "logins_per_month",
        "avg_session_duration_min",
        "feature_usage_score",
        "activity_trend",
        "primary_device",
        "has_downloaded_content",
    ],
    "Payment": [
        "monthly_charges",
        "total_revenue",
        "discount_percentage",
        "payment_method",
        "payment_failures_count",
        "auto_renew",
    ],
    "Incentives and satisfaction": [
        "csat_score",
        "nps_score",
        "product_feedback_score",
        "survey_feedback_sentiment",
        "survey_completed",
        "support_tickets_opened",
        "unresolved_tickets",
        "complaints_filed",
        "avg_resolution_time_hours",
        "cancellation_page_visits",
        "email_open_rate_pct",
        "email_click_rate_pct",
        "emails_sent_last_30d",
        "promotional_opt_in",
        "referrals_made",
    ],
}

LABELS = {
    "signup_date": "Signup date",
    "age": "Age",
    "gender": "Gender",
    "country": "Country",
    "tenure_months": "Months on the plan",
    "contract_type": "Contract",
    "logins_per_month": "Logins per month",
    "last_login_days_ago": "Last login",
    "avg_session_duration_min": "Average session",
    "feature_usage_score": "Feature usage",
    "activity_trend": "Activity trend",
    "primary_device": "Main device",
    "has_downloaded_content": "Uses offline downloads",
    "subscription_tier": "Plan",
    "monthly_charges": "Monthly charges",
    "discount_percentage": "Discount",
    "total_revenue": "Lifetime revenue",
    "payment_method": "Payment method",
    "payment_failures_count": "Failed payments",
    "auto_renew": "Auto-renew",
    "support_tickets_opened": "Support tickets",
    "avg_resolution_time_hours": "Ticket resolution time",
    "unresolved_tickets": "Unresolved tickets",
    "complaints_filed": "Complaints filed",
    "csat_score": "Satisfaction (CSAT)",
    "emails_sent_last_30d": "Emails sent (30 days)",
    "email_open_rate_pct": "Email open rate",
    "email_click_rate_pct": "Email click rate",
    "nps_score": "NPS",
    "survey_completed": "Survey completed",
    "survey_feedback_sentiment": "Survey sentiment",
    "product_feedback_score": "Product rating",
    "cancellation_page_visits": "Cancellation page visits",
    "promotional_opt_in": "Promotions opt-in",
    "referrals_made": "Referrals made",
}

FORMATS = {
    "age": "{:.0f} years",
    "tenure_months": "{:.0f} months",
    "logins_per_month": "{:.0f} per month",
    "last_login_days_ago": "{:.0f} days ago",
    "avg_session_duration_min": "{:.0f} min",
    "feature_usage_score": "{:.0f} / 100",
    "monthly_charges": "${:,.2f}",
    "discount_percentage": "{:.0f}%",
    "total_revenue": "${:,.0f}",
    "payment_failures_count": "{:.0f}",
    "support_tickets_opened": "{:.0f}",
    "avg_resolution_time_hours": "{:.0f} h",
    "unresolved_tickets": "{:.0f}",
    "complaints_filed": "{:.0f}",
    "csat_score": "{:.1f} / 5",
    "emails_sent_last_30d": "{:.0f}",
    "email_open_rate_pct": "{:.0f}%",
    "email_click_rate_pct": "{:.0f}%",
    "nps_score": "{:.0f} / 10",
    "product_feedback_score": "{:.1f} / 5",
    "cancellation_page_visits": "{:.0f}",
    "referrals_made": "{:.0f}",
}

BINARY_COLUMNS = [
    "has_downloaded_content",
    "auto_renew",
    "survey_completed",
    "promotional_opt_in",
]

PLAYBOOKS = [
    ("cancellation_page_visits", lambda d: d["cancellation_page_visits"] >= 1,
     "Save offer", "Offer a pause, a cheaper plan, or a call before they cancel."),
    ("last_login_days_ago", lambda d: d["last_login_days_ago"] >= 14,
     "Re-engage", "Send an in-app message or a product tip to bring them back."),
    ("activity_trend", lambda d: d["activity_trend"] == "Declining",
     "Re-engage", "Usage is falling. Share a use case that fits their account."),
    ("payment_failures_count", lambda d: d["payment_failures_count"] >= 1,
     "Fix billing", "Retry the payment and ask for an updated card."),
    ("auto_renew", lambda d: d["auto_renew"] == 0,
     "Turn on auto-renew", "Offer a small perk for switching auto-renew on."),
    ("unresolved_tickets", lambda d: d["unresolved_tickets"] >= 1,
     "Escalate support", "Close the open tickets before the customer gives up."),
    ("complaints_filed", lambda d: d["complaints_filed"] >= 1,
     "Escalate support", "Have a senior agent follow up on the complaint."),
    ("survey_feedback_sentiment", lambda d: d["survey_feedback_sentiment"] == "Very Negative",
     "Close the feedback loop", "Call back about the very negative survey answer."),
    ("csat_score", lambda d: d["csat_score"] <= 3,
     "Follow up on satisfaction", "Reach out after the low satisfaction rating."),
    ("feature_usage_score", lambda d: d["feature_usage_score"] < 16,
     "Drive feature adoption", "Guide them to the features they are not using yet."),
    ("email_open_rate_pct", lambda d: d["email_open_rate_pct"] < 30,
     "Switch channel", "They rarely open emails. Reach them in the app instead."),
    ("tenure_months", lambda d: d["tenure_months"] <= 6,
     "Onboarding", "Run the first-months onboarding sequence."),
    ("contract_type", lambda d: d["contract_type"] == "Monthly",
     "Offer a longer plan", "Suggest a quarterly or annual plan with a small discount."),
]

DEFAULT_PLAYBOOK = ("Keep warm", "No strong risk signal. Keep the regular check-ins.")


@st.cache_resource
def load_model():
    return load(FINAL_MODEL)


@st.cache_data
def load_customers():
    return pd.read_parquet(TREATED_DATA)


def model_inputs(df):
    return df[list(load_model()["preprocessor"].feature_names_in_)]


def correct_probability(proba_raw, beta):
    return beta * proba_raw / (beta * proba_raw - proba_raw + 1)


def format_value(column, value):
    if column in BINARY_COLUMNS:
        return "Yes" if value == 1 else "No"
    if column == "nps_score" and pd.isna(value):
        return "No response"
    if column in FORMATS:
        return FORMATS[column].format(value)
    return str(value)


def _to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


@st.cache_resource
def model_terms():
    model = load_model()
    raw_columns = list(model["preprocessor"].feature_names_in_)
    raw_names = []
    for name in model["preprocessor"].get_feature_names_out():
        encoded = name.split("__", 1)[1]
        if encoded in raw_columns:
            raw_names.append(encoded)
        else:
            matches = [c for c in raw_columns if encoded.startswith(c + "_")]
            raw_names.append(max(matches, key=len))
    coefficients = model["classifier"].coef_[0]
    weight = pd.Series(np.abs(coefficients), index=raw_names).groupby(level=0).sum()
    unused = {c for c in raw_columns if weight.get(c, 0) == 0}
    return raw_names, coefficients, unused


@st.cache_data
def reference_point():
    model = load_model()
    transformed = _to_dense(model["preprocessor"].transform(model_inputs(load_customers())))
    return transformed.mean(axis=0)


def driver_effects(rows):
    """Each raw column's push on the log-odds, compared with the average customer."""
    model = load_model()
    raw_names, coefficients, _ = model_terms()
    transformed = _to_dense(model["preprocessor"].transform(model_inputs(rows)))
    effects = (transformed - reference_point()) * coefficients
    effects = pd.DataFrame(effects, columns=raw_names, index=rows.index)
    return effects.T.groupby(level=0).sum().T


def recommend_playbooks(rows, effects):
    """Triggered playbooks, ordered by how much their column raises the risk."""
    recommendations = []
    for _, row in rows.iterrows():
        triggered = {}
        for column, rule, name, action in PLAYBOOKS:
            if rule(row):
                strength = effects.at[row.name, column]
                if name not in triggered or strength > triggered[name][0]:
                    triggered[name] = (strength, action)
        ordered = sorted(triggered.items(), key=lambda item: -item[1][0])
        recommendations.append([(name, action) for name, (_, action) in ordered] or [DEFAULT_PLAYBOOK])
    return recommendations


def _top_playbook(df, effects):
    best_strength = np.full(len(df), -np.inf)
    best_name = np.full(len(df), DEFAULT_PLAYBOOK[0], dtype=object)
    for column, rule, name, _ in PLAYBOOKS:
        strength = np.where(rule(df).to_numpy(), effects[column].to_numpy(), -np.inf)
        better = strength > best_strength
        best_strength = np.where(better, strength, best_strength)
        best_name = np.where(better, name, best_name)
    return best_name


@st.cache_data
def score_customers():
    model = load_model()
    df = load_customers()
    churn_rate = df[TARGET].mean()
    beta = churn_rate / (1 - churn_rate)

    scored = df.copy()
    scored["proba_raw"] = model.predict_proba(model_inputs(df))[:, 1]
    scored["churn_probability"] = correct_probability(scored["proba_raw"], beta)
    scored["risk_rank"] = scored["proba_raw"].rank(ascending=False, method="first").astype(int)
    scored["risk_score"] = (scored["proba_raw"].rank(pct=True) * 100).round().astype(int)

    effects = driver_effects(df)
    top_column = effects.idxmax(axis=1)
    scored["top_driver"] = np.where(
        effects.max(axis=1) > 0, top_column.map(LABELS), "No strong risk signal"
    )
    scored["playbook"] = _top_playbook(df, effects)
    scored["tenure_bucket"] = pd.cut(
        df["tenure_months"],
        [0, 6, 12, 24, 36, 60],
        labels=["0-6 months", "7-12 months", "13-24 months", "25-36 months", "37+ months"],
    )
    return scored, beta, churn_rate


def assign_tiers(scored, capacity):
    return pd.Series(
        np.select(
            [scored["risk_rank"] <= capacity, scored["risk_rank"] <= 3 * capacity],
            ["High", "Medium"],
            "Low",
        ),
        index=scored.index,
    )


@st.cache_data
def typical_retained():
    df = load_customers()
    return df[df[TARGET] == 0].median(numeric_only=True)


def score_row(row, beta):
    """Raw and corrected churn probability for one edited customer."""
    proba_raw = load_model().predict_proba(model_inputs(row))[:, 1][0]
    return proba_raw, correct_probability(proba_raw, beta)
