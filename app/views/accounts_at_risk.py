import base64
from pathlib import Path

import streamlit as st

import importlib

import onboarding
import scoring
import ui

importlib.reload(ui)

BANNER = Path(__file__).resolve().parents[1] / "assets" / "banner.jpg"

ui.apply_style()

scored, beta, churn_rate = scoring.score_customers()

with st.sidebar:
    st.subheader("Weekly capacity")
    capacity = st.slider(
        "Accounts your team can contact this week",
        min_value=500,
        max_value=30_000,
        step=500,
        value=st.session_state.get("capacity", scoring.DEFAULT_CAPACITY),
        help="The riskiest accounts up to this number are High risk. The next twice as many are Medium.",
    )
    st.session_state["capacity"] = capacity

    st.subheader("Filters")
    tiers = st.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High"])
    contracts = st.multiselect("Contract", sorted(scored["contract_type"].unique()))
    plans = st.multiselect("Plan", ["Basic", "Standard", "Premium", "Enterprise"])
    countries = st.multiselect("Country", sorted(scored["country"].unique()))
    tenures = st.multiselect("Months on the plan", list(scored["tenure_bucket"].cat.categories))
    onboarding.sidebar("accounts")

scored = scored.assign(tier=scoring.assign_tiers(scored, capacity))
high_risk = scored[scored["tier"] == "High"]

onboarding.coach("accounts", scored, churn_rate=churn_rate)

banner = base64.b64encode(BANNER.read_bytes()).decode()
st.markdown(
    f'<img class="banner" src="data:image/jpeg;base64,{banner}" alt="Customer Churn Prediction in SaaS">'
    f'<div class="intro">{len(scored):,} customers scored. '
    "Work the list from the top: these accounts are most likely to cancel.</div>",
    unsafe_allow_html=True,
)

expected_all = scored["churn_probability"].sum()
expected_high = high_risk["churn_probability"].sum()
revenue_all = scored["monthly_charges"].sum()
revenue_high = high_risk["monthly_charges"].sum()
average_probability = high_risk["churn_probability"].mean()

kpi_columns = st.columns(4)
with kpi_columns[0]:
    ui.kpi_card(
        "High-risk accounts",
        f"{len(high_risk):,}",
        "Accounts the team can contact this week",
        share=len(high_risk) / len(scored),
        share_label="of customers",
        badge_tone="muted",
        card_tone="muted",
    )
with kpi_columns[1]:
    ui.kpi_card(
        "Monthly revenue at risk",
        f"${revenue_high:,.0f}",
        "Monthly charges of the high-risk accounts",
        share=revenue_high / revenue_all,
        share_label="of total revenue",
    )
with kpi_columns[2]:
    ui.kpi_card(
        "Expected churners in the list",
        f"{expected_high:,.0f}",
        "Sum of the churn probabilities in the list",
        share=expected_high / expected_all,
        share_label="of all churners",
    )
with kpi_columns[3]:
    ui.kpi_card(
        "Average churn probability",
        f"{average_probability:.1%}",
        f"High-risk list vs {churn_rate:.1%} for all customers",
        tone="negative" if average_probability > churn_rate else "positive",
        share=average_probability,
        share_label="chance of leaving",
        badge_tone="negative" if average_probability > churn_rate else "positive",
        card_tone="negative" if average_probability > churn_rate else "positive",
    )

st.write("")
st.markdown("#### Where the high-risk revenue is")


def revenue_by(column):
    return high_risk.groupby(column, observed=True)["monthly_charges"].sum()


def chart_card(key, figure):
    with st.container(key=f"chart-card-{key}"):
        st.plotly_chart(figure, width="stretch")


left, right = st.columns(2)
with left:
    chart_card("country", ui.vertical_bars(revenue_by("country"), "High-risk revenue by country"))
with right:
    chart_card("contract", ui.lollipop(revenue_by("contract_type"), "High-risk revenue by contract type"))

left, right = st.columns(2)
with left:
    chart_card("payment", ui.rounded_bars(revenue_by("payment_method"), "High-risk revenue by payment method"))
with right:
    chart_card("plan", ui.vertical_bars(revenue_by("subscription_tier"), "High-risk revenue by plan"))

chart_card(
    "playbooks",
    ui.lollipop(
        high_risk["playbook"].value_counts(),
        "Playbooks needed for high-risk accounts",
        text_format="{:,} accounts",
    ),
)

st.write("")

filtered = scored
filters = {
    "tier": tiers,
    "contract_type": contracts,
    "subscription_tier": plans,
    "country": countries,
    "tenure_bucket": tenures,
}
for column, selected in filters.items():
    if selected:
        filtered = filtered[filtered[column].isin(selected)]

filtered = filtered.sort_values("risk_rank")
max_rows = 1_000
table = filtered.head(max_rows)[
    [
        "customer_id",
        "churn_probability",
        "risk_score",
        "tier",
        "monthly_charges",
        "tenure_months",
        "last_login_days_ago",
        "top_driver",
        "playbook",
    ]
].reset_index(drop=True)
table["churn_probability"] = table["churn_probability"] * 100


def tier_style(tier):
    color, background, _ = ui.TIER_STYLES[tier]
    return f"color: {color}; background-color: {background}; font-weight: 600"


st.markdown("#### Risk worklist")
st.markdown(
    f'<div class="muted">{len(filtered):,} accounts match the filters. '
    f"Showing the {min(len(filtered), max_rows):,} riskiest. Select a row to open the customer.</div>",
    unsafe_allow_html=True,
)
event = st.dataframe(
    table.style.map(tier_style, subset=["tier"]),
    hide_index=True,
    width="stretch",
    height=520,
    on_select="rerun",
    selection_mode="single-row",
    key="risk_table",
    column_config={
        "customer_id": st.column_config.TextColumn("Customer"),
        "churn_probability": st.column_config.ProgressColumn(
            "Churn probability",
            format="%.1f%%",
            min_value=0,
            max_value=float(scored["churn_probability"].max() * 100),
        ),
        "risk_score": st.column_config.NumberColumn("Risk score", help="Percentile from 0 to 100. 96 means riskier than 96% of customers."),
        "tier": st.column_config.TextColumn("Tier"),
        "monthly_charges": st.column_config.NumberColumn("Monthly charges", format="$%.2f"),
        "tenure_months": st.column_config.NumberColumn(
            "Months on the plan",
            help="Stored from 1 to 60. Not calculated from the signup date, so the two can disagree.",
        ),
        "last_login_days_ago": st.column_config.NumberColumn("Last login (days)"),
        "top_driver": st.column_config.TextColumn("Top risk driver"),
        "playbook": st.column_config.TextColumn("Suggested playbook"),
    },
)
if event.selection.rows:
    st.session_state["customer_id"] = table.loc[event.selection.rows[0], "customer_id"]
    st.switch_page("views/customer_360.py")

st.caption(
    f"Churn probability is the model output corrected for undersampling (beta = {beta:.3f}), "
    "so it reads as the real chance of leaving. Scores come from the model trained on all customers: "
    "this dashboard is a demo, and the honest performance numbers are the out-of-fold results in the notebook."
)
