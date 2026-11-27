import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import onboarding
import scoring
import ui

importlib.reload(ui)

ui.apply_style()

scored, beta, churn_rate = scoring.score_customers()
capacity = st.session_state.get("capacity", scoring.DEFAULT_CAPACITY)
scored = scored.assign(tier=scoring.assign_tiers(scored, capacity))
_, _, unused_columns = scoring.model_terms()
typical = scoring.typical_retained()

default_id = (
    st.query_params.get("customer")
    or st.session_state.get("customer_id")
    or scored.sort_values("risk_rank")["customer_id"].iloc[0]
)
with st.sidebar:
    st.subheader("Find a customer")
    customer_id = st.text_input("Customer ID", value=default_id).strip().upper()
    st.markdown(
        '<div class="muted">Pick a row in Accounts at risk, or type an ID such as CUST-000001.</div>',
        unsafe_allow_html=True,
    )
    onboarding.sidebar("customer")

matches = scored.index[scored["customer_id"] == customer_id]
if len(matches) == 0:
    st.error(f"No customer with ID {customer_id}.")
    st.stop()

st.session_state["customer_id"] = customer_id
customer = scored.loc[[matches[0]]]
row = customer.iloc[0]
effects = scoring.driver_effects(customer).iloc[0]
playbooks = scoring.recommend_playbooks(customer, scoring.driver_effects(customer))[0]

onboarding.coach(
    "customer", scored, row=row, effects=effects, playbooks=playbooks, churn_rate=churn_rate,
)

ui.brand_bar(
    f"Customer {customer_id}",
    f"{row['subscription_tier']} plan · {row['contract_type']} contract · {row['country']} · "
    f"{int(row['tenure_months'])} months on the plan",
    eyebrow="Customer 360",
)

st.markdown(
    ui.badge(f"{row['tier']} risk", tier=row["tier"])
    + ui.badge(f"Risk score {row['risk_score']}", tone="neutral")
    + ui.badge(f"${row['monthly_charges']:,.2f} / month", tone="neutral")
    + ui.badge("Auto-renew on" if row["auto_renew"] == 1 else "Auto-renew off",
               tone="positive" if row["auto_renew"] == 1 else "negative"),
    unsafe_allow_html=True,
)
st.caption(
    f"Months on the plan is {int(row['tenure_months'])}. It is stored on its own, from 1 to 60 months, "
    f"and is not calculated from the signup date ({row['signup_date']}). The two can disagree."
)
st.write("")

gauge_column, why_column, playbook_column = st.columns([1, 1.3, 1])

with gauge_column:
    st.plotly_chart(
        ui.probability_gauge(row["churn_probability"], churn_rate, row["tier"]),
        width="stretch",
    )
    ratio = row["churn_probability"] / churn_rate
    tone = "negative" if ratio > 1 else "positive"
    st.markdown(
        ui.badge(f"{ratio:.1f}x the {churn_rate:.1%} average", tone=tone)
        + ui.badge(
            "Among the riskiest 1%" if row["risk_score"] >= 99 else f"Riskier than {row['risk_score']}% of customers",
            tone="neutral",
        ),
        unsafe_allow_html=True,
    )

with why_column:
    raising = effects[effects > 0].nlargest(3)
    lowering = effects[effects < 0].nsmallest(3)
    drivers = pd.concat([lowering.iloc[::-1], raising.iloc[::-1]])
    labels = [f"{scoring.LABELS[c]}: {scoring.format_value(c, row[c])}" for c in drivers.index]
    why_figure = go.Figure(
        go.Bar(
            x=drivers.values,
            y=labels,
            orientation="h",
            marker_color=[ui.NEGATIVE if value > 0 else ui.POSITIVE for value in drivers.values],
        )
    )
    why_figure.update_layout(title="Why this score")
    why_figure.update_xaxes(title_text="Lowers risk  ·  Raises risk", showticklabels=False)
    st.plotly_chart(ui.style_figure(why_figure, height=300), width="stretch")

with playbook_column:
    st.markdown("#### Recommended playbook")
    for name, action in playbooks[:4]:
        ui.playbook_card(name, action)


def field_note(column):
    if column == "signup_date":
        return "Account opened on this date. Months on the plan is a separate field.", "muted"
    if column == "tenure_months":
        effect = effects.get(column, 0)
        direction, tone = "Neutral", "neutral"
        if effect > 0.05:
            direction, tone = "Raises risk", "negative"
        elif effect < -0.05:
            direction, tone = "Lowers risk", "positive"
        return f"{direction} · not calculated from the signup date", tone
    if column in unused_columns:
        return "Context only · not used by the model", "muted"
    effect = effects.get(column, 0)
    direction, tone = "Neutral", "neutral"
    if effect > 0.05:
        direction, tone = "Raises risk", "negative"
    elif effect < -0.05:
        direction, tone = "Lowers risk", "positive"
    if column in typical.index and column not in scoring.BINARY_COLUMNS:
        return f"{direction} · typical retained: {scoring.format_value(column, typical[column])}", tone
    return direction, tone


st.write("")
tabs = st.tabs(list(scoring.FEATURE_GROUPS))
for tab, columns in zip(tabs, scoring.FEATURE_GROUPS.values()):
    with tab:
        grid = st.columns(3)
        for position, column in enumerate(columns):
            note, tone = field_note(column)
            with grid[position % 3]:
                ui.field_card(scoring.LABELS[column], scoring.format_value(column, row[column]), note, tone)

with st.expander("What-if simulator: what would change the risk?", expanded=onboarding.active_step_id() == "what_if"):
    st.markdown(
        '<div class="muted">Change the levers your team controls and re-score this customer. '
        "This shows how the model's score reacts, not the proven effect of the action: "
        "customers who turn on auto-renew may differ in ways the data does not capture. "
        "Test an action with a small experiment before rolling it out.</div>",
        unsafe_allow_html=True,
    )
    with st.form("what_if"):
        lever_columns = st.columns(4)
        edited = customer.copy()
        with lever_columns[0]:
            auto_renew = st.toggle("Auto-renew on", value=bool(row["auto_renew"]))
            contract = st.selectbox(
                "Contract", ["Monthly", "Quarterly", "Annual"],
                index=["Monthly", "Quarterly", "Annual"].index(row["contract_type"]),
            )
        with lever_columns[1]:
            discount = st.select_slider("Discount", [0, 10, 20, 30], value=int(row["discount_percentage"]), format_func=lambda v: f"{v}%")
            last_login = st.slider("Last login (days ago)", 0, 120, int(row["last_login_days_ago"]))
        with lever_columns[2]:
            feature_usage = st.slider("Feature usage", 0, 100, int(round(row["feature_usage_score"])))
            payment_failures = st.number_input("Failed payments", 0, 10, int(row["payment_failures_count"]))
        with lever_columns[3]:
            unresolved = st.number_input("Unresolved tickets", 0, 10, int(row["unresolved_tickets"]))
            cancellation_visits = st.number_input("Cancellation page visits", 0, 10, int(row["cancellation_page_visits"]))
        submitted = st.form_submit_button("Re-score customer", type="primary")

    if submitted:
        edited["auto_renew"] = int(auto_renew)
        edited["contract_type"] = contract
        edited["discount_percentage"] = float(discount)
        edited["last_login_days_ago"] = last_login
        edited["feature_usage_score"] = float(feature_usage)
        edited["payment_failures_count"] = payment_failures
        edited["unresolved_tickets"] = unresolved
        edited["cancellation_page_visits"] = cancellation_visits

        new_raw, new_probability = scoring.score_row(edited, beta)
        new_score = int(round((scored["proba_raw"] < new_raw).mean() * 100))
        change = new_probability - row["churn_probability"]

        result_columns = st.columns(3)
        with result_columns[0]:
            ui.kpi_card("Current churn probability", f"{row['churn_probability']:.1%}", f"Risk score {row['risk_score']}")
        with result_columns[1]:
            ui.kpi_card(
                "After the changes",
                f"{new_probability:.1%}",
                f"Risk score {new_score}",
                tone="positive" if change < 0 else "negative" if change > 0 else None,
            )
        with result_columns[2]:
            ui.kpi_card(
                "Change",
                f"{change * 100:+.1f} points",
                "Lower is better" if change != 0 else "No change",
                tone="positive" if change < 0 else "negative" if change > 0 else None,
            )

with st.expander("Model details", expanded=onboarding.active_step_id() == "model"):
    st.markdown(
        f"""
- **Raw model output (`predict_proba`):** {row['proba_raw']:.3f}
- **Corrected churn probability:** {row['churn_probability']:.3f}
- **Why they differ:** the model was trained with random undersampling, on equal numbers of churners and stayers, so its raw output is inflated. The correction brings it back to the real churn rate of {churn_rate:.1%}:
  `p = beta * p_raw / (beta * p_raw - p_raw + 1)`, with `beta = churners / stayers = {beta:.3f}`.
- **Ranking:** the correction keeps the order of customers, so the risk score and tiers are the same either way.
- **Model:** L1 logistic regression. Each factor in "Why this score" is its coefficient times the customer's value, compared with the average customer.
"""
    )
