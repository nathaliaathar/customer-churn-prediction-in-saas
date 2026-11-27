import html

import streamlit as st

import scoring

ACCOUNTS_PAGE = "views/accounts_at_risk.py"
CUSTOMER_PAGE = "views/customer_360.py"

STEPS = [
    {"id": "welcome", "page": "accounts", "title": "Welcome to the Customer Churn Prediction in SaaS"},
    {"id": "capacity", "page": "accounts", "title": "Set how many accounts the team can reach"},
    {"id": "kpis", "page": "accounts", "title": "Read the four cards"},
    {"id": "charts", "page": "accounts", "title": "See where the high-risk revenue sits"},
    {"id": "worklist", "page": "accounts", "title": "Work the list from the top"},
    {"id": "header", "page": "customer", "title": "Meet the example customer"},
    {"id": "probability", "page": "customer", "title": "The chance this customer leaves"},
    {"id": "why", "page": "customer", "title": "Why the score is high"},
    {"id": "playbook", "page": "customer", "title": "What to do about it"},
    {"id": "tabs", "page": "customer", "title": "Everything you can read about them"},
    {"id": "what_if", "page": "customer", "title": "Test a change before you make it"},
    {"id": "model", "page": "customer", "title": "The number behind the probability"},
]


def example_customer(scored):
    return scored.sort_values("risk_rank").iloc[0]


def active_step_id():
    if st.session_state.get("onboarding_done", False):
        return None
    step = st.session_state.get("onboarding_step", 0)
    return STEPS[min(step, len(STEPS) - 1)]["id"]


def sidebar(page):
    st.divider()
    step = st.session_state.get("onboarding_step", 0)
    if not st.session_state.get("onboarding_done", False):
        st.caption(f"Tour in progress, step {step + 1} of {len(STEPS)}.")
    if st.button("Restart the tour", key="onboarding_restart"):
        st.session_state["onboarding_done"] = False
        st.session_state["onboarding_step"] = 0
        if page != "accounts":
            st.switch_page(ACCOUNTS_PAGE)
        st.rerun()


def _fact(row, column):
    return html.escape(scoring.format_value(column, row[column]))


def _body(step_id, example, row, effects, playbooks, churn_rate):
    customer = row if row is not None else example
    customer_id = html.escape(str(example["customer_id"]))
    probability = example["churn_probability"]

    if step_id == "welcome":
        return (
            f"<p>The app has two pages, in the menu on the left. <b>Accounts at risk</b> is the weekly list. "
            f"<b>Customer 360</b> is one account.</p>"
            f"<p>This tour follows <b>{customer_id}</b>, the riskiest customer this week: "
            f"the {html.escape(example['subscription_tier'])} plan, a {html.escape(example['contract_type'])} contract, "
            f"{html.escape(example['country'])}, {int(example['tenure_months'])} months on the plan, "
            f"with a {probability:.1%} chance of leaving.</p>"
        )
    if step_id == "capacity":
        return (
            "<p>In the sidebar, <b>Weekly capacity</b> is how many accounts the team can contact. "
            "The riskiest accounts up to that number are High risk. The next twice as many are Medium.</p>"
            f"<p>{customer_id} is number {int(example['risk_rank']):,} on the list, so they stay High "
            f"unless the capacity drops below that rank. The cards, charts, and badges update as you move the slider.</p>"
        )
    if step_id == "kpis":
        return (
            "<p>The four cards summarize the High risk list. High-risk accounts stays grey. "
            "Average churn probability turns red when it is above the 3.2% average, and green when it is not. "
            "The other two badges show the share of the total: <b>green</b> under 20%, <b>yellow</b> from 20% to 49%, "
            "<b>red</b> from 50%.</p>"
            "<p>Monthly revenue at risk adds up the monthly charges. Expected churners adds up each account's "
            "churn probability, so it counts likely cancellations, not flagged accounts.</p>"
        )
    if step_id == "charts":
        return (
            "<p>The charts in the middle cover only High risk accounts. <b>Violet</b> marks the two largest groups. "
            "Grey is everyone else.</p>"
            "<p>Country and plan are vertical bars. Payment method uses rounded horizontal bars. "
            "Contract type and playbooks are lollipops: the line stays grey, and only the top two dots are violet.</p>"
        )
    if step_id == "worklist":
        return (
            "<p>The table at the bottom is the worklist, riskiest first. Each row shows the churn probability, "
            "the risk score, the tier, charges, months on the plan, days since the last login, the strongest warning, "
            "and the suggested playbook. Select a row to open that customer.</p>"
            f"<p>Next we open <b>{customer_id}</b>, who is at the top of the list.</p>"
        )

    shown = html.escape(str(customer["customer_id"]))
    if step_id == "header":
        renew = "on" if customer["auto_renew"] == 1 else "off"
        return (
            f"<p><b>{shown}</b> pays {_fact(customer, 'monthly_charges')} a month on the "
            f"{html.escape(customer['subscription_tier'])} plan, with a {html.escape(customer['contract_type'])} contract, "
            f"in {html.escape(customer['country'])}. Months on the plan is {int(customer['tenure_months'])}. "
            f"That field is not calculated from the signup date ({html.escape(str(customer['signup_date']))}), "
            "so a signup in 2021 can still show only a few months.</p>"
            f"<p>The badges show the tier, the risk score, the monthly charges, and auto-renew, which is <b>{renew}</b>. "
            "Accounts with auto-renew off are more likely to leave.</p>"
        )
    if step_id == "probability":
        ratio = customer["churn_probability"] / churn_rate
        return (
            f"<p>The gauge is the chance this customer leaves, corrected so it matches the real "
            f"{churn_rate:.1%} churn rate. {shown} is at <b>{customer['churn_probability']:.1%}</b>, "
            f"{ratio:.1f} times the average.</p>"
            f"<p>The risk score of {int(customer['risk_score'])} places them against every other customer. "
            "The team calls the highest scores first, not everyone above a fixed probability.</p>"
        )
    if step_id == "why":
        raising = effects[effects > 0].nlargest(3)
        lowering = effects[effects < 0].nsmallest(2)
        raise_text = ", ".join(
            f"{html.escape(scoring.LABELS[column])} ({_fact(customer, column)})" for column in raising.index
        )
        lower_text = ", ".join(
            f"{html.escape(scoring.LABELS[column])} ({_fact(customer, column)})" for column in lowering.index
        )
        return (
            "<p>Red bars raise the risk and green bars lower it, compared with a typical customer.</p>"
            f"<p>For {shown}, the strongest warnings are {raise_text}. "
            f"The strongest reasons they might stay are {lower_text}.</p>"
        )
    if step_id == "playbook":
        lines = "".join(
            f"<li><b>{html.escape(name)}</b>: {html.escape(action)}</li>" for name, action in playbooks[:4]
        )
        return (
            "<p>The playbook turns the warnings into actions, strongest first. For this account:</p>"
            f"<ul>{lines}</ul>"
        )
    if step_id == "tabs":
        nps = _fact(customer, "nps_score")
        return (
            "<p>The four tabs hold the rest of the account. Each field says whether it raises or lowers the risk, "
            "and how it compares with a customer who stayed. Fields the model ignores, such as age and gender, "
            "say <b>Context only</b>.</p>"
            f"<p><b>Customer profile.</b> {_fact(customer, 'tenure_months')}, counted separately from the "
            f"signup date ({html.escape(str(customer['signup_date']))}). "
            f"{html.escape(customer['contract_type'])} contract, {html.escape(customer['subscription_tier'])} plan, "
            f"{html.escape(customer['country'])}. Age {_fact(customer, 'age')} and gender are context only.</p>"
            f"<p><b>Routine.</b> Last login {_fact(customer, 'last_login_days_ago')}, "
            f"{_fact(customer, 'logins_per_month')}, sessions of {_fact(customer, 'avg_session_duration_min')}, "
            f"feature usage {_fact(customer, 'feature_usage_score')}, activity {html.escape(customer['activity_trend'])}, "
            f"on {html.escape(customer['primary_device'])}.</p>"
            f"<p><b>Payment.</b> {_fact(customer, 'monthly_charges')} a month, "
            f"{_fact(customer, 'total_revenue')} lifetime, discount {_fact(customer, 'discount_percentage')}, "
            f"{html.escape(customer['payment_method'])}, {_fact(customer, 'payment_failures_count')} failed payments, "
            f"auto-renew {'on' if customer['auto_renew'] == 1 else 'off'}.</p>"
            f"<p><b>Incentives and satisfaction.</b> CSAT {_fact(customer, 'csat_score')}, NPS {nps}, "
            f"product rating {_fact(customer, 'product_feedback_score')}, "
            f"survey {html.escape(customer['survey_feedback_sentiment'])}. "
            f"Support: {_fact(customer, 'support_tickets_opened')} tickets, "
            f"{_fact(customer, 'unresolved_tickets')} unresolved, {_fact(customer, 'complaints_filed')} complaints. "
            f"Cancellation page {_fact(customer, 'cancellation_page_visits')}, "
            f"email open rate {_fact(customer, 'email_open_rate_pct')}.</p>"
        )
    if step_id == "what_if":
        return (
            "<p>Open <b>What-if simulator</b> below. It changes only what the team controls: auto-renew, contract, "
            "discount, last login, feature usage, failed payments, unresolved tickets, and cancellation page visits. "
            "Press <b>Re-score customer</b>.</p>"
            f"<p>For {shown}, turn auto-renew on and set the last login to a few days ago. "
            "The three cards show the current probability, the new one, and the difference. Lower is better.</p>"
        )
    return (
        f"<p>Open <b>Model details</b>. The raw model output for {shown} is {customer['proba_raw']:.3f}. "
        "Training used equal numbers of churners and stayers, so that number is inflated. "
        f"The corrected probability, the one on the gauge, is {customer['churn_probability']:.3f}.</p>"
        "<p>The correction keeps the same order of customers, so the worklist does not change. "
        "That is the end of the tour. Restart it any time from the sidebar.</p>"
    )


def coach(page, scored, row=None, effects=None, playbooks=None, churn_rate=None):
    st.session_state["_onboarding_page"] = page
    if st.session_state.get("onboarding_done", False):
        return

    step_index = min(st.session_state.get("onboarding_step", 0), len(STEPS) - 1)
    step = STEPS[step_index]
    example = example_customer(scored)

    if step["page"] != page:
        target = CUSTOMER_PAGE if step["page"] == "customer" else ACCOUNTS_PAGE
        label = "Customer 360" if step["page"] == "customer" else "Accounts at risk"
        st.markdown(
            f"""<div class="coach"><div class="step">Tour · step {step_index + 1} of {len(STEPS)}</div>
            <div class="title">{html.escape(step["title"])}</div>
            <div class="body"><p>This step is on the {html.escape(label)} page.</p></div></div>""",
            unsafe_allow_html=True,
        )
        if st.button(f"Continue on {label}", key="onboarding_continue", type="primary"):
            st.session_state["customer_id"] = example["customer_id"]
            st.switch_page(target)
        return

    st.markdown(
        f"""<div class="coach"><div class="step">Tour · step {step_index + 1} of {len(STEPS)}</div>
        <div class="title">{html.escape(step["title"])}</div>
        <div class="body">{_body(step["id"], example, row, effects, playbooks, churn_rate)}</div></div>""",
        unsafe_allow_html=True,
    )

    back, skip, nxt = st.columns([1, 1, 5])
    with back:
        go_back = st.button("Back", key="onboarding_back", disabled=step_index == 0)
    with skip:
        give_up = st.button("Skip tour", key="onboarding_skip")
    with nxt:
        go_next = st.button("Finish" if step_index == len(STEPS) - 1 else "Next", key="onboarding_next", type="primary")

    if give_up:
        st.session_state["onboarding_done"] = True
        st.rerun()
    if go_back:
        _move(step_index - 1, example)
    if go_next:
        if step_index == len(STEPS) - 1:
            st.session_state["onboarding_done"] = True
            st.rerun()
        _move(step_index + 1, example)


def _move(new_index, example):
    st.session_state["onboarding_step"] = new_index
    destination = STEPS[new_index]["page"]
    current_is_customer = st.session_state.get("_onboarding_page") == "customer"
    if destination == "customer" and not current_is_customer:
        st.session_state["customer_id"] = example["customer_id"]
        st.switch_page(CUSTOMER_PAGE)
    if destination == "accounts" and current_is_customer:
        st.switch_page(ACCOUNTS_PAGE)
    st.rerun()
