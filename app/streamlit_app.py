# Title: Open the saved retention study
# Explanation: Read artifacts. Do not refit a model when the page loads.
# Run from the project root: streamlit run app/streamlit_app.py

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
DECISION_DIR = PROJECT_DIR / "reports" / "decision"
sys.path.insert(0, str(PROJECT_DIR / "notebooks"))

from src.decisions import apply_frozen_policy, incremental_value  # noqa: E402
from src.offer_policy import break_even_retention_rate  # noqa: E402


def inject_css():
    st.markdown(
        """
        <style>
        .stApp { background: #f7f6f2; }
        .hero { background: #1a1916; color: #f7f6f2; padding: 28px 32px; border-radius: 12px; }
        .hero h1 { font-weight: 500; font-size: 36px; margin: 0; }
        .hero p { color: rgba(247,246,242,0.78); max-width: 68ch; }
        .note { border-left: 4px solid #ca8a04; background: #fff; padding: 12px 14px; border-radius: 8px; margin: 10px 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_summary():
    return json.loads((DECISION_DIR / "summary.json").read_text())


@st.cache_data
def load_table(name):
    return pd.read_csv(DECISION_DIR / name)


@st.cache_data
def load_scores(name):
    return pd.read_parquet(DECISION_DIR / name)


def money(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def require_study():
    if not (DECISION_DIR / "summary.json").exists():
        st.error("The study artifacts are missing. From the project root, run `PYTHONPATH=notebooks python -m src.study`.")
        st.stop()


def page_overview(summary):
    policy = summary["policy"]
    st.markdown(
        f"""
        <div class="hero">
          <h1>One retention policy</h1>
          <p>The selected model is <strong>{summary['selected_model']}</strong>, chosen on training folds by average precision.
          The offer rule was frozen on the validation scores. The test set was scored once after that.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    columns = st.columns(4)
    columns[0].metric("Test average precision", f"{summary['test_average_precision']:.3f}")
    columns[1].metric("Validation contacts", f"{policy['validation_customers']:,}")
    columns[2].metric("Validation expected profit", money(policy["validation_expected_profit"]))
    columns[3].metric("Test contacts under the frozen rule", f"{summary['test_policy_customers']:,}")
    st.markdown(
        f"""
        <div class="note"><strong>Assumptions, not measurements.</strong>
        Offer cost {money(policy['offer_cost'])}. Retention effectiveness {policy['incremental_retention_rate']:.0%}.
        Contribution share of the annual bill {policy['contribution_rate']:.0%}.
        Rank by {policy['rank_by'].replace('_', ' ')}.
        The 40 percent save rate was not observed.</div>
        """,
        unsafe_allow_html=True,
    )
    st.write(summary["selection_reason"])
    st.write(summary["feature_reason"])


def page_revenue():
    st.subheader("Volume, leave rate, and annual value")
    st.caption("Descriptive counts on the full snapshot. This page does not choose model columns.")
    raw = pd.read_csv(
        PROJECT_DIR / "data" / "subscription_churn_dataset.csv",
        usecols=["subscription_tier", "monthly_charges", "churn", "contract_type"],
    )
    rows = []
    for tier, group in raw.groupby("subscription_tier"):
        leavers = group.loc[group["churn"] == 1, "monthly_charges"]
        rows.append(
            {
                "Plan": tier,
                "Customers": len(group),
                "Leave rate": group["churn"].mean(),
                "Annual value lost": float((leavers * 12).sum()),
            }
        )
    table = pd.DataFrame(rows).sort_values("Annual value lost", ascending=False)
    st.dataframe(table, hide_index=True, use_container_width=True)
    association = DECISION_DIR / "association_train.csv"
    if association.exists():
        st.subheader("Association on the training customers")
        st.caption("Contingency chi-square, Cramér's V, and a Bonferroni adjustment. A large p-value does not remove a column.")
        st.dataframe(load_table("association_train.csv"), hide_index=True, use_container_width=True)


def page_model(summary):
    st.subheader("Same folds, average precision")
    st.dataframe(load_table("model_comparison.csv"), hide_index=True, use_container_width=True)
    st.caption("The dummy prior is the constant base-rate forecast. A lead inside the leader's fold standard deviation does not select the more complex model.")
    st.subheader("Feature-set ablation")
    st.dataframe(load_table("ablation.csv"), hide_index=True, use_container_width=True)
    imbalance = DECISION_DIR / "imbalance.csv"
    if imbalance.exists():
        st.subheader("Resampling, logistic only, inside the folds")
        st.dataframe(load_table("imbalance.csv"), hide_index=True, use_container_width=True)
    st.subheader("Calibration on validation")
    st.write(
        {
            "method": summary["calibration_method"],
            "scores": summary["calibration_validation"],
            "uncalibrated_brier": summary["uncalibrated_validation_brier"],
        }
    )
    st.write("Validation bootstrap of average precision", summary["validation_bootstrap_average_precision"])
    st.subheader("Held-out check")
    st.write(
        {
            "average_precision": summary["test_average_precision"],
            "roc_auc": summary["test_roc_auc"],
            "brier": summary["test_brier"],
            "log_loss": summary["test_log_loss"],
            "bootstrap": summary["test_bootstrap_average_precision"],
        }
    )
    st.dataframe(load_table("campaign_test.csv"), hide_index=True, use_container_width=True)
    st.caption("These operating points describe the frozen scores. They were not used to pick the model or the offer rule.")


def page_explain():
    st.subheader("What the ranker uses")
    path = DECISION_DIR / "shap_importance.csv"
    if not path.exists():
        st.info("SHAP output is not in the artifacts. The study records an error when the explainer cannot run. Explanations describe the model, not a causal effect.")
        return
    st.dataframe(load_table("shap_importance.csv"), use_container_width=True)
    local = DECISION_DIR / "shap_local.json"
    if local.exists():
        st.subheader("Three higher scores and three lower scores")
        st.json(json.loads(local.read_text()))
    st.caption("Values are for the uncalibrated ranker. Moving a feature in the file is not the same as changing that behavior for a real customer.")


def page_simulator(summary):
    st.subheader("Validation simulator")
    st.caption("Sliders re-score the validation customers. They do not read the test labels, and they do not refit the model.")
    scores = load_scores("scores_validation.parquet")
    cost = st.number_input("Offer cost ($)", min_value=0.0, value=float(summary["policy"]["offer_cost"]), step=1.0)
    rate = st.slider("Assumed retention effectiveness", 0.05, 0.8, float(summary["policy"]["incremental_retention_rate"]), 0.05)
    contribution = st.slider("Assumed contribution share of the annual bill", 0.1, 1.0, float(summary["policy"]["contribution_rate"]), 0.05)
    budget = st.number_input("Budget ($)", min_value=0.0, value=float(summary["policy"]["max_budget"]), step=1000.0)
    capacity = st.slider("Capacity fraction", 0.01, 0.5, float(summary["policy"]["max_capacity_fraction"]), 0.01)
    policy = {
        "offer_cost": cost,
        "contribution_rate": contribution,
        "incremental_retention_rate": rate,
        "max_budget": budget,
        "max_capacity_fraction": capacity,
        "rank_by": summary["policy"]["rank_by"],
        "cutoff": summary["policy"]["cutoff"],
    }
    selected, profit = apply_frozen_policy(scores["probability"], scores["monthly_charges"], policy)
    values = incremental_value(scores["probability"], scores["monthly_charges"], rate, contribution, cost)
    expected_churners = float(scores.loc[selected, "probability"].sum()) if selected.any() else 0.0
    break_even = break_even_retention_rate(expected_churners, int(selected.sum()), cost, float(np.mean(scores["monthly_charges"] * 12 * contribution)))
    columns = st.columns(4)
    columns[0].metric("Validation contacts", f"{int(selected.sum()):,}")
    columns[1].metric("Expected churners", f"{expected_churners:.1f}")
    columns[2].metric("Expected profit", money(profit))
    columns[3].metric("Break-even retention", "—" if break_even != break_even else f"{break_even:.1%}")
    st.caption(f"Sum of customer-level expected value on the selected rows: {money(float(values[selected].sum()) if selected.any() else 0)}.")
    download = scores.loc[selected, ["customer_id", "probability", "monthly_charges"]].copy()
    st.download_button("Download the validation list", download.to_csv(index=False), "validation_campaign.csv")
    st.subheader("Frozen test result")
    st.write(
        {
            "contacts": summary["test_policy_customers"],
            "expected_profit": summary["test_policy_expected_profit"],
            "observed_churners_on_that_list": summary["test_policy_observed_churners"],
        }
    )
    st.caption("Observed churners are an evaluation count. They were not used to set the discount or the list length.")


def page_experiment(summary):
    experiment = summary["experiment"]
    st.subheader("A test that has not been run")
    st.write(
        f"Inside the validation target list, historical churn is {experiment['control_rate_in_validation_target']:.1%}. "
        f"A two-point absolute drop needs about {experiment['per_arm']:,} customers per arm at 5 percent significance and 80 percent power. "
        f"That list has {experiment['validation_targeted_customers']:,} people, so one wave is not enough."
    )
    if experiment["validation_targeted_customers"]:
        waves = int(np.ceil(experiment["per_arm"] / experiment["validation_targeted_customers"]))
        st.write(f"At this list size, the two arms need on the order of {waves:,} eligible waves, or a wider eligible population.")
    st.markdown(
        """
        Hypothesis: the offer lowers churn against no offer inside the targeted band.
        Primary measure: churn in a future window this file does not contain.
        Randomize 50/50, stratified by score band and plan.
        Analyze by intention to treat.
        Secondary measures: incremental contribution, redemption, complaints.
        The score is not an estimate of who can be persuaded.
        """
    )


def page_limits(summary):
    st.subheader("Method and limits")
    for item in summary["limitations"]:
        st.write("- ", item)
    st.write("Exclusions that do not use the label:")
    st.json(summary["exclusions"])
    st.write("Nested check", summary.get("nested"))
    st.write("Monitoring", summary.get("monitoring"))
    st.caption("Python 3.12. Train with `PYTHONPATH=notebooks python -m src.study`. Score a new file with `PYTHONPATH=notebooks python scripts/infer.py customers.csv`.")


def main():
    st.set_page_config(page_title="Retention policy", layout="wide")
    inject_css()
    require_study()
    summary = load_summary()
    section = st.sidebar.radio(
        "Sections",
        [
            "01  Executive overview",
            "02  Customers and revenue",
            "03  Model performance",
            "04  Risk and explanations",
            "05  Retention simulator",
            "06  Experiment",
            "07  Method and limits",
        ],
    )
    pages = {
        "01": page_overview,
        "02": page_revenue,
        "03": page_model,
        "04": page_explain,
        "05": page_simulator,
        "06": page_experiment,
        "07": page_limits,
    }
    key = section[:2]
    if key == "01":
        page_overview(summary)
    elif key in {"03", "05", "06", "07"}:
        pages[key](summary)
    else:
        pages[key]()


if __name__ == "__main__":
    main()
