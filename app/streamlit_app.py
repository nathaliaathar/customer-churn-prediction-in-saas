# Title: Brief executives on the retention email
# Explanation: Walk the book, the rank, the misses, and the discount, then the separate sizing tool.
# Run from the project folder: streamlit run app/streamlit_app.py

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    StandardScaler,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "treated_data.parquet"
RAW_PATH = PROJECT_DIR / "data" / "subscription_churn_dataset.csv"
EMAIL_COST = 0.01
TOOL_BUDGET = 1_200
SAVE_RATE = 0.40
LIST_SHARE = 0.05
DECISION_DIR = PROJECT_DIR / "reports" / "decision"
RANDOM_STATE = 42

sys.path.insert(0, str(PROJECT_DIR / "notebooks"))
from src.offer_policy import (  # noqa: E402
    campaign_at_k,
    chart_break_even,
    chart_gains_lift,
    chart_profit,
    chart_reliability,
    chart_sensitivity,
    choose_campaign,
    expected_value_at_k,
    gains_and_lift,
    profit_table,
    sensitivity_table,
    two_proportion_sample_size,
)

STAY = "#2a52a0"
LEAVE = "#e05c2a"
MISS = "#ca8a04"
INK = "#1a1916"
MUTED = "#6b6860"

COMPARE = {
    "tenure_months": "Tenure (months)",
    "feature_usage_score": "Product use",
    "last_login_days_ago": "Days since login",
    "email_open_rate_pct": "Email open %",
    "csat_score": "CSAT (1 to 5)",
    "cancellation_page_visits": "Cancellation visits",
}


def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=DM+Mono:ital,wght@0,400;0,500&family=Lora:ital,wght@0,400;1,400&display=swap');
        html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
        .stApp { background: #f7f6f2; color: #1a1916; }
        section[data-testid="stSidebar"] {
            background: #1a1916;
            color: #f7f6f2;
        }
        section[data-testid="stSidebar"] * { color: #f7f6f2; }
        section[data-testid="stSidebar"] .stRadio label {
            color: rgba(247,246,242,0.72);
        }
        .hero {
            background: #1a1916;
            color: #f7f6f2;
            padding: 42px 40px 36px;
            border-radius: 12px;
            margin-bottom: 22px;
        }
        .eyebrow {
            font-family: 'DM Mono', monospace;
            font-size: 12px;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: rgba(247,246,242,0.5);
            margin-bottom: 10px;
        }
        .hero h1 {
            font-family: 'Lora', serif;
            font-weight: 400;
            font-size: 46px;
            line-height: 1.12;
            margin: 0;
        }
        .hero h1 em { font-style: italic; color: #f3c7b4; }
        .hero p { color: rgba(247,246,242,0.78); max-width: 58ch; margin-top: 14px; }
        .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 22px; }
        .chip {
            border: 1px solid rgba(255,255,255,0.14);
            background: rgba(255,255,255,0.08);
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 12px;
        }
        .banner { margin: 8px 0 6px; }
        .sec-num {
            font-family: 'DM Mono', monospace;
            font-size: 12px;
            letter-spacing: 0.08em;
            color: #e05c2a;
        }
        .banner h2 {
            font-size: 30px;
            letter-spacing: -0.02em;
            margin: 2px 0 0;
            color: #1a1916;
        }
        .banner p { color: #6b6860; margin-top: 4px; max-width: 62ch; }
        .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0 8px; }
        .kpi {
            background: #fff;
            border: 1px solid #e2e0d8;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 2px 12px rgba(0,0,0,0.04);
        }
        .kpi span {
            display: block;
            font-family: 'DM Mono', monospace;
            font-size: 11px;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #6b6860;
        }
        .kpi strong {
            display: block;
            font-family: 'Lora', serif;
            font-size: 28px;
            font-weight: 400;
            margin-top: 4px;
        }
        .box {
            border-radius: 10px;
            padding: 14px 16px;
            margin: 14px 0;
            border-left: 4px solid;
            background: #fff;
        }
        .box strong { display: block; margin-bottom: 2px; }
        .callout { background: #fefce8; border-color: #ca8a04; }
        .tip { background: #f0fdf4; border-color: #1a8c5c; }
        .warn { background: #fff7f0; border-color: #e05c2a; }
        .term {
            font-family: 'DM Mono', monospace;
            font-size: 0.86em;
            color: #2a52a0;
            background: #eef2ff;
            border-radius: 4px;
            padding: 1px 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def html(body):
    st.markdown(body, unsafe_allow_html=True)


def hero():
    html(
        """
        <header class="hero">
          <div class="eyebrow">Subscription retention · executive brief</div>
          <h1>Email a 5.8% discount to the <em>top 5%</em></h1>
          <p>100,000 subscribers. 3,200 leave. A model that writes to nobody is right on 96.8% of customers and saves no revenue. This brief ranks who leaves, then prices one discount email for the top of that list.</p>
          <div class="chips">
            <span class="chip">1,500 emails on the held-out list</span>
            <span class="chip">201 of them left</span>
            <span class="chip">Send cost 0.01</span>
            <span class="chip">Save rate assumed at 40%</span>
          </div>
        </header>
        """
    )


def banner(number, title, subtitle):
    html(
        f"""
        <div class="banner">
          <div class="sec-num">{number}</div>
          <h2>{title}</h2>
          <p>{subtitle}</p>
        </div>
        """
    )


def box(kind, title, text):
    html(f'<div class="box {kind}"><strong>{title}</strong>{text}</div>')


def kpis(items):
    cards = "".join(
        f'<div class="kpi"><span>{label}</span><strong>{value}</strong></div>'
        for label, value in items
    )
    html(f'<div class="kpis">{cards}</div>')


def style_ax(ax):
    ax.set_facecolor("#ffffff")
    ax.tick_params(colors=INK, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#e2e0d8")
    ax.spines["bottom"].set_color("#e2e0d8")
    ax.title.set_color(INK)
    ax.yaxis.label.set_color(MUTED)


@st.cache_resource(show_spinner="Fitting the shipped model on the training customers")
def load_story():
    df = pd.read_parquet(DATA_PATH)
    df_train, df_test = train_test_split(
        df, test_size=0.3, random_state=RANDOM_STATE, stratify=df["churn"]
    )
    cats = [
        "payment_method",
        "survey_feedback_sentiment",
        "has_downloaded_content",
        "auto_renew",
        "survey_completed",
        "promotional_opt_in",
    ]
    col_num = [
        col
        for col in df.columns
        if col not in cats + ["contract_type", "activity_trend", "churn", "customer_id"]
    ]
    shape = pd.DataFrame(
        {
            "skew": df_train[col_num].skew(numeric_only=True),
            "kurtosis": df_train[col_num].kurt(numeric_only=True),
        }
    )
    shape["group"] = np.select(
        [(shape["skew"].abs() > 1) | (shape["kurtosis"] > 1), shape["kurtosis"] < 0],
        ["power", "min_max"],
        default="std",
    )
    groups = {name: list(shape.index[shape["group"] == name]) for name in ["min_max", "std", "power"]}
    X = df_train.drop(columns=["churn", "customer_id"])
    y = df_train["churn"].to_numpy()
    X_test = df_test.drop(columns=["churn", "customer_id"])
    y_test = df_test["churn"].to_numpy()
    preprocessor = ColumnTransformer(
        transformers=[
            ("one_hot", OneHotEncoder(drop="first"), cats),
            ("contract", OrdinalEncoder(categories=[["Monthly", "Quarterly", "Annual"]]), ["contract_type"]),
            ("ordinal", OrdinalEncoder(categories=[["Declining", "Stable", "Increasing"]]), ["activity_trend"]),
            ("min_max", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", MinMaxScaler()),
            ]), groups["min_max"]),
            ("stdscaler", StandardScaler(), groups["std"]),
            ("power_transformer", PowerTransformer(), groups["power"]),
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=1.0, class_weight="balanced", random_state=RANDOM_STATE, max_iter=1000,
        )),
    ])
    model.fit(X, y)
    scores = model.predict_proba(X_test)[:, 1]
    names = model.named_steps["preprocessor"].get_feature_names_out()
    coef = pd.Series(model.named_steps["classifier"].coef_.ravel(), index=names).sort_values()
    return df, df_test, X_test, y_test, scores, coef


@st.cache_data
def book_facts():
    raw = pd.read_csv(
        RAW_PATH,
        usecols=["subscription_tier", "monthly_charges", "churn", "activity_trend", "contract_type"],
    )
    rows = []
    for tier, group in raw.groupby("subscription_tier"):
        leavers = group.loc[group["churn"] == 1]
        rows.append({
            "Plan": tier,
            "Customers": len(group),
            "Leavers": int(leavers.shape[0]),
            "Leave rate": group["churn"].mean(),
            "Monthly price": group["monthly_charges"].median(),
            "One year": group["monthly_charges"].median() * 12,
            "Annual value lost": (leavers["monthly_charges"] * 12).sum(),
        })
    plans = pd.DataFrame(rows).sort_values("Annual value lost", ascending=False)
    gaps = []
    for column in ("activity_trend", "contract_type", "subscription_tier"):
        counts = raw.groupby(column)["churn"].agg(customers="size", leavers="sum")
        expected = counts["customers"] / counts["customers"].sum() * counts["leavers"].sum()
        chi2, p = stats.chisquare(counts["leavers"], expected)
        gaps.append({"Category": column, "Chi-square": chi2, "p-value": p})
    return plans, pd.DataFrame(gaps), raw


def campaign_offer(df_test, scores):
    prices = pd.read_csv(RAW_PATH, usecols=["customer_id", "subscription_tier", "monthly_charges"])
    scored = df_test.loc[:, ["customer_id", "churn"]].copy()
    scored["proba"] = scores
    scored = scored.merge(prices, on="customer_id")
    scored["acv"] = scored["monthly_charges"] * 12
    tier_mcv = scored.groupby("subscription_tier")["monthly_charges"].median()
    scored["tier_mcv"] = scored["subscription_tier"].map(tier_mcv)
    ranked = scored.sort_values(["proba", "tier_mcv", "monthly_charges"], ascending=False)
    list_limit = int(round(len(ranked) * LIST_SHARE))
    budget_limit = int(TOOL_BUDGET // EMAIL_COST)
    chosen = ranked.head(min(list_limit, budget_limit)).copy()
    wider = ranked.head(list_limit * 2)
    leave_rate = chosen["churn"].mean()
    discount_rate = (leave_rate * SAVE_RATE) / (1 - leave_rate * (1 - SAVE_RATE))
    rows = []
    for tier, group in chosen.groupby("subscription_tier"):
        rows.append(_tier_row(tier, group, discount_rate))
    offer = pd.DataFrame(rows).sort_values("Discount for one year", ascending=False)
    next_slice = wider.iloc[list_limit:]
    next_rate = next_slice["churn"].mean()
    next_discount = (next_rate * SAVE_RATE) / (1 - next_rate * (1 - SAVE_RATE))
    return {
        "chosen": chosen,
        "offer": offer,
        "leave_rate": leave_rate,
        "discount_rate": discount_rate,
        "min_score": chosen["proba"].min(),
        "next_profit_40": _profit_if_save_rate(next_slice, next_discount),
    }


def _tier_row(tier, group, discount_rate):
    stayers = group.loc[group["churn"] == 0, "acv"].sum()
    leavers = group.loc[group["churn"] == 1, "acv"].sum()
    revenue_if_promotion = ((1 - discount_rate) * group["acv"]).sum()
    spend = len(group) * EMAIL_COST
    gain = revenue_if_promotion - stayers
    return {
        "Plan": tier,
        "Emails": len(group),
        "True leavers": int(group["churn"].sum()),
        "Discount for one year": group["acv"].median() * discount_rate,
        "Revenue if they leave as observed": stayers,
        "Revenue if every email stays": revenue_if_promotion,
        "Send cost": spend,
        "Times the send cost comes back": gain / spend,
        "Profit if everyone stays": gain - spend,
        "Profit if 40% of leavers stay": (
            SAVE_RATE * (1 - discount_rate) * leavers - discount_rate * stayers - spend
        ),
    }


def _profit_if_save_rate(group, discount_rate):
    stayers = group.loc[group["churn"] == 0, "acv"].sum()
    leavers = group.loc[group["churn"] == 1, "acv"].sum()
    spend = len(group) * EMAIL_COST
    return SAVE_RATE * (1 - discount_rate) * leavers - discount_rate * stayers - spend


def grouped_means(frame, columns, left_name, right_name, left_mask, right_mask):
    left = frame.loc[left_mask, columns].median()
    right = frame.loc[right_mask, columns].median()
    return pd.DataFrame({left_name: left, right_name: right})


def bar_pairs(table, title, ylabel):
    labels = [COMPARE.get(col, col) for col in table.index]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    fig.patch.set_facecolor("#f7f6f2")
    left = ax.bar(x - width / 2, table.iloc[:, 0], width, label=table.columns[0], color=STAY)
    right = ax.bar(x + width / 2, table.iloc[:, 1], width, label=table.columns[1], color=LEAVE)
    ax.bar_label(left, fmt="%.1f", padding=2, fontsize=8, color=INK)
    ax.bar_label(right, fmt="%.1f", padding=2, fontsize=8, color=INK)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=13, pad=10)
    ax.legend(frameon=False)
    style_ax(ax)
    ymax = table.to_numpy().max()
    ax.set_ylim(0, ymax * 1.28)
    fig.tight_layout()
    return fig


def rate_bars(labels, rates, title, xlabel):
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    fig.patch.set_facecolor("#f7f6f2")
    bars = ax.bar(labels, [r * 100 for r in rates], color=STAY)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8, color=INK)
    ax.set_ylabel("Percent who leave")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=13, pad=10)
    style_ax(ax)
    ax.set_ylim(0, max(rates) * 100 * 1.35)
    fig.tight_layout()
    return fig


def coef_chart(coef):
    keep = pd.concat([coef.head(4), coef.tail(4)]).sort_values()
    nice = {
        "min_max__feature_usage_score": "Product use",
        "min_max__tenure_months": "Tenure",
        "min_max__email_open_rate_pct": "Email open rate",
        "min_max__csat_score": "CSAT",
        "power_transformer__last_login_days_ago": "Days since login",
        "power_transformer__cancellation_page_visits": "Cancellation visits",
        "one_hot__survey_feedback_sentiment_Very Negative": "Very negative survey",
        "power_transformer__payment_failures_count": "Payment failures",
    }
    labels = [nice.get(name, name.split("__")[-1]) for name in keep.index]
    colors = [LEAVE if value > 0 else STAY for value in keep.values]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    fig.patch.set_facecolor("#f7f6f2")
    ax.barh(labels, keep.values, color=colors)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Coefficient. Left lowers the score. Right raises it.")
    ax.set_title("What pushes a customer up or down the list", loc="left", fontsize=13, pad=10)
    style_ax(ax)
    fig.tight_layout()
    return fig


def capacity_chart(scores, y_test):
    order = np.argsort(-scores)
    y_ranked = y_test[order]
    rows = []
    for share in (0.05, 0.10, 0.20):
        k = int(round(len(scores) * share))
        called = y_ranked[:k]
        rows.append({
            "List": f"Top {share:.0%}",
            "Customers": k,
            "Leavers on the list": int(called.sum()),
            "Of the people called, % who leave": 100 * called.mean(),
            "Of all leavers, % this list catches": 100 * called.sum() / y_test.sum(),
        })
    plan = pd.DataFrame(rows)
    x = np.arange(len(plan))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    fig.patch.set_facecolor("#f7f6f2")
    left = ax.bar(
        x - width / 2,
        plan["Of the people called, % who leave"],
        width,
        label="Of the people called, percent who leave",
        color=STAY,
    )
    right = ax.bar(
        x + width / 2,
        plan["Of all leavers, % this list catches"],
        width,
        label="Of everyone who leaves, percent this list catches",
        color=LEAVE,
    )
    ax.bar_label(left, fmt="%.0f", padding=2, fontsize=8, color=INK)
    ax.bar_label(right, fmt="%.0f", padding=2, fontsize=8, color=INK)
    ax.set_xticks(x, [f"{name}\n{k:,} called" for name, k in zip(plan["List"], plan["Customers"])])
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 100)
    ax.set_title("Two different percents. Only the orange bar is a share of all churn.", loc="left", fontsize=12, pad=10)
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    fig.tight_layout()
    return fig, plan


def money(value, digits=0):
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.{digits}f}"


def page_book(df):
    banner(
        "01  —  The book",
        "Leave rates sit between 3.1% and 3.7%. Headcount is what makes Basic and Standard look large.",
        "Price the base before scoring anyone. A year of value is twelve times the current monthly bill.",
    )
    plans, gaps, raw = book_facts()
    lost = plans["Annual value lost"].sum()
    kpis([
        ("Customers", f"{len(df):,}"),
        ("Who leave", f"{int(df['churn'].sum()):,}"),
        ("Leave rate", f"{df['churn'].mean():.1%}"),
        ("Annual value already lost", money(lost)),
    ])
    show = plans.copy()
    show["Customers"] = show["Customers"].map(lambda n: f"{int(n):,}")
    show["Leavers"] = show["Leavers"].map(lambda n: f"{int(n):,}")
    show["Leave rate"] = show["Leave rate"].map(lambda v: f"{v:.2%}")
    for column in ("Monthly price", "One year", "Annual value lost"):
        show[column] = show[column].map(lambda v: money(v, 0 if column == "Annual value lost" else 2))
    st.dataframe(show, hide_index=True, use_container_width=True)
    st.caption("Annual value lost is the sum of one year of price for customers who already left. The whole book, on the same basis, is about $26.3 million.")
    basic = plans.set_index("Plan").loc["Basic"]
    enterprise = plans.set_index("Plan").loc["Enterprise"]
    premium = plans.set_index("Plan").loc["Premium"]
    box(
        "callout",
        "Basic is large. Enterprise is expensive.",
        (
            f"Basic holds {int(basic['Leavers']):,} of the exits because it holds {int(basic['Customers']):,} subscribers, "
            f"and its leave rate is the lowest of the four, {basic['Leave rate']:.2%}. "
            f"One year of Enterprise is {money(enterprise['One year'], 2)}, about ten years of Basic. "
            f"Among people who already left, Premium is the largest hole, {money(premium['Annual value lost'])}."
        ),
    )
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    fig.patch.set_facecolor("#f7f6f2")
    order = plans.sort_values("Annual value lost")
    bars = ax.barh(order["Plan"], order["Annual value lost"] / 1000, color=LEAVE)
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8, color=INK)
    ax.set_xlabel("Annual value lost, thousands")
    ax.set_title("Annual value already lost, by plan", loc="left", fontsize=13, pad=10)
    style_ax(ax)
    fig.tight_layout()
    st.pyplot(fig)
    gap_show = gaps.copy()
    gap_show["Chi-square"] = gap_show["Chi-square"].map(lambda v: f"{v:.1f}")
    gap_show["p-value"] = gap_show["p-value"].map(lambda v: f"{v:.3f}" if v >= 0.001 else "< 0.001")
    st.dataframe(gap_show, hide_index=True, use_container_width=True)
    st.caption("Each test asks whether a category's exits match its share of customers. Plan stays above 0.05, so plan leaves the score and stays in the offer, because the price differs.")
    declining = raw.loc[raw["activity_trend"] == "Declining", "churn"].mean()
    annual = raw.loc[raw["contract_type"] == "Annual", "churn"].mean()
    quarterly = raw.loc[raw["contract_type"] == "Quarterly", "churn"].mean()
    box(
        "tip",
        "The signals that clear the line",
        (
            f"A declining pattern of use leaves at {declining:.1%}. "
            f"Annual contracts leave at {annual:.1%}. Quarterly leaves at {quarterly:.1%}. "
            "Monthly still holds most exits because most of the book is month-to-month."
        ),
    )
    medians = grouped_means(
        df,
        list(COMPARE),
        "Stays, median",
        "Leaves, median",
        df["churn"] == 0,
        df["churn"] == 1,
    )
    st.pyplot(bar_pairs(
        medians,
        "Median of each feature. Not a share of all churn.",
        "Median of this feature",
    ))
    st.caption("Each bar is the typical customer in that group. Email open % is the share of emails opened, not the share of cancellations.")
    tenure = pd.qcut(df["tenure_months"], 4, duplicates="drop")
    tenure_rate = df.groupby(tenure, observed=True)["churn"].mean()
    tenure_labels = [f"{int(band.left)}–{int(np.ceil(band.right))} mo" for band in tenure_rate.index]
    trend_rate = df.groupby("activity_trend")["churn"].mean().reindex(["Declining", "Stable", "Increasing"])
    st.pyplot(rate_bars(
        tenure_labels,
        tenure_rate.to_numpy(),
        "Longer tenure, lower churn. Each bar is one quarter of the base.",
        "Tenure",
    ))
    st.pyplot(rate_bars(
        list(trend_rate.index),
        trend_rate.to_numpy(),
        "A declining pattern leaves more often",
        "Activity trend",
    ))
    box(
        "tip",
        "What the score is allowed to use",
        "The gap that remains is how people use the product: shorter tenure, fewer features, longer silence, fewer emails opened. Age, price, session length, discount, referrals, and NPS barely differ. Gender, country, and device leave the score with plan. Total revenue repeats tenure times price, so it leaves too.",
    )


def page_model(coef):
    banner(
        "02  —  The rank",
        "A logistic score a review can explain",
        "Thirty percent of customers were locked as the test first. Five stratified folds on the other seventy thousand chose the model by average precision.",
    )
    kpis([
        ("Shuffled list", "0.032"),
        ("Logistic, five folds", "0.115"),
        ("Times a shuffled list", "3.6×"),
        ("Chosen C", "1"),
    ])
    box(
        "tip",
        "Why this model",
        "Class-weight logistic regression leads the five-fold table at 0.115. LightGBM is next at 0.107. Copying or dropping rows, and SMOTE, stay near 0.114, so the shipped score keeps every customer and the class weight. The search over C picks 1.",
    )
    st.pyplot(coef_chart(coef))
    st.caption("Blue pushes a high value down the list. Orange pushes it up. These weights are on scaled columns.")
    use = coef["min_max__feature_usage_score"]
    tenure = coef["min_max__tenure_months"]
    survey = coef["one_hot__survey_completed_1"]
    box(
        "callout",
        "How to read a coefficient",
        (
            f"The score is a sum. Product use ({use:.2f}) and tenure ({tenure:.2f}) are the strongest weights toward staying. "
            f"A completed survey ({survey:.2f}) is the strongest weight toward the top of the list. "
            "A weight of −1.84 is the scaled column, so one extra month does not multiply the odds by 1.84."
        ),
    )
    box(
        "warn",
        "The score is a rank",
        "Class weight keeps the rare class visible and does not turn the score into a chance. A constant 3.2% forecast has a Brier score near 0.031. These scores stay out of the discount formula. The discount uses the share of true leavers on the list.",
    )


def page_insights(df_test, X_test, y_test, scores, coef):
    banner(
        "03  —  Who is missed",
        "A wide cutoff catches almost every leaver, and also flags a third of the test",
        "The email wave is the top 5% of the rank. A score of 0.3 is a microscope on the pattern, and it is too wide to discount.",
    )
    caught = (scores >= 0.3) & (y_test == 1)
    missed = (scores < 0.3) & (y_test == 1)
    rows = df_test.loc[X_test.index]
    means = pd.DataFrame({
        "Caught leavers, mean": rows.loc[caught, list(COMPARE)].mean(),
        "Missed leavers, mean": rows.loc[missed, list(COMPARE)].mean(),
    })
    kpis([
        ("Test customers", f"{len(y_test):,}"),
        ("Test leavers", f"{int(y_test.sum()):,}"),
        ("Caught at 0.3", f"{int(caught.sum()):,}"),
        ("Missed at 0.3", f"{int(missed.sum()):,}"),
    ])
    st.pyplot(bar_pairs(
        means,
        "Mean of each feature. Not a share of all churn.",
        "Mean of this feature",
    ))
    st.caption("Caught means the score is at least 0.3 and the customer left. Missed means the score is under 0.3 and the customer still left.")
    n_missed = int(missed.sum())
    missed_tenure = means.loc["tenure_months", "Missed leavers, mean"]
    caught_tenure = means.loc["tenure_months", "Caught leavers, mean"]
    missed_use = means.loc["feature_usage_score", "Missed leavers, mean"]
    caught_use = means.loc["feature_usage_score", "Caught leavers, mean"]
    box(
        "callout",
        f"Why those {n_missed} are missed",
        (
            f"They look loyal: about {missed_tenure:.0f} months and product use of {missed_use:.0f}, "
            f"against {caught_tenure:.0f} months and {caught_use:.0f} for the leavers the model catches. "
            f"Product use and tenure have the strongest negative coefficients, "
            f"{coef['min_max__feature_usage_score']:.2f} and {coef['min_max__tenure_months']:.2f}. "
            "Churn falls from 5.2% to 1.5% as tenure lengthens, so the model learned that a long, active customer stays. "
            f"These {n_missed} are the exception."
        ),
    )
    fig, plan = capacity_chart(scores, y_test)
    st.pyplot(fig)
    show = plan.copy()
    show["Customers"] = show["Customers"].map(lambda n: f"{int(n):,}")
    show["Leavers on the list"] = show["Leavers on the list"].map(lambda n: f"{int(n):,}")
    for column in ("Of the people called, % who leave", "Of all leavers, % this list catches"):
        show[column] = show[column].map(lambda value: f"{value:.1f}")
    st.dataframe(show, hide_index=True, use_container_width=True)
    top5 = plan.iloc[0]
    top10 = plan.iloc[1]
    box(
        "tip",
        "The wave stops at 5%",
        (
            f"The top 5% of the test list is {int(top5['Customers']):,} customers and holds "
            f"{int(top5['Leavers on the list']):,} of {int(y_test.sum()):,} leavers. "
            f"Of the people on that list, {top5['Of the people called, % who leave']:.0f}% left. "
            f"The top 10% raises that catch to {int(top10['Leavers on the list']):,} and lowers the leave rate on the list. "
            "The next section prices why the extra names do not pay for the discount."
        ),
    )
    box(
        "warn",
        "The 0.69 is a training reading",
        (
            "At the default 0.5 cut, the training matrix points at about 69% of people who already left. "
            "That 0.69 is a share of past leavers the model flagged. "
            "The 40% on the next page is a separate assumption about who stays after a discount. "
            f"{n_missed} long-tenure, high-use leavers stay under 0.3 on the test."
        ),
    )


def page_campaign(df_test, scores):
    banner(
        "04  —  The discount email",
        "One offer for the top 5%, priced from the people who actually left",
        "Ties in the score put the more expensive plan first. The discount uses the leave rate on this list and an assumed save rate.",
    )
    result = campaign_offer(df_test, scores)
    chosen = result["chosen"]
    offer = result["offer"]
    discount_rate = result["discount_rate"]
    profit_all = offer["Profit if everyone stays"].sum()
    profit_40 = offer["Profit if 40% of leavers stay"].sum()
    spend = offer["Send cost"].sum()
    kpis([
        ("Emails", f"{len(chosen):,}"),
        ("True leavers on the list", f"{int(chosen['churn'].sum()):,}"),
        ("Discount", f"{discount_rate:.1%}"),
        ("Send cost of this wave", money(spend, 0)),
    ])
    box(
        "callout",
        "How the 5.8% is set",
        (
            f"{result['leave_rate']:.1%} of these {len(chosen):,} people left. "
            f"The save rate is an assumption: 40% of the people who would have left stay because of the discount. "
            f"Discount = leave rate × save rate / (1 − leave rate × (1 − save rate)), which is {discount_rate:.2%} of one year of price. "
            f"The last score on the list is {result['min_score']:.2f}. Nothing in the file measures the 40%."
        ),
    )
    display = offer.copy()
    display["Emails"] = display["Emails"].map(lambda n: f"{int(n):,}")
    display["True leavers"] = display["True leavers"].map(lambda n: f"{int(n):,}")
    display["Discount for one year"] = display["Discount for one year"].map(lambda v: money(v, 2))
    for column in (
        "Revenue if they leave as observed",
        "Revenue if every email stays",
        "Profit if everyone stays",
        "Profit if 40% of leavers stay",
    ):
        display[column] = display[column].map(lambda v: money(v, 0))
    display["Send cost"] = display["Send cost"].map(lambda v: money(v, 2))
    display["Times the send cost comes back"] = display["Times the send cost comes back"].map(lambda v: f"{v:,.0f}×")
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.caption(
        "Revenue if they leave as observed is the full price of the people on the list who stayed. "
        "Revenue if every email stays is the discounted price of all 1,500. The gap between those two columns is the ceiling."
    )
    box(
        "tip",
        "Two readings of the same list",
        (
            f"If every recipient stays, profit is {money(profit_all)} after {money(spend, 0)} of postage. "
            f"That postage comes back thousands of times because a cent is the delivery. "
            f"The discount already given up inside the two revenue columns is the cost that matters. "
            f"If only 40% of the {int(chosen['churn'].sum())} leavers stay, profit is {money(profit_40)}. "
            "Under that reading Enterprise carries the list, and Premium falls below zero, because the same percent still goes to Premium customers who stayed."
        ),
    )
    box(
        "warn",
        "Why the wave stops at 5%",
        (
            f"The same 40% rule on the next 1,500 names, from 5% to 10%, is {money(result['next_profit_40'])}. "
            "The monthly tool budget of 1,200 would buy far more than 1,500 sends at one cent, so the budget does not shorten this wave. "
            "Published monthly prices checked in late 2026 were about 800 for Mailchimp Standard and about 1,380 for Klaviyo Email at a 100,000-person list. Those prices move."
        ),
    )
    box(
        "callout",
        "What still has to be measured",
        "The snapshot has no offer and no future window. The right next step is a randomized discount on these 1,500 people. The following section sizes a different offer, on a different model, and those dollars do not replace this table.",
    )


def page_offer():
    # Title: Show the separate sizing tool
    # Explanation: Keep the calibrated-tree exam available, and label it as a different offer.
    banner(
        "05  —  A second sizing tool",
        "A calibrated tree, and a free month at a hypothetical $20",
        "This page answers a different question. It does not replace the 5.8% email on the previous page.",
    )
    if not (DECISION_DIR / "summary.json").exists():
        st.error("Run `PYTHONPATH=notebooks python -m src.offer_policy` from the project root to build the decision files.")
        return
    summary, validation, test, comparison, reliability = load_offer_artifacts()
    box(
        "warn",
        "Hypothetical money",
        "Cost, margin, and the share of churners the offer saves are assumptions you can move. They are not measured in this dataset. No customer was randomly offered a free month, so nothing here is a causal effect.",
    )
    st.markdown("**Model exam.** The locked test is 30,000 customers. Validation is 17,500, cut from the other 70,000. Average precision on five training folds selects the model. The campaign size is chosen on validation.")
    show = comparison.copy()
    show["model"] = show["model"].map(
        {
            "hist_gradient_boosting": "Histogram gradient boosting",
            "logistic_unweighted": "Logistic, no class weight",
            "logistic_class_weight": "Logistic, class weight",
        }
    )
    show = show.rename(
        columns={
            "model": "Model",
            "cv_average_precision_mean": "CV average precision",
            "validation_average_precision": "Validation average precision",
            "validation_precision_at_10": "Precision@10%",
            "validation_recall_at_10": "Recall@10%",
            "validation_lift_at_10": "Lift@10%",
            "validation_f1_at_10": "F1@10%",
            "validation_brier": "Validation Brier",
        }
    )
    keep = [
        "Model",
        "CV average precision",
        "Validation average precision",
        "Precision@10%",
        "Recall@10%",
        "Lift@10%",
        "F1@10%",
        "Validation Brier",
    ]
    styled = show[keep].copy()
    for column in keep[1:]:
        styled[column] = styled[column].map(lambda value: f"{value:.3f}")
    st.dataframe(styled, hide_index=True, use_container_width=True)
    same = summary["same_winner_on_average_precision_and_top_10"]
    winner = "Histogram gradient boosting"
    box(
        "tip" if same else "warn",
        "Who wins the exam",
        (
            f"{winner} has the highest cross-validated average precision, {summary['average_precision_selected_cv']:.3f}, "
            f"against a 0.032 chance floor. It also has the highest precision in the top 10% of the validation list. "
            "The gap over logistic regression is modest, and the fold-to-fold spread is wide. "
            "Class-weight logistic scores are not probabilities: their validation Brier score is about 0.200, "
            "while a constant 3.2% forecast scores about 0.031. The offer math uses the calibrated boosted-tree scores."
        ),
    )
    st.pyplot(chart_reliability(reliability["raw"], reliability["cal"]))
    st.caption(
        f"Sigmoid calibration won on the validation Brier score, {summary['brier_calibrated_validation']:.3f} "
        f"against {summary['brier_uncalibrated_validation']:.3f} raw. "
        f"The locked test Brier score is {summary['brier_calibrated_test']:.3f}. The test curve was not used to choose the calibrator."
    )
    st.markdown("**Campaign sizes on the validation list.** These counts are historical. Profit comes later, from the assumptions.")
    st.dataframe(_campaign_display(pd.read_csv(DECISION_DIR / "campaign_validation.csv")), hide_index=True, use_container_width=True)
    st.pyplot(chart_gains_lift(gains_and_lift(validation["y"], validation["p_calibrated"])))
    st.caption("Gains and lift on the validation customers. The dashed line is a random list. Only the ranked list was used to study campaign size.")
    with st.expander("Locked test metrics. These did not choose the model or the list length."):
        st.dataframe(_campaign_display(pd.read_csv(DECISION_DIR / "campaign_test.csv")), hide_index=True, use_container_width=True)
        st.pyplot(chart_gains_lift(gains_and_lift(test["y"], test["p_calibrated"])))
        st.caption(f"Test average precision of the calibrated scores is {summary['average_precision_calibrated_test']:.3f}.")
    st.markdown("**Offer simulator.** Change the assumptions. The recommended size is solved on the validation scores only.")
    cost, margin, rate, budget, capacity = _offer_controls()
    chosen = choose_campaign(validation["p_calibrated"], cost, margin, rate, budget, capacity)
    priced = profit_table(validation["p_calibrated"], cost, margin, rate, budget, capacity)
    _recommendation(chosen, priced, validation, test, cost, margin, rate)
    left, right = st.columns(2)
    with left:
        st.pyplot(chart_profit(priced))
    with right:
        st.pyplot(chart_break_even(priced, rate))
    st.caption("Blue contribution and the break-even line use the assumptions above. A list above the orange line needs a higher save rate than the one you set.")
    grid = sensitivity_table(
        validation["p_calibrated"],
        costs=[5, 10, 20, 40, 80],
        rates=[0.10, 0.20, 0.40, 0.60, 0.80],
        margin=margin,
        budget=budget,
        capacity_fraction=capacity,
    )
    st.pyplot(chart_sensitivity(grid))
    st.caption("Each cell is the best hypothetical profit on the validation list at that offer cost and save rate, using the margin, budget, and capacity set above.")
    _experiment_box(validation, chosen["customers"])


def _offer_controls():
    # Title: Collect the offer assumptions
    # Explanation: Keep every dollar input visible as a hypothetical choice.
    a, b, c = st.columns(3)
    cost = a.number_input("Cost per offer ($)", min_value=1.0, max_value=200.0, value=20.0, step=1.0)
    margin = b.number_input("Future margin per saved customer ($)", min_value=50.0, max_value=2000.0, value=500.0, step=50.0)
    rate = c.slider("Assumed share of churners saved", min_value=0.05, max_value=0.80, value=0.40, step=0.05)
    d, e = st.columns(2)
    budget = d.number_input("Maximum campaign budget ($)", min_value=0.0, max_value=500000.0, value=200000.0, step=5000.0)
    capacity = e.slider("Maximum share of the cohort we can contact", min_value=0.01, max_value=0.50, value=0.50, step=0.01)
    return cost, margin, rate, budget, capacity


def _recommendation(chosen, priced, validation, test, cost, margin, rate):
    # Title: State the recommended list
    # Explanation: Separate the validation choice from the one-time test check.
    threshold = cost / (rate * margin) if rate * margin else None
    if chosen["customers"] == 0:
        box(
            "warn",
            "Do not run the campaign",
            "Under these assumptions every feasible list has negative expected profit. Sending no offer is the best of the available strategies.",
        )
        return
    feasible = priced[priced["feasible"]]
    best_named = feasible.loc[feasible["profit"].idxmax()] if len(feasible) and feasible["profit"].max() > 0 else None
    named = (
        f" Among the six standard sizes that fit the caps, {best_named['campaign']} has the highest profit, { _money(best_named['profit']) }."
        if best_named is not None
        else ""
    )
    box(
        "tip",
        "Send the offer to this slice",
        (
            f"On the validation cohort, target the top {chosen['fraction']:.1%}: {int(chosen['customers']):,} customers, "
            f"calibrated score at least {chosen['score_cutoff']:.3f}. "
            f"Expected churners in that slice: {chosen['expected_churners']:.0f}. "
            f"Expected customers saved: {chosen['expected_retained']:.0f}. "
            f"Cost {_money(chosen['cost'])}, contribution {_money(chosen['contribution'])}, "
            f"net {_money(chosen['profit'])}, ROI {chosen['roi']:.0%}. "
            f"A customer is worth contacting while calibrated risk stays above {threshold:.3f}, "
            f"because that is offer cost divided by save rate times margin.{named}"
        ),
    )
    observed = campaign_at_k(validation["y"], validation["p_calibrated"], int(chosen["customers"]))
    st.markdown(
        f"Historical validation result at this depth, which is not the profit formula: "
        f"precision {observed['precision_at_k']:.1%}, recall {observed['recall_at_k']:.1%}, "
        f"lift {observed['lift_at_k']:.1f}×, F1 {observed['f1']:.3f}. "
        f"True positives {observed['true_positives']:,}, false positives {observed['false_positives']:,}, "
        f"false negatives {observed['false_negatives']:,}."
    )
    test_k = int(round(len(test) * chosen["fraction"]))
    test_observed = campaign_at_k(test["y"], test["p_calibrated"], test_k)
    frozen = expected_value_at_k(test["p_calibrated"], test_k, cost, margin, rate)
    box(
        "callout",
        "Locked test check",
        (
            f"The same {chosen['fraction']:.1%} share of the test cohort is {test_k:,} customers. "
            f"It was not used to pick the share. Historical precision {test_observed['precision_at_k']:.1%}, "
            f"recall {test_observed['recall_at_k']:.1%}, lift {test_observed['lift_at_k']:.1f}×, F1 {test_observed['f1']:.3f}. "
            f"Simulated profit on those calibrated scores: {_money(frozen['profit'])}. "
            "That dollar figure is still the assumption, not cash the test set recorded."
        ),
    )


def _experiment_box(validation, customers):
    # Title: Describe the experiment still to run
    # Explanation: Power a future test and state that no treatment effect was measured.
    if customers <= 0:
        control = float(validation["y"].mean())
    else:
        control = campaign_at_k(validation["y"], validation["p_calibrated"], int(customers))["precision_at_k"]
    treated = max(control - 0.02, 0.001)
    per_arm = two_proportion_sample_size(control, treated)
    box(
        "callout",
        "The score is not the effect of the offer",
        (
            "A high score means the customer is more likely to leave if we do nothing. "
            "It does not mean a free month is more likely to change their mind. "
            "The profit formula applies the same assumed save rate to every targeted churner. "
            "An uplift model would need a randomized offer and is not trained here."
        ),
    )
    st.markdown(
        f"**Proposed test.** Hypothesis: a one-month-free offer lowers churn versus no offer inside the targeted score band. "
        f"Primary KPI: churn in a future window, for example 60 days. This file is a snapshot and does not contain that window. "
        f"Secondary KPIs: incremental profit, redemption, and complaints. "
        f"Randomize 50/50 inside the band, stratified by score decile. "
        f"In the targeted validation band, the historical churn rate is {control:.1%}. "
        f"To detect a 2 point drop from that rate, at 5% significance and 80% power, plan about {per_arm:,} customers per arm. "
        f"Powering the study as if 40% of churners were saved would make the sample look smaller and would miss a real but modest effect. "
        f"Bias to watch: the effect in this high-risk band may not hold for low-risk customers; customers can tell each other about the offer; "
        f"the snapshot label is not a future window."
    )


def _campaign_display(frame):
    # Title: Format the campaign table
    # Explanation: Round the rank metrics for a stakeholder table.
    show = pd.DataFrame(
        {
            "Campaign": frame["campaign"],
            "Customers": frame["customers"].map(lambda n: f"{int(n):,}"),
            "True positives": frame["true_positives"].map(lambda n: f"{int(n):,}"),
            "False positives": frame["false_positives"].map(lambda n: f"{int(n):,}"),
            "False negatives": frame["false_negatives"].map(lambda n: f"{int(n):,}"),
            "Precision": frame["precision_at_k"].map(lambda v: f"{v:.1%}"),
            "Recall": frame["recall_at_k"].map(lambda v: f"{v:.1%}"),
            "Lift": frame["lift_at_k"].map(lambda v: f"{v:.2f}×"),
            "F1": frame["f1"].map(lambda v: f"{v:.3f}"),
        }
    )
    return show


def _money(value):
    # Title: Format a dollar amount
    # Explanation: Show hypothetical profit without extra decimals.
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


@st.cache_data
def load_offer_artifacts():
    # Title: Load the saved decision files
    # Explanation: Read scores and tables so the page does not refit the model.
    summary = json.loads((DECISION_DIR / "summary.json").read_text())
    validation = pd.read_parquet(DECISION_DIR / "scores_validation.parquet")
    test = pd.read_parquet(DECISION_DIR / "scores_test.parquet")
    comparison = pd.read_csv(DECISION_DIR / "model_comparison.csv")
    reliability = {
        "raw": pd.read_csv(DECISION_DIR / "reliability_uncalibrated.csv"),
        "cal": pd.read_csv(DECISION_DIR / "reliability_calibrated.csv"),
    }
    return summary, validation, test, comparison, reliability


def main():
    st.set_page_config(page_title="Retention email brief", page_icon="◈", layout="wide")
    inject_css()
    st.sidebar.markdown(
        "<div class='eyebrow'>Executive brief</div><div style='font-size:18px;font-weight:700;margin-bottom:18px'>The discount email</div>",
        unsafe_allow_html=True,
    )
    section = st.sidebar.radio(
        "Sections",
        [
            "01  The book",
            "02  The rank",
            "03  Who is missed",
            "04  The discount email",
            "05  A second sizing tool",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.caption("Read in order. Section 05 is a different model and a different offer.")
    hero()
    if section.startswith("05"):
        page_offer()
        return
    df, df_test, X_test, y_test, scores, coef = load_story()
    if section.startswith("01"):
        page_book(df)
    elif section.startswith("02"):
        page_model(coef)
    elif section.startswith("03"):
        page_insights(df_test, X_test, y_test, scores, coef)
    else:
        page_campaign(df_test, scores)


if __name__ == "__main__":
    main()
