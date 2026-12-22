# Title: Render RevenueIQ — Revenue & Retention Intelligence Streamlit application
# Explanation: Serve Overview, Customer Explorer, Strategy Simulator, and Analytics Copilot; no API keys required.

from __future__ import annotations

import html as html_lib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "notebooks"))

from src.copilot.agent import RevenueIQAgent  # noqa: E402
from src.copilot.charts import render_chart_spec  # noqa: E402
from src.copilot.config import (  # noqa: E402
    APP_TITLE,
    COPILOT_NAME,
    DEFAULT_BUDGET,
    DEFAULT_CONTRIBUTION_MARGIN_RATE,
    DEFAULT_HORIZON_MONTHS,
    DEFAULT_INTERVENTION_EFFECTIVENESS,
    DEFAULT_OFFER_COST,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
)
from src.copilot.finance import select_customers_for_strategy  # noqa: E402
from src.copilot.schemas import FinancialAssumptions, SegmentUnitEconomics  # noqa: E402
from src.copilot.store import AnalyticsStore, get_store, normalize_customer_id  # noqa: E402
from src.copilot.tools import (  # noqa: E402
    get_customer_churn_drivers,
    get_customer_churn_prediction,
    get_model_performance,
    get_retention_priorities,
    get_revenue_at_risk,
    get_segment_analysis,
    simulate_retention_strategy,
)

PAGES: dict[str, str] = {
    "overview": "▦  Overview",
    "customers": "◎  Customer Explorer",
    "strategy": "↗  Strategy Simulator",
    "copilot": "✧  Analytics Copilot",
}
CRUMBS: dict[str, str] = {
    "overview": "Executive Overview",
    "customers": "Customer Explorer",
    "strategy": "Strategy Simulator",
    "copilot": COPILOT_NAME,
}
TIERS: list[str] = ["Basic", "Standard", "Premium", "Enterprise"]
ALL_PLANS = "All plans"
STRATEGY_SHORT: dict[str, str] = {
    "highest_churn_probability": "Risk-based",
    "highest_revenue_at_risk": "Revenue-based",
    "highest_incremental_profit": "Profit-based",
}
DEFAULT_TIER_PRESETS: dict[str, tuple[float, float, float]] = {
    "Basic": (60.0, 10.0, 25.0),
    "Standard": (68.0, 15.0, 32.0),
    "Premium": (75.0, 22.0, 40.0),
    "Enterprise": (82.0, 35.0, 45.0),
}
SUGGESTED_QUESTIONS: list[str] = [
    "Does the prediction model beat emailing the 500 most expensive customers?",
    "Why is customer 43640 likely to churn, and should we make an offer?",
    "How should we allocate a $10,000 retention budget?",
    "What if effectiveness drops by 20%?",
    "Compare churn risk across all plan tiers.",
    "How much revenue is at risk by country?",
    "Why do revenue-based and profit-based strategies give the same result?",
    "Generate an executive summary for leadership.",
]
TABLE_LIMIT = 12

STYLES = """
<style>
:root{--bg:#f4f6fa;--ink:#19243b;--muted:#748096;--line:#e5eaf1;--nav:#111c31;--blue:#3559d8;--violet:#7564ec;--green:#14846d;--red:#c15858;--shadow:0 4px 18px #17254008}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stSidebarCollapseButton"],[data-testid="stSidebarHeader"],footer{display:none!important}
.stApp{background:var(--bg);color:var(--ink)}
.block-container,[data-testid="stMainBlockContainer"]{padding:0 28px 35px!important;max-width:1600px}
section[data-testid="stSidebar"]{background:var(--nav);width:222px!important;min-width:222px!important;max-width:222px!important}
section[data-testid="stSidebar"]>div{width:222px!important}
[data-testid="stSidebarUserContent"]{padding:27px 16px 16px!important}
.brand{display:flex;align-items:center;gap:10px;color:#fff;font-size:21px;font-weight:750;letter-spacing:-.9px;padding:0 9px;line-height:1.2}
.logo{display:grid;place-items:center;border-radius:10px;width:37px;height:37px;background:linear-gradient(135deg,#8e83ff,#4568ed);font-size:22px;box-shadow:0 5px 18px #554bea55;color:#fff}
.brand small{display:block;color:#9eacc4;font-size:10px;font-weight:500;letter-spacing:.1px}
.navlabel{margin:30px 11px 4px;color:#7787a2;font-size:10px;letter-spacing:1.8px;font-weight:700}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:2px;width:100%}
section[data-testid="stSidebar"] div[role="radiogroup"] label{width:100%;margin:0;padding:11px 11px;border-radius:8px;cursor:pointer;color:#b5c1d5}
section[data-testid="stSidebar"] div[role="radiogroup"] label>div:first-child{display:none}
section[data-testid="stSidebar"] div[role="radiogroup"] label p{font-size:14px;font-weight:500;color:#b5c1d5;white-space:nowrap}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:#26334b}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:#31456a;box-shadow:inset 3px 0 #8a9cff}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p{color:#fff}
.sidebottom{margin-top:40px;padding:16px 10px;border-top:1px solid #ffffff16;font-size:11px;color:#91a0ba;line-height:1.55}
.sidebottom b{display:block;color:#d8e0ed;font-size:12px;margin-bottom:4px}
.topbar{background:#fff;border-bottom:1px solid var(--line);height:66px;display:flex;align-items:center;justify-content:space-between;padding:0 28px;gap:12px;margin:0 -28px 27px}
.breadcrumb{color:var(--muted);font-size:12px}.breadcrumb b{color:var(--ink);font-weight:650}
.topright{display:flex;align-items:center;gap:13px}
.demo{font-size:10px;font-weight:700;color:#7056b6;background:#f1edfd;padding:5px 9px;border-radius:5px;letter-spacing:.35px}
.avatar{width:33px;height:33px;border-radius:50%;background:#dce6ff;color:#3452b3;display:grid;place-items:center;font-weight:700;font-size:13px}
.eyebrow{font-size:10px;letter-spacing:1.6px;font-weight:750;color:var(--blue);text-transform:uppercase;margin-bottom:5px}
.riq-h1{font-size:29px;line-height:1.15;margin:0 0 7px;letter-spacing:-1px;font-weight:700;color:var(--ink)}
.riq-h2{font-size:16px;letter-spacing:-.3px;margin:0;font-weight:700;color:var(--ink)}
.riq-h3{font-size:14px;margin:14px 0 7px;font-weight:700;color:var(--ink)}
.sub{color:var(--muted);font-size:12px}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin-bottom:6px}
.cards.cards-3{grid-template-columns:repeat(3,minmax(0,1fr));margin:12px 0}
.card{background:#fff;border:1px solid var(--line);border-radius:11px;box-shadow:var(--shadow);padding:17px;min-width:0}
.metric .label{font-size:11px;color:#66738a;font-weight:650;margin-bottom:8px}
.metric .value{font-size:26px;font-weight:730;letter-spacing:-1px;line-height:1.15;color:var(--ink)}
.cards-3 .metric .value{font-size:22px}
.metric .value.neg{color:var(--red)}
.metric .small{font-size:10px;color:var(--muted);margin-top:9px}
.pill{display:inline-block;background:#edf7f3;color:var(--green);font-size:10px;padding:3px 7px;border-radius:4px;font-weight:650}
.pill.red{color:var(--red);background:#fff0ee}.pill.blue{color:var(--blue);background:#eef2ff}.pill.violet{color:#7056b6;background:#f1edfd}
.cardhead{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:20px}
.cardhead .sub{margin-top:3px}
.chart{display:grid;gap:16px}
.barrow{display:grid;grid-template-columns:105px 1fr 72px;gap:10px;align-items:center;font-size:11px;color:var(--ink)}
.barrow.wide{grid-template-columns:200px 1fr 60px}
.track{height:13px;background:#f0f2f7;border-radius:3px;overflow:hidden}
.fill{height:100%;background:linear-gradient(90deg,#5974e9,#8a7af1);border-radius:3px}
.fill.neg{background:#cb7777}.fill.good{background:#5fb39d}
.barrow b{text-align:right;font-size:11px}
.legend{display:flex;gap:15px;align-items:center;font-size:10px;color:var(--muted);margin-top:15px}
.legend i{display:inline-block;width:8px;height:8px;background:#7181eb;border-radius:2px;margin-right:5px}
.legend i.red{background:#cb7777}.legend i.green{background:#5fb39d}
.spark{color:#7258cf;font-size:16px}
.big{font-size:19px;letter-spacing:-.5px;line-height:1.35;margin:15px 0 10px;font-weight:700;color:var(--ink)}
.insight-text{font-size:12px;color:#59647b}
.action{display:flex;gap:8px;margin-top:13px;align-items:flex-start;font-size:11px;color:var(--ink)}
.action strong{color:#6855c8}
.tablewrap{overflow:auto}
.riq-table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:12px;color:var(--ink)}
.riq-table th{text-align:left;color:var(--muted);font-size:10px;letter-spacing:.3px;font-weight:650;background:#f7f8fb}
.riq-table td,.riq-table th{padding:12px 10px;border-bottom:1px solid var(--line);border-top:0;border-left:0;border-right:0}
.riq-table tr:last-child td{border-bottom:0}
.riq-table tr:hover td{background:#f6f8ff}
.riq-table .r{text-align:right}
.tbl-head{background:#f7f8fb;border-bottom:1px solid var(--line);padding:9px 10px;font-size:10px;font-weight:650;color:var(--muted);letter-spacing:.3px}
[class*="st-key-tblrow"]{border-bottom:1px solid var(--line);padding:6px 10px}
[class*="st-key-tblrow"]:hover{background:#f6f8ff}
.risk{font-weight:700;color:var(--red)}.low{color:var(--green);font-weight:600}.mid{color:#a16d24;font-weight:600}
.detailgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:6px}
.detailgrid div{background:#f7f8fc;border-radius:7px;padding:13px}
.detailgrid b{display:block;font-size:20px;margin-top:3px;color:var(--ink)}
.detailgrid small{color:var(--muted);font-size:11px}
.detailgrid b.risk{color:var(--red)}.detailgrid b.mid{color:#a16d24}.detailgrid b.low{color:var(--green)}
.method-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:6px}
.method-item{background:#f7f8fc;border:1px solid var(--line);border-radius:8px;padding:12px 14px;font-size:12px}
.method-item b{display:block;font-size:11px;text-transform:uppercase;letter-spacing:.5px;color:#4a5878;margin-bottom:4px}
.note{font-size:11px;color:var(--muted);padding:12px 0 0}
.foot{margin-top:22px;color:var(--muted);font-size:10px;text-align:center}
.tools{font-size:10px;color:var(--green);margin-top:10px;border-top:1px solid var(--line);padding-top:8px}
[class*="st-key-card"],[class*="st-key-insight"]{background:#fff;border:1px solid var(--line);border-radius:11px;box-shadow:var(--shadow);padding:17px}
[class*="st-key-insight"]{background:linear-gradient(130deg,#fff,#f4f2ff);border-color:#e4dffc}
[class*="st-key-ububble"],[class*="st-key-abubble"]{box-sizing:border-box}
[class*="st-key-ububble"]{background:#edf1ff;border-radius:10px;padding:13px 15px;width:auto!important;max-width:80%;margin-left:auto!important;color:#273e91}
[class*="st-key-ububble"] p{color:#273e91;font-size:13px}
[class*="st-key-abubble"]{background:#f7f8fb;border:1px solid var(--line);border-radius:10px;padding:15px 17px;width:96%!important}
[class*="st-key-abubble"] p,[class*="st-key-abubble"] li{font-size:13px}
[class*="st-key-abubble"] h3{font-size:13.5px!important;font-weight:700;padding:8px 0 2px!important;color:var(--ink)}
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--blue);border:0;border-radius:7px;font-weight:650}
button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:#284bc3}
button[data-testid="stBaseButton-primary"] p,button[data-testid="stBaseButton-secondary"] p,button[data-testid="stBaseButton-primaryFormSubmit"] p{font-size:12px;font-weight:650}
button[data-testid="stBaseButton-secondary"]{background:#fff;border:1px solid var(--line);border-radius:7px}
[class*="st-key-link"] button{background:none!important;border:0!important;padding:0!important;min-height:0!important;box-shadow:none!important}
[class*="st-key-link"] button p{color:var(--blue)!important;font-size:11px!important;font-weight:650}
[class*="st-key-link"]{display:flex;justify-content:flex-end}
[class*="st-key-suggest"] button{justify-content:flex-start;text-align:left;padding:10px;width:100%}
[class*="st-key-suggest"] button div{justify-content:flex-start}
[class*="st-key-suggest"] button p{text-align:left;font-size:12px!important;font-weight:400!important;color:var(--ink)}
[class*="st-key-suggest"] button:hover{border-color:var(--blue)}
[class*="st-key-suggest"] button:hover p{color:var(--blue)}
[data-testid="stWidgetLabel"] p{font-size:11px;font-weight:650;color:var(--muted)}
[data-baseweb="input"],[data-baseweb="select"]>div{background:#fff;border-color:var(--line)}
@media(max-width:1100px){.cards,.cards.cards-3,.method-grid{grid-template-columns:repeat(2,1fr)}.detailgrid{grid-template-columns:repeat(2,1fr)}}
</style>
"""


@st.cache_resource(show_spinner="Scoring 100,000 customers and building the SHAP explainer…")
def load_cached_store() -> AnalyticsStore:
    # Title: Cache AnalyticsStore singleton across Streamlit sessions
    # Explanation: Score customers and build the SHAP explainer once per server process.
    return get_store()


def render_html(markup: str) -> None:
    # Title: Render compact raw HTML safely through Streamlit markdown
    # Explanation: Flatten indentation and escape dollars so markdown never treats them as LaTeX.
    compact = " ".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact.replace("$", "&#36;"), unsafe_allow_html=True)


def esc(value: Any) -> str:
    # Title: Escape dynamic text before injecting it into HTML
    # Explanation: Prevent dataset or user strings from breaking the page markup.
    return html_lib.escape(str(value))


def usd(value: float) -> str:
    # Title: Format currency with a leading sign for negative values
    # Explanation: Display -$5,288 instead of $-5,288 for financial losses.
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def usd_compact(value: float) -> str:
    # Title: Format currency in compact K or M notation
    # Explanation: Keep metric cards and bar labels short, matching the dashboard design.
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1_000_000:
        return f"{sign}${v / 1_000_000:.2f}M"
    if v >= 1_000:
        return f"{sign}${v / 1_000:.1f}K"
    return f"{sign}${v:,.0f}"


def risk_class(probability: float) -> str:
    # Title: Map churn probability to a colour class
    # Explanation: Reuse the project's high and medium risk thresholds for table colouring.
    if probability >= HIGH_RISK_THRESHOLD:
        return "risk"
    if probability >= MEDIUM_RISK_THRESHOLD:
        return "mid"
    return "low"


def tier_filters(tier: str) -> dict[str, Any]:
    # Title: Convert the plan selector into validated segment filters
    # Explanation: Return an empty filter for all plans or a single subscription tier.
    return {} if tier == ALL_PLANS else {"subscription_tier": [tier]}


def _active_segment_overrides() -> dict[str, SegmentUnitEconomics] | None:
    # Title: Build per-tier unit economics map when advanced scenario mode is enabled
    # Explanation: Return None in standard uniform mode or validated tier overrides in advanced mode.
    if not st.session_state.get("advanced_mode", False):
        return None
    overrides: dict[str, SegmentUnitEconomics] = {}
    for tier in TIERS:
        overrides[tier] = SegmentUnitEconomics(
            contribution_margin_rate=float(st.session_state[f"adv_margin_{tier}"]) / 100.0,
            offer_cost=float(st.session_state[f"adv_cost_{tier}"]),
            intervention_effectiveness=float(st.session_state[f"adv_effect_{tier}"]) / 100.0,
        )
    return overrides


def current_assumptions() -> FinancialAssumptions:
    # Title: Build financial assumptions from persistent session state
    # Explanation: Share uniform and advanced tier-level parameters consistently across all pages.
    return FinancialAssumptions(
        budget=float(st.session_state["budget"]),
        offer_cost=float(st.session_state["offer_cost"]),
        intervention_effectiveness=float(st.session_state["effect_pct"]) / 100.0,
        contribution_margin_rate=DEFAULT_CONTRIBUTION_MARGIN_RATE,
        horizon_months=DEFAULT_HORIZON_MONTHS,
        segment_overrides=_active_segment_overrides(),
    )


def _overrides_cache_key(overrides: dict[str, SegmentUnitEconomics] | None) -> str:
    # Title: Serialize optional segment overrides into a deterministic cache key
    # Explanation: Ensure Streamlit cache invalidates cleanly when tier assumptions change.
    if not overrides:
        return ""
    return json.dumps({k: v.model_dump() for k, v in sorted(overrides.items())}, sort_keys=True)


@st.cache_data(show_spinner=False)
def overview_data(tier: str, budget: float, offer_cost: float, effectiveness: float, overrides_json: str) -> dict[str, Any]:
    # Title: Compute cached overview metrics, exposure bars, and AI insight inputs
    # Explanation: Call grounded tools once per plan and assumption combination.
    store = load_cached_store()
    filters = tier_filters(tier)
    overrides = json.loads(overrides_json) if overrides_json else None
    group_by = "subscription_tier" if tier == ALL_PLANS else "contract_type"
    segment = get_segment_analysis(filters, store=store)
    exposure = get_revenue_at_risk(filters, group_by=group_by, store=store)
    priorities = get_retention_priorities(
        budget=budget,
        offer_cost=offer_cost,
        intervention_effectiveness=effectiveness,
        filters=filters,
        limit=5,
        segment_overrides=overrides,
        store=store,
    )
    sim = simulate_retention_strategy(
        budget=budget,
        offer_cost=offer_cost,
        intervention_effectiveness=effectiveness,
        filters=filters,
        segment_overrides=overrides,
        store=store,
    )
    return {"segment": segment, "exposure": exposure, "priorities": priorities, "sim": sim, "group_by": group_by}


@st.cache_data(show_spinner=False)
def strategy_data(budget: float, offer_cost: float, effectiveness: float, overrides_json: str) -> dict[str, Any]:
    # Title: Compute cached strategy comparison and effectiveness sensitivity table
    # Explanation: Evaluate three targeting rules and profit-based targeting at 10–50% effectiveness.
    store = load_cached_store()
    raw_overrides = json.loads(overrides_json) if overrides_json else None
    parsed_overrides = (
        {k: SegmentUnitEconomics(**v) for k, v in raw_overrides.items()} if raw_overrides else None
    )
    assumptions = FinancialAssumptions(
        budget=budget,
        offer_cost=offer_cost,
        intervention_effectiveness=effectiveness,
        segment_overrides=parsed_overrides,
    )
    sim = simulate_retention_strategy(
        budget=budget,
        offer_cost=offer_cost,
        intervention_effectiveness=effectiveness,
        segment_overrides=raw_overrides,
        store=store,
    )
    active = store.filter_frame({})
    sensitivity = []
    for rate in (0.10, 0.20, 0.30, 0.40, 0.50):
        scale = (rate / effectiveness) if (parsed_overrides and effectiveness > 0) else 1.0
        scaled_overrides = (
            {
                k: v.model_copy(update={"intervention_effectiveness": min(1.0, max(0.0, v.intervention_effectiveness * scale))})
                for k, v in parsed_overrides.items()
            }
            if parsed_overrides
            else None
        )
        _, summary = select_customers_for_strategy(
            active,
            "highest_incremental_profit",
            assumptions.model_copy(update={"intervention_effectiveness": rate, "segment_overrides": scaled_overrides}),
        )
        sensitivity.append({"effectiveness": rate, **summary})
    return {"sim": sim, "sensitivity": sensitivity}


def customer_rows(store: AnalyticsStore, search: str, tier: str, risk: str, limit: int = TABLE_LIMIT) -> pd.DataFrame:
    # Title: Select customers for explorer and review tables
    # Explanation: Match ID searches across all customers, otherwise rank active customers by revenue at risk.
    frame = store.frame
    query = search.strip()
    if query:
        exact = normalize_customer_id(query) if query.replace("-", "").isalnum() else ""
        hits = frame.loc[frame["customer_id"] == exact]
        if hits.empty:
            hits = frame.loc[frame["customer_id"].str.contains(query.upper(), regex=False)]
        cohort = hits
    else:
        cohort = frame.loc[frame["churn"] == 0]
    if tier != ALL_PLANS:
        cohort = cohort.loc[cohort["subscription_tier"] == tier]
    if risk != "All risk tiers":
        cohort = cohort.loc[cohort["risk_tier"] == risk]
    return cohort.sort_values("expected_revenue_at_risk", ascending=False, kind="mergesort").head(limit)


def render_customer_table(rows: pd.DataFrame, scope_prefix: str) -> None:
    # Title: Render interactive customer table using in-session navigation callbacks
    # Explanation: Open customer details via session state without reloading or clearing chat history.
    if rows.empty:
        render_html('<div class="sub">No matching customers.</div>')
        return

    col_weights = [2.1, 1.0, 1.0, 1.2, 1.0, 1.2, 0.9]
    h_cols = st.columns(col_weights)
    headers = [
        ("Customer", False),
        ("Plan", False),
        ("Contract", False),
        ("Annualized rev", True),
        ("Churn propensity", True),
        ("Revenue exposure", True),
        ("", True),
    ]
    for col, (label, right_align) in zip(h_cols, headers):
        with col:
            align = "text-align:right;" if right_align else ""
            render_html(f"<div class='tbl-head' style='{align}'>{esc(label)}</div>")

    for _, r in rows.iterrows():
        cid = str(r["customer_id"])
        status = "Churned (snapshot)" if int(r["churn"]) == 1 else f"{esc(r['country'])} · {int(r['tenure_months'])} mo tenure"
        prob = float(r["churn_probability"])
        with st.container(key=f"tblrow_{scope_prefix}_{cid}"):
            r_cols = st.columns(col_weights, vertical_alignment="center")
            with r_cols[0]:
                render_html(f"<div style='font-size:12px'><b>{esc(cid)}</b><br><span class='sub'>{status}</span></div>")
            with r_cols[1]:
                render_html(f"<div style='font-size:12px'>{esc(r['subscription_tier'])}</div>")
            with r_cols[2]:
                render_html(f"<div style='font-size:12px'>{esc(r['contract_type'])}</div>")
            with r_cols[3]:
                render_html(f"<div style='font-size:12px;text-align:right'>{usd(float(r['annual_revenue']))}</div>")
            with r_cols[4]:
                render_html(f"<div class='{risk_class(prob)}' style='font-size:12px;text-align:right'>{prob * 100:.1f}%</div>")
            with r_cols[5]:
                render_html(f"<div style='font-size:12px;text-align:right'><b>{usd(float(r['expected_revenue_at_risk']))}</b></div>")
            with r_cols[6]:
                with st.container(key=f"link_detail_{scope_prefix}_{cid}"):
                    st.button(
                        "Details →",
                        key=f"btn_detail_{scope_prefix}_{cid}",
                        on_click=go_to,
                        args=("customers", None, cid),
                    )


def metric_card(label: str, value: str, small: str, negative: bool = False) -> str:
    # Title: Build one metric card markup block
    # Explanation: Render label, large value, and a muted footnote in the card grid.
    value_cls = "value neg" if negative else "value"
    return f"<div class='card metric'><div class='label'>{label}</div><div class='{value_cls}'>{value}</div><div class='small'>{small}</div></div>"


def bar_rows(items: list[tuple[str, float, str]], wide: bool = False) -> str:
    # Title: Build horizontal bar rows scaled to the largest absolute value
    # Explanation: Colour negative values red, matching the strategy comparison design.
    max_abs = max([abs(v) for _, v, _ in items] + [1e-9])
    row_cls = "barrow wide" if wide else "barrow"
    rows = []
    for label, value, display in items:
        width = abs(value) / max_abs * 100
        fill_cls = "fill neg" if value < 0 else "fill"
        rows.append(
            f"<div class='{row_cls}'><span>{esc(label)}</span><div class='track'>"
            f"<div class='{fill_cls}' style='width:{width:.1f}%'></div></div><b>{display}</b></div>"
        )
    return f"<div class='chart'>{''.join(rows)}</div>"


def go_to(page: str, question: str | None = None, customer: str | None = None) -> None:
    # Title: Navigate between pages via session state without browser reload
    # Explanation: Preserve chat history, filters, and simulator assumptions across transitions.
    st.session_state["nav"] = page
    st.session_state["w_nav"] = page
    if question:
        st.session_state["pending_question"] = question
    if customer:
        st.session_state["selected_customer"] = customer


def _sync_widget(widget_key: str, state_key: str) -> None:
    # Title: Copy a widget value into persistent session state and sync copilot
    # Explanation: Prevent unmounted Streamlit widgets from resetting user selections across pages.
    st.session_state[state_key] = st.session_state[widget_key]
    agent: RevenueIQAgent | None = st.session_state.get("agent")
    if agent is not None and (state_key in {"budget", "offer_cost", "effect_pct", "advanced_mode"} or state_key.startswith("adv_")):
        agent.sync_assumptions(current_assumptions())


def _bind_widget(widget_key: str, state_key: str) -> None:
    # Title: Seed a mounted widget key from canonical session state
    # Explanation: Restore filter, customer, and simulator settings when returning to a page.
    st.session_state[widget_key] = st.session_state[state_key]


def init_state() -> None:
    # Title: Initialise canonical persistent session state keys
    # Explanation: Preserve chat, selected customer, filters, and uniform/segment financial assumptions.
    defaults: dict[str, Any] = {
        "nav": "overview",
        "ov_tier_state": ALL_PLANS,
        "cx_search_state": "",
        "cx_tier_state": ALL_PLANS,
        "cx_risk_state": "All risk tiers",
        "budget": float(DEFAULT_BUDGET),
        "offer_cost": float(DEFAULT_OFFER_COST),
        "effect_pct": float(DEFAULT_INTERVENTION_EFFECTIVENESS * 100),
        "advanced_mode": False,
        "selected_customer": None,
        "chat_history": [],
    }
    for tier, (m_pct, c_val, e_pct) in DEFAULT_TIER_PRESETS.items():
        defaults[f"adv_margin_{tier}"] = m_pct
        defaults[f"adv_cost_{tier}"] = c_val
        defaults[f"adv_effect_{tier}"] = e_pct

    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render_sidebar(store: AnalyticsStore) -> str:
    # Title: Render branded sidebar navigation and active copilot mode indicator
    # Explanation: Style radio navigation and describe the self-contained deterministic copilot.
    copilot_mode = f"{COPILOT_NAME} · deterministic, no API keys"
    test_ap = float(store.summary.get("test_average_precision", 0.0))
    _bind_widget("w_nav", "nav")
    with st.sidebar:
        render_html(
            """
            <div class="brand"><div class="logo">◈</div><div>RevenueIQ<small>REVENUE INTELLIGENCE</small></div></div>
            <div class="navlabel">WORKSPACE</div>
            """
        )
        page = st.radio(
            "Navigation",
            options=list(PAGES),
            format_func=lambda key: PAGES[key],
            key="w_nav",
            on_change=_sync_widget,
            args=("w_nav", "nav"),
            label_visibility="collapsed",
        )
        render_html(
            f"""
            <div class="sidebottom"><b>Portfolio workspace</b>
            Public synthetic SaaS dataset · 100,000 customers<br>
            Calibrated logistic model · Test AP {test_ap:.3f}<br>
            Copilot: {esc(copilot_mode)}</div>
            """
        )
    return page


def render_topbar(page: str) -> None:
    # Title: Render breadcrumb topbar with data provenance, copilot mode, and horizon
    # Explanation: Disclose synthetic public dataset, deterministic copilot engine, and annualized window.
    mode_badge = "DETERMINISTIC ANALYTICS"
    render_html(
        f"""
        <div class="topbar"><div class="breadcrumb">RevenueIQ / <b>{CRUMBS[page]}</b></div>
        <div class="topright"><span class="demo">SYNTHETIC PUBLIC DATA</span>
        <span class="pill blue">{mode_badge}</span>
        <span class="sub">Snapshot propensity · {DEFAULT_HORIZON_MONTHS}m annualized revenue</span><div class="avatar">NA</div></div></div>
        """
    )


def render_intro(eyebrow: str, title: str, subtitle: str, button_label: str, target: str, key: str) -> None:
    # Title: Render page heading with eyebrow, title, subtitle, and action button
    # Explanation: Match the intro row design used at the top of every page.
    left, right = st.columns([6, 1.1], vertical_alignment="bottom")
    with left:
        render_html(f"<div class='eyebrow'>{eyebrow}</div><div class='riq-h1'>{title}</div><div class='sub'>{subtitle}</div>")
    with right:
        st.button(button_label, type="primary", key=key, on_click=go_to, args=(target,), width="stretch")


def render_model_methodology_section(store: AnalyticsStore) -> None:
    # Title: Render collapsible Model & Methodology transparency panel
    # Explanation: Report validated dataset, PR-AUC, calibration, thresholds, horizons, and limitations.
    perf = get_model_performance(store=store)
    tm = perf["test_metrics"]
    vm = perf["validation_metrics"]
    fp = perf["frozen_policy_results"]
    exp = perf["experiment_power_analysis"] or {}
    lims_html = "".join(
        f"<div class='action'><strong>•</strong><span>{esc(lim)}</span></div>"
        for lim in perf.get("limitations", [])
    )
    with st.expander("Model & Methodology — Validated Metrics, Calibration, Horizons & Limitations"):
        render_html(
            f"""
            <div class="method-grid">
            <div class="method-item"><b>Dataset & Synthetic Disclosure</b>{esc(perf['dataset_disclosure'])}</div>
            <div class="method-item"><b>Model Type & Selection Rule</b>Unweighted Logistic Regression (<code>C = 1.0</code>, <code>feature_set = '{esc(perf['feature_set'])}'</code>). {esc(perf['selection_reason'])}</div>
            <div class="method-item"><b>Test Average Precision vs. Baseline</b>Held-out Test AP: <b>{tm['average_precision']:.4f}</b> (95% bootstrap CI {tm['average_precision_95_ci'][0]:.4f}–{tm['average_precision_95_ci'][1]:.4f}; Validation AP {vm['average_precision']:.4f}) vs. <b>{tm['base_rate_benchmark']:.4f}</b> random baseline (<b>{tm['average_precision'] / tm['base_rate_benchmark']:.2f}×</b> lift; Test ROC-AUC {tm['roc_auc']:.4f}).</div>
            <div class="method-item"><b>Calibration Methodology</b>Post-hoc <b>Sigmoid (Platt) calibration</b> selected on validation Brier score ({vm['brier_score']:.5f} calibrated vs. {vm['uncalibrated_brier_score']:.5f} uncalibrated; Held-out Test Brier <b>{tm['brier_score']:.5f}</b>, Test Log-Loss {tm['log_loss']:.5f}).</div>
            <div class="method-item"><b>High-Risk Threshold Definition</b>{esc(perf['high_risk_threshold_definition'])}</div>
            <div class="method-item"><b>Prediction vs. Revenue Horizon</b>{esc(perf['horizon_methodology'])}</div>
            </div>
            <div class="riq-h3">Financial Policy & Validated Study Limitations</div>
            <div class="insight-text">Frozen validation policy ($20 offer, 70% margin, 40% assumed relative risk reduction) selected <b>{fp['validation_contacts']}</b> validation customers ({usd(fp['validation_expected_profit'])} expected profit) and <b>{fp['test_contacts']}</b> held-out test customers ({usd(fp['test_expected_profit'])} expected profit; <b>{fp['test_observed_churners_in_target_list']}</b> observed churners). Validating a {exp.get('absolute_drop', 0.02) * 100:.0f} pp churn drop at 80% power requires ~<b>{exp.get('per_arm', 5689):,}</b> targeted customers per arm in a 50/50 randomized experiment.</div>
            {lims_html}
            """
        )


def render_overview(store: AnalyticsStore) -> None:
    # Title: Render the Executive Overview page
    # Explanation: Show KPIs, exposure bars, a data-driven insight, review table, and methodology panel.
    render_intro(
        "Revenue intelligence",
        "Executive overview",
        "Understand retention risk, protect revenue and prioritize growth.",
        "✧ Ask Analytics Copilot",
        "copilot",
        "intro_overview",
    )
    _bind_widget("w_ov_tier", "ov_tier_state")
    f1, f2 = st.columns([1.2, 4], vertical_alignment="bottom")
    with f1:
        tier = st.selectbox(
            "Customer segment (plan)",
            [ALL_PLANS, *TIERS],
            key="w_ov_tier",
            on_change=_sync_widget,
            args=("w_ov_tier", "ov_tier_state"),
        )
    with f2:
        render_html(
            f"<div class='sub' style='padding-bottom:10px'>Active customers · cross-sectional churn propensity weighted over {DEFAULT_HORIZON_MONTHS}-month annualized billing</div>"
        )

    cfg = current_assumptions()
    data = overview_data(
        tier,
        cfg.budget,
        cfg.offer_cost,
        cfg.intervention_effectiveness,
        _overrides_cache_key(cfg.segment_overrides),
    )
    act = data["segment"]["active_cohort_metrics"]
    snap = data["segment"]["snapshot_metrics"]
    render_html(
        "<div class='cards'>"
        + metric_card("Active customers", f"{act['active_customers']:,}", f"Historical snapshot churn: {snap['observed_churn_rate'] * 100:.2f}%")
        + metric_card("Predicted churn propensity", f"{act['avg_predicted_churn_probability'] * 100:.2f}%", "Mean calibrated snapshot propensity")
        + metric_card(
            "Expected revenue at risk",
            usd_compact(act["expected_revenue_at_risk"]),
            "<span class='pill red'>Annualized exposure"
            + ("" if tier == ALL_PLANS else f" · {act['share_of_book_revenue_at_risk'] * 100:.1f}% of book")
            + f"</span> of {usd_compact(act['horizon_revenue'])} ARR",
        )
        + metric_card("High-risk customers", f"{act['high_risk_customers']:,}", f"Calibrated propensity ≥ {HIGH_RISK_THRESHOLD:.0%}")
        + "</div>"
    )

    breakdown = data["exposure"]["breakdown"]
    group_label = "plan" if data["group_by"] == "subscription_tier" else "contract type"
    left, right = st.columns([1.55, 1], gap="medium")
    with left:
        items = [(row["segment"], float(row["expected_revenue_at_risk"]), usd_compact(float(row["expected_revenue_at_risk"]))) for row in breakdown]
        render_html(
            f"""
            <div class="card" style="height:100%"><div class="cardhead"><div><div class="riq-h2">Revenue exposure by {group_label}</div>
            <div class="sub">Propensity-weighted {DEFAULT_HORIZON_MONTHS}-month annualized revenue · model exposure index, not realized loss</div></div><span class="pill blue">USD</span></div>
            {bar_rows(items)}
            <div class="legend"><span><i></i>Expected revenue at risk</span></div></div>
            """
        )
    with right:
        with st.container(key="insight_overview"):
            render_overview_insight(data, cfg, group_label)
            st.button("Explore retention strategy →", type="primary", key="ov_to_strategy", on_click=go_to, args=("strategy",), width="stretch")

    with st.container(key="card_review"):
        head_l, head_r = st.columns([4, 1], vertical_alignment="center")
        with head_l:
            render_html("<div class='riq-h2'>Customers to review</div><div class='sub'>Active customers ranked by expected revenue at risk · click Details to inspect without losing session state</div>")
        with head_r:
            with st.container(key="link_all"):
                st.button("View all customers →", key="link_all_customers", on_click=go_to, args=("customers",))
        render_customer_table(customer_rows(store, "", tier, "All risk tiers", limit=6), scope_prefix="ov")

    render_model_methodology_section(store)


def render_overview_insight(data: dict[str, Any], cfg: FinancialAssumptions, group_label: str) -> None:
    # Title: Render the data-driven AI insight preview card body
    # Explanation: Derive concentration and budget recommendations directly from tool outputs.
    breakdown = data["exposure"]["breakdown"]
    summary = data["priorities"]["portfolio_summary"]
    allocation = data["priorities"]["tier_allocation"]
    strategies = {s["strategy"]: s for s in data["sim"]["strategy_comparison"]}
    prob = strategies["highest_churn_probability"]
    top = breakdown[:2]
    top_share = sum(float(r["share_of_revenue_at_risk"]) for r in top)
    names = " and ".join(r["segment"] for r in top)
    headline = f"Prioritize {names} accounts." if len(top) > 1 else f"Prioritize {top[0]['segment']} accounts."
    lead_tier = max(allocation, key=lambda a: a["customers_selected"]) if allocation else None
    allocation_text = (
        f" Under a {usd(cfg.budget)} budget, profit-based targeting selects {summary['customers_selected']:,} customers"
        + (f", most of them on the {lead_tier['subscription_tier']} plan ({lead_tier['customers_selected']:,})." if lead_tier else ".")
    )
    render_html(
        f"""
        <div class="eyebrow"><span class="spark">✧</span> AI insight preview</div>
        <div class="riq-h2">Where to focus next</div>
        <div class="big">{esc(headline)}</div>
        <div class="insight-text">These {group_label}s hold {top_share * 100:.0f}% of expected revenue at risk.{esc(allocation_text)}</div>
        <div class="action"><strong>01</strong><span>Review the {data['segment']['active_cohort_metrics']['high_risk_customers']:,} customers with churn propensity ≥ {HIGH_RISK_THRESHOLD:.0%}, starting with the highest revenue exposure.</span></div>
        <div class="action"><strong>02</strong><span>Rank offers by expected incremental profit: probability-only targeting would include {prob['negative_profit_customers_selected']:,} negative-profit customers and earn {usd(prob['expected_incremental_profit'])} vs {usd(summary['expected_incremental_profit'])} expected.</span></div>
        <div style="height:14px"></div>
        """
    )


def _sync_selected_customer() -> None:
    # Title: Sync customer selector widget into persistent selected_customer state
    # Explanation: Preserve selected account across page transitions.
    st.session_state["selected_customer"] = st.session_state["w_cx_open"]


def render_customer_explorer(store: AnalyticsStore) -> None:
    # Title: Render the Customer Explorer page
    # Explanation: Search and filter customers, then show real SHAP drivers for the selected account.
    render_intro(
        "Customer intelligence",
        "Customer explorer",
        "Find high-risk accounts and understand model explanations.",
        "✧ Ask about a customer",
        "copilot",
        "intro_customers",
    )
    _bind_widget("w_cx_search", "cx_search_state")
    _bind_widget("w_cx_tier", "cx_tier_state")
    _bind_widget("w_cx_risk", "cx_risk_state")

    with st.container(key="card_explorer"):
        c1, c2, c3 = st.columns([3, 1, 1])
        with c1:
            search = st.text_input(
                "Search customer ID",
                placeholder="Search customer ID, e.g. 43640 or CUST-043640",
                key="w_cx_search",
                on_change=_sync_widget,
                args=("w_cx_search", "cx_search_state"),
            )
        with c2:
            tier = st.selectbox(
                "Plan",
                [ALL_PLANS, *TIERS],
                key="w_cx_tier",
                on_change=_sync_widget,
                args=("w_cx_tier", "cx_tier_state"),
            )
        with c3:
            risk = st.selectbox(
                "Risk tier",
                ["All risk tiers", "High", "Medium", "Low"],
                key="w_cx_risk",
                on_change=_sync_widget,
                args=("w_cx_risk", "cx_risk_state"),
            )
        rows = customer_rows(store, search, tier, risk)
        scope_note = "Search results across all 100,000 customers" if search.strip() else f"Top {TABLE_LIMIT} active customers by expected revenue at risk"
        render_html(f"<div class='sub' style='margin:4px 0 10px'>{scope_note}</div>")
        render_customer_table(rows, scope_prefix="cx")

        options = rows["customer_id"].tolist()
        selected = st.session_state.get("selected_customer")
        if selected and selected not in options and store.get_customer_row(selected) is not None:
            options = [selected, *options]
        if options:
            chosen_default = selected if selected in options else options[0]
            st.session_state["selected_customer"] = chosen_default
            st.session_state["w_cx_open"] = chosen_default
            st.selectbox(
                "Open customer details",
                options,
                key="w_cx_open",
                on_change=_sync_selected_customer,
            )

    selected = st.session_state.get("selected_customer")
    with st.container(key="card_detail"):
        if not selected or store.get_customer_row(selected) is None:
            render_html("<div class='riq-h2'>Customer details</div><div class='sub'>Select a customer above to explore predicted risk and SHAP model drivers.</div>")
        else:
            render_customer_detail(store, selected)


def render_customer_detail(store: AnalyticsStore, customer_id: str) -> None:
    # Title: Render customer detail card with prediction, economics, and SHAP drivers
    # Explanation: Use grounded tools so explorer numbers match copilot answers exactly.
    cfg = current_assumptions()
    row_tier = str(store.get_customer_row(customer_id)["subscription_tier"])
    tier_econ = cfg.segment_overrides.get(row_tier) if cfg.segment_overrides else None
    offer_cost = tier_econ.offer_cost if tier_econ else cfg.offer_cost
    eff = tier_econ.intervention_effectiveness if tier_econ else cfg.intervention_effectiveness
    margin = tier_econ.contribution_margin_rate if tier_econ else cfg.contribution_margin_rate

    pred = get_customer_churn_prediction(
        customer_id,
        offer_cost=offer_cost,
        intervention_effectiveness=eff,
        contribution_margin_rate=margin,
        store=store,
    )
    drivers = get_customer_churn_drivers(customer_id, top_n=6, store=store)
    fin = pred["financials"]

    head_l, head_r = st.columns([4, 1.2], vertical_alignment="center")
    with head_l:
        status = "Churned in historical snapshot" if pred["observed_status"] == "churned" else "Active customer"
        render_html(
            f"<div class='riq-h2'>{esc(customer_id)} · {esc(pred['subscription_tier'])} plan · {esc(pred['contract_type'])} contract</div>"
            f"<div class='sub'>{status} · {esc(pred['dataset_split'])} split"
            + (" · in-sample (training) customer, treat score with caution" if pred["in_sample_warning"] else "")
            + "</div>"
        )
    with head_r:
        st.button(
            "✧ Ask Copilot",
            type="primary",
            key="ask_customer",
            on_click=go_to,
            args=("copilot", f"Why is customer {customer_id} likely to churn?", customer_id),
            width="stretch",
        )

    profit = float(fin["expected_incremental_profit"])
    render_html(
        f"""
        <div class="detailgrid">
        <div><small>Snapshot churn propensity</small><b class="{risk_class(pred['churn_probability'])}">{pred['churn_probability'] * 100:.1f}%</b><small>{pred['risk_multiple_vs_active_base']:.1f}× active average</small></div>
        <div><small>Annualized ({fin['horizon_months']}m) revenue</small><b>{usd(fin['horizon_revenue'])}</b><small>{usd(pred['monthly_charges'])}/month</small></div>
        <div><small>Expected revenue exposure</small><b>{usd(fin['expected_revenue_at_risk'])}</b><small>Propensity × annualized billing</small></div>
        <div><small>Offer expected profit</small><b class="{'risk' if profit < 0 else 'low'}">{usd(profit)}</b><small>{usd(offer_cost)} offer · {eff:.0%} effect · {margin:.0%} margin</small></div>
        </div>
        """
    )

    top = drivers.get("top_drivers_by_magnitude", [])
    items = []
    for d in top:
        value = d["customer_value"]
        value_txt = f"{value:.2f}" if isinstance(value, float) else str(value)
        sign = "+" if d["shap_log_odds"] > 0 else "−"
        items.append((f"{d['label']} ({value_txt})", float(d["shap_log_odds"]), f"{sign}{abs(d['shap_log_odds']):.2f}"))
    max_abs = max([abs(v) for _, v, _ in items] + [1e-9])
    rows = []
    for label, value, display in items:
        fill_cls = "fill neg" if value > 0 else "fill good"
        rows.append(
            f"<div class='barrow wide'><span>{esc(label)}</span><div class='track'><div class='{fill_cls}' "
            f"style='width:{abs(value) / max_abs * 100:.1f}%'></div></div><b>{display}</b></div>"
        )
    actions = [d for d in drivers.get("top_risk_increasing_drivers", []) if d.get("recommended_action")][:3]
    action_html = "".join(
        f"<div class='action'><strong>{i:02d}</strong><span><b>{esc(d['label'])}:</b> {esc(d['recommended_action'])}</span></div>"
        for i, d in enumerate(actions, start=1)
    )
    render_html(
        f"""
        <div class="riq-h3">Model drivers (SHAP, log-odds contribution)</div>
        <div class="chart">{''.join(rows)}</div>
        <div class="legend"><span><i class="red"></i>Increases churn risk</span><span><i class="green"></i>Reduces churn risk</span></div>
        <div class="riq-h3">Recommendation</div>
        <div class="insight-text">{esc(pred['recommendation_rationale'])}</div>
        {action_html}
        <div class="note">SHAP values explain the logistic ranker's cross-sectional prediction, not causal effects. Offer economics reflect configured scenario assumptions, not observed treatment uplift.</div>
        """
    )


def render_strategy_simulator(store: AnalyticsStore) -> None:
    # Title: Render the Retention Strategy Simulator page
    # Explanation: Compare targeting strategies, optional segment-level economics, and sensitivity.
    render_intro(
        "Financial decision support",
        "Retention strategy simulator",
        "Compare targeting strategies and model financial trade-offs.",
        "✧ Discuss with Copilot",
        "copilot",
        "intro_strategy",
    )
    for widget_key, state_key in (
        ("w_budget", "budget"),
        ("w_cost", "offer_cost"),
        ("w_effect", "effect_pct"),
        ("w_adv_mode", "advanced_mode"),
    ):
        _bind_widget(widget_key, state_key)

    with st.container(key="card_assumptions"):
        mode_pill = "Advanced segment mode" if st.session_state["advanced_mode"] else "Uniform baseline mode"
        render_html(
            f"""
            <div class="cardhead"><div><div class="riq-h2">Scenario assumptions</div>
            <div class="sub">All outcomes are hypothetical scenario simulations; intervention effectiveness is an assumption, not an observed treatment effect.</div></div>
            <span class="pill blue">{mode_pill}</span></div>
            """
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("Retention budget ($)", min_value=0.0, max_value=1_000_000.0, step=500.0, format="%.0f", key="w_budget", on_change=_sync_widget, args=("w_budget", "budget"))
        with c2:
            st.number_input(
                "Uniform offer cost per customer ($)",
                min_value=1.0,
                max_value=1_000.0,
                step=1.0,
                format="%.2f",
                key="w_cost",
                on_change=_sync_widget,
                args=("w_cost", "offer_cost"),
                disabled=bool(st.session_state["advanced_mode"]),
            )
        with c3:
            st.number_input(
                "Assumed relative risk reduction (%)",
                min_value=0.0,
                max_value=100.0,
                step=5.0,
                format="%.0f",
                key="w_effect",
                on_change=_sync_widget,
                args=("w_effect", "effect_pct"),
                disabled=bool(st.session_state["advanced_mode"]),
            )

        with st.expander("Advanced scenario mode — configurable segment-level margins, costs & effectiveness"):
            st.checkbox(
                "Enable segment-level unit economics (hypothetical scenario inputs; breaks uniform affine tie between Revenue-based and Profit-based rankings)",
                key="w_adv_mode",
                on_change=_sync_widget,
                args=("w_adv_mode", "advanced_mode"),
            )
            t_cols = st.columns(4)
            for idx, tier in enumerate(TIERS):
                _bind_widget(f"w_adv_margin_{tier}", f"adv_margin_{tier}")
                _bind_widget(f"w_adv_cost_{tier}", f"adv_cost_{tier}")
                _bind_widget(f"w_adv_effect_{tier}", f"adv_effect_{tier}")
                with t_cols[idx]:
                    render_html(f"<div class='riq-h3' style='margin-top:4px'>{tier} plan</div>")
                    st.number_input(
                        f"{tier} margin (%)",
                        min_value=5.0,
                        max_value=100.0,
                        step=5.0,
                        format="%.0f",
                        key=f"w_adv_margin_{tier}",
                        on_change=_sync_widget,
                        args=(f"w_adv_margin_{tier}", f"adv_margin_{tier}"),
                    )
                    st.number_input(
                        f"{tier} offer cost ($)",
                        min_value=0.0,
                        max_value=1_000.0,
                        step=5.0,
                        format="%.0f",
                        key=f"w_adv_cost_{tier}",
                        on_change=_sync_widget,
                        args=(f"w_adv_cost_{tier}", f"adv_cost_{tier}"),
                    )
                    st.number_input(
                        f"{tier} assumed effect (%)",
                        min_value=0.0,
                        max_value=100.0,
                        step=5.0,
                        format="%.0f",
                        key=f"w_adv_effect_{tier}",
                        on_change=_sync_widget,
                        args=(f"w_adv_effect_{tier}", f"adv_effect_{tier}"),
                    )

        foot_mode = (
            "Segment-level hypothetical margins, costs, and assumed effectiveness active."
            if st.session_state["advanced_mode"]
            else f"Uniform contribution margin {DEFAULT_CONTRIBUTION_MARGIN_RATE:.0%}."
        )
        render_html(
            f"<div class='sub'>Cohort: 96,800 active customers. {foot_mode} Cross-sectional churn propensity paired with "
            f"{DEFAULT_HORIZON_MONTHS}-month annualized recurring billing; contact capacity capped at 50% of cohort.</div>"
        )

    cfg = current_assumptions()
    data = strategy_data(
        cfg.budget,
        cfg.offer_cost,
        cfg.intervention_effectiveness,
        _overrides_cache_key(cfg.segment_overrides),
    )
    strategies = data["sim"]["strategy_comparison"]
    equivalence = data["sim"]["strategy_equivalence"]
    exp_base = data["sim"]["non_ml_expensive_baseline"]
    best = max(strategies, key=lambda s: s["expected_incremental_profit"])
    roi = f"{best['expected_roi']:.2f}×" if best["expected_roi"] is not None else "—"
    render_html(
        "<div class='cards' style='margin-top:16px'>"
        + metric_card("Customers targeted", f"{best['customers_selected']:,}", f"{STRATEGY_SHORT[best['strategy']]} strategy · best expected profit")
        + metric_card("Offer cost", usd(best["intervention_cost"]), f"{best['budget_utilization_pct'] * 100:.0f}% of {usd(cfg.budget)} budget")
        + metric_card("Expected incremental profit", usd(best["expected_incremental_profit"]), f"Retained margin {usd(best['expected_retained_margin'])} − offer cost", negative=best["expected_incremental_profit"] < 0)
        + metric_card("Expected ROI", roi, "Incremental profit / offer cost")
        + "</div>"
    )

    left, right = st.columns([1.55, 1], gap="medium")
    with left:
        items = [
            (STRATEGY_SHORT[s["strategy"]], float(s["expected_incremental_profit"]), usd_compact(float(s["expected_incremental_profit"])))
            for s in strategies
        ]
        no_ml = exp_base.get("most_expensive_no_ml")
        if no_ml:
            items.append(
                (
                    f"Top-{no_ml['customers_selected']} Expensive (No ML)",
                    float(no_ml["paid_offer_expected_profit"]),
                    usd_compact(float(no_ml["paid_offer_expected_profit"])),
                )
            )
        rows_html = "".join(
            f"<tr><td>{STRATEGY_SHORT[s['strategy']]}</td><td class='r'>{s['customers_selected']:,}</td>"
            f"<td class='r'>{usd(s['expected_retained_revenue'])}</td>"
            f"<td class='r {'risk' if s['expected_incremental_profit'] < 0 else ''}'>{usd(s['expected_incremental_profit'])}</td>"
            f"<td class='r'>{s['negative_profit_customers_selected']:,}</td></tr>"
            for s in strategies
        )
        if no_ml:
            rows_html += (
                f"<tr><td>Most Expensive (No ML Baseline)</td><td class='r'>{no_ml['customers_selected']:,}</td>"
                f"<td class='r'>{usd(no_ml['expected_retained_revenue'])}</td>"
                f"<td class='r {'risk' if no_ml['paid_offer_expected_profit'] < 0 else ''}'>{usd(no_ml['paid_offer_expected_profit'])}</td>"
                f"<td class='r'>{no_ml['negative_profit_customers']:,}</td></tr>"
            )
        render_html(
            f"""
            <div class="card" style="height:100%"><div class="cardhead"><div><div class="riq-h2">Strategy comparison</div>
            <div class="sub">Expected incremental profit after offer cost · includes non-ML highest-billing heuristic baseline</div></div></div>
            {bar_rows(items)}
            <div class="tablewrap" style="margin-top:16px"><table class="riq-table"><thead><tr><th>Strategy</th><th class="r">Customers</th>
            <th class="r">Retained revenue</th><th class="r">Incremental profit</th><th class="r">Negative-profit offers</th></tr></thead>
            <tbody>{rows_html}</tbody></table></div>
            <div class="note"><b>Why Revenue-based & Profit-based coincide or diverge:</b> {esc(equivalence['active_scenario_explanation'])}</div></div>
            """
        )
    with right:
        with st.container(key="insight_strategy"):
            render_strategy_insight(strategies, best, cfg, exp_base)

    current_row = "<tr style='background:#f4f2ff'>"
    sens_rows = "".join(
        (current_row if abs(row["effectiveness"] - cfg.intervention_effectiveness) < 1e-9 and not cfg.has_segment_overrides else "<tr>")
        + f"<td>{row['effectiveness']:.0%}</td><td class='r'>{row['customers_selected']:,}</td>"
        f"<td class='r'>{usd(row['intervention_cost'])}</td><td class='r'>{usd(row['expected_retained_revenue'])}</td>"
        f"<td class='r {'risk' if row['expected_incremental_profit'] < 0 else ''}'>{usd(row['expected_incremental_profit'])}</td>"
        f"<td class='r'>{(str(round(row['expected_roi'], 2)) + '×') if row['expected_roi'] is not None else '—'}</td></tr>"
        for row in data["sensitivity"]
    )
    render_html(
        f"""
        <div class="card" style="margin-top:16px"><div class="riq-h2" style="margin-bottom:6px">Sensitivity analysis</div>
        <div class="sub" style="margin-bottom:10px">Profit-based targeting across assumed relative churn-risk reductions (hypothetical treatment effects).</div>
        <div class="tablewrap"><table class="riq-table"><thead><tr><th>Relative risk reduction</th><th class="r">Customers targeted</th>
        <th class="r">Offer cost</th><th class="r">Expected retained revenue</th><th class="r">Expected incremental profit</th><th class="r">ROI</th></tr></thead>
        <tbody>{sens_rows}</tbody></table></div></div>
        """
    )
    render_model_methodology_section(store)


def render_strategy_insight(
    strategies: list[dict[str, Any]],
    best: dict[str, Any],
    cfg: FinancialAssumptions,
    exp_base: dict[str, Any],
) -> None:
    # Title: Render the decision insight card for the strategy simulator
    # Explanation: Explain optimal allocation, negative-profit gating, and ML value over billing rules.
    by_name = {s["strategy"]: s for s in strategies}
    prob = by_name["highest_churn_probability"]
    profit = by_name["highest_incremental_profit"]
    no_ml = exp_base.get("most_expensive_no_ml", {})
    if best["expected_incremental_profit"] <= 0:
        headline = "Avoid paid offers under these assumptions"
        text = (
            "No targeting rule yields positive expected profit under the current offer cost and assumed effectiveness. "
            "Use zero-marginal-cost automated product/email nudges instead."
        )
    else:
        headline = f"{STRATEGY_SHORT[best['strategy']]} targeting"
        unspent = cfg.budget - profit["intervention_cost"]
        eff_label = "segment-level assumed" if cfg.has_segment_overrides else f"{cfg.intervention_effectiveness:.0%} assumed"
        text = (
            f"Under {eff_label} churn-risk reduction, {STRATEGY_SHORT[best['strategy']]} targeting selects "
            f"{best['customers_selected']:,} customers for {usd(best['expected_incremental_profit'])} expected incremental profit. "
            + (f"It leaves {usd(unspent)} unspent rather than funding negative-profit offers. " if profit["negative_profit_prevented"] and unspent > 0 else "")
            + f"Risk-only targeting earns {usd(prob['expected_incremental_profit'])} ({prob['negative_profit_customers_selected']:,} negative-EV offers)"
            + (f", and targeting the {no_ml['customers_selected']:,} most expensive accounts without ML yields {usd(no_ml['paid_offer_expected_profit'])}." if no_ml else ".")
        )
    render_html(
        f"""
        <div class="eyebrow">✧ Decision insight</div><div class="riq-h2">Recommended allocation</div>
        <div class="big">{esc(headline)}</div><div class="insight-text">{esc(text)}</div>
        <div class="action"><strong>01</strong><span>Validate assumed effectiveness with a 50/50 randomized holdout before scaling paid offers.</span></div>
        <div class="action"><strong>02</strong><span>Enable Advanced Scenario Mode on the left to test heterogeneous tier margins, costs, and effectiveness.</span></div>
        """
    )


def get_session_agent(store: AnalyticsStore) -> RevenueIQAgent:
    # Title: Retrieve or create the session-scoped RevenueIQAgent
    # Explanation: Keep the deterministic copilot and its multi-turn context across reruns.
    agent: RevenueIQAgent | None = st.session_state.get("agent")
    if agent is None:
        agent = RevenueIQAgent(store=store, default_assumptions=current_assumptions())
        st.session_state["agent"] = agent
    return agent


def reset_chat() -> None:
    # Title: Start a new copilot conversation
    # Explanation: Clear chat history and conversation context using current simulator assumptions.
    st.session_state["chat_history"] = []
    agent: RevenueIQAgent | None = st.session_state.get("agent")
    if agent is not None:
        agent.reset_context(default_assumptions=current_assumptions())


def _table_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    # Title: Build an Arrow-safe DataFrame from tool table rows
    # Explanation: Columns mixing text and numbers (e.g. feature values) are rendered as text.
    frame = pd.DataFrame(rows)
    for col in frame.columns:
        if frame[col].dtype == object and frame[col].map(type).nunique() > 1:
            frame[col] = frame[col].astype(str)
    return frame


def _response_mode_label(audit: Any) -> str:
    # Title: Format executive badge label for a completed Copilot turn
    # Explanation: Label deterministic answers, guardrail responses, and optional LLM turns.
    if audit.mode == "llm_tool_calling":
        return f"Optional LLM · {audit.model_name}"
    if audit.mode == "guardrail_refusal":
        return "Scope & Security Guardrail"
    return f"{audit.intent} · Deterministic" if audit.intent else "Deterministic Analytics"


def render_ai_bubble(index: int, response: Any) -> None:
    # Title: Render structured executive copilot response card
    # Explanation: Present concise recommendation, 3 KPI cards, primary visual, actions, and expandable audit.
    audit = response.audit
    mode_label = _response_mode_label(audit)
    mode_cls = "blue" if audit.mode == "llm_tool_calling" else ("red" if audit.mode == "guardrail_refusal" else "violet")

    with st.container(key=f"abubble_{index}"):
        render_html(
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:6px'>"
            f"<span class='eyebrow' style='margin:0'>Executive recommendation</span>"
            f"<span class='pill {mode_cls}'>{esc(mode_label)}</span></div>"
        )
        rec_text = response.executive_recommendation or response.answer_markdown
        st.markdown(rec_text.replace("$", "\\$"))

        if response.kpis:
            cards_markup = "".join(
                metric_card(esc(k.label), esc(k.value), esc(k.subtext), negative=k.negative)
                for k in response.kpis[:3]
            )
            render_html(f"<div class='cards cards-3'>{cards_markup}</div>")

        shown_primary_table = False
        shown_primary_chart = False
        if response.tables and len(response.tables[0].get("rows", [])) <= 8:
            tbl0 = response.tables[0]
            render_html(f"<div class='riq-h3'>{esc(tbl0['title'])}</div>")
            st.dataframe(_table_frame(tbl0["rows"]), hide_index=True, key=f"chat_tbl_inline_{index}", width="stretch")
            shown_primary_table = True
        elif response.charts:
            fig0 = render_chart_spec(response.charts[0])
            if fig0 is not None:
                st.plotly_chart(fig0, key=f"chat_chart_inline_{index}", width="stretch")
                shown_primary_chart = True

        if response.implications_markdown:
            render_html("<div class='riq-h3'>Financial & business implications</div>")
            st.markdown(response.implications_markdown.replace("$", "\\$"))

        if response.actions_markdown:
            render_html("<div class='riq-h3'>Recommended actions</div>")
            st.markdown(response.actions_markdown.replace("$", "\\$"))

        tools = " · ".join(t["tool"] for t in audit.tools_used) or "no tools executed"
        render_html(f"<div class='tools'>✓ Grounded via: {esc(tools)} · {audit.customers_analyzed:,} customers analyzed</div>")

        extra_charts = response.charts[1:] if shown_primary_chart else response.charts
        extra_tables = response.tables[1:] if shown_primary_table else response.tables
        with st.expander("Detailed calculations, assumptions & tool trace"):
            if response.details_markdown:
                st.markdown(response.details_markdown.replace("$", "\\$"))
            for c_idx, spec in enumerate(extra_charts):
                fig = render_chart_spec(spec)
                if fig is not None:
                    st.plotly_chart(fig, key=f"chat_chart_{index}_{c_idx}", width="stretch")
            for t_idx, table in enumerate(extra_tables):
                st.markdown(f"**{table['title']}**".replace("$", "\\$"))
                st.dataframe(_table_frame(table["rows"]), hide_index=True, key=f"chat_tbl_{index}_{t_idx}", width="stretch")
            st.json(
                {
                    "mode": audit.mode,
                    "engine": audit.model_name,
                    "recognized_intent": audit.intent,
                    "interpreted_question": audit.interpreted_question,
                    "tools_used": audit.tools_used,
                    "filters_applied": audit.filters_applied or {"scope": "active"},
                    "customers_analyzed": audit.customers_analyzed,
                    "financial_assumptions": audit.financial_assumptions,
                    "metric_definitions": audit.metric_definitions,
                },
                expanded=False,
            )


def render_copilot(store: AnalyticsStore) -> None:
    # Title: Render the Intelligent Analytics Copilot page
    # Explanation: Provide deterministic conversational analytics with context and grounding guarantees.
    agent = get_session_agent(store)
    left, right = st.columns([4.6, 1.8], vertical_alignment="bottom")
    with left:
        render_html(
            "<div class='eyebrow'>Conversational analytics</div><div class='riq-h1'>Intelligent Analytics Copilot</div>"
            "<div class='sub'>Ask free-form business questions, follow up across turns and evaluate retention decisions.</div>"
        )
    with right:
        render_html("<div style='text-align:right;padding-bottom:8px'><span class='pill blue'>Deterministic engine · No API keys</span></div>")

    history: list[tuple[str, Any]] = st.session_state["chat_history"]
    chat_col, side_col = st.columns([1, 0.32], gap="medium")

    with side_col:
        with st.container(key="card_suggest"):
            render_html("<div class='riq-h2'>Suggested questions</div><div class='sub'>Explore executive, ML and financial decisions.</div>")
            for idx, question in enumerate(SUGGESTED_QUESTIONS):
                with st.container(key=f"suggest_{idx}"):
                    st.button(question, key=f"suggest_btn_{idx}", on_click=go_to, args=("copilot", question), width="stretch")
        with st.container(key="card_grounded"):
            render_html(
                """
                <div class="riq-h2">Grounded analytics</div>
                <div class="action"><strong>✓</strong><span>Intent classification, synonyms & entity extraction</span></div>
                <div class="action"><strong>✓</strong><span>11 validated Python tools; every number is computed, never generated</span></div>
                <div class="action"><strong>✓</strong><span>Follow-ups reuse customer, segment & scenario context</span></div>
                <div class="action"><strong>✓</strong><span>Expandable calculations, horizon notes & tool trace</span></div>
                <div class="action"><strong>✓</strong><span>Prompt-injection, SQL and ungrounded-claim protection</span></div>
                """
            )
            ctx = agent.context
            adv_txt = " · advanced tier mode" if ctx.last_assumptions.has_segment_overrides else ""
            render_html(
                f"<div class='note'>Active session context: customer <b>{esc(ctx.last_customer_id or '—')}</b> · budget <b>{usd(ctx.last_assumptions.budget)}</b> · "
                f"offer <b>{usd(ctx.last_assumptions.offer_cost)}</b> · effect <b>{ctx.last_assumptions.intervention_effectiveness:.0%}</b>{adv_txt}</div>"
            )

    with chat_col:
        with st.container(key="card_chat"):
            head_l, head_r = st.columns([4, 1], vertical_alignment="center")
            with head_l:
                render_html(
                    "<div class='riq-h2'><span class='spark'>✧</span> Intelligent Analytics Copilot</div>"
                    "<div class='sub'>Deterministic intent routing over the churn model, SHAP explanations and financial engine</div>"
                )
            with head_r:
                st.button("New chat", key="new_chat", on_click=reset_chat, width="stretch")
            log = st.container()
            with st.form("chat_form", clear_on_submit=True, border=False):
                in_col, send_col = st.columns([6, 1], vertical_alignment="bottom")
                with in_col:
                    typed = st.text_input(
                        "Message",
                        placeholder="Ask about revenue exposure, churn drivers, ML vs heuristics, or retention budgets…",
                        label_visibility="collapsed",
                        max_chars=1000,
                    )
                with send_col:
                    sent = st.form_submit_button("Send ↑", type="primary", width="stretch")

            question = (typed.strip() if sent and typed and typed.strip() else None) or st.session_state.pop("pending_question", None)
            with log:
                with st.container(key="abubble_welcome"):
                    render_html(
                        "<b>Hi! I'm the Intelligent Analytics Copilot.</b><p style='font-size:13px;margin:5px 0 0'>Ask in plain English about "
                        "individual accounts, segment risk, revenue exposure, retention budgets, or whether the ML model beats simple "
                        "billing heuristics. Follow-ups like <i>“what about Premium?”</i> or <i>“what if the offer costs $35?”</i> reuse context.</p>"
                        "<div class='tools'>Deterministic engine: intent classification + entity extraction route each question to "
                        "11 validated tools. Runs fully offline with no API keys; every figure is computed by the model and financial engine.</div>"
                    )
                if question:
                    if not history:
                        agent.sync_assumptions(current_assumptions())
                    with st.spinner("Running analytical tools…"):
                        response = agent.ask(question)
                    history.append((question, response))
                for idx, (user_text, response) in enumerate(history):
                    with st.container(key=f"ububble_{idx}"):
                        st.markdown(user_text.replace("$", "\\$"))
                    render_ai_bubble(idx, response)


def main() -> None:
    # Title: Launch RevenueIQ Streamlit application
    # Explanation: Wire styles, cached analytics store, sidebar navigation, topbar, and the four pages.
    st.set_page_config(page_title=APP_TITLE, page_icon="◈", layout="wide", initial_sidebar_state="expanded")
    st.markdown(STYLES, unsafe_allow_html=True)
    init_state()
    store = load_cached_store()
    page = render_sidebar(store)
    render_topbar(page)

    if page == "overview":
        render_overview(store)
    elif page == "customers":
        render_customer_explorer(store)
    elif page == "strategy":
        render_strategy_simulator(store)
    else:
        render_copilot(store)

    test_ap = store.summary.get("test_average_precision")
    test_auc = store.summary.get("test_roc_auc")
    metrics_text = (
        f" · Test AP {float(test_ap):.3f} · Test ROC-AUC {float(test_auc):.3f}"
        if test_ap is not None and test_auc is not None
        else ""
    )
    render_html(
        f"<div class='foot'>RevenueIQ · Portfolio project · Public synthetic SaaS churn snapshot (100,000 customers){metrics_text} · "
        "Predictions and scenarios are estimates, not observed causal outcomes. No live company data.</div>"
    )


if __name__ == "__main__":
    main()
