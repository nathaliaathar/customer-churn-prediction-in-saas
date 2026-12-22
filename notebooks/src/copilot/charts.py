# Title: Build Plotly executive charts for RevenueIQ dashboard and AI Copilot
# Explanation: Render consistent SaaS-styled charts from deterministic tool and finance outputs.

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = {
    "navy": "#0F172A",
    "indigo": "#4F46E5",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#E11D48",
    "slate": "#64748B",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
}


def _apply_theme(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    # Title: Apply clean SaaS executive styling to a Plotly figure
    # Explanation: Standardize fonts, margins, gridlines, and hover formatting across views.
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["navy"], family="Inter, system-ui, sans-serif"), x=0.0),
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["bg"],
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=PALETTE["navy"]),
        height=height,
        margin=dict(l=24, r=24, t=52, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["grid"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    return fig


def chart_revenue_breakdown(records: list[dict[str, Any]], title: str) -> go.Figure:
    # Title: Plot expected revenue at risk and predicted churn rate by segment
    # Explanation: Pair dollar exposure bars with average churn rate markers on a secondary axis.
    df = pd.DataFrame(records)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=df["segment"],
            y=df["expected_revenue_at_risk"],
            name="Expected Revenue at Risk ($)",
            marker_color=PALETTE["indigo"],
            hovertemplate="%{x}<br>Revenue at Risk: $%{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["segment"],
            y=df["avg_churn_probability"] * 100.0,
            name="Avg Churn Probability (%)",
            mode="lines+markers",
            marker=dict(size=9, color=PALETTE["coral"]),
            line=dict(width=2.5, color=PALETTE["coral"]),
            hovertemplate="%{x}<br>Avg Churn Risk: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    _apply_theme(fig, title, height=370)
    fig.update_yaxes(title_text="Expected 12m Revenue at Risk ($)", tickprefix="$", secondary_y=False)
    fig.update_yaxes(title_text="Avg Predicted Churn (%)", ticksuffix="%", showgrid=False, secondary_y=True)
    return fig


def chart_risk_concentration(cohort: pd.DataFrame) -> go.Figure:
    # Title: Plot cumulative expected revenue-at-risk capture curve
    # Explanation: Show how targeting a small top fraction of accounts captures disproportionate exposure.
    if len(cohort) == 0:
        return _apply_theme(go.Figure(), "Cumulative Revenue-at-Risk Concentration")
    ordered = np.sort(cohort["expected_revenue_at_risk"].to_numpy(dtype=float))[::-1]
    total = ordered.sum()
    steps = np.unique(np.linspace(0, len(ordered), 101, dtype=int))
    cum = np.concatenate([[0.0], np.cumsum(ordered)])
    x_pct = (steps / len(ordered)) * 100.0
    y_pct = (cum[steps] / total * 100.0) if total > 0 else np.zeros_like(x_pct)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=y_pct,
            mode="lines",
            name="Risk × Revenue Ranking",
            line=dict(color=PALETTE["indigo"], width=3),
            fill="tozeroy",
            fillcolor="rgba(79, 70, 229, 0.10)",
            hovertemplate="Top %{x:.1f}% of accounts<br>Captures %{y:.1f}% of Revenue at Risk<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            name="Uniform Baseline",
            line=dict(color=PALETTE["slate"], width=1.5, dash="dash"),
        )
    )
    _apply_theme(fig, "Revenue-at-Risk Concentration Curve", height=370)
    fig.update_xaxes(title_text="% of Active Customers Ranked by Exposure", ticksuffix="%")
    fig.update_yaxes(title_text="% of Total Expected Revenue at Risk", ticksuffix="%")
    return fig


def chart_customer_shap(drivers: list[dict[str, Any]], title: str) -> go.Figure:
    # Title: Plot horizontal SHAP log-odds attributions for one customer
    # Explanation: Color risk-increasing drivers crimson and protective drivers teal.
    df = pd.DataFrame(drivers).iloc[::-1]
    colors = [PALETTE["coral"] if v > 0 else PALETTE["teal"] for v in df["shap_log_odds"]]
    labels = [f"{r['label']} ({r['customer_value']})" for _, r in df.iterrows()]

    fig = go.Figure(
        go.Bar(
            x=df["shap_log_odds"],
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>SHAP log-odds: %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1, line_color=PALETTE["navy"])
    _apply_theme(fig, title, height=380)
    fig.update_xaxes(title_text="SHAP Contribution (Log-Odds Impact on Churn Ranker)", showgrid=True, gridcolor=PALETTE["grid"])
    fig.update_yaxes(showgrid=False)
    return fig


def chart_segment_drivers(drivers: list[dict[str, Any]], title: str) -> go.Figure:
    # Title: Plot top segment-level mean absolute SHAP drivers
    # Explanation: Highlight which behavioral attributes carry the strongest predictive weight in a cohort.
    df = pd.DataFrame(drivers).iloc[::-1]
    colors = [PALETTE["coral"] if v > 0.01 else PALETTE["indigo"] for v in df["mean_signed_shap"]]
    fig = go.Figure(
        go.Bar(
            x=df["mean_abs_shap"],
            y=df["label"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>Mean |SHAP|: %{x:.3f}<extra></extra>",
        )
    )
    _apply_theme(fig, title, height=360)
    fig.update_xaxes(title_text="Mean |SHAP| Attribution (Model Association)", showgrid=True, gridcolor=PALETTE["grid"])
    return fig


def chart_segment_comparison(segments: list[dict[str, Any]], title: str) -> go.Figure:
    # Title: Compare segments on revenue at risk and predicted churn rate
    # Explanation: Visualize side-by-side cohort exposure and average churn probability.
    df = pd.DataFrame([s for s in segments if s.get("status") == "ok"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=df["segment_name"],
            y=df["expected_revenue_at_risk"],
            name="Expected Revenue at Risk ($)",
            marker_color=PALETTE["indigo"],
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["segment_name"],
            y=df["avg_predicted_churn_probability"] * 100.0,
            name="Avg Predicted Churn (%)",
            mode="lines+markers",
            marker=dict(size=10, color=PALETTE["coral"]),
            line=dict(width=2.5, color=PALETTE["coral"]),
        ),
        secondary_y=True,
    )
    _apply_theme(fig, title, height=370)
    fig.update_yaxes(title_text="Expected 12m Revenue at Risk ($)", tickprefix="$", secondary_y=False)
    fig.update_yaxes(title_text="Avg Predicted Churn (%)", ticksuffix="%", showgrid=False, secondary_y=True)
    return fig


def chart_strategy_comparison(records: list[dict[str, Any]], title: str) -> go.Figure:
    # Title: Compare retention strategies across cost, retained revenue, and net profit
    # Explanation: Show financial trade-offs between profit, revenue-at-risk, and probability targeting.
    df = pd.DataFrame(records)
    short_names = {
        "highest_incremental_profit": "1. Incremental Profit (Gated)",
        "highest_revenue_at_risk": "2. Revenue at Risk",
        "highest_churn_probability": "3. Churn Probability",
    }
    x = [short_names.get(s, s) for s in df["strategy"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Expected Retained Revenue", x=x, y=df["expected_retained_revenue"], marker_color=PALETTE["indigo"]))
    fig.add_trace(go.Bar(name="Intervention Cost", x=x, y=df["intervention_cost"], marker_color=PALETTE["amber"]))
    fig.add_trace(go.Bar(name="Expected Incremental Profit", x=x, y=df["expected_incremental_profit"], marker_color=PALETTE["teal"]))
    fig.update_layout(barmode="group")
    _apply_theme(fig, title, height=380)
    fig.update_yaxes(title_text="USD ($)", tickprefix="$")
    return fig


def chart_budget_frontier(records: list[dict[str, Any]], title: str) -> go.Figure:
    # Title: Plot expected incremental profit across retention budget levels
    # Explanation: Illustrate diminishing marginal returns and positive-EV budget saturation.
    df = pd.DataFrame(records)
    fig = go.Figure()
    color_map = {
        "highest_incremental_profit": PALETTE["teal"],
        "highest_revenue_at_risk": PALETTE["indigo"],
        "highest_churn_probability": PALETTE["coral"],
    }
    if "strategy" in df.columns and df["strategy"].nunique() > 1:
        for strat, grp in df.groupby("strategy"):
            grp = grp.sort_values("budget")
            fig.add_trace(
                go.Scatter(
                    x=grp["budget"],
                    y=grp["expected_incremental_profit"],
                    mode="lines+markers",
                    name=grp["strategy_label"].iloc[0],
                    line=dict(width=2.5, color=color_map.get(str(strat), PALETTE["indigo"])),
                )
            )
    else:
        df = df.sort_values("budget")
        fig.add_trace(
            go.Scatter(
                x=df["budget"],
                y=df["expected_incremental_profit"],
                mode="lines+markers",
                name="Expected Incremental Profit",
                line=dict(width=3, color=PALETTE["teal"]),
            )
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color=PALETTE["slate"])
    _apply_theme(fig, title, height=370)
    fig.update_xaxes(title_text="Available Retention Budget ($)", tickprefix="$", showgrid=True, gridcolor=PALETTE["grid"])
    fig.update_yaxes(title_text="Expected Incremental Profit ($)", tickprefix="$")
    return fig


def chart_sensitivity_heatmap(grid_df: pd.DataFrame) -> go.Figure:
    # Title: Plot 2D sensitivity heatmap of expected incremental profit
    # Explanation: Stress-test retention profit across assumed effectiveness and per-customer offer cost.
    piv = grid_df.pivot(
        index="intervention_effectiveness",
        columns="offer_cost",
        values="expected_incremental_profit",
    ).sort_index(ascending=True)

    x_labels = [f"${c:,.0f}" for c in piv.columns]
    y_labels = [f"{r * 100:.0f}%" for r in piv.index]
    z = piv.to_numpy()

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            colorscale="Tealrose_r",
            zmid=0.0,
            text=[[f"${v:,.0f}" for v in row] for row in z],
            texttemplate="%{text}",
            hovertemplate="Offer Cost: %{x}<br>Effectiveness: %{y}<br>Expected Profit: $%{z:,.0f}<extra></extra>",
        )
    )
    _apply_theme(fig, "Sensitivity Analysis: Expected Profit by Offer Cost & Effectiveness", height=390)
    fig.update_xaxes(title_text="Retention Offer Cost per Customer")
    fig.update_yaxes(title_text="Assumed Intervention Effectiveness")
    return fig


def chart_tier_allocation(records: list[dict[str, Any]], title: str) -> go.Figure:
    # Title: Plot budget spend and expected profit across subscription tiers
    # Explanation: Show how value-based targeting concentrates capital in higher-ARPU plans.
    df = pd.DataFrame(records)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Budget Allocated ($)", x=df["subscription_tier"], y=df["budget_allocated"], marker_color=PALETTE["amber"]))
    fig.add_trace(go.Bar(name="Expected Incremental Profit ($)", x=df["subscription_tier"], y=df["expected_incremental_profit"], marker_color=PALETTE["teal"]))
    fig.update_layout(barmode="group")
    _apply_theme(fig, title, height=350)
    fig.update_yaxes(title_text="USD ($)", tickprefix="$")
    return fig


def render_chart_spec(spec: dict[str, Any]) -> go.Figure | None:
    # Title: Convert a copilot chart specification dictionary into a Plotly figure
    # Explanation: Allow chat responses to dynamically attach interactive charts.
    kind = spec.get("type")
    title = spec.get("title", "Analytical Chart")
    data = spec.get("data", [])
    if not data:
        return None
    if kind == "shap_bar":
        return chart_customer_shap(data, title)
    if kind == "segment_comparison":
        return chart_segment_comparison(data, title)
    if kind == "revenue_breakdown":
        return chart_revenue_breakdown(data, title)
    if kind == "segment_drivers":
        return chart_segment_drivers(data, title)
    if kind == "strategy_comparison":
        return chart_strategy_comparison(data, title)
    if kind == "budget_frontier":
        return chart_budget_frontier(data, title)
    if kind == "tier_allocation":
        return chart_tier_allocation(data, title)
    return None
