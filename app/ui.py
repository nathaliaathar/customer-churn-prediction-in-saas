import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

VIOLET = "#6D28D9"
VIOLET_DARK = "#5B21B6"
VIOLET_DEEP = "#4C1D95"
WHITE = "#FFFFFF"
LAVENDER = "#8D7AA8"
LILAC = "#EDE7F6"
MIST = "#F7F5FA"
POSITIVE = "#1E765B"
POSITIVE_BG = "#EFF8F3"
POSITIVE_BORDER = "#C4E2D1"
NEGATIVE = "#B23D50"
NEGATIVE_BG = "#FDF2F4"
NEGATIVE_BORDER = "#F2CCD3"
GREY_50 = "#FAF9FC"
GREY_100 = "#F3F1F6"
GREY_200 = "#E3DFE8"
GREY_400 = "#A49CAD"
GREY_500 = "#746B7F"
GREY_700 = "#463E50"
GREY_900 = "#21192B"
WARNING = "#8A6100"
WARNING_BG = "#FFF8E1"
WARNING_BORDER = "#F3DFA2"
HIGHLIGHT = "#6D28D9"
MUTED_BAR = "#E1E1E1"

TIER_STYLES = {
    "High": (NEGATIVE, NEGATIVE_BG, NEGATIVE_BORDER),
    "Medium": (VIOLET_DARK, LILAC, LAVENDER),
    "Low": (POSITIVE, POSITIVE_BG, POSITIVE_BORDER),
}

TONE_STYLES = {
    "negative": (NEGATIVE, NEGATIVE_BG, NEGATIVE_BORDER),
    "positive": (POSITIVE, POSITIVE_BG, POSITIVE_BORDER),
    "warning": (WARNING, WARNING_BG, WARNING_BORDER),
    "neutral": (GREY_500, GREY_100, GREY_200),
    "muted": (GREY_400, GREY_50, GREY_200),
}

CSS = f"""
<style>
.block-container {{padding-top: 2rem;}}
[data-testid="stSidebar"] {{background-color: {MIST}; border-right: 1px solid {GREY_200};}}
h1, h2, h3, h4 {{color: {GREY_900};}}
.brand-bar {{
    background: {VIOLET_DEEP}; color: {WHITE}; border-radius: 12px;
    padding: 18px 24px; margin-bottom: 20px;
}}
.brand-bar .eyebrow {{font-size: 12px; letter-spacing: .08em; text-transform: uppercase; opacity: .8;}}
.brand-bar .title {{font-size: 26px; font-weight: 700; margin-top: 2px;}}
.brand-bar .subtitle {{font-size: 14px; opacity: .9; margin-top: 4px;}}
.card {{
    background: {WHITE}; border: 1px solid {GREY_200}; border-radius: 12px;
    padding: 16px 18px; height: 100%; min-height: 150px;
}}
.card .label {{color: {GREY_500}; font-size: 13px;}}
.card .value {{color: {GREY_900}; font-size: 26px; font-weight: 700; margin-top: 4px;}}
.card .note {{color: {GREY_500}; font-size: 12px; margin-top: 4px;}}
.field {{
    background: {WHITE}; border: 1px solid {GREY_200}; border-left-width: 4px;
    border-radius: 10px; padding: 10px 14px; margin-bottom: 10px;
}}
.field .label {{color: {GREY_500}; font-size: 12px;}}
.field .value {{color: {GREY_900}; font-size: 18px; font-weight: 600;}}
.field .note {{font-size: 12px; margin-top: 2px;}}
.badge {{
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px;
    font-weight: 600; border: 1px solid; margin-right: 6px;
}}
.playbook {{
    background: {MIST}; border: 1px solid {GREY_200}; border-left: 4px solid {VIOLET};
    border-radius: 10px; padding: 10px 14px; margin-bottom: 8px;
}}
.playbook .name {{color: {VIOLET_DEEP}; font-weight: 700; font-size: 14px;}}
.playbook .action {{color: {GREY_700}; font-size: 13px;}}
.muted {{color: {GREY_500}; font-size: 13px;}}
.banner {{width: 100%; border-radius: 12px; display: block;}}
.intro {{color: {VIOLET_DEEP}; font-size: 16px; font-weight: 500; margin: 4px 0 18px;}}
.coach {{
    background: {WHITE}; border: 1px solid {GREY_200}; border-left: 5px solid {VIOLET};
    border-radius: 12px; padding: 16px 18px; margin-bottom: 8px;
}}
.coach .step {{color: {VIOLET_DEEP}; font-size: 12px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;}}
.coach .title {{color: {GREY_900}; font-size: 18px; font-weight: 700; margin: 4px 0 6px;}}
.coach .body {{color: {GREY_700}; font-size: 14px; line-height: 1.5;}}
.coach .body p {{margin: 0 0 8px;}}
.card .share {{margin-top: 8px;}}
[class*="st-key-chart-card"] {{
    background: {WHITE}; border: 1px solid {GREY_200}; border-radius: 12px; padding: 12px 14px;
}}
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def brand_bar(title, subtitle, eyebrow="Customer success · Churn risk"):
    st.markdown(
        f"""<div class="brand-bar"><div class="eyebrow">{html.escape(eyebrow)}</div>
        <div class="title">{html.escape(title)}</div>
        <div class="subtitle">{html.escape(subtitle)}</div></div>""",
        unsafe_allow_html=True,
    )


def share_tone(share):
    if share >= 0.5:
        return "negative"
    if share >= 0.2:
        return "warning"
    return "positive"


CARD_BACKGROUNDS = {
    "muted": (GREY_100, GREY_200),
    "negative": (NEGATIVE_BG, NEGATIVE_BORDER),
    "positive": (POSITIVE_BG, POSITIVE_BORDER),
}


def kpi_card(label, value, note="", tone=None, share=None, share_label="", badge_tone=None, card_tone=None):
    color = TONE_STYLES[tone][0] if tone else GREY_900
    share_html = ""
    if share is not None:
        pill = badge_tone if badge_tone is not None else share_tone(share)
        share_html = f'<div class="share">{badge(f"{share:.0%} {share_label}", tone=pill)}</div>'
    card_style = ""
    if card_tone in CARD_BACKGROUNDS:
        background, border = CARD_BACKGROUNDS[card_tone]
        card_style = f' style="background:{background};border-color:{border}"'
    st.markdown(
        f"""<div class="card"{card_style}><div class="label">{html.escape(label)}</div>
        <div class="value" style="color:{color}">{html.escape(value)}</div>
        <div class="note">{html.escape(note)}</div>{share_html}</div>""",
        unsafe_allow_html=True,
    )


def badge(text, tier=None, tone="neutral"):
    color, background, border = TIER_STYLES[tier] if tier else TONE_STYLES[tone]
    return (
        f'<span class="badge" style="color:{color};background:{background};'
        f'border-color:{border}">{html.escape(text)}</span>'
    )


def field_card(label, value, note, tone):
    color, _, border = TONE_STYLES[tone]
    st.markdown(
        f"""<div class="field" style="border-left-color:{border if tone != 'neutral' else GREY_200}">
        <div class="label">{html.escape(label)}</div>
        <div class="value">{html.escape(value)}</div>
        <div class="note" style="color:{color}">{html.escape(note)}</div></div>""",
        unsafe_allow_html=True,
    )


def playbook_card(name, action):
    st.markdown(
        f"""<div class="playbook"><div class="name">{html.escape(name)}</div>
        <div class="action">{html.escape(action)}</div></div>""",
        unsafe_allow_html=True,
    )


def style_figure(fig, height=320):
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font={"color": GREY_700, "family": "sans-serif"},
        title_font={"color": GREY_900, "size": 15},
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False, automargin=True)
    return fig


def top_two_colors(values):
    ranks = pd.Series(list(values)).rank(method="first", ascending=False)
    return [HIGHLIGHT if rank <= 2 else MUTED_BAR for rank in ranks]


def vertical_bars(series, title, text_format="${:,.0f}"):
    series = series.sort_values(ascending=False)
    fig = go.Figure(
        go.Bar(
            x=[str(label).replace(" ", "<br>") for label in series.index],
            y=series.values,
            marker_color=top_two_colors(series.values),
            text=[text_format.format(value) for value in series.values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(title=title)
    fig.update_yaxes(showticklabels=False, range=[0, series.max() * 1.2])
    fig.update_xaxes(tickangle=0)
    return style_figure(fig)


def rounded_bars(series, title, text_format="${:,.0f}"):
    series = series.sort_values()
    fig = go.Figure(
        go.Bar(
            x=series.values,
            y=series.index,
            orientation="h",
            marker={"color": top_two_colors(series.values), "cornerradius": 10},
            text=[text_format.format(value) for value in series.values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(title=title)
    fig.update_xaxes(showticklabels=False, range=[0, series.max() * 1.25])
    return style_figure(fig)


def lollipop(series, title, text_format="${:,.0f}"):
    series = series.sort_values()
    stems_x, stems_y = [], []
    for category, value in series.items():
        stems_x += [0, value, None]
        stems_y += [category, category, None]
    fig = go.Figure(
        [
            go.Scatter(x=stems_x, y=stems_y, mode="lines", line={"color": MUTED_BAR, "width": 4}, hoverinfo="skip"),
            go.Scatter(
                x=series.values,
                y=series.index,
                mode="markers+text",
                marker={"color": top_two_colors(series.values), "size": 18},
                text=[text_format.format(value) for value in series.values],
                textposition="middle right",
                cliponaxis=False,
            ),
        ]
    )
    fig.update_layout(title=title, showlegend=False)
    fig.update_xaxes(showticklabels=False, range=[0, series.max() * 1.3])
    return style_figure(fig)


def probability_gauge(probability, churn_rate, tier):
    upper = 60
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"color": GREY_900, "size": 40}},
            gauge={
                "axis": {"range": [0, upper], "ticksuffix": "%", "tickcolor": GREY_400},
                "bar": {"color": TIER_STYLES[tier][0], "thickness": 0.3},
                "bgcolor": WHITE,
                "borderwidth": 0,
                "steps": [
                    {"range": [0, churn_rate * 100], "color": POSITIVE_BG},
                    {"range": [churn_rate * 100, churn_rate * 200], "color": LILAC},
                    {"range": [churn_rate * 200, upper], "color": NEGATIVE_BG},
                ],
                "threshold": {
                    "line": {"color": GREY_700, "width": 2},
                    "thickness": 0.8,
                    "value": churn_rate * 100,
                },
            },
            title={"text": "Churn probability", "font": {"color": GREY_500, "size": 14}},
        )
    )
    style_figure(fig, height=260)
    fig.update_layout(margin={"l": 35, "r": 35, "t": 50, "b": 10})
    return fig
