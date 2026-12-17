"""Dark cyber-SOC Plotly visualization builders for moderation results and analytics."""

from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from frontend.styles import PALETTE

DECISION_COLOR_MAP = {
    "SAFE": "#14B8A6",
    "FLAGGED": "#F43F5E",
    "REVIEW": "#F59E0B",
}

GRID_COLOR = "rgba(148, 163, 184, 0.14)"
PLOT_BG = "#0D1524"


def _apply_base_layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    """Apply consistent dark cyber-SOC layout and readable typography."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["text_main"])),
        paper_bgcolor=PALETTE["cards"],
        plot_bgcolor=PLOT_BG,
        font=dict(color=PALETTE["text_main"], size=12),
        height=height,
        margin=dict(l=20, r=20, t=50, b=26),
        legend=dict(
            font=dict(color=PALETTE["text_secondary"]),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def build_single_prediction_chart(all_scores: Dict[str, float]) -> go.Figure:
    """Build a horizontal bar chart showing class probabilities for a single image."""
    items = sorted(all_scores.items(), key=lambda x: x[1])
    labels = [item[0] for item in items]
    pct_values = [round(item[1] * 100.0, 2) for item in items]
    colors = [
        PALETTE["teal"] if lbl in ("normal", "safe_normal") else "#F43F5E"
        for lbl in labels
    ]

    fig = go.Figure(
        go.Bar(
            x=pct_values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(34, 211, 238, 0.25)", width=1)),
            text=[f"{val:.2f}%" for val in pct_values],
            textposition="outside",
            textfont=dict(color=PALETTE["text_main"]),
        )
    )
    fig.update_xaxes(
        range=[0, 118],
        title="Confidence (%)",
        gridcolor=GRID_COLOR,
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    fig.update_yaxes(tickfont=dict(color=PALETTE["text_main"]))
    return _apply_base_layout(fig, "Model Probability Breakdown (%)", height=255)


def build_decision_breakdown_chart(df: pd.DataFrame) -> go.Figure:
    """Build a donut chart comparing SAFE, FLAGGED, and REVIEW counts."""
    counts = df["decision"].value_counts().reset_index()
    counts.columns = ["decision", "count"]
    fig = px.pie(
        counts,
        names="decision",
        values="count",
        hole=0.56,
        color="decision",
        color_discrete_map=DECISION_COLOR_MAP,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        marker=dict(line=dict(color=PALETTE["cards"], width=2)),
    )
    return _apply_base_layout(fig, "Moderation Decisions (SAFE vs FLAGGED vs REVIEW)")


def build_category_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Build a bar chart showing predicted AI category counts."""
    counts = df["predicted_label"].value_counts().reset_index()
    counts.columns = ["predicted_label", "count"]
    fig = px.bar(
        counts,
        x="predicted_label",
        y="count",
        text="count",
        color_discrete_sequence=[PALETTE["cyan"]],
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(color=PALETTE["text_main"]),
        marker_line=dict(color=PALETTE["electric_blue"], width=1),
    )
    fig.update_xaxes(
        title="Predicted Model Category",
        tickfont=dict(color=PALETTE["text_main"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    fig.update_yaxes(
        title="Images",
        gridcolor=GRID_COLOR,
        dtick=1,
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    return _apply_base_layout(fig, "Distribution of Predicted Categories")


def build_confidence_histogram(df: pd.DataFrame) -> go.Figure:
    """Build a histogram showing confidence scores across analyzed images."""
    plot_df = df.copy()
    plot_df["confidence_pct"] = plot_df["confidence"] * 100.0
    fig = px.histogram(
        plot_df,
        x="confidence_pct",
        nbins=10,
        range_x=[0, 100],
        color="decision",
        color_discrete_map=DECISION_COLOR_MAP,
    )
    fig.update_xaxes(
        title="Confidence Score (%)",
        gridcolor=GRID_COLOR,
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    fig.update_yaxes(
        title="Count",
        gridcolor=GRID_COLOR,
        dtick=1,
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    return _apply_base_layout(fig, "Confidence Score Distribution")


def build_activity_timeline_chart(df: pd.DataFrame) -> go.Figure:
    """Build a timeline chart of moderation activity over time."""
    plot_df = df.copy()
    plot_df["parsed_time"] = pd.to_datetime(plot_df["timestamp"])
    plot_df = plot_df.sort_values("parsed_time")
    plot_df["minute_bucket"] = plot_df["parsed_time"].dt.strftime("%Y-%m-%d %H:%M")

    grouped = (
        plot_df.groupby(["minute_bucket", "decision"])
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        grouped,
        x="minute_bucket",
        y="count",
        color="decision",
        color_discrete_map=DECISION_COLOR_MAP,
        barmode="stack",
    )
    fig.update_xaxes(
        title="Analysis Time",
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    fig.update_yaxes(
        title="Images Analyzed",
        gridcolor=GRID_COLOR,
        dtick=1,
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    return _apply_base_layout(fig, "Moderation Activity Over Time")
