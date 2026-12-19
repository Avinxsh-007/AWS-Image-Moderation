"""Dark cyber-SOC Plotly visualization builders for Local AI and AWS Rekognition."""

from typing import Any, Dict, List, Optional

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


def build_single_prediction_chart(
    all_scores: Dict[str, float],
    mode: str = "local",
    rekognition_labels: Optional[List[Dict[str, Any]]] = None,
) -> Optional[go.Figure]:
    """Build a horizontal bar chart for Local Softmax probabilities or Rekognition label confidences.

    Returns None in AWS Cloud Mode when Rekognition detected zero moderation labels,
    so the UI never displays a fabricated safety probability bar.
    """
    if mode == "aws":
        label_items: Dict[str, float] = {}
        if rekognition_labels:
            for item in rekognition_labels:
                name = str(item.get("name") or item.get("Name") or "").strip()
                if not name:
                    continue
                raw_conf = item.get("raw_confidence")
                if raw_conf is None:
                    raw_conf = item.get("Confidence")
                if raw_conf is not None:
                    pct = float(raw_conf)
                else:
                    pct = float(item.get("confidence", 0.0)) * 100.0
                if name not in label_items or pct > label_items[name]:
                    label_items[name] = round(pct, 2)
        else:
            for lbl, val in all_scores.items():
                if lbl in ("safe_normal", "normal"):
                    continue
                label_items[lbl] = round(float(val) * 100.0, 2)

        if not label_items:
            return None

        sorted_items = sorted(label_items.items(), key=lambda x: x[1])
        labels = [item[0] for item in sorted_items]
        pct_values = [item[1] for item in sorted_items]
        colors = ["#F43F5E" if v >= 60.0 else "#F59E0B" for v in pct_values]
        chart_title = "Amazon Rekognition Detected Label Confidence (%)"
        x_title = "Rekognition Label Confidence (%)"
    else:
        items = sorted(all_scores.items(), key=lambda x: x[1])
        if not items:
            return None
        labels = [item[0] for item in items]
        pct_values = [round(item[1] * 100.0, 2) for item in items]
        colors = [
            PALETTE["teal"] if lbl in ("normal", "safe_normal") else "#F43F5E"
            for lbl in labels
        ]
        chart_title = "Falconsai Softmax Class Probabilities (%)"
        x_title = "Softmax Probability (%)"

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
        title=x_title,
        gridcolor=GRID_COLOR,
        tickfont=dict(color=PALETTE["text_secondary"]),
        title_font=dict(color=PALETTE["text_secondary"]),
    )
    fig.update_yaxes(tickfont=dict(color=PALETTE["text_main"]))
    return _apply_base_layout(fig, chart_title, height=255)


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


def build_category_distribution_chart(df: pd.DataFrame, mode: str = "local") -> go.Figure:
    """Build a bar chart showing predicted AI classes or Rekognition top outcomes."""
    counts = df["predicted_label"].value_counts().reset_index()
    counts.columns = ["predicted_label", "count"]
    fig = px.bar(
        counts,
        x="predicted_label",
        y="count",
        text="count",
        color_discrete_sequence=[PALETTE["electric_blue"] if mode == "aws" else PALETTE["cyan"]],
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(color=PALETTE["text_main"]),
        marker_line=dict(color=PALETTE["electric_blue"], width=1),
    )
    x_label = "Rekognition Label / Outcome" if mode == "aws" else "Predicted Falconsai Class"
    title = (
        "Distribution of Rekognition Labels & Outcomes"
        if mode == "aws"
        else "Distribution of Predicted Categories"
    )
    fig.update_xaxes(
        title=x_label,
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
    return _apply_base_layout(fig, title)


def build_confidence_histogram(df: pd.DataFrame, mode: str = "local") -> go.Figure:
    """Build a histogram showing Softmax probabilities (local) or detected Rekognition label confidences."""
    plot_df = df.copy()
    if mode == "aws" and "has_detected_labels" in plot_df.columns:
        plot_df = plot_df[plot_df["has_detected_labels"] == True]  # noqa: E712

    if plot_df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No moderation labels detected by Rekognition in these records.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color=PALETTE["text_secondary"], size=13),
        )
        return _apply_base_layout(fig, "Rekognition Detected-Label Confidence Distribution")

    plot_df["confidence_pct"] = plot_df["confidence"] * 100.0
    fig = px.histogram(
        plot_df,
        x="confidence_pct",
        nbins=10,
        range_x=[0, 100],
        color="decision",
        color_discrete_map=DECISION_COLOR_MAP,
    )
    x_title = (
        "Detected Label Confidence (%)"
        if mode == "aws"
        else "Softmax Confidence Score (%)"
    )
    title = (
        "Rekognition Detected-Label Confidence Distribution"
        if mode == "aws"
        else "Falconsai Confidence Score Distribution"
    )
    fig.update_xaxes(
        title=x_title,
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
    return _apply_base_layout(fig, title)


def build_activity_timeline_chart(df: pd.DataFrame) -> go.Figure:
    """Build a timeline chart of moderation activity over time."""
    plot_df = df.copy()
    plot_df["parsed_time"] = pd.to_datetime(
        plot_df["timestamp"],
        format="mixed",
        errors="coerce",
        utc=True
    )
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
