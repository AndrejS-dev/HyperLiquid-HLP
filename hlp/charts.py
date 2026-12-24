"""Plotly chart builders for the Hyperliquid HLP vault dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hlp.metrics import DEFILLAMA_START_UTC, _drawdown_series

# Chart theme: ink / copper (avoid default purple Streamlit look)
COLORS = {
    "bg": "#0f1419",
    "paper": "#151b22",
    "grid": "#243041",
    "text": "#e7ecf3",
    "muted": "#8b9bb0",
    "index": "#f0a45d",
    "tvl": "#5ec4c8",
    "benchmark": "#8cc084",
    "drawdown": "#e07a6a",
    "positive": "#6fbf8a",
    "negative": "#e07a6a",
    "zero": "#5a6a7d",
}

YEAR_PALETTE = [
    "#5ec4c8",
    "#f0a45d",
    "#6fbf8a",
    "#c792ea",
    "#e07a6a",
    "#82aaff",
]


def _plotly_layout(**kwargs) -> dict:
    base = dict(
        paper_bgcolor=COLORS["paper"],
        plot_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"], family="IBM Plex Sans, Segoe UI, sans-serif"),
        margin=dict(l=48, r=24, t=56, b=40),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(gridcolor=COLORS["grid"], zeroline=False, showspikes=True),
        yaxis=dict(gridcolor=COLORS["grid"], zeroline=False),
    )
    base.update(kwargs)
    return base


def plot_index_overview(
    df: pd.DataFrame,
    title: str = "HLP normalized index",
    index_scale: str = "Linear",
    tvl_scale: str = "Linear",
    compare_df: pd.DataFrame | None = None,
    compare_name: str = "Uncapped",
    benchmark_df: pd.DataFrame | None = None,
    benchmark_name: str = "Cash benchmark",
    show_llama_marker: bool = True,
) -> go.Figure:
    work = df.copy()
    work["drawdown"] = _drawdown_series(work["index"].astype(float))
    index_log = str(index_scale).lower().startswith("log")
    tvl_log = str(tvl_scale).lower().startswith("log")
    has_compare = compare_df is not None and not compare_df.empty
    has_bench = benchmark_df is not None and not benchmark_df.empty
    show_legend = has_compare or has_bench
    index_name = "Capped index" if has_compare else "Index"

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.52, 0.24, 0.24],
        subplot_titles=(
            f"Index · {('log' if index_log else 'linear')}",
            "Drawdown",
            f"TVL · {('log' if tvl_log else 'linear')}",
        ),
    )

    if has_compare:
        fig.add_trace(
            go.Scatter(
                x=compare_df["datetime_utc"],
                y=compare_df["index"],
                name=compare_name,
                mode="lines",
                line=dict(color=COLORS["muted"], width=1.7, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>"
                + compare_name
                + ": %{y:.4f}<extra></extra>",
                legendgroup="index",
            ),
            row=1,
            col=1,
        )

    if has_bench:
        fig.add_trace(
            go.Scatter(
                x=benchmark_df["datetime_utc"],
                y=benchmark_df["index"],
                name=benchmark_name,
                mode="lines",
                line=dict(color=COLORS["benchmark"], width=1.6, dash="dash"),
                hovertemplate="%{x|%Y-%m-%d}<br>"
                + benchmark_name
                + ": %{y:.4f}<extra></extra>",
                legendgroup="index",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=work["datetime_utc"],
            y=work["index"],
            name=index_name,
            mode="lines",
            line=dict(color=COLORS["index"], width=2.3),
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>"
            + index_name
            + ": %{y:.4f}<extra></extra>",
            legendgroup="index",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=1.0,
        line_dash="dot",
        line_color=COLORS["zero"],
        line_width=1,
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=work["datetime_utc"],
            y=work["drawdown"] * 100.0,
            name="Drawdown",
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(224,122,106,0.18)",
            line=dict(color=COLORS["drawdown"], width=1.4),
            hovertemplate="%{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=work["datetime_utc"],
            y=work["account_value"],
            name="TVL",
            mode="lines",
            line=dict(color=COLORS["tvl"], width=1.8),
            hovertemplate="%{x|%Y-%m-%d}<br>TVL: $%{y:,.0f}<extra></extra>",
            showlegend=False,
        ),
        row=3,
        col=1,
    )

    if show_llama_marker and not work.empty:
        xmin = work["datetime_utc"].min()
        xmax = work["datetime_utc"].max()
        if xmin < DEFILLAMA_START_UTC < xmax:
            fig.add_vline(
                x=DEFILLAMA_START_UTC,
                line_dash="dot",
                line_color=COLORS["muted"],
                line_width=1,
                row=3,
                col=1,
            )
            fig.add_annotation(
                x=DEFILLAMA_START_UTC,
                y=1.0,
                yref="y3 domain",
                text="DefiLlama daily TVL →",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                xshift=6,
                font=dict(size=10, color=COLORS["muted"]),
            )

    fig.update_layout(
        **_plotly_layout(
            title=dict(
                text=title,
                x=0.0,
                xref="paper",
                y=0.995,
                yanchor="top",
                font=dict(size=15, color=COLORS["text"]),
            ),
            height=840 if show_legend else 800,
            margin=dict(l=56, r=28, t=96 if show_legend else 72, b=48),
            showlegend=show_legend,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                x=0.0,
                xanchor="left",
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                font=dict(size=12, color=COLORS["muted"]),
                itemsizing="constant",
                traceorder="normal",
            ),
            hoverlabel=dict(
                bgcolor=COLORS["paper"],
                bordercolor=COLORS["grid"],
                font=dict(color=COLORS["text"], size=12),
            ),
        )
    )
    for annotation in fig.layout.annotations:
        if annotation.text in (
            f"Index · {('log' if index_log else 'linear')}",
            "Drawdown",
            f"TVL · {('log' if tvl_log else 'linear')}",
        ):
            annotation.font = dict(size=12, color=COLORS["muted"])
            annotation.xanchor = "left"
            annotation.x = 0.0
            if annotation.text.startswith("Index"):
                annotation.y = annotation.y + 0.01

    fig.update_yaxes(
        title_text="Index",
        row=1,
        col=1,
        gridcolor=COLORS["grid"],
        zeroline=False,
        type="log" if index_log else "linear",
        title_font=dict(size=11, color=COLORS["muted"]),
        tickfont=dict(size=11, color=COLORS["muted"]),
    )
    fig.update_yaxes(
        title_text="%",
        row=2,
        col=1,
        gridcolor=COLORS["grid"],
        zeroline=False,
        type="linear",
        title_font=dict(size=11, color=COLORS["muted"]),
        tickfont=dict(size=11, color=COLORS["muted"]),
    )
    fig.update_yaxes(
        title_text="USD",
        row=3,
        col=1,
        gridcolor=COLORS["grid"],
        zeroline=False,
        tickformat="~s",
        type="log" if tvl_log else "linear",
        title_font=dict(size=11, color=COLORS["muted"]),
        tickfont=dict(size=11, color=COLORS["muted"]),
    )
    fig.update_xaxes(
        gridcolor=COLORS["grid"],
        tickfont=dict(size=11, color=COLORS["muted"]),
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikecolor=COLORS["grid"],
    )
    return fig


def plot_returns_histogram(df: pd.DataFrame, return_col: str, title: str) -> go.Figure:
    rets = (
        df[return_col]
        .astype(float)
        .iloc[1:]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        * 100.0
    )
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=rets,
            nbinsx=40,
            name="Returns",
            marker=dict(color=COLORS["index"], line=dict(color=COLORS["bg"], width=0.5)),
            hovertemplate="Return bin<br>count=%{y}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dot", line_color=COLORS["zero"])
    fig.update_layout(
        **_plotly_layout(
            title=dict(text=title, x=0.01, font=dict(size=16)),
            height=360,
            xaxis_title="Period return (%)",
            yaxis_title="Count",
            bargap=0.05,
        )
    )
    return fig


def plot_rolling_comparison(roll: pd.DataFrame) -> go.Figure:
    if roll.empty:
        fig = go.Figure()
        fig.update_layout(**_plotly_layout(title="Rolling windows", height=320))
        return fig

    labels = [f"{int(w)}d" for w in roll["window_days"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=roll["total_return"] * 100.0,
            name="Total return",
            marker_color=COLORS["index"],
            hovertemplate="%{x}<br>Return: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=roll["vol_ann"] * 100.0,
            name="Ann. vol",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color=COLORS["tvl"], width=2),
            marker=dict(size=8),
            hovertemplate="%{x}<br>Vol: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **_plotly_layout(
            title=dict(text="Latest trailing windows: return vs annualized vol", x=0.01, font=dict(size=15)),
            height=360,
            yaxis=dict(title="Return (%)", gridcolor=COLORS["grid"]),
            yaxis2=dict(
                title="Vol (%)",
                overlaying="y",
                side="right",
                showgrid=False,
                color=COLORS["tvl"],
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
    )
    return fig


def plot_rolling_timeseries(
    ts: pd.DataFrame,
    window_days: int,
    risk_free_rate: float = 0.0,
) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.38, 0.31, 0.31],
        subplot_titles=(
            f"Rolling {window_days}d annualized return (APR)",
            f"Rolling {window_days}d annualized volatility",
            f"Rolling {window_days}d Sharpe"
            + (f" (rf={risk_free_rate * 100:.1f}%)" if risk_free_rate > 0 else ""),
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=ts["datetime_utc"],
            y=ts["rolling_apr"] * 100.0,
            name="Rolling APR",
            mode="lines",
            line=dict(color=COLORS["index"], width=2.0),
            hovertemplate="%{x|%Y-%m-%d}<br>APR: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["zero"], line_width=1, row=1, col=1)
    if risk_free_rate > 0:
        fig.add_hline(
            y=risk_free_rate * 100.0,
            line_dash="dash",
            line_color=COLORS["benchmark"],
            line_width=1.2,
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=ts["datetime_utc"],
            y=ts["rolling_vol_ann"] * 100.0,
            name="Rolling vol",
            mode="lines",
            line=dict(color=COLORS["tvl"], width=1.8),
            hovertemplate="%{x|%Y-%m-%d}<br>Vol: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Clip extreme interpolated Sharpe spikes slightly only for y-axis readability? Keep raw values.
    fig.add_trace(
        go.Scatter(
            x=ts["datetime_utc"],
            y=ts["rolling_sharpe"],
            name="Rolling Sharpe",
            mode="lines",
            line=dict(color=COLORS["positive"], width=1.8),
            hovertemplate="%{x|%Y-%m-%d}<br>Sharpe: %{y:.2f}<extra></extra>",
            showlegend=False,
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["zero"], line_width=1, row=3, col=1)

    fig.update_layout(
        **_plotly_layout(
            title=dict(
                text=f"Rolling {window_days}d performance regimes over time",
                x=0.0,
                xref="paper",
                font=dict(size=15, color=COLORS["text"]),
            ),
            height=640,
            margin=dict(l=56, r=24, t=64, b=40),
            showlegend=False,
        )
    )
    for annotation in fig.layout.annotations:
        annotation.font = dict(size=12, color=COLORS["muted"])
        annotation.xanchor = "left"
        annotation.x = 0.0

    fig.update_yaxes(title_text="%", row=1, col=1, gridcolor=COLORS["grid"], tickfont=dict(size=11, color=COLORS["muted"]))
    fig.update_yaxes(title_text="%", row=2, col=1, gridcolor=COLORS["grid"], tickfont=dict(size=11, color=COLORS["muted"]))
    fig.update_yaxes(title_text="Ratio", row=3, col=1, gridcolor=COLORS["grid"], tickfont=dict(size=11, color=COLORS["muted"]))
    fig.update_xaxes(gridcolor=COLORS["grid"], tickfont=dict(size=11, color=COLORS["muted"]))
    return fig


def plot_tvl_vs_yield(
    frame: pd.DataFrame,
    summary: dict,
    tvl_log: bool = True,
) -> go.Figure:
    fig = go.Figure()
    if frame.empty:
        fig.update_layout(**_plotly_layout(title="TVL vs forward yield", height=380))
        return fig

    years = sorted(frame["year"].unique())
    for i, yr in enumerate(years):
        sub = frame.loc[frame["year"] == yr]
        fig.add_trace(
            go.Scatter(
                x=sub["tvl"],
                y=sub["fwd_apr"] * 100.0,
                name=str(yr),
                mode="markers",
                marker=dict(
                    color=YEAR_PALETTE[i % len(YEAR_PALETTE)],
                    size=6,
                    opacity=0.72,
                ),
                customdata=sub["datetime_utc"].dt.strftime("%Y-%m-%d"),
                hovertemplate=(
                    "Date: %{customdata}<br>"
                    "TVL: $%{x:,.0f}<br>"
                    f"Fwd {summary['horizon_days']}d APR: %{{y:.2f}}%<extra>{yr}</extra>"
                ),
            )
        )

    if "trend_apr" in frame.columns and len(frame) >= 3:
        ordered = frame.sort_values("tvl")
        fig.add_trace(
            go.Scatter(
                x=ordered["tvl"],
                y=ordered["trend_apr"] * 100.0,
                name="Log-TVL trend",
                mode="lines",
                line=dict(color=COLORS["text"], width=1.8, dash="dash"),
                hovertemplate="TVL: $%{x:,.0f}<br>Trend APR: %{y:.2f}%<extra></extra>",
            )
        )

    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["zero"], line_width=1)
    fig.update_layout(
        **_plotly_layout(
            title=dict(
                text=f"Vault TVL vs forward {summary['horizon_days']}d annualized yield",
                x=0.0,
                xref="paper",
                font=dict(size=15, color=COLORS["text"]),
            ),
            height=420,
            hovermode="closest",
            xaxis=dict(
                title="TVL (USD)",
                type="log" if tvl_log else "linear",
                tickformat="~s",
                gridcolor=COLORS["grid"],
                title_font=dict(size=11, color=COLORS["muted"]),
                tickfont=dict(size=11, color=COLORS["muted"]),
            ),
            yaxis=dict(
                title=f"Forward {summary['horizon_days']}d APR (%)",
                gridcolor=COLORS["grid"],
                zeroline=False,
                title_font=dict(size=11, color=COLORS["muted"]),
                tickfont=dict(size=11, color=COLORS["muted"]),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        )
    )
    return fig


def plot_seasonality_bars(detail: pd.DataFrame, season_grain: str) -> go.Figure:
    colors = [
        COLORS["positive"] if r >= 0 else COLORS["negative"]
        for r in detail["total_return"]
    ]
    fig = go.Figure(
        go.Bar(
            x=detail["window"],
            y=detail["total_return"] * 100.0,
            marker_color=colors,
            hovertemplate=(
                "%{x}<br>Return: %{y:.2f}%"
                "<br>Hit rate: %{customdata[0]:.1f}%"
                "<br>Sharpe: %{customdata[1]:.2f}<extra></extra>"
            ),
            customdata=np.column_stack(
                [
                    detail["hit_rate"].astype(float) * 100.0,
                    detail["sharpe"].astype(float),
                ]
            ),
        )
    )
    fig.add_hline(y=0, line_color=COLORS["zero"], line_width=1)
    fig.update_layout(
        **_plotly_layout(
            title=dict(
                text=f"{season_grain} total return",
                x=0.0,
                xref="paper",
                font=dict(size=14, color=COLORS["text"]),
            ),
            height=340,
            margin=dict(l=56, r=24, t=56, b=88),
            showlegend=False,
            yaxis=dict(
                title="Return (%)",
                gridcolor=COLORS["grid"],
                zeroline=False,
                title_font=dict(size=11, color=COLORS["muted"]),
                tickfont=dict(size=11, color=COLORS["muted"]),
            ),
            xaxis=dict(
                gridcolor=COLORS["grid"],
                tickangle=-45,
                tickfont=dict(size=10, color=COLORS["muted"]),
            ),
        )
    )
    return fig
