"""Streamlit dashboard for the Hyperliquid HLP vault normalized index."""

from __future__ import annotations

import json

import pandas as pd

from hlp.charts import (
    COLORS,
    plot_index_overview,
    plot_returns_histogram,
    plot_rolling_comparison,
    plot_rolling_timeseries,
    plot_seasonality_bars,
    plot_tvl_vs_yield,
)
from hlp.metrics import (
    DAILY_INDEX_CSV,
    DATA_DIR,
    INDEX_NATIVE_CSV,
    VAULT_ADDRESS,
    VAULT_URL,
    WEEKLY_INDEX_CSV,
    _fmt_num,
    _num_delta,
    _pct,
    _pp_delta,
    allow_live_fetch,
    analyze,
    anchor_coverage_stats,
    benchmark_curve,
    cap_upper_returns,
    compute_stats,
    data_as_of_label,
    is_hosted_streamlit,
    load_daily_frame,
    load_index_frame,
    rolling_stats,
    rolling_timeseries,
    seasonality_stats,
    slice_and_rebase,
    top_drawdowns,
    tvl_vs_yield_frame,
)


def _run_live_update() -> dict:
    from hlp.update_index import update

    return update(VAULT_ADDRESS)


def run_dashboard() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="HLP Vault Index",
        page_icon="H",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(180deg, #0c1015 0%, #121821 40%, #0f1419 100%);
            color: {COLORS["text"]};
        }}
        [data-testid="stSidebar"] {{
            background: #0d1218;
            border-right: 1px solid #243041;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.55rem;
        }}
        div[data-testid="stMetric"] {{
            background: #151b22;
            border: 1px solid #243041;
            border-radius: 12px;
            padding: 12px 14px;
        }}
        h1, h2, h3 {{
            font-family: "IBM Plex Sans", "Segoe UI", sans-serif !important;
            letter-spacing: -0.02em;
        }}
        .hlp-sub {{
            color: {COLORS["muted"]};
            font-size: 0.95rem;
            margin-top: -0.6rem;
            margin-bottom: 1.2rem;
        }}
        .hlp-pill {{
            display: inline-block;
            border: 1px solid #334155;
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            color: {COLORS["muted"]};
            font-size: 0.8rem;
            margin-right: 0.4rem;
            margin-bottom: 0.35rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Hyperliquid HLP vault")
    st.markdown(
        f'<div class="hlp-sub">TVL-normalized performance index starting at 1.0 · '
        f'<a href="{VAULT_URL}" target="_blank" style="color:#f0a45d;">vault page</a></div>',
        unsafe_allow_html=True,
    )

    live_fetch_ok = allow_live_fetch()

    @st.cache_data(show_spinner=False)
    def _load_cached(
        mtime_key: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, dict]:
        del mtime_key
        daily_frame = load_daily_frame(DAILY_INDEX_CSV)
        weekly_frame = load_index_frame(WEEKLY_INDEX_CSV) if WEEKLY_INDEX_CSV.exists() else None
        native_frame = load_index_frame(INDEX_NATIVE_CSV) if INDEX_NATIVE_CSV.exists() else None
        stats_full = analyze(write_stats=False)
        return daily_frame, weekly_frame, native_frame, stats_full

    if not DAILY_INDEX_CSV.exists():
        st.warning(
            "No local index CSVs found. Run `python hlp/update_index.py` locally "
            "or wait for the GitHub Action to commit `hlp/data/*.csv`."
        )
        with st.sidebar:
            if live_fetch_ok:
                refresh_boot = st.button("Fetch latest from Hyperliquid", width="stretch")
            else:
                refresh_boot = False
                st.caption("Live fetch disabled on hosted runtime. Data is refreshed via GitHub Actions.")
        if refresh_boot:
            _run_live_update()
            st.cache_data.clear()
            st.rerun()
        st.stop()

    mtime_parts = []
    for path in (DAILY_INDEX_CSV, WEEKLY_INDEX_CSV, INDEX_NATIVE_CSV):
        if path.exists():
            mtime_parts.append(str(path.stat().st_mtime))
    daily, weekly, native, _stats_full = _load_cached("|".join(mtime_parts))

    with st.sidebar:
        st.header("Controls")
        series_choice = st.radio(
            "Series",
            options=["Daily dense", "Weekly dense", "Native HL samples"],
            index=0,
            help=(
                "Dense series interpolate HL PnL anchors onto a regular calendar; "
                "TVL denominator uses DefiLlama when available. Native keeps raw HL samples only."
            ),
        )

        if series_choice == "Weekly dense" and weekly is not None:
            full_df = weekly
            return_col = "period_return"
            series_label = "weekly dense"
            freq_label = "weekly_dense"
        elif series_choice == "Native HL samples" and native is not None:
            full_df = native
            return_col = "period_return"
            series_label = "native HL"
            freq_label = "native_samples"
        else:
            full_df = daily
            return_col = "daily_return" if "daily_return" in daily.columns else "period_return"
            series_label = "daily dense"
            freq_label = "daily_dense"

        min_day = full_df["datetime_utc"].min().date()
        max_day = full_df["datetime_utc"].max().date()
        start_date = st.date_input(
            "Start date",
            value=min_day,
            min_value=min_day,
            max_value=max_day,
            help=(
                "First included datapoint (on/after this date). "
                "Index is rebased to 1.0 here and all metrics use this window."
            ),
        )
        lookback = st.selectbox(
            "Lookback from end",
            options=["All", "365d", "90d", "30d", "7d"],
            index=0,
            help="Optional extra floor: effective start = max(start date, end − lookback).",
        )

        st.markdown("**Risk-free rate & benchmark**")
        rf_pct = st.number_input(
            "Risk-free rate (% ann.)",
            min_value=0.0,
            max_value=25.0,
            value=0.0,
            step=0.5,
            format="%.1f",
            key="risk_free_rate_pct",
            help="Used for excess-return Sharpe/Sortino and optional cash benchmark overlay.",
        )
        risk_free_rate = float(rf_pct) / 100.0
        show_benchmark = st.checkbox(
            "Overlay cash benchmark on index chart",
            value=False,
            disabled=risk_free_rate <= 0.0,
            key="show_cash_benchmark",
            help="Plots a compounded risk-free curve starting at 1.0 alongside HLP.",
        )

        st.markdown("**Outlier return cap**")
        cap_enabled = st.checkbox(
            "Cap top-performing periods",
            value=False,
            help=(
                "Winsorize the upper tail: replace the top X% returns with the highest "
                "return that remains, then rebuild the equity index and metrics."
            ),
        )
        top_pct = st.select_slider(
            "Top percentile to cap",
            options=[0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
            value=1.0,
            format_func=lambda x: f"{x:g}%",
            disabled=not cap_enabled,
            help="Example: 1% caps every return above the 99th percentile down to that 99th-percentile level.",
        )

        st.markdown("**Axis scales**")
        index_scale = (
            st.segmented_control(
                "Index axis",
                options=["Linear", "Log"],
                default="Linear",
                key="index_axis_scale",
            )
            or "Linear"
        )
        tvl_scale = (
            st.segmented_control(
                "TVL axis",
                options=["Linear", "Log"],
                default="Linear",
                key="tvl_axis_scale",
            )
            or "Linear"
        )
        st.caption("Drawdown stays linear (can be ≤ 0).")

        st.divider()
        as_of = data_as_of_label(native=native, daily=daily)
        st.caption(f"Data as of **{as_of}**")
        if live_fetch_ok:
            refresh = st.button("Fetch latest from Hyperliquid", width="stretch")
            st.caption("Runs update_index.py against the public info API and rewrites local CSVs.")
        else:
            refresh = False
            st.caption(
                "Hosted mode: live fetch is off. CSVs are updated by GitHub Actions "
                "and redeployed with the repo. Set secret `HLP_ALLOW_LIVE_FETCH=1` to override."
            )

        with st.expander("Methodology", expanded=False):
            st.markdown(
                """
                Period return uses capital at risk:

                `r_t = (PnL_t − PnL_{t−1}) / TVL_{t−1}`

                `index_0 = 1.0`, then `index_t = index_{t−1} × (1 + r_t)`

                **Sharpe & Sortino:** Sharpe uses standard arithmetic annualization
                `(mean × ann_factor − rf) / vol_ann`. Sortino uses target downside
                deviation `sqrt(mean(min(r − rf_period, 0)²)) × sqrt(ann_factor)`
                across all periods.

                **Start date** truncates the series and rebases the index to 1.0 at the
                first included point; KPI cards, charts, histogram, drawdowns, and
                rolling windows all use that window.

                **Outlier cap:** after the window is fixed, the top X% of period returns
                are replaced by the highest remaining return (upper winsorization). The
                equity index is then rebuilt from those capped returns.

                **Dense daily/weekly:** Hyperliquid PnL samples are hard anchors.
                Between anchors, cumulative PnL is linearly interpolated in time.
                The TVL denominator prefers DefiLlama daily HLP TVL (from 2024-12-01),
                else interpolated HL account value. Intra-anchor timing is an assumption —
                not observed fill-level daily PnL.

                Deposits/withdrawals change TVL but not PnL, so they are not treated as performance.
                """
            )

    if refresh:
        with st.spinner("Fetching vault history and rebuilding index..."):
            summary = _run_live_update()
        st.success(
            f"Updated · index {summary['index_end']:.4f} · "
            f"{summary.get('daily_dense_points', '?')} daily points · "
            f"TVL ${summary['tvl_last']:,.0f}"
        )
        st.cache_data.clear()
        st.rerun()

    effective_start = pd.Timestamp(start_date, tz="UTC")
    if lookback != "All":
        lookback_days = int(lookback.replace("d", ""))
        lookback_start = full_df["datetime_utc"].max() - pd.Timedelta(days=lookback_days)
        if lookback_start > effective_start:
            effective_start = lookback_start

    raw_df = slice_and_rebase(full_df, start=effective_start)
    if raw_df.empty or len(raw_df) < 2:
        st.error("Not enough points after the selected start date. Choose an earlier start.")
        st.stop()

    raw_headline = compute_stats(
        raw_df, return_col, freq_label, risk_free_rate=risk_free_rate
    )
    cap_meta = {"enabled": False, "n_capped": 0, "cap_return": float("nan"), "top_pct": 0.0}
    compare_df = None
    if cap_enabled:
        plot_df, cap_meta = cap_upper_returns(raw_df, return_col, float(top_pct))
        compare_df = raw_df
        headline = compute_stats(
            plot_df, return_col, f"{freq_label}_capped", risk_free_rate=risk_free_rate
        )
    else:
        plot_df = raw_df
        headline = raw_headline

    daily_for_roll = slice_and_rebase(daily, start=effective_start)
    if cap_enabled:
        daily_for_roll, _ = cap_upper_returns(
            daily_for_roll,
            "daily_return" if "daily_return" in daily_for_roll.columns else "period_return",
            float(top_pct),
        )

    bench_df = (
        benchmark_curve(plot_df, risk_free_rate)
        if show_benchmark and risk_free_rate > 0.0
        else None
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(
        "Index",
        f"{headline['index_end']:.4f}",
        delta=(
            f"{headline['index_end'] - raw_headline['index_end']:+.4f} vs raw"
            if cap_enabled
            else None
        ),
    )
    c2.metric(
        "Total return",
        _pct(headline["total_return"]),
        delta=(
            f"{100.0 * (headline['total_return'] - raw_headline['total_return']):+.2f} pp vs raw"
            if cap_enabled
            else None
        ),
    )
    c3.metric(
        "CAGR",
        _pct(headline["cagr"]),
        delta=(
            f"{100.0 * (headline['cagr'] - raw_headline['cagr']):+.2f} pp vs raw"
            if cap_enabled
            else None
        ),
    )
    c4.metric(
        "Ann. vol",
        _pct(headline["vol_ann"]),
        delta=(
            f"{100.0 * (headline['vol_ann'] - raw_headline['vol_ann']):+.2f} pp vs raw"
            if cap_enabled
            else None
        ),
    )
    sharpe_label = f"Sharpe (rf {rf_pct:.1f}%)" if risk_free_rate > 0 else "Sharpe"
    c5.metric(
        sharpe_label,
        _fmt_num(headline["sharpe"], 2),
        delta=(
            f"{headline['sharpe'] - raw_headline['sharpe']:+.2f} vs raw"
            if cap_enabled
            and headline["sharpe"] == headline["sharpe"]
            and raw_headline["sharpe"] == raw_headline["sharpe"]
            else None
        ),
    )
    c6.metric(
        "Max DD",
        _pct(headline["max_drawdown"]),
        delta=(
            f"{100.0 * (headline['max_drawdown'] - raw_headline['max_drawdown']):+.2f} pp vs raw"
            if cap_enabled
            else None
        ),
    )

    coverage = anchor_coverage_stats(plot_df, native)
    actual_start = plot_df["datetime_utc"].iloc[0].strftime("%Y-%m-%d")
    pills = (
        f'<span class="hlp-pill">{headline["n_obs"]} obs</span>'
        f'<span class="hlp-pill">{headline["years"]:.2f}y span</span>'
        f'<span class="hlp-pill">from {actual_start}</span>'
        f'<span class="hlp-pill">TVL ${headline["tvl_last"]:,.0f}</span>'
        f'<span class="hlp-pill">{series_label} series</span>'
    )
    if coverage["n_anchors"] > 0:
        anchor_text = f"{coverage['n_anchors']} HL anchors"
        if coverage["days_per_anchor"] == coverage["days_per_anchor"]:
            anchor_text += f" (~{coverage['days_per_anchor']:.1f}d/anchor)"
        pills += f'<span class="hlp-pill">{anchor_text}</span>'
    if coverage["llama_tvl_share"] == coverage["llama_tvl_share"] and series_choice != "Native HL samples":
        pills += f'<span class="hlp-pill">{100.0 * coverage["llama_tvl_share"]:.0f}% DefiLlama TVL</span>'
    if cap_meta.get("enabled"):
        pills += (
            f'<span class="hlp-pill">top {cap_meta["top_pct"]:g}% capped '
            f'({cap_meta["n_capped"]} periods ≤ {_pct(cap_meta["cap_return"])})</span>'
        )
    st.markdown(pills, unsafe_allow_html=True)

    if series_choice != "Native HL samples" and coverage["sparse_warning"]:
        st.info(
            f"This window averages **{coverage['days_per_anchor']:.1f} days per observed HL anchor** "
            f"({coverage['n_anchors']} anchors over {coverage['span_days']:.0f} days). "
            "Linear PnL interpolation between sparse historical anchors smooths daily returns, "
            "which lowers measured volatility and inflates Sharpe compared to native samples.",
            title="Interpolation note",
        )

    chart_title = f"HLP normalized index · from {actual_start} (rebased to 1.0)"
    if cap_meta.get("enabled"):
        chart_title += f" · top {cap_meta['top_pct']:g}% up-days capped"
    st.plotly_chart(
        plot_index_overview(
            plot_df,
            title=chart_title,
            index_scale=index_scale,
            tvl_scale=tvl_scale,
            compare_df=compare_df,
            compare_name="Uncapped",
            benchmark_df=bench_df,
            benchmark_name=f"Cash ({rf_pct:.1f}% ann.)",
            show_llama_marker=(series_choice != "Native HL samples"),
        ),
        width="stretch",
        theme=None,
    )

    if cap_meta.get("enabled"):
        st.subheader("Raw vs capped")
        cmp = pd.DataFrame(
            [
                {
                    "Version": "Raw",
                    "Index": f"{raw_headline['index_end']:.4f}",
                    "Total return": _pct(raw_headline["total_return"]),
                    "CAGR": _pct(raw_headline["cagr"]),
                    "Ann. vol": _pct(raw_headline["vol_ann"]),
                    "Sharpe": _fmt_num(raw_headline["sharpe"], 2),
                    "Max DD": _pct(raw_headline["max_drawdown"]),
                    "Best period": _pct(raw_headline["best_period_return"]),
                },
                {
                    "Version": f"Top {cap_meta['top_pct']:g}% capped",
                    "Index": f"{headline['index_end']:.4f}",
                    "Total return": _pct(headline["total_return"]),
                    "CAGR": _pct(headline["cagr"]),
                    "Ann. vol": _pct(headline["vol_ann"]),
                    "Sharpe": _fmt_num(headline["sharpe"], 2),
                    "Max DD": _pct(headline["max_drawdown"]),
                    "Best period": _pct(headline["best_period_return"]),
                },
            ]
        )
        st.dataframe(cmp, width="stretch", hide_index=True)
        st.caption(
            f"Cap level = {_pct(cap_meta['cap_return'])} "
            f"({cap_meta['n_capped']} of {cap_meta['n_returns']} periods replaced)."
        )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            plot_returns_histogram(
                plot_df,
                return_col,
                title=(
                    f"{series_label.capitalize()} return distribution"
                    + (f" · top {cap_meta['top_pct']:g}% capped" if cap_meta.get("enabled") else "")
                ),
            ),
            width="stretch",
            theme=None,
        )
    with right:
        extra = [
            (
                "Sortino",
                _fmt_num(headline["sortino"], 2),
                _num_delta(headline["sortino"], raw_headline["sortino"]) if cap_enabled else None,
            ),
            (
                "Hit rate",
                _pct(headline["pct_positive_periods"]),
                _pp_delta(headline["pct_positive_periods"], raw_headline["pct_positive_periods"])
                if cap_enabled
                else None,
            ),
            (
                "Best period",
                _pct(headline["best_period_return"]),
                _pp_delta(headline["best_period_return"], raw_headline["best_period_return"])
                if cap_enabled
                else None,
            ),
            (
                "Worst period",
                _pct(headline["worst_period_return"]),
                _pp_delta(headline["worst_period_return"], raw_headline["worst_period_return"])
                if cap_enabled
                else None,
            ),
            ("Skew", _fmt_num(headline["skew"], 2), _num_delta(headline["skew"], raw_headline["skew"]) if cap_enabled else None),
            (
                "Kurtosis",
                _fmt_num(headline["kurtosis"], 2),
                _num_delta(headline["kurtosis"], raw_headline["kurtosis"]) if cap_enabled else None,
            ),
            (
                "Mean ann. (arith)",
                _pct(headline["mean_ann_arith"]),
                _pp_delta(headline["mean_ann_arith"], raw_headline["mean_ann_arith"])
                if cap_enabled
                else None,
            ),
            (
                "Downside vol (ann)",
                _pct(headline["downside_ann"]),
                _pp_delta(headline["downside_ann"], raw_headline["downside_ann"])
                if cap_enabled
                else None,
            ),
            (
                "Median period",
                _pct(headline["median_period_return"], 4),
                _pp_delta(
                    headline["median_period_return"],
                    raw_headline["median_period_return"],
                    digits=4,
                )
                if cap_enabled
                else None,
            ),
            (
                "Median CAGR",
                _pct(headline["median_ann"]),
                _pp_delta(headline["median_ann"], raw_headline["median_ann"])
                if cap_enabled
                else None,
            ),
        ]
        st.subheader("Descriptive stats")
        for i in range(0, len(extra), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                if i + j < len(extra):
                    label, value, delta = extra[i + j]
                    col.metric(label, value, delta=delta)

    if cap_meta.get("enabled") and "return_capped" in plot_df.columns:
        capped_rows = plot_df.loc[plot_df["return_capped"]].copy()
        with st.expander(f"Capped periods ({len(capped_rows)})"):
            if capped_rows.empty:
                st.info("No periods exceeded the cap level.")
            else:
                show_cap = capped_rows[
                    ["datetime_utc", "account_value", return_col, "index", "source"]
                ].copy()
                raw_rets = raw_df.set_index("datetime_utc")[return_col]
                show_cap["raw_return"] = show_cap["datetime_utc"].map(raw_rets)
                show_cap["capped_to"] = cap_meta["cap_return"]
                show_cap["account_value"] = show_cap["account_value"].map(lambda x: f"{x:,.2f}")
                show_cap["raw_return"] = show_cap["raw_return"].map(lambda x: _pct(float(x)))
                show_cap["capped_to"] = show_cap["capped_to"].map(lambda x: _pct(float(x)))
                show_cap[return_col] = show_cap[return_col].map(lambda x: _pct(float(x)))
                show_cap["index"] = show_cap["index"].map(lambda x: f"{x:.6f}")
                show_cap = show_cap.rename(
                    columns={
                        "datetime_utc": "Time",
                        "account_value": "TVL",
                        "raw_return": "Raw return",
                        "capped_to": "Capped to",
                        return_col: "Used return",
                        "index": "Index after",
                        "source": "Source",
                    }
                )
                st.dataframe(show_cap, width="stretch", hide_index=True)

    # --- Top drawdowns ---
    st.subheader("Worst drawdowns")
    dd_table = top_drawdowns(plot_df, top_n=10)
    if dd_table.empty:
        st.info("No drawdowns recorded in the selected window.")
    else:
        dd_show = pd.DataFrame(
            {
                "#": dd_table["rank"],
                "Peak": dd_table["peak_utc"].dt.strftime("%Y-%m-%d"),
                "Trough": dd_table["trough_utc"].dt.strftime("%Y-%m-%d"),
                "Recovery": dd_table["recovery_utc"].map(
                    lambda x: x.strftime("%Y-%m-%d") if pd.notna(x) else "Ongoing"
                ),
                "Depth": dd_table["depth"].map(lambda x: _pct(float(x))),
                "Peak→Trough (d)": dd_table["peak_to_trough_days"].map(lambda x: f"{x:.0f}"),
                "Recovery (d)": dd_table["recovery_days"].map(
                    lambda x: f"{x:.0f}" if x == x else "—"
                ),
                "Total (d)": dd_table["total_days"].map(lambda x: f"{x:.0f}"),
            }
        )
        st.dataframe(dd_show, width="stretch", hide_index=True)

    # --- Rolling metrics over time ---
    st.subheader("Rolling performance over time")
    roll_ts_choice = (
        st.segmented_control(
            "Rolling window",
            options=["30d", "90d", "180d"],
            default="90d",
            key="rolling_ts_window",
        )
        or "90d"
    )
    roll_ts_days = int(roll_ts_choice.replace("d", ""))
    roll_ts_df = rolling_timeseries(
        daily_for_roll, window_days=roll_ts_days, risk_free_rate=risk_free_rate
    )
    if roll_ts_df.empty:
        st.info(f"Need more than {roll_ts_days} days of history to compute rolling {roll_ts_days}d regimes.")
    else:
        st.plotly_chart(
            plot_rolling_timeseries(
                roll_ts_df, window_days=roll_ts_days, risk_free_rate=risk_free_rate
            ),
            width="stretch",
            theme=None,
        )

    # --- TVL vs yield regime ---
    st.subheader("TVL vs forward yield")
    st.caption(
        "Each point plots vault TVL on day t against the subsequent N-day annualized return, "
        "showing how yield scales as TVL grows."
    )
    tvl_ctrl_l, tvl_ctrl_r = st.columns([2, 2])
    with tvl_ctrl_l:
        yield_horizon_label = (
            st.segmented_control(
                "Forward yield horizon",
                options=["30d", "90d"],
                default="30d",
                key="tvl_yield_horizon",
            )
            or "30d"
        )
    with tvl_ctrl_r:
        tvl_scatter_scale = (
            st.segmented_control(
                "TVL axis scale",
                options=["Log", "Linear"],
                default="Log",
                key="tvl_yield_scale",
            )
            or "Log"
        )
    yield_horizon = int(yield_horizon_label.replace("d", ""))
    tvl_yield_df, tvl_yield_meta = tvl_vs_yield_frame(
        daily_for_roll, horizon_days=yield_horizon
    )
    if tvl_yield_df.empty or tvl_yield_meta["n_points"] < 3:
        st.info(f"Not enough daily history for {yield_horizon}d forward yield analysis.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Corr(log10 TVL, fwd APR)", _fmt_num(tvl_yield_meta["corr_log_tvl"], 2))
        m2.metric(
            "Slope per 10× TVL",
            f"{100.0 * tvl_yield_meta['slope_per_10x_tvl']:+.1f} pp"
            if tvl_yield_meta["slope_per_10x_tvl"] == tvl_yield_meta["slope_per_10x_tvl"]
            else "n/a",
        )
        m3.metric("Rolling forward samples", f"{tvl_yield_meta['n_points']:,}")
        st.plotly_chart(
            plot_tvl_vs_yield(
                tvl_yield_df,
                tvl_yield_meta,
                tvl_log=(tvl_scatter_scale == "Log"),
            ),
            width="stretch",
            theme=None,
        )

    # --- Seasonality ---
    st.subheader("Seasonality")
    st.caption(
        "Calendar windows on the daily series (same start date / outlier cap / risk-free rate as above). "
        "AVG / MEDIAN rows summarize across windows."
    )
    season_grain = (
        st.segmented_control(
            "Seasonality grain",
            options=["Year", "Quarter", "Month", "Week"],
            default="Month",
            key="seasonality_grain",
        )
        or "Month"
    )
    season_ret_col = (
        "daily_return" if "daily_return" in daily_for_roll.columns else "period_return"
    )
    season_df = (
        seasonality_stats(
            daily_for_roll,
            season_ret_col,
            season_grain.lower(),
            risk_free_rate=risk_free_rate,
        )
        if len(daily_for_roll) >= 2
        else pd.DataFrame()
    )
    if season_df.empty:
        st.info("Not enough daily history for seasonality windows yet.")
    else:
        detail = season_df.loc[~season_df["window"].isin(["AVG", "MEDIAN"])].copy()
        summary = season_df.loc[season_df["window"].isin(["AVG", "MEDIAN"])].copy()

        if not detail.empty:
            st.plotly_chart(
                plot_seasonality_bars(detail, season_grain),
                width="stretch",
                theme=None,
            )

        def _fmt_season(frame: pd.DataFrame) -> pd.DataFrame:
            show = frame[
                [
                    "window",
                    "n_obs",
                    "total_return",
                    "cagr",
                    "sharpe",
                    "sortino",
                    "max_drawdown",
                    "vol_ann",
                    "hit_rate",
                ]
            ].copy()
            for col in ("total_return", "cagr", "max_drawdown", "vol_ann", "hit_rate"):
                show[col] = show[col].map(lambda x: _pct(float(x)))
            for col in ("sharpe", "sortino"):
                show[col] = show[col].map(lambda x: _fmt_num(float(x), 2))
            return show.rename(
                columns={
                    "window": season_grain,
                    "n_obs": "Obs",
                    "total_return": "Return",
                    "cagr": "CAGR",
                    "sharpe": "Sharpe",
                    "sortino": "Sortino",
                    "max_drawdown": "Max DD",
                    "vol_ann": "Vol",
                    "hit_rate": "Hit rate",
                }
            )

        st.markdown("**Window averages**")
        st.dataframe(_fmt_season(summary), width="stretch", hide_index=True)
        with st.expander(f"All {season_grain.lower()} windows"):
            st.dataframe(_fmt_season(detail), width="stretch", hide_index=True)

    # --- Trailing window snapshot ---
    st.subheader("Trailing window snapshot (daily dense)")
    roll = (
        rolling_stats(daily_for_roll, risk_free_rate=risk_free_rate)
        if len(daily_for_roll) >= 2
        else pd.DataFrame()
    )
    if not roll.empty:
        st.plotly_chart(plot_rolling_comparison(roll), width="stretch", theme=None)
        display = roll[
            [
                "window_days",
                "total_return",
                "cagr",
                "vol_ann",
                "sharpe",
                "sortino",
                "max_drawdown",
                "n_obs",
            ]
        ].copy()
        for col in ("total_return", "cagr", "vol_ann", "max_drawdown"):
            display[col] = display[col].map(lambda x: _pct(float(x)))
        for col in ("sharpe", "sortino"):
            display[col] = display[col].map(lambda x: _fmt_num(float(x), 2))
        display = display.rename(
            columns={
                "window_days": "Window (d)",
                "total_return": "Return",
                "cagr": "CAGR",
                "vol_ann": "Vol",
                "sharpe": "Sharpe",
                "sortino": "Sortino",
                "max_drawdown": "Max DD",
                "n_obs": "Obs",
            }
        )
        st.dataframe(display, width="stretch", hide_index=True)
    else:
        st.info("Not enough daily history for rolling windows yet.")

    # --- Data export & latest rows ---
    st.subheader("Export data")
    dl1, dl2 = st.columns(2)
    slug = f"hlp_{freq_label}_{actual_start}" + (f"_cap{top_pct:g}pct" if cap_enabled else "")
    with dl1:
        st.download_button(
            label="Download active series (CSV)",
            data=plot_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{slug}.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        export_summary = {
            "series": series_label,
            "start_date": actual_start,
            "risk_free_rate": risk_free_rate,
            "cap": cap_meta,
            "coverage": coverage,
            "stats": headline,
        }
        st.download_button(
            label="Download summary stats (JSON)",
            data=json.dumps(export_summary, indent=2, default=str).encode("utf-8"),
            file_name=f"{slug}_stats.json",
            mime="application/json",
            width="stretch",
        )

    with st.expander("Latest index rows"):
        show = plot_df.tail(25)[
            ["datetime_utc", "account_value", "delta_pnl", return_col, "index", "source"]
        ].copy()
        show["account_value"] = show["account_value"].map(lambda x: f"{x:,.2f}")
        show["delta_pnl"] = show["delta_pnl"].map(lambda x: f"{x:,.2f}")
        show[return_col] = show[return_col].map(lambda x: _pct(float(x), 4))
        show["index"] = show["index"].map(lambda x: f"{x:.6f}")
        st.dataframe(show, width="stretch", hide_index=True)

    st.caption(
        f"Data as of {as_of} · `{DATA_DIR.name}/` · vault `{VAULT_ADDRESS}` · "
        "index is flow-aware (ΔPnL / prior TVL). "
        + (
            "Hosted: CSV refresh via GitHub Actions."
            if is_hosted_streamlit()
            else "Local: use sidebar fetch or `python hlp/update_index.py`."
        )
    )
