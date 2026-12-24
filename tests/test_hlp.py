"""Unit and integration tests for Hyperliquid HLP indexing, analytics, and dashboard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from hlp import metrics, update_index


def _synthetic_daily(returns: list[float], tvls: list[float] | None = None, start: str = "2025-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(returns) + 1, freq="D", tz="UTC")
    rets = [0.0, *returns]
    idx = np.cumprod(1.0 + np.asarray(rets, dtype=float))
    idx[0] = 1.0
    if tvls is None:
        tvl_arr = np.full(len(dates), 100_000_000.0)
    else:
        tvl_arr = np.asarray(tvls, dtype=float)
    delta_pnl = np.zeros(len(dates))
    delta_pnl[1:] = np.asarray(returns, dtype=float) * tvl_arr[:-1]
    cum_pnl = np.cumsum(delta_pnl)
    return pd.DataFrame(
        {
            "datetime_utc": dates,
            "account_value": tvl_arr,
            "cumulative_pnl": cum_pnl,
            "delta_pnl": delta_pnl,
            "daily_return": rets,
            "period_return": rets,
            "index": idx,
            "source": "dense_d_defillama",
            "tvl_source": "defillama",
        }
    )


class TestUpdateIndex(unittest.TestCase):
    def test_calibrate_and_merge_priority(self) -> None:
        t0 = 1_700_000_000_000
        t1 = t0 + 86_400_000
        portfolio = [
            [
                "allTime",
                {
                    "accountValueHistory": [[t0, "1000"], [t1, "1100"]],
                    "pnlHistory": [[t0, "100"], [t1, "150"]],
                },
            ],
            [
                "day",
                {
                    "accountValueHistory": [[t1, "1105"]],
                    "pnlHistory": [[t1, "10"]],
                },
            ],
        ]
        merged = update_index.build_merged_raw(portfolio)
        self.assertEqual(len(merged), 2)
        # day window has higher priority than allTime at collision timestamp t1
        self.assertEqual(merged.loc[merged["timestamp_ms"] == t1, "source"].iloc[0], "day")
        self.assertAlmostEqual(
            float(merged.loc[merged["timestamp_ms"] == t1, "account_value"].iloc[0]), 1105.0
        )
        # cumulative_pnl stays calibrated to allTime (150.0)
        self.assertAlmostEqual(
            float(merged.loc[merged["timestamp_ms"] == t1, "cumulative_pnl"].iloc[0]), 150.0
        )

    def test_build_normalized_index_flow_aware(self) -> None:
        # Deposit doubles TVL on day 1 without changing PnL -> return should be 0%
        t0 = 1_700_000_000_000
        raw = pd.DataFrame(
            {
                "timestamp_ms": [t0, t0 + 86_400_000, t0 + 2 * 86_400_000],
                "account_value": [1000.0, 2000.0, 2100.0],
                "cumulative_pnl": [0.0, 0.0, 100.0],
                "source": ["allTime", "allTime", "allTime"],
            }
        )
        idx_df = update_index.build_normalized_index(raw)
        self.assertAlmostEqual(float(idx_df["period_return"].iloc[1]), 0.0)
        # Day 2: +100 PnL on prior 2000 TVL = +5%
        self.assertAlmostEqual(float(idx_df["period_return"].iloc[2]), 0.05)
        self.assertAlmostEqual(float(idx_df["index"].iloc[-1]), 1.05)

    def test_densify_prefers_llama_tvl(self) -> None:
        d0 = pd.Timestamp("2025-01-01 23:59:59.999+00:00")
        d2 = pd.Timestamp("2025-01-03 23:59:59.999+00:00")
        anchors = pd.DataFrame(
            {
                "timestamp_ms": [int(d0.timestamp() * 1000), int(d2.timestamp() * 1000)],
                "datetime_utc": [d0, d2],
                "account_value": [1000.0, 1000.0],
                "cumulative_pnl": [0.0, 200.0],
            }
        )
        llama = pd.DataFrame(
            {
                "date_utc": pd.to_datetime(["2025-01-02"], utc=True),
                "tvl": [2000.0],
            }
        )
        dense = update_index.densify_calendar_series(anchors, llama, freq="D")
        self.assertEqual(len(dense), 3)
        self.assertEqual(dense["tvl_source"].tolist(), ["hl_interp", "defillama", "hl_interp"])
        self.assertAlmostEqual(float(dense["account_value"].iloc[1]), 2000.0)

    def test_atomic_write_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.csv"
            df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
            update_index._atomic_write_csv(df, target)
            loaded = pd.read_csv(target)
            self.assertEqual(len(loaded), 2)


class TestMetrics(unittest.TestCase):
    def test_compute_stats_arithmetic_sharpe_and_target_sortino(self) -> None:
        rets = [0.01, -0.005, 0.02, 0.005, 0.01, -0.002, 0.015]
        df = _synthetic_daily(rets)
        s0 = metrics.compute_stats(df, "daily_return", "test", risk_free_rate=0.0)
        s_rf = metrics.compute_stats(df, "daily_return", "test", risk_free_rate=0.05)

        ann = metrics._annualization_factor(df["datetime_utc"])
        r_arr = np.asarray(rets)
        expected_sharpe = (r_arr.mean() * ann) / (r_arr.std(ddof=1) * np.sqrt(ann))
        expected_down = np.sqrt(np.mean(np.minimum(r_arr, 0.0) ** 2)) * np.sqrt(ann)
        expected_sortino = (r_arr.mean() * ann) / expected_down

        self.assertAlmostEqual(s0["sharpe"], expected_sharpe, places=9)
        self.assertAlmostEqual(s0["sortino"], expected_sortino, places=9)
        self.assertLess(s_rf["sharpe"], s0["sharpe"])
        self.assertLess(s_rf["sortino"], s0["sortino"])

    def test_rolling_stats_respects_outlier_cap(self) -> None:
        rets = [0.001] * 35
        rets[20] = 0.25  # big outlier inside the 30d window
        df = _synthetic_daily(rets)
        capped, meta = metrics.cap_upper_returns(df, "daily_return", 5.0)
        self.assertTrue(meta["enabled"])

        r_raw = metrics.rolling_stats(df, windows=(30,))
        r_cap = metrics.rolling_stats(capped, windows=(30,))
        self.assertLess(float(r_cap["total_return"].iloc[0]), float(r_raw["total_return"].iloc[0]))

    def test_seasonality_preserves_first_day_of_bucket(self) -> None:
        # 89 returns = 90 calendar days (Jan 1 through Mar 31, 2025: 3 full months)
        rng = np.random.default_rng(42)
        rets = (rng.normal(0.001, 0.005, size=89)).tolist()
        df = _synthetic_daily(rets, start="2025-01-01")
        s = metrics.seasonality_stats(df, "daily_return", "month")
        detail = s.loc[~s["window"].isin(["AVG", "MEDIAN"])]
        compounded = float((1.0 + detail["total_return"]).prod())
        expected = float(df["index"].iloc[-1] / df["index"].iloc[0])
        self.assertAlmostEqual(compounded, expected, places=9)

    def test_rolling_timeseries(self) -> None:
        rets = [0.002 if i % 2 == 0 else -0.0005 for i in range(60)]
        df = _synthetic_daily(rets)
        ts = metrics.rolling_timeseries(df, window_days=30, risk_free_rate=0.04)
        self.assertEqual(len(ts), 31)
        self.assertTrue(ts["rolling_apr"].notna().all())
        self.assertTrue(ts["rolling_sharpe"].notna().all())

    def test_tvl_vs_yield_negative_slope(self) -> None:
        # As TVL grows 10x, daily return shrinks -> negative log-TVL correlation & slope
        n = 120
        tvls = np.geomspace(1e7, 1e8, n + 1)
        rets = (0.002 * (1e7 / tvls[:-1]) ** 0.5).tolist()
        df = _synthetic_daily(rets, tvls=tvls.tolist())
        frame, meta = metrics.tvl_vs_yield_frame(df, horizon_days=30)
        self.assertGreater(meta["n_points"], 50)
        self.assertLess(meta["corr_log_tvl"], -0.9)
        self.assertLess(meta["slope_per_10x_tvl"], 0.0)

    def test_top_drawdowns_recovered_and_ongoing(self) -> None:
        # Peak 1.0 -> drop -10% -> recover -> rise -> drop -5% ongoing
        rets = [-0.10, 0.05, 0.10, 0.02, -0.05]
        df = _synthetic_daily(rets)
        dd = metrics.top_drawdowns(df, top_n=5)
        self.assertEqual(len(dd), 2)
        self.assertAlmostEqual(float(dd.iloc[0]["depth"]), -0.10, places=6)
        self.assertTrue(bool(dd.iloc[0]["recovered"]))
        self.assertAlmostEqual(float(dd.iloc[1]["depth"]), -0.05, places=6)
        self.assertFalse(bool(dd.iloc[1]["recovered"]))

    def test_benchmark_curve_and_coverage(self) -> None:
        df = _synthetic_daily([0.001] * 365)
        bench = metrics.benchmark_curve(df, annual_rate=0.05)
        self.assertAlmostEqual(float(bench["index"].iloc[0]), 1.0)
        self.assertAlmostEqual(float(bench["index"].iloc[-1]), 1.05, places=3)

        # Sparse native anchors (every 10 days) should trigger sparse_warning
        native_sparse = df.iloc[::10].copy()
        cov = metrics.anchor_coverage_stats(df, native_sparse)
        self.assertTrue(cov["sparse_warning"])
        self.assertAlmostEqual(cov["llama_tvl_share"], 1.0)


class TestDashboardSmoke(unittest.TestCase):
    def test_streamlit_app_renders_with_controls(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, f"Initial exceptions: {at.exception}")

        # Set risk-free rate = 4.5% and enable benchmark overlay + outlier cap
        at.number_input(key="risk_free_rate_pct").set_value(4.5).run()
        self.assertEqual(len(at.exception), 0, f"RF exceptions: {at.exception}")

        at.checkbox(key="show_cash_benchmark").check().run()
        self.assertEqual(len(at.exception), 0, f"Benchmark exceptions: {at.exception}")

        at.checkbox[1].check().run()
        self.assertEqual(len(at.exception), 0, f"Cap exceptions: {at.exception}")


if __name__ == "__main__":
    unittest.main()
