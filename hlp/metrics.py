"""Pure analytics and data-loading helpers for the Hyperliquid HLP vault index."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
DAILY_INDEX_CSV = DATA_DIR / "hlp_daily_index.csv"
INDEX_CSV = DAILY_INDEX_CSV  # canonical dense daily series
WEEKLY_INDEX_CSV = DATA_DIR / "hlp_weekly_index.csv"
INDEX_NATIVE_CSV = DATA_DIR / "hlp_index_native.csv"
RAW_CSV = DATA_DIR / "hlp_raw.csv"
LLAMA_TVL_CSV = DATA_DIR / "hlp_llama_tvl.csv"
STATS_CSV = DATA_DIR / "hlp_stats.csv"

VAULT_ADDRESS = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
VAULT_URL = f"https://app.hyperliquid.xyz/vaults/{VAULT_ADDRESS}"
DEFILLAMA_START_UTC = pd.Timestamp("2024-12-01", tz="UTC")


def is_hosted_streamlit() -> bool:
    """True on Streamlit Community Cloud / similar hosted runtimes."""
    if os.environ.get("HLP_HOSTED", "").strip().lower() in {"1", "true", "yes"}:
        return True
    if os.environ.get("STREAMLIT_RUNTIME_ENV", "").strip().lower() == "cloud":
        return True
    return Path("/mount/src").exists() or (Path("/app").exists() and Path("/app/hlp").exists())


def allow_live_fetch() -> bool:
    """
    Live API refresh writes local CSVs. On hosted Streamlit those writes are
    ephemeral, so default off there. Override with secret/env HLP_ALLOW_LIVE_FETCH=1.
    """
    flag = os.environ.get("HLP_ALLOW_LIVE_FETCH", "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    if flag in {"0", "false", "no"}:
        return False
    return not is_hosted_streamlit()


def data_as_of_label(
    native: pd.DataFrame | None = None,
    daily: pd.DataFrame | None = None,
) -> str:
    """Return the latest observed data timestamp in UTC (avoids deploy-time file mtime)."""
    if native is not None and not native.empty and "datetime_utc" in native.columns:
        ts = pd.to_datetime(native["datetime_utc"], utc=True).max()
        if pd.notna(ts):
            return ts.strftime("%Y-%m-%d %H:%M UTC")
    if daily is not None and not daily.empty and "datetime_utc" in daily.columns:
        ts = pd.to_datetime(daily["datetime_utc"], utc=True).max()
        if pd.notna(ts):
            return ts.strftime("%Y-%m-%d UTC")

    for path, fmt in (
        (INDEX_NATIVE_CSV, "%Y-%m-%d %H:%M UTC"),
        (RAW_CSV, "%Y-%m-%d %H:%M UTC"),
        (DAILY_INDEX_CSV, "%Y-%m-%d UTC"),
    ):
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path, usecols=["datetime_utc"])
            ts = pd.to_datetime(frame["datetime_utc"], utc=True).max()
            if pd.notna(ts):
                return ts.strftime(fmt)
        except Exception:
            continue

    paths = [
        p
        for p in (DAILY_INDEX_CSV, WEEKLY_INDEX_CSV, INDEX_NATIVE_CSV, RAW_CSV)
        if p.exists()
    ]
    if not paths:
        return "n/a"
    latest = max(p.stat().st_mtime for p in paths)
    return datetime.fromtimestamp(latest, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _max_drawdown(index: pd.Series) -> float:
    peak = index.cummax()
    dd = index / peak - 1.0
    return float(dd.min()) if len(dd) else float("nan")


def _drawdown_series(index: pd.Series) -> pd.Series:
    peak = index.cummax()
    return index / peak - 1.0


def _annualization_factor(dates: pd.Series) -> float:
    if len(dates) < 2:
        return float("nan")
    span_days = (dates.iloc[-1] - dates.iloc[0]).total_seconds() / 86400.0
    if span_days <= 0:
        return float("nan")
    return (len(dates) - 1) / span_days * 365.25


def _pct(x: float, digits: int = 2) -> str:
    return f"{100.0 * x:.{digits}f}%" if x == x else "n/a"


def _fmt_num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}" if x == x else "n/a"


def _pp_delta(curr: float, base: float, digits: int = 2) -> str | None:
    if curr != curr or base != base:
        return None
    return f"{100.0 * (curr - base):+.{digits}f} pp vs raw"


def _num_delta(curr: float, base: float, digits: int = 2) -> str | None:
    if curr != curr or base != base:
        return None
    return f"{curr - base:+.{digits}f} vs raw"


def compute_stats(
    df: pd.DataFrame,
    return_col: str,
    freq_label: str,
    risk_free_rate: float = 0.0,
) -> dict:
    """
    Compute return, volatility, Sharpe, Sortino, and drawdown metrics.

    Sharpe uses standard arithmetic annualization: (mean * ann_factor - rf) / vol_ann.
    Sortino uses target downside deviation (RMS of min(r - rf_period, 0) across all periods).
    """
    work = df.copy()
    if "datetime_utc" in work.columns:
        work["datetime_utc"] = pd.to_datetime(work["datetime_utc"], utc=True)
    elif "date_utc" in work.columns:
        work["datetime_utc"] = pd.to_datetime(work["date_utc"], utc=True)
    else:
        work["datetime_utc"] = pd.to_datetime(work["timestamp_ms"], unit="ms", utc=True)

    work = work.sort_values("datetime_utc").reset_index(drop=True)
    rets = work[return_col].astype(float)
    rets_ex_first = rets.iloc[1:].replace([np.inf, -np.inf], np.nan).dropna()

    start = work["datetime_utc"].iloc[0]
    end = work["datetime_utc"].iloc[-1]
    years = (end - start).total_seconds() / (365.25 * 86400.0)
    total_return = float(work["index"].iloc[-1] / work["index"].iloc[0] - 1.0)
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else float("nan")

    ann_factor = _annualization_factor(work["datetime_utc"])
    vol = float(rets_ex_first.std(ddof=1)) if len(rets_ex_first) > 1 else float("nan")
    vol_ann = vol * np.sqrt(ann_factor) if np.isfinite(vol) and np.isfinite(ann_factor) else float("nan")
    mean = float(rets_ex_first.mean()) if len(rets_ex_first) else float("nan")
    mean_ann_arith = (
        mean * ann_factor if np.isfinite(mean) and np.isfinite(ann_factor) else float("nan")
    )
    mean_ann = (
        (1.0 + mean) ** ann_factor - 1.0
        if np.isfinite(mean) and np.isfinite(ann_factor)
        else float("nan")
    )
    median = float(rets_ex_first.median()) if len(rets_ex_first) else float("nan")
    median_ann = (
        (1.0 + median) ** ann_factor - 1.0
        if np.isfinite(median) and np.isfinite(ann_factor)
        else float("nan")
    )

    rf = float(risk_free_rate)
    excess_ann = mean_ann_arith - rf if np.isfinite(mean_ann_arith) else float("nan")

    if len(rets_ex_first) > 1 and np.isfinite(ann_factor) and ann_factor > 0:
        rf_period = (1.0 + rf) ** (1.0 / ann_factor) - 1.0 if rf != 0.0 else 0.0
        shortfall = np.minimum(rets_ex_first.to_numpy(dtype=float) - rf_period, 0.0)
        downside_dev = float(np.sqrt(np.mean(shortfall * shortfall)))
        downside_ann = downside_dev * np.sqrt(ann_factor)
    else:
        downside_ann = float("nan")

    sharpe = (
        excess_ann / vol_ann
        if np.isfinite(excess_ann) and np.isfinite(vol_ann) and vol_ann > 0
        else float("nan")
    )
    sortino = (
        excess_ann / downside_ann
        if np.isfinite(excess_ann) and np.isfinite(downside_ann) and downside_ann > 0
        else float("nan")
    )

    return {
        "freq": freq_label,
        "n_obs": int(len(work)),
        "n_returns": int(len(rets_ex_first)),
        "start_utc": str(start),
        "end_utc": str(end),
        "years": years,
        "index_start": float(work["index"].iloc[0]),
        "index_end": float(work["index"].iloc[-1]),
        "total_return": total_return,
        "cagr": cagr,
        "mean_period_return": mean,
        "median_period_return": median,
        "median_ann": median_ann,
        "vol_period": vol,
        "vol_ann": vol_ann,
        "mean_ann": mean_ann,
        "mean_ann_arith": mean_ann_arith,
        "downside_ann": downside_ann,
        "risk_free_rate": rf,
        "sharpe": sharpe,
        "sortino": sortino,
        "skew": float(rets_ex_first.skew()) if len(rets_ex_first) > 2 else float("nan"),
        "kurtosis": float(rets_ex_first.kurtosis()) if len(rets_ex_first) > 3 else float("nan"),
        "best_period_return": float(rets_ex_first.max()) if len(rets_ex_first) else float("nan"),
        "worst_period_return": float(rets_ex_first.min()) if len(rets_ex_first) else float("nan"),
        "pct_positive_periods": float((rets_ex_first > 0).mean()) if len(rets_ex_first) else float("nan"),
        "max_drawdown": _max_drawdown(work["index"].astype(float)),
        "tvl_last": float(work["account_value"].iloc[-1]),
        "ann_factor_used": ann_factor,
    }


def rolling_stats(
    daily: pd.DataFrame,
    windows: tuple[int, ...] = (7, 30, 90, 365),
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    d = daily.copy()
    d["datetime_utc"] = pd.to_datetime(d["datetime_utc"], utc=True)
    d = d.sort_values("datetime_utc").reset_index(drop=True)
    if d.empty:
        return pd.DataFrame()
    end = d["datetime_utc"].iloc[-1]
    rows = []
    for w in windows:
        start = end - pd.Timedelta(days=w)
        prior = d.loc[d["datetime_utc"] <= start]
        inside = d.loc[d["datetime_utc"] > start]
        if inside.empty:
            continue
        if not prior.empty:
            tail = pd.concat([prior.iloc[[-1]], inside], ignore_index=True)
        else:
            tail = inside.copy()
        if len(tail) < 2:
            continue

        ret_col = (
            "daily_return"
            if "daily_return" in tail.columns
            else ("period_return" if "period_return" in tail.columns else None)
        )
        if ret_col is not None:
            rets = (
                pd.to_numeric(tail[ret_col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .copy()
            )
        else:
            prev_av = tail["account_value"].shift(1)
            delta_pnl = tail["cumulative_pnl"] - tail["cumulative_pnl"].shift(1)
            rets = (
                (delta_pnl / prev_av)
                .mask(prev_av.notna() & (prev_av <= 0), 0.0)
                .fillna(0.0)
            )
        rets.iloc[0] = 0.0
        idx = (1.0 + rets).cumprod()
        idx.iloc[0] = 1.0
        window_df = tail.copy()
        window_df["daily_return"] = rets
        window_df["index"] = idx
        s = compute_stats(
            window_df,
            "daily_return",
            f"daily_last_{w}d",
            risk_free_rate=risk_free_rate,
        )
        s["window_days"] = w
        s["n_calendar_days"] = w
        rows.append(s)
    return pd.DataFrame(rows)


def rolling_timeseries(
    daily: pd.DataFrame,
    window_days: int = 30,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """Compute trailing rolling APR, annualized volatility, and Sharpe over time."""
    if daily.empty or len(daily) <= window_days or window_days < 2:
        return pd.DataFrame()

    work = daily.copy()
    work["datetime_utc"] = pd.to_datetime(work["datetime_utc"], utc=True)
    work = work.sort_values("datetime_utc").reset_index(drop=True)
    ret_col = "daily_return" if "daily_return" in work.columns else "period_return"
    rets = pd.to_numeric(work[ret_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    idx = pd.to_numeric(work["index"], errors="coerce")

    # Mask origin row return so it does not pollute the first rolling window.
    rets_clean = rets.copy()
    rets_clean.iloc[0] = np.nan

    rolling_ret = idx / idx.shift(window_days) - 1.0
    rolling_apr = np.where(
        rolling_ret > -1.0,
        np.power(1.0 + rolling_ret, 365.25 / float(window_days)) - 1.0,
        np.nan,
    )
    rolling_vol_ann = rets_clean.rolling(window_days, min_periods=window_days).std(ddof=1) * np.sqrt(365.25)
    rolling_mean_ann = rets_clean.rolling(window_days, min_periods=window_days).mean() * 365.25
    rolling_sharpe = np.where(
        rolling_vol_ann > 1e-12,
        (rolling_mean_ann - float(risk_free_rate)) / rolling_vol_ann,
        np.nan,
    )

    out = pd.DataFrame(
        {
            "datetime_utc": work["datetime_utc"],
            "account_value": work["account_value"].astype(float),
            "rolling_return": rolling_ret,
            "rolling_apr": rolling_apr,
            "rolling_vol_ann": rolling_vol_ann,
            "rolling_sharpe": rolling_sharpe,
        }
    )
    return out.iloc[window_days:].reset_index(drop=True)


def tvl_vs_yield_frame(
    daily: pd.DataFrame,
    horizon_days: int = 30,
) -> tuple[pd.DataFrame, dict]:
    """Build TVL vs forward annualized yield dataset and log-TVL OLS summary."""
    empty_meta = {
        "horizon_days": int(horizon_days),
        "n_points": 0,
        "corr_log_tvl": float("nan"),
        "slope_per_10x_tvl": float("nan"),
        "intercept": float("nan"),
    }
    if daily.empty or len(daily) <= horizon_days or horizon_days < 1:
        return pd.DataFrame(), empty_meta

    work = daily.copy()
    work["datetime_utc"] = pd.to_datetime(work["datetime_utc"], utc=True)
    work = work.sort_values("datetime_utc").reset_index(drop=True)
    idx = pd.to_numeric(work["index"], errors="coerce")
    tvl = pd.to_numeric(work["account_value"], errors="coerce")

    fwd_ret = idx.shift(-horizon_days) / idx - 1.0
    fwd_apr = np.where(
        fwd_ret > -1.0,
        np.power(1.0 + fwd_ret, 365.25 / float(horizon_days)) - 1.0,
        np.nan,
    )

    frame = pd.DataFrame(
        {
            "datetime_utc": work["datetime_utc"],
            "year": work["datetime_utc"].dt.strftime("%Y"),
            "tvl": tvl,
            "fwd_return": fwd_ret,
            "fwd_apr": fwd_apr,
        }
    )
    frame = frame.dropna(subset=["tvl", "fwd_apr"])
    frame = frame.loc[frame["tvl"] > 0].reset_index(drop=True)
    if len(frame) < 3:
        empty_meta["n_points"] = int(len(frame))
        return frame, empty_meta

    log_tvl = np.log10(frame["tvl"].to_numpy(dtype=float))
    y = frame["fwd_apr"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(log_tvl, y, 1)
    corr = float(np.corrcoef(log_tvl, y)[0, 1]) if np.std(log_tvl) > 0 and np.std(y) > 0 else float("nan")
    frame["trend_apr"] = slope * log_tvl + intercept

    meta = {
        "horizon_days": int(horizon_days),
        "n_points": int(len(frame)),
        "corr_log_tvl": corr,
        "slope_per_10x_tvl": float(slope),
        "intercept": float(intercept),
    }
    return frame, meta


def top_drawdowns(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Identify distinct peak-to-trough-to-recovery drawdown episodes sorted by depth."""
    if df.empty or len(df) < 2:
        return pd.DataFrame()

    work = df.copy()
    work["datetime_utc"] = pd.to_datetime(work["datetime_utc"], utc=True)
    work = work.sort_values("datetime_utc").reset_index(drop=True)
    dates = work["datetime_utc"].tolist()
    values = work["index"].astype(float).to_numpy()

    episodes: list[dict] = []
    peak_val = values[0]
    peak_idx = 0
    in_dd = False
    trough_val = peak_val
    trough_idx = 0

    for i in range(1, len(values)):
        val = values[i]
        if val >= peak_val:
            if in_dd and trough_val < peak_val:
                episodes.append(
                    {
                        "peak_utc": dates[peak_idx],
                        "trough_utc": dates[trough_idx],
                        "recovery_utc": dates[i],
                        "depth": float(trough_val / peak_val - 1.0),
                        "peak_to_trough_days": (dates[trough_idx] - dates[peak_idx]).total_seconds() / 86400.0,
                        "recovery_days": (dates[i] - dates[trough_idx]).total_seconds() / 86400.0,
                        "total_days": (dates[i] - dates[peak_idx]).total_seconds() / 86400.0,
                        "recovered": True,
                    }
                )
            peak_val = val
            peak_idx = i
            in_dd = False
            trough_val = val
            trough_idx = i
        else:
            if not in_dd:
                in_dd = True
                trough_val = val
                trough_idx = i
            elif val < trough_val:
                trough_val = val
                trough_idx = i

    if in_dd and trough_val < peak_val:
        episodes.append(
            {
                "peak_utc": dates[peak_idx],
                "trough_utc": dates[trough_idx],
                "recovery_utc": pd.NaT,
                "depth": float(trough_val / peak_val - 1.0),
                "peak_to_trough_days": (dates[trough_idx] - dates[peak_idx]).total_seconds() / 86400.0,
                "recovery_days": float("nan"),
                "total_days": (dates[-1] - dates[peak_idx]).total_seconds() / 86400.0,
                "recovered": False,
            }
        )

    if not episodes:
        return pd.DataFrame()

    out = pd.DataFrame(episodes).sort_values("depth", ascending=True).head(top_n).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def anchor_coverage_stats(
    window_df: pd.DataFrame,
    native_df: pd.DataFrame | None = None,
) -> dict:
    """Measure observed HL anchor density and DefiLlama TVL share in the active window."""
    if window_df.empty:
        return {
            "n_points": 0,
            "span_days": 0.0,
            "n_anchors": 0,
            "days_per_anchor": float("nan"),
            "llama_tvl_share": float("nan"),
            "sparse_warning": False,
        }

    dates = pd.to_datetime(window_df["datetime_utc"], utc=True)
    start = dates.min()
    end = dates.max()
    span_days = max(0.0, (end - start).total_seconds() / 86400.0)

    n_anchors = 0
    if native_df is not None and not native_df.empty and "datetime_utc" in native_df.columns:
        ndates = pd.to_datetime(native_df["datetime_utc"], utc=True)
        # Include end-of-day UTC for daily grid alignment.
        end_eod = end + pd.Timedelta(days=1)
        n_anchors = int(((ndates >= start) & (ndates < end_eod)).sum())

    days_per_anchor = (
        span_days / max(1, n_anchors - 1)
        if n_anchors >= 2 and span_days > 0
        else float("nan")
    )

    if "tvl_source" in window_df.columns:
        llama_share = float((window_df["tvl_source"] == "defillama").mean())
    elif "source" in window_df.columns:
        llama_share = float(window_df["source"].astype(str).str.contains("defillama").mean())
    else:
        llama_share = float("nan")

    return {
        "n_points": int(len(window_df)),
        "span_days": span_days,
        "n_anchors": n_anchors,
        "days_per_anchor": days_per_anchor,
        "llama_tvl_share": llama_share,
        "sparse_warning": bool(np.isfinite(days_per_anchor) and days_per_anchor > 3.0),
    }


def benchmark_curve(df: pd.DataFrame, annual_rate: float) -> pd.DataFrame:
    """Build a compounded cash / risk-free benchmark index starting at 1.0."""
    if df.empty:
        return pd.DataFrame(columns=["datetime_utc", "index"])
    dates = pd.to_datetime(df["datetime_utc"], utc=True)
    elapsed_years = (dates - dates.iloc[0]).dt.total_seconds() / (365.25 * 86400.0)
    bench = np.power(1.0 + float(annual_rate), elapsed_years.to_numpy(dtype=float))
    return pd.DataFrame({"datetime_utc": dates, "index": bench})


def load_index_frame(path: Path = DAILY_INDEX_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    if "period_return" not in df.columns and "daily_return" in df.columns:
        df["period_return"] = df["daily_return"]
    if "daily_return" not in df.columns and "period_return" in df.columns:
        df["daily_return"] = df["period_return"]
    return df.sort_values("datetime_utc").reset_index(drop=True)


def load_daily_frame(path: Path = DAILY_INDEX_CSV) -> pd.DataFrame:
    return load_index_frame(path)


def slice_and_rebase(
    df: pd.DataFrame,
    start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Keep observations on/after start and rebase index to 1.0 at the new origin."""
    out = df.copy()
    out["datetime_utc"] = pd.to_datetime(out["datetime_utc"], utc=True)
    out = out.sort_values("datetime_utc").reset_index(drop=True)
    if out.empty:
        return out

    if start is not None:
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        else:
            start_ts = start_ts.tz_convert("UTC")
        out = out.loc[out["datetime_utc"] >= start_ts].reset_index(drop=True)
        if out.empty:
            return out

    base = float(out["index"].iloc[0])
    if base != 0.0 and np.isfinite(base):
        out["index"] = out["index"].astype(float) / base
    out.loc[out.index[0], "index"] = 1.0

    for col in ("period_return", "daily_return", "delta_pnl"):
        if col in out.columns:
            out.loc[out.index[0], col] = 0.0
    return out


def cap_upper_returns(
    df: pd.DataFrame,
    return_col: str,
    top_pct: float,
) -> tuple[pd.DataFrame, dict]:
    """
    Cap the top `top_pct`% of period returns at the highest remaining return
    (upper winsorization), then rebuild the equity index from 1.0.
    """
    out = df.copy().reset_index(drop=True)
    if out.empty or len(out) < 3 or top_pct <= 0:
        meta = {
            "enabled": False,
            "top_pct": float(top_pct),
            "cap_return": float("nan"),
            "n_capped": 0,
            "n_returns": max(0, len(out) - 1),
        }
        return out, meta

    raw = out[return_col].astype(float).copy()
    sample = raw.iloc[1:].replace([np.inf, -np.inf], np.nan).dropna()
    if sample.empty:
        meta = {
            "enabled": False,
            "top_pct": float(top_pct),
            "cap_return": float("nan"),
            "n_capped": 0,
            "n_returns": 0,
        }
        return out, meta

    q = max(0.0, min(100.0, float(top_pct)))
    cap_level = float(sample.quantile(1.0 - q / 100.0))
    capped = raw.clip(upper=cap_level)
    capped.iloc[0] = 0.0
    n_capped = int((raw.iloc[1:] > cap_level).sum())

    out[return_col] = capped
    if return_col != "period_return" and "period_return" in out.columns:
        out["period_return"] = capped
    if return_col != "daily_return" and "daily_return" in out.columns:
        out["daily_return"] = capped
    if "period_return" not in out.columns:
        out["period_return"] = capped
    if "daily_return" not in out.columns:
        out["daily_return"] = capped

    prev_av = out["account_value"].shift(1)
    out["delta_pnl"] = capped * prev_av
    out.loc[out.index[0], "delta_pnl"] = 0.0

    rebuilt = (1.0 + capped.fillna(0.0)).cumprod()
    rebuilt.iloc[0] = 1.0
    out["index"] = rebuilt
    out["return_capped"] = raw > cap_level
    out.loc[out.index[0], "return_capped"] = False

    meta = {
        "enabled": True,
        "top_pct": q,
        "cap_return": cap_level,
        "n_capped": n_capped,
        "n_returns": int(len(sample)),
        "pct_capped": float(n_capped / len(sample)) if len(sample) else float("nan"),
    }
    return out, meta


def seasonality_stats(
    df: pd.DataFrame,
    return_col: str,
    grain: str,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """
    Windowed performance by calendar grain (`year` | `quarter` | `month` | `week`).
    Each bucket prepends the preceding closing anchor so the first period of every
    calendar window is included.
    """
    work = df.copy()
    work["datetime_utc"] = pd.to_datetime(work["datetime_utc"], utc=True)
    work = work.sort_values("datetime_utc").reset_index(drop=True)
    if work.empty or return_col not in work.columns:
        return pd.DataFrame()

    grain = grain.lower()
    if grain == "year":
        work["_bucket"] = work["datetime_utc"].dt.strftime("%Y")
        label = "Year"
    elif grain == "quarter":
        work["_bucket"] = (
            work["datetime_utc"].dt.tz_convert("UTC").dt.strftime("%Y")
            + "-Q"
            + work["datetime_utc"].dt.quarter.astype(str)
        )
        label = "Quarter"
    elif grain == "month":
        work["_bucket"] = work["datetime_utc"].dt.strftime("%Y-%m")
        label = "Month"
    elif grain == "week":
        work["_bucket"] = work["datetime_utc"].dt.strftime("%G-W%V")
        label = "Week"
    else:
        raise ValueError(f"Unknown seasonality grain: {grain}")

    rows: list[dict] = []
    for bucket, group in work.groupby("_bucket", sort=True):
        if len(group) < 2:
            continue
        first_pos = int(group.index[0])
        if first_pos > 0:
            g = pd.concat([work.iloc[[first_pos - 1]], group], ignore_index=True)
        else:
            g = group.reset_index(drop=True)
        n_bucket_obs = int(len(group))

        rets = (
            pd.to_numeric(g[return_col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .copy()
        )
        rets.iloc[0] = 0.0
        idx = (1.0 + rets).cumprod()
        idx.iloc[0] = 1.0
        window = g.copy()
        window[return_col] = rets
        window["period_return"] = rets
        window["daily_return"] = rets
        window["index"] = idx
        s = compute_stats(
            window,
            return_col,
            f"{grain}_{bucket}",
            risk_free_rate=risk_free_rate,
        )
        rows.append(
            {
                "grain": label,
                "window": str(bucket),
                "n_obs": n_bucket_obs,
                "total_return": s["total_return"],
                "cagr": s["cagr"],
                "sharpe": s["sharpe"],
                "sortino": s["sortino"],
                "max_drawdown": s["max_drawdown"],
                "vol_ann": s["vol_ann"],
                "hit_rate": s["pct_positive_periods"],
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    metric_cols = [
        "total_return",
        "cagr",
        "sharpe",
        "sortino",
        "max_drawdown",
        "vol_ann",
        "hit_rate",
    ]
    avg = {
        "grain": label,
        "window": "AVG",
        "n_obs": int(out["n_obs"].mean()) if len(out) else 0,
        **{col: float(out[col].mean()) for col in metric_cols},
    }
    med = {
        "grain": label,
        "window": "MEDIAN",
        "n_obs": int(out["n_obs"].median()) if len(out) else 0,
        **{col: float(out[col].median()) for col in metric_cols},
    }
    return pd.concat([out, pd.DataFrame([avg, med])], ignore_index=True)


def analyze(*, write_stats: bool | None = None, risk_free_rate: float = 0.0) -> dict:
    if not DAILY_INDEX_CSV.exists():
        raise FileNotFoundError(f"Missing {DAILY_INDEX_CSV}. Run update_index.py first.")

    if write_stats is None:
        write_stats = not is_hosted_streamlit()

    result: dict = {}
    tables: list[pd.DataFrame] = []

    daily = load_daily_frame(DAILY_INDEX_CSV)
    daily_stats = compute_stats(daily, "daily_return", "daily_dense", risk_free_rate=risk_free_rate)
    result["daily"] = daily_stats
    tables.append(pd.DataFrame([{"section": "daily_dense", **daily_stats}]))

    if WEEKLY_INDEX_CSV.exists():
        weekly = load_index_frame(WEEKLY_INDEX_CSV)
        weekly_stats = compute_stats(
            weekly, "period_return", "weekly_dense", risk_free_rate=risk_free_rate
        )
        result["weekly"] = weekly_stats
        tables.append(pd.DataFrame([{"section": "weekly_dense", **weekly_stats}]))

    if INDEX_NATIVE_CSV.exists():
        native = load_index_frame(INDEX_NATIVE_CSV)
        native_stats = compute_stats(
            native, "period_return", "native_samples", risk_free_rate=risk_free_rate
        )
        result["native_samples"] = native_stats
        tables.append(pd.DataFrame([{"section": "native_samples", **native_stats}]))

    roll = rolling_stats(daily, risk_free_rate=risk_free_rate)
    if not roll.empty:
        result["rolling_daily_windows"] = roll.to_dict(orient="records")
        roll_out = roll.copy()
        roll_out.insert(0, "section", "rolling")
        tables.append(roll_out)

    stats_df = pd.concat(tables, ignore_index=True, sort=False)
    if write_stats:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        stats_df.to_csv(STATS_CSV, index=False)
        result["stats_csv"] = str(STATS_CSV)
    return result


def print_report(result: dict) -> None:
    for key in ("daily", "weekly", "native_samples"):
        if key not in result:
            continue
        s = result[key]
        print(f"\n=== {key} ===")
        print(f"span: {s['start_utc']} -> {s['end_utc']} ({s['years']:.2f}y)")
        print(f"points: {s['n_obs']}  returns: {s['n_returns']}")
        print(f"index: {s['index_start']:.6f} -> {s['index_end']:.6f}")
        print(f"total return: {_pct(s['total_return'])}   CAGR: {_pct(s['cagr'])}")
        if s["sharpe"] == s["sharpe"]:
            print(f"vol (ann): {_pct(s['vol_ann'])}   Sharpe: {s['sharpe']:.3f}")
        else:
            print(f"vol (ann): {_pct(s['vol_ann'])}")
        print(f"Sortino: {s['sortino']:.3f}" if s["sortino"] == s["sortino"] else "Sortino: n/a")
        print(f"max drawdown: {_pct(s['max_drawdown'])}")
        print(
            f"best/worst period: {_pct(s['best_period_return'])} / {_pct(s['worst_period_return'])}"
        )
        print(f"share positive periods: {_pct(s['pct_positive_periods'])}")
        print(
            f"median period: {_pct(s['median_period_return'], 4)}   "
            f"median CAGR: {_pct(s['median_ann'])}"
        )
        print(f"TVL last: {s['tvl_last']:,.2f}")

    if result.get("rolling_daily_windows"):
        print("\n=== rolling daily windows ===")
        for s in result["rolling_daily_windows"]:
            if s["sharpe"] == s["sharpe"]:
                print(
                    f"{s['window_days']:>4}d  ret={_pct(s['total_return'])}  "
                    f"vol={_pct(s['vol_ann'])}  sharpe={s['sharpe']:.2f}  "
                    f"mdd={_pct(s['max_drawdown'])}"
                )
            else:
                print(
                    f"{s['window_days']:>4}d  ret={_pct(s['total_return'])}  "
                    f"vol={_pct(s['vol_ann'])}  mdd={_pct(s['max_drawdown'])}"
                )
    print(f"\nWrote {result.get('stats_csv')}")
