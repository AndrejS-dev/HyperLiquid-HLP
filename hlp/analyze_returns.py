"""
HLP TVL-normalized index analysis CLI + backwards-compatible re-export module.

CLI:
  python hlp/analyze_returns.py
  python hlp/analyze_returns.py --json
  python hlp/analyze_returns.py --rf 0.045

Dashboard:
  streamlit run streamlit_app.py
  streamlit run hlp/analyze_returns.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as `python hlp/analyze_returns.py` without PYTHONPATH=.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hlp.charts import (  # noqa: E402, F401
    COLORS,
    plot_index_overview,
    plot_returns_histogram,
    plot_rolling_comparison,
    plot_rolling_timeseries,
    plot_seasonality_bars,
    plot_tvl_vs_yield,
)
from hlp.dashboard import run_dashboard  # noqa: E402, F401
from hlp.metrics import (  # noqa: E402, F401
    DAILY_INDEX_CSV,
    DATA_DIR,
    DEFILLAMA_START_UTC,
    INDEX_CSV,
    INDEX_NATIVE_CSV,
    LLAMA_TVL_CSV,
    RAW_CSV,
    STATS_CSV,
    VAULT_ADDRESS,
    VAULT_URL,
    WEEKLY_INDEX_CSV,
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
    print_report,
    rolling_stats,
    rolling_timeseries,
    seasonality_stats,
    slice_and_rebase,
    top_drawdowns,
    tvl_vs_yield_frame,
)


def _running_in_streamlit() -> bool:
    return "streamlit.runtime.scriptrunner.script_runner" in sys.modules


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze HLP normalized index returns")
    parser.add_argument("--json", action="store_true", help="Print full JSON instead of report")
    parser.add_argument(
        "--rf",
        type=float,
        default=0.0,
        help="Annual risk-free rate as a decimal (e.g. 0.045 for 4.5%%)",
    )
    args = parser.parse_args()
    result = analyze(risk_free_rate=args.rf)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print_report(result)


if __name__ == "__main__":
    if _running_in_streamlit():
        run_dashboard()
    else:
        main()
