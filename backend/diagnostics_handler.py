import logging
import pandas as pd

from os.path import basename
from typing import Any


########################################################################################################################
########################################             DIAGNOSTICS               #########################################
########################################################################################################################


def analyze_trades_per_ticker(trades_log: list[dict], top_n: int = 20) -> pd.DataFrame:
    """
    Analyzes profit distribution across tickers to detect concentration risk.

    Calculates per-ticker statistics from a trades log and identifies whether
    strategy returns are broadly distributed or concentrated in a few lucky tickers.
    High concentration (e.g., 80% of profit from 10% of tickers) suggests the
    strategy is not robust and may be overfitting to specific market conditions.

    Args:
        trades_log (list[dict]): List of completed trades produced by run_backtest().
                                 Required keys per trade: "ticker", "net_pnl".
        top_n (int): Number of top contributors to display. Default 20.

    Returns:
        pd.DataFrame: DataFrame sorted by total_pnl descending with columns:
                      - ticker (str): Ticker symbol
                      - trade_count (int): Number of trades for this ticker
                      - total_pnl (float): Cumulative net P&L for this ticker in PLN
                      - avg_pnl (float): Average net P&L per trade in PLN
                      - pnl_pct (float): This ticker's contribution to total portfolio P&L
                      - cumulative_pnl_pct (float): Running sum of pnl_pct (for concentration analysis)
                      Returns empty DataFrame if trades_log is empty.

    Example:
        --> from backend.diagnostics_handler import analyze_trades_per_ticker
        --> results = strategy.run_backtest()
        --> analysis = analyze_trades_per_ticker(results["trades_log"])
        --> print(analysis.head(10))
             ticker  trade_count  total_pnl  avg_pnl  pnl_pct  cumulative_pnl_pct
        0      KGHM           53    4523.45    85.35    12.5%              12.5%
        1      PKO            47    3890.12    82.77    10.8%              23.3%
        ...
        --> # Check concentration: do top 10 tickers generate >80% of profit?
        --> top10_contribution = analysis.head(10)["pnl_pct"].sum()
        --> if top10_contribution > 0.80:
        ...     print("WARNING: High concentration risk!")
    """
    if not trades_log:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- Empty trades_log provided. "
            f"Returning empty DataFrame."
        )
        return pd.DataFrame()

    trades_df = pd.DataFrame(trades_log)

    # Group by ticker and calculate statistics
    per_ticker = trades_df.groupby("ticker").agg(
        trade_count=("net_pnl", "count"),
        total_pnl=("net_pnl", "sum"),
        avg_pnl=("net_pnl", "mean")
    ).reset_index()

    # Calculate percentage contribution and cumulative
    total_portfolio_pnl = per_ticker["total_pnl"].sum()

    if total_portfolio_pnl == 0:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- Total portfolio P&L is zero. "
            f"Cannot calculate percentage contributions."
        )
        per_ticker["pnl_pct"] = 0.0
        per_ticker["cumulative_pnl_pct"] = 0.0
    else:
        per_ticker["pnl_pct"] = (per_ticker["total_pnl"] / total_portfolio_pnl) * 100
        per_ticker = per_ticker.sort_values("total_pnl", ascending=False).reset_index(drop=True)
        per_ticker["cumulative_pnl_pct"] = per_ticker["pnl_pct"].cumsum()

    logging.info(
        f" ✅ {basename(__file__)} --- Analyzed {len(per_ticker)} tickers "
        f"({len(trades_df)} total trades). "
        f"Returning top {min(top_n, len(per_ticker))} contributors."
    )

    return per_ticker.head(top_n)


def analyze_survivorship_bias(trades_log: list[dict], tickers: list[str]) -> dict[str, Any]:
    """
    Detects potential survivorship bias by identifying tickers that were traded
    vs tickers that generated signals but produced no trades.

    Survivorship bias occurs when the backtest only includes tickers that "survived"
    to the present day, excluding delisted or failed companies. If stocks.yaml was
    populated recently but the backtest covers 2020–2025, companies that delisted
    in 2021 are invisible — the strategy only sees winners.

    This function cannot directly detect survivorship bias (would require historical
    ticker lists), but it can flag suspicious patterns:
    - Very few losing tickers (most tickers profitable)
    - High win rate across the board (suggests easy conditions or bias)
    - Tickers with exactly 0 trades despite being in the universe

    Args:
        trades_log (list[dict]): List of completed trades from run_backtest().
                                 Required keys: "ticker", "net_pnl".
        tickers (list[str]): Full list of tickers that were analyzed (strategy.tickers).

    Returns:
        dict[str, Any]: Diagnostic dictionary with keys:
                        - "total_tickers_universe" (int): Number of tickers in strategy.tickers
                        - "tickers_traded" (int): Number of tickers with at least 1 trade
                        - "tickers_never_traded" (int): Number of tickers with 0 trades
                        - "never_traded_list" (list[str]): Ticker symbols with 0 trades
                        - "tickers_only_losses" (int): Tickers with trades but all negative P&L
                        - "tickers_only_wins" (int): Tickers with trades but all positive P&L
                        - "suspicious_flag" (bool): True if win-only rate exceeds 80%
                        Returns empty dict if trades_log is empty.

    Example:
        --> from backend.diagnostics_handler import analyze_survivorship_bias
        --> results = strategy.run_backtest()
        --> bias_check = analyze_survivorship_bias(
        ...     results["trades_log"],
        ...     strategy.tickers
        ... )
        --> print(f"Traded: {bias_check['tickers_traded']} / {bias_check['total_tickers_universe']}")
        --> if bias_check["suspicious_flag"]:
        ...     print("WARNING: 80%+ tickers are win-only. Possible survivorship bias!")
        --> print(f"Never traded: {len(bias_check['never_traded_list'])} tickers")
    """
    if not trades_log:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- Empty trades_log provided. "
            f"Returning empty dictionary."
        )
        return dict()

    trades_df = pd.DataFrame(trades_log)

    # Identify which tickers were actually traded
    traded_tickers = set(trades_df["ticker"].unique())
    all_tickers = set(tickers)
    never_traded = all_tickers - traded_tickers

    # Classify tickers by P&L profile
    per_ticker_pnl = trades_df.groupby("ticker")["net_pnl"].apply(list).to_dict()

    tickers_only_wins = [
        ticker for ticker, pnls in per_ticker_pnl.items()
        if all(pnl > 0 for pnl in pnls)
    ]

    tickers_only_losses = [
        ticker for ticker, pnls in per_ticker_pnl.items()
        if all(pnl < 0 for pnl in pnls)
    ]

    # Suspicious if >80% of traded tickers have only winning trades
    win_only_rate = len(tickers_only_wins) / len(traded_tickers) if traded_tickers else 0.0
    suspicious_flag = win_only_rate > 0.80

    result = {
        "total_tickers_universe": len(all_tickers),
        "tickers_traded": len(traded_tickers),
        "tickers_never_traded": len(never_traded),
        "never_traded_list": sorted(never_traded),
        "tickers_only_losses": len(tickers_only_losses),
        "tickers_only_wins": len(tickers_only_wins),
        "win_only_rate": win_only_rate,
        "suspicious_flag": suspicious_flag
    }

    logging.info(
        f" ✅ {basename(__file__)} --- Survivorship bias check: "
        f"{result['tickers_traded']} / {result['total_tickers_universe']} tickers traded. "
        f"Win-only rate: {win_only_rate:.1%}. "
        f"Suspicious: {suspicious_flag}"
    )

    return result


def analyze_trade_distribution(trades_log: list[dict]) -> dict[str, Any]:
    """
    Analyzes statistical distribution of trade returns to detect anomalies.

    Examines the shape of the return distribution to identify red flags:
    - Excessive skewness (all wins or all losses)
    - Fat tails (large outliers dominating total return)
    - Concentration of returns in a few trades

    A healthy strategy has:
    - Balanced skewness (not all wins, not all losses)
    - Top 10 trades contribute <50% of total P&L
    - Returns roughly normally distributed (allowing for slight positive skew)

    Args:
        trades_log (list[dict]): List of completed trades from run_backtest().
                                 Required keys: "net_pnl", "return_pct".

    Returns:
        dict[str, Any]: Diagnostic dictionary with keys:
                        - "total_trades" (int): Number of trades
                        - "win_rate" (float): Fraction of winning trades
                        - "top10_contribution_pct" (float): % of total P&L from top 10 trades
                        - "top10_trades" (list[dict]): Details of top 10 trades by net_pnl
                        - "return_skewness" (float): Skewness of return_pct distribution
                        - "return_kurtosis" (float): Kurtosis of return_pct distribution
                        - "concentration_flag" (bool): True if top 10 trades >50% of P&L
                        Returns empty dict if trades_log is empty or has <10 trades.

    Example:
        --> from backend.diagnostics_handler import analyze_trade_distribution
        --> results = strategy.run_backtest()
        --> dist = analyze_trade_distribution(results["trades_log"])
        --> print(f"Top 10 trades: {dist['top10_contribution_pct']:.1f}% of total P&L")
        --> if dist["concentration_flag"]:
        ...     print("WARNING: Returns highly concentrated in few trades!")
        --> print(f"Skewness: {dist['return_skewness']:.2f} (0=symmetric, >0=right tail)")
    """
    if not trades_log:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- Empty trades_log provided. "
            f"Returning empty dictionary."
        )
        return dict()

    if len(trades_log) < 10:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- Fewer than 10 trades ({len(trades_log)}). "
            f"Distribution analysis unreliable. Returning empty dictionary."
        )
        return dict()

    trades_df = pd.DataFrame(trades_log)

    # Basic statistics
    total_trades = len(trades_df)
    wins = len(trades_df[trades_df["net_pnl"] > 0])
    win_rate = wins / total_trades

    # Top 10 trades by net P&L
    sorted_by_pnl = trades_df.sort_values("net_pnl", ascending=False)
    top10 = sorted_by_pnl.head(10)
    top10_pnl = top10["net_pnl"].sum()
    total_pnl = trades_df["net_pnl"].sum()

    top10_contribution_pct = (top10_pnl / total_pnl * 100) if total_pnl != 0 else 0.0
    concentration_flag = top10_contribution_pct > 50.0

    top10_trades = top10[[
        "ticker", "entry_date", "exit_date", "net_pnl", "return_pct"
    ]].to_dict("records")

    # Distribution shape metrics
    return_skewness = trades_df["return_pct"].skew()
    return_kurtosis = trades_df["return_pct"].kurtosis()

    result = {
        "total_trades": total_trades,
        "win_rate": win_rate,
        "top10_contribution_pct": top10_contribution_pct,
        "top10_trades": top10_trades,
        "return_skewness": return_skewness,
        "return_kurtosis": return_kurtosis,
        "concentration_flag": concentration_flag
    }

    logging.info(
        f" ✅ {basename(__file__)} --- Trade distribution analyzed: "
        f"{total_trades} trades, win rate {win_rate:.1%}, "
        f"top 10 trades contribute {top10_contribution_pct:.1f}% of P&L. "
        f"Concentration flag: {concentration_flag}"
    )

    return result


def print_diagnostic_report(
        trades_log: list[dict],
        tickers: list[str],
        results: dict[str, Any],
        top_n: int = 20
) -> None:
    """
    Generates a comprehensive diagnostic report for strategy validation.

    Combines all diagnostic functions and prints a formatted report to console.
    This is the main entry point for quick strategy health checks.

    Args:
        trades_log (list[dict]): List of completed trades from run_backtest().
        tickers (list[str]): Full ticker universe (strategy.tickers).
        results (dict[str, Any]): Metrics dictionary returned by run_backtest().
                                  Required keys: "final_equity", "total_return",
                                  "cagr", "max_drawdown", "volatility",
                                  "sharpe_ratio", "win_rate", "profit_factor",
                                  "total_trades", "avg_holding_period".
        top_n (int): Number of top contributing tickers to display. Default 20.

    Returns:
            None: Prints formatted report directly to console using print().
                  This function intentionally uses print() instead of logging
                  — it is designed as a human-readable CLI diagnostic output.


    Example:
        --> strategy.load_data()
        --> strategy.generate_signals()
        --> results, trades_log = strategy.run_backtest()
        --> print_diagnostic_report(trades_log, strategy.tickers, results)

        ================================================================================
        STRATEGY DIAGNOSTICS REPORT
        ================================================================================

        [1] PER-TICKER PROFIT DISTRIBUTION
        ...
    """
    if not trades_log:
        logging.error(
            f" ❌ {basename(__file__)} --- Empty trades_log. Cannot generate report."
        )
        return

    print()
    print("=" * 80)
    print("STRATEGY DIAGNOSTICS REPORT")
    print("=" * 80)

    # Section 1: Per-ticker profit distribution
    print()
    print(f"[1] PER-TICKER PROFIT DISTRIBUTION (Top {top_n})")
    print("-" * 80)
    per_ticker = analyze_trades_per_ticker(trades_log, top_n)

    if not per_ticker.empty:
        print(per_ticker.to_string(index=False))
        print()
        top5_cumulative = per_ticker.head(5)["cumulative_pnl_pct"].iloc[-1]
        top10_cumulative = per_ticker.head(10)["cumulative_pnl_pct"].iloc[-1] if len(
            per_ticker) >= 10 else top5_cumulative
        print(f"  → Top 5 tickers contribute:  {top5_cumulative:.1f}% of total P&L")
        print(f"  → Top 10 tickers contribute: {top10_cumulative:.1f}% of total P&L")

        if top10_cumulative > 80.0:
            print("  ⚠️  WARNING: High concentration — 80%+ profit from top 10 tickers!")

    # Section 2: Survivorship bias check
    print()
    print("[2] SURVIVORSHIP BIAS CHECK")
    print("-" * 80)
    bias_check = analyze_survivorship_bias(trades_log, tickers)

    if bias_check:
        print(f"  Total tickers in universe:   {bias_check['total_tickers_universe']}")
        print(f"  Tickers traded:              {bias_check['tickers_traded']}")
        print(f"  Tickers never traded:        {bias_check['tickers_never_traded']}")
        print(f"  Tickers with only wins:      {bias_check['tickers_only_wins']}")
        print(f"  Tickers with only losses:    {bias_check['tickers_only_losses']}")
        print(f"  Win-only rate:               {bias_check['win_only_rate']:.1%}")

        if bias_check["suspicious_flag"]:
            print("  ⚠️  WARNING: 80%+ of tickers have only winning trades!")
            print("      This may indicate survivorship bias or unrealistic conditions.")

        if bias_check["tickers_never_traded"] > 0:
            print(f"\n  First 10 never-traded tickers: {bias_check['never_traded_list'][:10]}")

    # Section 3: Trade distribution
    print()
    print("[3] TRADE DISTRIBUTION ANALYSIS")
    print("-" * 80)
    dist = analyze_trade_distribution(trades_log)

    if dist:
        print(f"  Total trades:                {dist['total_trades']}")
        print(f"  Win rate:                    {dist['win_rate']:.1%}")
        print(f"  Top 10 trades contribution:  {dist['top10_contribution_pct']:.1f}% of total P&L")
        print(f"  Return skewness:             {dist['return_skewness']:.2f} (0=symmetric, >0=right-skewed)")
        print(f"  Return kurtosis:             {dist['return_kurtosis']:.2f} (0=normal, >0=fat tails)")

        if dist["concentration_flag"]:
            print("  ⚠️  WARNING: Top 10 trades contribute >50% of total P&L!")
            print("      Strategy may be relying on a few lucky trades.")

        print()
        print("  Top 10 trades by net P&L:")
        for i, trade in enumerate(dist["top10_trades"], 1):
            print(
                f"    {i:2}. {trade['ticker']:6} | {trade['entry_date']} → {trade['exit_date']} | "
                f"P&L: {trade['net_pnl']:8.2f} PLN | Return: {trade['return_pct']:6.2f}%"
            )

    # Section 4: Backtest results summary
    print()
    print("[4] BACKTEST RESULTS SUMMARY")
    print("-" * 80)
    print(f"  Final Equity:        {results['final_equity']:>12.2f} PLN")
    print(f"  Total Return:        {results['total_return']:>12.2%}")
    print(f"  CAGR:                {results['cagr']:>12.2%}")
    print(f"  Max Drawdown:        {results['max_drawdown']:>12.2%}")
    print(f"  Volatility (annual): {results['volatility']:>12.2%}")
    print(f"  Sharpe Ratio:        {results['sharpe_ratio']:>12.2f}")
    print(f"  Win Rate:            {results['win_rate']:>12.2%}")
    print(f"  Profit Factor:       {results['profit_factor']:>12.2f}")
    print(f"  Total Trades:        {results['total_trades']:>12.0f}")
    print(f"  Avg Holding Period:  {results['avg_holding_period']:>12.1f} days")

    print()
    print("=" * 80)


if __name__ == "__main__":
    pass