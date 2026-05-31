import logging
import pandas as pd

from os.path import basename

from backend.download_handler import download_yfinance_gpw
from backend.indicator_handler import calculate_sma


########################################################################################################################
########################################                METRICS                 ########################################
########################################################################################################################


### RETURN METRICS ###

def calculate_cagr(equity_df: pd.DataFrame, initial_capital: float) -> float:
    """
    Calculates Compound Annual Growth Rate (CAGR).

    Formula: (final_equity / initial_capital) ^ (1 / years) - 1

    Args:
        equity_df (pd.DataFrame): Equity curve DataFrame with a "date" column
                                  (datetime) and an "equity" column (float).
        initial_capital (float): Starting portfolio value in PLN.

    Returns:
        float: CAGR as a decimal (0.08 = 8% per year). Returns 0.0 if the
               time span is zero or negative.

    Example:
        --> equity_df = pd.DataFrame({
        ...     "date": pd.date_range("2020-01-01", periods=365),
        ...     "equity": [10000] * 182 + [10800] * 183
        ... })
        --> calculate_cagr(equity_df, 10000.0)
        0.08
    """
    years = (equity_df["date"].iloc[-1] - equity_df["date"].iloc[0]).days / 365.25
    if years <= 0:
        return 0.0
    final_equity = equity_df["equity"].iloc[-1]
    return (final_equity / initial_capital) ** (1 / years) - 1


def calculate_monthly_returns(equity_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates monthly return percentages grouped into a year × month pivot table.

    The result is suitable for rendering a heatmap (rows = years, columns = months).
    Monthly return is computed from the last equity value of each calendar month.

    Formula: (equity_end_of_month / equity_end_of_previous_month) - 1

    Args:
        equity_df (pd.DataFrame): Equity curve with "date" (datetime) and
                                  "equity" (float) columns.

    Returns:
        pd.DataFrame: Pivot table indexed by year (int), with month numbers
                      (1–12) as columns and monthly return decimals as values.
                      NaN for months with no trading data.

    Example:
        --> result = calculate_monthly_returns(equity_df)
        --> result.loc[2022, 3]   # March 2022 return
        0.034
    """
    equity_df = equity_df.copy()
    equity_df["year"] = equity_df["date"].dt.year
    equity_df["month"] = equity_df["date"].dt.month
    monthly_equity = equity_df.groupby(["year", "month"])["equity"].last()
    monthly_returns = monthly_equity.pct_change()
    return monthly_returns.unstack(level="month")


def calculate_correlation_wig20(
        equity_df: pd.DataFrame,
        start_date: str,
        initial_capital: float
) -> float:
    """
    Calculates Pearson correlation between strategy daily returns and a WIG20
    ETF buy-and-hold benchmark over the same period.

    The benchmark is constructed by purchasing WIG20 ETF (ETFBW20TR via yfinance,
    symbol ETFBW20TR.WA) at the start_date for the full initial_capital, then
    tracking its daily value. Correlation < 0.6 indicates the strategy generates
    meaningful alpha over a passive WIG20 index exposure.

    Formula: Pearson r(strategy_daily_returns, wig20_etf_daily_returns)

    Args:
        equity_df (pd.DataFrame): Strategy equity curve with "date" (datetime)
                                  and "daily_return" (float) columns.
        start_date (str): Backtest start date in "YYYY-MM-DD" format. Used to
                          anchor the ETF buy-and-hold purchase date.
        initial_capital (float): Capital used to purchase the ETF benchmark
                                 at start_date in PLN.

    Returns:
        float: Pearson correlation coefficient in [−1, 1].
               Returns 0.0 if ETF data cannot be downloaded, if the date
               ranges do not overlap, or if either return series is constant.

    Example:
        --> equity_df = pd.DataFrame({
        ...     "date": pd.date_range("2022-01-01", periods=252, freq="B"),
        ...     "daily_return": [0.001] * 252
        ... })
        --> calculate_correlation_wig20(equity_df, "2022-01-01", 10000.0)
        0.43
    """
    etf_dataframes = download_yfinance_gpw(tickers=["ETFBW20TR"], start=start_date)
    etf_dataframe = etf_dataframes.get("ETFBW20TR")

    if etf_dataframe is None or etf_dataframe.empty:
        logging.warning(
            f" ⚠️ {basename(__file__) } --- Could not download ETFBW20TR data for WIG20 correlation. "
            f"Returning 0.0."
        )
        return 0.0

    etf_dataframe["date"] = pd.to_datetime(etf_dataframe["date"])
    etf_dataframe = etf_dataframe.sort_values("date").reset_index(drop=True)
    etf_dataframe["etf_daily_return"] = etf_dataframe["close"].pct_change()
    etf_dataframe = etf_dataframe.dropna(subset=["etf_daily_return"])

    merged_dataframe  = pd.merge(
        equity_df[["date", "daily_return"]],
        etf_dataframe[["date", "etf_daily_return"]],
        on="date",
        how="inner"
    )

    if merged_dataframe .empty:
        logging.warning(
            f" ⚠️ {basename(__file__) } --- No overlapping dates between strategy and ETFBW20TR. "
            f"Returning 0.0."
        )
        return 0.0

    if merged_dataframe ["daily_return"].std() == 0 or merged_dataframe ["etf_daily_return"].std() == 0:
        logging.warning(
            f" ⚠️ {basename(__file__) } --- Constant return series detected — correlation undefined. "
            f"Returning 0.0."
        )
        return 0.0

    correlation = merged_dataframe ["daily_return"].corr(merged_dataframe ["etf_daily_return"])
    return float(correlation)


### RISK METRICS ###

def calculate_max_drawdown(equity_series: pd.Series) -> float:
    """
    Calculates maximum peak-to-trough drawdown from an equity series.

    Formula: max((running_peak - equity) / running_peak) across all time steps.

    Args:
        equity_series (pd.Series): Chronologically ordered series of portfolio
                                   values in PLN.

    Returns:
        float: Maximum drawdown as a positive decimal (0.15 = -15% drawdown).

    Example:
        --> equity = pd.Series([10000, 10500, 9500, 11000, 9000, 12000])
        --> calculate_max_drawdown(equity)
        0.1818...
    """
    running_max = equity_series.expanding().max()
    drawdown = (equity_series - running_max) / running_max
    return abs(drawdown.min())


def calculate_max_drawdown_duration(equity_df: pd.DataFrame) -> int:
    """
    Calculates the longest drawdown recovery period in calendar days.

    A drawdown period starts when equity falls below its previous peak and
    ends when equity recovers to that peak level. Duration is the number of
    calendar days between the peak and the subsequent recovery (or end of data).

    Formula: max(recovery_date - peak_date) across all drawdown episodes,
             measured in calendar days.

    Args:
        equity_df (pd.DataFrame): Equity curve with "date" (datetime) and
                                  "equity" (float) columns.

    Returns:
        int: Longest drawdown duration in calendar days. Returns 0 if no
             drawdown occurred (equity never fell below a previous peak).

    Example:
        --> equity_df = pd.DataFrame({
        ...     "date": pd.date_range("2020-01-01", periods=6),
        ...     "equity": [10000, 10500, 9500, 9800, 10200, 10600]
        ... })
        --> calculate_max_drawdown_duration(equity_df)
        4
    """
    equity_df = equity_df.copy().reset_index(drop=True)
    running_max = equity_df["equity"].expanding().max()
    is_in_drawdown = equity_df["equity"] < running_max

    max_duration = 0
    drawdown_start_date = None

    for index, in_drawdown in is_in_drawdown.items():
        if in_drawdown and drawdown_start_date is None:
            # Find the date of the most recent peak before this point
            peak_index = equity_df["equity"].iloc[:index].idxmax()
            drawdown_start_date = equity_df.loc[peak_index, "date"]
        elif not in_drawdown and drawdown_start_date is not None:
            # Recovery reached — measure the duration
            recovery_date = equity_df.loc[index, "date"]
            duration = (recovery_date - drawdown_start_date).days
            max_duration = max(max_duration, duration)
            drawdown_start_date = None

    # If still in drawdown at end of data, measure to the last date
    if drawdown_start_date is not None:
        last_date = equity_df["date"].iloc[-1]
        duration = (last_date - drawdown_start_date).days
        max_duration = max(max_duration, duration)

    return max_duration


def calculate_calmar_ratio(cagr: float, max_drawdown: float) -> float:
    """
    Calculates the Calmar ratio: return per unit of maximum drawdown risk.

    A Calmar ratio above 0.5 is the minimum acceptance threshold for the
    strategy. Values above 1.0 indicate strong risk-adjusted returns.

    Formula: CAGR / |Max Drawdown|

    Args:
        cagr (float): Compound Annual Growth Rate as a decimal (e.g. 0.08).
        max_drawdown (float): Maximum drawdown as a positive decimal (e.g. 0.15).

    Returns:
        float: Calmar ratio. Returns 0.0 if max_drawdown is zero (no drawdown
               recorded — avoids division by zero).

    Example:
        --> calculate_calmar_ratio(0.12, 0.20)
        0.6
    """
    if max_drawdown == 0:
        return 0.0
    return cagr / max_drawdown


def calculate_volatility(daily_returns: pd.Series) -> float:
    """
    Calculates annualized volatility from daily returns.

    Formula: std(daily_returns) × sqrt(252)

    Uses 252 trading days per year as the standard annualisation factor
    for equity markets.

    Args:
        daily_returns (pd.Series): Series of daily percentage returns
                                   (e.g. 0.01 for +1%).

    Returns:
        float: Annualized volatility as a decimal (0.20 = 20% per year).

    Example:
        --> returns = pd.Series([0.01, -0.005, 0.008, -0.012, 0.003])
        --> calculate_volatility(returns)
        0.1234...
    """
    return daily_returns.std() * (252 ** 0.5)


def calculate_underwater(equity_df: pd.DataFrame) -> pd.Series:
    """
    Calculates the underwater curve: percentage below all-time-high at each date.

    The underwater curve shows how deep and for how long the portfolio trades
    below its previous peak. It is the primary input for the Underwater Plot
    (Step 11, chart #6) and communicates the psychological burden of the strategy
    to the investor — long shallow drawdowns are often harder to endure than
    short deep ones.

    Formula: (equity - running_max) / running_max  (always ≤ 0)

    Args:
        equity_df (pd.DataFrame): Equity curve with "date" (datetime) and
                                  "equity" (float) columns.

    Returns:
        pd.Series: Series indexed by date with underwater values in (−1, 0].
                   0.0 means equity is at its all-time high; −0.15 means 15%
                   below the previous peak. Every date has a defined value
                   (0.0 at the first row — no NaN is produced).

    Example:
        --> equity_df = pd.DataFrame({
        ...     "date": pd.date_range("2024-01-01", periods=5),
        ...     "equity": [10000, 10500, 9800, 10200, 11000]
        ... })
        --> result = calculate_underwater(equity_df)
        --> result.iloc[2]   # 9800 vs peak 10500
        -0.0667...
    """
    running_max = equity_df["equity"].expanding().max()
    underwater = (equity_df["equity"] - running_max) / running_max
    underwater.index = equity_df["date"]
    return underwater


### TRADE QUALITY METRICS ###

def calculate_win_rate(trades_df: pd.DataFrame) -> float:
    """
    Calculates the fraction of trades that closed with a positive net P&L.

    Formula: count(net_pnl > 0) / count(all trades)

    Args:
        trades_df (pd.DataFrame): Completed trades with a "net_pnl" column.
                                  May be empty if no trades were executed.

    Returns:
        float: Win rate as a decimal (0.60 = 60% of trades were profitable).
               Returns 0.0 when trades_df is empty.

    Example:
        --> trades = pd.DataFrame({"net_pnl": [50, -20, 30, -10, 80]})
        --> calculate_win_rate(trades)
        0.6
    """
    if trades_df.empty:
        return 0.0
    return len(trades_df[trades_df["net_pnl"] > 0]) / len(trades_df)


def calculate_profit_factor(trades_df: pd.DataFrame) -> float:
    """
    Calculates profit factor: gross profit divided by absolute gross loss.

    Formula: sum(net_pnl | net_pnl > 0) / |sum(net_pnl | net_pnl < 0)|

    A profit factor above 1.5 is the minimum acceptance threshold after
    transaction costs for the TTVM strategy.

    Args:
        trades_df (pd.DataFrame): Completed trades with a "net_pnl" column.
                                  May be empty if no trades were executed.

    Returns:
        float: Profit factor. Returns 0.0 when trades_df is empty or when
               there are no losing trades (avoids division by zero).

    Example:
        --> trades = pd.DataFrame({"net_pnl": [100, -40, 60, -20, 150]})
        --> calculate_profit_factor(trades)
        2.058...
    """
    if trades_df.empty:
        return 0.0
    gross_profit = trades_df[trades_df["net_pnl"] > 0]["net_pnl"].sum()
    gross_loss = trades_df[trades_df["net_pnl"] < 0]["net_pnl"].sum()
    if gross_loss == 0:
        return 0.0
    return gross_profit / abs(gross_loss)


def calculate_avg_win_loss(trades_df: pd.DataFrame) -> float:
    """
    Calculates the ratio of average winning trade to average losing trade.

    A value above 1.0 means wins are larger than losses on average.
    Combined with Win Rate, this determines whether a strategy has positive
    expectancy — even a 40% win rate is viable with avg_win_loss > 1.5.

    Formula: mean(net_pnl | net_pnl > 0) / |mean(net_pnl | net_pnl < 0)|

    Args:
        trades_df (pd.DataFrame): Completed trades with a "net_pnl" column.
                                  May be empty if no trades were executed.

    Returns:
        float: Average win divided by average loss (both as positive values).
               Returns 0.0 when trades_df is empty or there are no losing trades.

    Example:
        --> trades = pd.DataFrame({"net_pnl": [80, -30, 60, -20, 100, -40]})
        --> calculate_avg_win_loss(trades)
        2.666...
    """
    if trades_df.empty:
        return 0.0
    winning_trades = trades_df[trades_df["net_pnl"] > 0]["net_pnl"]
    losing_trades = trades_df[trades_df["net_pnl"] < 0]["net_pnl"]
    if losing_trades.empty or winning_trades.empty:
        return 0.0
    return winning_trades.mean() / abs(losing_trades.mean())


def calculate_expectancy(trades_df: pd.DataFrame) -> float:
    """
    Calculates the mathematical expectancy (expected value) per trade in PLN.

    Expectancy answers: "On average, how much do I make or lose per trade?"
    Positive expectancy is a necessary condition for a viable strategy.

    Formula: (Win Rate × Avg Win) - (Loss Rate × |Avg Loss|)

    Args:
        trades_df (pd.DataFrame): Completed trades with a "net_pnl" column.
                                  May be empty if no trades were executed.

    Returns:
        float: Expected net P&L per trade in PLN. Returns 0.0 when trades_df
               is empty or there are no winning or losing trades.

    Example:
        --> trades = pd.DataFrame({"net_pnl": [80, -30, 60, -20, 100, -40]})
        --> calculate_expectancy(trades)
        25.0
    """
    if trades_df.empty:
        return 0.0
    winning_trades = trades_df[trades_df["net_pnl"] > 0]["net_pnl"]
    losing_trades = trades_df[trades_df["net_pnl"] < 0]["net_pnl"]
    if winning_trades.empty or losing_trades.empty:
        return 0.0
    win_rate = len(winning_trades) / len(trades_df)
    loss_rate = 1.0 - win_rate
    return (win_rate * winning_trades.mean()) - (loss_rate * abs(losing_trades.mean()))


def calculate_max_consecutive_losses(trades_df: pd.DataFrame) -> int:
    """
    Calculates the longest streak of consecutive losing trades.

    A long streak of losses (above 8 in a row for TTVM) is a red flag
    indicating either a regime change or systematic signal degradation.
    This metric measures the worst-case psychological pressure on the trader.
    For loop is used here due to lack of functionality in streak counting.

    Formula: max run length of (net_pnl < 0) in chronological trade order.

    Args:
        trades_df (pd.DataFrame): Completed trades with "net_pnl" and
                                  "exit_date" columns. Sorted chronologically
                                  by exit_date inside the method.
                                  May be empty if no trades were executed.

    Returns:
        int: Length of the longest consecutive losing streak.
             Returns 0 when trades_df is empty or all trades were profitable.

    Example:
        --> trades = pd.DataFrame({
        ...     "net_pnl": [50, -10, -20, -30, 40, -5],
        ...     "exit_date": pd.date_range("2024-01-01", periods=6)
        ... })
        --> calculate_max_consecutive_losses(trades)
        3
    """
    if trades_df.empty:
        return 0
    sorted_trades = trades_df.sort_values("exit_date")
    max_streak = 0
    current_streak = 0
    for net_pnl in sorted_trades["net_pnl"]:
        if net_pnl < 0:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0
    return max_streak


### RISK-ADJUSTED METRICS ###

def calculate_sharpe_ratio(
        daily_returns: pd.Series,
        risk_free_rate: float = 0.0525
) -> float:
    """
    Calculates annualized Sharpe ratio.

    Formula: mean(daily_returns - rf_daily) / std(daily_returns - rf_daily) × sqrt(252)

    The default risk-free rate of 5.25% reflects Polish 10-year government
    bond yields as of 2024, consistent with the GPW trading environment.

    Args:
        daily_returns (pd.Series): Series of daily percentage returns.
        risk_free_rate (float): Annual risk-free rate as a decimal.
                                Default 0.0525 (5.25% Polish bonds 2024).

    Returns:
        float: Annualized Sharpe ratio. Returns 0.0 if standard deviation
               of excess returns is zero (flat equity curve).

    Example:
        --> returns = pd.Series([0.003, -0.001, 0.005, -0.002, 0.004])
        --> calculate_sharpe_ratio(returns, risk_free_rate=0.0525)
        1.35
    """
    daily_rf = risk_free_rate / 252
    excess_returns = daily_returns - daily_rf
    if excess_returns.std() == 0:
        return 0.0
    return (excess_returns.mean() / excess_returns.std()) * (252 ** 0.5)


def calculate_sortino_ratio(
        daily_returns: pd.Series,
        risk_free_rate: float = 0.0525
) -> float:
    """
    Calculates annualized Sortino ratio.

    Unlike Sharpe, Sortino penalises only downside deviation (negative returns),
    making it more appropriate for asymmetric return distributions typical of
    contrarian mean-reversion strategies.

    Formula: mean(daily_returns - rf_daily) / std(daily_returns[daily_returns < 0]) × sqrt(252)

    Args:
        daily_returns (pd.Series): Series of daily percentage returns.
        risk_free_rate (float): Annual risk-free rate as a decimal.
                                Default 0.0525 (5.25% Polish bonds 2024).

    Returns:
        float: Annualized Sortino ratio. Returns 0.0 if there are no negative
               daily returns or downside deviation is zero.

    Example:
        --> returns = pd.Series([0.003, -0.001, 0.005, -0.002, 0.004])
        --> calculate_sortino_ratio(returns, risk_free_rate=0.0525)
        2.10
    """
    daily_rf = risk_free_rate / 252
    excess_returns = daily_returns - daily_rf
    downside_returns = daily_returns[daily_returns < 0]
    if downside_returns.empty or downside_returns.std() == 0:
        return 0.0
    return (excess_returns.mean() / downside_returns.std()) * (252 ** 0.5)


def calculate_rolling_sharpe(
        equity_df: pd.DataFrame,
        window: int = 252,
        risk_free_rate: float = 0.0525
) -> pd.Series:
    """
    Calculates rolling annualized Sharpe ratio over a sliding window.

    A rolling Sharpe exposes regime changes that a single point-in-time
    Sharpe conceals — a strategy can look good on average while being
    consistently negative in recent periods.

    The rolling mean of excess returns is calculated via calculate_sma()
    from indicator_handler, which uses the same rolling window logic
    consistently applied across the project. The rolling standard deviation
    uses pd.Series.rolling().std() directly, as indicator_handler does not
    expose a rolling std function.

    Formula (per window):
        excess_returns = daily_returns - (risk_free_rate / 252)
        rolling_sharpe = SMA(excess_returns, window) / rolling_std(excess_returns, window) × sqrt(252)

    Args:
        equity_df (pd.DataFrame): Equity curve with "date" (datetime) and
                                  "daily_return" (float) columns.
        window (int): Rolling window in trading days. Default 252 (1 year).
        risk_free_rate (float): Annual risk-free rate as a decimal.
                                Default 0.0525 (5.25% Polish bonds 2024).

    Returns:
        pd.Series: Rolling Sharpe ratio indexed by date. First (window - 1)
                   values are NaN (insufficient data for the window).

    Example:
        --> result = calculate_rolling_sharpe(equity_df, window=252)
        --> result.dropna().iloc[-1]   # Most recent rolling Sharpe
        1.12
    """
    daily_rf = risk_free_rate / 252
    excess_returns = equity_df["daily_return"] - daily_rf
    rolling_mean = calculate_sma(excess_returns, window)
    rolling_std = excess_returns.rolling(window=window).std()
    rolling_sharpe = (rolling_mean / rolling_std) * (252 ** 0.5)
    rolling_sharpe.index = equity_df["date"]
    return rolling_sharpe


if __name__ == "__main__":
    pass