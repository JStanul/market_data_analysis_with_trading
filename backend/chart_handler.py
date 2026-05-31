import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from scipy.stats import norm
from typing import Optional

from backend.chart_utils import save_matplotlib, save_plotly
from backend.metrics_handler import calculate_rolling_sharpe, calculate_underwater


########################################################################################################################
########################################           1. EQUITY CURVE            ##########################################
########################################################################################################################


def plot_equity_curve(
        equity_df: pd.DataFrame,
        strategy_name: str = "Strategy",
        wig20_df: Optional[pd.DataFrame] = None,
        initial_capital: float = 10000.0,
        save_to_file: bool = False,
        caller_file: str = __file__
) -> Optional[go.Figure]:
    """
    Plots an interactive equity curve: strategy portfolio value vs WIG20 buy-and-hold benchmark.

    The WIG20 benchmark is normalized to initial_capital so both lines start at the
    same value, making relative performance visually obvious. If wig20_df is not provided,
    only the strategy line is drawn.

    Args:
        equity_df (pd.DataFrame): Strategy equity curve with "date" (datetime) and
                                  "equity" (float) columns. Must be sorted chronologically.
        strategy_name (str): Label for the strategy line and chart title. Default "Strategy".
        wig20_df (Optional[pd.DataFrame]): WIG20 ETF price history with "date" (datetime)
                                           and "close" (float) columns. Used to construct
                                           the buy-and-hold benchmark. Pass None to skip.
        initial_capital (float): Starting capital in PLN used to normalise the WIG20
                                 benchmark line. Default 10 000.0.
        save_to_file (bool): If True, saves the figure as HTML to [caller_dir]/results/
                             and returns None. If False, returns the figure. Default False.
        caller_file (str): Absolute path of the calling script. Pass __file__ from the
                           strategy module so the results folder lands in the right place.
                           Default is this module's own path (useful for direct testing).

    Returns:
        Optional[go.Figure]: The Plotly figure, or None when save_to_file is True.

    Example:
        --> figure = plot_equity_curve(equity_df, wig20_df, initial_capital=10000.0)
        --> figure.show()

        --> plot_equity_curve(equity_df, wig20_df, save_to_file=True, caller_file=__file__)
        INFO: chart_handler.py --- Saved chart to .../results/equity_curve.html
    """
    figure = go.Figure()

    figure.add_trace(go.Scatter(
        x=equity_df["date"],
        y=equity_df["equity"],
        mode="lines",
        name=strategy_name,
        line=dict(color="steelblue", width=2)
    ))

    if wig20_df is not None and not wig20_df.empty:
        wig20_df = wig20_df.copy().sort_values("date")
        wig20_normalized = (wig20_df["close"] / wig20_df["close"].iloc[0]) * initial_capital
        figure.add_trace(go.Scatter(
            x=wig20_df["date"],
            y=wig20_normalized,
            mode="lines",
            name="WIG20 Buy-and-Hold",
            line=dict(color="orange", width=2, dash="dash")
        ))

    figure.update_layout(
        title=f"{strategy_name} vs WIG20 Benchmark",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (PLN)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    if save_to_file:
        save_plotly(figure, caller_file, "equity_curve.html")
        return None

    return figure


########################################################################################################################
########################################           2. DRAWDOWN CHART          ##########################################
########################################################################################################################


def plot_drawdown_chart(
        equity_df: pd.DataFrame,
        top_n: int = 5,
        save_to_file: bool = False,
        caller_file: str = __file__
) -> Optional[go.Figure]:
    """
    Plots an interactive drawdown chart with the top N deepest drawdowns annotated.

    Drawdown at each point is computed from the running all-time high. The filled
    area visually emphasises the depth of each drawdown period. The top N episodes
    are identified by their trough value and annotated with depth in percent.

    Args:
        equity_df (pd.DataFrame): Equity curve with "date" (datetime) and
                                  "equity" (float) columns.
        top_n (int): Number of deepest drawdown troughs to annotate. Default 5.
        save_to_file (bool): If True, saves the figure as HTML to [caller_dir]/results/
                             and returns None. If False, returns the figure. Default False.
        caller_file (str): Absolute path of the calling script. Pass __file__ from the
                           strategy module so the results folder lands in the right place.

    Returns:
        Optional[go.Figure]: The Plotly figure, or None when save_to_file is True.

    Example:
        --> figure = plot_drawdown_chart(equity_df, top_n=5)
        --> figure.show()

        --> plot_drawdown_chart(equity_df, save_to_file=True, caller_file=__file__)
        INFO: chart_handler.py --- Saved chart to .../results/drawdown_chart.html
    """
    running_max = equity_df["equity"].expanding().max()
    drawdown_series = (equity_df["equity"] - running_max) / running_max * 100

    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=equity_df["date"],
        y=drawdown_series,
        mode="lines",
        fill="tozeroy",
        fillcolor="rgba(255, 0, 0, 0.25)",
        line=dict(color="red", width=1),
        name="Drawdown (%)"
    ))

    # Annotate top N deepest troughs
    sorted_indices = drawdown_series.nsmallest(top_n).index
    for rank, idx in enumerate(sorted_indices, start=1):
        figure.add_annotation(
            x=equity_df.loc[idx, "date"],
            y=drawdown_series.loc[idx],
            text=f"#{rank}: {drawdown_series.loc[idx]:.1f}%",
            showarrow=True,
            arrowhead=2,
            arrowcolor="darkred",
            font=dict(size=10, color="darkred"),
            ax=0,
            ay=-30
        )

    figure.update_layout(
        title=f"Drawdown Over Time (Top {top_n} Highlighted)",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        hovermode="x unified",
        yaxis=dict(ticksuffix="%")
    )

    if save_to_file:
        save_plotly(figure, caller_file, "drawdown_chart.html")
        return None

    return figure


########################################################################################################################
########################################      3. MONTHLY RETURNS HEATMAP      ##########################################
########################################################################################################################


def plot_monthly_returns_heatmap(
        monthly_returns: pd.DataFrame,
        save_to_file: bool = False,
        caller_file: str = __file__
) -> Optional[plt.Figure]:
    """
    Plots a monthly returns heatmap: rows = years, columns = months (Jan–Dec).

    Each cell shows the monthly return in percent. Green cells indicate profit,
    red cells indicate loss. Intensity scales with magnitude. Uses the RdYlGn
    colormap centered at 0 to ensure neutral colour at break-even.

    Args:
        monthly_returns (pd.DataFrame): Pivot table produced by
                                        metrics_handler.calculate_monthly_returns().
                                        Index = year (int), columns = month number (1–12),
                                        values = return as decimal (0.03 = 3%).
        save_to_file (bool): If True, saves the figure as PNG to [caller_dir]/results/
                             and returns None. If False, returns the figure. Default False.
        caller_file (str): Absolute path of the calling script. Pass __file__ from the
                           strategy module so the results folder lands in the right place.

    Returns:
        Optional[plt.Figure]: The Matplotlib figure, or None when save_to_file is True.

    Example:
        --> monthly_pivot = calculate_monthly_returns(equity_df)
        --> figure = plot_monthly_returns_heatmap(monthly_pivot)
        --> figure.show()

        --> plot_monthly_returns_heatmap(monthly_pivot, save_to_file=True, caller_file=__file__)
        INFO: chart_handler.py --- Saved chart to .../results/monthly_returns_heatmap.png
    """
    display_data = monthly_returns * 100  # convert to percent for display

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # Reindex columns to 1–12 to ensure all months are present
    display_data = display_data.reindex(columns=range(1, 13))

    n_rows = len(display_data)
    figure_height = max(4, n_rows * 0.55 + 2)
    figure, axis = plt.subplots(figsize=(14, figure_height))

    abs_max = display_data.abs().max().max()
    if abs_max == 0 or np.isnan(abs_max):
        abs_max = 1.0

    colormap = plt.get_cmap("RdYlGn")
    norm_scale = mcolors.TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)

    image = axis.imshow(
        display_data.values,
        cmap=colormap,
        norm=norm_scale,
        aspect="auto"
    )

    # Cell annotations
    for row_index, year in enumerate(display_data.index):
        for col_index in range(12):
            cell_value = display_data.iloc[row_index, col_index]
            if not np.isnan(cell_value):
                text_color = "black" if abs(cell_value) < abs_max * 0.6 else "white"
                axis.text(
                    col_index, row_index,
                    f"{cell_value:.1f}%",
                    ha="center", va="center",
                    fontsize=8, color=text_color
                )

    axis.set_xticks(range(12))
    axis.set_xticklabels(month_labels)
    axis.set_yticks(range(n_rows))
    axis.set_yticklabels(display_data.index.astype(str))
    axis.set_title("Monthly Returns Heatmap (% per month)", fontsize=13, pad=12)
    axis.set_xlabel("Month")
    axis.set_ylabel("Year")

    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Return (%)")

    plt.tight_layout()

    if save_to_file:
        save_matplotlib(figure, caller_file, "monthly_returns_heatmap.png")
        plt.close(figure)
        return None

    return figure


########################################################################################################################
########################################       4. RETURNS DISTRIBUTION        ##########################################
########################################################################################################################


def plot_returns_distribution(
        equity_df: pd.DataFrame,
        bins: int = 50,
        save_to_file: bool = False,
        caller_file: str = __file__
) -> Optional[plt.Figure]:
    """
    Plots a histogram of daily returns with a fitted normal distribution overlay.

    Displays actual daily return distribution against a normal curve fitted to
    the same mean and standard deviation. The 5th (VaR) and 95th percentiles
    are marked with vertical lines to highlight tail risk.

    Args:
        equity_df (pd.DataFrame): Equity curve with "daily_return" (float) column.
                                  Values should be decimals (0.01 = 1%).
        bins (int): Number of histogram bins. Default 50.
        save_to_file (bool): If True, saves the figure as PNG to [caller_dir]/results/
                             and returns None. If False, returns the figure. Default False.
        caller_file (str): Absolute path of the calling script. Pass __file__ from the
                           strategy module so the results folder lands in the right place.

    Returns:
        Optional[plt.Figure]: The Matplotlib figure, or None when save_to_file is True.

    Example:
        --> figure = plot_returns_distribution(equity_df)
        --> figure.show()

        --> plot_returns_distribution(equity_df, save_to_file=True, caller_file=__file__)
        INFO: chart_handler.py --- Saved chart to .../results/returns_distribution.png
    """
    daily_returns_pct = equity_df["daily_return"] * 100
    daily_returns_clean = daily_returns_pct.dropna()

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.hist(
        daily_returns_clean,
        bins=bins,
        density=True,
        alpha=0.65,
        color="steelblue",
        label="Actual Returns",
        edgecolor="white",
        linewidth=0.4
    )

    mu = daily_returns_clean.mean()
    sigma = daily_returns_clean.std()
    x_range = np.linspace(daily_returns_clean.min(), daily_returns_clean.max(), 300)
    axis.plot(
        x_range,
        norm.pdf(x_range, mu, sigma),
        color="crimson",
        linewidth=2,
        label=f"Normal Fit  μ={mu:.2f}%  σ={sigma:.2f}%"
    )

    percentile_5 = np.percentile(daily_returns_clean, 5)
    percentile_95 = np.percentile(daily_returns_clean, 95)
    axis.axvline(
        percentile_5,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"5th Percentile (VaR): {percentile_5:.2f}%"
    )
    axis.axvline(
        percentile_95,
        color="green",
        linestyle="--",
        linewidth=1.5,
        label=f"95th Percentile: {percentile_95:.2f}%"
    )

    axis.set_title("Daily Returns Distribution vs Normal Curve", fontsize=13)
    axis.set_xlabel("Daily Return (%)")
    axis.set_ylabel("Density")
    axis.legend(fontsize=9)
    plt.tight_layout()

    if save_to_file:
        save_matplotlib(figure, caller_file, "returns_distribution.png")
        plt.close(figure)
        return None

    return figure


########################################################################################################################
########################################     5. ROLLING SHARPE / SORTINO      ##########################################
########################################################################################################################


def plot_rolling_sharpe_sortino(
        equity_df: pd.DataFrame,
        window: int = 252,
        risk_free_rate: float = 0.0525,
        save_to_file: bool = False,
        caller_file: str = __file__
) -> Optional[go.Figure]:
    """
    Plots rolling Sharpe and Sortino ratios over a sliding window.

    A horizontal benchmark line at Sharpe = 1.0 is drawn for quick visual
    reference. Rolling values reveal regime changes that a single point-in-time
    ratio hides — a stable band of 0.8–1.2 is the target for TTVM.

    Args:
        equity_df (pd.DataFrame): Equity curve with "date" (datetime) and
                                  "daily_return" (float) columns.
        window (int): Rolling window in trading days. Default 252 (1 year).
        risk_free_rate (float): Annual risk-free rate as a decimal.
                                Default 0.0525 (5.25% Polish bonds 2024).
        save_to_file (bool): If True, saves the figure as HTML to [caller_dir]/results/
                             and returns None. If False, returns the figure. Default False.
        caller_file (str): Absolute path of the calling script. Pass __file__ from the
                           strategy module so the results folder lands in the right place.

    Returns:
        Optional[go.Figure]: The Plotly figure, or None when save_to_file is True.

    Example:
        --> figure = plot_rolling_sharpe_sortino(equity_df, window=252)
        --> figure.show()

        --> plot_rolling_sharpe_sortino(equity_df, save_to_file=True, caller_file=__file__)
        INFO: chart_handler.py --- Saved chart to .../results/rolling_sharpe_sortino.html
    """
    rolling_sharpe = calculate_rolling_sharpe(equity_df, window=window, risk_free_rate=risk_free_rate)

    # Rolling Sortino: mean excess return / rolling downside std × sqrt(252)
    daily_rf = risk_free_rate / 252
    excess_returns = equity_df["daily_return"] - daily_rf
    downside_returns = equity_df["daily_return"].copy()
    downside_returns[downside_returns >= 0] = 0
    rolling_downside_std = downside_returns.rolling(window=window).std()
    rolling_sortino = (excess_returns.rolling(window=window).mean() / rolling_downside_std) * (252 ** 0.5)
    rolling_sortino.index = equity_df["date"]

    figure = go.Figure()

    figure.add_trace(go.Scatter(
        x=equity_df["date"],
        y=rolling_sharpe,
        mode="lines",
        name=f"Rolling Sharpe ({window}d)",
        line=dict(color="steelblue", width=2)
    ))

    figure.add_trace(go.Scatter(
        x=equity_df["date"],
        y=rolling_sortino,
        mode="lines",
        name=f"Rolling Sortino ({window}d)",
        line=dict(color="seagreen", width=2)
    ))

    figure.add_hline(
        y=1.0,
        line_dash="dash",
        line_color="red",
        annotation_text="Target Sharpe = 1.0",
        annotation_position="bottom right"
    )

    figure.update_layout(
        title=f"Rolling Sharpe & Sortino Ratios ({window}-Day Window)",
        xaxis_title="Date",
        yaxis_title="Ratio",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    if save_to_file:
        save_plotly(figure, caller_file, "rolling_sharpe_sortino.html")
        return None

    return figure


########################################################################################################################
########################################          6. UNDERWATER PLOT          ##########################################
########################################################################################################################


def plot_underwater(
        equity_df: pd.DataFrame,
        save_to_file: bool = False,
        caller_file: str = __file__
) -> Optional[plt.Figure]:
    """
    Plots the underwater curve: percentage below all-time high at each date.

    The filled red area visually communicates the psychological burden of the
    strategy — long shallow drawdowns are often harder to endure than short
    deep ones. A dashed zero line marks the ATH level.

    Args:
        equity_df (pd.DataFrame): Equity curve with "date" (datetime) and
                                  "equity" (float) columns.
        save_to_file (bool): If True, saves the figure as PNG to [caller_dir]/results/
                             and returns None. If False, returns the figure. Default False.
        caller_file (str): Absolute path of the calling script. Pass __file__ from the
                           strategy module so the results folder lands in the right place.

    Returns:
        Optional[plt.Figure]: The Matplotlib figure, or None when save_to_file is True.

    Example:
        --> figure = plot_underwater(equity_df)
        --> figure.show()

        --> plot_underwater(equity_df, save_to_file=True, caller_file=__file__)
        INFO: chart_handler.py --- Saved chart to .../results/underwater_plot.png
    """
    underwater_series = calculate_underwater(equity_df) * 100  # convert to percent

    figure, axis = plt.subplots(figsize=(14, 5))

    axis.fill_between(
        equity_df["date"],
        underwater_series.values,
        0,
        color="red",
        alpha=0.3,
        label="Underwater (below ATH)"
    )
    axis.plot(
        equity_df["date"],
        underwater_series.values,
        color="darkred",
        linewidth=1
    )
    axis.axhline(0, color="black", linewidth=1, linestyle="--")

    max_dd_pct = underwater_series.min()
    y_bottom = min(max_dd_pct * 1.15, -1.0)  # add 15% padding below worst drawdown
    axis.set_ylim(bottom=y_bottom, top=1.0)

    axis.set_title("Underwater Plot (Time Below All-Time High)", fontsize=13)
    axis.set_xlabel("Date")
    axis.set_ylabel("% Below ATH")
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1f}%"))
    axis.legend()
    plt.tight_layout()

    if save_to_file:
        save_matplotlib(figure, caller_file, "underwater_plot.png")
        plt.close(figure)
        return None

    return figure


if __name__ == "__main__":
    pass