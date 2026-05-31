import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as subplots

from typing import Optional

from backend.chart_utils import save_plotly


########################################################################################################################
########################################            TTVM TICKER CHART           ########################################
########################################################################################################################


def plot_ttvm_chart(
        ticker: str,
        ttvm_dataframe: pd.DataFrame,
        save_to_file: bool = False,
        caller_file: str = __file__
) -> Optional[go.Figure]:
    """
    Creates a two-panel interactive chart for a single ticker showing price action
    and TTVM indicator with trading signals.

    Top panel — candlestick price chart:
      - Candlesticks (OHLC)
      - Signal zones (signal=1 / signal=-1) rendered as vertical background bands:
          green band → BUY zone  (approaching TTVM peak, potential reversal upward)
          red band   → SELL zone (approaching TTVM trough, potential reversal downward)
      - Signal peaks (signal=2 / signal=-2) rendered as triangle markers at exact extrema:
          signal= 2 → STRONG BUY  (confirmed TTVM peak,   execute trade)
          signal=-2 → STRONG SELL (confirmed TTVM trough, execute trade)

    Bottom panel — TTVM indicator:
      - ttvm        (raw score, dimmed line)
      - ttvm_smooth (DEMA-smoothed, primary line)
      - Horizontal zero line for reference

    Signal rendering rationale:
      Signals 1/-1 are zones (rolling window proximity to extremum) and can span
      multiple consecutive days — rendering them as individual markers creates
      unreadable clusters. Rendering them as background bands preserves the
      information while keeping the chart clean. Signals 2/-2 are mathematically
      exact single-day extrema from find_peaks() — a single marker per event
      is the correct representation.

    Args:
        ticker (str): GPW ticker symbol used as chart title (e.g. "KGHM", "PKO").
        ttvm_dataframe (pd.DataFrame): Per-ticker TTVM DataFrame from
                                       strategy.ttvm_dataframes[ticker]. Must contain
                                       columns: date, open, high, low, close,
                                       ttvm, ttvm_smooth, signal.
        save_to_file (bool): If True, saves chart as HTML to the results/ subdirectory
                             next to caller_file and returns None.
                             If False, returns the Figure for interactive display.
                             Default False.
        caller_file (str): Path of the calling script, used to resolve the results/
                           directory when save_to_file=True. Default __file__
                           (ttvm_chart.py location). Pass __file__ from the calling
                           script to save results next to it instead.

    Returns:
        Optional[go.Figure]: Plotly Figure object when save_to_file=False,
                             None when save_to_file=True.

    Example:
        --> strategy.load_data()
        --> strategy.generate_signals()
        --> fig = plot_ttvm_chart("KGHM", strategy.ttvm_dataframes["KGHM"])
        --> fig.show()

        --> # Save HTML next to the calling script
        --> plot_ttvm_chart(
        ...     "KGHM",
        ...     strategy.ttvm_dataframes["KGHM"],
        ...     save_to_file=True,
        ...     caller_file=__file__
        ... )
    """
    # ------------------------------------------------------------------ #
    # Color palette — dark TradingView-style theme
    # ------------------------------------------------------------------ #
    COLOR_CANDLE_UP   = "#26a69a"            # teal green — bullish candles
    COLOR_CANDLE_DOWN = "#ef5350"            # soft red   — bearish candles
    COLOR_TTVM_RAW    = "#546e7a"            # blue-grey  — raw TTVM (dimmed)
    COLOR_TTVM_SMOOTH = "#b0bec5"            # light grey — smoothed TTVM (primary)
    COLOR_ZERO_LINE   = "#455a64"            # dark grey  — zero reference
    COLOR_BUY_ZONE    = "rgba(38, 166, 154, 0.12)"   # teal, very transparent
    COLOR_SELL_ZONE   = "rgba(239, 83, 80, 0.12)"    # red,  very transparent
    COLOR_STRONG_BUY  = "#26a69a"            # teal — matches bullish candle color
    COLOR_STRONG_SELL = "#ef5350"            # red  — matches bearish candle color
    COLOR_BACKGROUND  = "#131722"            # near-black panel background
    COLOR_PANEL       = "#1e222d"            # dark navy chart area
    COLOR_GRID        = "#2a2e39"            # subtle grid lines

    # ------------------------------------------------------------------ #
    # Build zone spans for signal=1 (BUY zone) and signal=-1 (SELL zone).
    # Consecutive days with the same zone signal are merged into one span
    # to avoid creating hundreds of 1-day rectangles.
    # ------------------------------------------------------------------ #
    def build_zone_spans(
            dataframe: pd.DataFrame,
            signal_value: int
    ) -> list[tuple[str, str]]:
        """
        Groups consecutive rows where signal == signal_value into (start, end) date pairs.

        A gap of more than 3 calendar days breaks the current span and starts a new one.
        The 3-day tolerance absorbs weekends so Friday and Monday signals merge cleanly.

        Args:
            dataframe (pd.DataFrame): TTVM DataFrame with "date" and "signal" columns.
            signal_value (int): Signal value to group — 1 for BUY zone, -1 for SELL zone.

        Returns:
            list[tuple[str, str]]: List of (start_date_str, end_date_str) pairs.
        """
        zone_rows = dataframe[dataframe["signal"] == signal_value].copy()
        if zone_rows.empty:
            return []

        spans: list[tuple[str, str]] = []
        dates = pd.to_datetime(zone_rows["date"]).sort_values().reset_index(drop=True)
        span_start = dates.iloc[0]
        span_end = dates.iloc[0]

        for current_date in dates.iloc[1:]:
            if (current_date - span_end).days > 3:
                spans.append((str(span_start.date()), str(span_end.date())))
                span_start = current_date
            span_end = current_date

        spans.append((str(span_start.date()), str(span_end.date())))
        return spans

    buy_zone_spans  = build_zone_spans(ttvm_dataframe, signal_value=1)
    sell_zone_spans = build_zone_spans(ttvm_dataframe, signal_value=-1)

    # ------------------------------------------------------------------ #
    # Build vrect shape dicts.
    # Zones span both panels via yref="paper" (y0=0, y1=1).
    # ------------------------------------------------------------------ #
    shapes: list[dict] = []

    for span_start, span_end in buy_zone_spans:
        shapes.append(dict(
            type="rect",
            xref="x", x0=span_start, x1=span_end,
            yref="paper", y0=0, y1=1,
            fillcolor=COLOR_BUY_ZONE,
            line_width=0,
            layer="below"
        ))

    for span_start, span_end in sell_zone_spans:
        shapes.append(dict(
            type="rect",
            xref="x", x0=span_start, x1=span_end,
            yref="paper", y0=0, y1=1,
            fillcolor=COLOR_SELL_ZONE,
            line_width=0,
            layer="below"
        ))

    # Horizontal zero line in the TTVM panel
    shapes.append(dict(
        type="line",
        xref="paper", x0=0, x1=1,
        yref="paper", y0=0.38, y1=0.38,
        line=dict(color=COLOR_ZERO_LINE, width=1, dash="dash")
    ))

    # ------------------------------------------------------------------ #
    # Subplots: row 1 = price (60%), row 2 = TTVM indicator (40%)
    # ------------------------------------------------------------------ #
    figure = subplots.make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.6, 0.4]
    )

    # --- Candlesticks ---
    figure.add_trace(
        go.Candlestick(
            x=ttvm_dataframe["date"],
            open=ttvm_dataframe["open"],
            high=ttvm_dataframe["high"],
            low=ttvm_dataframe["low"],
            close=ttvm_dataframe["close"],
            name="Price",
            increasing=dict(line=dict(color=COLOR_CANDLE_UP), fillcolor=COLOR_CANDLE_UP),
            decreasing=dict(line=dict(color=COLOR_CANDLE_DOWN), fillcolor=COLOR_CANDLE_DOWN)
        ),
        row=1, col=1
    )

    # --- STRONG BUY markers (signal == 2) — triangle-up below candle wick ---
    strong_buy_rows = ttvm_dataframe[ttvm_dataframe["signal"] == 2]
    figure.add_trace(
        go.Scatter(
            x=strong_buy_rows["date"],
            y=strong_buy_rows["low"] * 0.985,
            mode="markers",
            marker=dict(
                symbol="triangle-up",
                size=14,
                color=COLOR_STRONG_BUY,
                line=dict(color=COLOR_BACKGROUND, width=1)
            ),
            name="Strong BUY"
        ),
        row=1, col=1
    )

    # --- STRONG SELL markers (signal == -2) — triangle-down above candle wick ---
    strong_sell_rows = ttvm_dataframe[ttvm_dataframe["signal"] == -2]
    figure.add_trace(
        go.Scatter(
            x=strong_sell_rows["date"],
            y=strong_sell_rows["high"] * 1.015,
            mode="markers",
            marker=dict(
                symbol="triangle-down",
                size=14,
                color=COLOR_STRONG_SELL,
                line=dict(color=COLOR_BACKGROUND, width=1)
            ),
            name="Strong SELL"
        ),
        row=1, col=1
    )

    # --- TTVM raw (dimmed background line) ---
    figure.add_trace(
        go.Scatter(
            x=ttvm_dataframe["date"],
            y=ttvm_dataframe["ttvm"],
            mode="lines",
            line=dict(color=COLOR_TTVM_RAW, width=1),
            name="TTVM (raw)",
            opacity=0.5
        ),
        row=2, col=1
    )

    # --- TTVM smooth (primary line) ---
    figure.add_trace(
        go.Scatter(
            x=ttvm_dataframe["date"],
            y=ttvm_dataframe["ttvm_smooth"],
            mode="lines",
            line=dict(color=COLOR_TTVM_SMOOTH, width=1.5),
            name="TTVM (smooth)"
        ),
        row=2, col=1
    )

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLOR_BACKGROUND,
        plot_bgcolor=COLOR_PANEL,
        shapes=shapes,
        showlegend=True,
        legend=dict(
            title=dict(text=ticker, font=dict(color="#b0bec5", size=13)),
            bgcolor="rgba(19, 23, 34, 0.8)",
            bordercolor="#2a2e39",
            borderwidth=1,
            font=dict(color="#b0bec5", size=11)
        ),
        margin=dict(l=20, r=20, t=30, b=20),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#1e222d",
            bordercolor="#2a2e39",
            font=dict(color="#b0bec5")
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor=COLOR_GRID,
            zeroline=False,
            rangeslider=dict(visible=False)
        ),
        xaxis2=dict(
            showgrid=True,
            gridcolor=COLOR_GRID,
            zeroline=False
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=COLOR_GRID,
            zeroline=False,
            side="right"
        ),
        yaxis2=dict(
            showgrid=True,
            gridcolor=COLOR_GRID,
            zeroline=True,
            zerolinecolor=COLOR_ZERO_LINE,
            zerolinewidth=1,
            side="right"
        )
    )

    figure.update_xaxes(rangeslider_visible=False)

    if save_to_file:
        save_plotly(figure, caller_file, f"ttvm_chart_{ticker}.html")
        return None

    return figure


if __name__ == "__main__":
    pass