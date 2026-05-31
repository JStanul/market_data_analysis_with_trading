import json
import logging
import pandas as pd
import plotly.graph_objects as go

from datetime import datetime
from os.path import basename
from pathlib import Path
from typing import Optional

from backend import chart_handler, metrics_handler
from backend.data_handler import validate_date_format
from backend.diagnostics_handler import print_diagnostic_report
from backend.download_handler import download, download_yfinance_gpw
from backend.file_handler import read, write, read_init_file, write_init_file, read_stocks_file
from strategies.TTVM.ttvm import TTVMParameters, calculate_ttvm_signals
from strategies.TTVM.ttvm_chart import plot_ttvm_chart


########################################################################################################################
########################################            SIGNAL CONSTANTS            ########################################
########################################################################################################################


SIGNAL_STRONG_BUY  =  2
SIGNAL_BUY         =  1
SIGNAL_HOLD        =  0
SIGNAL_SELL        = -1
SIGNAL_STRONG_SELL = -2


########################################################################################################################
########################################           TTVM STRATEGY CLASS            ######################################
########################################################################################################################


class TTVMStrategy:
    """
    Multi-ticker contrarian trading strategy based on TTVM composite indicator.

    TTVM (Trend, Timing, Volatility, Money Flow) is a composite indicator that combines
    four market dimensions to identify potential price reversals:
    - Trend: Direction and strength of price movement (EMA, SMMA, SMA, MACD)
    - Timing: Overbought/oversold conditions (Stochastic Oscillator, RSI)
    - Volatility: Price dispersion and uncertainty (Bollinger Bands)
    - Money Flow: Buying/selling pressure with volume (MFI)

    Strategy Characteristics:
    - Type: Contrarian mean-reversion
    - Horizon: Adaptive (swing to position trading, 2-30 days typical)
    - Position sizing: Dynamic — fraction of cash split across same-day signals
    - Portfolio management: Soft cap per position (max_single_position_pct),
                            minimum size guard (min_position_size)
    - Risk management: No traditional stop-loss (relies on TTVM SELL signals)
    - Transaction costs: 0.19% commission + spread/slippage based on liquidity tier

    How TTVM Works:
    TTVM peaks when markets panic (price bottoms) and troughs when markets are
    euphoric (price tops). This contrarian behavior comes from:
    - The trend component is SUBTRACTED, inverting the indicator
    - Volatility and money flow spike during panic/euphoria
    - Together creating reliable counter-trend signals

    Signal Interpretation:
    - signal = 2 (STRONG_BUY): TTVM maximum + downtrend → panic selling reversal
    - signal = 1 (BUY): TTVM maximum or approaching max → potential reversal
    - signal = 0 (HOLD): No extremal values → maintain positions
    - signal = -1 (SELL): TTVM minimum or approaching min → take profits
    - signal = -2 (STRONG_SELL): TTVM minimum + uptrend → euphoria reversal

    Attributes:
        tickers (list[str]): List of GPW ticker symbols to trade (without .WA suffix).
        start_date (str): Start date for backtest in format 'YYYY-MM-DD'.
        backtest_capital (float): Starting capital in PLN. Field used in backtests. Default 10000.0.
        position_fraction (float): Fraction of current cash committed across all STRONG_BUY
                                   signals on a given day. Default 0.15 (15%).
        max_single_position_pct (float): Hard cap on any single position as a fraction of
                                         current cash. Default 0.10 (10%).
        min_position_size (float): Minimum acceptable budget per position in PLN. Default 500.0.
        min_volume (int): Minimum daily volume filter in shares. Default 10000.
        min_avg_close (float): Minimum average closing price filter in PLN.
                               Tickers below this threshold are excluded. Default 20.0.
        max_single_day_return (float): Maximum single-day return filter as decimal.
                                       Tickers exceeding this are excluded. Default 0.15 (15%).
        max_total_daily_exposure (float): Maximum fraction of cash to deploy on a single day.
                                          Default 0.40 (40%). Prevents over-leveraging.
        ttvm_params (TTVMParameters): TTVM indicator parameters.
        dataframes (dict[str, pd.DataFrame]): Historical OHLCV data for each ticker.
        ttvm_dataframes (dict[str, pd.DataFrame]): TTVM signals for each ticker.
        daily_dataframes (dict[str, pd.DataFrame]): Data grouped by date for portfolio construction.

    Example:
        --> from strategies.TTVM.strategy import TTVMStrategy
        --> from strategies.TTVM.ttvm import TTVMParameters
        -->
        --> # Use default parameters
        --> tickers = ["KGHM", "PKO", "CDR", "11B", "ALE"]
        --> strategy = TTVMStrategy(
        ...     tickers=tickers,
        ...     start_date="2020-01-01",
        ...     backtest_capital=10000.0
        ... )
        --> results = strategy.run_backtest()
        --> print(f"Final equity: {results['final_equity']:.2f} PLN")
        --> print(f"Total return: {results['total_return']:.2%}")
        --> print(f"Sharpe ratio: {results['sharpe_ratio']:.2f}")
        -->
        --> # Custom TTVM parameters for more signals
        --> params_aggressive = TTVMParameters(
        ...     dema_span=5,
        ...     signal_distance=3,
        ...     signal_prominence=0.3
        ... )
        --> strategy_aggressive = TTVMStrategy(
        ...     tickers=tickers,
        ...     start_date="2020-01-01",
        ...     ttvm_params=params_aggressive
        ... )
        --> results = strategy_aggressive.run_backtest()
    """

    def __init__(
            self,
            tickers: list[str] | None = None,
            start_date: str = "2020-01-01",
            backtest_capital: float = 10000.0,
            position_fraction: float = 0.15,
            max_single_position_pct: float = 0.20,
            min_position_size: float = 500.0,
            min_volume: int = 10000,
            min_avg_close: float = 20.0,
            max_single_day_return: float = 0.15,
            max_total_daily_exposure: float = 0.40,
            ttvm_params: TTVMParameters = TTVMParameters(),
            open_positions_path: str = "strategies/TTVM/open_positions.json"
    ):
        """
        Initializes the TTVM strategy with specified parameters.

        Position sizing logic (run per trading day):
            1. Count actionable STRONG_BUY signals from previous day (excluding already-held tickers).
            2. Compute per-signal budget:
                   per_signal_budget = cash * position_fraction
               If per_signal_budget exceeds cash * max_single_position_pct,
               it is capped at that value (prevents excessive concentration).
               If total budget across all signals exceeds max_total_daily_exposure,
               per_signal_budget is scaled down proportionally.
            3. Skip any signal whose budget falls below min_position_size — at that scale
               broker commission (0.19%) is disproportionate to expected gains.

        Args:
            tickers (list[str] | None): List of GPW ticker symbols to trade (without .WA suffix).
                                        If None, loads all tickers from stocks.yaml. Default None.
            start_date (str): Start date for analysis in format 'YYYY-MM-DD'. Default "2020-01-01".
            backtest_capital (float): Starting capital in PLN. Field used in backtests. Default 10000.0.
            position_fraction (float): Fraction of current cash allocated per signal. Default 0.15 (15%).
                                       Example: cash=8000, 3 signals -> each gets 8000*0.15 = 1200 PLN
                                       (subject to max_single_position_pct and max_total_daily_exposure caps).
            max_single_position_pct (float): Hard cap on any single position as a fraction of
                                             current cash. Protects against ESPI gap risk
                                             and excessive portfolio concentration.
                                             Default 0.20 (20%).
            min_position_size (float): Minimum acceptable position size in PLN. Signals producing
                                       a smaller budget are skipped entirely. Default 500.0.
            min_volume (int): Minimum daily volume filter in shares. Tickers with average
                              volume below this threshold are excluded. Default 10000.
            min_avg_close (float): Minimum average closing price filter in PLN.
                                   Stocks below 20 PLN have elevated spread/slippage
                                   that distorts backtest results. Default 20.0.
            max_single_day_return (float): Maximum single-day return filter as decimal.
                                           Returns >15% in one day indicate gaps, splits,
                                           or low-volume manipulation. Default 0.15 (15%).
            max_total_daily_exposure (float): Maximum fraction of cash to deploy across all signals
                                              on a single day. Default 0.40 (40%). Prevents
                                              over-leveraging when many tickers generate signals
                                              simultaneously. If total budget exceeds this limit,
                                              per-signal budgets are scaled down proportionally.
            ttvm_params (TTVMParameters): TTVM indicator configuration. Uses defaults
                                          from TTVMParameters() if not specified.
            open_positions_path (str): Path to the JSON file storing currently open positions.
                                      Format: {"TICKER": amount, ...}. Used by get_suggestions()
                                      to exclude already-held tickers from BUY suggestions.
                                      File is created automatically by get_suggestions() if it
                                      does not exist. Default "strategies/TTVM/open_positions.json".

        Example:
            --> strategy = TTVMStrategy(start_date="2020-01-01")
            INFO: Loaded 432 tickers from stocks.yaml
            -->
            --> strategy = TTVMStrategy(
            ...     tickers=["KGHM", "PKO", "CDR"],
            ...     start_date="2020-01-01",
            ...     backtest_capital=10000.0,
            ...     position_fraction=0.20,
            ...     max_single_position_pct=0.08
            ... )
            INFO: Using custom tickers list: 3 tickers
        """
        # Load tickers from stocks.yaml if not provided
        if tickers is None:
            stocks_data = read_stocks_file()
            gpw_stocks = stocks_data.get("gpw_stocks", [])

            if not gpw_stocks:
                logging.error(
                    f" ❌ {basename(__file__)} --- No stocks found in stocks.yaml! "
                    f"Please provide tickers manually or fix stocks.yaml."
                )
                self.tickers = []
            else:
                self.tickers = [stock["symbol"] for stock in gpw_stocks]
                logging.info(
                    f" ✅ {basename(__file__)} --- Loaded {len(self.tickers)} tickers from stocks.yaml"
                )
        else:
            self.tickers = tickers
            logging.info(
                f" ✅ {basename(__file__)} --- Using custom tickers list: {len(tickers)} tickers"
            )

        self.start_date = start_date
        self.backtest_capital = backtest_capital
        self.position_fraction = position_fraction
        self.max_single_position_pct = max_single_position_pct
        self.min_position_size = min_position_size
        self.min_volume = min_volume
        self.min_avg_close = min_avg_close
        self.max_single_day_return = max_single_day_return
        self.max_total_daily_exposure = max_total_daily_exposure
        self.ttvm_params = ttvm_params
        self.open_positions_path = Path(open_positions_path)

        # Data containers (populated by load_data and generate_signals)
        self.dataframes: dict[str, pd.DataFrame] = dict()
        self.ttvm_dataframes: dict[str, pd.DataFrame] = dict()
        self.daily_dataframes: dict[str, pd.DataFrame] = dict()

        # Backtest temporary variables
        self._equity_curve: list[dict] = list()
        self._ticker_transaction_cost: dict[str, dict] = dict()

        logging.info(
            f" ✅ {basename(__file__)} --- TTVMStrategy initialized with {len(self.tickers)} tickers, "
            f"start_date={start_date}, backtest_capital={backtest_capital:.2f} PLN, "
            f"position_fraction={position_fraction:.1%}, "
            f"max_single_position_pct={max_single_position_pct:.1%}, "
            f"max_total_daily_exposure={max_total_daily_exposure:.1%}, "
            f"min_position_size={min_position_size:.2f} PLN, "
            f"min_avg_close={min_avg_close:.2f} PLN, "
            f"max_single_day_return={max_single_day_return:.1%}"
        )

    def load_data(
            self,
            use_stooq: bool = True,
            use_yfinance_backup: bool = True,
            force_download: bool = False
    ) -> None:
        """
        Loads historical OHLCV data for all tickers following project data management logic.

        Data Loading Strategy (following project patterns):
        1. Read init.json to check last download date
        2. If last download >= 8 hours ago OR force_download=True:
           - Download fresh data from stooq.pl (and yfinance backup if needed)
           - Save to data/ folder using file_handler.write()
           - Update init.json with current timestamp
        3. Else (last download < 8 hours ago or session is active (09:00–18:00 CET)):
           - Read existing data from data/ folder using file_handler.read()
        4. Filter tickers by:
           - Minimum volume threshold (min_volume)
           - Minimum average closing price (min_avg_close)
           - Maximum single-day return (max_single_day_return)

        This approach:
        - Avoids unnecessary downloads (respects API rate limits)
        - Keeps data fresh (updates daily)
        - Uses cached data when appropriate (faster execution)
        - Follows project convention (init.json as cache metadata)
        - Excludes penny stocks and data anomalies (splits, gaps, manipulation)

        Args:
            use_stooq (bool): Whether to attempt downloading from stooq.pl. Default True.
            use_yfinance_backup (bool): Whether to use yfinance as backup for failed
                                        stooq downloads. Default True.
            force_download (bool): If True, always download fresh data regardless of
                                   init.json timestamp. Default False.

        Returns:
            None: Populates self.dataframes with loaded data.

        Example:
            --> strategy = TTVMStrategy(tickers=["KGHM", "PKO"], start_date="2020-01-01")
            --> strategy.load_data()
            INFO: ✅ Last download: 2024-02-15 10:00:00 (0 days ago) - using cached data
            INFO: ✅ Loaded 2 tickers from data/ folder
            --> print(f"Loaded {len(strategy.dataframes)} tickers")
            Loaded 2 tickers
            -->
            --> # Force fresh download
            --> strategy.load_data(force_download=True)
            INFO: ✅ Forcing fresh download (force_download=True)
            INFO: Successfully downloaded: KGHM
            INFO: Successfully downloaded: PKO
        """
        if not validate_date_format(self.start_date):
            logging.error(
                f" ❌ {basename(__file__)} --- Cannot proceed with invalid start_date: '{self.start_date}'. "
                f"Aborting loading data."
            )
            return None

        logging.info(f" ✅ {basename(__file__)} --- Loading data for {len(self.tickers)} tickers...")

        # Step 1: Read init.json to check last download timestamp
        init_data = read_init_file()
        last_download_str = init_data.get("data_last_download", None)

        download_flag = force_download  # Always download if forced

        if last_download_str and not download_flag:
            try:
                last_download = datetime.strptime(last_download_str, "%Y-%m-%d %H:%M:%S")
                current_hour = datetime.now().hour
                session_active = 9 <= current_hour < 18  # 09:00–17:59 = sesja lub obsługa stooq
                hours_since_download = (datetime.now() - last_download).total_seconds() / 3600

                if session_active:
                    download_flag = False
                    logging.info(
                        f" ✅ {basename(__file__)} --- Session active (09:00–18:00 CET). "
                        f"Using cached data to avoid incomplete intraday candle."
                    )
                elif hours_since_download >= 8:
                    download_flag = True
                    logging.info(
                        f" ⚠️ {basename(__file__)} --- Last download: {last_download_str} "
                        f"({hours_since_download} hours ago) - downloading fresh data"
                    )
                else:
                    download_flag = False
                    logging.info(
                        f" ✅ {basename(__file__)} --- Last download: {last_download_str} "
                        f"({hours_since_download} hours ago) - using cached data from data/ folder"
                    )
            except (ValueError, TypeError) as e:
                logging.warning(
                    f" ⚠️ {basename(__file__)} --- Invalid timestamp in init.json: {last_download_str}. "
                    f"Error: {e}. Will download fresh data."
                )
                download_flag = True
        else:
            if force_download:
                logging.info(f" ✅ {basename(__file__)} --- Forcing fresh download (force_download=True)")
            else:
                logging.warning(
                    f" ⚠️ {basename(__file__)} --- No 'data_last_download' in init.json. "
                    f"Downloading fresh data."
                )
            download_flag = True

        # Step 2: Download OR read from cache
        if download_flag:
            # Download fresh data
            if use_stooq:
                stooq_data = download(self.tickers)
                self.dataframes = {
                    ticker: dataframe for ticker, dataframe in stooq_data.items()
                    if dataframe is not None and not dataframe.empty
                }
                logging.info(f" ✅ {basename(__file__)} --- Downloaded {len(self.dataframes)} tickers from stooq.pl")

            # Try yfinance for failed tickers (backup)
            if use_yfinance_backup:
                failed_tickers = [ticker for ticker in self.tickers if ticker not in self.dataframes]
                if failed_tickers:
                    logging.info(
                        f" ⚠️ {basename(__file__)} --- {len(failed_tickers)} tickers failed from stooq, "
                        f"trying yfinance backup..."
                    )
                    yf_data = download_yfinance_gpw(failed_tickers)
                    self.dataframes.update(yf_data)
                    # for ticker, dataframe in yf_data.items():
                    #     if dataframe is not None and not dataframe.empty:
                    #         self.dataframes[ticker] = dataframe
                    logging.info(
                        f" ✅ {basename(__file__)} --- Total downloaded after yfinance backup: "
                        f"{len(self.dataframes)} tickers"
                    )

            # Save to data/ folder
            if self.dataframes:
                write(self.dataframes)
                logging.info(
                    f" ✅ {basename(__file__)} --- Saved {len(self.dataframes)} tickers to data/ folder"
                )

                # Update init.json with current timestamp
                init_data["data_last_download"] = f"{datetime.now().date()} {datetime.now().hour}:00:00"
                write_init_file(init_data)
                logging.info(
                    f" ✅ {basename(__file__)} --- Updated init.json with timestamp: "
                    f"{init_data['data_last_download']}"
                )

        else:
            # Read from cached data/ folder
            self.dataframes = read(self.tickers)
            # Filter out None values (tickers that don't exist in data/)
            self.dataframes = {
                ticker: dataframe for ticker, dataframe in self.dataframes.items()
                if dataframe is not None and not dataframe.empty
            }
            logging.info(
                f" ✅ {basename(__file__)} --- Loaded {len(self.dataframes)} tickers from data/ folder (cached)"
            )

        # Step 3: Filter by minimum volume, average price, and max single-day return
        initial_count = len(self.dataframes)
        filtered_dataframes = dict()

        for ticker, dataframe in self.dataframes.items():
            avg_volume = dataframe["volume"].mean()
            avg_close = dataframe["close"].mean()
            single_day_return = dataframe["close"].pct_change().abs().max()

            if (
                avg_volume >= self.min_volume
                and avg_close >= self.min_avg_close
                and single_day_return <= self.max_single_day_return
            ):
                filtered_dataframes[ticker] = dataframe
                self._ticker_transaction_cost[ticker] = {
                    "avg_volume": avg_volume,
                    "avg_close": avg_close,
                    "transaction_cost": self._calculate_transaction_cost(avg_volume, avg_close)
                }
            else:
                # Log specific reason for filtering
                reasons = []
                if avg_volume < self.min_volume:
                    reasons.append(f"volume {avg_volume:.0f} < {self.min_volume}")
                if avg_close < self.min_avg_close:
                    reasons.append(f"avg_close {avg_close:.2f} < {self.min_avg_close:.2f} PLN")
                if single_day_return > self.max_single_day_return:
                    reasons.append(f"max_1d_return {single_day_return:.1%} > {self.max_single_day_return:.1%}")

                logging.warning(
                    f" ⚠️ {basename(__file__)} --- Ticker {ticker} filtered out: "
                    f"{'; '.join(reasons)}"
                )

        self.dataframes = filtered_dataframes
        filtered_count = initial_count - len(self.dataframes)

        logging.info(
            f" ✅ {basename(__file__)} --- Final dataset: {len(self.dataframes)} tickers "
            f"({filtered_count} filtered out by volume/price/return thresholds)"
        )

        return None

    def generate_signals(self) -> None:
        """
        Generates TTVM trading signals for all loaded tickers.

        Uses ttvm.calculate_ttvm_signals() to compute TTVM scores and detect
        extrema (peaks/troughs) that indicate buy/sell opportunities.

        The method populates:
        - self.ttvm_dataframes: TTVM data for each ticker individually
        - self.daily_dataframes: Data grouped by date for cross-sectional portfolio analysis

        Requires:
        - self.dataframes must be populated (call load_data() first)

        Returns:
            None: Populates self.ttvm_dataframes and self.daily_dataframes.

        Example:
            --> strategy = TTVMStrategy(tickers=["KGHM", "PKO"], start_date="2020-01-01")
            --> strategy.load_data()
            --> strategy.generate_signals()
            INFO: ✅ TTVM signals generated for 2 tickers
            --> print(strategy.daily_dataframes["2024-01-15"])
               ticker  open  high   low  close  volume  ttvm  ttvm_smooth  signal
            0   KGHM  100    105    98    103    50000   2.3      2.1        2
            1    PKO   50     52    49     51    30000  -1.8     -1.6       -1
        """
        if not self.dataframes:
            logging.error(
                f" ❌ {basename(__file__)} --- No dataframes loaded. Call load_data() first!"
            )
            return

        logging.info(
            f" ✅ {basename(__file__)} --- Generating TTVM signals for "
            f"{len(self.dataframes)} tickers..."
        )

        self.ttvm_dataframes, self.daily_dataframes = calculate_ttvm_signals(
            dataframes=self.dataframes,
            start_date=self.start_date,
            params=self.ttvm_params
        )

        logging.info(
            f" ✅ {basename(__file__)} --- TTVM signals generated: "
            f"{len(self.ttvm_dataframes)} tickers, {len(self.daily_dataframes)} trading days"
        )

    def get_suggestions(
            self,
            available_capital: float,
            date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Returns a DataFrame of suggested BUY and SELL actions for the next trading session.

        Reads signals from day T-1 (or the specified date) and returns actionable suggestions
        for day T, following the same T+1 execution rule as the backtest: signals generated
        on day T-1 should be executed at the open of day T.

        Only STRONG_BUY (signal=2) and STRONG_SELL (signal=-2) are returned — these are
        the only signals that trigger actual trades in the backtest. BUY (1) and SELL (-1)
        are informational hints only and are excluded.

        Open positions are loaded automatically from self.open_positions_path (JSON file with
        the format {"TICKER": amount, ...}). Tickers present in that file are excluded from
        BUY suggestions to avoid re-entry into an existing position. If the file does not
        exist, an empty dict is assumed (no currently held positions).

        Position sizing for BUY suggestions follows the identical logic as run_backtest():
            per_signal_budget = available_capital * position_fraction
        If per_signal_budget exceeds available_capital * max_single_position_pct,
        it is capped to prevent excessive concentration in a single ticker.
        If total exposure would exceed max_total_daily_exposure, budgets are scaled down.

        The "amount" column (number of shares) is estimated from the most recent closing
        price available in self.daily_dataframes. In live trading the actual fill price
        will differ (next session's open), so treat "amount" as an approximation.

        Requires generate_signals() to have been called first.

        Args:
            available_capital (float): Cash available for new positions in PLN.
            date (Optional[str]): Signal date to read in "YYYY-MM-DD" format. If None,
                                  uses the second-to-last date in daily_dataframes (i.e.
                                  yesterday's signals when running on a live trading day).
                                  Useful for historical inspection. Default None.

        Returns:
            pd.DataFrame: Suggestions table sorted by action (SELL first, then BUY) with
                          the following columns:
                          - "ticker"      (str):   GPW ticker symbol
                          - "action"      (str):   "BUY" or "SELL"
                          - "signal"      (int):   raw signal value (2 or -2)
                          - "close"       (float): last known closing price in PLN
                          - "budget_pln"  (float): allocated PLN budget (BUY rows only; 0.0 for SELL)
                          - "amount"      (float): estimated number of shares (BUY rows only; 0.0 for SELL)
                          - "signal_date" (str):   date on which the signal was generated
                          Returns an empty DataFrame with these columns if no signals found
                          or if generate_signals() was not called.

        Example:
            --> strategy.load_data()
            --> strategy.generate_signals()
            --> # open_positions.json contains {"PKO": 15, "LPP": 3}
            --> suggestions = strategy.get_suggestions(available_capital=8000.0)
            --> print(suggestions[["ticker", "action", "amount", "budget_pln"]])
               ticker action  amount  budget_pln
            0    PZU   SELL     0.0         0.0
            1    CDR    BUY    12.5       625.0
            2   KGHM    BUY     8.0       625.0
        """
        empty_result = pd.DataFrame(columns=[
            "ticker", "action", "signal", "close", "budget_pln", "amount", "signal_date"
        ])

        if not self.daily_dataframes:
            logging.error(
                f" ❌ {basename(__file__)} --- No signals available. Call generate_signals() first!"
            )
            return empty_result

        # Load open positions from JSON file — keys are tickers, values are share amounts
        open_positions: dict = dict()
        if self.open_positions_path.exists():
            try:
                with open(self.open_positions_path, 'r', encoding="utf-8") as file:
                    open_positions = json.load(file)
                logging.info(
                    f" ✅ {basename(__file__)} --- Loaded {len(open_positions)} open position(s) "
                    f"from {self.open_positions_path}: {list(open_positions.keys())}"
                )
            except json.JSONDecodeError as error:
                logging.error(
                    f" ❌ {basename(__file__)} --- Cannot parse {self.open_positions_path}: {error}. "
                    f"Assuming no open positions."
                )
            except Exception as error:
                logging.error(
                    f" ❌ {basename(__file__)} --- Unexpected error reading {self.open_positions_path}: {error}. "
                    f"Assuming no open positions."
                )
        else:
            logging.info(
                f" ✅ {basename(__file__)} --- {self.open_positions_path} not found. "
                f"Assuming no open positions."
            )

        # Resolve signal date: use provided date or fall back to second-to-last available
        dates = sorted(self.daily_dataframes.keys())
        if date is not None:
            if date not in self.daily_dataframes:
                logging.error(
                    f" ❌ {basename(__file__)} --- Date '{date}' not found in daily_dataframes. "
                    f"Available range: {dates[0]} — {dates[-1]}"
                )
                return empty_result
            signal_date = date
        else:
            if len(dates) < 1:
                logging.error(
                    f" ❌ {basename(__file__)} --- Need at least 1 trading day in daily_dataframes "
                    f"to determine yesterday's signals. Found: {len(dates)} day(s)."
                )
                return empty_result
            signal_date = dates[-1]

        signal_dataframe = self.daily_dataframes[signal_date]
        strong_signal_filter = (
            (signal_dataframe["signal"] == SIGNAL_STRONG_BUY) |
            (signal_dataframe["signal"] == SIGNAL_STRONG_SELL)
        )
        strong_signals = signal_dataframe.loc[strong_signal_filter].copy()

        if strong_signals.empty:
            logging.info(
                f" ✅ {basename(__file__)} --- No STRONG_BUY or STRONG_SELL signals on {signal_date}."
            )
            return empty_result

        # ----------------------------------------------------------------
        # SELL suggestions — all STRONG_SELL signals
        # ----------------------------------------------------------------
        sell_rows = strong_signals[strong_signals["signal"] == SIGNAL_STRONG_SELL].copy()
        sell_rows["action"] = "SELL"
        sell_rows["budget_pln"] = 0.0
        sell_rows["amount"] = 0.0

        # ----------------------------------------------------------------
        # BUY suggestions — STRONG_BUY excluding already-held tickers
        # ----------------------------------------------------------------
        buy_candidates = strong_signals[
            (strong_signals["signal"] == SIGNAL_STRONG_BUY) &
            (~strong_signals.index.isin(open_positions.keys()))
        ].copy()

        buy_signal_count = len(buy_candidates)

        if buy_signal_count > 0:
            # Replicate exact position sizing logic from run_backtest
            per_signal_budget = available_capital * self.position_fraction

            # Cap: single position cannot exceed max_single_position_pct of cash
            max_position_cap = available_capital * self.max_single_position_pct
            if per_signal_budget > max_position_cap:
                logging.warning(
                    f" ⚠️ {basename(__file__)} --- Per-signal budget "
                    f"{available_capital * self.position_fraction:.0f} PLN exceeds single position cap "
                    f"{max_position_cap:.0f} PLN ({self.max_single_position_pct:.0%} of cash). Capped."
                )
                per_signal_budget = max_position_cap

            total_budget = per_signal_budget * buy_signal_count
            max_daily_budget = available_capital * self.max_total_daily_exposure

            if total_budget > max_daily_budget:
                per_signal_budget = max_daily_budget / buy_signal_count
                logging.warning(
                    f" ⚠️ {basename(__file__)} --- Daily exposure limit on {signal_date}: "
                    f"{buy_signal_count} signals × {available_capital * self.position_fraction:.0f} PLN "
                    f"= {total_budget:.0f} PLN exceeds limit {max_daily_budget:.0f} PLN. "
                    f"Scaling down to {per_signal_budget:.0f} PLN per signal."
                )

            if per_signal_budget < self.min_position_size:
                logging.warning(
                    f" ⚠️ {basename(__file__)} --- Per-signal budget {per_signal_budget:.2f} PLN "
                    f"< minimum {self.min_position_size:.2f} PLN on {signal_date}. "
                    f"BUY suggestions omitted — too small to justify commission."
                )
                buy_candidates["action"] = "BUY"
                buy_candidates["budget_pln"] = 0.0
                buy_candidates["amount"] = 0.0
            else:
                buy_candidates["action"] = "BUY"
                buy_candidates["budget_pln"] = per_signal_budget

                # Estimate share count from last known close price
                # Amount is approximate — actual fill will be at next session's open
                buy_cost_rate = buy_candidates.index.map(
                    lambda ticker: self._ticker_transaction_cost[ticker]["transaction_cost"]
                )
                net_budget = per_signal_budget * (1.0 - buy_cost_rate)
                buy_candidates["amount"] = net_budget / buy_candidates["close"]
        else:
            buy_candidates["action"] = "BUY"
            buy_candidates["budget_pln"] = 0.0
            buy_candidates["amount"] = 0.0


        suggestions = pd.concat([sell_rows, buy_candidates])
        suggestions["signal_date"] = signal_date
        suggestions = suggestions.sort_values(by="action", ascending=True)  # SELL < BUY alphabetically → SELL first

        result_columns = ["action", "signal", "close", "budget_pln", "amount", "signal_date"]
        return suggestions[result_columns]

    def record_daily_decision(
            self,
            available_capital: float,
            journal_path: str,
            date: Optional[str] = None
    ) -> dict:
        """
        Computes today's trading decisions and appends them to a JSON journal file.

        Mirrors one iteration of the run_backtest() loop in live-trading mode:
        reads yesterday's signals, computes position sizes, records BUY and SELL
        decisions with full context, updates available_capital, and writes the result
        to a persistent JSON journal keyed by execution date (day T).

        Journal structure (one entry per trading day):
        {
            "2024-01-15": {
                "signal_date":      "2024-01-14",
                "capital_before":   10000.0,
                "capital_after":    8750.0,
                "buys": [
                    {
                        "ticker":       "KGHM",
                        "budget_pln":   625.0,
                        "amount":       12.5,
                        "est_price":    48.2,
                        "cost_pln":     2.0,
                        "signal_date":  "2024-01-14"
                    }
                ],
                "sells": [
                    {
                        "ticker":       "CDR",
                        "signal_date":  "2024-01-14"
                    }
                ],
                "skipped_buys": ["PKO"],
                "warnings": ["Per-signal budget 280 PLN < minimum 500 PLN. BUY skipped."]
            }
        }

        If an entry for the execution date already exists in the journal, the function
        logs a warning and returns the existing entry without overwriting it. This prevents
        accidental double-recording on the same day.

        Requires generate_signals() to have been called first.

        Args:
            available_capital (float): Cash available for new BUY positions in PLN.
                                       Recorded as "capital_before" in the journal entry.
                                       "capital_after" is computed by subtracting budgets
                                       allocated to BUY suggestions.
            journal_path (str): Absolute or relative path to the JSON journal file.
                                Created automatically if it does not exist.
            date (Optional[str]): Override the execution date in "YYYY-MM-DD" format.
                                  If None, uses today's date (datetime.today()). Signals
                                  are always taken from the day before the execution date.
                                  Default None.

        Returns:
            dict: The journal entry that was written (or already existed) for the
                  execution date. Returns an empty dict if generate_signals() was
                  not called or if signals data is insufficient.

        Example:
            --> strategy.load_data()
            --> strategy.generate_signals()
            --> entry = strategy.record_daily_decision(
            ...     available_capital=10000.0,
            ...     journal_path="strategies/TTVM/journal.json"
            ... )
            --> print(entry["buys"])
            [{"ticker": "KGHM", "budget_pln": 625.0, "amount": 12.5, ...}]
            --> print(entry["capital_after"])
            8750.0
        """
        if not self.daily_dataframes:
            logging.error(
                f" ❌ {basename(__file__)} --- No signals available. Call generate_signals() first!"
            )
            return dict()

        dates = sorted(self.daily_dataframes.keys())
        if len(dates) < 1:
            logging.error(
                f" ❌ {basename(__file__)} --- Need at least 1 trading day in daily_dataframes."
            )
            return dict()

        # Resolve execution date (day T) and signal date (day T-1)
        execution_date = date if date is not None else datetime.today().strftime("%Y-%m-%d")
        signal_date = dates[-1] if date is None else None

        # When a specific execution date is given, find its preceding date in the index
        if date is not None:
            if execution_date not in dates:
                # execution_date might be today (not yet in daily_dataframes) — use last known signal
                signal_date = dates[-1]
                logging.info(
                    f" ✅ {basename(__file__)} --- Execution date '{execution_date}' not in signals index. "
                    f"Using last available signal date: {signal_date}"
                )
            else:
                execution_index = dates.index(execution_date)
                if execution_index == 0:
                    logging.error(
                        f" ❌ {basename(__file__)} --- Execution date '{execution_date}' is the first "
                        f"available date — no preceding signal date exists."
                    )
                    return dict()
                signal_date = dates[execution_index - 1]

        # ----------------------------------------------------------------
        # Load or create the journal file
        # ----------------------------------------------------------------
        journal_file = Path(journal_path)
        journal: dict = dict()

        if journal_file.exists():
            try:
                with open(journal_file, 'r', encoding="utf-8") as file:
                    journal = json.load(file)
            except json.JSONDecodeError as error:
                logging.error(
                    f" ❌ {basename(__file__)} --- Journal file {journal_path} is corrupted: {error}. "
                    f"Aborting to avoid overwriting existing data."
                )
                return dict()
            except Exception as error:
                logging.error(
                    f" ❌ {basename(__file__)} --- Unexpected error reading journal {journal_path}: {error}"
                )
                return dict()

        # Guard against double-recording on the same execution date
        if execution_date in journal:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- Entry for '{execution_date}' already exists in journal. "
                f"Returning existing entry without overwriting."
            )
            return journal[execution_date]

        # ----------------------------------------------------------------
        # Compute suggestions (reuse get_suggestions for DRY signal logic)
        # ----------------------------------------------------------------
        suggestions = self.get_suggestions(available_capital=available_capital, date=signal_date)

        warnings_log: list[str] = []
        buy_entries: list[dict] = []
        sell_entries: list[dict] = []
        skipped_buys: list[str] = []
        capital_after = available_capital

        for row in suggestions.itertuples():
            if row.action == "SELL":
                sell_entries.append({
                    "ticker":      row.Index,
                    "signal_date": signal_date
                })

            elif row.action == "BUY":
                if row.budget_pln == 0.0:
                    skipped_buys.append(row.Index)
                    warning_message = (
                        f"Budget for {row.Index} is 0 PLN — skipped "
                        f"(per-signal budget below minimum {self.min_position_size:.0f} PLN)."
                    )
                    warnings_log.append(warning_message)
                    logging.warning(f" ⚠️ {basename(__file__)} --- {warning_message}")
                    continue

                # Guard: skip if remaining capital would go negative
                if capital_after < row.budget_pln:
                    warning_message = (
                        f"Insufficient capital for {row.Index}: "
                        f"{capital_after:.2f} PLN available, {row.budget_pln:.2f} PLN needed. Skipped."
                    )
                    warnings_log.append(warning_message)
                    logging.warning(f" ⚠️ {basename(__file__)} --- {warning_message}")
                    skipped_buys.append(row.Index)
                    continue

                cost_pln = row.budget_pln * self._ticker_transaction_cost[row.Index]["transaction_cost"]
                buy_entries.append({
                    "ticker":      row.Index,
                    "budget_pln":  round(row.budget_pln, 2),
                    "amount":      round(row.amount, 4),
                    "est_price":   round(row.close, 4),
                    "cost_pln":    round(cost_pln, 2),
                    "signal_date": signal_date
                })
                capital_after -= row.budget_pln

        entry: dict = {
            "signal_date":    signal_date,
            "capital_before": round(available_capital, 2),
            "capital_after":  round(capital_after, 2),
            "buys":           buy_entries,
            "sells":          sell_entries,
            "skipped_buys":   skipped_buys,
            "warnings":       warnings_log
        }

        # ----------------------------------------------------------------
        # Write updated journal to file
        # ----------------------------------------------------------------
        journal[execution_date] = entry
        journal_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(journal_file, 'w', encoding="utf-8") as file:
                json.dump(journal, file, indent=4, ensure_ascii=False)
            logging.info(
                f" ✅ {basename(__file__)} --- Recorded decision for {execution_date} to {journal_path}: "
                f"{len(buy_entries)} buy(s), {len(sell_entries)} sell(s), "
                f"{len(skipped_buys)} skipped. "
                f"Capital: {available_capital:.2f} → {capital_after:.2f} PLN."
            )
        except IOError as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Failed to write journal to {journal_path}: {error}"
            )
        except Exception as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Unexpected error writing journal: {error}"
            )

        return entry

    def update_open_positions(
            self,
            buys: list[dict],
            sells: list[str]
    ) -> dict[str, dict]:
        """
        Updates open_positions.json with actually executed trades after broker fill.

        Called after the trading session closes, once the broker confirms which orders
        were filled. Adds newly purchased positions to the file and removes sold ones.
        This keeps open_positions.json in sync with the real portfolio so that the next
        call to get_suggestions() correctly excludes already-held tickers from BUY
        suggestions and includes held tickers in SELL candidates.

        Each BUY entry requires:
        - "ticker"       (str):   GPW ticker symbol
        - "shares"       (float): actual number of shares filled by broker
        - "entry_price"  (float): actual fill price in PLN (broker's execution price)
        - "entry_date"   (str):   execution date in "YYYY-MM-DD" format

        SELL entries are passed as a plain list of ticker symbols — no price data needed
        here because P&L recording belongs to record_daily_decision() / journal.json.

        If a SELL ticker is not currently in open_positions.json, it is skipped with a
        warning (not an error) — this handles the case where a position was closed
        manually or the file was edited.

        If a BUY ticker is already in open_positions.json, the existing entry is
        overwritten and a warning is logged — protects against accidental double-entry
        while still completing the update.

        The file is read, modified in-memory, then written atomically. If the file does
        not exist yet, it is created from scratch.

        Args:
            buys (list[dict]): List of executed BUY orders. Each dict must contain:
                               - "ticker"      (str):   GPW ticker symbol
                               - "shares"      (float): actual shares filled
                               - "entry_price" (float): actual fill price in PLN
                               - "entry_date"  (str):   execution date "YYYY-MM-DD"
            sells (list[str]): List of ticker symbols that were sold and must be
                               removed from open positions.

        Returns:
            dict[str, dict]: The full updated open_positions dict as written to file.
                             Returns the unchanged dict (or empty dict) on I/O error.

        Example:
            --> # After session: broker filled KGHM buy at 148.60 PLN, 12 shares
            --> #                broker filled CDR sell (position closed)
            --> strategy.update_open_positions(
            ...     buys=[{"ticker": "KGHM", "shares": 12, "entry_price": 148.60, "entry_date": "2024-01-15"}],
            ...     sells=["CDR"]
            ... )
            --> # open_positions.json now contains KGHM, CDR is removed
        """
        # ----------------------------------------------------------------
        # Load existing positions (or start with empty dict)
        # ----------------------------------------------------------------
        open_positions: dict[str, dict] = dict()

        if self.open_positions_path.exists():
            try:
                with open(self.open_positions_path, 'r', encoding="utf-8") as file:
                    open_positions = json.load(file)
                logging.info(
                    f" ✅ {basename(__file__)} --- Loaded {len(open_positions)} existing position(s) "
                    f"from {self.open_positions_path}."
                )
            except json.JSONDecodeError as error:
                logging.error(
                    f" ❌ {basename(__file__)} --- Cannot parse {self.open_positions_path}: {error}. "
                    f"Aborting update to avoid data loss."
                )
                return open_positions
            except Exception as error:
                logging.error(
                    f" ❌ {basename(__file__)} --- Unexpected error reading {self.open_positions_path}: {error}. "
                    f"Aborting update."
                )
                return open_positions

        # ----------------------------------------------------------------
        # Apply SELLs — remove closed positions
        # ----------------------------------------------------------------
        for ticker in sells:
            if ticker in open_positions:
                del open_positions[ticker]
                logging.info(
                    f" ✅ {basename(__file__)} --- Removed closed position: {ticker}"
                )
            else:
                logging.warning(
                    f" ⚠️ {basename(__file__)} --- SELL ticker '{ticker}' not found in open_positions. "
                    f"Skipping removal (may have been closed manually or file was edited)."
                )

        # ----------------------------------------------------------------
        # Apply BUYs — validate required keys, then add new positions
        # ----------------------------------------------------------------
        required_keys = {"ticker", "shares", "entry_price", "entry_date"}

        for buy_entry in buys:
            missing_keys = required_keys - buy_entry.keys()
            if missing_keys:
                logging.error(
                    f" ❌ {basename(__file__)} --- BUY entry is missing required keys: {missing_keys}. "
                    f"Entry skipped: {buy_entry}"
                )
                continue

            ticker = buy_entry["ticker"]

            if ticker in open_positions:
                logging.warning(
                    f" ⚠️ {basename(__file__)} --- Ticker '{ticker}' already in open_positions. "
                    f"Overwriting with new entry — check for accidental double-buy."
                )

            open_positions[ticker] = {
                "shares":      buy_entry["shares"],
                "entry_price": buy_entry["entry_price"],
                "entry_date":  buy_entry["entry_date"]
            }
            logging.info(
                f" ✅ {basename(__file__)} --- Added new position: {ticker} "
                f"({buy_entry['shares']} shares @ {buy_entry['entry_price']:.4f} PLN, "
                f"entry {buy_entry['entry_date']})"
            )

        # ----------------------------------------------------------------
        # Write updated positions to file
        # ----------------------------------------------------------------
        self.open_positions_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(self.open_positions_path, 'w', encoding="utf-8") as file:
                json.dump(open_positions, file, indent=4, ensure_ascii=False)
            logging.info(
                f" ✅ {basename(__file__)} --- open_positions.json updated: "
                f"{len(open_positions)} position(s) held. "
                f"Added {len(buys)} buy(s), removed {len(sells)} sell(s)."
            )
        except IOError as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Failed to write {self.open_positions_path}: {error}"
            )
        except Exception as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Unexpected error writing {self.open_positions_path}: {error}"
            )

        return open_positions

    def plot_strategy_chart(
            self,
            ticker: str,
            save_to_file: bool = False,
            caller_file: str = __file__
    ) -> Optional[go.Figure]:
        """
        Renders the TTVM chart for a single ticker using pre-computed signal data.

        Thin wrapper around plot_ttvm_chart() that reads ttvm_dataframes populated
        by generate_signals(). Requires generate_signals() to be called first —
        logs an error and returns None if data is missing.

        Args:
            ticker (str): GPW ticker symbol to plot (e.g. "KGHM", "PKO").
                          Must be present in self.ttvm_dataframes.
            save_to_file (bool): If True, saves chart as HTML to results/ next to
                                 caller_file and returns None.
                                 If False, returns the Figure for interactive display.
                                 Default False.
            caller_file (str): Path of the calling script (__file__). Determines
                               where results/ is created when save_to_file=True.
                               Default __file__ (strategy.py location). Pass __file__
                               from a notebook or script to save results next to it.

        Returns:
            Optional[go.Figure]: Plotly Figure when save_to_file=False,
                                 None when save_to_file=True or on error.

        Example:
            --> strategy.load_data()
            --> strategy.generate_signals()
            --> fig = strategy.plot_strategy_chart("KGHM")
            --> fig.show()

            --> # Save next to the calling notebook
            --> strategy.plot_strategy_chart("KGHM", save_to_file=True, caller_file=__file__)
        """
        if not self.ttvm_dataframes:
            logging.error(
                f" ❌ {basename(__file__)} --- ttvm_dataframes is empty. "
                f"Call generate_signals() before plot_strategy_chart()."
            )
            return None

        if ticker not in self.ttvm_dataframes:
            logging.error(
                f" ❌ {basename(__file__)} --- Ticker '{ticker}' not found in ttvm_dataframes. "
                f"Available {len(self.ttvm_dataframes)} tickers (first 5: {list(self.ttvm_dataframes.keys())[:5]}"
            )
            return None

        return plot_ttvm_chart(
            ticker=ticker,
            ttvm_dataframe=self.ttvm_dataframes[ticker],
            save_to_file=save_to_file,
            caller_file=caller_file
        )

    def run_backtest(self) -> tuple[dict[str, float], list[dict]] :
        """
        Executes backtest with portfolio heat management and transaction costs.

        Backtest Logic:
        1. For each trading day (from self.daily_dataframes):
           - Check existing positions for SELL signals → close and record P&L
           - Check available capital and portfolio heat limit
           - Open new positions on BUY signals if limits allow
        2. Apply transaction costs based on liquidity tier:
           - High tier (WIG20): 0.51 PLN per round (0.51% of 100 PLN)
           - Medium tier (mWIG40): 0.81 PLN per round (0.81% of 100 PLN)
           - Low tier (sWIG80): 1.31 PLN per round (1.31% of 100 PLN)
        3. Track equity curve, open positions, trades log

        Transaction Cost Model:
        - Commission: 0.19% per side (buy and sell)
        - Spread: 0.1-0.5% depending on liquidity tier
        - Slippage: 0.03-0.1% depending on liquidity tier
        Total round-trip cost: 0.51% (high) to 1.31% (low) of position value

        Position Sizing:
        - Per-signal budget = cash × position_fraction
        - If per-signal budget > cash × max_single_position_pct, it is capped
          (prevents excessive concentration in a single ticker)
        - If total budget exceeds cash × max_total_daily_exposure,
          per-signal budget is scaled down proportionally across all signals
        - Entire day skipped if per-signal budget < min_position_size
        - Example: cash=8000, fraction=15%, cap=20%
            -> 8000*0.15 = 1200 PLN per signal (within 20% cap of 1600 PLN)

        Requires:
        - self.daily_dataframes must be populated (call generate_signals() first)

        Returns:
            tuple[dict[str, float | pd.Series | None], list[dict]]: Two-element tuple:

            [0] results dict — all backtest metrics from _calculate_metrics():
                Return metrics:
                - "final_equity"           (float): Final portfolio value in PLN
                - "total_return"           (float): Total return as decimal (0.25 = 25%)
                - "cagr"                   (float): Compound Annual Growth Rate as decimal
                - "monthly_returns"        (pd.DataFrame): Pivot table year × month with
                                                           monthly returns as decimals
                - "correlation_wig20"      (float | None): Pearson correlation with WIG20

                Risk metrics:
                - "max_drawdown"           (float): Maximum drawdown as decimal (0.15 = -15%)
                - "max_drawdown_duration"  (int):   Days from drawdown peak to recovery
                - "calmar_ratio"           (float): CAGR / |max_drawdown|
                - "volatility"             (float): Annualized standard deviation of daily returns
                - "underwater"             (pd.Series | None): Daily % below all-time high

                Trade quality metrics:
                - "win_rate"               (float): Fraction of winning trades (0.55 = 55%)
                - "profit_factor"          (float): Gross profit / Gross loss
                - "average_win_loss"       (dict):  {"avg_win": float, "avg_loss": float} in PLN
                - "expectancy"             (float): Expected P&L per trade in PLN
                - "max_consecutive_losses" (int):   Longest losing streak
                - "total_trades"           (int):   Number of completed round-trip trades
                - "avg_holding_period" (float): Mean holding period in days

                Risk-adjusted metrics:
                - "sharpe_ratio"           (float):     Annualized Sharpe (rf = 5.25%)
                - "sortino_ratio"          (float):     Annualized Sortino (rf = 5.25%)
                - "rolling_sharpe"         (pd.Series): Rolling 252-day Sharpe indexed by date

            [1] trades_log — list of completed round-trip trades, one dict per trade:
                - "ticker"          (str):   GPW ticker symbol
                - "entry_date"      (str):   Position open date "YYYY-MM-DD"
                - "exit_date"       (str):   Position close date "YYYY-MM-DD"
                - "entry_price"     (float): Open price in PLN
                - "exit_price"      (float): Close price in PLN
                - "shares"          (float): Number of shares held
                - "gross_pnl"       (float): P&L before transaction costs in PLN
                - "net_pnl"         (float): P&L after transaction costs in PLN
                - "holding_period"  (int):   Calendar days from entry to exit
                - "return_pct"      (float): Net return as percentage (5.2 = 5.2%)
                - "forced_exit"     (bool):  True if position was force-closed at end of
                                             backtest (no STRONG_SELL signal), False otherwise

        Example:
            --> strategy = TTVMStrategy(tickers=["KGHM", "PKO"], start_date="2020-01-01")
            --> strategy.load_data()
            --> strategy.generate_signals()
            --> results = strategy.run_backtest()
            --> print(f"Final equity: {results['final_equity']:.2f} PLN")
            Final equity: 12500.00 PLN
            --> print(f"Total return: {results['total_return']:.2%}")
            Total return: 25.00%
            --> print(f"Sharpe ratio: {results['sharpe_ratio']:.2f}")
            Sharpe ratio: 1.35
        """
        if not self.daily_dataframes:
            logging.error(
                f" ❌ {basename(__file__)} --- No signals generated. Call generate_signals() first!"
            )
            return dict(), []

        logging.info(f" ✅ {basename(__file__)} --- Starting backtest...")

        # Initialize backtest state
        cash = self.backtest_capital
        open_positions: dict[str, dict] = dict()  # {ticker: {entry_price, entry_date, shares}}
        trades_log: list[dict] = []
        equity_curve: list[dict] = []

        # Sort dates chronologically — signals from day T are acted on day T+1,
        # so we keep track of the previous day's signals throughout the loop.
        dates = sorted(self.daily_dataframes.keys())
        date_timestamps: dict[str, pd.Timestamp] = {date: pd.Timestamp(date) for date in dates}
        previous_daily_data: pd.DataFrame | None = None

        # Cache strategy parameters as locals
        position_fraction = self.position_fraction
        max_single_position_pct = self.max_single_position_pct
        max_total_daily_exposure = self.max_total_daily_exposure
        min_position_size = self.min_position_size

        for date in dates:
            daily_data = self.daily_dataframes[date]

            # ----------------------------------------------------------------
            # Step 1: SELL — close positions that had STRONG_SELL on day T-1
            # We trade at today's (T) open price using yesterday's (T-1) signal.
            # ----------------------------------------------------------------
            if previous_daily_data is not None:
                for ticker in list(open_positions.keys()):
                    if ticker not in previous_daily_data.index:
                        continue  # No data for this ticker yesterday
                    previous_signal = previous_daily_data.at[ticker, "signal"]

                    # Only STRONG_SELL triggers an exit — BUY/SELL are visual hints only
                    if previous_signal != SIGNAL_STRONG_SELL:
                        continue

                    if ticker not in daily_data.index:
                        continue  # No trading data for this ticker today

                    # Sell at today's open (T+1 execution of T signal)
                    exit_price = daily_data.at[ticker, "open"]
                    position = open_positions[ticker]
                    entry_price = position["entry_price"]
                    entry_date = position["entry_date"]
                    shares = position["shares"]

                    gross_value = shares * exit_price
                    entry_value = shares * entry_price
                    gross_pnl = gross_value - entry_value

                    # Transaction costs for sell side only (buy cost already deducted at entry)
                    sell_cost = gross_value * self._ticker_transaction_cost[ticker]["transaction_cost"]
                    net_pnl = gross_pnl - sell_cost
                    cash += gross_value - sell_cost

                    holding_period = (date_timestamps[date] - position["entry_timestamp"]).days
                    trades_log.append({
                        "ticker": ticker,
                        "entry_date": entry_date,
                        "exit_date": date,
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "shares": shares,
                        "gross_pnl": gross_pnl,
                        "net_pnl": net_pnl,
                        "holding_period": holding_period,
                        "return_pct": (net_pnl / entry_value) * 100
                    })

                    # del is used here instead of pop() intentionally:
                    # - pop(ticker) would require handling the returned value or using pop(ticker, None)
                    # - del is more explicit — we have already confirmed the key exists
                    #   (via the loop over list(open_positions.keys())), so KeyError is impossible
                    # - del communicates clearly "remove this entry", not "retrieve and remove"
                    del open_positions[ticker]

            # ----------------------------------------------------------------
            # Step 2: BUY — open positions that had STRONG_BUY on day T-1
            # We trade at today's (T) open price using yesterday's (T-1) signal.
            # ----------------------------------------------------------------
            if previous_daily_data is not None:
                # Only STRONG_BUY opens a new position — BUY is a visual hint only
                strong_buy_signals = previous_daily_data[previous_daily_data["signal"] == SIGNAL_STRONG_BUY]

                # Count actionable signals: exclude tickers we already hold
                # (re-entry into an open position makes no sense and would double exposure)
                actionable_signals = strong_buy_signals[~strong_buy_signals.index.isin(open_positions.keys())]
                buy_signal_count = len(actionable_signals)

                if buy_signal_count > 0:
                    # Dynamic position sizing with daily exposure cap:
                    # Step 1: Calculate base budget per signal
                    per_signal_budget = cash * position_fraction

                    # Step 2: Cap — single position cannot exceed max_single_position_pct of cash
                    max_position_cap = cash * max_single_position_pct
                    if per_signal_budget > max_position_cap:
                        logging.warning(
                            f" ⚠️ {date} --- Per-signal budget "
                            f"{cash * position_fraction:.0f} PLN exceeds single position cap "
                            f"{max_position_cap:.0f} PLN ({max_single_position_pct:.0%} of cash). Capped."
                        )
                        per_signal_budget = max_position_cap

                    # Step 3: Check total daily exposure and scale down if needed
                    total_budget_today = per_signal_budget * buy_signal_count
                    max_daily_budget = cash * max_total_daily_exposure

                    if total_budget_today > max_daily_budget:
                        per_signal_budget = max_daily_budget / buy_signal_count
                        logging.warning(
                            f" ⚠️ {date} --- Daily exposure limit: {buy_signal_count} signals × "
                            f"{cash * position_fraction:.0f} PLN = {total_budget_today:.0f} PLN total. "
                            f"Exceeds limit {max_daily_budget:.0f} PLN ({max_total_daily_exposure:.0%}). "
                            f"Scaling down to {per_signal_budget:.0f} PLN per signal."
                        )

                    # If even the scaled budget is too small to justify commission, skip the day
                    if per_signal_budget < min_position_size:
                        logging.warning(
                            f" ⚠️ {basename(__file__)} --- Per-signal budget too small on {date}: "
                            f"{per_signal_budget:.2f} PLN < min {min_position_size:.2f} PLN "
                            f"({buy_signal_count} signals, cash={cash:.2f} PLN). "
                            f"Skipping all buy signals for today."
                        )
                    else:
                        # Pre-fetch timestamp for this date (used for all BUY entries today)
                        date_timestamp = date_timestamps[date]

                        for ticker in actionable_signals.index:
                            # Guard: skip if cash dropped below budget mid-loop
                            # (can happen after several purchases within the same day)
                            if cash < per_signal_budget:
                                logging.warning(
                                    f" ⚠️ {basename(__file__)} --- Insufficient cash on {date}: "
                                    f"{cash:.2f} < {per_signal_budget:.2f} PLN. "
                                    f"Skipping remaining buy signals."
                                )
                                break

                            if ticker not in daily_data.index:
                                continue  # No trading data for this ticker today

                            # Buy at today's open (T+1 execution of T signal)
                            entry_price = daily_data.at[ticker, "open"]
                            buy_cost = per_signal_budget * self._ticker_transaction_cost[ticker]["transaction_cost"]
                            net_position_value = per_signal_budget - buy_cost
                            shares = net_position_value / entry_price

                            cash -= per_signal_budget

                            open_positions[ticker] = {
                                "entry_price": entry_price,
                                "entry_date": date,
                                "shares": shares,
                                "entry_timestamp": date_timestamp
                            }

            # ----------------------------------------------------------------
            # Step 3: Update equity curve
            # Equity = cash + mark-to-market value of all open positions
            # ----------------------------------------------------------------
            positions_value = sum(
                position["shares"] * daily_data.at[ticker, "close"]
                for ticker, position in open_positions.items()
                if ticker in daily_data.index
            )

            equity = cash + positions_value

            equity_curve.append({
                "date": date,
                "equity": equity,
                "cash": cash,
                "positions_value": positions_value,
                "positions_amount": len(open_positions)
            })

            # Advance the sliding window: today becomes yesterday for the next iteration
            previous_daily_data = daily_data

        # Calculate backtest metrics
        results = self._calculate_metrics(equity_curve, trades_log)

        self._equity_curve = equity_curve

        logging.info(
            f" ✅ {basename(__file__)} --- Backtest completed: "
            f"Final equity = {results['final_equity']:.2f} PLN, "
            f"Total return = {results['total_return']:.2%}, "
            f"Sharpe = {results['sharpe_ratio']:.2f}"
        )

        return results, trades_log

    def run_full_analysis(
            self,
            save_charts: bool = True,
            caller_file: str = __file__
    ) -> tuple[dict[str, float], list[dict]]:
        """
        Executes backtest, prints diagnostic report, and generates all strategy charts.

        Orchestrates the full analysis pipeline in three steps:
          1. run_backtest()          — computes metrics and trades log
          2. print_diagnostic_report — prints per-ticker P&L, survivorship bias,
                                       and trade distribution to console
          3. chart_handler           — generates all 6 strategy charts

        Charts are saved to results/ next to caller_file when save_charts=True,
        or displayed interactively when save_charts=False.

        Requires load_data() and generate_signals() to be called first.

        Args:
            save_charts (bool): If True, saves all charts as HTML/PNG files to
                                [caller_dir]/results/ and does not open them.
                                If False, chart functions are still called but
                                figures are not displayed — use this mode when
                                chart_handler saves files internally regardless.
                                Default True.
            caller_file (str): Path of the calling script (__file__). Determines
                               where results/ is created. Pass __file__ from your
                               notebook or script to save files next to it.
                               Default __file__ (strategy.py location).

        Returns:
            tuple[dict[str, float], list[dict]]: Same as run_backtest() —
                metrics dict and trades log — so the result can be used downstream
                without re-running the backtest.

        Example:
            --> strategy.load_data()
            --> strategy.generate_signals()
            --> metrics, trades_log = strategy.run_full_analysis(caller_file=__file__)
            --> print(f"Sharpe: {metrics['sharpe_ratio']:.2f}")
        """
        # ------------------------------------------------------------------ #
        # Step 1 — Backtest
        # ------------------------------------------------------------------ #
        results, trades_log = self.run_backtest()

        if not results:
            logging.error(
                f" ❌ {basename(__file__)} --- run_backtest() returned empty results. "
                f"Aborting analysis."
            )
            return results, trades_log

        # ------------------------------------------------------------------ #
        # Step 2 — Diagnostic report
        # ------------------------------------------------------------------ #
        print_diagnostic_report(trades_log, self.tickers, results)

        # ------------------------------------------------------------------ #
        # Step 3 — Charts
        # ------------------------------------------------------------------ #
        if not self._equity_curve:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- equity_curve is empty. "
                f"Skipping chart generation."
            )
            return results, trades_log

        equity_dataframe = pd.DataFrame(self._equity_curve)
        equity_dataframe["date"] = pd.to_datetime(equity_dataframe["date"])
        equity_dataframe["daily_return"] = equity_dataframe["equity"].pct_change()

        # Download WIG20 benchmark once — outside lambdas to avoid repeated network calls
        wig20_dataframe = download_yfinance_gpw(tickers=["ETFBW20TR"], start=self.start_date)["ETFBW20TR"]

        ### Equity Curve
        try:
            chart_handler.plot_equity_curve(
                equity_df=equity_dataframe,
                wig20_df=None if wig20_dataframe is None else wig20_dataframe,
                initial_capital=self.backtest_capital,
                save_to_file=save_charts,
                caller_file=caller_file
            )
        except Exception as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Chart generation failed: {error}"
            )

        ### Drawdown Chart
        try:
            chart_handler.plot_drawdown_chart(
                equity_df=equity_dataframe,
                save_to_file=save_charts,
                caller_file=caller_file
            )
        except Exception as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Chart generation failed: {error}"
            )

        ### Monthly Returns Heatmap
        try:
            monthly_returns: pd.DataFrame = results["monthly_returns"]
            chart_handler.plot_monthly_returns_heatmap(
                monthly_returns=monthly_returns,
                save_to_file=save_charts,
                caller_file=caller_file
            )
        except Exception as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Chart generation failed: {error}"
            )

        ### Returns Distribution
        try:
            chart_handler.plot_returns_distribution(
                equity_df=equity_dataframe,
                save_to_file=save_charts,
                caller_file=caller_file
            )
        except Exception as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Chart generation failed: {error}"
            )

        ### Rolling Sharpe / Sortino Ratio
        try:
            chart_handler.plot_rolling_sharpe_sortino(
                equity_df=equity_dataframe,
                save_to_file=save_charts,
                caller_file=caller_file
            )
        except Exception as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Chart generation failed: {error}"
            )

        ### Underwater Plot
        try:
            chart_handler.plot_underwater(
                equity_df=equity_dataframe,
                save_to_file=save_charts,
                caller_file=caller_file
            )
        except Exception as error:
            logging.error(
                f" ❌ {basename(__file__)} --- Chart generation failed: {error}"
            )

        return results, trades_log

    def _calculate_metrics(
            self,
            equity_curve: list[dict],
            trades_log: list[dict]
    ) -> dict[str, float | pd.Series | None]:
        """
        Orchestrates all metric calculations and returns a unified results dictionary.

        Acts as a thin wrapper that delegates each metric to a dedicated metric_handler method.
        This keeps individual calculations isolated, testable, and reusable outside the class
        without instantiation.

        total_trades and avg_holding_period are computed inline — they are trivial
        one-liners that do not warrant a dedicated helper method.

        Args:
            equity_curve (list[dict]): List of daily equity snapshots produced by
                                       run_backtest(). Required keys per entry:
                                       "date", "equity", "cash", "positions_value".
            trades_log (list[dict]): List of completed round-trip trades produced by
                                     run_backtest(). Required keys per entry:
                                     "ticker", "entry_date", "exit_date", "entry_price",
                                     "exit_price", "net_pnl", "holding_period".

        Returns:
            dict[str, float | pd.Series | None]: All backtest metrics.
                                                  Returns empty dict on bad input.
                                                  "rolling_sharpe" is a pd.Series indexed by date.
                                                  "correlation_wig20" and "underwater" are None
                                                  until their implementations are completed.

        Example:
            --> metrics = strategy._calculate_metrics(equity_curve, trades_log)
            --> print(f"Sharpe: {metrics['sharpe_ratio']:.2f}")
            Sharpe: 1.35
            --> print(f"Win rate: {metrics['win_rate']:.2%}")
            Win rate: 58.00%
        """
        if not equity_curve:
            logging.error(f" ❌ {basename(__file__)} --- Empty equity curve!")
            return dict()

        equity_dataframe = pd.DataFrame(equity_curve)
        equity_dataframe["date"] = pd.to_datetime(equity_dataframe["date"])
        equity_dataframe = equity_dataframe.sort_values("date").reset_index(drop=True)
        equity_dataframe["daily_return"] = equity_dataframe["equity"].pct_change()

        trades_dataframe = pd.DataFrame(trades_log) if trades_log else pd.DataFrame()

        final_equity = equity_dataframe["equity"].iloc[-1]
        total_return = (final_equity - self.backtest_capital) / self.backtest_capital
        cagr = metrics_handler.calculate_cagr(equity_dataframe, self.backtest_capital)
        max_drawdown = metrics_handler.calculate_max_drawdown(equity_dataframe["equity"])

        return {
            # --- Return metrics ---
            "final_equity": final_equity,
            "total_return": total_return,
            "cagr": cagr,
            "monthly_returns": metrics_handler.calculate_monthly_returns(equity_dataframe),
            # "correlation_wig20": metrics_handler.calculate_correlation_wig20(equity_dataframe, self.start_date, self.backtest_capital),

            # --- Risk metrics ---
            "max_drawdown": max_drawdown,
            "max_drawdown_duration": metrics_handler.calculate_max_drawdown_duration(equity_dataframe),
            "calmar_ratio": metrics_handler.calculate_calmar_ratio(cagr, max_drawdown),
            "volatility": metrics_handler.calculate_volatility(equity_dataframe["daily_return"]),
            "underwater": metrics_handler.calculate_underwater(equity_dataframe),

            # --- Trade quality metrics ---
            "win_rate": metrics_handler.calculate_win_rate(trades_dataframe),
            "profit_factor": metrics_handler.calculate_profit_factor(trades_dataframe),
            "avg_win_loss": metrics_handler.calculate_avg_win_loss(trades_dataframe),
            "expectancy": metrics_handler.calculate_expectancy(trades_dataframe),
            "max_consecutive_losses": metrics_handler.calculate_max_consecutive_losses(trades_dataframe),
            "total_trades": len(trades_dataframe) if not trades_dataframe.empty else 0,
            "avg_holding_period": trades_dataframe["holding_period"].mean() if not trades_dataframe.empty else 0.0,

            # --- Risk-adjusted metrics ---
            "sharpe_ratio": metrics_handler.calculate_sharpe_ratio(equity_dataframe["daily_return"]),
            "sortino_ratio": metrics_handler.calculate_sortino_ratio(equity_dataframe["daily_return"]),
            "rolling_sharpe": metrics_handler.calculate_rolling_sharpe(equity_dataframe),
        }

    @staticmethod
    def _calculate_transaction_cost(avg_volume: float, avg_close: float) -> float:
        """
        Calculates total transaction cost for one side of trade (buy OR sell).

        Transaction costs depend on liquidity tier:
        - High tier (WIG20): commission 0.19% + spread 0.1% + slippage 0.03% = 0.32%
        - Medium tier (mWIG40): commission 0.19% + spread 0.35% + slippage 0.08% = 0.62%
        - Low tier (sWIG80): commission 0.19% + spread 0.5% + slippage 0.1% = 0.79%

        Liquidity tier is determined by average volume:
        - High: volume > 100 000 shares/day (typical WIG20)
        - Medium: volume 50 000 - 100 000 shares/day (typical mWIG40)
        - Low: volume 10 000 - 50 000 shares/day (typical sWIG80)

        Args:
            avg_volume (float):
            avg_close (float):

        Returns:
            float: Total transaction cost in PLN for one side (buy or sell).

        Example:
        """
        commission_rate = 0.0019  # 0.19% broker commission

        # Price-based tiers (for stocks <20 PLN)
        if avg_close < 5.0:
            # Penny stocks: spread 10%, slippage 5%
            spread_rate = 0.10
            slippage_rate = 0.05
        elif avg_close < 10.0:
            # Low-price stocks: spread 5%, slippage 2%
            spread_rate = 0.05
            slippage_rate = 0.02
        elif avg_close < 15.0:
            # Mid-price stocks (10-15 PLN): spread 2%, slippage 1%
            spread_rate = 0.02
            slippage_rate = 0.01
        elif avg_close < 20.0:
            # Higher-price stocks (15-20 PLN): spread 1.5%, slippage 0.8%
            spread_rate = 0.015
            slippage_rate = 0.008
        # Volume-based tiers (for stocks >=20 PLN)
        elif avg_volume > 100000:
            # High liquidity (WIG20)
            spread_rate = 0.001    # 0.1%
            slippage_rate = 0.0003 # 0.03%
        elif avg_volume > 50000:
            # Medium liquidity (mWIG40)
            spread_rate = 0.0035   # 0.35%
            slippage_rate = 0.0008 # 0.08%
        else:
            # Low liquidity (sWIG80)
            spread_rate = 0.005    # 0.5%
            slippage_rate = 0.001  # 0.1%

        return commission_rate + spread_rate + slippage_rate

########################################################################################################################
########################################              EXAMPLE USAGE                #####################################
########################################################################################################################


if __name__ == "__main__":
    """
    TTVM Mean-Reversion Strategy — Production Parameters
    Validated 2020-2025 backtest + walk-forward analysis

    Performance (full period 2020-2025):
    - CAGR: 69.97%
    - Sharpe: 4.71
    - Max DD: 5.12%
    - Win rate: 86%
    - Avg net P&L: 254.75 PLN/trade
    - Total trades: 1066
    - Edge ratio: 25.5×

    Walk-forward validation:
    - Train CAGR (2020-2022): 66.74%
    - Test CAGR (2023-2025): 70.56%
    - Degradation: -5.7% (performance improvement OOS)

    Universe: 27 GPW tickers
    Expected live performance (conservative estimate, 30% degradation):
    - CAGR: 45-55%
    - Sharpe: 3.2-3.8
    - Avg P&L: 150-180 PLN/trade
    - Max DD: 8-12%
    """

    # logging.basicConfig(level=logging.CRITICAL + 1)
    logging.basicConfig(level=logging.INFO)

    strategy = TTVMStrategy(
        tickers=None,  # Load all from stocks.yaml, filter below
        start_date="2020-01-01",
        backtest_capital=10000.0,
        position_fraction=0.15,  # 15% per signal
        max_single_position_pct=0.20,  # Max 20% per position
        max_total_daily_exposure=0.40,  # Max 40% total daily exposure
        min_position_size=500.0,  # Min 500 PLN per trade
        min_volume=100000,  # Min 10k shares/day volume
        min_avg_close=20,  # Min 20 PLN average price # BEST 18.5
        max_single_day_return=0.5,  # Max 20% single-day return (CRITICAL) # BEST 0.85
        ttvm_params=TTVMParameters()  # Default TTVM parameters
    )

    strategy.load_data(force_download=False)
    strategy.generate_signals()
    strategy.run_full_analysis(save_charts=False)
    # for ticker, dataframe in strategy.dataframes.items():
    #     print(ticker)
    #     print(f"avg_volume = {dataframe["volume"].mean()}")
    #     print(f"min_volume = {dataframe["volume"].min()}")
    #     print(f"avg_close = {dataframe["close"].mean()}")
    #     print(f"min_close = {dataframe["close"].min()}")

    # strategy.generate_signals()
    # strategy.plot_strategy_chart("XTB", save_to_file=False).show()

    # print(sorted(strategy.dataframes.keys()))
    # print(strategy.dataframes["CDR"]["close"].mean())
    # print(sorted(strategy.dataframes.keys()))
    # strategy.run_full_analysis(save_charts=False)

    # all_ttvm_dataframes = strategy.ttvm_dataframes.copy()
    # all_daily_dataframes = strategy.daily_dataframes.copy()
    #
    # results_list = []
    # i = 0
    # for min_avg_close in range(1, 51):
    #     for max_daily_return in range(5, 205, 5):
    #         i += 1
    #         print(f"Iteracja {i}")
    #         # Filtruj ttvm_dataframes według aktualnych parametrów
    #         filtered_ttvm = {
    #             ticker: dataframe
    #             for ticker, dataframe in all_ttvm_dataframes.items()
    #             if (
    #                 dataframe["close"].mean() >= min_avg_close
    #                 and dataframe["close"].pct_change().abs().max() <= max_daily_return / 100
    #             )
    #         }
    #
    #         # Przebuduj daily_dataframes tylko z przefiltrowanych tickerów
    #         valid_tickers = set(filtered_ttvm.keys())
    #         filtered_daily = {
    #             date: daily_df.loc[daily_df.index.isin(valid_tickers)]
    #             for date, daily_df in all_daily_dataframes.items()
    #         }
    #         # Usuń dni gdzie nie ma żadnych tickerów po filtrowaniu
    #         filtered_daily = {
    #             date: df for date, df in filtered_daily.items() if not df.empty
    #         }
    #
    #         # Podstaw przefiltrowane dane i uruchom backtest
    #         strategy.ttvm_dataframes = filtered_ttvm
    #         strategy.daily_dataframes = filtered_daily
    #
    #         results, _ = strategy.run_backtest()
    #
    #         if results:
    #             results_list.append({
    #                 "min_avg_close": min_avg_close,
    #                 "max_daily_return": max_daily_return / 100,
    #                 "cagr": results.get("cagr", 0),
    #                 "sharpe": results.get("sharpe_ratio", 0),
    #                 "max_drawdown": results.get("max_drawdown", 0),
    #                 "calmar": results.get("calmar_ratio", 0),
    #                 "final_equity": results.get("final_equity")
    #             })
    #
    # df = pd.DataFrame(results_list)
    # df.to_csv(r"results_grid_search.csv")