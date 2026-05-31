import logging
import yaml

from os.path import basename
from pathlib import Path


class ProjectPaths:
    """
    Manages all project-related file paths.

    This class provides centralized access to various directories and files used throughout
    the trading application. All paths are computed relative to the current file's location,
    making the application portable across different systems.

    The directory structure is assumed to be:
        market_trading/                    # Root folder (_ROOT_FOLDER_PATH)
        ├── backend/                       # Backend folder (_BACKEND_FOLDER_PATH)
        │   ├── chart_handler.py
        │   ├── chart_utils.py
        │   ├── data_handler.py
        │   ├── diagnostics_handler.py
        │   ├── download_handler.py
        │   ├── file_handler.py
        │   ├── indicator_handler.py
        │   ├── metrics_handler.py
        │   └── namespace.py               # This file
        ├── config/                        # Config folder (YAML and JSON configuration files)
        │   ├── stocks.yaml
        │   └── init.json
        ├── data/                          # Data folder (CSV files for ticker historical data)
        ├── jupyter_notebooks/             # Jupyter notebooks for exploration and visualization
        ├── logs/                          # Logs folder (application log files)
        ├── src/                           # Source folder (additional scripts and utilities)
        └── strategies/                    # Strategies folder (Python, Markdown and JSON strategy files)

    Path Resolution Logic:
        _CURRENT_FILE_PATH   = Path(__file__).resolve()      # .../market_trading/backend/namespace.py
        _BACKEND_FOLDER_PATH = _CURRENT_FILE_PATH.parent     # .../market_trading/backend
        _ROOT_FOLDER_PATH    = _BACKEND_FOLDER_PATH.parent   # .../market_trading

    All methods are classmethods, so no instantiation is needed.

    Example:
        --> from backend.namespace import ProjectPaths
        --> data_path = ProjectPaths.get_data_path()
        --> print(data_path)
        .../market_trading/data

        --> root = ProjectPaths.get_root_path()
        --> print(root)
        .../market_trading
    """

    _CURRENT_FILE_PATH: Path = Path(__file__).resolve()
    _BACKEND_FOLDER_PATH: Path = _CURRENT_FILE_PATH.parent
    _ROOT_FOLDER_PATH: Path = _BACKEND_FOLDER_PATH.parent
    _CONFIG_FOLDER_PATH: Path = _ROOT_FOLDER_PATH / "config"
    _DATA_FOLDER_PATH: Path = _ROOT_FOLDER_PATH / "data"
    _JUPYTER_NOTEBOOKS_FOLDER_PATH: Path = _ROOT_FOLDER_PATH / "jupyter_notebooks"
    _LOG_FOLDER_PATH: Path = _ROOT_FOLDER_PATH / "logs"
    _SRC_FOLDER_PATH: Path = _ROOT_FOLDER_PATH / "src"
    _STRATEGIES_FOLDER_PATH: Path = _ROOT_FOLDER_PATH / "strategies"
    _INIT_FILE_PATH: Path = _CONFIG_FOLDER_PATH / "init.json"
    _STOCKS_FILE_PATH: Path = _CONFIG_FOLDER_PATH / "stocks.yaml"

    @classmethod
    def get_backend_path(cls) -> Path:
        """
        Returns the path to the backend directory.

        The backend directory contains all core application modules including
        data handlers, downloaders, indicators, and this namespace file.

        Returns:
            Path: Absolute path to the backend folder.

        Example:
            --> ProjectPaths.get_backend_path()
            PosixPath('/home/user/market_trading/backend')
        """
        return cls._BACKEND_FOLDER_PATH

    @classmethod
    def get_config_path(cls) -> Path:
        """
        Returns the path to the config directory.

        The config directory contains all project configuration files:
        - stocks.yaml: list of companies, ETFs and default strategy parameters
        - init.json:   cache of ticker symbols and company names (auto-generated)

        Returns:
            Path: Absolute path to the config folder.

        Example:
            --> ProjectPaths.get_config_path()
            PosixPath('/home/user/market_trading/config')
        """
        return cls._CONFIG_FOLDER_PATH

    @classmethod
    def get_data_path(cls) -> Path:
        """
        Returns the path to the data directory.

        The data directory stores all ticker CSV files downloaded from stooq.pl.
        Each ticker has its own CSV file named '{ticker}.csv' containing OHLCV data.

        Returns:
            Path: Absolute path to the data folder.

        Example:
            --> ProjectPaths.get_data_path()
            PosixPath('/home/user/market_trading/data')
        """
        return cls._DATA_FOLDER_PATH

    @classmethod
    def get_init_file_path(cls) -> Path:
        """
        Returns the path to the init.json configuration file.

        The init.json file stores metadata about the last data download session.
        Currently it contains a single key: 'last_update' with a date string.

        Expected file structure:
            {
                "last_update": "2024-02-14"
            }

        Ticker symbols and company names are no longer stored here —
        they are read directly from config/stocks.yaml by TickerSymbols.

        Returns:
            Path: Absolute path to the init.json file.

        Example:
            --> ProjectPaths.get_init_file_path()
            PosixPath('/home/user/market_trading/config/init.json')
        """
        return cls._INIT_FILE_PATH

    @classmethod
    def get_jupyter_notebooks_path(cls) -> Path:
        """
        Returns the path to the jupyter_notebooks directory.

        The jupyter_notebooks directory contains .ipynb notebooks used for
        exploratory data analysis, strategy visualization, and backtesting reports.

        Returns:
            Path: Absolute path to the jupyter_notebooks folder.

        Example:
            --> ProjectPaths.get_jupyter_notebooks_path()
            PosixPath('/home/user/market_trading/jupyter_notebooks')
        """
        return cls._JUPYTER_NOTEBOOKS_FOLDER_PATH

    @classmethod
    def get_logs_path(cls) -> Path:
        """
        Returns the path to the logs directory.

        The logs directory stores application log files for debugging and monitoring.
        Logs are typically organized by date or component.

        Returns:
            Path: Absolute path to the logs folder.

        Example:
            --> ProjectPaths.get_logs_path()
            PosixPath('/home/user/market_trading/logs')
        """
        return cls._LOG_FOLDER_PATH

    @classmethod
    def get_root_path(cls) -> Path:
        """
        Returns the path to the project root directory.

        The root directory is the top-level directory containing all project folders
        (backend, config, data, jupyter_notebooks, logs, src, strategies).

        Returns:
            Path: Absolute path to the project root folder.

        Example:
            --> ProjectPaths.get_root_path()
            PosixPath('/home/user/market_trading')
        """
        return cls._ROOT_FOLDER_PATH

    @classmethod
    def get_src_path(cls) -> Path:
        """
        Returns the path to the source code directory.

        The src directory contains additional scripts, utilities, or experimental code
        that is not part of the core application backend.

        Returns:
            Path: Absolute path to the src folder.

        Example:
            --> ProjectPaths.get_src_path()
            PosixPath('/home/user/market_trading/src')
        """
        return cls._SRC_FOLDER_PATH

    @classmethod
    def get_stocks_file_path(cls) -> Path:
        """
        Returns the path to the stocks.yaml configuration file.

        The stocks.yaml file contains:
        - List of tracked companies and ETFs (GPW ticker symbols)
        - Default strategy parameters per instrument group
        - Liquidity thresholds and trading session settings

        Returns:
            Path: Absolute path to the stocks.yaml file.

        Example:
            --> ProjectPaths.get_stocks_file_path()
            PosixPath('/home/user/market_trading/config/stocks.yaml')
        """
        return cls._STOCKS_FILE_PATH

    @classmethod
    def get_strategies_path(cls) -> Path:
        """
        Returns the path to the strategies directory.

        The strategies directory contains Markdown and JSON files with trading strategy
        definitions, parameters, and backtest results. Examples:
        - selected_strategies.json: user-chosen active strategies
        - standard_strategies.json: default/template strategy definitions

        Returns:
            Path: Absolute path to the strategies folder.

        Example:
            --> ProjectPaths.get_strategies_path()
            PosixPath('/home/user/market_trading/strategies')
        """
        return cls._STRATEGIES_FOLDER_PATH

    @classmethod
    def ensure_directories_exist(cls) -> None:
        """
        Creates all required directories if they don't exist.

        This helper method ensures that all necessary directories exist before
        the application tries to write to them. Should be called once at application startup.
        The backend directory is assumed to exist (since this file is in backend/).

        Example:
            --> ProjectPaths.ensure_directories_exist()
            --> # All required directories are now guaranteed to exist
        """
        cls._CONFIG_FOLDER_PATH.mkdir(parents=True, exist_ok=True)
        cls._DATA_FOLDER_PATH.mkdir(parents=True, exist_ok=True)
        cls._JUPYTER_NOTEBOOKS_FOLDER_PATH.mkdir(parents=True, exist_ok=True)
        cls._LOG_FOLDER_PATH.mkdir(parents=True, exist_ok=True)
        cls._SRC_FOLDER_PATH.mkdir(parents=True, exist_ok=True)
        cls._STRATEGIES_FOLDER_PATH.mkdir(parents=True, exist_ok=True)

        logging.info(
            f" ✅ {basename(__file__)} --- Ensured directories exist: "
            f"config={cls._CONFIG_FOLDER_PATH.exists()}, "
            f"data={cls._DATA_FOLDER_PATH.exists()}, "
            f"jupyter_notebooks={cls._JUPYTER_NOTEBOOKS_FOLDER_PATH.exists()}, "
            f"logs={cls._LOG_FOLDER_PATH.exists()}, "
            f"src={cls._SRC_FOLDER_PATH.exists()}, "
            f"strategies={cls._STRATEGIES_FOLDER_PATH.exists()}"
        )


def _read_stocks_yaml(stocks_file_path: Path) -> list[dict]:
    """
    Private helper that reads the gpw_stocks list directly from stocks.yaml.

    This function exists to break the circular import between namespace.py and
    file_handler.py. namespace.py sits at the bottom of the dependency layer and
    cannot import file_handler — so this minimal reader handles only what
    TickerSymbols needs, without duplicating file_handler's public API.

    Args:
        stocks_file_path (Path): Absolute path to the stocks.yaml file.

    Returns:
        list[dict]: List of stock entry dicts from the 'gpw_stocks' key,
                    e.g. [{'symbol': 'PKN', 'name': 'ORLEN ...', 'sector': 'energia'}, ...].
                    Returns an empty list if the file is missing, empty, or malformed.

    Example:
        --> entries = _read_stocks_yaml(ProjectPaths.get_stocks_file_path())
        --> entries[0]
        {'symbol': 'PKN', 'name': 'ORLEN SPÓŁKA AKCYJNA', 'sector': 'energia'}
    """
    try:
        with open(stocks_file_path, "r", encoding="utf-8") as file:
            content = yaml.safe_load(file)

        if not content or "gpw_stocks" not in content:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- stocks.yaml is empty or missing "
                f"'gpw_stocks' key: {stocks_file_path}"
            )
            return []

        return content["gpw_stocks"]

    except FileNotFoundError:
        logging.error(
            f" ❌ {basename(__file__)} --- stocks.yaml not found at {stocks_file_path}. "
            f"Ensure the file exists before running the application."
        )
        return []
    except yaml.YAMLError as e:
        logging.error(
            f" ❌ {basename(__file__)} --- YAML parsing error in {stocks_file_path}: {e}"
        )
        return []
    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error reading stocks.yaml: {e}"
        )
        return []


class TickerSymbols:
    """
    Manages ticker symbols and company names for the Polish stock market (GPW).

    Ticker data is loaded directly from config/stocks.yaml on initialization.
    The class provides read-only access to symbols, names, sectors, and mappings
    between them. No network calls or caching are performed — stocks.yaml is the
    single source of truth.

    Attributes:
        _STOCKS (list[dict]): Raw list of stock entries from stocks.yaml.
                              Each entry has at minimum 'symbol' and 'name' keys;
                              'sector' is optional.

    Example:
        --> ts = TickerSymbols()
        --> tickers = ts.get_tickers()
        --> names = ts.get_ticker_names()
        --> print(f"Found {len(tickers)} tickers")
        Found 432 tickers
    """

    def __init__(self) -> None:
        """
        Initializes the TickerSymbols instance by loading data from stocks.yaml.

        Reads the 'gpw_stocks' list from config/stocks.yaml via the private
        _read_stocks_yaml() helper. On any failure (file missing, YAML error,
        empty content), initializes with an empty list and logs the error.

        Example:
            --> ts = TickerSymbols()
            INFO: namespace.py --- Loaded 432 tickers from stocks.yaml.
        """
        stocks_file_path = ProjectPaths.get_stocks_file_path()
        self._STOCKS: list[dict] = _read_stocks_yaml(stocks_file_path)

        if self._STOCKS:
            logging.info(
                f" ✅ {basename(__file__)} --- Loaded {len(self._STOCKS)} tickers from stocks.yaml."
            )
        else:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- TickerSymbols initialized with empty stock list."
            )

    def get_tickers(self) -> list[str]:
        """
        Returns the list of ticker symbols.

        Ticker symbols are short codes used to identify companies on GPW,
        e.g., 'KGHM', 'PKO', 'CDR'. These are used to download price data from
        stooq.pl (no suffix) or yfinance (with '.WA' suffix added by callers).

        Returns:
            list[str]: List of ticker symbols from the Polish stock market (GPW).
                       Empty list if stocks.yaml was missing or malformed.

        Example:
            --> ts = TickerSymbols()
            --> tickers = ts.get_tickers()
            --> print(tickers[:3])
            ['PKN', 'CDR', 'KGHM']
        """
        return [entry["symbol"] for entry in self._STOCKS]

    def get_ticker_names(self) -> list[str]:
        """
        Returns the list of company names corresponding to ticker symbols.

        Company names are the full official names as defined in stocks.yaml,
        e.g., 'ORLEN SPÓŁKA AKCYJNA', 'CD PROJEKT SPÓŁKA AKCYJNA'.
        The order matches the ticker list returned by get_tickers().

        Returns:
            list[str]: List of company names in the same order as tickers.
                       Empty list if stocks.yaml was missing or malformed.

        Example:
            --> ts = TickerSymbols()
            --> names = ts.get_ticker_names()
            --> print(names[:2])
            ['ORLEN SPÓŁKA AKCYJNA', 'CD PROJEKT SPÓŁKA AKCYJNA']
        """
        return [entry["name"] for entry in self._STOCKS]

    def get_ticker_count(self) -> int:
        """
        Returns the total number of tickers available.

        Returns:
            int: Number of ticker symbols loaded from stocks.yaml.
                 Returns 0 if stocks.yaml was missing or malformed.

        Example:
            --> ts = TickerSymbols()
            --> count = ts.get_ticker_count()
            --> print(f"Loaded {count} companies")
            Loaded 432 companies
        """
        return len(self._STOCKS)

    def get_ticker_name_mapping(self) -> dict[str, str]:
        """
        Returns a dictionary mapping ticker symbols to company names.

        Useful for displaying human-readable company names in reports or UIs
        when only a ticker symbol is available.

        Returns:
            dict[str, str]: Dictionary where keys are ticker symbols and values are company names.
                            Empty dict if stocks.yaml was missing or malformed.

        Example:
            --> ts = TickerSymbols()
            --> mapping = ts.get_ticker_name_mapping()
            --> print(mapping['PKN'])
            ORLEN SPÓŁKA AKCYJNA
        """
        return {entry["symbol"]: entry["name"] for entry in self._STOCKS}

    def get_ticker_sector_mapping(self) -> dict[str, str]:
        """
        Returns a dictionary mapping ticker symbols to their sector tags.

        Only entries that have a 'sector' key in stocks.yaml are included.
        Tickers without a sector definition are silently skipped.

        Returns:
            dict[str, str]: Dictionary where keys are ticker symbols and values are sector tags.
                            Empty dict if no entries have sector defined.

        Example:
            --> ts = TickerSymbols()
            --> sectors = ts.get_ticker_sector_mapping()
            --> print(sectors['PKN'])
            energia
            --> print(sectors['CDR'])
            gaming
        """
        return {
            entry["symbol"]: entry["sector"]
            for entry in self._STOCKS
            if "sector" in entry
        }


if __name__ == "__main__":
    pass