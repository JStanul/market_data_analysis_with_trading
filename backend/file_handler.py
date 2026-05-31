import json
import logging
import pandas as pd
import yaml

from concurrent.futures import ThreadPoolExecutor
from os.path import basename
from pathlib import Path
from typing import Any, Optional

from backend.namespace import ProjectPaths

_data_path: Path = ProjectPaths.get_data_path()
_init_file_path: Path = ProjectPaths.get_init_file_path()
_strategies_folder: Path = ProjectPaths.get_strategies_path()
_stocks_file_path: Path = ProjectPaths.get_stocks_file_path()


########################################################################################################################
########################################           GENERATE PATH              ##########################################
########################################################################################################################


def _generate_path(ticker: str) -> Path:
    """
    Helper function to generate the absolute path for a ticker's CSV file.

    Args:
        ticker (str): The ticker symbol.

    Returns:
        Path: The absolute path to the CSV file.

    Example:
        --> _generate_path('KGHM')
        PosixPath('.../app/data/KGHM.csv')
    """
    return _data_path / f"{ticker}.csv"


########################################################################################################################
########################################                 READ                 ##########################################
########################################################################################################################


def _read(ticker: str) -> Optional[pd.DataFrame]:
    """
    Helper function to read a single ticker's DataFrame from a .csv file.

    Args:
        ticker (str): The ticker symbol to read.

    Returns:
        Optional[pd.DataFrame]: The DataFrame with the ticker data, or None if an error occurs.
    """
    file_path = _generate_path(ticker)
    try:
        dataframe = pd.read_csv(file_path, header=0, names=["date", "open", "high", "low", "close", "volume"])

        if dataframe.empty:
            logging.warning(f" ⚠️ {basename(__file__)} --- CSV file for {ticker} is empty: {file_path}")
            return None

        return dataframe

    except FileNotFoundError:
        logging.warning(f" ⚠️ {basename(__file__)} --- File not found for {ticker}: {file_path}")
        return None
    except pd.errors.EmptyDataError:
        logging.warning(f" ⚠️ {basename(__file__)} --- CSV file for {ticker} does not contain any data: {file_path}")
        return None
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- Unexpected error during reading {ticker}: {e}")
        return None


def read(tickers: list[str], max_workers: int = 10) -> dict[str, Optional[pd.DataFrame]]:
    """
    Reads stock data from CSV files concurrently.

    Args:
        tickers (list[str]): A list of ticker symbols to read.
        max_workers (int): The maximum number of threads to use.

    Returns:
        dict[str, Optional[pd.DataFrame]]: A dictionary mapping tickers to DataFrames.
                                           If a file is not found or is empty, the value will be None.

    Example:
        --> from file_handler import read
        --> tickers = ['KGHM', 'PKO', 'CDR']
        --> dataframes = read(tickers)
        --> print(dataframes['KGHM'].head())
    """
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        dataframes = executor.map(_read, tickers)

    return dict(zip(tickers, dataframes))


########################################################################################################################
########################################                 WRITE                ##########################################
########################################################################################################################


def _write(ticker: str, ticker_dataframe: pd.DataFrame) -> bool:
    """
    Helper function to write a single ticker's DataFrame to a .csv file.

    Args:
        ticker (str): The ticker symbol (used for the filename).
        ticker_dataframe (pd.DataFrame): The DataFrame to save.

    Returns:
        bool: True on success, False on failure.
    """
    path = _generate_path(ticker)
    try:
        ticker_dataframe.to_csv(path, index=False)
        return True
    except IOError as e:
        logging.error(f" ❌ {basename(__file__)} --- I/O Error during saving {ticker} to {path}: {e}")
        return False
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- Unexpected error during saving {ticker}: {e}")
        return False


def write(tickers_data: dict[str, pd.DataFrame], max_workers: int = 10) -> None:
    """
    Saves stock data to CSV files concurrently.

    Args:
        tickers_data (dict[str, pd.DataFrame]): A dictionary mapping ticker symbols to their DataFrames.
        max_workers (int): The maximum number of threads to use.

    Example:
        --> from file_handler import write
        --> dataframes = {'KGHM': df1, 'PKO': df2}
        --> write(dataframes)
    """
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        executor.map(_write, tickers_data.keys(), tickers_data.values())


########################################################################################################################
########################################               INIT FILE              ##########################################
########################################################################################################################


def read_init_file() -> dict[str, Any]:
    """
    Reads the init.json file and returns its content as a dictionary.

    The init.json file stores project metadata (e.g. last update timestamps).
    Its structure is open-ended — any key-value pairs written by write_init_file()
    will be returned as-is:
        {
            "key": "value",
            ...
        }

    Returns:
        dict[str, Any]: The content of the init.json file as a dictionary.
                        Returns an empty dictionary if the file is not found or is corrupt.

    Example:
        --> from file_handler import read_init_file
        --> metadata = read_init_file()
        --> print(metadata.get("data_last_download", "never"))
        2024-02-14 10:00:00
    """
    try:
        with open(_init_file_path, 'r', encoding="utf-8") as file:
            init_values = json.load(file)
            logging.info(f" ✅ {basename(__file__)} --- Successfully read init file from {_init_file_path}")
            return init_values
    except FileNotFoundError:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- INIT file {_init_file_path} does not exist! "
            f"Returning empty dictionary."
        )
        return dict()
    except json.JSONDecodeError as e:
        logging.error(
            f" ❌ {basename(__file__)} --- JSON decoding error in {_init_file_path}. "
            f"File might be corrupted! Error: {e}. Returning empty dictionary."
        )
        return dict()
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- Unexpected error when reading init file: {e}")
        return dict()


def write_init_file(content: dict[str, Any]) -> None:
    """
    Writes content to the init.json file, overwriting any existing data.

    Used to persist project metadata. The structure is open-ended — pass any
    dictionary of key-value pairs:
        {
            "key": "value",
            ...
        }

    Args:
        content (dict[str, Any]): The dictionary to write. Any JSON-serializable
                                  key-value pairs are accepted.

    Example:
        --> from file_handler import write_init_file
        --> write_init_file({
        ...     "stocks_file_last_update": "2024-02-14 10:00:00",
        ...     "data_last_download": "2024-02-14 10:00:00"
        ... })
    """
    try:
        with open(_init_file_path, 'w', encoding="utf-8") as file:
            json.dump(content, file, indent=4, ensure_ascii=False)
        logging.info(f" ✅ {basename(__file__)} --- Successfully wrote init file to {_init_file_path}")
    except IOError as e:
        logging.error(f" ❌ {basename(__file__)} --- I/O Error during saving to {_init_file_path}: {e}")
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- Unexpected error when writing init file: {e}")


########################################################################################################################
########################################             STOCKS FILE              ##########################################
########################################################################################################################


def read_stocks_file() -> dict[str, Any]:
    """
    Reads the stocks.yaml file and returns its content.

    The stocks.yaml file is the central registry of GPW-listed companies.
    It stores ticker symbols, full company names, and optional sector tags.

    Expected file structure:
        gpw_stocks:
          - symbol: "PKN"
            name: "ORLEN SPÓŁKA AKCYJNA"
            sector: "energia"
          - symbol: "CDR"
            name: "CD PROJEKT SPÓŁKA AKCYJNA"
            sector: "gaming"

    The 'sector' field is optional — entries without it are valid.
    Symbols do not carry the '.WA' suffix; it is added by download functions when needed.

    Returns:
        dict[str, Any]: The full content of stocks.yaml as a dictionary.
                        Returns an empty dictionary if the file is not found or is corrupt.

    Example:
        --> from file_handler import read_stocks_file
        --> stocks = read_stocks_file()
        --> gpw_stocks = stocks.get("gpw_stocks", [])
        --> print(gpw_stocks[0])
        {'symbol': 'PKN', 'name': 'ORLEN SPÓŁKA AKCYJNA', 'sector': 'energia'}
    """
    try:
        with open(_stocks_file_path, 'r', encoding="utf-8") as file:
            stocks = yaml.safe_load(file)

        if stocks is None:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- Stocks file {_stocks_file_path} is empty! "
                f"Returning empty dictionary."
            )
            return dict()

        logging.info(f" ✅ {basename(__file__)} --- Successfully read stocks file from {_stocks_file_path}")
        return stocks

    except FileNotFoundError:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- Stocks file {_stocks_file_path} does not exist! "
            f"Returning empty dictionary."
        )
        return dict()
    except yaml.YAMLError as e:
        logging.error(
            f" ❌ {basename(__file__)} --- YAML parsing error in {_stocks_file_path}. "
            f"File might be corrupted! Error: {e}. Returning empty dictionary."
        )
        return dict()
    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error when reading stocks file: {e}"
        )
        return dict()


def write_stocks_file(content: dict[str, Any]) -> None:
    """
    Writes content to the stocks.yaml file.

    Overwrites the existing stocks.yaml with the provided dictionary.
    The dictionary must follow the project schema with a 'gpw_stocks' key
    containing a list of stock entries. Each entry requires 'symbol' and 'name';
    'sector' is optional.

    Symbols must not carry the '.WA' suffix — it is added by download functions when needed.

    Args:
        content (dict[str, Any]): Dictionary to write. Must contain 'gpw_stocks' key with
                                  a list of dicts, each having 'symbol' and 'name' fields.
                                  Example structure:
                                  {
                                      "gpw_stocks": [
                                          {"symbol": "PKN", "name": "ORLEN SPÓŁKA AKCYJNA", "sector": "energia"},
                                          {"symbol": "CDR", "name": "CD PROJEKT SPÓŁKA AKCYJNA"}
                                      ]
                                  }

    Example:
        --> from file_handler import write_stocks_file
        --> stocks = {
        ...     "gpw_stocks": [
        ...         {"symbol": "PKN", "name": "ORLEN SPÓŁKA AKCYJNA", "sector": "energia"},
        ...         {"symbol": "CDR", "name": "CD PROJEKT SPÓŁKA AKCYJNA", "sector": "gaming"}
        ...     ]
        ... }
        --> write_stocks_file(stocks)
    """
    try:
        with open(_stocks_file_path, 'w', encoding="utf-8") as file:
            yaml.dump(content, file, allow_unicode=True, default_flow_style=False, sort_keys=False)
        logging.info(f" ✅ {basename(__file__)} --- Successfully wrote stocks file to {_stocks_file_path}")
    except IOError as e:
        logging.error(
            f" ❌ {basename(__file__)} --- I/O Error during saving to {_stocks_file_path}: {e}"
        )
    except yaml.YAMLError as e:
        logging.error(
            f" ❌ {basename(__file__)} --- YAML serialization error for stocks file: {e}"
        )
    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error when writing stocks file: {e}"
        )


########################################################################################################################
########################################            STRATEGIES FILE           ##########################################
########################################################################################################################


def read_strategies_file(filename: str) -> dict[str, Any]:
    """
    Reads a strategy JSON file from the strategies folder and returns its content.

    Strategy files contain trading strategy definitions, parameters, and settings.
    They are stored in the strategies folder (app/strategies/) and can be either:
    - 'standard_strategies.json' (default/template strategies)
    - 'selected_strategies.json' (user-chosen strategies)
    - Any other custom strategy file name

    Args:
        filename (str): Name of the strategy JSON file (e.g., 'standard_strategies.json').
                        The file should be located in the strategies folder.

    Returns:
        dict[str, Any]: The content of the strategy file as a dictionary.
                        Returns an empty dictionary if the file is not found or is corrupt.

    Example:
        --> from file_handler import read_strategies_file
        --> standard = read_strategies_file('standard_strategies.json')
        --> selected = read_strategies_file('selected_strategies.json')
        --> custom = read_strategies_file('my_custom_strategy.json')
        --> print(f"Loaded {len(standard)} strategies")
    """
    file_path = _strategies_folder / filename

    try:
        with open(file_path, 'r', encoding="utf-8") as file:
            strategies = json.load(file)
            logging.info(
                f" ✅ {basename(__file__)} --- Successfully read strategies from {filename}"
            )
            return strategies
    except FileNotFoundError:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- Strategies file {file_path} does not exist! "
            f"Returning empty dictionary."
        )
        return dict()
    except json.JSONDecodeError as e:
        logging.error(
            f" ❌ {basename(__file__)} --- JSON decoding error in {file_path}. "
            f"File might be corrupted! Error: {e}. Returning empty dictionary."
        )
        return dict()
    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error when reading strategies file '{filename}': {e}"
        )
        return dict()


def write_strategies_file(filename: str, content: str | dict[str, Any]) -> None:
    """
    Writes strategy content to a file in the strategies folder.

    This function allows you to save trading strategies, their parameters, and settings
    to a file. The file will be created in the strategies folder (app/strategies/).

    If content is a dictionary, it will be saved as JSON with proper formatting.
    If content is a string, it will be saved as plain text (e.g., Markdown).

    Args:
        filename (str): Name of the strategy file to create/overwrite.
                        Examples: 'standard_strategies.json', 'strategy_description.md'
        content (str | dict[str, Any]): String containing strategy description (for .md files) or
                                        dictionary content (for .json files). Dictionary should contain
                                        strategy definitions and parameters.

    Example:
        --> from file_handler import write_strategies_file

        --> # Save JSON strategy parameters
        --> strategies = {
        ...     "ttvm_basic": {
        ...         "name": "TTVM Basic Strategy",
        ...         "parameters": {"rsi_period": 14, "threshold": 0.5},
        ...         "enabled": True
        ...     }
        ... }
        --> write_strategies_file("my_strategies.json", strategies)
        INFO: file_handler.py --- Successfully wrote strategies to my_strategies.json

        --> # Save Markdown strategy description
        --> description = "# TTVM Strategy\n\nThis strategy uses the TTVM indicator..."
        --> write_strategies_file("ttvm_description.md", description)
        INFO: file_handler.py --- Successfully wrote strategies to ttvm_description.md
    """
    file_path = _strategies_folder / filename

    try:
        with open(file_path, 'w', encoding='utf-8') as file:
            if isinstance(content, dict):
                # Save as JSON with proper formatting
                json.dump(content, file, indent=4, ensure_ascii=False)
            elif isinstance(content, str):
                # Save as plain text (Markdown, etc.)
                file.write(content)
            else:
                logging.error(
                    f" ❌ {basename(__file__)} --- Invalid content type for '{filename}'. "
                    f"Expected str or dict, got {type(content).__name__}"
                )
                return

        logging.info(
            f" ✅ {basename(__file__)} --- Successfully wrote strategies to {filename}"
        )

    except IOError as e:
        logging.error(
            f" ❌ {basename(__file__)} --- I/O Error during saving to {file_path}: {e}"
        )
    except TypeError as e:
        logging.error(
            f" ❌ {basename(__file__)} --- JSON serialization error for '{filename}': {e}. "
            f"Check if dict content is JSON-serializable."
        )
    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error when writing strategies file '{filename}': {e}"
        )


if __name__ == "__main__":
    pass