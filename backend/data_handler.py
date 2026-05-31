import logging
import pandas as pd

from concurrent.futures import ThreadPoolExecutor
from os.path import basename
from typing import Any, Optional, Hashable


########################################################################################################################
########################################          VALIDATION HELPERS          ##########################################
########################################################################################################################


def validate_date_format(date_string: str) -> bool:
    """
    Validates that a date string is in the correct format (YYYY-MM-DD) and is a valid date.

    This function ensures that the date string can be parsed and is not from the future,
    which would indicate an error in the data or user input. Uses logging instead of
    raising exceptions for consistency with other functions in this module.

    Args:
        date_string (str): The date string to validate in format 'YYYY-MM-DD'.

    Returns:
        bool: True if date is valid, False otherwise.

    Example:
        --> _validate_date_format("2024-01-15")  # Returns True
        --> _validate_date_format("2024-99-99")  # Returns False, logs error
        --> _validate_date_format("2030-01-01")  # Returns False, logs error (future date)
    """
    try:
        parsed_date = pd.to_datetime(date_string)
    except (ValueError, TypeError) as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Invalid date format: '{date_string}'. "
            f"Expected format: 'YYYY-MM-DD'. Error: {e}"
        )
        return False

    # Check if date is not from the future (with 1 day tolerance for timezone issues)
    today = pd.Timestamp.now().normalize()
    if parsed_date > today + pd.Timedelta(days=1):
        logging.error(
            f" ❌ {basename(__file__)} --- Date '{date_string}' is from the future. "
            f"Today is {today.strftime('%Y-%m-%d')}"
        )
        return False

    return True


def _validate_dataframe_has_date_column(dataframe: pd.DataFrame, ticker: str = "unknown") -> bool:
    """
    Validates that a DataFrame has a 'date' column.

    Uses logging instead of raising exceptions for consistency with other functions in this module.

    Args:
        dataframe (pd.DataFrame): The DataFrame to validate.
        ticker (str): The ticker name for error messages (optional).

    Returns:
        bool: True if 'date' column exists, False otherwise.
    """
    if "date" not in dataframe.columns:
        logging.error(
            f" ❌ {basename(__file__)} --- DataFrame for ticker '{ticker}' does not contain a 'date' column. "
            f"Available columns: {list(dataframe.columns)}"
        )
        return False
    return True


########################################################################################################################
########################################           DATAFRAME CONVERT          ##########################################
########################################################################################################################


def _dataframe_convert(dataframe: Optional[pd.DataFrame]) -> Optional[list[dict[Hashable, Any]]]:
    """
    Helper function to convert a DataFrame to a list of dictionaries (records).

    This conversion is useful for JSON serialization or storing DataFrames in a format
    that can be easily written to files or transmitted over networks.

    Example output: [{column: value}, {column: value}, ...]

    Args:
        dataframe (Optional[pd.DataFrame]): The DataFrame to convert.

    Returns:
        Optional[list[dict[Hashable, Any]]]: The converted list of records or None if the input is None.
    """
    if dataframe is None:
        logging.error(f" ❌ {basename(__file__)} --- DataFrame cannot be None!")
        return None
    return dataframe.to_dict("records")


def dataframe_convert(
        dataframes: dict[str, pd.DataFrame],
        max_workers: int = 10,
        use_threading: bool = True
) -> dict[str, Optional[list[dict[Hashable, Any]]]]:
    """
    Converts a dictionary of DataFrames to a dictionary of lists of records.

    This function can optionally use threading for parallel conversion. However, note that
    for small datasets or CPU-bound operations like .to_dict(), threading may not provide
    a performance benefit due to Python's GIL (Global Interpreter Lock).

    Performance Note:
        - For small datasets (<100 DataFrames with <10k rows each): use_threading=False may be faster
        - For large datasets: use_threading=True can provide ~20-30% speedup
        - Always benchmark with your specific data size!

    Args:
        dataframes (dict[str, pd.DataFrame]): A dictionary mapping ticker names to DataFrames.
        max_workers (int): The maximum number of threads to use (only used if use_threading=True).
        use_threading (bool): Whether to use ThreadPoolExecutor. Default True.

    Returns:
        dict[str, Optional[list[dict[Hashable, Any]]]]: A dictionary mapping ticker names to lists of records.

    Example:
        --> dfs = {'KGHM': df1, 'PKO': df2}
        --> converted = dataframe_convert(dfs)
        --> converted['KGHM'][0]  # First row as dict
        {'date': '2024-01-01', 'open': 100.5, 'close': 102.3, ...}
    """
    if not use_threading:
        return {ticker: _dataframe_convert(dataframe) for ticker, dataframe in dataframes.items()}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        converted_dataframes = executor.map(_dataframe_convert, dataframes.values())

    return dict(zip(dataframes.keys(), converted_dataframes))


########################################################################################################################
########################################          DATAFRAME RETRIEVE          ##########################################
########################################################################################################################


def _dataframe_retrieve(dataframe_records: Optional[list[dict[str, Any]]]) -> Optional[pd.DataFrame]:
    """
    Helper function to convert a list of dictionaries (records) to a DataFrame.

    This function also handles datetime conversion for the 'date' column if present,
    ensuring proper data types for downstream analysis.

    Args:
        dataframe_records (Optional[list[dict[str, Any]]]): A list of records to convert.

    Returns:
        Optional[pd.DataFrame]: The converted DataFrame or None if the input is None.
    """
    if dataframe_records is None:
        logging.error(f" ❌ {basename(__file__)} --- DataFrame records cannot be None!")
        return None

    dataframe = pd.DataFrame.from_records(dataframe_records)

    if "date" in dataframe.columns:
        dataframe["date"] = pd.to_datetime(dataframe["date"])

    return dataframe


def dataframe_retrieve(
        dataframes: dict[str, Optional[list[dict[str, Any]]]],
        max_workers: int = 10,
        use_threading: bool = True
) -> dict[str, Optional[pd.DataFrame]]:
    """
    Converts a dictionary of lists of records to a dictionary of DataFrames.

    This is the inverse operation of dataframe_convert(), useful for loading data
    from JSON files or other serialized formats back into pandas DataFrames.

    Performance Note:
        - Same as dataframe_convert() - threading may not help for small datasets
        - Benchmark with your data to decide if use_threading should be True

    Args:
        dataframes (dict[str, Optional[list[dict[str, Any]]]]): A dictionary mapping ticker names to lists of records.
        max_workers (int): The maximum number of threads to use (only used if use_threading=True).
        use_threading (bool): Whether to use ThreadPoolExecutor. Default True.

    Returns:
        dict[str, Optional[pd.DataFrame]]: A dictionary mapping ticker names to DataFrames.

    Example:
        --> records = {'KGHM': [{'date': '2024-01-01', 'close': 100.5}]}
        --> dfs = dataframe_retrieve(records)
        --> type(dfs['KGHM'])
        <class 'pandas.core.frame.DataFrame'>
    """
    if not use_threading:
        # Sequential retrieval
        return {ticker: _dataframe_retrieve(records) for ticker, records in dataframes.items()}

    # Parallel retrieval using threads
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        retrieved_dataframes = executor.map(_dataframe_retrieve, dataframes.values())

    return dict(zip(dataframes.keys(), retrieved_dataframes))


########################################################################################################################
########################################           DATAFRAME UPDATE           ##########################################
########################################################################################################################


def _dataframe_update(dataframe: Optional[pd.DataFrame], update_value: pd.Series) -> None:
    """
    Helper function to update the last row of a DataFrame with new values.

    This is typically used for updating today's OHLCV data with the latest intraday values
    from the market. The function modifies the DataFrame in-place.

    Important: This function updates columns 1 onwards (skipping column 0, typically 'date').

    Args:
        dataframe (Optional[pd.DataFrame]): The DataFrame to update.
        update_value (pd.Series): A Series containing the new values for the last row (excluding date).

    Returns:
        None: The DataFrame is modified in-place.

    Example:
        --> df = pd.DataFrame({'date': ['2024-01-01'], 'open': [100], 'close': [105]})
        --> update = pd.Series([101, 106])  # new open, close
        --> _dataframe_update(df, update)
        --> df.iloc[-1, 1:]  # open=101, close=106
    """
    if dataframe is None:
        logging.error(f" ❌ {basename(__file__)} --- DataFrame cannot be None!")
        return

    if dataframe.empty:
        logging.error(f" ❌ {basename(__file__)} --- DataFrame is empty, cannot update last row!")
        return

    # Update all columns except the first one (typically 'date')
    dataframe.iloc[-1, 1:] = update_value


def dataframe_update(dataframes: dict[str, pd.DataFrame], update_dataframe: pd.DataFrame) -> None:
    """
    Updates the last row of each DataFrame in a dictionary with values from another DataFrame.

    This function is typically used to update historical data with the latest daily values
    fetched from an exchange. The update_dataframe should have tickers as index and the
    new OHLCV values as columns.

    If some tickers are missing in the update_dataframe, they are skipped with a warning
    rather than causing the entire operation to fail. This makes the function more robust
    for production use where partial data updates are common.

    Args:
        dataframes (dict[str, pd.DataFrame]): A dictionary of DataFrames to update (will be modified in-place).
        update_dataframe (pd.DataFrame): A DataFrame containing the update values.
                                         The index of this DataFrame should match the keys
                                         of the `dataframes` dictionary.

    Returns:
        None: DataFrames are modified in-place. Missing tickers are logged as warnings and skipped.

    Example:
        --> dfs = {'KGHM': df1, 'PKO': df2, 'CDR': df3}
        --> updates = pd.DataFrame(
        ...     {'open': [100, 200], 'close': [105, 210]},
        ...     index=['KGHM', 'PKO']
        ... )  # Note: CDR is missing
        --> dataframe_update(dfs, updates)
        --> # df1 and df2 are updated, df3 remains unchanged, warning is logged for CDR
    """
    tickers = list(dataframes.keys())

    # Check which tickers are missing in update_dataframe
    missing_tickers = set(tickers) - set(update_dataframe.index)
    if missing_tickers:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- The following tickers are missing in update_dataframe and will be skipped: "
            f"{missing_tickers}"
        )

    # Update only tickers that exist in update_dataframe
    available_tickers = [t for t in tickers if t in update_dataframe.index]

    if not available_tickers:
        logging.error(
            f" ❌ {basename(__file__)} --- No matching tickers found between dataframes dict and update_dataframe. "
            f"No updates performed."
        )
        return

    try:
        update_values = update_dataframe.loc[available_tickers].values
        for ticker, update_value in zip(available_tickers, update_values):
            _dataframe_update(dataframes[ticker], update_value)

        logging.info(
            f" ✅ {basename(__file__)} --- Successfully updated {len(available_tickers)} tickers. "
            f"Skipped {len(missing_tickers)} tickers."
        )
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- Unexpected error during dataframe update: {e}")


########################################################################################################################
########################################         DATAFRAMES BY DATE           ##########################################
########################################################################################################################


def get_dataframes_by_date(dataframes: dict[str, pd.DataFrame], start_date: str) -> dict[str, pd.DataFrame]:
    """
    Groups DataFrames by date and filters data after a specified start date.

    This function is essential for backtesting as it allows you to retrieve all tickers' data
    for a specific date. It concatenates all ticker DataFrames, filters by date, and returns
    a dictionary where each key is a date (as string) and the value is a DataFrame containing
    all tickers' data for that specific date.

    The output structure makes it easy to iterate through trading days and see what data
    was available for all instruments on each day.

    Invalid dataframes (missing 'date' column) are automatically skipped with a warning,
    allowing the function to process remaining valid data.

    Args:
        dataframes (dict[str, pd.DataFrame]): Dictionary mapping ticker symbols to their DataFrames.
                                              Each DataFrame must have a 'date' column.
        start_date (str): Start date in format 'YYYY-MM-DD'. Only data after this date is included.

    Returns:
        dict[str, pd.DataFrame]: Dictionary mapping date strings (YYYY-MM-DD) to DataFrames.
                                 Each DataFrame contains multi-ticker data for that specific date.
                                 Returns empty dict if start_date is invalid or no valid data found.

    Example:
        --> dfs = {'KGHM': df1, 'PKO': df2}  # Each has 'date', 'open', 'close', etc.
        --> by_date = get_dataframes_by_date(dfs, '2024-01-01')
        --> by_date['2024-01-15']
           ticker  open  high   low  close  volume
        0   KGHM  100    105    98    103    50000
        1    PKO   50     52    49     51    30000

        --> # Now you can iterate through each trading day:
        --> for date_str, daily_data in by_date.items():
        ...     # Process all tickers for this date
        ...     signals = calculate_signals(daily_data)
    """
    if not validate_date_format(start_date):
        logging.error(
            f" ❌ {basename(__file__)} --- Cannot proceed with invalid start_date: '{start_date}'. "
            f"Returning empty dictionary."
        )
        return {}

    valid_dataframes = {}
    for ticker, df in dataframes.items():
        if df is None:
            logging.warning(f" ⚠️ {basename(__file__)} --- DataFrame for ticker '{ticker}' is None. Skipping.")
            continue
        if df.empty:
            logging.warning(f" ⚠️ {basename(__file__)} --- DataFrame for ticker '{ticker}' is empty. Skipping.")
            continue
        if not _validate_dataframe_has_date_column(df, ticker):
            logging.warning(f" ⚠️ {basename(__file__)} --- Skipping ticker '{ticker}' due to missing 'date' column.")
            continue
        valid_dataframes[ticker] = df

    if not valid_dataframes:
        logging.error(
            f" ❌ {basename(__file__)} --- No valid DataFrames to process. "
            f"All DataFrames were None, empty, or missing 'date' column."
        )
        return {}

    all_dataframes = pd.concat(valid_dataframes, names=["ticker"]).reset_index()

    if not pd.api.types.is_datetime64_any_dtype(all_dataframes["date"]):
        all_dataframes["date"] = pd.to_datetime(all_dataframes["date"])

    date_filter = all_dataframes["date"] > start_date
    all_dataframes = all_dataframes.loc[date_filter, :]

    if all_dataframes.empty:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- No data found after start_date '{start_date}'. "
            f"Check if your data actually contains dates after this. Processed {len(valid_dataframes)} tickers."
        )
        return {}

    all_dataframes_grouped = all_dataframes.groupby("date")

    dataframes_by_date = {
        date.strftime("%Y-%m-%d"): group.drop(columns=["date", "level_1"]).reset_index(drop=True).set_index("ticker")
        for date, group in all_dataframes_grouped
    }

    logging.info(
        f" ✅ {basename(__file__)} --- Successfully grouped {len(valid_dataframes)} tickers into "
        f"{len(dataframes_by_date)} trading days (from {start_date} onwards)."
    )

    return dataframes_by_date


if __name__ == "__main__":
    pass