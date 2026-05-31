import io
import logging
import time
import pandas as pd
import requests
import yfinance as yf

from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor
from os.path import basename
from typing import Optional


########################################################################################################################
###################################      CLEAN COLUMNS TO RETRIEVE FLOAT VALUE       ###################################
########################################################################################################################


def _clean_price_column(column: pd.Series) -> pd.Series:
    """
    Helper function to clean and convert a price column to a float.

    GPW returns prices as strings with spaces, commas and special characters. This function:
    1. Removes non-breaking spaces (\xa0) and regular spaces
    2. Replaces missing values ("-") with zeros
    3. Removes commas
    4. Converts to float and scales by dividing by prize_scale_factor that's equal to 10000.

    Args:
        column (pd.Series): The column containing price data as strings.

    Returns:
        pd.Series: The cleaned column with prices as floats in PLN.

    Example:
        --> raw = pd.Series(["604,0000", "-", "1 015,2500"])
        --> cleaned = _clean_price_column(raw)
        --> print(cleaned)
        [604.0, 0.0, 1015.25]
    """
    prize_scale_factor: float = 10000.0

    cleaned = (
        column.astype(str)
        .str.replace("-", "0", regex=False)
        .str.replace("\xa0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )
    return cleaned / prize_scale_factor


def _clean_volume_column(column: pd.Series) -> pd.Series:
    """
    Helper function to clean and convert a volume column to a float.

    GPW returns volumes as strings with spaces and special characters. This function:
    1. Removes non-breaking spaces (\xa0) and regular spaces
    2. Replaces missing values ("-") with zeros
    3. Converts to float

    Args:
        column (pd.Series): The column containing volume data as strings.

    Returns:
        pd.Series: The cleaned column with volumes as floats.

    Example:
        --> raw = pd.Series(["1 234 567", "-", "987 654"])
        --> cleaned = _clean_volume_column(raw)
        --> print(cleaned)
        [1234567.0, 0.0, 987654.0]
    """
    return (
        column.astype(str)
        .str.replace("-", "0", regex=False)
        .str.replace("\xa0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .astype(float)
    )


########################################################################################################################
########################################              HTTP REQUESTS                 ####################################
########################################################################################################################


_GPW_QUOTATIONS_URL: str = (
    "https://www.gpw.pl/ajaxindex.php"
    "?action=GPWQuotations&start=showTable&tab=all&lang=PL&type=&full=1&format=html&download_xls=1"
)

_GPW_COMPANY_INFO_URL: str = "https://www.gpw.pl/ajaxindex.php"

_GPW_HEADERS: dict[str, str] = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://www.gpw.pl/spolka",
}


def _get_stooq_response(ticker: str) -> requests.Response:
    """
    Helper function to perform an HTTP GET request to stooq.pl for a given ticker.

    Stooq.pl provides historical OHLCV data in CSV format at the URL:
    https://stooq.pl/q/d/l/?s={ticker}&i=d
    where 's' is the ticker symbol (lowercase) and 'i=d' means daily interval.

    Args:
        ticker (str): The ticker symbol (e.g. "KGHM"). Case-insensitive — converted to lowercase.

    Returns:
        requests.Response: The raw HTTP response object from stooq.pl.

    Example:
        --> response = _get_stooq_response("KGHM")
        --> print(response.status_code)
        200
    """

    url = f"https://stooq.pl/q/d/l/?s={ticker.lower()}&i=d"
    return requests.get(url, timeout=10)


def _get_gpw_quotations_response() -> requests.Response:
    """
    Helper function to perform an HTTP GET request to the GPW full quotations table.

    This endpoint returns an HTML table with all GPW-listed instruments and their
    current session data (prices, volume, ISIN codes, company names).
    Used by: download_dataframe_for_update(), _download_isin(),
             download_ticker_symbols().

    Returns:
        requests.Response: The raw HTTP response object from GPW.

    Example:
        --> response = _get_gpw_quotations_response()
        --> print(response.status_code)
        200
    """
    return requests.get(_GPW_QUOTATIONS_URL, timeout=10)


def _get_gpw_company_tab_response(
        isin: str,
        start: str,
        extra_params: Optional[dict[str, str]] = None
) -> requests.Response:
    """
    Helper function to perform an HTTP GET request to a GPW company detail tab endpoint.

    All GPW company detail tabs share the same base URL and differ only in the 'start'
    parameter. This helper centralizes that logic and is used by:
    - _get_gpw_company_info_response()   (start='infoTab')
    - _get_gpw_sector_response()         (start='indicatorsTab')
    - _get_gpw_financials_response()     (start='showNotoria')

    The 'time' parameter is a millisecond timestamp required by the GPW API
    to bypass server-side response caching.

    Args:
        isin (str): The ISIN code of the company (e.g. "PL11BTS00015").
        start (str): The tab identifier sent as the 'start' query parameter
                     (e.g. "infoTab", "indicatorsTab", "showNotoria").
        extra_params (Optional[dict[str, str]]): Additional query parameters merged
                                                 into the request (e.g. 'code', 'sektor'
                                                 required by the financials tab).

    Returns:
        requests.Response: The raw HTTP response object from GPW.

    Example:
        --> response = _get_gpw_company_tab_response("PL11BTS00015", "infoTab")
        --> print(response.status_code)
        200
    """
    params: dict[str, str | int] = {
        "action": "GPWListaSp",
        "start": start,
        "format": "html",
        "lang": "PL",
        "gls_isin": isin,
        "time": int(time.time() * 1000),
    }
    if extra_params:
        # extra_params may override base params (e.g. financials tab uses 'isin' instead of 'gls_isin')
        params.update(extra_params)
        if "isin" in extra_params:
            del params["gls_isin"]

    return requests.get(_GPW_COMPANY_INFO_URL, params=params, headers=_GPW_HEADERS, timeout=10)


def _parse_gpw_table(response: requests.Response) -> dict[str, str]:
    """
    Helper function to parse a GPW HTML response table in <th>key</th><td>value</td> format.

    Iterates over all <tr> rows in the response HTML, extracts text from <th> and <td>
    pairs, and returns them as a flat dictionary. Trailing colons are stripped from keys.
    Rows without both a <th> and a <td> are silently skipped.

    Args:
        response (requests.Response): An HTTP response object whose .text contains
                                      the HTML to parse.

    Returns:
        dict[str, str]: A flat dictionary mapping field names (from <th>) to their
                        values (from <td>). Empty dict if no valid rows are found.

    Example:
        --> response = _get_gpw_company_tab_response("PL11BTS00015", "infoTab")
        --> result = _parse_gpw_table(response)
        --> print(result["Nazwa pełna"])
        11 BIT STUDIOS SPÓŁKA AKCYJNA
    """
    soup = BeautifulSoup(response.text, "html.parser")

    result: dict[str, str] = {}
    for row in soup.find_all("tr"):
        header = row.find("th")
        cell = row.find("td")
        if header and cell:
            key = header.get_text(strip=True).rstrip(":")
            value = cell.get_text(strip=True)
            if key:
                result[key] = value

    return result


########################################################################################################################
########################################                  DOWNLOAD                  ####################################
########################################################################################################################


def _download(ticker: str) -> Optional[pd.DataFrame]:
    """
    Helper function to download historical data for a single ticker from stooq.pl.

    This function fetches OHLCV (Open, High, Low, Close, Volume) data for a given ticker
    from the stooq.pl website. The data is returned as a pandas DataFrame with columns:
    ['date', 'open', 'high', 'low', 'close', 'volume']

    Args:
        ticker (str): The ticker symbol to download.

    Returns:
        Optional[pd.DataFrame]: A DataFrame with the historical data, or None if an error occurs.

    Example:
        --> df = _download("KGHM")
        INFO: Successfully downloaded: KGHM
        --> print(df.head())
               date    open    high     low   close  volume
        0  2024-01-01  100.5  105.2   99.8  103.4   50000
    """
    try:
        response = _get_stooq_response(ticker)
        response.raise_for_status()

        if not response.text or "Brak danych" in response.text:
            logging.warning(f" ⚠️ {basename(__file__)} --- No data found for ticker: '{ticker}'!")
            return None

        dataframe = pd.read_csv(
            io.StringIO(response.text),
            header=0,
            names=["date", "open", "high", "low", "close", "volume"]
        )
        logging.info(f" ✅ {basename(__file__)} --- Successfully downloaded: {ticker}")
        return dataframe

    except requests.exceptions.HTTPError as e:
        logging.error(f" ❌ {basename(__file__)} --- HTTP error for {ticker} (e.g., 404 Not Found): {e}")
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f" ❌ {basename(__file__)} --- Network error for {ticker} (e.g., timeout): {e}")
        return None
    except pd.errors.EmptyDataError:
        logging.warning(f" ⚠️ {basename(__file__)} --- Empty data file (EmptyDataError) for: {ticker}")
        return None
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- An unexpected error occurred for {ticker}: {e}")
        return None


def download(tickers: list[str], max_workers: int = 10) -> dict[str, Optional[pd.DataFrame]]:
    """
    Downloads historical stock data for a list of tickers concurrently from stooq.pl.

    This function uses ThreadPoolExecutor to download multiple tickers in parallel,
    significantly speeding up the process when downloading many tickers. Each ticker's
    data is fetched by _download() and the results are combined into a dictionary.

    Args:
        tickers (list[str]): A list of ticker symbols.
        max_workers (int): The maximum number of threads to use. Default is 10.

    Returns:
        dict[str, Optional[pd.DataFrame]]: A dictionary where keys are ticker symbols and values
                                           are DataFrames. If a download fails for a ticker,
                                           the value will be None.

    Example:
        --> from download_handler import download
        --> tickers = ["KGHM", "PKO", "CDR"]
        --> dataframes = download(tickers)
        INFO: Successfully downloaded: KGHM
        INFO: Successfully downloaded: PKO
        INFO: Successfully downloaded: CDR
        --> print(dataframes["KGHM"].shape)
        (1500, 6)
    """
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        dataframes = executor.map(_download, tickers)

    return dict(zip(tickers, dataframes))


########################################################################################################################
########################################            DOWNLOAD FOR UPDATE             ####################################
########################################################################################################################


def download_dataframe_for_update(tickers: list[str]) -> pd.DataFrame:
    """
    Downloads the latest stock data from the GPW (Warsaw Stock Exchange) website.

    This function scrapes the current day's OHLCV data for all stocks listed on GPW.
    It's used to update historical data with today's trading session. The data is
    returned as a DataFrame with tickers as the index.

    Note: This function uses web scraping and may break if GPW changes their website structure.
    The column names use Polish characters which are preserved using UTF-8 encoding.

    Args:
        tickers (list[str]): A list of ticker symbols to retrieve data for.

    Returns:
        pd.DataFrame: A DataFrame containing the latest stock data, with tickers as the index.
                      Rows for tickers not found in the download will be filled with NaN.
                      Returns empty DataFrame with correct structure if download fails.

    Example:
        --> from download_handler import download_dataframe_for_update
        --> tickers = ["KGHM", "PKO", "CDR"]
        --> update_df = download_dataframe_for_update(tickers)
        --> print(update_df.loc["KGHM"])
        open      100.5
        high      105.2
        low        99.8
        close     103.4
        volume  50000.0
    """
    try:
        response = _get_gpw_quotations_response()
        response.raise_for_status()

        # Parse HTML table - GPW returns multi-index columns
        raw_dataframe = pd.read_html(io.StringIO(response.content.decode("utf-8")))[0]

        # Extract data using Polish column names
        # Note: Column structure is (outer_header, inner_header) tuples
        data = {
            "ticker": raw_dataframe[("Skrót", "Skrót")],
            "open": _clean_price_column(raw_dataframe[("Kurs otw.", "Kurs otw.")]),
            "high": _clean_price_column(raw_dataframe[("Kurs maks.", "Kurs maks.")]),
            "low": _clean_price_column(raw_dataframe[("Kurs min.", "Kurs min.")]),
            "close": _clean_price_column(raw_dataframe[("Kurs ost. trans. / zamk.", "Kurs ost. trans. / zamk.")]),
            "volume": _clean_volume_column(raw_dataframe[("Wol. obr. - skumul.", "Wol. obr. - skumul.")])
        }

        dataframe = pd.DataFrame(data)
        dataframe = dataframe.dropna(subset=["ticker"])
        dataframe = dataframe.set_index("ticker")

        # Using reindex here instead of loc to avoid KeyError when ticker is not found
        dataframe = dataframe.reindex(tickers)

        return dataframe

    except requests.exceptions.RequestException as e:
        logging.error(f" ❌ {basename(__file__)} --- Network error during data downloading: {e}")
        return pd.DataFrame(index=tickers, columns=["open", "high", "low", "close", "volume"])
    except (KeyError, IndexError, ValueError) as e:
        logging.error(f" ❌ {basename(__file__)} --- Data parsing error GPW: {e}")
        return pd.DataFrame(index=tickers, columns=["open", "high", "low", "close", "volume"])
    except UnicodeDecodeError as e:
        logging.error(f" ❌ {basename(__file__)} --- UTF-8 decoding error from GPW: {e}")
        return pd.DataFrame(index=tickers, columns=["open", "high", "low", "close", "volume"])
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- Unexpected error: {e}")
        return pd.DataFrame(index=tickers, columns=["open", "high", "low", "close", "volume"])


########################################################################################################################
########################################           DOWNLOAD COMPANY INFO            ####################################
########################################################################################################################


def _download_isin(ticker: str) -> Optional[str]:
    """
    Helper function to retrieve the ISIN code for a GPW-listed company by its ticker symbol.

    Downloads the full GPW quotations table (the same source used by
    download_dataframe_for_update()) and extracts the ISIN from the 'ISIN' column
    for the row matching the given ticker symbol ('Skrót' column).

    Args:
        ticker (str): GPW ticker symbol without the '.WA' suffix (e.g. "ALE", "PKO", "KGHM").

    Returns:
        Optional[str]: The ISIN code as a string (e.g. "LU2237380790"),
                       or None if the ticker was not found or an error occurred.

    Example:
        --> isin = _download_isin("ALE")
        --> print(isin)
        LU2237380790
    """
    try:
        response = _get_gpw_quotations_response()
        response.raise_for_status()

        raw_dataframe = pd.read_html(io.StringIO(response.content.decode("utf-8")))[0]

        ticker_column = raw_dataframe[("Skrót", "Skrót")]
        isin_column = raw_dataframe[("ISIN", "ISIN")]

        matching_rows = raw_dataframe[ticker_column == ticker]

        if matching_rows.empty:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- Ticker '{ticker}' not found in GPW quotations table."
            )
            return None

        isin = isin_column[matching_rows.index[0]]

        logging.info(f" ✅ {basename(__file__)} --- Found ISIN for '{ticker}': {isin}")
        return str(isin)

    except requests.exceptions.RequestException as e:
        logging.error(f" ❌ {basename(__file__)} --- Network error while fetching ISIN for '{ticker}': {e}")
        return None
    except (KeyError, IndexError) as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Parsing error: 'ISIN' column not found or table structure changed: {e}"
        )
        return None
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- Unexpected error while fetching ISIN for '{ticker}': {e}")
        return None


def download_company_info(ticker: str) -> Optional[dict[str, str]]:
    """
    Downloads basic company information from GPW for a given ticker symbol.

    Fetches data from the 'Profil' tab of the GPW company page. The returned
    dictionary keys are Polish field labels as provided by GPW.
    Empty string values are preserved — they indicate the field exists but
    has no data currently published by GPW.

    Note: This function depends on GPW's HTML structure and may break if GPW
    changes their website layout.

    Args:
        ticker (str): GPW ticker symbol without the '.WA' suffix (e.g. "11B", "PKO", "KGHM").

    Returns:
        Optional[dict[str, str]]: A dictionary mapping field names to their values.
                                  Example for 11bit Studios (ticker "11B"):
                                  {
                                      'Na giełdzie od':            '01.2011',
                                      'Liczba wyemitowanych akcji': '2 417 199',
                                      'Wartość rynkowa (mln zł)':  '333,57',
                                      'Nazwa':                     '11BIT',
                                      'Skrót':                     '11B',
                                      'Nazwa pełna':               '11 BIT STUDIOS SPÓŁKA AKCYJNA',
                                      'Adres siedziby':            'UL. BRZESKA 2  03-737  WARSZAWA',
                                      'Województwo':               'mazowieckie',
                                      'Prezes Zarządu':            'Przemysław Marszał',
                                      'Numer telefonu':            '(22) 250 29 10',
                                      'Numer faksu':               '(22) 2502931',
                                      'Strona www':                'www.11bitstudios.pl',
                                      'E-mail':                    'biuro@11bitstudios.com',
                                  }
                                  Returns None if the ISIN could not be found or
                                  the request failed.

    Example:
        --> from download_handler import download_company_info
        --> info = download_company_info("11B")
        --> print(info["Nazwa pełna"])
        11 BIT STUDIOS SPÓŁKA AKCYJNA
        --> print(info["Prezes Zarządu"])
        Przemysław Marszał
    """
    isin = _download_isin(ticker)
    if isin is None:
        return None

    try:
        response = _get_gpw_company_tab_response(isin, "infoTab")
        response.raise_for_status()

        company_info = _parse_gpw_table(response)

        if not company_info:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- No company info found for '{ticker}' (ISIN: {isin}). "
                f"GPW page may be empty or structure has changed."
            )
            return None

        logging.info(
            f" ✅ {basename(__file__)} --- Successfully downloaded company info for '{ticker}' "
            f"({len(company_info)} fields)."
        )
        return company_info

    except requests.exceptions.RequestException as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Network error while fetching company info for '{ticker}': {e}"
        )
        return None
    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error while fetching company info for '{ticker}': {e}"
        )
        return None


def download_company_sector(ticker: str) -> Optional[dict[str, str]]:
    """
    Downloads sector and market data for a GPW-listed company by its ticker symbol.

    Fetches data from the 'Wskaźniki' tab of the GPW company page.
    The key field for downstream use is 'Sektor' (e.g. 'Gry', 'Banki', 'Energia'),
    which is required as an input parameter for download_company_financials().

    Args:
        ticker (str): GPW ticker symbol without the '.WA' suffix (e.g. "11B", "PKO", "KGHM").

    Returns:
        Optional[dict[str, str]]: A dictionary mapping field names to their values.
                                  Example for 11bit Studios (ticker "11B"):
                                  {
                                      'ISIN':                       'PL11BTS00015',
                                      'Rynek/Segment':              'Podstawowy',
                                      'Sektor':                     'Gry',
                                      'Liczba wyemitowanych akcji': '2 417 199',
                                      'Wartość rynkowa (mln zł)':  '333,57',
                                      'Wartość księgowa (mln zł)': '251,45',
                                      'C/WK':                      '1,33',
                                      'C/Z':                       'x',
                                      'Stopa dywidendy (%)':       '---',
                                  }
                                  Returns None if the ISIN could not be found or
                                  the request failed.

    Example:
        --> from download_handler import download_company_sector
        --> sector_data = download_company_sector("11B")
        --> print(sector_data["Sektor"])
        Gry
        --> print(sector_data["Rynek/Segment"])
        Podstawowy
    """
    isin = _download_isin(ticker)
    if isin is None:
        return None

    try:
        response = _get_gpw_company_tab_response(isin, "indicatorsTab")
        response.raise_for_status()

        sector_data = _parse_gpw_table(response)

        if not sector_data:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- No sector data found for '{ticker}' (ISIN: {isin}). "
                f"GPW page may be empty or structure has changed."
            )
            return None

        logging.info(
            f" ✅ {basename(__file__)} --- Successfully downloaded sector data for '{ticker}' "
            f"({len(sector_data)} fields)."
        )
        return sector_data

    except requests.exceptions.RequestException as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Network error while fetching sector data for '{ticker}': {e}"
        )
        return None
    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error while fetching sector data for '{ticker}': {e}"
        )
        return None


def download_company_financials(ticker: str) -> Optional[dict[str, str]]:
    """
    Downloads financial data for a GPW-listed company.

    Fetches data from the 'Dane finansowe' tab of the GPW company page.
    Internally performs three HTTP requests in sequence:
    1. GPW quotations table → ISIN code
    2. Company info tab     → 'Skrót' field (full ticker name, e.g. "11BIT")
    3. Sector tab           → 'Sektor' field (e.g. "Gry")
    4. Financials tab       → financial data

    The 'Skrót' and 'Sektor' values are required by the GPW financials endpoint
    and are fetched automatically — no need to pass them manually.

    Financial values are expressed in thousands of PLN (tys. PLN) unless
    GPW states otherwise in the field label.

    Args:
        ticker (str): GPW ticker symbol without the '.WA' suffix (e.g. "11B", "PKO", "KGHM").

    Returns:
        Optional[dict[str, str]]: A dictionary mapping field names to their values.
                                  Example for 11bit Studios (ticker "11B"):
                                  {
                                      'Przychody ze sprzedaży':                              '101 310,40',
                                      'Zysk/strata ze sprzedaży':                            '32 569,26',
                                      'Zysk/strata z działalności operacyjnej':              '30 593,17',
                                      'Zysk/strata brutto':                                  '25 212,82',
                                      'zysk/strata netto udziałowców jednostki dominującej': '21 969,31',
                                      'Amortyzacja (noty)':                                  '24 083,83',
                                      'AKTYWA':                                              '282 018,46',
                                      'Aktywa trwałe':                                       '172 817,25',
                                      'Aktywa obrotowe':                                     '109 201,20',
                                      'Kapitał własny udziałowców podmiotu dominującego':    '251 448,33',
                                      'Zobowiązania długoterminowe':                         '5 041,33',
                                      'Zobowiązania krótkoterminowe':                        '25 528,80',
                                      'Przepływy operacyjne':                                '27 345,05',
                                      'Przepływy inwestycyjne':                              '-20 937,64',
                                      'Przepływy finansowe':                                 '-1 168,62',
                                      'Przepływy pieniężne netto':                           '5 238,79',
                                      'EBITDA':                                              '54 677,00',
                                  }
                                  Returns None if the ISIN could not be found, required
                                  intermediate data is missing, or the request failed.

    Example:
        --> from download_handler import download_company_financials
        --> financials = download_company_financials("11B")
        --> print(financials["EBITDA"])
        54 677,00
        --> print(financials["Przychody ze sprzedaży"])
        101 310,40
    """
    isin = _download_isin(ticker)
    if isin is None:
        return None

    try:
        info_response = _get_gpw_company_tab_response(isin, "infoTab")
        info_response.raise_for_status()
        company_info = _parse_gpw_table(info_response)

        sector_response = _get_gpw_company_tab_response(isin, "indicatorsTab")
        sector_response.raise_for_status()
        sector_data = _parse_gpw_table(sector_response)

        ticker_full_name = company_info.get("Skrót", "")
        sector = sector_data.get("Sektor", "")

        if not ticker_full_name or not sector:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- Missing 'Skrót' or 'Sektor' for '{ticker}' "
                f"(ISIN: {isin}) — cannot fetch financials."
            )
            return None

        extra_params = {
            "isin": isin,
            "code": ticker_full_name,
            "sektor": sector,
        }

        financials_response = _get_gpw_company_tab_response(isin, "showNotoria", extra_params)
        financials_response.raise_for_status()
        financials = _parse_gpw_table(financials_response)

        if not financials:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- No financial data found for '{ticker}' (ISIN: {isin}). "
                f"GPW page may be empty or structure has changed."
            )
            return None

        logging.info(
            f" ✅ {basename(__file__)} --- Successfully downloaded financial data for '{ticker}' "
            f"({len(financials)} fields)."
        )
        return financials

    except requests.exceptions.RequestException as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Network error while fetching financial data for '{ticker}': {e}"
        )
        return None
    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error while fetching financial data for '{ticker}': {e}"
        )
        return None


########################################################################################################################
########################################           DOWNLOAD YFINANCE                 ####################################
########################################################################################################################


def _download_yfinance(
        yf_symbol: str,
        start: Optional[str],
        end: Optional[str]
) -> Optional[pd.DataFrame]:
    """
    Helper function to download historical OHLCV data for a single instrument via yfinance.

    This is the shared core used by download_yfinance_gpw() and download_yfinance().
    It normalises yfinance output to the project-standard column schema:
    ['date', 'open', 'high', 'low', 'close', 'volume'] — identical to download() from stooq.

    When start is None the full available history is fetched (period='max').
    When start is provided, period is ignored — this is a yfinance constraint.
    The 'date' column is returned as a plain string (YYYY-MM-DD) with timezone stripped,
    consistent with stooq data format.

    Args:
        yf_symbol (str): The yfinance symbol to query
                         (e.g. "PKO.WA" or "^GSPC").
        start (Optional[str]): Start date in 'YYYY-MM-DD' format.
                               If None, fetches full history (period='max').
        end (Optional[str]): End date in 'YYYY-MM-DD' format (exclusive).
                             If None, fetches up to the latest available date.

    Returns:
        Optional[pd.DataFrame]: A DataFrame with columns ['date', 'open', 'high', 'low',
                                'close', 'volume'], or None if an error occurs or data
                                is empty.

    Example:
        --> dataframe = _download_yfinance("PKO.WA", start=None, end=None)
        --> print(dataframe.columns.tolist())
        ['date', 'open', 'high', 'low', 'close', 'volume']
        --> print(dataframe.head(1))
                 date   open   high    low  close    volume
        0  2005-01-03  12.50  12.80  12.30  12.65  500000.0
    """
    try:
        ticker_obj = yf.Ticker(yf_symbol)

        if start is None:
            dataframe = ticker_obj.history(period="max")
        else:
            dataframe = ticker_obj.history(start=start, end=end)

        if dataframe.empty:
            logging.warning(
                f" ⚠️ {basename(__file__)} --- No data returned by yfinance for: '{yf_symbol}'!"
            )
            return None

        # yfinance returns a DatetimeIndex — convert to plain YYYY-MM-DD strings
        dataframe.index = dataframe.index.tz_localize(None)
        dataframe = dataframe.reset_index()

        dataframe = dataframe.rename(columns={
            "Date":   "date",
            "Open":   "open",
            "High":   "high",
            "Low":    "low",
            "Close":  "close",
            "Volume": "volume"
        })

        dataframe["date"] = dataframe["date"].dt.strftime("%Y-%m-%d")
        dataframe = dataframe[["date", "open", "high", "low", "close", "volume"]]

        logging.info(f" ✅ {basename(__file__)} --- Successfully downloaded via yfinance: {yf_symbol}")
        return dataframe

    except Exception as e:
        logging.error(
            f" ❌ {basename(__file__)} --- Unexpected error for '{yf_symbol}' via yfinance: {e}"
        )
        return None


def download_yfinance_gpw(
        tickers: list[str],
        start: Optional[str] = None,
        end: Optional[str] = None,
        max_workers: int = 10
) -> dict[str, Optional[pd.DataFrame]]:
    """
    Downloads historical OHLCV data for GPW-listed stocks and ETFs via yfinance.

    Each ticker is automatically converted to a yfinance symbol by appending the '.WA'
    suffix (e.g. 'PKO' → 'PKO.WA', 'ETFSP500' → 'ETFSP500.WA').
    Results are keyed by the original ticker symbol (without suffix).

    Uses ThreadPoolExecutor for concurrent downloads. Returns the same schema as
    download() from stooq: columns ['date', 'open', 'high', 'low', 'close', 'volume'].

    Note: yfinance data for small-cap GPW stocks may have gaps or be unavailable.
    Use stooq.pl (download()) as the primary source and yfinance as a fallback.

    Args:
        tickers (list[str]): GPW ticker symbols without the '.WA' suffix
                             (e.g. ['PKO', 'KGHM', 'ETFSP500']).
        start (Optional[str]): Start date in 'YYYY-MM-DD' format.
                               If None, fetches full history (period='max').
        end (Optional[str]): End date in 'YYYY-MM-DD' format (exclusive).
                             If None, fetches up to the latest available date.
        max_workers (int): Maximum number of concurrent threads. Default is 10.

    Returns:
        dict[str, Optional[pd.DataFrame]]: Dict mapping original ticker symbols to DataFrames.
                                           Value is None if download fails for a given ticker.

    Example:
        --> from download_handler import download_yfinance_gpw
        --> dataframes = download_yfinance_gpw(["PKO", "KGHM"], start="2020-01-01")
        --> print(dataframes["PKO"].shape)
        (1000, 6)
        --> print(dataframes["PKO"].columns.tolist())
        ['date', 'open', 'high', 'low', 'close', 'volume']
    """
    def _download_single(ticker: str) -> Optional[pd.DataFrame]:
        yf_symbol = f"{ticker}.WA"
        return _download_yfinance(yf_symbol, start, end)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        dataframes = executor.map(_download_single, tickers)

    return dict(zip(tickers, dataframes))


def download_yfinance(
        tickers: list[str],
        start: Optional[str] = None,
        end: Optional[str] = None,
        max_workers: int = 10
) -> dict[str, Optional[pd.DataFrame]]:
    """
    Downloads historical OHLCV data for non-GPW instruments via yfinance.

    Designed for global indices, foreign ETFs and any instruments where the ticker
    symbol is passed directly to yfinance without modification
    (e.g. '^GSPC', '^DJI', 'SPY', 'QQQ').

    Use download_yfinance_gpw() instead for GPW stocks and ETFs (which need '.WA' suffix).

    Uses ThreadPoolExecutor for concurrent downloads. Returns the same schema as
    download() from stooq: columns ['date', 'open', 'high', 'low', 'close', 'volume'].

    Args:
        tickers (list[str]): yfinance ticker symbols passed as-is
                             (e.g. ['^GSPC', '^DJI', 'SPY']).
        start (Optional[str]): Start date in 'YYYY-MM-DD' format.
                               If None, fetches full history (period='max').
        end (Optional[str]): End date in 'YYYY-MM-DD' format (exclusive).
                             If None, fetches up to the latest available date.
        max_workers (int): Maximum number of concurrent threads. Default is 10.

    Returns:
        dict[str, Optional[pd.DataFrame]]: Dict mapping ticker symbols to DataFrames.
                                           Value is None if download fails for a given ticker.

    Example:
        --> from download_handler import download_yfinance
        --> dataframes = download_yfinance(["^GSPC", "^DJI"], start="2020-01-01")
        --> print(dataframes["^GSPC"].shape)
        (1000, 6)
        --> print(dataframes["^GSPC"].columns.tolist())
        ['date', 'open', 'high', 'low', 'close', 'volume']
    """
    def _download_single(ticker: str) -> Optional[pd.DataFrame]:
        return _download_yfinance(ticker, start, end)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        dataframes = executor.map(_download_single, tickers)

    return dict(zip(tickers, dataframes))


########################################################################################################################
########################################            DOWNLOAD TICKER SYMBOLS            #################################
########################################################################################################################


def download_ticker_symbols() -> Optional[list[str]]:
    """
    Downloads all ticker symbols listed on GPW (Warsaw Stock Exchange).

    Used for initial population of stocks.yaml on first project setup.
    Company names and additional data are fetched separately per-company
    via download_company_info() — not loaded in bulk here.

    Returns:
        Optional[list[str]]: A list of ticker symbols (e.g. ["11B", "ALE", "CDR", "KGHM"]),
                             or None if download fails.

    Example:
        --> from download_handler import download_ticker_symbols
        --> symbols = download_ticker_symbols()
        --> print(f"Found {len(symbols)} tickers on GPW")
        Found 432 tickers on GPW
        --> print(symbols[:3])
        ['11B', 'ALE', 'CDR']
    """
    try:
        response = _get_gpw_quotations_response()
        response.raise_for_status()

        raw_dataframe = pd.read_html(io.StringIO(response.content.decode("utf-8")))[0]
        symbols = raw_dataframe[("Skrót", "Skrót")].dropna().tolist()

        logging.info(f" ✅ {basename(__file__)} --- Successfully downloaded {len(symbols)} ticker symbols.")
        return symbols

    except requests.exceptions.RequestException as e:
        logging.error(f" ❌ {basename(__file__)} --- Network error during ticker symbols download: {e}")
        return None
    except (KeyError, IndexError, ValueError) as e:
        logging.error(f" ❌ {basename(__file__)} --- Data parsing error GPW: {e}")
        return None
    except UnicodeDecodeError as e:
        logging.error(f" ❌ {basename(__file__)} --- UTF-8 decoding error from GPW: {e}")
        return None
    except Exception as e:
        logging.error(f" ❌ {basename(__file__)} --- Unexpected error: {e}")
        return None


if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Test ticker — change to any GPW symbol to run a different company
    # -----------------------------------------------------------------------
    TEST_TICKER = "11B"
    TEST_TICKER_STOOQ = "CDR"
    TEST_TICKER_YF_GPW = "PKO"
    TEST_TICKER_YF_GLOBAL = "^GSPC"

    # -----------------------------------------------------------------------
    # 1. stooq.pl — historical OHLCV (single ticker)
    # -----------------------------------------------------------------------
    print("\n--- [1] download() — stooq.pl historical data ---")
    stooq_data = download(tickers=[TEST_TICKER_STOOQ])
    dataframe = stooq_data.get(TEST_TICKER_STOOQ)
    if dataframe is not None:
        print(f"  Shape:   {dataframe.shape}")
        print(f"  Columns: {dataframe.columns.tolist()}")
        print(f"  Head:\n{dataframe.head(3)}")
        print(f"  Tail:\n{dataframe.tail(3)}")
    else:
        print(f"  ❌ No data returned for {TEST_TICKER_STOOQ}")

    # -----------------------------------------------------------------------
    # 2. GPW — current session update row
    # -----------------------------------------------------------------------
    print("\n--- [2] download_dataframe_for_update() — GPW current session ---")
    update_dataframe = download_dataframe_for_update(tickers=[TEST_TICKER_STOOQ, TEST_TICKER])
    print(f"  Shape:   {update_dataframe.shape}")
    print(f"  Columns: {update_dataframe.columns.tolist()}")
    print(f"  Data:\n{update_dataframe}")

    # -----------------------------------------------------------------------
    # 3. GPW — ticker symbols and company names
    # -----------------------------------------------------------------------
    print("\n--- [3] download_ticker_symbols_and_names() ---")
    result = download_ticker_symbols()
    if result is not None:
        symbols = result
        print(f"  Total companies: {len(symbols)}")
        print(f"  First 5 symbols: {symbols[:5]}")
    else:
        print("  ❌ Failed to download ticker symbols")

    # -----------------------------------------------------------------------
    # 4. GPW — company info (Profil tab)
    # -----------------------------------------------------------------------
    print(f"\n--- [4] download_company_info('{TEST_TICKER}') ---")
    company_info = download_company_info(TEST_TICKER)
    if company_info is not None:
        for key, value in company_info.items():
            print(f"  {key}: {value}")
    else:
        print(f"  ❌ No company info for {TEST_TICKER}")

    # -----------------------------------------------------------------------
    # 5. GPW — sector data (Wskaźniki tab)
    # -----------------------------------------------------------------------
    print(f"\n--- [5] download_company_sector('{TEST_TICKER}') ---")
    sector_data = download_company_sector(TEST_TICKER)
    if sector_data is not None:
        for key, value in sector_data.items():
            print(f"  {key}: {value}")
    else:
        print(f"  ❌ No sector data for {TEST_TICKER}")

    # -----------------------------------------------------------------------
    # 6. GPW — financial data (Dane finansowe tab)
    # -----------------------------------------------------------------------
    print(f"\n--- [6] download_company_financials('{TEST_TICKER}') ---")
    financials = download_company_financials(TEST_TICKER)
    if financials is not None:
        for key, value in financials.items():
            print(f"  {key}: {value}")
    else:
        print(f"  ❌ No financial data for {TEST_TICKER}")

    # -----------------------------------------------------------------------
    # 7. yfinance — GPW stocks (with .WA suffix applied automatically)
    # -----------------------------------------------------------------------
    print(f"\n--- [7] download_yfinance_gpw('{TEST_TICKER_YF_GPW}') ---")
    yf_gpw_data = download_yfinance_gpw(tickers=[TEST_TICKER_YF_GPW], start="2024-01-01")
    dataframe = yf_gpw_data.get(TEST_TICKER_YF_GPW)
    if dataframe is not None:
        print(f"  Shape:   {dataframe.shape}")
        print(f"  Columns: {dataframe.columns.tolist()}")
        print(f"  Tail:\n{dataframe.tail(3)}")
    else:
        print(f"  ❌ No yfinance data for {TEST_TICKER_YF_GPW}")

    # -----------------------------------------------------------------------
    # 8. yfinance — global index (symbol passed as-is)
    # -----------------------------------------------------------------------
    print(f"\n--- [8] download_yfinance('{TEST_TICKER_YF_GLOBAL}') ---")
    yf_global_data = download_yfinance(tickers=[TEST_TICKER_YF_GLOBAL], start="2024-01-01")
    dataframe = yf_global_data.get(TEST_TICKER_YF_GLOBAL)
    if dataframe is not None:
        print(f"  Shape:   {dataframe.shape}")
        print(f"  Columns: {dataframe.columns.tolist()}")
        print(f"  Tail:\n{dataframe.tail(3)}")
    else:
        print(f"  ❌ No yfinance data for {TEST_TICKER_YF_GLOBAL}")