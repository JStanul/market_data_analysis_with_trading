import numpy as np
import pandas as pd


########################################################################################################################
########################################               INDICATORS               ########################################
########################################################################################################################


### SMA - simple moving average ###

def calculate_sma(dataframe_column: pd.Series, period: int) -> pd.Series:
    """
    Calculates the Simple Moving Average (SMA).

    The SMA is the unweighted mean of the previous n data points. It's a way to smooth out price data to identify the
    direction of the trend. A rising SMA indicates an uptrend, while a falling SMA indicates a downtrend.

    Args:
        dataframe_column (pd.Series): The column to calculate the SMA for (e.g., closing prices).
        period (int): The number of periods to average over.

    Returns:
        pd.Series: The calculated SMA series.
    """
    return dataframe_column.rolling(window=period).mean()


### EMA - exponential moving average ###

def calculate_ema(dataframe_column: pd.Series, period: int) -> pd.Series:
    """
    Calculates the Exponential Moving Average (EMA).

    The EMA gives more weight to recent prices, making it more responsive to new information than the SMA. It's
    a type of weighted moving average that reacts faster to price changes.

    Args:
        dataframe_column (pd.Series): The column to calculate the EMA for.
        period (int): The number of periods for the EMA.

    Returns:
        pd.Series: The calculated EMA series.
    """
    return dataframe_column.ewm(span=period, adjust=False).mean()


### SMMA - smoothed moving average ###

def calculate_smma(dataframe_column: pd.Series, period: int) -> pd.Series:
    """
    Calculates the Smoothed Moving Average (SMMA).

    The SMMA is a type of moving average that gives equal weight to all data points in the calculation period. It
    is slower to react to price changes than the EMA but provides a smoother line.

    Args:
        dataframe_column (pd.Series): The column to calculate the SMMA for.
        period (int): The period for the SMMA.

    Returns:
        pd.Series: The calculated SMMA series.
    """
    alpha: float = 1 / period
    return dataframe_column.ewm(alpha=alpha, adjust=False, min_periods=period).mean()


### RSI - relative strength index ###

def calculate_rsi(dataframe_column: pd.Series, period: int) -> pd.Series:
    """
    Calculates the Relative Strength Index (RSI).

    The RSI is a momentum oscillator that measures the speed and change of price movements. It oscillates between 0 and
    100. Traditionally, an asset is considered overbought when the RSI is above 70 and oversold when it is below 30.
    It helps traders identify potential trend reversals.

    Args:
        dataframe_column (pd.Series): The column to calculate the RSI for.
        period (int): The period for the RSI calculation.

    Returns:
        pd.Series: The calculated RSI series.
    """
    delta: pd.Series = dataframe_column - dataframe_column.shift(1)
    gains: pd.Series = delta.where(delta >= 0, 0)
    loses: pd.Series = -1 * delta.where(delta < 0, 0)
    average_gains: pd.Series = calculate_smma(gains, period)
    average_loses: pd.Series = calculate_smma(loses, period)
    rs: pd.Series = average_gains / average_loses
    rs = rs.mask(average_loses == 0, np.inf)
    rsi: pd.Series = 100 - (100 / (1 + rs))
    return rsi


### MACD - moving average convergence / divergence & signal line ###

def calculate_macd(dataframe_column: pd.Series, short_period: int, long_period: int, sl_period: int) -> pd.DataFrame:
    """
    Calculates the Moving Average Convergence Divergence (MACD).

    The MACD is a trend-following momentum indicator that shows the relationship between two moving averages of a
    security's price. The MACD line is calculated by subtracting the long-period EMA from the short-period EMA. A
    signal line (an EMA of the MACD line) is then plotted on top of the MACD line, which can function as a trigger for
    buy and sell signals.

    Args:
        dataframe_column (pd.Series): The column to calculate the MACD for.
        short_period (int): The period for the short-term EMA (typically 12).
        long_period (int): The period for the long-term EMA (typically 26).
        sl_period (int): The period for the signal line EMA (typically 9).

    Returns:
        pd.DataFrame: A DataFrame with the MACD and signal line.
    """
    short_ema: pd.Series = calculate_ema(dataframe_column, short_period)
    long_ema: pd.Series = calculate_ema(dataframe_column, long_period)
    macd: pd.Series = short_ema - long_ema
    signal_line: pd.Series = calculate_ema(macd, sl_period)
    return pd.DataFrame({"macd": macd, "sl": signal_line})


### Standard Deviation ###

def calculate_standard_deviation(dataframe_column: pd.Series, period: int) -> pd.Series:
    """
    Calculates the standard deviation over a given period.

    Standard deviation is a measure of the amount of variation or dispersion of a set of values. A low standard
    deviation indicates that the values tend to be close to the mean, while a high standard deviation indicates
    that the values are spread out over a wider range.

    Args:
        dataframe_column (pd.Series): The column to calculate the standard deviation for.
        period (int): The period for the calculation.

    Returns:
        pd.Series: The calculated standard deviation series.
    """
    return dataframe_column.rolling(window=period).std()


### Bollinger Band ###

def calculate_bollinger_band(dataframe_column: pd.Series, std: int, period: int) -> pd.DataFrame:
    """
    Calculates Bollinger Bands.

    Bollinger Bands consist of a middle band (an SMA) and two outer bands that are a certain number of standard
    deviations away from the middle band. They are used to measure market volatility. When the bands widen,
    volatility is increasing, and when they narrow, volatility is decreasing. Prices are considered high when they
    touch the upper band and low when they touch the lower band.

    Args:
        dataframe_column (pd.Series): The column to calculate the Bollinger Bands for.
        std (int): The number of standard deviations for the outer bands.
        period (int): The period for the middle band SMA.

    Returns:
        pd.DataFrame: A DataFrame with the top, middle, and bottom bands.
    """
    middle_band: pd.Series = calculate_sma(dataframe_column, period)
    standard_deviation: pd.Series = calculate_standard_deviation(dataframe_column, period)
    top_band: pd.Series = middle_band + std * standard_deviation
    bottom_band: pd.Series = middle_band - std * standard_deviation
    return pd.DataFrame({"tbb": top_band, "mbb": middle_band, "bbb": bottom_band})


### ATR - average true range ###

def calculate_atr(dataframe: pd.DataFrame, period: int) -> pd.Series:
    """
    Calculates the Average True Range (ATR).

    The ATR is a technical analysis indicator that measures market volatility by decomposing the entire range of an
    asset price for that period. It is typically derived from the 14-day moving average of a series of true range
    indicators. A rising ATR indicates increasing volatility, and a falling ATR indicates decreasing volatility.

    Args:
        dataframe (pd.DataFrame): The DataFrame with high, low, and close columns.
        period (int): The period for the ATR calculation (typically 14).

    Returns:
        pd.Series: The calculated ATR series.
    """
    high_low: pd.Series = dataframe["high"] - dataframe["low"]
    high_close: pd.Series = abs(dataframe["high"] - dataframe["close"].shift())
    low_close: pd.Series = abs(dataframe["low"] - dataframe["close"].shift())
    true_range: pd.Series = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr: pd.Series = calculate_smma(true_range, period)
    return atr


### Stochastic Oscillator ###

def calculate_stochastic_oscillator(dataframe: pd.DataFrame, period: int, smooth_k: int, smooth_d: int) -> pd.DataFrame:
    """
    Calculates the Stochastic Oscillator.

    The Stochastic Oscillator is a momentum indicator that shows the location of the close relative to the high-low
    range over a set number of periods. It oscillates between 0 and 100. A reading above 80 indicates overbought
    conditions, while a reading below 20 indicates oversold conditions.

    Args:
        dataframe (pd.DataFrame): The DataFrame with high, low, and close columns.
        period (int): The lookback period for the oscillator (typically 14).
        smooth_k (int): The smoothing period for %K (typically 3).
        smooth_d (int): The smoothing period for %D signal line (typically 3).

    Returns:
        pd.DataFrame: A DataFrame with %K and %D lines.
    """
    lowest_low: pd.Series = dataframe["low"].rolling(window=period).min()
    highest_high: pd.Series = dataframe["high"].rolling(window=period).max()
    difference: np.ndarray = np.where(highest_high - lowest_low == 0, 1, highest_high - lowest_low)
    k_percent: pd.Series = 100 * ((dataframe["close"] - lowest_low) / difference)
    k_percent_smooth: pd.Series = calculate_ema(k_percent, smooth_k)
    d_percent: pd.Series = calculate_ema(k_percent_smooth, smooth_d)
    return pd.DataFrame({"k_line": k_percent_smooth, "d_line": d_percent})


### MFI - money flow index ###

def calculate_mfi(dataframe: pd.DataFrame, period: int) -> pd.Series:
    """
    Calculates the Money Flow Index (MFI).

    The MFI is a momentum indicator that uses both price and volume to measure buying and selling pressure. It
    oscillates between 0 and 100. Values above 80 indicate overbought conditions, while values below 20 indicate
    oversold conditions. The MFI is often called the volume-weighted RSI.

    Args:
        dataframe (pd.DataFrame): The DataFrame with high, low, close, and volume columns.
        period (int): The period for the MFI calculation (typically 14).

    Returns:
        pd.Series: The calculated MFI series.
    """
    typical_price: pd.Series = dataframe[["high", "low", "close"]].mean(axis=1)
    raw_money_flow: pd.Series = typical_price * dataframe["volume"]
    positive_flow: pd.Series = raw_money_flow.where(typical_price.diff() > 0, 0)
    negative_flow: pd.Series = raw_money_flow.where(typical_price.diff() < 0, 0)
    positive_money_flow: pd.Series = positive_flow.rolling(window=period).sum()
    negative_money_flow: pd.Series = negative_flow.rolling(window=period).sum()
    money_flow_ratio: pd.Series = positive_money_flow / negative_money_flow
    money_flow_ratio = money_flow_ratio.mask(negative_money_flow == 0, np.inf)
    mfi: pd.Series = 100 - 100 / (1 + money_flow_ratio)
    return mfi


########################################################################################################################
########################################            FUNCTION SMOOTHING          ########################################
########################################################################################################################


def calculate_fda_old(dataframe_column: pd.Series) -> pd.DataFrame:
    """
    Calculates the Function Derivative Approximation Fourier (FDA). DEPRECATED

    This function uses a Fourier transform to approximate a given time series and its first and second derivatives.
    It helps in identifying the underlying trend and its rate of change, which can be useful for finding local
    extrema (peaks and troughs) in the data.

    Args:
        dataframe_column (pd.Series): The column to calculate the FDA for. NaNs must be filled.

    Returns:
        pd.DataFrame: A DataFrame with the approximated function and its derivatives.
    """
    fourier_transform: np.ndarray = np.fft.fft(dataframe_column.fillna(0).values)
    filtered_fourier_transform: np.ndarray = np.zeros_like(fourier_transform, dtype=complex)
    dataframe_length: int = dataframe_column.shape[0]
    amplitudes: np.ndarray = np.abs(fourier_transform)
    sorted_indices: np.ndarray = np.argsort(amplitudes[:dataframe_length//2])[::-1]
    number_of_dominating_values: int = round(dataframe_length * 0.05)
    dominating_indices: np.ndarray = sorted_indices[:number_of_dominating_values]

    for i in dominating_indices:
        filtered_fourier_transform[i] = fourier_transform[i]

    approximated_function: np.ndarray = np.fft.ifft(filtered_fourier_transform)
    approximated_function_real: np.ndarray = np.real(approximated_function)
    first_derivative: np.ndarray = np.diff(approximated_function_real, n=1, prepend=0)
    second_derivative: np.ndarray = np.diff(approximated_function_real, n=2, append=0, prepend=0)

    return pd.DataFrame({"f": approximated_function_real, "df": first_derivative, "df2": second_derivative})


def calculate_fda(dataframe_column: pd.Series, span: int = 10) -> pd.Series:
    """
    Function Derivative Approximation - smooths TTVM function using DEMA.

    IMPORTANT: This function was rewritten from FFT-based approach to DEMA (Double Exponential Moving Average).

    Previous version used Fast Fourier Transform (FFT) to approximate the function and its derivatives.
    Problem: FFT uses future data, which causes:
    - Look-ahead bias (backtesting signals are unrealistic)
    - "Drifting" signals (each new value changes entire history)

    Current version uses DEMA, which:
    - Smooths noise without using future data
    - Has lower lag than simple EMA
    - Is stable - past values don't change with new data
    - Works correctly in live trading

    DEMA Formula:
        DEMA = 2 * EMA(series) - EMA(EMA(series))

    This formula partially compensates for the lag of a single EMA, providing
    better responsiveness while maintaining smoothing.

    Args:
        dataframe_column (pd.Series): Series to smooth (e.g., TTVM score).
        span (int): Period for EMA. Lower = more responsive, higher = more smooth.
                    Default is 10 (approximately 2 weeks of trading days).

    Returns:
        pd.Series: Smoothed series ready for extrema detection.

    Example:
        --> ttvm_raw = pd.Series([1.2, -0.5, 2.1, 1.8, -1.0, ...])
        --> ttvm_smooth = calculate_fda(ttvm_raw, span=10)
        --> # Now we can find extrema without noise
    """
    ema1 = dataframe_column.ewm(span=span, adjust=False).mean()
    ema2 = ema1.ewm(span=span, adjust=False).mean()
    dema = 2 * ema1 - ema2
    return dema


if __name__ == "__main__":
    pass