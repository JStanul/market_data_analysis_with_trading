import logging
import numpy as np
import pandas as pd

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from os import cpu_count
from os.path import basename
from scipy.signal import find_peaks
from typing import Iterable, Optional

from backend import indicator_handler
from backend.data_handler import get_dataframes_by_date

_cpu_amount: Optional[int] = cpu_count()


########################################################################################################################
########################################            TTVM PARAMETERS             ########################################
########################################################################################################################


@dataclass
class TTVMParameters:
    """
    Configuration parameters for TTVM (Trend, Timing, Volatility, Money Flow) indicator.

    TTVM is a composite indicator that combines four market dimensions to identify potential
    price reversals. Each component measures different market characteristics:

    - Trend: Direction and strength of price movement (EMA, SMMA, SMA, MACD)
    - Timing: Overbought/oversold conditions (Stochastic Oscillator, RSI)
    - Volatility: Price dispersion and uncertainty (Bollinger Bands)
    - Money Flow: Buying/selling pressure with volume (MFI)

    Default Values Rationale:

    The default parameters are based on widely accepted technical analysis standards:
    - Short-term (12-22 days): Captures immediate market reactions
    - Medium-term (20-50 days): Approximately one month of trading
    - Long-term (200 days): Approximately one year of trading

    These values have been empirically validated across multiple markets and timeframes.
    However, they can and should be optimized for specific instruments using grid search
    or other optimization techniques.

    Attributes:
        ema_period (int): Period for Exponential Moving Average in trend component.
                          Default 20 days (approximately 1 month). EMA reacts quickly to
                          price changes, making it suitable for detecting short-term trends.
        smma_period (int): Period for Smoothed Moving Average in trend component.
                           Default 50 days (approximately 1 quarter). SMMA provides
                           a balance between responsiveness and smoothness.
        sma_period (int): Period for Simple Moving Average in trend component.
                          Default 200 days (approximately 1 year). SMA identifies
                          long-term trends and acts as major support/resistance.
        macd_short_period (int): Short period for MACD calculation (momentum component).
                                 Default 12 days. Standard value from Gerald Appel's
                                 original MACD specification (1979).
        macd_long_period (int): Long period for MACD calculation (momentum component).
                                Default 26 days. Standard value representing approximately
                                one month of trading days.
        macd_sl_period (int): Signal line period for MACD (momentum component).
                              Default 9 days. Standard value for MACD signal line,
                              smooths MACD line to generate trading signals.
        atr_period (int): Period for Average True Range calculation (normalization).
                          Default 22 days. ATR normalizes indicators across different
                          volatility regimes, making TTVM comparable between instruments.
        timing_period (int): Period for both Stochastic Oscillator and RSI calculation.
                             Default 14 days. Standard period introduced by Welles Wilder
                             for RSI (1978) and widely used for Stochastic.
        k_smooth (int): Smoothing period for Stochastic %K line (timing component).
                        Default 3 days. Reduces noise in raw stochastic calculation.
        d_smooth (int): Smoothing period for Stochastic %D signal line (timing component).
                        Default 3 days. Further smooths %K to create %D signal line.
        volatility_period (int): Period for Bollinger Bands calculation (volatility component).
                                 Default 20 days. Standard period from John Bollinger's
                                 specification (1980s).
        std (int): Number of standard deviations for Bollinger Bands (volatility component).
                   Default 2. Standard value that captures approximately 95% of price
                   action under normal distribution.
        mfi_period (int): Period for Money Flow Index calculation (money flow component).
                          Default 21 days. Approximately one month of trading, balances
                          responsiveness with statistical significance.
        dema_span (int): Span for DEMA smoothing of final TTVM score.
                         Default 10 days. Removes noise from TTVM while maintaining
                         responsiveness. Lower values = more signals but more noise.
                         Higher values = fewer signals but more reliable.
        signal_distance (int): Minimum distance between trading signals in days.
                               Default 7 days. Prevents excessive trading from minor
                               fluctuations. Ensures signals are separated by at least
                               one week, reducing transaction costs.
        signal_prominence (float): Minimum prominence for peak detection in TTVM.
                                   Default 0.5. Filters out small peaks that don't represent
                                   significant market reversals. Higher values = fewer but
                                   stronger signals. Lower values = more signals but may
                                   include false positives.

    Example:
        --> # Use default parameters
        --> params_default = TTVMParameters()
        --> ttvm_dfs, daily_dfs = calculate_ttvm_signals(dataframes, params=params_default)

        --> # Optimize for high-frequency trading (shorter periods)
        --> params_hft = TTVMParameters(
        ...     ema_period=10,
        ...     smma_period=20,
        ...     sma_period=50,
        ...     dema_span=5,
        ...     signal_distance=3
        ... )

        --> # Optimize for long-term investing (longer periods, fewer signals)
        --> params_longterm = TTVMParameters(
        ...     ema_period=50,
        ...     smma_period=100,
        ...     sma_period=300,
        ...     dema_span=20,
        ...     signal_distance=14,
        ...     signal_prominence=1.0
        ... )

        --> # Grid search for optimal parameters
        --> best_sharpe = -999
        --> best_params = None
        --> for dema in range(5, 20, 5):
        ...     for distance in range(3, 10):
        ...         params = TTVMParameters(dema_span=dema, signal_distance=distance)
        ...         sharpe = backtest(dataframes, params)
        ...         if sharpe > best_sharpe:
        ...             best_sharpe = sharpe
        ...             best_params = params
        --> print(f"Best Sharpe: {best_sharpe:.2f}, Best params: {best_params}")
    """

    ### Trend component ###
    # EMA + SMMA + SMA - położenie ceny względem średnich / nachylenie średnich
    ema_period: int = 20
    smma_period: int = 50
    sma_period: int = 200

    # MACD - pęd
    macd_short_period: int = 12
    macd_long_period: int = 26
    macd_sl_period: int = 9

    # ATR - normalizacja
    atr_period: int = 22


    ### Timing component ###
    # Stochastic Oscillator + RSI - wykupienie / wyprzedanie
    timing_period: int = 14
    k_smooth: int = 3
    d_smooth: int = 3


    ### Volatility component ###
    # Bollinger Bands - pozycja ceny względem wstęg / szerokość wstęg
    volatility_period: int = 20
    std: int = 2


    ### Money Flow component ###
    # MFI - presja zakupu / presja sprzedaży
    mfi_period: int = 21


    ### Smoothing and signal detection ###
    dema_span: int = 10
    signal_distance: int = 7
    signal_prominence: float = 0.5


########################################################################################################################
#########################################                TTVM                 ##########################################
########################################################################################################################


def _calculate_trend_score(
        dataframe: pd.DataFrame,
        ema_period: int = 20,
        smma_period: int = 50,
        sma_period: int = 200,
        macd_short_period: int = 12,
        macd_long_period: int = 26,
        macd_sl_period: int = 9,
        atr_period: int = 22
) -> np.ndarray:
    """
    Calculates the trend score for the TTVM model.

    This score evaluates the strength and direction of the trend by combining information from multiple moving
    averages (EMA, SMMA, SMA) and the MACD indicator. It considers the price position relative to the moving
    averages, the slope of the moving averages, and the alignment between them.

    Args:
        dataframe (pd.DataFrame): The input data.
        ema_period (int): Period for the EMA.
        smma_period (int): Period for the SMMA.
        sma_period (int): Period for the SMA.
        macd_short_period (int): Short period for MACD.
        macd_long_period (int): Long period for MACD.
        macd_sl_period (int): Signal line period for MACD.
        atr_period (int): Period for ATR.

    Returns:
        np.ndarray: The calculated trend score.
    """
    ema_column: pd.Series = indicator_handler.calculate_ema(dataframe["close"], ema_period)
    ema_weight: float = 0.15
    smma_column: pd.Series = indicator_handler.calculate_smma(dataframe["close"], smma_period)
    smma_weight: float = 0.09
    sma_column: pd.Series = indicator_handler.calculate_sma(dataframe["close"], sma_period)
    sma_weight: float = 0.06
    atr_column: pd.Series = indicator_handler.calculate_atr(dataframe, atr_period)

    # 1. Położenie ceny względem średnich EMA, SMMA, SMA podzielona przez ATR - wyliczanie ilości ATR, jak?

    # Położenie ceny względem średniej określane przez różnice między średnią a ceną. Jeśli różnica jest ujemna mamy do
    # czynienia z sytuacją, gdzie cena jest poniżej średniej - sygnał, że trend może zacząć spadać. Dzielenie przez ATR
    # to normalizacja - ujednolicenie sytuacji dla instrumentów o różnej zmienności. Wynik jest podawany w jednostkach
    # zmienności, które dla bardzo zmiennych aktywów i tych bardziej stabilnych będą oznaczać to samo.

    ema_difference: pd.Series = (dataframe["close"] - ema_column) / atr_column
    smma_difference: pd.Series = (dataframe["close"] - smma_column) / atr_column
    sma_difference: pd.Series = (dataframe["close"] - sma_column) / atr_column

    # Patrząc na zachowanie funkcji tanh(x) im większa wartość x, tym funkcja jest bliżej 1. Średnia EMA20 jest bardzo
    # czuła na ruch, dlatego jej różnica z ceną jest niska. SMMA50 dość wolno reaguje na zmiany ceny, dlatego w tym
    # przypadku różnica będzie zazwyczaj większa. Największa różnica występuje dla SMA200, ta identyfikuje tylko bardzo
    # silny i długi trend. Dlatego dzielimy te różnice odpowiednio na 2, 3 oraz 5, żeby rozszerzyć skalę, w jakiej
    # różnice te będą pracować aby uniknąć przepełnienia.

    price_to_ma_score: np.ndarray = (
        ema_weight * np.tanh(ema_difference / 2) +
        smma_weight * np.tanh(smma_difference / 3) +
        sma_weight * np.tanh(sma_difference / 5)
    ).to_numpy()

    # 2. Nachylenie średnich przy oczekiwanym nachyleniu

    # Nachylenie średnich wyliczane jest jako różnica procentowa względem wartości sprzed 5 dni. Jeśli wartość wyniesie
    # np. 0.01 oznacza to 1% wzrostu. Im wyższa różnica procentowa, tym bardziej pionowy jest wzrost trendu. Oczekiwany
    # wzrost wyliczany jest z wzoru na progi zmienności - średnia - k * odchylenie standardowe, oraz dzielony przez 2 w
    # celu wykrycia solidnego ruchu. Bez podzielenia wykrywany byłby tylko ruch ekstremalny.

    ema_slope: pd.Series = ema_column.diff(periods=5) / ema_column.shift(periods=5)
    smma_slope: pd.Series = smma_column.diff(periods=5) / smma_column.shift(periods=5)
    sma_slope: pd.Series = sma_column.diff(periods=5) / sma_column.shift(periods=5)

    ema_slope_factor: float = (ema_slope.mean() + ema_slope.std()) / 2
    smma_slope_factor: float = (smma_slope.mean() + smma_slope.std()) / 2
    sma_slope_factor: float = (sma_slope.mean() + sma_slope.std()) / 2

    # Tutaj normalizacja następuje przez podzielenie różnicy procentowej przez oczekiwaną różnicę - progi zmienności.

    ema_slope_norm: np.ndarray = np.tanh(ema_slope / ema_slope_factor)
    smma_slope_norm: np.ndarray = np.tanh(smma_slope / smma_slope_factor)
    sma_slope_norm: np.ndarray = np.tanh(sma_slope / sma_slope_factor)

    slope_score: np.ndarray = (
        ema_weight * ema_slope_norm +
        smma_weight * smma_slope_norm +
        sma_weight * sma_slope_norm
    )

    # 3. Dopasowanie - różnice między średnimi

    # Jeżeli średnie będą się plątać, jest to wiadomość, że wybicie może być fałszywe. Ten składnik sprawdza czy na
    # wykresie panuje chaos. Ponownie wartość zwracana jest w jednostkach zmienności, by znormalizować zachowanie w
    # przypadku różnych aktywów.

    fast_medium_ma_difference: pd.Series = (ema_column - smma_column) / atr_column
    medium_slow_ma_difference: pd.Series = (smma_column - sma_column) / atr_column

    alignment_score: np.ndarray = (
        0.1 * np.tanh(fast_medium_ma_difference) +
        0.1 * np.tanh(medium_slow_ma_difference)
    )

    # 4. Momentum - pęd trendu

    macd: pd.DataFrame = indicator_handler.calculate_macd(dataframe["close"], macd_short_period, macd_long_period, macd_sl_period)
    macd_column: pd.Series = macd["macd"]
    signal_line_column: pd.Series = macd["sl"]
    macd_score: pd.Series = (macd_column - signal_line_column) / atr_column
    momentum_score: np.ndarray = 0.2 * np.tanh(macd_score)

    return price_to_ma_score + slope_score + alignment_score + momentum_score


def _calculate_timing_score(dataframe: pd.DataFrame, period: int = 14, k_smooth: int = 3, d_smooth: int = 3) -> np.ndarray:
    """
    Calculates the timing score for the TTVM model.

    This score helps identify optimal entry and exit points by analyzing overbought and oversold conditions. It
    combines signals from the Full Stochastic Oscillator and the RSI.

    Args:
        dataframe (pd.DataFrame): The input data.
        period (int): The period for the oscillators.
        k_smooth (int): The smoothing period for the Stochastic %K line.
        d_smooth (int): The smoothing period for the Stochastic %D line.

    Returns:
        np.ndarray: The calculated timing score.
    """

    # 1. Wynik dla pełnego oscylatora stochastycznego

    # Oscylator stochastyczny obrazuje potencjalne wykupienie (powyżej 80 punktów) oraz wyprzedanie (poniżej 20 punktów)
    # sugerujące, że może nastąpić korekta i odwrócenie trendu. Porównuje cenę z ekstremami z danego okresu. Ustawiamy
    # wartości 1 (najwyższą) gdy wartości oscylatora spadną do 0, oraz -1 gdy wzrosną do 100.

    stochastic: pd.DataFrame = indicator_handler.calculate_stochastic_oscillator(dataframe, period, k_smooth, d_smooth)
    k_line: pd.Series = stochastic["k_line"]
    d_line: pd.Series = stochastic["d_line"]
    stochastic_position_score: np.ndarray = np.interp(k_line, [0, 20, 50, 80, 100], [1, 0.5, 0, -0.5, -1])

    # Bonus za przecięcie linii szybkiej i wolnej. Sygnał kupna (dodatkowe 0.5 punkta) jest gdy szybka linia przetnie
    # wolną od dołu, natomiast sygnał sprzedaży (-0.5 punkta) gdy szybka linia przetnie wolną od góry.

    crossover_bonus: np.ndarray = np.where(
        (k_line > d_line) & (k_line.shift(1) <= d_line.shift(1)),
        0.5,
        np.where(
            (k_line < d_line) & (k_line.shift(1) >= d_line.shift(1)),
            -0.5,
            0
        )
    )

    stochastic_final_score: np.ndarray = np.clip(stochastic_position_score + crossover_bonus, -1, 1)

    # 2. Wynik dla RSI

    # RSI działa podobnie do oscylatora stochastycznego - pokazuje wykupienie (powyżej 70 punktów) oraz wyprzedanie
    # (poniżej 30 punktów). Porównuje  średnią wartość wzrostów do średniej wartości spadków w danym czasie. Ustawiamy
    # wartości 1 (najwyższą) gdy wartości oscylatora spadną do 0, oraz -1 gdy wzrosną do 100.

    rsi_column: pd.Series = indicator_handler.calculate_rsi(dataframe["close"], period)
    rsi_position_score: np.ndarray = np.interp(rsi_column, [0, 30, 50, 70, 100], [1, 0.5, 0, -0.5, -1])
    rsi_momentum: np.ndarray = np.where(
        rsi_column > rsi_column.shift(1),
        0.2,
        np.where(
            rsi_column < rsi_column.shift(1),
            -0.2,
            0
        )
    )

    rsi_final_score: np.ndarray = np.clip(rsi_position_score + rsi_momentum, -1, 1)

    # 3. Końcowy wynik

    final_score: np.ndarray = 0.5 * stochastic_final_score + 0.5 * rsi_final_score
    return final_score


def _calculate_volatility_score(dataframe: pd.DataFrame, period: int = 20, std: int = 2) -> np.ndarray:
    """
    Calculates the volatility score for the TTVM model.

    This score assesses the market's volatility using Bollinger Bands. It considers both the price position relative
    to the bands (%B) and the width of the bands, which indicates the level of volatility.

    Args:
        dataframe (pd.DataFrame): The input data.
        period (int): The period for the Bollinger Bands.
        std (int): The number of standard deviations for the bands.

    Returns:
        np.ndarray: The calculated volatility score.
    """
    bollinger_band: pd.DataFrame = indicator_handler.calculate_bollinger_band(dataframe["close"], period=period, std=std)
    top_band: pd.Series = bollinger_band["tbb"]
    middle_band: pd.Series = bollinger_band["mbb"]
    bottom_band: pd.Series = bollinger_band["bbb"]

    # 1. Pozycja ceny względem wstęg bollingera

    # Tutaj liczony jest tzw. %B, który pokazuje, w którym miejscu na wstędze znajduje się cena. Wartość 1 oznacza, że
    # cena leży na górnej wstędze, 0.5 oznacza, że cena znajduje się w środku, a 0, że cena jest na dolnej wstędze.

    price_to_band: pd.Series = (dataframe["close"] - bottom_band) / (top_band - bottom_band)
    position_score: np.ndarray = np.interp(price_to_band, [0, 0.5, 1], [0.5, 0, -0.5])

    # 2. Szerokość wstęg bollingera - konkretne wagi, jak wyliczane?

    # Szerokość wstęgi (różnica między górną a dolną) dzielona jest przez wartość środkowej wstęgi by dostać względną
    # szerokość. Bez podzielenia byłaby to wartość bezwzględna, co dla aktywów o wysokiej cenie i niskiej cenie miało
    # różne znaczenie. Odległość 1zł dla aktywa o wartości 10zł to duży ruch (10% ceny), natomiast dla aktywa o wartości
    # 500zł to nieistotny szum (0.002% ceny). Następnie sprawdzana jest szerokość względem średniej szerokości z okresu
    # pół roku, by sprawdzić, czy odległość jest większa, czy mniejsza od średniej. Jeśli ten stosunek wyniesie 1:2,
    # mamy do czynienia z dwukrotnie większym spokojem na rynku niż średni w ostatnim czasie.

    bandwidth: pd.Series = (top_band - bottom_band) / middle_band
    average_bandwidth: pd.Series = indicator_handler.calculate_sma(bandwidth, 6 * period)
    bandwidth_ratio: pd.Series = bandwidth / average_bandwidth
    squeeze_score: np.ndarray = np.interp(bandwidth_ratio, [0.5, 0.8, 1.5, 2.5], [0.5, 0.2, -0.2, -0.5])

    # 3. Końcowy wynik

    volatility_score: np.ndarray = position_score + squeeze_score
    return volatility_score


def _calculate_money_flow_score(dataframe: pd.DataFrame, period: int = 14) -> np.ndarray:
    """
    Calculates the money flow score for the TTVM model.

    This score measures buying and selling pressure based on the Money Flow Index (MFI). It helps to determine if
    money is flowing into or out of an asset, which can indicate the strength of a trend.

    Args:
        dataframe (pd.DataFrame): The input data.
        period (int): The period for the MFI.

    Returns:
        np.ndarray: The calculated money flow score.
    """
    mfi_column: pd.Series = indicator_handler.calculate_mfi(dataframe, period)

    # 1. Przepływ pieniędzy

    # Gdy wartości wskaźnika MFI wzrastają, wzrasta presja zakupu, natomiast gdy spadają, wzrasta presja sprzedaży. Co
    # można rozumieć przez presję zakupu - wzrost wskaźnika sugeruje napływ pieniędzy, czyli zwiększenie ilości kapitału
    # znajdującego się na giełdzie, ktoś kupuje dużo pozycji. Analogicznie jeśli chodzi o presję sprzedaży - spadek
    # wskazuje zmniejszenie ilości kapitału, ktoś sprzedaje dużo pozycji.

    mfi_score: np.ndarray = np.interp(mfi_column, [0, 20, 50, 80, 100], [0.8, 0.48, 0, -0.48, -0.8])

    # 2. Bonus trend wolumenu - czym jest RVOL (Relative Volume) i OBV (On-Balance Volume)?

    # Jeśli wolumen będzie większy niż ten sprzed 5 okresów, co jest potwierdzeniem napływu kapitału. Analogicznie dla
    # sytuacji odwrotnej.

    momentum_bonus: np.ndarray = np.where(mfi_column > mfi_column.shift(5), 0.2, -0.2)
    money_flow_score: np.ndarray = mfi_score + momentum_bonus
    return money_flow_score


def _calculate_ttvm_score(dataframe: pd.DataFrame, params: TTVMParameters = TTVMParameters()) -> np.ndarray:
    """
    Calculates the complete TTVM (Trend, Timing, Volatility, Money Flow) score.

    TTVM is a contrarian indicator that combines four market components to identify
    potential reversals. The key insight is that TTVM peaks occur at price troughs
    and TTVM troughs occur at price peaks.

    Why does this work?

    At price bottom (panic selling):
    - Trend ↓ (price falling) → -trend becomes POSITIVE
    - Volatility ↑ (large down candles, panic)
    - Money Flow ↑ (high volume selling)
    - Timing may be ↑ (oversold)
    → TTVM reaches MAXIMUM → BUY signal

    At price top (euphoric buying):
    - Trend ↑ (price rising) → -trend becomes NEGATIVE
    - Volatility ↓ (small candles, complacency)
    - Money Flow ↓ (low volume)
    - Timing may be ↓ (overbought)
    → TTVM reaches MINIMUM → SELL signal

    Formula:
        TTVM = timing + volatility + money_flow - trend

    Note the MINUS sign on trend - this inverts the indicator, making it contrarian.

    Args:
        dataframe (pd.DataFrame): The input data with OHLCV columns.
        params (TTVMParameters): TTVM configuration parameters.

    Returns:
        np.ndarray: The calculated TTVM score series.
    """
    # Oblicz wszystkie komponenty
    trend_score: np.ndarray = _calculate_trend_score(
        dataframe,
        ema_period=params.ema_period,
        smma_period=params.smma_period,
        sma_period=params.sma_period,
        macd_short_period=params.macd_short_period,
        macd_long_period=params.macd_long_period,
        macd_sl_period=params.macd_sl_period,
        atr_period=params.atr_period
    )
    timing_score: np.ndarray = _calculate_timing_score(
        dataframe,
        period=params.timing_period,
        k_smooth=params.k_smooth,
        d_smooth=params.d_smooth
    )
    volatility_score: np.ndarray = _calculate_volatility_score(
        dataframe,
        period=params.volatility_period,
        std=params.std
    )
    money_flow_score: np.ndarray = _calculate_money_flow_score(dataframe, period=params.mfi_period)

    # Funkcja ttvm łącząca trend_score, timing_score, volatility_score oraz money_flow_score działa w taki sposób, że
    # gdy mamy maksymalne lokalne ekstremum, jest to punkt kupna, natomiast w przypadku minimalnego lokalnego ekstremum
    # jest to sygnał sprzedaży. Czyli im wyższa wartość (zbliżająca się do 4) tym mocniejszy sygnał zakupu, a im niższa
    # wartość (bliżej -4) mocniejszy sygnał sprzedaży.

    # Wysoki wynik oznacza wyprzedanie lub panikę, natomiast niski wynik oznacza euforię i wykupienie.

    final_score: np.ndarray = timing_score + volatility_score + money_flow_score - trend_score
    return final_score


########################################################################################################################
########################################            SIGNAL DETECTION            ########################################
########################################################################################################################


def _filter_by_prominence(
        indices: list,
        ttvm_smooth_array: np.ndarray,
        opposite_indices: list,
        prominence_threshold: float,
        historical_range: Optional[float] = None
) -> list:
    """
    Filters signal indices by prominence relative to the nearest opposite extremum.

    Prominence = |signal_value - nearest_opposite_value| / historical_range
    Removes signals where the TTVM move is too small to represent a real reversal.

    Args:
        indices (list): Candidate signal positions (integer positions in ttvm_smooth_array array).
        ttvm_smooth_array (np.ndarray): Full TTVM values array.
        opposite_indices (list): Positions of opposite extrema (troughs for peaks, peaks for troughs).
        prominence_threshold (float): Minimum required prominence to keep signal.
        historical_range (Optional[float]): Range of TTVM values (max - min).

    Returns:
        list: Filtered indices that meet the prominence threshold.
    """

    if len(ttvm_smooth_array) == 0 or len(indices) == 0:
        return []

    if historical_range is None:
        historical_range = np.ptp(ttvm_smooth_array[~np.isnan(ttvm_smooth_array)])  # max - min

    if historical_range == 0:
        return indices

    accepted = []

    for idx in indices:
        signal_value = ttvm_smooth_array[idx]
        if np.isnan(signal_value):
            continue

        # Znajdź najbliższe ekstremum przeciwne PRZED sygnałem
        previous_opposites = [i for i in opposite_indices if i < idx]
        if not previous_opposites:
            # Brak poprzedniego przeciwnego ekstremum — użyj początku serii
            reference_value = ttvm_smooth_array[0]
        else:
            nearest_opposite = previous_opposites[-1]
            reference_value = ttvm_smooth_array[nearest_opposite]

        # prominence = abs(signal_value - reference_value) / historical_range <-- TESTING CHANGES
        prominence = abs(signal_value - reference_value)

        # print(f"idx={idx}, signal={signal_value:.4f}, ref={reference_value:.4f}, "
        #       f"range={historical_range:.4f}, prominence={prominence:.4f}, "
        #       f"threshold={prominence_threshold:.4f}")

        if prominence >= prominence_threshold:
            accepted.append(idx)

    return accepted


def _detect_ttvm_signals(
        dataframe: pd.DataFrame,
        ttvm_column: str = "ttvm_smooth",
        params: TTVMParameters = TTVMParameters()
) -> pd.DataFrame:
    """
    Detects buy/sell signals based on TTVM extrema using a hybrid approach.

    HYBRID APPROACH — two methods working on separate data windows:

    1. HISTORICAL WINDOW (index 0 to N - signal_distance):
       Uses scipy.signal.find_peaks for mathematically precise peak/trough detection.
       find_peaks requires a "lookahead" window to confirm a peak — it cannot confirm
       the last signal_distance rows because it has no future data to compare against.
       This is correct and intended behavior for historical data.

    2. RECENT WINDOW (last signal_distance rows):
       Uses smoothed derivative method (DEMA of first/second derivative) to detect
       extrema in real-time without lookahead bias. A peak is detected when the
       smoothed first derivative crosses zero from positive to negative, confirmed
       by a negative second derivative (concavity).

    WHY NOT USE ONLY DERIVATIVES FOR EVERYTHING?
    Derivatives on short windows are noise-sensitive. On a long historical series,
    find_peaks is more reliable because it has full context. On the recent window
    (last 7 days), we accept slightly more noise in exchange for zero latency.

    WHY NOT USE find_peaks ON THE RECENT WINDOW?
    find_peaks with distance=7 will never produce a signal in the last 7 rows —
    it needs data after the candidate peak to confirm it is actually a local maximum.
    This makes it unusable for live signal detection.

    PROMINENCE FILTERING (both methods):
    Prominence = |peak_value - last_trough_value| / historical_range
    Filters out small oscillations that don't represent significant reversals.
    Applied consistently to both historical and recent signals.

    DISTANCE FILTERING (both methods):
    Minimum signal_distance days between any two signals of the same direction.
    Prevents trade clustering around the same market event.

    Signal values:
    - 2  (STRONG_BUY):  TTVM maximum confirmed — panic selling, buy the dip
    - 1  (BUY):         Approaching TTVM maximum — early warning zone
    - 0  (HOLD):        No extremal conditions
    - -1 (SELL):        Approaching TTVM minimum — early warning zone
    - -2 (STRONG_SELL): TTVM minimum confirmed — euphoric buying, sell the top

    Args:
        dataframe (pd.DataFrame): DataFrame with TTVM column (already smoothed).
        ttvm_column (str): Name of the column containing TTVM values.
        params (TTVMParameters): TTVM configuration for signal detection.

    Returns:
        pd.DataFrame: DataFrame with added 'signal' column.

    Example:
        --> df["ttvm_smooth"] = indicator_handler.calculate_fda(df["ttvm"])
        --> df = _detect_ttvm_signals(df, ttvm_column="ttvm_smooth")
        --> buy_signals = df[df["signal"] == 2]
        --> print(f"Strong buy signals: {len(buy_signals)}")
    """

    # Oznaczenie wartości:
    # - 2 oznacza SILNE KUP,
    # - 1 POTENCJALNE KUP,
    # - 0 TRZYMAJ,
    # - -1 POTENCJALNE SPRZEDAJ,
    # - -2 SILNE SPRZEDAJ

    dataframe = dataframe.copy()
    dataframe.loc[:, "signal"] = 0

    ttvm_smooth_array = dataframe[ttvm_column].to_numpy()

    # Granica między oknem historycznym a recent window.
    # find_peaks potrzebuje co najmniej distance punktów "za" kandydatem,
    # żeby potwierdzić ekstremum — dlatego ostatnie `distance` wierszy
    # zostawiamy dla metody pochodnych.
    historical_cutoff = len(ttvm_smooth_array) - params.signal_distance


    ### BLOK 1: find_peaks na danych historycznych ###

    historical_ttvm = ttvm_smooth_array[:historical_cutoff]

    historical_buy_indices, _ = find_peaks(
        historical_ttvm,
        distance=params.signal_distance,
        prominence=params.signal_prominence
    )

    historical_sell_indices, _ = find_peaks(
        -historical_ttvm,
        distance=params.signal_distance,
        prominence=params.signal_prominence
    )


    ### BLOK 2: metoda pochodnych na recent window

    # Bierzemy nieco więcej niż `distance` wierszy jako kontekst dla DEMA,
    # żeby smoothing zdążył "rozgrzać się" — bez tego pierwsze wartości
    # pochodnej byłyby artefaktem zimnego startu DEMA.
    context_multiplier = 2
    context_start = max(0, historical_cutoff - params.signal_distance * context_multiplier)
    recent_series = dataframe[ttvm_column].iloc[context_start:]

    context_array = ttvm_smooth_array[context_start:]
    context_range = np.ptp(context_array[~np.isnan(context_array)])

    recent_df_smooth = recent_series.diff()
    recent_df2_smooth = recent_df_smooth.diff()

    recent_peaks_mask = (
        (recent_df_smooth.shift(1) > 0)
        & (recent_df_smooth <= 0)
        & (recent_df2_smooth < 0)
    )
    recent_troughs_mask = (
        (recent_df_smooth.shift(1) < 0)
        & (recent_df_smooth >= 0)
        & (recent_df2_smooth > 0)
    )

    recent_window_start_label = dataframe.index[historical_cutoff]

    recent_buy_indices = recent_series.index[
        recent_peaks_mask & (recent_series.index >= recent_window_start_label)
    ].tolist()
    recent_sell_indices = recent_series.index[
        recent_troughs_mask & (recent_series.index >= recent_window_start_label)
    ].tolist()

    ### BLOK 3: łączenie sygnałów z obu metod + filtrowanie prominence ###

    # Ostatni znany peak/trough z historii jako punkt odniesienia
    negative_sell_indices = [
        idx for idx in historical_sell_indices
        if ttvm_smooth_array[idx] < 0
    ]
    last_historical_sell = [negative_sell_indices[-1]] if len(negative_sell_indices) > 0 else []
    positive_buy_indices = [
        idx for idx in historical_buy_indices
        if ttvm_smooth_array[idx] > 0
    ]
    last_historical_buy = [positive_buy_indices[-1]] if len(positive_buy_indices) > 0 else []

    # last_historical_sell = [historical_sell_indices[-1]] if len(historical_sell_indices) > 0 else []
    # last_historical_buy = [historical_buy_indices[-1]] if len(historical_buy_indices) > 0 else []


    # Filtrowanie prominence — tak samo jak find_peaks, ale ręcznie
    recent_buy_positions = _filter_by_prominence(
        indices=recent_buy_indices,
        ttvm_smooth_array=ttvm_smooth_array,
        opposite_indices=last_historical_sell + recent_sell_indices,
        prominence_threshold=params.signal_prominence,
        historical_range=context_range
    )
    recent_sell_positions = _filter_by_prominence(
        indices=recent_sell_indices,
        ttvm_smooth_array=ttvm_smooth_array,
        opposite_indices=last_historical_buy + recent_buy_indices,
        prominence_threshold=params.signal_prominence,
        historical_range=context_range
    )

    # Wszystkie kandydatury przed filtrowaniem
    strong_buy_filter = sorted(set(historical_buy_indices.tolist() + recent_buy_positions))
    strong_sell_filter = sorted(set(historical_sell_indices.tolist() + recent_sell_positions))


    ### BLOK 4: sygnały ostrzegawcze (1, -1) przez rolling window ###

    rolling_max = dataframe[ttvm_column].rolling(params.signal_distance, min_periods=1).max()
    rolling_min = dataframe[ttvm_column].rolling(params.signal_distance, min_periods=1).min()

    buy_filter = (
        # Pierwszym warunkiem potencjalnego punktu kupna jest zbliżanie się do ekstremum. Jeśli zbliżamy się do maksimum
        # lokalnego, zaczną się pojawiać punkty wejścia. Sprawdzane są w taki sposób, że jeśli zbliżamy się do ekstremum
        # wartości zaczną przyjmować maksimum z ostatniego tygodnia. Każda kolejna wartość będąc większą od poprzedniej
        # potwierdza zbliżanie się do wartości największej - silnego sygnału kupna. Jest to tak zwana strefa paniki,
        # czyli sytuacja, gdzie wszyscy wyprzedają aktywa, bo widzą, że cena leci na ryj. Jest to idealny moment do
        # śledzenia i potencjalny moment kupna.

        (
            (dataframe[ttvm_column] == rolling_max)
            | (dataframe[ttvm_column].shift(1) == rolling_max)
            | (dataframe[ttvm_column].shift(2) == rolling_max)
        )

        # Dodatkowo sprawdzamy, czy wartość ta jest większa od zera, żeby nie wejść w momencie gdy trend jest spadkowy.

        # & (dataframe[ttvm_column] > 0)
    )

    sell_filter = (
        # Tutaj identyczna sytuacja - pierwszym warunkiem potencjalnego punktu sprzedaży jest zbliżanie się do ekstremum
        # lokalnego, co generuje punkty wejścia. Wartości zaczną przyjmować minimum z ostatniego tygodnia. Każda kolejna
        # wartość będąc mniejszą od poprzedniej potwierdza zbliżanie się do wartości minimalnej - ostatecznego punktu
        # sprzedaży. Jest to tak zwana strefa euforii, cena leci w kosmos - to dobry moment na sprzedaż.

        (
            (dataframe[ttvm_column] == rolling_min)
            | (dataframe[ttvm_column].shift(1) == rolling_min)
            | (dataframe[ttvm_column].shift(2) == rolling_min)
        )

        # Identycznie jak wyżej sprawdzamy, czy nie sprzedajemy gdy trend jest wzrostowy.

        # & (dataframe[ttvm_column] < 0)
    )

    # print(f"last_historical_buy: {last_historical_buy}")
    # print(f"recent_buy_indices: {recent_buy_indices}")
    # print(f"ttvm_smooth[last_historical_buy[-1]]: {ttvm_smooth_array[last_historical_buy[-1]]}")

    ### BLOK 5: zapis sygnałów do DataFrame ###

    # Najpierw sygnały ostrzegawcze (niższy priorytet)
    dataframe.loc[buy_filter, "signal"] = 1
    dataframe.loc[sell_filter, "signal"] = -1

    # Następnie silne sygnały (nadpisują ostrzegawcze)
    strong_buy_labels = dataframe.index[strong_buy_filter]
    strong_sell_labels = dataframe.index[strong_sell_filter]

    dataframe.loc[strong_buy_labels, "signal"] = 2
    dataframe.loc[strong_sell_labels, "signal"] = -2
    return dataframe


def _calculate_ttvm_signals(
        dataframe: pd.DataFrame,
        params: TTVMParameters = TTVMParameters()
) -> pd.DataFrame:
    """
    Generates trading signals based on TTVM score.

    This is the main function that orchestrates the entire TTVM calculation and
    signal generation process. It:
    1. Calculates raw TTVM score from price/volume data
    2. Smooths TTVM using DEMA to remove noise
    3. Detects extrema and generates trading signals

    Process flow:
    Raw OHLCV data → TTVM components → Combined TTVM score → DEMA smoothing
    → Peak detection → Trading signals (2, 1, 0, -1, -2)

    Why does TTVM work as a contrarian indicator?

    TTVM is designed to peak when markets panic (price bottoms) and trough when
    markets are euphoric (price tops). This is because:
    - The trend component is SUBTRACTED, inverting the indicator
    - Volatility and money flow spike during panic/euphoria
    - Together, these create a reliable counter-trend signal

    Historical observation: TTVM maxima consistently occurred at price troughs
    where strong reversals followed. TTVM minima occurred at price peaks where
    corrections followed.

    Args:
        dataframe (pd.DataFrame): The input data with OHLCV columns.
        params (TTVMParameters): TTVM configuration parameters.

    Returns:
        pd.DataFrame: DataFrame with added columns:
                      - ttvm: Raw TTVM score
                      - ttvm_smooth: DEMA-smoothed TTVM
                      - signal: Trading signal (-2, -1, 0, 1, 2)

    Example:
        --> from indicator_handler import _calculate_ttvm_signals, TTVMParameters
        --> params = TTVMParameters(dema_span=10, signal_distance=7)
        --> df_with_signals = _calculate_ttvm_signals(df, params)
        --> buy_days = df_with_signals[df_with_signals["signal"] > 0]
        --> print(f"Found {len(buy_days)} buy signals")
    """
    dataframe = dataframe.copy()
    ttvm_raw = _calculate_ttvm_score(dataframe, params)
    dataframe["ttvm"] = ttvm_raw
    dataframe["ttvm_smooth"] = indicator_handler.calculate_fda(dataframe["ttvm"], span=params.dema_span)

    valid_rows = dataframe["ttvm_smooth"].notna().sum()
    if valid_rows < params.sma_period:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- Insufficient data: "
            f"{valid_rows} valid rows, required {params.sma_period} — skipping signals"
        )
        dataframe.loc[:, "signal"] = 0
        return dataframe

    dataframe = _detect_ttvm_signals(dataframe, ttvm_column="ttvm_smooth", params=params)
    return dataframe


########################################################################################################################
########################################          PARALLEL PROCESSING           ########################################
########################################################################################################################


def calculate_ttvm_signals(
        dataframes: dict[str, pd.DataFrame],
        start_date: str = "2010-01-01",
        params: TTVMParameters = TTVMParameters(),
        max_workers: Optional[int] = _cpu_amount
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """
    Calculates TTVM signals for multiple dataframes in parallel.

    This function processes a dictionary of dataframes concurrently using ProcessPoolExecutor,
    which significantly speeds up calculation for many tickers. Each ticker's data is
    processed independently to calculate TTVM signals.

    The function returns two dictionaries:
    1. TTVM dataframes by ticker (for individual analysis)
    2. Dataframes grouped by date (for cross-sectional analysis and portfolio construction)

    Args:
        dataframes (dict[str, pd.DataFrame]): Dictionary mapping ticker symbols to their OHLCV DataFrames.
        start_date (str): Start date for analysis in format 'YYYY-MM-DD'.
                          Only data after this date will be included in the grouped output.
        params (TTVMParameters): TTVM configuration parameters.
        max_workers (Optional[int]): Maximum number of worker processes. Defaults to CPU count.

    Returns:
        tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]: A tuple containing:
            - First dict: TTVM DataFrames for each ticker
              Keys: ticker symbols
              Values: DataFrames with OHLCV + ttvm + ttvm_smooth + signal columns

            - Second dict: DataFrames grouped by date for portfolio analysis
              Keys: date strings (YYYY-MM-DD)
              Values: DataFrames with all tickers' data for that date
              Structure per date:
              | ticker - id | open | high | low | close | volume | ttvm | signal |
              | :---------: | :--: | :--: | :-: | :---: | :----: | :--: | :----: |
              |     CDR     |  250 |  255 | 240 |  253  |   69k  |   3  |    2   |
              |     DBC     |  120 |  135 | 110 |  124  |   69k  |  -2  |    1   |

    Example:
        --> from indicator_handler import calculate_ttvm_signals, TTVMParameters
        --> from file_handler import read
        -->
        --> # Load data
        --> tickers = ["KGHM", "PKO", "CDR"]
        --> dataframes = read(tickers)
        -->
        --> # Calculate TTVM signals
        --> params = TTVMParameters(dema_span=10)
        --> ttvm_dfs, daily_dfs = calculate_ttvm_signals(dataframes, "2020-01-01", params)
        --> 
        --> # Analyze specific ticker
        --> kghm_signals = ttvm_dfs["KGHM"]
        --> print(kghm_signals[kghm_signals["signal"] == 2])  # Strong buy days
        --> 
        --> # Analyze specific date (all tickers)
        --> today = daily_dfs["2024-01-15"]
        --> buy_today = today[today["signal"] > 0]
        --> print(f"Buy signals today: {len(buy_today)}")
    """
    # Dla każdego Dataframe'u wyliczone zostaną sygnały kupna bazując na ttvm.

    worker_function = partial(_calculate_ttvm_signals, params=params)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        ttvm_iterable: Iterable[pd.DataFrame] = executor.map(worker_function, dataframes.values())

    ttvm_dataframes: dict[str, pd.DataFrame] = dict(zip(dataframes.keys(), ttvm_iterable))

    dataframes_by_date: dict[str, pd.DataFrame] = get_dataframes_by_date(
        dataframes=ttvm_dataframes,
        start_date=start_date
    )

    return ttvm_dataframes, dataframes_by_date


if __name__ == "__main__":
    pass
