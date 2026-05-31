"""
run_strategy.py — Skrypt uruchomieniowy strategii TTVM
=======================================================

SPIS TRYBÓW:
    1. BACKTEST       — pełna analiza historyczna + wykresy
    2. LIVE           — sugestie na jutrzejszą sesję + zapis do journal.json
    3. AKTUALIZACJA   — wprowadzenie zrealizowanych zleceń do open_positions.json
    4. WYKRES         — wykres TTVM dla wybranego tickera

WORKFLOW CODZIENNEGO UŻYTKOWANIA:
─────────────────────────────────
    [Po sesji, ~17:05]
        Krok 1. Ustaw AVAILABLE_CAPITAL w sekcji KONFIGURACJA LIVE.
        Krok 2. Odkomentuj run_live() w sekcji MAIN.
        Krok 3. Uruchom skrypt → wyświetlą się sugestie BUY/SELL na jutro.

    [Następny dzień rano, po realizacji zleceń przez brokera]
        Krok 4. Uzupełnij EXECUTED_BUYS i EXECUTED_SELLS w sekcji
                KONFIGURACJA AKTUALIZACJI danymi z potwierdzenia brokera.
        Krok 5. Odkomentuj run_update_positions() w sekcji MAIN.
        Krok 6. Uruchom skrypt → open_positions.json zostaje zaktualizowany.

URUCHAMIANIE:
    Zawsze z roota projektu:
        python run_strategy.py

    Nigdy jako:
        cd strategies/TTVM && python ../../run_strategy.py
    (spowoduje błąd importu strategies.TTVM)

GENEROWANE PLIKI:
    strategies/TTVM/open_positions.json  — aktualnie otwarte pozycje (auto)
    strategies/TTVM/journal.json         — historia dziennych decyzji (auto)
    strategies/TTVM/results/             — wykresy backtestu (auto, tryb BACKTEST)
    logs/YYYY_MM_DD.log                  — logi z danego dnia (auto)
"""

import logging

from datetime import datetime
from os.path import basename

from backend.namespace import ProjectPaths
from strategies.TTVM.ttvm import TTVMParameters
from strategies.TTVM.ttvm_strategy import TTVMStrategy


########################################################################################################################
########################################         KONFIGURACJA LOGOWANIA         ########################################
########################################################################################################################


def _setup_logging() -> None:
    """
    Konfiguruje logowanie do pliku (logs/YYYY_MM_DD.log) i na konsolę.

    Plik logu jest tworzony w folderze logs/ obok skryptu.
    Każde uruchomienie w tym samym dniu dopisuje do istniejącego pliku (tryb append).
    Folder logs/ jest tworzony automatycznie jeśli nie istnieje.

    Format pliku:    2024-01-15 17:05:32  INFO      ✅ ...
    Format konsoli:  INFO      ✅ ...
    """
    logs_folder = ProjectPaths().get_logs_path()
    logs_folder.mkdir(parents=True, exist_ok=True)

    log_filename    = datetime.now().strftime("%Y_%m_%d") + ".log"
    log_file_path   = logs_folder / log_filename

    file_formatter    = logging.Formatter(
        fmt     = "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt = "%Y-%m-%d %H:%M:%S"
    )
    console_formatter = logging.Formatter(
        fmt = "%(levelname)-8s  %(message)s"
    )

    file_handler = logging.FileHandler(log_file_path, mode='a', encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(file_formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    # console_handler.setLevel(logging.CRITICAL + 1)
    console_handler.setFormatter(console_formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    logging.info(
        f" ✅ {basename(__file__)} --- Logowanie skonfigurowane. "
        f"Plik logu: logs/{log_filename}"
    )


########################################################################################################################
########################################            TRYB BACKTEST                 ######################################
########################################################################################################################


def run_backtest(strategy: TTVMStrategy) -> None:
    """
    Uruchamia pełną analizę historyczną: backtest + raport diagnostyczny + 6 wykresów.

    Kiedy używać:
        - Pierwsze uruchomienie — sprawdź parametry i jakość sygnałów.
        - Po zmianie TTVM_PARAMS — porównaj wyniki.
        - Walidacja kwartalna — sprawdź czy edge strategii nie maleje.

    Co generuje:
        - Tabela metryk na konsoli (Sharpe, CAGR, Win Rate, Max DD, …)
        - Raport diagnostyczny per-ticker (P&L, survivorship bias)
        - 6 wykresów w strategies/TTVM/results/:
            equity_curve.html, drawdown_chart.html,
            monthly_returns_heatmap.png, returns_distribution.png,
            rolling_sharpe_sortino.html, underwater_plot.png

    Czas wykonania:
        ~2–5 minut dla pełnego universum z danych od 2020 r.
        ProcessPoolExecutor przyspiesza obliczenia TTVM na wielu CPU.
    """
    logging.info(f" ✅ {basename(__file__)} --- {'═' * 50}")
    logging.info(f" ✅ {basename(__file__)} --- TRYB: BACKTEST")
    logging.info(f" ✅ {basename(__file__)} --- Kapitał: {BACKTEST_CAPITAL:.2f} PLN  |  Od: {START_DATE}")
    logging.info(f" ✅ {basename(__file__)} --- {'═' * 50}")

    strategy.load_data()
    strategy.generate_signals()

    results, trades_log = strategy.run_full_analysis(save_charts = True, caller_file = __file__)

    if not results:
        logging.error(f" ❌ {basename(__file__)} --- Backtest nie zwrócił wyników.")
        return

    separator = "─" * 53
    print()
    print(f"  ╔{separator}╗")
    print(f"  ║{' WYNIKI BACKTESTU — PODSUMOWANIE':^53}║")
    print(f"  ╠{separator}╣")
    print(f"  ║  Kapitał startowy    {BACKTEST_CAPITAL:>18,.2f} PLN\t\t\t║")
    print(f"  ║  Kapitał końcowy     {results.get('final_equity', 0):>18,.2f} PLN\t\t\t║")
    print(f"  ╠{separator}╣")
    print(f"  ║  Total Return        {results.get('total_return', 0):>18.2%}    \t\t\t║")
    print(f"  ║  CAGR                {results.get('cagr', 0):>18.2%}    \t\t\t║")
    print(f"  ╠{separator}╣")
    print(f"  ║  Sharpe Ratio        {results.get('sharpe_ratio', 0):>18.2f}    \t\t\t║")
    print(f"  ║  Sortino Ratio       {results.get('sortino_ratio', 0):>18.2f}    \t\t\t║")
    print(f"  ║  Calmar Ratio        {results.get('calmar_ratio', 0):>18.2f}    \t\t\t║")
    print(f"  ╠{separator}╣")
    print(f"  ║  Max Drawdown        {results.get('max_drawdown', 0):>18.2%}    \t\t\t║")
    print(f"  ║  Win Rate            {results.get('win_rate', 0):>18.2%}    \t\t\t║")
    print(f"  ║  Profit Factor       {results.get('profit_factor', 0):>18.2f}    \t\t\t║")
    print(f"  ╠{separator}╣")
    print(f"  ║  Łączne transakcje   {results.get('total_trades', 0):>18}    \t\t\t║")
    print(f"  ║  Max. straty z rzędu {results.get('max_consecutive_losses', 0):>18}    \t\t\t║")
    print(f"  ║  Śr. czas trzymania  {results.get('avg_holding_period', 0):>16.1f} dni\t\t\t║")
    print(f"  ╚{separator}╝")
    print(f"\n  Wykresy → strategies/TTVM/results/\n")

    logging.info(
        f" ✅ {basename(__file__)} --- Backtest zakończony. "
        f"Sharpe={results.get('sharpe_ratio', 0):.2f}, "
        f"CAGR={results.get('cagr', 0):.2%}, "
        f"MaxDD={results.get('max_drawdown', 0):.2%}"
    )


########################################################################################################################
########################################            TRYB LIVE                     ######################################
########################################################################################################################


def run_live(strategy: TTVMStrategy, available_capital: float, journal_path: str) -> None:
    """
    Generuje sugestie BUY/SELL na następną sesję i zapisuje decyzję do journal.json.

    Kiedy używać:
        Codziennie po zamknięciu sesji GPW (~17:05–17:30).
        stooq.pl aktualizuje dane T+1 — uruchamiaj następnego dnia rano
        jeśli potrzebujesz danych z dzisiejszej sesji w sygnałach.

    Co robi:
        1. Ładuje dane (z cache lub pobiera świeże z stooq.pl).
        2. Oblicza sygnały TTVM dla wszystkich tickerów.
        3. Wyświetla sugestie SELL i BUY z szacowanymi kwotami i liczbą akcji.
        4. Zapisuje decyzję do journal.json (wpis z datą dzisiejszą).

    Uwaga o open_positions.json:
        Tickery z otwartymi pozycjami NIE pojawią się w sugestiach BUY.
        Tickery z sygnałem STRONG_SELL pojawią się w sugestiach SELL.
        Plik jest automatycznie odczytywany z OPEN_POSITIONS_PATH.
    """
    logging.info(f" ✅ {basename(__file__)} --- {'═' * 50}")
    logging.info(f" ✅ {basename(__file__)} --- TRYB: LIVE — sugestie na następną sesję")
    logging.info(f" ✅ {basename(__file__)} --- Dostępny kapitał: {available_capital:.2f} PLN")
    logging.info(f" ✅ {basename(__file__)} --- {'═' * 50}")

    strategy.load_data()
    strategy.generate_signals()

    suggestions = strategy.get_suggestions(available_capital=available_capital)

    if suggestions.empty:
        print("\n  Brak sygnałów STRONG_BUY / STRONG_SELL na następną sesję.")
        print("  Journal nie zostanie zaktualizowany.\n")
        logging.info(f" ✅ {basename(__file__)} --- Brak sygnałów — journal bez zmian.")
        return

    # --- Wyświetl tabelę sugestii ---
    sell_rows   = suggestions[suggestions["action"] == "SELL"]
    buy_rows    = suggestions[suggestions["action"] == "BUY"]
    signal_date = suggestions["signal_date"].iloc[0]

    print()
    print(f"  ┌─ SUGESTIE NA NASTĘPNĄ SESJĘ ─────────────────────────────┐")
    print(f"  │  Data sygnału: {signal_date}   Kapitał: {available_capital:,.0f} PLN")
    print(f"  ├──────────────────────────────────────────────────────────┤")

    if not sell_rows.empty:
        print(f"  │  SPRZEDAJ:")
        for row in sell_rows.itertuples():
            print(f"  │    {row.Index:<8}  close: {row.close:>8.2f} PLN  (STRONG_SELL)")

    if not sell_rows.empty and not buy_rows.empty:
        print(f"  │")

    if not buy_rows.empty:
        total_budget = buy_rows["budget_pln"].sum()
        print(f"  │  KUP:  (łącznie {total_budget:,.0f} PLN)")
        for row in buy_rows.itertuples():
            if row.budget_pln > 0:
                print(
                    f"  │    {row.Index:<8}  "
                    f"budżet: {row.budget_pln:>7.0f} PLN  "
                    f"~{row.amount:>7.2f} akcji  "
                    f"close: {row.close:>7.2f} PLN"
                )
            else:
                print(
                    f"  │    {row.Index:<8}  "
                    f"POMINIĘTY — budżet poniżej minimum {strategy.min_position_size:.0f} PLN"
                )

    print(f"  └──────────────────────────────────────────────────────────┘")
    print()

    # --- Zapisz decyzję do journal.json ---
    entry = strategy.record_daily_decision(
        available_capital = available_capital,
        journal_path      = journal_path
    )

    if entry:
        buy_count     = len(entry.get("buys", []))
        sell_count    = len(entry.get("sells", []))
        capital_after = entry.get("capital_after", available_capital)

        print(f"  Decyzja zapisana → {journal_path}")
        print(f"  Kapitał po rezerwacji: {capital_after:,.2f} PLN")
        print(f"  Transakcje do realizacji: {sell_count} SELL, {buy_count} BUY\n")

        logging.info(
            f" ✅ {basename(__file__)} --- Decyzja zapisana do journal. "
            f"Buys: {buy_count}, Sells: {sell_count}, "
            f"Kapitał: {available_capital:.2f} → {capital_after:.2f} PLN."
        )
    else:
        logging.warning(
            f" ⚠️ {basename(__file__)} --- record_daily_decision() nie zwrócił wpisu. "
            f"Sprawdź logi — wpis może już istnieć dla dzisiejszej daty."
        )


########################################################################################################################
########################################        TRYB AKTUALIZACJI POZYCJI         ######################################
########################################################################################################################


def run_update_positions(strategy: TTVMStrategy, buys: list[dict], sells: list[str]) -> None:
    """
    Aktualizuje open_positions.json po faktycznej realizacji zleceń przez brokera.

    Kiedy używać:
        Następnego dnia rano, gdy broker potwierdził realizację zleceń z otwarcia.
        Uruchamiaj po każdej sesji, w której cokolwiek zostało kupione lub sprzedane.

    Przed uruchomieniem:
        Uzupełnij buys i sells na górze pliku (sekcja KONFIGURACJA)
        danymi z potwierdzenia brokera. Jeśli zlecenie nie zostało zrealizowane —
        po prostu go tam nie wpisuj.

    Co robi:
        - Dodaje kupione pozycje do open_positions.json.
        - Usuwa sprzedane pozycje z open_positions.json.
        - Wyświetla aktualny stan portfela po aktualizacji.
    """
    if not buys and not sells:
        print()
        print("  Brak transakcji do wprowadzenia.")
        print("  Uzupełnij EXECUTED_BUYS i EXECUTED_SELLS w sekcji KONFIGURACJA AKTUALIZACJI.")
        print()
        logging.warning(
            f" ⚠️ {basename(__file__)} --- run_update_positions() wywołany "
            f"bez transakcji. Uzupełnij EXECUTED_BUYS / EXECUTED_SELLS."
        )
        return

    logging.info(f" ✅ {basename(__file__)} --- {'═' * 50}")
    logging.info(f" ✅ {basename(__file__)} --- TRYB: AKTUALIZACJA POZYCJI")
    logging.info(
        f" ✅ {basename(__file__)} --- "
        f"BUY: {len(buys)}, SELL: {len(sells)}"
    )
    logging.info(f" ✅ {basename(__file__)} --- {'═' * 50}")

    updated_positions = strategy.update_open_positions(
        buys  = buys,
        sells = sells
    )

    print()
    print(f"  ┌─ AKTUALNY STAN OTWARTYCH POZYCJI ────────────────────────┐")

    if updated_positions:
        for ticker, position in updated_positions.items():
            entry_value = position["shares"] * position["entry_price"]
            print(
                f"  │  {ticker:<8}  "
                f"{position['shares']:>8.4f} akcji  "
                f"@ {position['entry_price']:>8.2f} PLN  "
                f"= {entry_value:>8.0f} PLN  "
                f"(od {position['entry_date']})"
            )
    else:
        print(f"  │  Brak otwartych pozycji.")

    print(f"  └──────────────────────────────────────────────────────────┘")
    print(f"\n  Plik zaktualizowany → {OPEN_POSITIONS_PATH}\n")

    logging.info(
        f" ✅ {basename(__file__)} --- Pozycje zaktualizowane. "
        f"Otwartych: {len(updated_positions)}."
    )


########################################################################################################################
########################################         TRYB WYKRES TICKERA              ######################################
########################################################################################################################


def run_plot_ticker(ticker: str, strategy: TTVMStrategy, save_to_file: bool = False) -> None:
    """
    Generuje wykres TTVM dla wybranego tickera.

    Kiedy używać:
        Inspekcja jakości sygnałów dla konkretnej spółki bez pełnego backtestów.
        Przydatne przed ręczną decyzją inwestycyjną.

    Args:
        ticker (str): Symbol GPW bez .WA, np. "KGHM", "PKO", "CDR".
        save_to_file (bool): True = zapisz jako HTML do results/, False = otwórz w przeglądarce.
    """
    logging.info(f" ✅ {basename(__file__)} --- TRYB: WYKRES TICKERA — {ticker}")

    strategy.load_data()
    strategy.generate_signals()

    figure = strategy.plot_strategy_chart(
        ticker       = ticker,
        save_to_file = save_to_file,
        caller_file  = __file__
    )

    if figure is not None:
        figure.show()
        logging.info(f" ✅ {basename(__file__)} --- Wykres dla {ticker} wyświetlony.")
    elif not save_to_file:
        logging.error(f" ❌ {basename(__file__)} --- Nie udało się wygenerować wykresu dla {ticker}.")


########################################################################################################################
########################################                  MAIN                    ######################################
########################################################################################################################


if __name__ == "__main__":
    _setup_logging()

########################################################################################################################
########################################         KONFIGURACJA STRATEGII         ########################################
########################################################################################################################

    # Lista tickerów GPW (bez sufiksu .WA). Przykład ręczny: TICKERS = ["KGH", "PKO", "CDR", "11B", "LPP", "PZU", "PKN"]
    TICKERS: list[str] | None = None


    # Data początkowa — historyczne dane załadowane od tej daty.
    START_DATE = "2020-01-01"


    # Kapitał startowy w PLN — używany wyłącznie w trybie BACKTEST.
    BACKTEST_CAPITAL = 10000.0


    # Ułamek gotówki przeznaczony na każdy sygnał STRONG_BUY.
    # Przykład: 0.15 przy gotówce 8000 PLN = 1200 PLN na sygnał (przed cap-em).
    POSITION_FRACTION = 0.15


    # Twardy limit: maksymalnie X% gotówki na jedną pozycję.
    # Chroni przed nadmierną koncentracją gdy position_fraction > max_single_position_pct.
    MAX_SINGLE_POSITION_PCT = 0.20


    # Maksymalne dzienne zaangażowanie gotówki (wszystkie sygnały łącznie).
    # Jeśli łączny budżet przekroczy ten limit, budżety są skalowane proporcjonalnie.
    MAX_TOTAL_DAILY_EXPOSURE = 0.40


    # Minimalna wartość pozycji w PLN.
    # Sygnały, których budżet spada poniżej tego progu, są pomijane w całości.
    MIN_POSITION_SIZE = 450.0


    # Minimalne dzienne obroty tickera (liczba akcji/dzień).
    # Tickery poniżej progu są odfiltrowane przed generowaniem sygnałów.
    MIN_VOLUME = 10000


    # Minimalna średnia cena zamknięcia (PLN).
    # Eliminuje groszowe akcje z wysokim spreadem i slippage.
    MIN_AVG_CLOSE = 20.0  # 18.5 # 25.0 # 20.0


    # Maksymalny jednodzienny zwrot tickera (ułamek, np. 0.15 = 15%).
    # Eliminuje tickery z lukami po splitach, ESPI lub niskim wolumenie.
    MAX_SINGLE_DAY_RETURN = 0.50  # 0.85 # 0.30 # 0.50


    # Parametry wskaźnika TTVM:
    TTVM_PARAMS = TTVMParameters(
        dema_span=10, # — wygładzanie DEMA (niższy = więcej sygnałów, wyższy = mniej)
        signal_distance=7, # — minimalna odległość między sygnałami (dni)
        signal_prominence=0.5 # — próg wykrywania ekstremów (wyższy = tylko wyraźne sygnały)
    )

    # Ścieżki plików pomocniczych (względem roota projektu):
    OPEN_POSITIONS_PATH = "./open_positions.json"
    JOURNAL_PATH = "./journal.json"

    # Wolna gotówka do obrotu.
    AVAILABLE_CAPITAL: float = 5408.42

    EXECUTED_BUYS: list[dict] = [
        # {"ticker": "ASE",  "shares": 15, "entry_price":  64.00,  "entry_date": "2026-03-17"},
        # {"ticker": "KGH",  "shares": 5.1072, "entry_price":  293.70,  "entry_date": "2026-03-12"},
        # {"ticker": "DBC",  "shares": 17.8571, "entry_price":  84.00,  "entry_date": "2026-03-12"},
    ]

    EXECUTED_SELLS: list[str] = [
        # "LWB",
        # "11B",
    ]

    strategy = TTVMStrategy(
        tickers                  = TICKERS,
        start_date               = START_DATE,
        backtest_capital         = BACKTEST_CAPITAL,
        position_fraction        = POSITION_FRACTION,
        max_single_position_pct  = MAX_SINGLE_POSITION_PCT,
        max_total_daily_exposure = MAX_TOTAL_DAILY_EXPOSURE,
        min_position_size        = MIN_POSITION_SIZE,
        min_volume               = MIN_VOLUME,
        min_avg_close            = MIN_AVG_CLOSE,
        max_single_day_return    = MAX_SINGLE_DAY_RETURN,
        ttvm_params              = TTVM_PARAMS,
        open_positions_path      = OPEN_POSITIONS_PATH
    )

    # TRYB 1: Pełna analiza historyczna
    # run_backtest(strategy=strategy)

    # TRYB 2: Sugestie na następną sesję GPW
    run_live(strategy=strategy, available_capital=AVAILABLE_CAPITAL, journal_path=JOURNAL_PATH)

    # TRYB 3: Aktualizacja open_positions.json po realizacji zleceń przez brokera.
    # run_update_positions(strategy=strategy, buys=EXECUTED_BUYS, sells=EXECUTED_SELLS)

    # TRYB 4: Wykres TTVM dla wybranego tickera.
    # run_plot_ticker("XTB", strategy=strategy, save_to_file=False)