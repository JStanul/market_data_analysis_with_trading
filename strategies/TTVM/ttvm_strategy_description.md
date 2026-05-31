# Strategia TTVM — Multi-Ticker Contrarian Trading

---

## 1. DOKUMENTACJA STRATEGII

**Strategia:** TTVM Multi-Ticker Portfolio

---

### ZASADA DZIAŁANIA

Strategia opiera się na kompozytowym wskaźniku **TTVM (Trend, Timing, Volatility, Money Flow)**,
który łączy cztery wymiary rynku w jeden syntetyczny sygnał skalarny.
Wskaźnik jest **kontrariański z założenia**: celowo odwraca komponent trendu (poprzez odjęcie),
dzięki czemu:

- **Osiąga maksimum lokalnie** gdy rynek panikuje — ceny spadają, zmienność rośnie, wolumen jest duży
  i wskaźniki wykupienia są w strefie wyprzedania → sygnał BUY.
- **Osiąga minimum lokalnie** gdy rynek euforyzuje — ceny rosną, zmienność spada, wolumen jest niski
  i wskaźniki są w strefie wykupienia → sygnał SELL.

#### Przepływ przetwarzania danych

```
OHLCV (stooq.pl / yfinance)
    │
    ▼ ttvm.py :: _calculate_ttvm_score()
    │
    ├─► _calculate_trend_score()      → EMA(20), SMMA(50), SMA(200), MACD(12,26,9), ATR(22)
    ├─► _calculate_timing_score()     → Stochastic(14,3,3), RSI(14)
    ├─► _calculate_volatility_score() → Bollinger Bands(20,2)
    └─► _calculate_money_flow_score() → MFI(21)
          │
          │  TTVM = timing + volatility + money_flow − trend
          ▼
    ttvm_smooth = DEMA(span=10) na surowym TTVM   ← indicator_handler.calculate_fda()
          │
          ▼ _detect_ttvm_signals()
    FAZA 1: scipy.signal.find_peaks() — precyzyjne ekstrema
    FAZA 2: rolling_max / rolling_min (okno signal_distance=7) — wczesne ostrzeżenie
          │
          ▼ signal ∈ {2, 1, 0, −1, −2}
```

#### Obliczanie komponentów TTVM

**Komponent Trend** (`_calculate_trend_score`)
mierzy kierunek i siłę trendu przez cztery składowe:

1. **Położenie ceny względem średnich** (EMA20, SMMA50, SMA200):
   różnica `(close − MA) / ATR` normalizuje wynik do jednostek zmienności,
   następnie `tanh()` spłaszcza wartości do przedziału (−1, 1).
   Wagi: EMA 0.15, SMMA 0.09, SMA 0.06 — im wolniejsza średnia, tym mniejszy wpływ.

2. **Nachylenie średnich**: 5-dniowa różnica procentowa `diff(5) / shift(5)` porównywana
   do oczekiwanego nachylenia `(mean + std) / 2`. Normalizacja przez `tanh()`.

3. **Dopasowanie (alignment)** EMA–SMMA i SMMA–SMA: wykrywa chaotyczne splątanie
   średnich, które obniża wiarygodność sygnału trendu. Wagi 0.10 każde.

4. **Momentum MACD**: `(MACD − signal_line) / ATR`, `tanh()`, waga 0.20.

Trend jest **odejmowany** w finalnej formule TTVM — to odwróci wskaźnik i czyni go kontrariańskim.

**Komponent Timing** (`_calculate_timing_score`)
wykrywa wykupienie/wyprzedanie przez dwa oscylatory (waga 50%/50%):

- **Stochastic(14,3,3)**: liniowa interpolacja `np.interp` mapuje wartości [0, 20, 50, 80, 100]
  na [1, 0.5, 0, −0.5, −1]. Bonus ±0.5 za przecięcie linii K i D, wynik ograniczony `np.clip`.
- **RSI(14)**: analogiczna interpolacja [0, 30, 50, 70, 100] → [1, 0.5, 0, −0.5, −1].
  Momentum bonus ±0.2 za rosnący/malejący RSI. Wynik `np.clip(−1, 1)`.

Oba wskaźniki zwracają wartości z zakresu [−1, 1], gdzie +1 oznacza skrajne wyprzedanie
(sygnał potencjalnego wzrostu), a −1 skrajne wykupienie (sygnał korekty).

**Komponent Volatility** (`_calculate_volatility_score`)
ocenia pozycję ceny względem Bollinger Bands(20,2) i szerokość wstęg:

- **%B** (position score): `(close − bbb) / (tbb − bbb)` interpolowany [0, 0.5, 1] → [0.5, 0, −0.5].
  Cena przy dolnej wstędze → +0.5 (panika), przy górnej → −0.5 (euforia).
- **Bandwidth ratio**: `bandwidth / SMA(bandwidth, 6×period)` porównuje aktualną szerokość
  do 6-miesięcznej średniej. Interpolacja [0.5, 0.8, 1.5, 2.5] → [0.5, 0.2, −0.2, −0.5].
  Ścieśnione wstęgi (niska zmienność) → wkrótce wybicie; szerokie wstęgi → wysoka zmienność.

**Komponent Money Flow** (`_calculate_money_flow_score`)
mierzy presję kupna/sprzedaży przez MFI(21):

- Interpolacja MFI [0, 20, 50, 80, 100] → [0.8, 0.48, 0, −0.48, −0.8].
- Bonus ±0.2 jeśli MFI rośnie względem 5 dni temu (`mfi > mfi.shift(5)`).
- Zakresy wynikowe: około [−1.0, 1.0].

**Finalna formuła:**
```
TTVM = timing_score + volatility_score + money_flow_score − trend_score
```
Zakres teoretyczny: [−4, +4]. Wartość +4 oznacza skrajną panikę (silny sygnał kupna),
−4 — skrajną euforię (silny sygnał sprzedaży).

#### Wygładzanie — DEMA

Surowy TTVM jest wygładzany przez **DEMA (Double Exponential Moving Average)**
zaimplementowaną jako `indicator_handler.calculate_fda(span=10)`:
```
ema1 = EMA(ttvm, span=10)
ema2 = EMA(ema1, span=10)
ttvm_smooth = 2 × ema1 − ema2
```
DEMA redukuje szum bez lookahead bias (FFT używałby przyszłych danych). Przeszłe wartości
nie zmieniają się przy dołączeniu nowych danych — warunek konieczny dla backtestu bez lookahead.

#### Detekcja sygnałów — dwie fazy

**FAZA 1 — Precyzyjne sygnały (STRONG):**
`scipy.signal.find_peaks(ttvm_smooth, distance=7, prominence=0.5)` — matematycznie precyzyjne
lokalne maksima TTVM → `SIGNAL_STRONG_BUY = 2`.
`find_peaks(−ttvm_smooth, ...)` — lokalne minima → `SIGNAL_STRONG_SELL = −2`.

**FAZA 2 — Sygnały wczesnego ostrzeżenia (BUY/SELL):**
Rolling max/min z oknem `signal_distance=7` wykrywa zbliżanie się do ekstremum:
- Jeśli wartości z ostatnich 3 dni (shift 0, 1, 2) pokrywają się z rolling_max
  ORAZ `ttvm_smooth > 0` → `SIGNAL_BUY = 1`.
- Analogicznie dla rolling_min ORAZ `ttvm_smooth < 0` → `SIGNAL_SELL = −1`.

Kolejność przypisywania: najpierw BUY/SELL (gdy signal==0), potem STRONG BUY/SELL (nadpisują).

#### Realizacja sygnałów w backteście

Sygnał z dnia T jest realizowany na **otwarciu dnia T+1** (brak lookahead bias).
Pętla po datach przechowuje `previous_daily_data` i przetwarza sygnały z poprzedniego dnia.

#### Position sizing

Dynamiczne, obliczane każdego dnia dla aktywnych sygnałów STRONG_BUY:
```
per_signal_budget = min(
    cash × position_fraction,        # 15% na każdy sygnał osobno
    cash × max_single_position_pct   # twardy limit 10% na pozycję
)
```
Jeśli suma `per_signal_budget × buy_signal_count` przekracza `max_total_daily_exposure × cash` (40%),
budżety są proporcjonalnie skalowane w dół.
Sygnały, których budżet spada poniżej `min_position_size` (500 PLN), są pomijane w całości.

Wynik: liczba akcji `shares = (per_signal_budget − buy_cost) / entry_price`.

#### Logika zamknięcia pozycji

Tylko sygnał `SIGNAL_STRONG_SELL = −2` zamyka pozycję. Sygnały BUY/SELL (1/−1) są wyłącznie
wskazówkami wizualnymi i nie wywołują transakcji w backteście.

#### Filtrowanie tickers (load_data)

Przed generowaniem sygnałów każdy ticker jest filtrowany przez trzy kryteria:
- `average_volume >= min_volume` (domyślnie 10 000 akcji/dzień)
- `average_close >= minimal_average_close` (domyślnie 20 PLN)
- `max_1d_return <= max_single_day_return` (domyślnie 20%) — eliminuje luki po splicie/ESPI

---

### HIPOTEZA RYNKOWA

- **Co eksploituje:** Mean reversion na poziomie kompozytowym. Rynki przesadnie reagują
  krótkoterminowo — TTVM identyfikuje momenty maksymalnej paniki (dołki ceny) i euforii
  (szczyty), które historycznie poprzedzają odwrócenie trendu.

- **Dlaczego to działa:**
  Behawioralnie — inwestorzy reagują emocjonalnie, co prowadzi do overshootów.
  Technicznie — połączenie czterech niezależnych wymiarów (trend, timing, volatility, money flow)
  eliminuje szum i tworzy sygnał bardziej wiarygodny niż pojedyncze wskaźniki.
  DEMA wygładza bez lookahead, `find_peaks` wymaga minimalnego odstępu między sygnałami (7 dni)
  — redukuje overtrading.

- **Działa najlepiej w:** Volatile i ranging markets z wyraźnymi cyklami boom-bust.
  Potrzebuje zmienności, aby TTVM osiągało wyraźne ekstrema.

- **Oczekiwany horyzont:** Adaptacyjny — od swing trading (2–10 dni) do position trading (>10 dni),
  zależnie od kiedy pojawi się sygnał STRONG_SELL zamykający pozycję.

---

### ZAŁOŻENIA

- **Minimalna płynność:** wolumen > 10 000 akcji/dzień (filtrowanie przed backtestem)
- **Minimalna cena:** average close >= 20 PLN (eliminacja groszowych akcji z dużym spreadem)
- **Godziny handlu:** GPW 09:00–17:00 CET, fixing otwarcia 08:30
- **Typ danych:** dzienne OHLCV
- **Źródło danych:**
  - Główne: stooq.pl (historia od ~2000 r., aktualizacja T+1, bezpłatne)
  - Backup: yfinance (symbole z sufiksem .WA, możliwe braki dla małych spółek)
- **Potencjalne problemy źródła:**
  - stooq.pl: opóźnienie T+1 (nie intraday)
  - yfinance: braki danych dla mniejszych spółek GPW
  - Luki cenowe po komunikatach ESPI (raporty, fuzje, zmiany zarządu)
  - Niski wolumen w lipcu-sierpniu i grudniu — wzrasta spread/slippage

---

### WARUNKI, W KTÓRYCH STRATEGIA NIE DZIAŁA

1. **Silny, długotrwały trend bez korekt** (np. WIG20 +15% przez Q1 2024 bez korekty >3%)
   TTVM generuje sygnały SELL przy wciąż rosnących cenach. Wskaźniki timing (RSI, Stochastic)
   mogą przez kilka tygodni wskazywać wykupienie bez korekty — generują fałszywe sygnały sprzedaży.
   Brak korekty = brak mean reversion = strategia nie zarabia lub traci okazje.

2. **Niski wolumen w wakacje (lipiec-sierpień) i przed świętami (grudzień)**
   Spread może wzrosnąć do 0.5–1.5% zamiast typowych 0.1–0.5% dla WIG20.
   Koszty transakcyjne pochłaniają potencjalny zysk, szczególnie dla spółek z mWIG40/sWIG80.

3. **Gwałtowne luki cenowe po komunikatach ESPI (gap >5%)**
   Sygnał generowany na zamknięciu dnia T nie odzwierciedla ceny otwarcia T+1.
   Realizacja zakupu/sprzedaży może być 5–15% gorsza niż zakładana.
   Maksymalny filtr single-day return (20%) eliminuje tylko historyczne anomalie, nie chroni
   przed przyszłymi lukami w tickers, które dotychczas były stabilne.

4. **Małe spółki przy granicy filtra (wolumen 10 000–20 000 akcji/dzień)**
   Spread średnio 0.4–0.8%, slippage 0.1–0.2%. Koszt rundy ~1.0–2.0% przy budżecie 500 PLN
   = 5–10 PLN — wymaga zysku >2%, żeby transakcja była opłacalna.
   Przy niskim średnim zysku na transakcję koszty mogą zlikwidować cały edge strategii.

5. **Zmiany reżimu rynkowego** (np. środowisko wysokich stóp NBP 2023–2024)
   Strategia kalibrowana na danych 2010–2022 (era niskich stóp, QE) może nie generalizować
   w nowym środowisku. Korelacje sektorów się zmieniają — banki reagują inaczej na wysokie stopy,
   deweloperzy słabną przy wyższych kosztach kredytu. Mean reversion może być słabsze lub opóźnione.

6. **Koncentracja sektorowa sygnałów**
   Jeśli jednego dnia większość sygnałów STRONG_BUY pochodzi z jednego sektora (np. gaming po
   krachu tech), całe dostępne `max_total_daily_exposure` (40% kapitału) może trafić do
   jednego sektora. Brak dywersyfikacji sektorowej w position sizing — przy dalszych
   spadkach sektora nie ma mechanizmu stop-loss.

7. **Sensitivity parametru dema_span**
   `dema_span=10` wygładza TTVM w konkretny sposób. Zmiana do 8 lub 12 może
   radykalnie zmienić liczbę sygnałów (±30–40%), co bezpośrednio wpływa na CAGR i Sharpe.
   Jeśli tylko `dema_span=10` daje akceptowalny Sharpe, a sąsiednie wartości nie — to sygnał
   overfittingu do danych treningowych.

---

## 2. WYMAGANE WSKAŹNIKI

Wszystkie wskaźniki wywoływane są z `backend.indicator_handler` lub obliczane wewnątrz `ttvm.py`.

### Komponent Trend (`ttvm._calculate_trend_score`):
- `EMA(20)` → `indicator_handler.calculate_ema(dataframe["close"], 20)`
- `SMMA(50)` → `indicator_handler.calculate_smma(dataframe["close"], 50)`
- `SMA(200)` → `indicator_handler.calculate_sma(dataframe["close"], 200)`
- `MACD(12, 26, 9)` → `indicator_handler.calculate_macd(dataframe["close"], 12, 26, 9)`
- `ATR(22)` → `indicator_handler.calculate_atr(dataframe, 22)` — normalizacja wszystkich składowych

### Komponent Timing (`ttvm._calculate_timing_score`):
- `Stochastic(14, 3, 3)` → `indicator_handler.calculate_stochastic_oscillator(dataframe, 14, 3, 3)`
- `RSI(14)` → `indicator_handler.calculate_rsi(dataframe["close"], 14)`

### Komponent Volatility (`ttvm._calculate_volatility_score`):
- `Bollinger Bands(20, 2)` → `indicator_handler.calculate_bollinger_band(dataframe["close"], period=20, std=2)`
- `SMA(6×20=120)` → `indicator_handler.calculate_sma(bandwidth, 120)` — dla bandwidth ratio

### Komponent Money Flow (`ttvm._calculate_money_flow_score`):
- `MFI(21)` → `indicator_handler.calculate_mfi(dataframe, 21)`

### Wygładzanie TTVM (`ttvm._calculate_ttvm_signals`):
- `DEMA(span=10)` → `indicator_handler.calculate_fda(dataframe["ttvm"], span=10)`

### Detekcja sygnałów (`ttvm._detect_ttvm_signals`):
- `scipy.signal.find_peaks(ttvm_smooth, distance=7, prominence=0.5)` — lokalne maksima (BUY)
- `scipy.signal.find_peaks(−ttvm_smooth, distance=7, prominence=0.5)` — lokalne minima (SELL)
- `rolling(window=7).max()` / `rolling(window=7).min()` — wczesne ostrzeżenie

### Kolumny w DataFrame po obliczeniu TTVM:
- `ttvm` — surowy wynik TTVM (zakres ~[−4, +4])
- `ttvm_smooth` — DEMA-wygładzony TTVM
- `signal` — sygnał handlowy: −2, −1, 0, 1, 2

---

## 3. REGUŁY WEJŚCIA I WYJŚCIA

### WEJŚCIE

**STRONG_BUY (signal = 2)** — `find_peaks(ttvm_smooth, distance=7, prominence=0.5)` → lokalne maksimum.
Pozycja otwierana **wyłącznie** na STRONG_BUY. Sygnał BUY (1) jest wizualnym ostrzeżeniem — nie otwiera pozycji w backteście.

**BUY (signal = 1)** — wczesne ostrzeżenie: jedna z trzech ostatnich wartości `ttvm_smooth`
jest równa `rolling_max(okno=7)` ORAZ `ttvm_smooth > 0`.

### WYJŚCIE

**STRONG_SELL (signal = −2)** — `find_peaks(−ttvm_smooth, distance=7, prominence=0.5)` → lokalne minimum.
Pozycja zamykana **wyłącznie** na STRONG_SELL. Sygnał SELL (−1) nie zamyka pozycji.

**SELL (signal = −1)** — wczesne ostrzeżenie: jedna z trzech ostatnich wartości `ttvm_smooth`
jest równa `rolling_min(okno=7)` ORAZ `ttvm_smooth < 0`.

### REALIZACJA SYGNAŁÓW

**KRYTYCZNE — brak lookahead bias:**

- Sygnał z dnia T → realizacja na **otwarciu dnia T+1**
- Pętla backtestu: `previous_daily_data` przechowuje dane dnia T; transakcje zawierane są po `open` dnia T+1
- Nigdy nie handlujemy na zamknięciu dnia, na którym sygnał został wygenerowany

```
Dzień T:   compute ttvm → signal = 2 (STRONG_BUY)
Dzień T+1: buy at open[T+1]
```

### KONWENCJA SYGNAŁÓW

```python
SIGNAL_STRONG_BUY  =  2  # Lokalne maksimum TTVM — panic selling reversal
SIGNAL_BUY         =  1  # Zbliżanie się do maksimum — wczesne ostrzeżenie
SIGNAL_HOLD        =  0  # Brak sygnału — trzymaj pozycje
SIGNAL_SELL        = -1  # Zbliżanie się do minimum — wczesne ostrzeżenie
SIGNAL_STRONG_SELL = -2  # Lokalne minimum TTVM — euphoria reversal
```

---

## 4. ZARZĄDZANIE RYZYKIEM

### Position Sizing

Dynamiczne — obliczane per dzień na podstawie aktualnego stanu gotówki i liczby sygnałów:

```
per_signal_budget = min(
    cash × position_fraction,        # domyślnie 15% na każdy sygnał osobno
    cash × max_single_position_pct   # twardy cap 10% na jedną pozycję
)

Jeśli total_budget = per_signal_budget × N > cash × 0.40:
    per_signal_budget = (cash × 0.40) / N         # skalowanie w dół
```

Jeśli `per_signal_budget < min_position_size` (500 PLN) → wszystkie sygnały danego dnia pomijane.

Przykład (cash=8 000 PLN, 4 sygnały):
- `8000 × 0.15 = 1200 PLN` vs. `8000 × 0.10 = 800 PLN` → `min(1200, 800) = 800 PLN`
- Total: `800 × 4 = 3200 PLN` = `8000 × 0.40 = 3200 PLN` → na granicy limitu, bez skalowania
- `800 PLN >= 500 PLN` → pozycje otwierane

### Stop-Loss

**Brak tradycyjnego stop-loss ATR.**
Strategia polega wyłącznie na sygnałach wyjścia TTVM (STRONG_SELL). TTVM osiąga
minimum lokalnie gdy cena osiąga szczyt — to naturalny mechanizm exit.

Tradycyjny stop-loss ATR mógłby wyrzucić pozycję przed realizacją mean reversion
(TTVM może jeszcze nie osiągnąć minimum pomimo chwilowego ruchu cenowego).

**Konsekwencja:** Brak stop-loss zwiększa ryzyko drawdownu w silnych trendach
(pozycja trzymana do pojawienia się STRONG_SELL, które może nie przyjść przez długi czas).

### Portfolio Heat

- **Maksymalne dzienne zaangażowanie:** `max_total_daily_exposure = 40%` kapitału na dzień
- **Maksymalna pojedyncza pozycja:** `max_single_position_pct = 10%` gotówki
- **Brak limitu łącznych otwartych pozycji** — ograniczeniem jest dostępna gotówka

### Max Drawdown Limit

Mechanizm nie jest zaimplementowany automatycznie w kodzie — wymaga zewnętrznego monitorowania.
Zalecany próg do ręcznego monitorowania: **15% kapitału**. Gdy drawdown przekracza próg,
wymagana ręczna analiza przed wznowieniem handlu.

### Kontrola jakości sygnałów

- **Minimalna odległość między sygnałami:** `signal_distance=7` dni (zapobiega overtrading)
- **Peak prominence:** `signal_prominence=0.5` (filtruje małe fluktuacje TTVM)
- **Filtr wolumenu:** `min_volume=10 000` akcji/dzień
- **Filtr ceny:** `minimal_average_close=20.0` PLN
- **Filtr anomalii:** `max_single_day_return=0.20` (20%) — usuwa tickery ze splitami/lukami ESPI

---

## 5. KOSZTY TRANSAKCYJNE

### Model kosztów — trójstopniowy (wg średniego wolumenu i ceny)

Funkcja `_calculate_transaction_cost(trade_value, ticker)` w `ttvm_strategy.py` automatycznie
przypisuje tier na podstawie danych z `self.dataframes[ticker]`:

**Tiery cenowe (average_price < 20 PLN):**

| Zakres ceny     | Spread  | Slippage | Total (1 strona) |
|-----------------|---------|----------|------------------|
| < 5 PLN         | 10.00%  | 5.00%    | 15.19%           |
| 5–10 PLN        | 5.00%   | 2.00%    | 7.19%            |
| 10–15 PLN       | 2.00%   | 1.00%    | 3.19%            |
| 15–20 PLN       | 1.50%   | 0.80%    | 2.49%            |

**Tiery płynnościowe (average_price >= 20 PLN):**

| Tier (wolumen)    | Indeks   | Spread  | Slippage | Total (1 strona) |
|-------------------|----------|---------|----------|------------------|
| > 100 000 akcji/d | WIG20    | 0.10%   | 0.03%    | 0.32%            |
| 50 000–100 000    | mWIG40   | 0.35%   | 0.08%    | 0.62%            |
| 10 000–50 000     | sWIG80   | 0.50%   | 0.10%    | 0.79%            |

**Prowizja:** 0.19% (stała, niezależna od tieru)

### Koszt rundy (kupno + sprzedaż)

| Tier          | Per strona | Runda   |
|---------------|------------|---------|
| WIG20         | 0.32%      | ~0.64%  |
| mWIG40        | 0.62%      | ~1.24%  |
| sWIG80        | 0.79%      | ~1.58%  |

**Implementacja:** koszt kupna odliczany przy wejściu (`per_signal_budget -= buy_cost`),
koszt sprzedaży odliczany przy wyjściu (`cash += gross_value − sell_cost`).

### Implikacje dla minimalnej pozycji

`min_position_size=500 PLN` zapewnia, że prowizja (0.19% × 500 PLN = 0.95 PLN) jest
proporcjonalna. Dla mniejszych kwot minimalna prowizja brokera (zwykle 5 PLN) drastycznie
podnosi efektywny % kosztu.

---

## 6. KLASA STRATEGII

**Lokalizacja:** `strategies/TTVM/ttvm_strategy.py` (plus `strategies/TTVM/ttvm.py`)

**Główna klasa:** `TTVMStrategy`

**Publiczne metody:**

```python
strategy.load_data()             # Pobiera/odczytuje OHLCV, filtruje tickery
strategy.generate_signals()      # Oblicza TTVM i sygnały dla wszystkich tickerów
strategy.get_suggestions()       # Zwraca DataFrame z sugestiami BUY/SELL na następną sesję
strategy.record_daily_decision() # Zapisuje decyzje do journal.json
strategy.update_open_positions() # Aktualizuje open_positions.json po realizacji zleceń
strategy.plot_strategy_chart()   # Renderuje wykres TTVM dla jednego tickera
strategy.run_backtest()          # Symulacja portfela, zwraca (results_dict, trades_log)
strategy.run_full_analysis()     # Backtest + raport diagnostyczny + wszystkie wykresy
```

**Atrybuty po `load_data()`:**
- `self.dataframes: dict[str, pd.DataFrame]` — przefiltrowane OHLCV per ticker

**Atrybuty po `generate_signals()`:**
- `self.ttvm_dataframes: dict[str, pd.DataFrame]` — OHLCV + ttvm + ttvm_smooth + signal per ticker
- `self.daily_dataframes: dict[str, pd.DataFrame]` — dane zgrupowane po dacie (cross-sectional)

**Kluczowe wymagania techniczne:**
- Importuje `calculate_ttvm_signals()` z `strategies.TTVM.ttvm` (pakiet z `__init__.py`)
- Importuje `download`, `download_yfinance_gpw` z `backend.download_handler`
- Importuje `read`, `write`, `read_init_file`, `write_init_file`, `read_stocks_file` z `backend.file_handler`
- Sygnały realizowane przez `previous_daily_data` (T+1 execution — brak lookahead bias)
- Docstringi Google z przykładami `-->`
- Logging zamiast `print()`, format ` ✅ / ⚠️ / ❌ {basename(__file__)} --- ...`
- Zmienne bez skrótów: `dataframe` nie `df`

**Struktura `ttvm.py`** — funkcje obliczeniowe (prywatne `_`) + publiczna orkiestracja:

```
_calculate_trend_score()       # Składowa T
_calculate_timing_score()      # Składowa T (Timing)
_calculate_volatility_score()  # Składowa V
_calculate_money_flow_score()  # Składowa M
_calculate_ttvm_score()        # Łączy TTVMF = T+V+M−Trend
_calculate_ttvm_signals()      # DEMA + detekcja ekstremów → per ticker
calculate_ttvm_signals()       # Orkiestracja: parallel ProcessPoolExecutor + grupowanie po dacie
```

**Uwaga o `ProcessPoolExecutor`:** `ttvm.py` używa procesów (nie wątków) do równoległego
obliczania TTVM per ticker — omija GIL Pythona dla CPU-bound obliczeń.

---

## 7. SŁABOŚCI STRATEGII (minimum 5)

### 1. Brak efektywności w silnych trendach bez korekt

W długotrwałym trendzie wzrostowym (np. WIG20 +15% przez pół roku bez korekty >5%)
RSI i Stochastic pozostają w strefie wykupienia (>70/80), generując ujemny komponent timing.
TTVM spada — strategia generuje sygnały SELL przy wciąż rosnących cenach.
Brak stop-loss ATR oznacza, że pozycja (jeśli otwarta wcześniej) trzymana jest do STRONG_SELL,
który nie pojawia się przez cały czas silnego trendu.

**Test stabilności:** Backtest osobno: hossa Q1-Q2 2024 (WIG20 +12%), bessa Q3-Q4 2022 (WIG20 −18%).
Oczekiwane: Sharpe spada o 40–60% w trendujących rynkach vs sideways.

### 2. Brak stop-loss ATR — ryzyko drawdownu na silnych ruchach

Jedynym mechanizmem wyjścia jest `SIGNAL_STRONG_SELL`. Jeśli po zakupie cena spada dalej
(np. ESPI, recesja), a TTVM nie osiąga nowego minimum (bo spółka traci płynność),
pozycja pozostaje otwarta bez żadnego zabezpieczenia. Potencjalny drawdown nieograniczony
do momentu pojawienia się STRONG_SELL lub wyczerpania kapitału.

**Mitigation:** Dodanie opcjonalnego ATR-based stop-loss (np. `entry_price − 2.5 × ATR(22)`)
jako drugorzędnego mechanizmu wyjścia, gdy TTVM nie wygeneruje sygnału przez X dni.

### 3. Gap risk po komunikatach ESPI

Spółki GPW często otwierają z luką >5% po raportach kwartalnych, zmianach zarządu, fuzjach.
Filtr `max_single_day_return=20%` usuwa z universum tylko historycznie problematyczne tickery —
nie chroni przed przyszłymi lukami u dotychczas stabilnych spółek.

**Przykład:** Close 100 PLN, signal=2 (BUY). ESPI po sesji → open T+1: 82 PLN.
Strategia kupuje po 82 PLN z instant loss −18%.

**Mitigation:** Monitorowanie kalendarza ESPI; dodanie limitu max gap% między close T i open T+1.

### 4. Sensitivity na dema_span i signal_distance

Parametry `dema_span=10` i `signal_distance=7` mogą być overfitted do konkretnych danych.
Zmiana `dema_span` do 8 lub 12 może zmienić liczbę sygnałów o 30–40% i radykalnie
wpłynąć na Sharpe. Jeśli tylko domyślne wartości dają Sharpe > 1.0, a sąsiednie nie
→ strategia dopasowana do szumu, nie do sygnału.

**Test:** Grid search `dema_span ∈ [5,10,15,20]`, `signal_distance ∈ [3,5,7,10,14]`.
Zmiana o ±20% nie powinna zmieniać Sharpe o więcej niż 30%.

### 5. Overfitting do reżimu rynkowego 2010–2022

Środowisko niskich stóp procentowych (NBP 0.1% w 2020–2021), QE i hossy technologicznej
mogło sprzyjać mean reversion. W reżimie wysokich stóp 2023–2024 (NBP 5.75%):
korelacje sektorów się zmieniają, banki i deweloperzy zachowują się inaczej, kapitał odpływa
z GPW (emerging market discount). Strategia może nie generalizować.

**Test:** Walk-forward z podziałem: train 2010–2018, validate 2019–2022, OOS 2023–2024.
Red flag: Sharpe OOS < 0.3 × Sharpe in-sample.

### 6. Brak dywersyfikacji sektorowej w position sizing

Position sizing nie uwzględnia sektorów. Gdy jednego dnia 8 z 10 sygnałów STRONG_BUY pochodzi
z jednego sektora (np. gaming po krachu), cały dostępny dzienny budżet (40% kapitału) trafia
do jednego sektora. Jeśli sektor kontynuuje spadki, cały portfel jest zagrożony.

**Mitigation:** Limit max pozycji per sektor (np. 30%) — wymaga integracji `sector` z `stocks.yaml`.

### 7. Overhead ProcessPoolExecutor dla małych portfeli

`calculate_ttvm_signals()` używa `ProcessPoolExecutor` z liczbą procesów = CPU count.
Dla małej liczby tickerów (np. 5–15) narzut tworzenia procesów może być większy niż
korzyść z paralelizmu — sekwencyjna pętla byłaby szybsza.

**Test:** Benchmark `ProcessPoolExecutor` vs. `ThreadPoolExecutor` vs. sekwencyjny dla:
10 tickerów, 50 tickerów, 200 tickerów. Dodać parametr `max_workers=None` z auto-detect.

---

## 8. PLAN WALIDACJI

### 1. Walk-Forward Analysis (OBOWIĄZKOWA)

Okna rolling: 252 dni train, 63 dni test (kwartalne przesunięcie).
Dla każdego okna: optymalizuj `dema_span`, `signal_distance`, `signal_prominence` na train;
testuj out-of-sample. Porównaj Sharpe in-sample vs. out-of-sample.

**Kryteria sukcesu:**
- Średnia degradacja Sharpe < 30%
- Sharpe OOS > 0.5 w ponad 70% okien
- Max Drawdown OOS < 20%

**Red flag:** Degradacja > 50% → overfitting.

### 2. Out-of-Sample Period (OBOWIĄZKOWA)

- Train/optimize: 2010-01-01 – 2022-12-31
- Out-of-sample (nieruszane): 2023-01-01 – 2024-12-31

Test na zmienionym reżimie rynkowym (wysokie stopy procentowe, odpływ z GPW).

**Kryteria sukcesu:** Sharpe OOS > 0.3 × Sharpe in-sample, Max DD OOS < 25%.

### 3. Monte Carlo Simulation (1000+ iteracji)

Losowe tasowanie kolejności transakcji z backtestu. Oblicz percentyle: 5%, 25%, 50%, 75%, 95%
dla Sharpe, Max DD, CAGR.

**Kryteria sukcesu:**
- Sharpe p5 > 0.3 (nawet w najgorszym 5% scenariuszu)
- Max DD p95 < 30%
- Median Sharpe > 1.0

### 4. Sensitivity Analysis

Zmiana każdego kluczowego parametru o ±10%, ±20%, ±50%:
- `dema_span`: [5, 10, 15, 20] (default 10)
- `signal_distance`: [3, 5, 7, 10, 14] (default 7)
- `signal_prominence`: [0.3, 0.5, 0.8, 1.0] (default 0.5)
- `position_fraction`: [0.10, 0.15, 0.20] (default 0.15)
- `max_total_daily_exposure`: [0.20, 0.40, 0.60] (default 0.40)

**Kryteria sukcesu:** Zmiana ±20% nie powinna zmieniać Sharpe o więcej niż 30%.

### 5. Bootstrap Analysis

Próbkowanie ze zwracaniem (bootstrap) na dziennych zwrotach. 1000 iteracji.
Oblicz 95% confidence intervals dla Sharpe, CAGR, Max DD.

**Kryteria sukcesu:**
- CAGR 95% CI nie zawiera 0% (pewność zysku)
- Sharpe 95% CI: [0.7, 1.5] — wąski przedział = stabilna strategia

---

## 9. METRYKI OCENY

### METRYKI ZWROTU

| Metryka                          | Formuła / Źródło                                   | Target              |
|----------------------------------|---------------------------------------------------|---------------------|
| CAGR                             | `(final/initial)^(1/years) − 1`                   | > 8% annualized     |
| Total Return                     | `(final − initial) / initial`                     | > 50% per 5 lat     |
| Monthly / Yearly Returns         | `metrics_handler.calculate_monthly_returns()`     | Heatmap bez >3 red years|
| Correlation with WIG20           | `metrics_handler.calculate_correlation_wig20()`   | < 0.6 (alpha check) |

### METRYKI RYZYKA

| Metryka                 | Formuła                                              | Target              |
|-------------------------|------------------------------------------------------|---------------------|
| Max Drawdown (%)        | `max((peak − trough) / peak)`                        | < 20%               |
| Max Drawdown Duration   | Dni od peak do nowego ATH                            | < 180 dni           |
| Calmar Ratio            | `CAGR / |Max Drawdown|`                              | > 0.5               |
| Volatility (roczna)     | `std(daily_returns) × √252`                          | < 25%               |
| Underwater Plot         | Czas % poniżej ATH                                   | Brak okresów > 6 mies.|

### METRYKI JAKOŚCI TRANSAKCJI

| Metryka                   | Formuła                                             | Target              |
|---------------------------|-----------------------------------------------------|---------------------|
| Win Rate                  | `# wygranych / # wszystkich`                        | > 50%               |
| Profit Factor             | `Gross Profit / Gross Loss`                         | > 1.5               |
| Average Win / Loss        | `mean(wins) / mean(losses)`                         | > 1.5               |
| Expectancy                | `(WR × avg_win) − (LR × avg_loss)`                  | > 0.5% per trade    |
| Max Consecutive Losses    | Maks. seria strat z rzędu                           | < 8                 |
| Average Holding Period    | `trades_df["holding_period"].mean()`                | 5–15 dni            |

### METRYKI RISK-ADJUSTED

| Metryka              | Formuła                                             | Target    |
|----------------------|-----------------------------------------------------|-----------|
| Sharpe Ratio         | `(mean_ret − 5.25%) / std_ret` (annualized)         | > 1.0     |
| Sortino Ratio        | Jak Sharpe, ale std tylko ujemnych zwrotów          | > 1.5     |
| Rolling Sharpe       | Okno 252 dni, `metrics_handler.calculate_rolling_sharpe()` | Stabilnie 0.8–1.2 |

### TABELA PRIORYTETÓW

| Priorytet | Metryka              | Próg akceptacji     |
|-----------|----------------------|---------------------|
| 1         | Win Rate             | > 50%               |
| 2         | Profit Factor        | > 1.5               |
| 3         | Max Drawdown         | < 20%               |
| 4         | Sharpe Ratio         | > 1.0               |
| 5         | Calmar Ratio         | > 0.5               |
| 6         | Max Consecutive Loss | < 8 z rzędu         |
| 7         | Correlation WIG20    | < 0.6 (alpha check) |
| 8         | Expectancy           | > 0.5% per trade    |

---

## 10. ZAPOBIEGANIE OVERFITTINGOWI

### Liczba parametrów do optymalizacji

Maksymalnie 3 jednocześnie. Priorytety:

1. `dema_span` (5–20) — wpływ na liczbę i jakość sygnałów
2. `signal_distance` (3–14) — minimalna odległość między sygnałami
3. `signal_prominence` (0.3–1.0) — próg wykrywania ekstremów

Pozostałe parametry (EMA period, RSI period, Bollinger period) ustawione na wartości
z literatury (Wilder 1978, Bollinger 1980s, Appel 1979) — nie optymalizujemy.

### Proces optymalizacji

1. **Grid search (szeroki krok):** `dema_span ∈ [5,10,15,20]`, `signal_distance ∈ [3,7,14]`,
   `signal_prominence ∈ [0.3,0.5,1.0]` → 36 kombinacji.
2. **Fine-tuning (wąski krok)** tylko w obiecującym obszarze z kroku 1.
3. Nigdy nie optymalizuj na całym zbiorze — zawsze walk-forward lub train/test split.

### Testy stabilności

- Sensitivity: zmiana parametru ±20% nie powinna zmieniać Sharpe o >30%.
- Testy reżimowe: hossa 2019–2021, bessa 2022, sideways 2023.
- Testy sektorowe: energia (PKN, PGE), finanse (PKO, PEO), gaming (CDR, 11B), retail (ALE, LPP).

### Sygnały ostrzegawcze overfittingu

- Degradacja Sharpe OOS > 50% vs. in-sample
- < 30 transakcji w backteście (zbyt mała próba statystyczna)
- Wyniki zależne od konkretnych dat ("działa tylko w Q1")
- "Magiczne" parametry — tylko jeden punkt w grid daje Sharpe > 1.0
- "Zbyt idealna" equity curve bez drawdownów > 5% — symptom lookahead bias

---

## 11. WYMAGANE WYKRESY

### 1. Equity Curve (Plotly — interaktywny)

- Linia: wartość portfela TTVM (PLN)
- Linia referencyjna: buy-and-hold WIG20 (znormalizowany do starting capital)
- Oś X: daty, Oś Y: PLN lub %
- Plik: `strategies/TTVM/results/equity_curve.html`

### 2. Drawdown Chart (Plotly)

- Obszar pod kreską 0%: głębokość drawdownu w czasie
- Adnotacje: Top-5 najgłębszych drawdownów z datami i % głębokością
- Plik: `strategies/TTVM/results/drawdown_chart.html`

### 3. Monthly Returns Heatmap (Matplotlib)

- Wiersze: lata, kolumny: miesiące (Jan–Dec)
- Kolor: zielony = zysk, czerwony = strata
- Wartości: % zwrot w każdej komórce
- Cel: identyfikacja sezonalności (lipiec-sierpień, grudzień)
- Plik: `strategies/TTVM/results/monthly_returns_heatmap.png`

### 4. Returns Distribution (Matplotlib)

- Histogram dziennych zwrotów (bins ~50)
- Nałożona krzywa normalnego rozkładu
- Zaznaczone percentyle: 5% (VaR) i 95%
- Cel: fat tails? skewness? normality check
- Plik: `strategies/TTVM/results/returns_distribution.png`

### 5. Rolling Sharpe / Sortino (Plotly)

- Linia Rolling Sharpe (okno 252 dni) i Rolling Sortino
- Linia pozioma: Sharpe = 1.0 jako benchmark
- Cel: stabilność strategii w czasie
- Plik: `strategies/TTVM/results/rolling_sharpe_sortino.html`

### 6. Underwater Plot (Matplotlib)

- Oś X: czas, Oś Y: % poniżej ATH (wartości ujemne)
- Fill area: czerwony
- Cel: wizualizacja "bólu psychologicznego" — okresy i głębokość drawdownów
- Plik: `strategies/TTVM/results/underwater_plot.png`

---

## OSTRZEŻENIA

- Strategia **nie jest** poradą inwestycyjną.
- Wyniki backtestów **nie gwarantują** przyszłych zysków.
- GPW to rynek wschodzący (Emerging Market) — wyższe ryzyko polityczne i płynnościowe niż USA/Europa.
- Przed wdrożeniem real money: paper trading minimum 3 miesiące.
- Podatek Belki (19% od zysku) nie jest uwzględniony w backteście — redukuje efektywny CAGR.