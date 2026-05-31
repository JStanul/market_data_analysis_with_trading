# 📈 TTVM — Composite Contrarian Indicator



> TTVM (Trend, Timing, Volatility, Money Flow)



Analiza techniczna rynków finansowych z własnym wskaźnikiem kompozytowym do identyfikacji lokalnych ekstremów cenowych (górek i dołków).



---



## O projekcie



TTVM to wskaźnik kontrariański opracowany na podstawie agregacji 10 standardowych wskaźników technicznych analizy technicznej. Generuje sygnały kupna/sprzedaży wskazując momenty, w których cena aktywa zbliża się do lokalnego szczytu lub dna.



Projekt zawiera:

- obliczanie wskaźnika TTVM (wersja raw i wygładzona) na danych OHLCV

- interaktywne wykresy świecowe z naniesionymi sygnałami Strong BUY / Strong SELL

- analizę skuteczności sygnałów w dłuższym horyzoncie czasowym



---



## Stack technologiczny

**Analiza danych** -- Python, pandas, numpy, scipy

**Wizualizacja** -- Plotly, Matplotlib

**Środowisko** -- Jupyter Notebook

---



## Struktura projektu



```

📁 market_trading/
├── 📁🐍 backend/
├── 📁 config/
│   ├── stocks.yaml
│   └── init.json
├── 📁 data/
├── 📁 jupyter_notebooks/
├── 📁 logs/
├── 📁 src/
├── 📁 strategies/                
├── 📁 venv/                      
├── 📄 README.md
├── 📄 requirements.txt	
└─── 📄 .gitignore

```



---



## Uruchomienie



```bash

# 1. Sklonuj repo

git clone https://github.com/JStanul/market_trading.git

cd market_trading



# 2. Zainstaluj zależności

pip install -r requirements.txt

pip install .



# 3. Uruchom Jupyter

jupyter notebook

```



---



## Przykładowe wyniki



![TTVM Dashboard](example.png)



> Wykres świecowy z naniesionym wskaźnikiem TTVM (raw i smooth) oraz sygnałami Strong BUY (▲) i Strong SELL (▼).



---



## Jak działa wskaźnik TTVM



TTVM agreguje następujące wskaźniki techniczne w jeden sygnał kompozytowy:



- SMA, EMA, SMMA, MACD, RSI, Bollinger Bands, MFI, ATR, Stochastic Oscillator



Wartości dodatnie sygnalizują potencjalną górkę (sygnał SELL), wartości ujemne — potencjalny dołek (sygnał BUY). Wygładzona wersja (smooth) redukuje szum i poprawia czytelność sygnału.



---



## Status projektu



- [x] Opracowanie wskaźnika TTVM

- [x] Interaktywne wykresy Plotly w Jupyter

- [x] Sygnały Strong BUY / Strong SELL

- [ ] Dashboard webowy (Dash)

- [ ] Automatyczne pobieranie danych (web scraping)

- [ ] Backtesting na danych historycznych



---



## Autor



Jakub Stanulewicz — student Inżynierii Danych

