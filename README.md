# StockSense

StockSense asks whether today's technical indicators can predict a higher close in the next trading session. A Python research pipeline evaluates four classifiers alongside two simple baselines. A Streamlit dashboard lets you inspect the signals and the trades they would have produced.

**Educational purposes only, not financial advice.**

## Quick start

Use a 64-bit Python 3.11+ installation with PyTorch wheels available for your platform. Python 3.13 was used for the reference run. On Apple Silicon, use a native arm64 Python and install the OpenMP runtime for XGBoost with `brew install libomp`. On Linux you need the system OpenMP runtime (libgomp on Debian/Ubuntu). Windows users should use a 64-bit Python and have the Microsoft Visual C++ runtime installed.

From the directory containing this README, create and activate an environment.

```sh
python -m venv .venv
source .venv/bin/activate
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Then run:

```sh
pip install -r requirements.txt
python -m pytest -q
python -m src.train
streamlit run app.py
```

The first market-data request needs internet access. Enter a Yahoo Finance symbol such as RELIANCE.NS, ^NSEI or AAPL. Edit `config.yaml` to change the CLI defaults, or pass `python -m src.train --config path/to/config.yaml`. Dates include the start and exclude the end. Identical requests reuse adjusted daily bars in `data/`. Delete the corresponding CSV to fetch a revised snapshot. Missing or invalid bars are discarded, so “next session” means the next available bar.

## Architecture

```text
config.yaml
    └─ src/data_loader.py → validated OHLCV snapshot
          └─ src/features.py → trailing indicators and next-close labels
                └─ src/train.py → expanding folds and final holdout (src/evaluate.py)
                      ├─ src/models.py + src/xgb_worker.py → probabilities
                      ├─ src/backtest.py → net equity curves and trade statistics
                      └─ app.py + src/plots.py → interactive research dashboard
notebooks/exploration.ipynb      first-fold indicator and class-balance exploration
tests/                          causal features, splits, execution and integration tests
```

Upload the contents of this directory as the repository root to enable the included GitHub Actions test matrix. The CLI writes predictions, comparison, importance, equity and performance CSVs in `results/`; each run replaces these reports. The dashboard computes and caches its own run with the same pipeline. The notebook can be opened in a Jupyter-compatible editor with the project environment selected.

## Experiment design

- At the close of session t, use only trailing OHLCV observations. Features include SMA/EMA (10, 20, 50), MACD and signal, RSI, stochastic %K/%D, Bollinger bands, ATR, OBV and daily return with five lags. Warm-up rows are removed.
- The label is 1 when the next close exceeds today's. Ties are class 0. The final observed bar has no label and can settle the preceding signal.
- Reserve the last 20% of eligible signal dates for a chronological holdout. Use three expanding folds on earlier data, with a one-session purge at every train/evaluation boundary, including before the holdout. Walk-forward scores pool out-of-fold predictions. All six methods use identical evaluation dates.
- Logistic regression and a CPU LSTM fit their scalers on training observations. The LSTM consumes 30 trailing feature rows per signal, including known history before a fold. Forest and boosted trees consume unscaled features. XGBoost runs in a separate process to isolate its native OpenMP runtime from PyTorch on macOS.
- Fixed hyperparameters, seed 42, chronological batches and a 0.5 probability threshold. The previous-direction baseline uses the sign of the return just observed at the signal close. Tree charts show built-in feature importance. An undefined ROC-AUC is reported as missing.

## Reference results

Default RELIANCE.NS experiment, 2,467 adjusted daily bars from the 2015–2024 request. The final fit used 1,909 training endpoints. There were 478 holdout signals from January 18, 2023 through December 30, 2024. Net returns include the final December 31 liquidation. These are historical measurements from one Yahoo snapshot.

| Model | Walk-forward accuracy | Holdout accuracy | Precision | Recall | F1 | ROC-AUC | Holdout net return |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | .477 | .479 | .493 | .431 | .460 | .486 | −12.1% |
| Random forest | .491 | .496 | .518 | .297 | .377 | .501 | +16.1% |
| XGBoost | .517 | .485 | .500 | .301 | .376 | .499 | +14.4% |
| LSTM | .509 | .510 | .518 | .720 | .602 | .485 | −18.8% |
| Always up | .521 | .515 | .515 | 1.000 | .680 | .500 | +7.1% |
| Previous direction | .518 | .487 | .502 | .500 | .501 | .487 | −34.2% |

Always up had the highest holdout accuracy. Buy-and-hold returned 7.1%. The forest earned more over this period with nine round trips, but its ROC-AUC was close to 0.5. Return depends on the size and timing of the moves captured as well as how often the direction was correct.

## Backtest assumptions

The simulator starts with one unit of cash and no position. An up prediction buys at the following open. A down/flat prediction exits at the following open. An existing position keeps its overnight exposure until it exits. Equity is marked at each close and any final position is liquidated. The benchmark buys at the first eligible open and liquidates at the same final close.

Each buy pays the open multiplied by (1 + cost). Each sale receives the execution price multiplied by (1 − cost). The default one-way cost is 5 basis points of commission plus 3 of slippage. Cash earns zero. Annualized growth, sample volatility and the zero-risk-free-rate Sharpe ratio use 252 sessions per year. Maximum drawdown includes starting capital. A trade is one completed round trip. Win rate is the fraction of round trips profitable after costs. Missing values indicate undefined ratios.

## Does the result carry across tickers?

The largest RELIANCE.NS forest trade entered May 8, 2023 and exited July 12, 2023. Its 46 invested sessions earned 12.73% after costs. On a starting balance of one unit, that trade added 0.1269 of the strategy’s 0.1606 total profit (79.0%). The other eight trades together contributed 0.0337.

The same dates, model settings, costs and threshold produced 488 holdout signals for AAPL and 476 for ^NSEI. Their buy-and-hold benchmarks returned **+80.1%** and **+30.3%**, respectively. Always up executes the same portfolio as buy-and-hold. None of the four models beat either benchmark on its respective ticker.

| Ticker | Model | Holdout accuracy | ROC-AUC | Net return | Round trips |
|---|---|---:|---:|---:|---:|
| AAPL | Logistic regression | 53.7% | 0.468 | +50.3% | 34 |
| AAPL | Random forest | 45.9% | 0.528 | +14.6% | 4 |
| AAPL | XGBoost | 45.9% | 0.502 | +7.8% | 18 |
| AAPL | LSTM | 48.6% | 0.474 | +37.7% | 26 |
| AAPL | Always up | 55.7% | 0.500 | +80.1% | 1 |
| AAPL | Previous direction | 51.8% | 0.512 | +22.5% | 118 |
| ^NSEI | Logistic regression | 46.8% | 0.535 | -1.6% | 43 |
| ^NSEI | Random forest | 44.5% | 0.506 | -9.8% | 42 |
| ^NSEI | XGBoost | 47.1% | 0.507 | -0.9% | 40 |
| ^NSEI | LSTM | 48.3% | 0.519 | +8.9% | 6 |
| ^NSEI | Always up | 56.7% | 0.500 | +30.3% | 1 |
| ^NSEI | Previous direction | 53.8% | 0.529 | -15.2% | 110 |

[Download all three holdout comparisons](docs/holdout-results.csv), including precision, recall, F1, confusion counts and backtest metrics. To repeat a ticker run, change only `ticker` and optionally `output_dir` in a copy of the default YAML. The holdout boundaries follow each symbol’s trading calendar.

## Inspect an individual trade

Choose a model and select a trade-log row. The price chart zooms to the signal and shows its entry and exit. Clear the selection to restore the full holdout. The prices are adjusted market prices before costs. Holding sessions count sessions invested from open through close. Net return includes both fills. PnL per starting unit measures the trade’s contribution to the portfolio’s total return. The CLI exports the same records in `results/trades.csv`.

![Signal chart zoomed to a selected random forest trade](docs/signal-explorer.png)

![Random forest trade log with execution dates, prices, holding periods and returns](docs/trade-log.png)

## Limitations and future work

Markets are noisy and drift over time. A single ticker and one holdout give limited evidence of generalization. Yahoo can revise adjusted data, and missing bars can extend the prediction horizon. The close-to-close label includes an overnight move that a fresh next-open entry cannot capture. Static costs omit spreads that vary with liquidity, taxes, market impact and tracking error. An index such as ^NSEI is a research proxy and its volume indicators may be uninformative. Built-in tree importance can favor correlated or frequently split features.

Future experiments could use timestamped news sentiment, point-in-time multi-stock universes, liquidity-aware fills and confidence intervals from block bootstraps. Reserve a new untouched period before comparing changes prompted by the published holdout.
