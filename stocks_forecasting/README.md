# Stocks Forecasting CLI

An interactive command-line tool for training technical-analysis forecasting models on stock price data and evaluating them with walk-forward backtesting or forward projection.

## Features

- **Three forecasting methods** — Moving Average (MA), Relative Price Oscillator (RPO), Zig-Zag pattern
- **Ensemble forecasting** — simple mean of all selected methods
- **Optional indicators** — OBV (On-Balance Volume), MA features (MA5/20/50), OHL (typical price, daily range, intraday volatility)
- **Auto-calibration** — grid-search selects the best parameters for each method per ticker
- **Parameter override** — review and manually adjust auto-selected parameters before training
- **Walk-forward backtest** — rolling 21-trading-day windows with per-window MSE / MAE / MAPE / accuracy metrics
- **Long-only P&L simulation** — trade signals derived from forecast direction; reports total return, win rate, max drawdown, and a full trade log
- **Forward forecast** — project prices 1–2 months ahead on business-day dates
- **Persistent models** — each training run saves a JSON model file and a PNG chart to `models/`
- **Supports US and Indonesian stocks** — plain ticker (e.g. `AAPL`) or `.JK` suffix for IDX stocks (e.g. `BBCA.JK`)

## Requirements

- Python 3.10+
- Internet connection (data is pulled live from Yahoo Finance via `yfinance`)

## Installation

```bash
git clone <repo-url>
cd stocks_forecasting
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---|---|
| `yfinance` | OHLCV data download |
| `pandas` / `numpy` | Data manipulation |
| `scikit-learn` | MSE / MAE metrics |
| `statsmodels` | Statistical utilities |
| `scipy` | Numerical helpers |
| `matplotlib` | Chart generation |
| `rich` | Styled terminal output |
| `questionary` | Interactive checkbox menus |
| `python-dotenv` | `.env` configuration loading |

## Configuration

Copy the example env file and set your tickers:

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
# Comma-separated list of ticker symbols
# US stocks: plain symbol   → AAPL
# IDX stocks: add .JK suffix → BBCA.JK
STOCKS=AAPL,MSFT,AMZN,BBCA.JK,TLKM.JK
```

All tickers in this list are trained together when you run the Training flow.

## Usage

```bash
python main.py
```

The tool presents a main menu:

```
  [1] Training
  [2] Evaluation
  [0] Exit
```

### Training

1. **Select forecasting methods** — choose one or more of: `MA`, `RPO`, `Zig-Zag`
2. **Select additional indicators** — optionally add `OBV`, `MA` features, or `OHL` features on top of price
3. **Years of historical data** — 1–5 years downloaded from Yahoo Finance
4. **Train / test split** — percentage of data used for training (60–95%)
5. **Review auto-calibrated parameters** — the tool runs a grid search for each method and shows the best parameters; you can override any of them interactively
6. **Training runs per ticker** — for each ticker the pipeline downloads data, applies indicators, calibrates methods, evaluates on the test split, saves a JSON model and a PNG chart to `models/`

Saved files follow the naming convention:

```
models/<TICKER>_<METHODS>_<TIMESTAMP>.json
models/<TICKER>_<METHODS>_<TIMESTAMP>.png
```

Example: `models/AAPL_RPO_20260604_013043.json`

### Evaluation

Select a previously trained model from the list, then choose:

#### Backtest

Replays the model over a historical date range using rolling 21-trading-day windows.

- **Input**: backtest start date, backtest end date, initial capital
- **Output**:
  - Per-window table: MSE, MAE, MAPE, Accuracy
  - Average MAPE and accuracy across all windows
  - P&L simulation summary: final capital, total return %, win rate, number of trades, max drawdown %
  - Trade log (last 40 trades shown)
  - A backtest PNG chart saved to `models/`

The P&L simulation uses a long-only strategy: buy when the forecast turns upward, sell when it turns downward.

#### Forward Forecast

Projects prices N months ahead (1 or 2) from the model's training end date.

- Downloads 3 months of recent history for indicator context
- Generates future prices on business-day dates
- Saves a forecast PNG chart to `models/`

## Forecasting Methods

### MA — Moving Average

Performs a rolling mean over the training close prices. The best window size (5, 10, 20, or 50 days) is selected by minimising MAPE on one-step-ahead in-sample predictions. Forecasts project the last MA value forward using the linear slope of the MA tail.

- Optional OBV nudge: adjusts each forecast step ±1% per day based on the 5-day OBV slope
- Optional OHL bias: applies a small adjustment based on the typical price vs close ratio

Calibration grid: `window ∈ {5, 10, 20, 50}`

### RPO — Relative Price Oscillator

Uses two exponential moving averages (short EMA and long EMA). The oscillator signal `(EMA_short − EMA_long) / EMA_long × 100` represents momentum. Forecasts project the long EMA forward using its slope and apply a momentum term that decays by a factor of 0.85 per step.

- Optional OBV nudge applied to the projected values

Calibration grid: `(short, long) ∈ {(5,20), (9,26), (12,26)}`

### Zig-Zag

Identifies swing pivots (highs and lows) in the training data using a percentage-threshold filter. The linear slope between the last two pivots is extrapolated forward. Falls back to the MA method if fewer than 2 pivots are found.

- Optional OHL bias applied to forecast values

Calibration grid: `threshold ∈ {3%, 5%, 7%}`

### Ensemble

When multiple methods are selected, the final forecast is the element-wise mean of all individual method forecasts.

## Indicators

| Name | Flag | Columns added |
|---|---|---|
| OBV | `OBV` | `obv` — cumulative on-balance volume |
| MA features | `MA` | `ma5`, `ma20`, `ma50` — rolling means |
| OHL features | `OHL` | `daily_range`, `typical_price`, `intraday_volatility` |

`Price` (the close column) is always included and cannot be deselected.

## Model Files

Each JSON model file contains:

```json
{
  "ticker": "AAPL",
  "methods": ["RPO"],
  "indicators": ["Price"],
  "years": 2,
  "split_ratio": 0.8,
  "train_start": "2024-01-02",
  "train_end": "2025-08-22",
  "test_start": "2025-08-25",
  "test_end": "2026-02-28",
  "metrics": { "mse": 12345.0, "mae": 85.4, "mape": 4.12, "accuracy": 95.88 },
  "method_params": { "RPO": { "short_period": 9, "long_period": 26, ... } },
  "plot_path": "models/AAPL_RPO_20260604_013043.png"
}
```

## Project Structure

```
stocks_forecasting/
├── main.py                  # Entry point
├── .env                     # Ticker configuration (git-ignored)
├── .env.example             # Example configuration
├── requirements.txt
├── models/                  # Saved model JSON + PNG files
└── src/
    ├── __init__.py
    ├── cli.py               # Interactive menu and user input flows
    ├── data_loader.py       # yfinance download + .env ticker loading
    ├── features.py          # Indicator feature engineering
    ├── methods.py           # MA, RPO, Zig-Zag implementations + ensemble
    ├── trainer.py           # Training orchestration pipeline
    ├── evaluator.py         # Backtest, P&L simulation, forward forecast
    ├── model_store.py       # JSON model persistence
    └── plotter.py           # Matplotlib chart generation
```

## Metrics Reference

| Metric | Description |
|---|---|
| MSE | Mean Squared Error between forecast and actual close prices |
| MAE | Mean Absolute Error |
| MAPE | Mean Absolute Percentage Error — lower is better |
| Accuracy | `100 - MAPE` — used as a simple accuracy proxy |
| Win Rate | Percentage of backtest trades that closed at a profit |
| Max Drawdown | Maximum peak-to-trough decline in the equity curve during backtest |
