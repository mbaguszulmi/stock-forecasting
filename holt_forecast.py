"""
Short-Term Stock Price Forecasting using Holt's Linear Trend Method
(Double Exponential Smoothing)

Author : M Bagus Zulmi X Claude Sonnet 4.6
Model  : Holt's Linear Trend (additive trend, no seasonality)
Ticker : BBCA.JK (default)
"""

# =============================================================================
# STEP 1 — Import Required Libraries
# =============================================================================
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
# Use a non-interactive backend when there is no display (e.g. CI / headless SSH).
# A real display session will still get a pop-up window because Agg is only forced
# when DISPLAY is absent AND the platform is not macOS (which uses its own backend).
import platform
if platform.system() != "Darwin" and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")


# =============================================================================
# STEP 2 — Configuration
# =============================================================================
TICKER     = "BBCA.JK"    # Jakarta Stock Exchange: Bank Central Asia
TRAIN_DAYS = 44           # ← only value to change when experimenting (e.g. 44, 66, 130)
TEST_DAYS  = 20           # fixed evaluation window — keeps metric comparisons consistent

# Auto-derive how many calendar months to fetch so the window always covers
# TRAIN_DAYS + TEST_DAYS trading days. ~21 trading days per month; +2 months buffer
# for weekends, public holidays, and exchange closures.
_DAYS_PER_MONTH = 21
LOOKBACK_MONTHS = (TRAIN_DAYS + TEST_DAYS) // _DAYS_PER_MONTH + 2


# =============================================================================
# STEP 3 — Fetch Historical Daily Stock Data via yfinance
# =============================================================================
# Calculate the start date from LOOKBACK_MONTHS, which is auto-derived to cover
# TRAIN_DAYS + TEST_DAYS trading days with a buffer for weekends and holidays.
end_date   = pd.Timestamp.today().normalize()
start_date = end_date - pd.DateOffset(months=LOOKBACK_MONTHS)

print(f"{'='*60}")
print(f"  Holt's Linear Trend — Short-Term Stock Forecast")
print(f"{'='*60}")
print(f"  Ticker      : {TICKER}")
print(f"  Fetch range : {start_date.date()}  →  {end_date.date()}")

raw = yf.download(TICKER, start=start_date, end=end_date, progress=False, auto_adjust=True)

if raw.empty:
    raise ValueError(f"No data returned for ticker '{TICKER}'. Check the symbol and your internet connection.")

# Keep only the Adjusted Close price (univariate series)
# yfinance with auto_adjust=True exposes adjusted prices under 'Close'
if "Adj Close" in raw.columns:
    series = raw["Adj Close"].dropna()
else:
    # auto_adjust=True already adjusts Close; use it as the adjusted price
    series = raw["Close"].dropna()

# Flatten MultiIndex columns produced by some yfinance versions
if isinstance(series, pd.DataFrame):
    series = series.iloc[:, 0]

series.name = "Adj Close"
print(f"  Trading days fetched : {len(series)}")


# =============================================================================
# STEP 4 — Train / Test Split
# =============================================================================
# The first TRAIN_DAYS rows become the training set; the remainder is the test
# set that the model never sees — simulating a real forward-looking forecast.
required = TRAIN_DAYS + TEST_DAYS
if len(series) < required:
    raise ValueError(
        f"Not enough data: fetched {len(series)} days but need {required} "
        f"(TRAIN_DAYS={TRAIN_DAYS} + TEST_DAYS={TEST_DAYS}). "
        "Reduce TRAIN_DAYS / TEST_DAYS or wait for more market data."
    )

train = series.iloc[:TRAIN_DAYS]
test  = series.iloc[TRAIN_DAYS : TRAIN_DAYS + TEST_DAYS]

print(f"  Train size  : {len(train)} days  ({train.index[0].date()} → {train.index[-1].date()})")
print(f"  Test size   : {len(test)} days   ({test.index[0].date()} → {test.index[-1].date()})")
print(f"  Forecast horizon : {len(test)} steps  (fixed TEST_DAYS={TEST_DAYS})\n")


# =============================================================================
# STEP 5 — Build & Fit Holt's Linear Trend Model
# =============================================================================
# ExponentialSmoothing with:
#   trend='add'     → captures a linear (additive) trend component
#   seasonal=None   → no seasonality modeled (short horizon, daily data)
#
# The optimizer automatically estimates the best alpha (level smoothing) and
# beta (trend smoothing) parameters from the training data.
model = ExponentialSmoothing(
    train,
    trend="add",
    seasonal=None,
    initialization_method="estimated",   # let statsmodels initialise l0, b0
)

fitted_model = model.fit(optimized=True)   # use built-in Nelder-Mead optimizer

# Report the smoothing parameters found by the optimizer
alpha = fitted_model.params.get("smoothing_level", None)
beta  = fitted_model.params.get("smoothing_trend", None)
print(f"  Optimised smoothing parameters:")
print(f"    alpha (level) = {alpha:.4f}")
print(f"    beta  (trend) = {beta:.4f}\n")


# =============================================================================
# STEP 6 — Generate Forecast for the Test Horizon
# =============================================================================
# forecast() produces h-step-ahead point predictions starting right after the
# last training observation, aligned to the test index for easy comparison.
n_forecast = len(test)
forecast_values = fitted_model.forecast(n_forecast)

# Align forecast index to the actual test dates so plots and metrics line up
forecast_series = pd.Series(forecast_values.values, index=test.index, name="Forecast")


# =============================================================================
# STEP 7 — Evaluate Forecast Accuracy
# =============================================================================
# MSE  — penalises large errors quadratically; same unit² as the price
# MAE  — average absolute deviation in price units (IDR for BBCA.JK)
# MAPE — scale-free percentage error; threshold for this task: 50–60 % accuracy
#         means MAPE ≤ 40–50 %. A MAPE < 5 % is generally considered excellent
#         for financial forecasting.

mse  = mean_squared_error(test, forecast_series)
mae  = mean_absolute_error(test, forecast_series)
mape = np.mean(np.abs((test.values - forecast_series.values) / test.values)) * 100

print(f"{'='*60}")
print(f"  Evaluation Metrics (vs. Test Data)")
print(f"{'='*60}")
print(f"  MSE  (Mean Squared Error)              : {mse:>15,.2f}")
print(f"  MAE  (Mean Absolute Error)             : {mae:>15,.2f}")
print(f"  MAPE (Mean Absolute Percentage Error)  : {mape:>14.2f} %")
print()

# Interpret MAPE against the 50–60 % accuracy threshold
# "Accuracy" here = 100 % - MAPE
accuracy = 100 - mape
print(f"  Implied forecast accuracy  : {accuracy:.2f} %")
if accuracy >= 50:
    print(f"  Verdict : PASS  — accuracy ({accuracy:.2f}%) meets the ≥50% threshold.")
else:
    print(f"  Verdict : FAIL  — accuracy ({accuracy:.2f}%) is below the ≥50% threshold.")
print(f"{'='*60}\n")


# =============================================================================
# STEP 8 — Visualise Results
# =============================================================================
fig, ax = plt.subplots(figsize=(13, 5))

# --- Plot the three series ---
ax.plot(train.index, train.values,
        color="#2196F3", linewidth=2.0, label=f"Train Data ({len(train)} days)")

ax.plot(test.index, test.values,
        color="#4CAF50", linewidth=2.0, linestyle="--", label=f"Test Data ({len(test)} days)")

ax.plot(forecast_series.index, forecast_series.values,
        color="#F44336", linewidth=2.0, linestyle="-.", label=f"Holt Forecast ({n_forecast} days)")

# --- Mark the train/test boundary ---
split_date = train.index[-1]
ax.axvline(x=split_date, color="gray", linestyle=":", linewidth=1.2, alpha=0.8)
ax.text(split_date, ax.get_ylim()[0], " train | test", fontsize=8,
        color="gray", va="bottom")

# --- Shade the forecast region ---
ax.axvspan(test.index[0], test.index[-1], alpha=0.06, color="#F44336")

# --- Annotations: metric box ---
metric_text = (
    f"MSE  : {mse:,.0f}\n"
    f"MAE  : {mae:,.0f}\n"
    f"MAPE : {mape:.2f}%\n"
    f"Acc  : {accuracy:.2f}%"
)
props = dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.85, edgecolor="gray")
ax.text(0.01, 0.97, metric_text, transform=ax.transAxes,
        fontsize=9, verticalalignment="top", fontfamily="monospace", bbox=props)

# --- Formatting ---
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b '%y"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
fig.autofmt_xdate(rotation=30, ha="right")

ax.set_title(
    f"Holt's Linear Trend Forecast — {TICKER}\n"
    f"Train: {train.index[0].date()} → {train.index[-1].date()}  |  "
    f"Forecast: {test.index[0].date()} → {test.index[-1].date()}",
    fontsize=12, fontweight="bold"
)
ax.set_xlabel("Date")
ax.set_ylabel("Adjusted Close Price (IDR)")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("holt_forecast.png", dpi=150, bbox_inches="tight")
print("  Chart saved → holt_forecast.png")
plt.show()
