# Short-Term Stock Price Forecasting using Holt's Linear Trend

This project implements a short-term stock price forecasting tool using **Holt's Linear Trend Method** (also known as Double Exponential Smoothing). The goal is to predict future stock prices by capturing both the current price level and the prevailing linear trend.

## 🚀 Project Overview

The project provides an automated pipeline to fetch real-time stock data, train a forecasting model on a recent window of trading days, and evaluate its accuracy against actual market outcomes.

## 🛠️ Technical Implementation

### Methodology: Holt's Linear Trend
The model uses **Double Exponential Smoothing**, which is particularly effective for data with a trend but no clear seasonality. It tracks two components:
- **Level ($\alpha$):** A smoothing parameter that tracks the current value of the series.
- **Trend ($\beta$):** A smoothing parameter that tracks the slope (increase or decrease) of the series.

The model is implemented using the `ExponentialSmoothing` class from the `statsmodels` library with an additive trend.

### Workflow
1. **Data Acquisition**: Fetches historical "Adjusted Close" prices from Yahoo Finance via the `yfinance` library.
2. **Train/Test Split**: 
   - **Training Set**: The most recent $N$ trading days (defined by `TRAIN_DAYS`) are used to fit the model.
   - **Test Set**: The subsequent $M$ trading days (defined by `TEST_DAYS`) are used to validate the forecast.
3. **Model Fitting**: The optimizer automatically determines the best $\alpha$ and $\beta$ parameters using the Nelder-Mead algorithm.
4. **Forecasting**: Generates point predictions for the test horizon.
5. **Evaluation**: Calculates performance using:
   - **MSE (Mean Squared Error)**: Measures the average squared difference between predicted and actual values.
   - **MAE (Mean Absolute Error)**: Measures the average absolute difference.
   - **MAPE (Mean Absolute Percentage Error)**: Measures the error as a percentage of the actual value.
   - **Accuracy**: Defined as $100\% - \text{MAPE}$.

## 💻 Getting Started

### Prerequisites
Ensure you have Python installed. You will need the following libraries:
\`\`\`bash
pip install yfinance pandas matplotlib statsmodels scikit-learn
\`\`\`

### Running the Forecast
Execute the main script:
\`\`\`bash
python holt_forecast.py
\`\`\`

### Configuration
You can modify the following constants at the top of `holt_forecast.py` to experiment with different stocks or time windows:
- `TICKER`: The stock symbol (e.g., `"ADRO.JK"`, `"BBCA.JK"`, `"MSFT"`, `"TSLA"`).
- `TRAIN_DAYS`: Number of days used to train the model.
- `TEST_DAYS`: Number of days to forecast and evaluate.

## 📊 Output
The script generates a visualization named `holt_forecast.png` which includes:
- The **Training Data** (Blue line).
- The **Actual Test Data** (Green dashed line).
- The **Holt Forecast** (Red dash-dot line).
- A summary box containing the MSE, MAE, MAPE, and overall accuracy.

