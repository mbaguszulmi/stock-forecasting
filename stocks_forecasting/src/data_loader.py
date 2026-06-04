"""
yfinance data downloading + .env ticker loading.
"""

import os
import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

_ENV_PATH = Path(__file__).parent.parent / ".env"


def load_tickers() -> list:
    load_dotenv(_ENV_PATH)
    raw = os.environ.get("STOCKS", "").strip()
    if not raw:
        raise ValueError(
            "STOCKS is not set in .env. Add a line like:\n  STOCKS=AAPL,MSFT,BBCA.JK"
        )
    tickers = [t.strip() for t in raw.split(",") if t.strip()]
    if not tickers:
        raise ValueError("STOCKS is empty in .env.")
    return tickers


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten multi-index columns (some yfinance versions) and lowercase column names."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    rename = {"adj_close": "close"}
    df = df.rename(columns=rename)
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Downloaded data is missing columns: {missing}")
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df = df[df["close"].notna()]
    return df


def download_ohlcv(ticker: str, years: int) -> pd.DataFrame:
    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.DateOffset(years=years)
    raw = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=True,
    )
    if raw.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. Check the symbol and internet connection."
        )
    df = _normalise(raw)
    if len(df) < 60:
        raise ValueError(
            f"Only {len(df)} trading days for '{ticker}' (need ≥60). "
            "Try a longer date range or check the ticker symbol."
        )
    return df


def download_ohlcv_range(ticker: str, start: str, end: str) -> pd.DataFrame:
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,
    )
    if raw.empty:
        raise ValueError(
            f"No data returned for '{ticker}' in range {start} → {end}."
        )
    df = _normalise(raw)
    if len(df) < 21:
        raise ValueError(
            f"Only {len(df)} trading days for '{ticker}' in that range (need ≥21 for one window)."
        )
    return df
