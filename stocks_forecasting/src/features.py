"""
Indicator feature engineering.
All functions are pure: accept a DataFrame, return an enriched copy.
"""

import numpy as np
import pandas as pd


def add_obv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["close"].values
    volume = df["volume"].values
    obv = np.zeros(len(close))
    for i in range(1, len(close)):
        if close[i] > close[i - 1]:
            obv[i] = obv[i - 1] + volume[i]
        elif close[i] < close[i - 1]:
            obv[i] = obv[i - 1] - volume[i]
        else:
            obv[i] = obv[i - 1]
    df["obv"] = obv
    return df


def add_ma_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    return df


def add_ohl_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["daily_range"] = df["high"] - df["low"]
    df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3
    df["intraday_volatility"] = df["daily_range"] / df["close"]
    return df


def apply_indicators(df: pd.DataFrame, indicators: list) -> pd.DataFrame:
    df = df.copy()
    if "OBV" in indicators:
        df = add_obv(df)
    if "MA" in indicators:
        df = add_ma_features(df)
    if "OHL" in indicators:
        df = add_ohl_features(df)
    df = df.dropna().reset_index(drop=False)
    if "Date" in df.columns:
        df = df.set_index("Date")
    elif "index" in df.columns:
        df = df.set_index("index")
    return df
