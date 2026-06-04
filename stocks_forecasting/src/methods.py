"""
Forecasting method implementations: MA, RPO, Zig-Zag.

Each class supports:
  calibrate(train_df, indicators)  - grid-search best params, return best_params dict
  apply_params(params)             - load params (from JSON or calibrate result)
  forecast(n_steps) -> np.ndarray  - project forward
  get_params() -> dict             - serialisable state for JSON persistence
  from_params(params) -> cls       - classmethod to reconstruct from JSON
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _compute_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = actual != 0
    if not mask.any():
        return float("inf")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def _obv_nudge(df: pd.DataFrame, base: np.ndarray, pct: float = 0.01) -> np.ndarray:
    """Adjust forecast by ±pct per step based on 5-day OBV trend direction."""
    if "obv" not in df.columns or len(df) < 5:
        return base
    obv_tail = df["obv"].values[-5:]
    slope = np.polyfit(range(5), obv_tail, 1)[0]
    direction = int(np.sign(slope))
    return base * (1 + pct * direction)


def _ohl_bias(df: pd.DataFrame) -> float:
    """Return (typical_price / close - 1) bias, or 0 if OHL not available."""
    if "typical_price" not in df.columns:
        return 0.0
    tp = df["typical_price"].iloc[-1]
    cl = df["close"].iloc[-1]
    return float(tp / cl - 1) if cl != 0 else 0.0


# ---------------------------------------------------------------------------
# MA Method
# ---------------------------------------------------------------------------

class MAMethod:
    WINDOWS = [5, 10, 20, 50]

    def __init__(self):
        self.best_window: int = 20
        self.last_ma_value: float = 0.0
        self.slope: float = 0.0
        self.last_close: float = 0.0
        self._train_df: pd.DataFrame = pd.DataFrame()

    # ---- calibration -------------------------------------------------------

    def calibrate(self, train_df: pd.DataFrame, indicators: list) -> dict:
        self._train_df = train_df
        close = train_df["close"]
        best_mape = float("inf")
        best_window = 20

        for window in self.WINDOWS:
            if window >= len(close):
                continue
            ma = close.rolling(window).mean()
            # one-step-ahead: forecast[t] = ma[t-1]
            preds = ma.shift(1).dropna().values
            actual = close.iloc[len(close) - len(preds):].values
            mape = _compute_mape(actual, preds)
            if mape < best_mape:
                best_mape = mape
                best_window = window

        self.best_window = best_window
        ma_series = close.rolling(best_window).mean().dropna()
        tail = min(20, len(ma_series))
        self.slope = float(np.polyfit(range(tail), ma_series.values[-tail:], 1)[0])
        self.last_ma_value = float(ma_series.iloc[-1])
        self.last_close = float(close.iloc[-1])

        return {
            "best_window": self.best_window,
            "best_mape": round(best_mape, 4),
            "last_ma_value": self.last_ma_value,
            "slope": self.slope,
            "last_close": self.last_close,
        }

    def apply_params(self, params: dict):
        self.best_window = params["best_window"]
        self.last_ma_value = params["last_ma_value"]
        self.slope = params["slope"]
        self.last_close = params.get("last_close", self.last_ma_value)

    def reanchor(self, df: pd.DataFrame):
        """Update price-level anchors from current data, keeping best_window intact."""
        close = df["close"]
        if len(close) < 2:
            return
        window = min(self.best_window, len(close))
        ma_series = close.rolling(window).mean().dropna()
        if ma_series.empty:
            self.last_ma_value = float(close.iloc[-1])
            self.last_close = float(close.iloc[-1])
            self.slope = 0.0
            return
        tail = min(20, len(ma_series))
        self.slope = float(np.polyfit(range(tail), ma_series.values[-tail:], 1)[0])
        self.last_ma_value = float(ma_series.iloc[-1])
        self.last_close = float(close.iloc[-1])

    @classmethod
    def from_params(cls, params: dict) -> "MAMethod":
        obj = cls()
        obj.apply_params(params)
        return obj

    # ---- forecasting -------------------------------------------------------

    def forecast(self, n_steps: int, df: pd.DataFrame = None) -> np.ndarray:
        out = np.array([self.last_ma_value + self.slope * (i + 1) for i in range(n_steps)])
        if df is not None and not df.empty:
            out = _obv_nudge(df, out)
            bias = _ohl_bias(df)
            out = out * (1 + bias * 0.3)
        return out

    def get_params(self) -> dict:
        return {
            "best_window": self.best_window,
            "last_ma_value": self.last_ma_value,
            "slope": self.slope,
            "last_close": self.last_close,
        }


# ---------------------------------------------------------------------------
# RPO Method  (Relative Price Oscillator)
# ---------------------------------------------------------------------------

class RPOMethod:
    PAIRS = [(5, 20), (9, 26), (12, 26)]
    DECAY = 0.85

    def __init__(self):
        self.short_period: int = 9
        self.long_period: int = 26
        self.last_ema_long: float = 0.0
        self.ema_long_slope: float = 0.0
        self.last_rpo: float = 0.0
        self._train_df: pd.DataFrame = pd.DataFrame()

    # ---- calibration -------------------------------------------------------

    def calibrate(self, train_df: pd.DataFrame, indicators: list) -> dict:
        self._train_df = train_df
        close = train_df["close"]
        best_mape = float("inf")
        best_short, best_long = 9, 26

        for (short, long) in self.PAIRS:
            if long >= len(close):
                continue
            ema_s = close.ewm(span=short, adjust=False).mean()
            ema_l = close.ewm(span=long, adjust=False).mean()
            rpo = (ema_s - ema_l) / ema_l * 100

            tail = min(20, len(ema_l) - long)
            if tail < 2:
                continue
            slope = float(np.polyfit(range(tail), ema_l.values[-tail:], 1)[0])

            # In-sample forecast for last 20 steps
            n_eval = min(20, len(close) // 5)
            preds = []
            for i in range(n_eval):
                idx = len(close) - n_eval + i
                proj = ema_l.iloc[idx] + slope * 1
                adj = rpo.iloc[idx] / 100 * proj * (self.DECAY ** 1)
                preds.append(proj + adj)
            actual = close.values[len(close) - n_eval:]
            mape = _compute_mape(actual, np.array(preds))
            if mape < best_mape:
                best_mape = mape
                best_short, best_long = short, long

        self.short_period = best_short
        self.long_period = best_long
        ema_s = close.ewm(span=best_short, adjust=False).mean()
        ema_l = close.ewm(span=best_long, adjust=False).mean()
        rpo = (ema_s - ema_l) / ema_l * 100

        tail = min(20, len(ema_l))
        self.ema_long_slope = float(np.polyfit(range(tail), ema_l.values[-tail:], 1)[0])
        self.last_ema_long = float(ema_l.iloc[-1])
        self.last_rpo = float(rpo.iloc[-1])

        return {
            "short_period": self.short_period,
            "long_period": self.long_period,
            "best_mape": round(best_mape, 4),
            "last_ema_long": self.last_ema_long,
            "ema_long_slope": self.ema_long_slope,
            "last_rpo": self.last_rpo,
        }

    def apply_params(self, params: dict):
        self.short_period = params["short_period"]
        self.long_period = params["long_period"]
        self.last_ema_long = params["last_ema_long"]
        self.ema_long_slope = params["ema_long_slope"]
        self.last_rpo = params["last_rpo"]

    def reanchor(self, df: pd.DataFrame):
        """Update price-level anchors from current data, keeping EMA spans intact."""
        close = df["close"]
        if len(close) < 2:
            return
        ema_s = close.ewm(span=self.short_period, adjust=False).mean()
        ema_l = close.ewm(span=self.long_period, adjust=False).mean()
        rpo = (ema_s - ema_l) / ema_l * 100
        tail = min(20, len(ema_l))
        self.ema_long_slope = float(np.polyfit(range(tail), ema_l.values[-tail:], 1)[0])
        self.last_ema_long = float(ema_l.iloc[-1])
        self.last_rpo = float(rpo.iloc[-1])

    @classmethod
    def from_params(cls, params: dict) -> "RPOMethod":
        obj = cls()
        obj.apply_params(params)
        return obj

    # ---- forecasting -------------------------------------------------------

    def forecast(self, n_steps: int, df: pd.DataFrame = None) -> np.ndarray:
        out = np.zeros(n_steps)
        for i in range(n_steps):
            ema_proj = self.last_ema_long + self.ema_long_slope * (i + 1)
            momentum = self.last_rpo / 100 * ema_proj * (self.DECAY ** i)
            out[i] = ema_proj + momentum
        if df is not None and not df.empty:
            out = _obv_nudge(df, out)
        return out

    def get_params(self) -> dict:
        return {
            "short_period": self.short_period,
            "long_period": self.long_period,
            "last_ema_long": self.last_ema_long,
            "ema_long_slope": self.ema_long_slope,
            "last_rpo": self.last_rpo,
        }


# ---------------------------------------------------------------------------
# Zig-Zag Method
# ---------------------------------------------------------------------------

class ZigZagMethod:
    THRESHOLDS = [0.03, 0.05, 0.07]

    def __init__(self):
        self.threshold: float = 0.05
        self.trend_slope: float = 0.0
        self.last_pivot_price: float = 0.0
        self.n_pivots_found: int = 0
        self._fallback: MAMethod = MAMethod()
        self._use_fallback: bool = False

    # ---- pivot detection ---------------------------------------------------

    @staticmethod
    def find_pivots(prices: np.ndarray, threshold: float) -> list:
        pivots = []
        if len(prices) < 3:
            return pivots

        state = "init"
        ref_price = prices[0]
        peak = trough = ref_price
        peak_idx = trough_idx = 0

        for i, price in enumerate(prices):
            if state == "init":
                if price >= ref_price * (1 + threshold):
                    state = "up"
                    peak = price
                    peak_idx = i
                elif price <= ref_price * (1 - threshold):
                    state = "dn"
                    trough = price
                    trough_idx = i
            elif state == "up":
                if price > peak:
                    peak = price
                    peak_idx = i
                elif price <= peak * (1 - threshold):
                    pivots.append((peak_idx, float(peak), +1))
                    state = "dn"
                    trough = price
                    trough_idx = i
            elif state == "dn":
                if price < trough:
                    trough = price
                    trough_idx = i
                elif price >= trough * (1 + threshold):
                    pivots.append((trough_idx, float(trough), -1))
                    state = "up"
                    peak = price
                    peak_idx = i

        # Close out the last segment
        if state == "up" and peak_idx > 0:
            pivots.append((peak_idx, float(peak), +1))
        elif state == "dn" and trough_idx > 0:
            pivots.append((trough_idx, float(trough), -1))

        return pivots

    # ---- calibration -------------------------------------------------------

    def calibrate(self, train_df: pd.DataFrame, indicators: list) -> dict:
        close = train_df["close"].values
        best_mape = float("inf")
        best_threshold = 0.05
        best_slope = 0.0
        best_last_price = float(close[-1])
        best_n_pivots = 0

        for threshold in self.THRESHOLDS:
            pivots = self.find_pivots(close, threshold)
            if len(pivots) < 2:
                continue

            p1_idx, p1_price, _ = pivots[-2]
            p2_idx, p2_price, _ = pivots[-1]
            days = max(p2_idx - p1_idx, 1)
            slope = (p2_price - p1_price) / days

            # Evaluate on last 20 steps
            n_eval = min(20, len(close) // 5)
            preds = [p2_price + slope * (i + 1) for i in range(n_eval)]
            actual = close[-n_eval:]
            mape = _compute_mape(actual, np.array(preds))
            if mape < best_mape:
                best_mape = mape
                best_threshold = threshold
                best_slope = slope
                best_last_price = p2_price
                best_n_pivots = len(pivots)

        self.threshold = best_threshold
        self.trend_slope = best_slope
        self.last_pivot_price = best_last_price
        self.n_pivots_found = best_n_pivots

        if best_n_pivots < 2:
            self._use_fallback = True
            self._fallback.calibrate(train_df, indicators)
        else:
            self._use_fallback = False

        return {
            "threshold": self.threshold,
            "trend_slope": self.trend_slope,
            "last_pivot_price": self.last_pivot_price,
            "n_pivots_found": self.n_pivots_found,
            "use_fallback": self._use_fallback,
            "best_mape": round(best_mape if best_n_pivots >= 2 else float("inf"), 4),
            "fallback_params": self._fallback.get_params() if self._use_fallback else {},
        }

    def apply_params(self, params: dict):
        self.threshold = params["threshold"]
        self.trend_slope = params["trend_slope"]
        self.last_pivot_price = params["last_pivot_price"]
        self.n_pivots_found = params.get("n_pivots_found", 0)
        self._use_fallback = params.get("use_fallback", False)
        if self._use_fallback and params.get("fallback_params"):
            self._fallback.apply_params(params["fallback_params"])

    def reanchor(self, df: pd.DataFrame):
        """Update pivot anchors from current data, keeping threshold intact."""
        close = df["close"].values
        pivots = self.find_pivots(close, self.threshold)
        if len(pivots) < 2:
            self._use_fallback = True
            self._fallback.reanchor(df)
            return
        self._use_fallback = False
        p1_idx, p1_price, _ = pivots[-2]
        p2_idx, p2_price, _ = pivots[-1]
        days = max(p2_idx - p1_idx, 1)
        self.trend_slope = (p2_price - p1_price) / days
        self.last_pivot_price = p2_price
        self.n_pivots_found = len(pivots)

    @classmethod
    def from_params(cls, params: dict) -> "ZigZagMethod":
        obj = cls()
        obj.apply_params(params)
        return obj

    # ---- forecasting -------------------------------------------------------

    def forecast(self, n_steps: int, df: pd.DataFrame = None) -> np.ndarray:
        if self._use_fallback:
            return self._fallback.forecast(n_steps, df)
        out = np.array(
            [self.last_pivot_price + self.trend_slope * (i + 1) for i in range(n_steps)]
        )
        if df is not None and not df.empty:
            bias = _ohl_bias(df)
            out = out * (1 + bias * 0.2)
        return out

    def get_params(self) -> dict:
        return {
            "threshold": self.threshold,
            "trend_slope": self.trend_slope,
            "last_pivot_price": self.last_pivot_price,
            "n_pivots_found": self.n_pivots_found,
            "use_fallback": self._use_fallback,
            "fallback_params": self._fallback.get_params() if self._use_fallback else {},
        }


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

def ensemble_forecast(instances: list, n_steps: int, df: pd.DataFrame = None) -> np.ndarray:
    """Simple mean of all method forecasts."""
    forecasts = [m.forecast(n_steps, df) for m in instances]
    return np.mean(forecasts, axis=0)


METHOD_CLASSES = {
    "MA": MAMethod,
    "RPO": RPOMethod,
    "Zig-Zag": ZigZagMethod,
}


def build_instances_from_params(method_params: dict) -> list:
    """Reconstruct method instances from a saved method_params dict."""
    instances = []
    for method_name, params in method_params.items():
        cls = METHOD_CLASSES.get(method_name)
        if cls is None:
            continue
        instances.append(cls.from_params(params))
    return instances
