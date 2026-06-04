"""
Training orchestration: download → features → calibrate → override → metrics → plot → save.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from . import data_loader, features, model_store, plotter
from .methods import METHOD_CLASSES, ensemble_forecast


def _compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    mse = float(mean_squared_error(actual, predicted))
    mae = float(mean_absolute_error(actual, predicted))
    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)
    return {
        "mse": round(mse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 4),
        "accuracy": round(100 - mape, 4),
    }


def _quick_calibrate(method_name: str, train_df: pd.DataFrame, indicators: list) -> dict:
    """Run grid-search calibration for a single method and return best params."""
    cls = METHOD_CLASSES[method_name]
    instance = cls()
    return instance.calibrate(train_df, indicators)


def run_training(
    ticker: str,
    methods: list,
    indicators: list,
    years: int,
    param_overrides: dict = None,
    split_ratio: float = 0.8,
    console=None,
) -> dict:
    """
    Full training pipeline for one ticker.

    param_overrides: {method_name: {param_key: value, ...}, ...}
    console: rich Console (optional, for progress messages)
    Returns: model_meta dict saved to disk.
    """

    def log(msg):
        if console:
            console.print(msg)
        else:
            print(msg)

    # 1. Download data
    log(f"  [cyan]Downloading {ticker}...[/cyan]")
    df = data_loader.download_ohlcv(ticker, years)

    # 2. Apply indicators (always include Price / close)
    df = features.apply_indicators(df, indicators)

    # 3. Train/test split
    n = len(df)
    split_idx = int(n * split_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    log(f"  [dim]Split: {len(train_df)} train days / {len(test_df)} test days[/dim]")

    # 4. Calibrate each method
    best_params_per_method = {}
    for method_name in methods:
        log(f"  [cyan]Calibrating {method_name}...[/cyan]")
        best_params = _quick_calibrate(method_name, train_df, indicators)
        best_params_per_method[method_name] = best_params

    # 5. Apply overrides if provided
    if param_overrides:
        for method_name, overrides in param_overrides.items():
            if method_name in best_params_per_method:
                best_params_per_method[method_name].update(overrides)

    # 6. Build final instances from (possibly overridden) params
    instances = []
    method_params_to_save = {}
    for method_name in methods:
        cls = METHOD_CLASSES[method_name]
        instance = cls.from_params(best_params_per_method[method_name])
        instances.append(instance)
        method_params_to_save[method_name] = instance.get_params()

    # 7. Forecast on test split
    n_test = len(test_df)
    if n_test == 0:
        raise ValueError("Test split is empty. Reduce split_ratio or use more years of data.")

    forecast_arr = ensemble_forecast(instances, n_test, test_df)
    forecast_series = pd.Series(forecast_arr, index=test_df.index, name="Forecast")

    # 8. Metrics
    actual = test_df["close"].values
    metrics = _compute_metrics(actual, forecast_arr)
    log(
        f"  [green]Metrics — MSE:{metrics['mse']:,.1f}  "
        f"MAPE:{metrics['mape']:.2f}%  Acc:{metrics['accuracy']:.2f}%[/green]"
    )

    # 9. Save model JSON
    model_meta = model_store.save_model(
        ticker=ticker,
        methods=methods,
        indicators=indicators,
        years=years,
        train_start=str(train_df.index[0].date()),
        train_end=str(train_df.index[-1].date()),
        test_start=str(test_df.index[0].date()),
        test_end=str(test_df.index[-1].date()),
        split_ratio=split_ratio,
        metrics=metrics,
        method_params=method_params_to_save,
    )

    # 10. Plot and save PNG alongside JSON
    png_path = model_meta["filepath"].replace(".json", ".png")
    png_path = plotter.plot_training_result(
        ticker=ticker,
        train_series=train_df["close"],
        test_series=test_df["close"],
        forecast_series=forecast_series,
        metrics=metrics,
        method_names=methods,
        save_path=png_path,
    )

    # Update model JSON with plot path
    model_meta["plot_path"] = png_path
    import json
    with open(model_meta["filepath"], "w") as f:
        json.dump(model_meta, f, indent=2)

    log(f"  [green]Model saved → {model_meta['filepath']}[/green]")
    return model_meta
