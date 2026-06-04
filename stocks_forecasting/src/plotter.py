"""
Matplotlib visualisation for training results, backtest, and forward forecast.
Styling mirrors the reference holt_forecast.py implementation.
"""

import os
import platform

import matplotlib
if platform.system() != "Darwin" and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import model_store as _ms


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _apply_date_format(ax, fig):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b '%y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate(rotation=30, ha="right")
    ax.grid(True, linestyle="--", alpha=0.4)


def _metrics_box(ax, metrics: dict):
    text = (
        f"MSE  : {metrics['mse']:,.0f}\n"
        f"MAE  : {metrics['mae']:,.0f}\n"
        f"MAPE : {metrics['mape']:.2f}%\n"
        f"Acc  : {metrics['accuracy']:.2f}%"
    )
    props = dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.85, edgecolor="gray")
    ax.text(
        0.01, 0.97, text,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=props,
    )


def _save_and_show(fig, path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Training result chart
# ---------------------------------------------------------------------------

def plot_training_result(
    ticker: str,
    train_series: pd.Series,
    test_series: pd.Series,
    forecast_series: pd.Series,
    metrics: dict,
    method_names: list,
    save_path: str = "",
) -> str:
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(train_series.index, train_series.values,
            color="#2196F3", linewidth=2.0, label=f"Train Data ({len(train_series)} days)")

    ax.plot(test_series.index, test_series.values,
            color="#4CAF50", linewidth=2.0, linestyle="--",
            label=f"Test Data ({len(test_series)} days)")

    ax.plot(forecast_series.index, forecast_series.values,
            color="#F44336", linewidth=2.0, linestyle="-.",
            label=f"Forecast ({len(forecast_series)} days)")

    split_date = train_series.index[-1]
    ax.axvline(x=split_date, color="gray", linestyle=":", linewidth=1.2, alpha=0.8)
    ymin, ymax = ax.get_ylim()
    ax.text(split_date, ymin, " train | test", fontsize=8, color="gray", va="bottom")

    if len(test_series) > 0:
        ax.axvspan(test_series.index[0], test_series.index[-1], alpha=0.06, color="#F44336")

    _metrics_box(ax, metrics)

    methods_label = " + ".join(method_names)
    ax.set_title(
        f"{methods_label} Forecast — {ticker}\n"
        f"Train: {train_series.index[0].date()} → {train_series.index[-1].date()}  |  "
        f"Forecast: {test_series.index[0].date()} → {test_series.index[-1].date()}",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Close Price")
    ax.legend(loc="upper right", fontsize=9)
    _apply_date_format(ax, fig)

    if not save_path:
        methods_tag = "-".join(sorted(method_names))
        from datetime import datetime
        date_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = str(_ms.models_dir() / f"{ticker}_{methods_tag}_{date_tag}.png")

    return _save_and_show(fig, save_path)


# ---------------------------------------------------------------------------
# Backtest chart
# ---------------------------------------------------------------------------

def plot_backtest_result(
    full_df: pd.DataFrame,
    window_results: list,
    model_meta: dict,
    pnl_result: dict = None,
):
    n_rows = 2 if pnl_result else 1
    height = 10 if pnl_result else 5
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, height),
                             gridspec_kw={"height_ratios": [3, 2]} if pnl_result else {})
    ax = axes[0] if pnl_result else axes

    ax.plot(full_df.index, full_df["close"].values,
            color="#2196F3", linewidth=1.8, label="Actual Price")

    colors = ["#F44336", "#E91E63", "#9C27B0", "#FF9800", "#009688"]
    for i, wr in enumerate(window_results):
        dates = wr["dates"]
        forecast = wr["forecast"]
        ax.plot(dates, forecast,
                color=colors[i % len(colors)], linewidth=1.5, linestyle="-.",
                alpha=0.8, label=f"Window {i+1} Forecast" if i < 5 else None)
        ax.axvspan(dates[0], dates[-1],
                   alpha=0.03, color=colors[i % len(colors)])

    ticker = model_meta["ticker"]
    methods_label = " + ".join(model_meta["methods"])
    avg_mape = float(np.mean([w["mape"] for w in window_results]))

    props = dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.85, edgecolor="gray")
    ax.text(0.01, 0.97,
            f"Avg MAPE : {avg_mape:.2f}%\nWindows  : {len(window_results)}",
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            fontfamily="monospace", bbox=props)

    ax.set_title(
        f"Backtest — {ticker} | {methods_label}\n"
        f"{full_df.index[0].date()} → {full_df.index[-1].date()}  "
        f"({len(window_results)} rolling windows × 21 trading days)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Close Price")
    ax.legend(loc="upper right", fontsize=8)
    _apply_date_format(ax, fig)

    # -- Equity curve subplot -------------------------------------------------
    if pnl_result:
        ax2 = axes[1]
        equity = np.array(pnl_result["equity_curve"])
        initial = pnl_result["initial_capital"]

        # Build a rough date axis: one point per trading day across all windows
        all_dates = []
        for wr in window_results:
            all_dates.extend(list(wr["dates"]))
        # equity_curve has one extra entry at the start (initial capital)
        eq_dates = [all_dates[0]] + all_dates
        eq_dates = eq_dates[: len(equity)]  # align lengths

        color_eq = "#4CAF50" if equity[-1] >= initial else "#F44336"
        ax2.plot(eq_dates, equity, color=color_eq, linewidth=1.8, label="Portfolio Value")
        ax2.axhline(y=initial, color="gray", linestyle="--", linewidth=1.0, alpha=0.7,
                    label=f"Initial Capital ({initial:,.0f})")
        ax2.fill_between(eq_dates, initial, equity, alpha=0.12, color=color_eq)

        # Mark individual trades on equity curve
        for tr in pnl_result["trades"]:
            exit_d = tr["exit_date"]
            if exit_d in all_dates:
                idx = all_dates.index(exit_d)
                eq_val = equity[min(idx + 1, len(equity) - 1)]
                marker_color = "#4CAF50" if tr["win"] else "#F44336"
                ax2.scatter(exit_d, eq_val, color=marker_color, s=40, zorder=5, alpha=0.8)

        ret = pnl_result["total_return_pct"]
        ret_sign = "+" if ret >= 0 else ""
        box2 = dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.85, edgecolor="gray")
        ax2.text(
            0.01, 0.97,
            f"Return   : {ret_sign}{ret:.2f}%\n"
            f"Win Rate : {pnl_result['win_rate']:.2f}%\n"
            f"Trades   : {pnl_result['n_trades']}\n"
            f"Max DD   : -{pnl_result['max_drawdown_pct']:.2f}%",
            transform=ax2.transAxes, fontsize=9, verticalalignment="top",
            fontfamily="monospace", bbox=box2,
        )

        ax2.set_title("Simulated P&L (Long-Only, Forecast-Driven Signals)", fontsize=11)
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Portfolio Value")
        ax2.legend(loc="upper right", fontsize=8)
        _apply_date_format(ax2, fig)

    plt.tight_layout()
    plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Forward forecast chart
# ---------------------------------------------------------------------------

def plot_forecast_result(
    history_series: pd.Series,
    forecast_series: pd.Series,
    model_meta: dict,
    months_ahead: int,
):
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(history_series.index, history_series.values,
            color="#2196F3", linewidth=2.0, label="Recent History")

    ax.plot(forecast_series.index, forecast_series.values,
            color="#F44336", linewidth=2.0, linestyle="-.",
            label=f"Forecast (+{months_ahead} month{'s' if months_ahead > 1 else ''})")

    boundary = history_series.index[-1]
    ax.axvline(x=boundary, color="gray", linestyle=":", linewidth=1.2, alpha=0.8)
    ymin, _ = ax.get_ylim()
    ax.text(boundary, ymin, " history | forecast", fontsize=8, color="gray", va="bottom")

    if len(forecast_series) > 0:
        ax.axvspan(forecast_series.index[0], forecast_series.index[-1],
                   alpha=0.06, color="#F44336")

    ticker = model_meta["ticker"]
    methods_label = " + ".join(model_meta["methods"])
    trained_at = model_meta.get("trained_at", "")[:10]

    is_jk = ticker.upper().endswith(".JK")
    jk_note = "\n⚠ .JK: dates approx (business days, excl. Indonesian holidays)" if is_jk else ""

    props = dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.85, edgecolor="gray")
    ax.text(0.01, 0.97,
            f"Method   : {methods_label}\nTrained  : {trained_at}{jk_note}",
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            fontfamily="monospace", bbox=props)

    ax.set_title(
        f"Forward Forecast — {ticker} | {methods_label}\n"
        f"Horizon: {months_ahead} month{'s' if months_ahead > 1 else ''} "
        f"({len(forecast_series)} business days from {forecast_series.index[0].date()})",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Close Price")
    ax.legend(loc="upper right", fontsize=9)
    _apply_date_format(ax, fig)
    plt.tight_layout()
    plt.show()
    plt.close(fig)
