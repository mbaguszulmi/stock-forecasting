"""
Evaluation: walk-forward backtest (1-month windows) and forward forecast.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from . import data_loader, features, plotter
from .methods import build_instances_from_params, ensemble_forecast


TRADING_DAYS_PER_MONTH = 21


def _compute_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = actual != 0
    if not mask.any():
        return float("inf")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


# ---------------------------------------------------------------------------
# P&L simulation
# ---------------------------------------------------------------------------

def _simulate_pnl(window_results: list, initial_capital: float = 10_000.0) -> dict:
    """
    Long-only trading simulation driven by forecast direction signals.

    Signal logic per day:
      - Compare forecast[t] to forecast[t-1] (or actual[0] at window start).
      - BUY  when signal turns upward  and we are flat.
      - SELL when signal turns downward and we are long.
    Trades are executed at the actual closing price for that day.
    An open position at the end of the final window is force-closed.
    """
    capital = initial_capital
    position = 0.0       # shares held
    entry_price = 0.0
    entry_date = None
    trades = []
    equity_curve = [initial_capital]

    for wr in window_results:
        forecast = wr["forecast"]
        actual = wr["actual"]
        dates = list(wr["dates"])
        n = len(forecast)

        for t in range(n):
            prev_fc = forecast[t - 1] if t > 0 else actual[0]
            going_up = forecast[t] > prev_fc
            price = actual[t]

            if going_up and position == 0 and capital > 0:
                position = capital / price
                entry_price = price
                entry_date = dates[t]
                capital = 0.0

            elif not going_up and position > 0:
                proceeds = position * price
                ret_pct = (price - entry_price) / entry_price * 100
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": dates[t],
                    "entry_price": round(entry_price, 4),
                    "exit_price": round(price, 4),
                    "return_pct": round(ret_pct, 4),
                    "pnl": round(proceeds - position * entry_price, 4),
                    "win": ret_pct > 0,
                })
                capital = proceeds
                position = 0.0

            equity_curve.append(capital + position * price)

    # Force-close any open position at end of last window
    if position > 0:
        final_price = window_results[-1]["actual"][-1]
        final_date = list(window_results[-1]["dates"])[-1]
        proceeds = position * final_price
        ret_pct = (final_price - entry_price) / entry_price * 100
        trades.append({
            "entry_date": entry_date,
            "exit_date": final_date,
            "entry_price": round(entry_price, 4),
            "exit_price": round(final_price, 4),
            "return_pct": round(ret_pct, 4),
            "pnl": round(proceeds - position * entry_price, 4),
            "win": ret_pct > 0,
        })
        capital = proceeds
        position = 0.0

    total_return_pct = (capital - initial_capital) / initial_capital * 100
    n_wins = sum(1 for t in trades if t["win"])
    win_rate = n_wins / len(trades) * 100 if trades else 0.0

    # Max drawdown
    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    return {
        "trades": trades,
        "initial_capital": initial_capital,
        "final_capital": round(capital, 2),
        "total_return_pct": round(total_return_pct, 4),
        "win_rate": round(win_rate, 2),
        "n_trades": len(trades),
        "max_drawdown_pct": round(max_dd, 4),
        "equity_curve": equity_curve,
    }


def _print_pnl_results(pnl: dict, console=None):
    try:
        from rich.table import Table
        from rich.panel import Panel
        from rich.console import Console
        con = console or Console()

        # Summary panel
        ret = pnl["total_return_pct"]
        ret_color = "green" if ret >= 0 else "red"
        summary = (
            f"Initial Capital : {pnl['initial_capital']:>12,.2f}\n"
            f"Final Capital   : {pnl['final_capital']:>12,.2f}\n"
            f"Total Return    : [{ret_color}]{ret:>+.2f}%[/{ret_color}]\n"
            f"Win Rate        : {pnl['win_rate']:>11.2f}%\n"
            f"# Trades        : {pnl['n_trades']:>12}\n"
            f"Max Drawdown    : {pnl['max_drawdown_pct']:>11.2f}%"
        )
        con.print(Panel(summary, title="[bold]P&L Summary[/bold]", expand=False))

        # Trades table (cap display at 40 most recent to avoid flooding terminal)
        trades = pnl["trades"]
        if not trades:
            con.print("[yellow]  No trades were generated (forecast always trending in one direction).[/yellow]")
            return

        display_trades = trades[-40:] if len(trades) > 40 else trades
        if len(trades) > 40:
            con.print(f"[dim]  (Showing last 40 of {len(trades)} trades)[/dim]")

        t = Table(title="Trade Log", show_lines=True, show_header=True, header_style="bold cyan")
        t.add_column("#", style="dim", width=4)
        t.add_column("Entry Date", style="cyan")
        t.add_column("Exit Date", style="cyan")
        t.add_column("Entry $", justify="right")
        t.add_column("Exit $", justify="right")
        t.add_column("P&L $", justify="right")
        t.add_column("Return %", justify="right")

        start_idx = len(trades) - len(display_trades) + 1
        for idx, tr in enumerate(display_trades, start_idx):
            ret_pct = tr["return_pct"]
            style = "green" if tr["win"] else "red"
            entry_d = tr["entry_date"].date() if hasattr(tr["entry_date"], "date") else tr["entry_date"]
            exit_d  = tr["exit_date"].date()  if hasattr(tr["exit_date"],  "date") else tr["exit_date"]
            t.add_row(
                str(idx),
                str(entry_d),
                str(exit_d),
                f"{tr['entry_price']:,.4f}",
                f"{tr['exit_price']:,.4f}",
                f"[{style}]{tr['pnl']:+,.2f}[/{style}]",
                f"[{style}]{ret_pct:+.2f}%[/{style}]",
            )

        con.print(t)

    except ImportError:
        print(f"\n  P&L Summary:")
        print(f"    Final Capital : {pnl['final_capital']:,.2f}")
        print(f"    Total Return  : {pnl['total_return_pct']:+.2f}%")
        print(f"    Win Rate      : {pnl['win_rate']:.2f}%")
        print(f"    # Trades      : {pnl['n_trades']}")
        print(f"    Max Drawdown  : {pnl['max_drawdown_pct']:.2f}%")


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def run_backtest(
    model_meta: dict,
    start_date: str,
    end_date: str,
    initial_capital: float = 10_000.0,
    console=None,
):
    def log(msg):
        if console:
            console.print(msg)
        else:
            print(msg)

    ticker = model_meta["ticker"]
    log(f"  [cyan]Downloading {ticker} for backtest range {start_date} → {end_date}...[/cyan]")

    df = data_loader.download_ohlcv_range(ticker, start_date, end_date)
    df = features.apply_indicators(df, model_meta["indicators"])

    instances = build_instances_from_params(model_meta["method_params"])

    n = len(df)
    if n < TRADING_DAYS_PER_MONTH:
        log(f"  [red]Not enough data for backtest (need ≥{TRADING_DAYS_PER_MONTH} days).[/red]")
        return

    # Days of prior history used to re-anchor each window's price-level anchors.
    # Must be long enough to compute EMA(26) and MA(50) reliably.
    ANCHOR_LOOKBACK = 60

    window_results = []
    i = 0
    while i + TRADING_DAYS_PER_MONTH <= n:
        window_df = df.iloc[i: i + TRADING_DAYS_PER_MONTH]

        # Re-anchor all method instances to the price level just before this window.
        # This fixes forecast misalignment when the backtest range differs from the
        # training period: anchors (last EMA, last MA, last pivot) are updated to the
        # current market level while calibrated structural params (spans, window, threshold)
        # are preserved unchanged.
        context_df = df.iloc[max(0, i - ANCHOR_LOOKBACK): i] if i > 0 else window_df
        for inst in instances:
            inst.reanchor(context_df)

        forecast_arr = ensemble_forecast(instances, TRADING_DAYS_PER_MONTH, window_df)
        actual = window_df["close"].values

        mse = float(mean_squared_error(actual, forecast_arr))
        mae = float(mean_absolute_error(actual, forecast_arr))
        mape = _compute_mape(actual, forecast_arr)
        accuracy = 100 - mape

        window_results.append({
            "window": len(window_results) + 1,
            "start": window_df.index[0],
            "end": window_df.index[-1],
            "dates": window_df.index,
            "forecast": forecast_arr,
            "actual": actual,
            "mse": round(mse, 2),
            "mae": round(mae, 2),
            "mape": round(mape, 4),
            "accuracy": round(accuracy, 4),
        })
        i += TRADING_DAYS_PER_MONTH

    _print_backtest_table(window_results, console)

    pnl_result = _simulate_pnl(window_results, initial_capital)
    _print_pnl_results(pnl_result, console)

    plotter.plot_backtest_result(df, window_results, model_meta, pnl_result)


def _print_backtest_table(window_results: list, console=None):
    try:
        from rich.table import Table
        from rich.console import Console
        con = console or Console()
        table = Table(title="Backtest Results (1-month rolling windows)", show_lines=True)
        table.add_column("#", style="dim", width=4)
        table.add_column("Start", style="cyan")
        table.add_column("End", style="cyan")
        table.add_column("MSE", justify="right")
        table.add_column("MAE", justify="right")
        table.add_column("MAPE", justify="right", style="yellow")
        table.add_column("Accuracy", justify="right", style="green")

        for wr in window_results:
            acc_style = "green" if wr["accuracy"] >= 50 else "red"
            table.add_row(
                str(wr["window"]),
                str(wr["start"].date()),
                str(wr["end"].date()),
                f"{wr['mse']:,.0f}",
                f"{wr['mae']:,.2f}",
                f"{wr['mape']:.2f}%",
                f"[{acc_style}]{wr['accuracy']:.2f}%[/{acc_style}]",
            )

        avg_mape = float(np.mean([w["mape"] for w in window_results]))
        avg_acc = float(np.mean([w["accuracy"] for w in window_results]))
        table.add_section()
        table.add_row(
            "AVG", "", "",
            "",
            "",
            f"{avg_mape:.2f}%",
            f"{avg_acc:.2f}%",
        )
        con.print(table)
    except ImportError:
        for wr in window_results:
            print(
                f"  Window {wr['window']:>2}: {wr['start'].date()} → {wr['end'].date()}  "
                f"MAPE={wr['mape']:.2f}%  Acc={wr['accuracy']:.2f}%"
            )


# ---------------------------------------------------------------------------
# Forward forecast
# ---------------------------------------------------------------------------

def run_forecast(model_meta: dict, months_ahead: int, console=None):
    def log(msg):
        if console:
            console.print(msg)
        else:
            print(msg)

    ticker = model_meta["ticker"]
    instances = build_instances_from_params(model_meta["method_params"])
    n_steps = months_ahead * TRADING_DAYS_PER_MONTH

    # Download 3 months of recent history for context
    last_known = pd.Timestamp(model_meta["test_end"])
    history_start = str((last_known - pd.DateOffset(months=3)).date())
    history_end = str(last_known.date())

    log(f"  [cyan]Downloading {ticker} recent history for context...[/cyan]")
    try:
        history_df = data_loader.download_ohlcv_range(ticker, history_start, history_end)
        history_df = features.apply_indicators(history_df, model_meta["indicators"])
        history_series = history_df["close"]
    except Exception as e:
        log(f"  [yellow]Could not fetch recent history ({e}). Using training end date.[/yellow]")
        history_series = pd.Series(
            [model_meta["method_params"].get("MA", {}).get("last_close", 0)],
            index=[last_known],
        )
        history_df = pd.DataFrame()

    # Generate forecast
    forecast_arr = ensemble_forecast(
        instances, n_steps, history_df if not history_df.empty else None
    )

    # Build future business-day index
    future_dates = pd.bdate_range(
        start=last_known + pd.Timedelta(days=1),
        periods=n_steps,
    )
    forecast_series = pd.Series(forecast_arr, index=future_dates, name="Forecast")

    log(
        f"  [green]Forecast generated: {n_steps} business days "
        f"({future_dates[0].date()} → {future_dates[-1].date()})[/green]"
    )

    plotter.plot_forecast_result(history_series, forecast_series, model_meta, months_ahead)
