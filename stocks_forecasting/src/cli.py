"""
Interactive CLI menu system.
Uses questionary for multi-select checkboxes when available,
falls back to numbered list + comma input otherwise.
"""

import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import data_loader, evaluator, model_store, trainer

console = Console()

# ---------------------------------------------------------------------------
# questionary availability check
# ---------------------------------------------------------------------------
try:
    import questionary
    QUESTIONARY_AVAILABLE = True
except ImportError:
    QUESTIONARY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Low-level input helpers
# ---------------------------------------------------------------------------

def _multiselect(prompt: str, choices: list, required: bool = True) -> list:
    """Multi-select from a list. Returns at least one item if required=True."""
    while True:
        if QUESTIONARY_AVAILABLE:
            result = questionary.checkbox(prompt, choices=choices).ask()
            if result is None:
                console.print("[red]Cancelled.[/red]")
                sys.exit(0)
        else:
            console.print(f"\n[bold]{prompt}[/bold]")
            for i, c in enumerate(choices, 1):
                console.print(f"  [{i}] {c}")
            raw = console.input("  Select (comma-separated numbers, e.g. 1,3): ").strip()
            if not raw:
                result = []
            else:
                try:
                    indices = [int(x.strip()) - 1 for x in raw.split(",")]
                    result = [choices[i] for i in indices if 0 <= i < len(choices)]
                except (ValueError, IndexError):
                    console.print("[red]Invalid input. Try again.[/red]")
                    continue

        if required and not result:
            console.print("[red]Please select at least one option.[/red]")
            continue
        return result


def _ask_int(prompt: str, min_val: int, max_val: int, default: int = None) -> int:
    default_hint = f" [{default}]" if default is not None else f" ({min_val}-{max_val})"
    while True:
        raw = console.input(f"  {prompt}{default_hint}: ").strip()
        if not raw and default is not None:
            return default
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
            console.print(f"  [red]Enter a number between {min_val} and {max_val}.[/red]")
        except ValueError:
            console.print(f"  [red]Invalid number. Try again.[/red]")


def _ask_float(prompt: str, min_val: float, max_val: float, default: float) -> float:
    while True:
        raw = console.input(f"  {prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            val = float(raw)
            if min_val <= val <= max_val:
                return val
            console.print(f"  [red]Enter a value between {min_val} and {max_val}.[/red]")
        except ValueError:
            console.print(f"  [red]Invalid number. Try again.[/red]")


def _ask_date(prompt: str) -> str:
    import pandas as pd
    while True:
        raw = console.input(f"  {prompt} (YYYY-MM-DD): ").strip()
        try:
            pd.Timestamp(raw)
            return raw
        except Exception:
            console.print("  [red]Invalid date format. Use YYYY-MM-DD.[/red]")


def _confirm(prompt: str, default: bool = True) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    raw = console.input(f"  {prompt} {hint}: ").strip().lower()
    if not raw:
        return default
    return raw in ("y", "yes")


# ---------------------------------------------------------------------------
# Parameter override flow
# ---------------------------------------------------------------------------

def _collect_param_overrides(methods: list, best_params: dict) -> dict:
    """Show auto-selected parameters and let the user override any of them."""
    console.print("\n[bold]Auto-selected parameters:[/bold]")

    rows = []
    for method in methods:
        p = best_params[method]
        if method == "MA":
            rows.append((method, "window", str(p["best_window"]), f"MAPE {p.get('best_mape', '?')}%"))
        elif method == "RPO":
            rows.append((method, "short_ema", str(p["short_period"]), f"MAPE {p.get('best_mape', '?')}%"))
            rows.append((method, "long_ema",  str(p["long_period"]),  ""))
        elif method == "Zig-Zag":
            rows.append((method, "threshold_%", f"{p['threshold'] * 100:.0f}", f"MAPE {p.get('best_mape', '?')}% | pivots: {p.get('n_pivots_found', '?')}"))
            if p.get("use_fallback"):
                console.print(
                    f"  [yellow]⚠ Zig-Zag: fewer than 2 pivots found — will fall back to MA.[/yellow]"
                )

    t = Table(show_header=True, header_style="bold cyan")
    t.add_column("Method"); t.add_column("Parameter"); t.add_column("Value"); t.add_column("Note")
    for row in rows:
        t.add_row(*row)
    console.print(t)

    if not _confirm("Override any parameter?", default=False):
        return {}

    overrides = {}
    for method in methods:
        p = best_params[method]
        console.print(f"\n  [bold]{method}[/bold] (press Enter to keep):")
        if method == "MA":
            w = _ask_int("    MA window", 2, 200, default=p["best_window"])
            if w != p["best_window"]:
                overrides.setdefault("MA", {})["best_window"] = w
        elif method == "RPO":
            s = _ask_int("    RPO short EMA span", 2, 100, default=p["short_period"])
            l = _ask_int("    RPO long EMA span",  2, 200, default=p["long_period"])
            if s != p["short_period"] or l != p["long_period"]:
                overrides.setdefault("RPO", {})["short_period"] = s
                overrides.setdefault("RPO", {})["long_period"] = l
        elif method == "Zig-Zag":
            pct = _ask_float(
                "    Zig-Zag threshold %",
                min_val=1.0, max_val=20.0,
                default=round(p["threshold"] * 100, 0),
            )
            new_thresh = pct / 100
            if abs(new_thresh - p["threshold"]) > 1e-6:
                overrides.setdefault("Zig-Zag", {})["threshold"] = new_thresh

    return overrides


# ---------------------------------------------------------------------------
# Training flow
# ---------------------------------------------------------------------------

def _training_flow():
    console.print(Panel("[bold cyan]Training[/bold cyan]", expand=False))

    # 1. Methods
    methods = _multiselect(
        "Select forecasting methods:",
        choices=["MA", "RPO", "Zig-Zag"],
    )

    # 2. Indicators (Price is always included)
    indicator_choices = ["OBV", "MA", "OHL"]
    extra = _multiselect(
        "Select additional indicators (Price is always included):",
        choices=indicator_choices,
        required=False,
    )
    indicators = ["Price"] + extra

    # 3. Years
    years = _ask_int("Years of historical data", min_val=1, max_val=5, default=2)

    # 4. Split ratio
    split_pct = _ask_int(
        "Train split % (remaining is test)", min_val=60, max_val=95, default=80
    )
    split_ratio = split_pct / 100

    # 5. Load tickers
    try:
        tickers = data_loader.load_tickers()
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        return

    # 6. Confirm summary
    t = Table(title="Training Configuration", show_header=True, header_style="bold")
    t.add_column("Setting"); t.add_column("Value")
    t.add_row("Tickers", ", ".join(tickers))
    t.add_row("Methods", ", ".join(methods))
    t.add_row("Indicators", ", ".join(indicators))
    t.add_row("Years of data", str(years))
    t.add_row("Train / Test split", f"{split_pct}% / {100 - split_pct}%")
    console.print(t)

    if not _confirm("Proceed with training?"):
        console.print("[yellow]Training cancelled.[/yellow]")
        return

    # 7. Per-ticker training with auto-calibration → override
    for idx, ticker in enumerate(tickers, 1):
        console.rule(f"[bold]Ticker {idx}/{len(tickers)}: {ticker}[/bold]")
        try:
            # Quick calibration to get best params for override display
            import pandas as pd
            from . import features as feat
            df_tmp = data_loader.download_ohlcv(ticker, years)
            df_tmp = feat.apply_indicators(df_tmp, indicators)
            n = len(df_tmp)
            train_tmp = df_tmp.iloc[:int(n * split_ratio)]

            best_params = {}
            for method in methods:
                from .trainer import _quick_calibrate
                best_params[method] = _quick_calibrate(method, train_tmp, indicators)

            # Show params and let user override
            overrides = _collect_param_overrides(methods, best_params)

            # Full training run (reuses downloaded data internally)
            trainer.run_training(
                ticker=ticker,
                methods=methods,
                indicators=indicators,
                years=years,
                param_overrides=overrides,
                split_ratio=split_ratio,
                console=console,
            )

        except Exception as e:
            console.print(f"  [red]ERROR for {ticker}: {e}[/red]")
            continue

    console.print("\n[bold green]Training complete! Returning to main menu.[/bold green]\n")


# ---------------------------------------------------------------------------
# Evaluation flow
# ---------------------------------------------------------------------------

def _evaluation_flow():
    console.print(Panel("[bold cyan]Evaluation[/bold cyan]", expand=False))

    models = model_store.list_models()
    if not models:
        console.print("[yellow]No trained models found. Run Training first.[/yellow]")
        return

    # 1. List models
    t = Table(title="Saved Models", show_header=True, header_style="bold cyan", show_lines=True)
    t.add_column("#", width=4, style="dim")
    t.add_column("Ticker", style="bold")
    t.add_column("Methods")
    t.add_column("Indicators")
    t.add_column("Trained At")
    t.add_column("MAPE", justify="right", style="yellow")
    t.add_column("Accuracy", justify="right", style="green")

    for i, m in enumerate(models, 1):
        t.add_row(
            str(i),
            m.get("ticker", "?"),
            " + ".join(m.get("methods", [])),
            ", ".join(m.get("indicators", [])),
            m.get("trained_at", "")[:16],
            f"{m['metrics'].get('mape', '?'):.2f}%" if isinstance(m.get("metrics"), dict) else "?",
            f"{m['metrics'].get('accuracy', '?'):.2f}%" if isinstance(m.get("metrics"), dict) else "?",
        )
    console.print(t)

    # 2. Select model
    model_num = _ask_int("Select model number", min_val=1, max_val=len(models))
    selected = models[model_num - 1]

    # 3. Evaluation type
    console.print("\n[bold]Evaluation type:[/bold]")
    console.print("  [1] Backtest (rolling 1-month windows on historical data)")
    console.print("  [2] Forecast (predict N months ahead)")
    choice = _ask_int("Choice", min_val=1, max_val=2)

    if choice == 1:
        _backtest_flow(selected)
    else:
        _forecast_flow(selected)


def _backtest_flow(model_meta: dict):
    console.print(f"\n[bold]Backtest — {model_meta['ticker']}[/bold]")
    console.print(
        f"  Training range: {model_meta.get('train_start')} → {model_meta.get('test_end')}\n"
    )
    start_date = _ask_date("Backtest start date")
    end_date   = _ask_date("Backtest end date  ")
    initial_capital = _ask_float(
        "Initial capital for P&L simulation", min_val=100.0, max_val=1_000_000_000.0, default=10_000.0
    )

    try:
        evaluator.run_backtest(
            model_meta, start_date, end_date,
            initial_capital=initial_capital,
            console=console,
        )
    except Exception as e:
        console.print(f"[red]Backtest error: {e}[/red]")


def _forecast_flow(model_meta: dict):
    console.print(f"\n[bold]Forward Forecast — {model_meta['ticker']}[/bold]")
    months_ahead = _ask_int("Months ahead to forecast", min_val=1, max_val=2, default=1)
    try:
        evaluator.run_forecast(model_meta, months_ahead, console=console)
    except Exception as e:
        console.print(f"[red]Forecast error: {e}[/red]")


# ---------------------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------------------

def run_main_menu():
    console.print(
        Panel(
            "[bold white]Stocks Forecasting CLI[/bold white]\n"
            "[dim]Methods: MA · RPO · Zig-Zag  |  Data: yfinance[/dim]",
            title="[cyan]Welcome[/cyan]",
            expand=False,
        )
    )

    while True:
        console.print("\n[bold]Main Menu[/bold]")
        console.print("  [1] Training")
        console.print("  [2] Evaluation")
        console.print("  [0] Exit\n")

        choice = console.input("Select option: ").strip()

        if choice == "1":
            _training_flow()
        elif choice == "2":
            _evaluation_flow()
        elif choice == "0":
            console.print("[dim]Goodbye![/dim]")
            break
        else:
            console.print("[red]Invalid option. Enter 0, 1, or 2.[/red]")
