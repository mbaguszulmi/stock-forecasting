"""
JSON persistence for trained model parameters.
Each model is one .json file in models/ alongside its chart .png.
"""

import json
from datetime import datetime
from pathlib import Path


def models_dir() -> Path:
    d = Path(__file__).parent.parent / "models"
    d.mkdir(exist_ok=True)
    return d


def save_model(
    ticker: str,
    methods: list,
    indicators: list,
    years: int,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
    split_ratio: float,
    metrics: dict,
    method_params: dict,
    plot_path: str = "",
) -> dict:
    trained_at = datetime.now().isoformat(timespec="seconds")
    date_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    methods_tag = "-".join(sorted(methods))
    filename = f"{ticker}_{methods_tag}_{date_tag}.json"

    model_meta = {
        "filepath": str(models_dir() / filename),
        "ticker": ticker,
        "methods": methods,
        "indicators": indicators,
        "years_of_data": years,
        "trained_at": trained_at,
        "train_start": train_start,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "split_ratio": split_ratio,
        "metrics": metrics,
        "method_params": method_params,
        "plot_path": plot_path,
    }

    path = models_dir() / filename
    with open(path, "w") as f:
        json.dump(model_meta, f, indent=2)

    return model_meta


def load_model(filepath: str) -> dict:
    with open(filepath) as f:
        return json.load(f)


def list_models() -> list:
    files = sorted(models_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    models = []
    for fp in files:
        try:
            with open(fp) as f:
                meta = json.load(f)
            meta["filepath"] = str(fp)
            models.append(meta)
        except Exception:
            pass
    return models
