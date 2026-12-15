"""Shared setup for the stage scripts: paths, portfolio returns in %."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

from varbt.data import load_prices, asset_returns, portfolio_returns  # noqa: E402

WINDOW = 500  # days of history behind every forecast (about 2 years)


def portfolio_pct():
    prices, _ = load_prices()
    return portfolio_returns(asset_returns(prices) * 100)


def load_forecasts():
    import pandas as pd
    return {n: pd.read_csv(p, index_col=0, parse_dates=True)
            for n, p in [(p.stem.replace("forecast_", ""), p)
                         for p in sorted(RES.glob("forecast_*.csv"))]}
