"""Load the raw price snapshot and build daily portfolio returns.

Every filter applied to the raw download lives in this file and is logged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PRICE_FILE = RAW / "prices_2026-12-15.csv"

TICKERS = ["SPY", "TLT", "GLD", "EFA"]
# Fixed portfolio weights, rebalanced daily (a constant-mix portfolio).
WEIGHTS = pd.Series({"SPY": 0.40, "TLT": 0.30, "GLD": 0.15, "EFA": 0.15})
# The download ran at 12:50 New York time on 2026-12-15, while the market was
# open, so that last row is an intraday price, not a close. It is dropped.
LAST_FULL_DAY = "2026-12-14"


def load_prices(path: Path = PRICE_FILE, last_day: str = LAST_FULL_DAY):
    """Adjusted (total-return) prices, plus a log of what was removed."""
    raw = pd.read_csv(path, index_col="date", parse_dates=True).sort_index()
    log = [("raw rows", len(raw), f"{raw.index[0].date()} to {raw.index[-1].date()}")]

    after = raw.loc[raw.index > pd.Timestamp(last_day)]
    px = raw.loc[: last_day]
    log.append(("dropped: intraday row (fetched before the close)", len(after),
                ", ".join(str(d.date()) for d in after.index)))

    adj = px[[f"{t}_adj" for t in TICKERS]].copy()
    adj.columns = TICKERS
    n_missing = int(adj.isna().any(axis=1).sum())
    adj = adj.dropna()
    log.append(("dropped: rows with a missing price", n_missing, ""))

    dup = int(adj.index.duplicated().sum())
    adj = adj[~adj.index.duplicated()]
    log.append(("dropped: duplicate dates", dup, ""))

    log.append(("rows used", len(adj), f"{adj.index[0].date()} to {adj.index[-1].date()}"))
    return adj, pd.DataFrame(log, columns=["step", "rows", "detail"])


def asset_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns from adjusted prices (dividends included)."""
    return prices.pct_change().dropna()


def portfolio_returns(rets: pd.DataFrame, weights: pd.Series = WEIGHTS) -> pd.Series:
    """Daily return of the constant-weight portfolio (rebalanced every close)."""
    w = weights.reindex(rets.columns)
    assert np.isclose(w.sum(), 1.0)
    return (rets * w).sum(axis=1).rename("portfolio")
