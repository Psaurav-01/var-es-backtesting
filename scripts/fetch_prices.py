"""Download ~20 years of daily prices for the VaR/ES backtest portfolio.

Source: Yahoo Finance via yfinance. Run on a machine that can reach Yahoo:
    pip install yfinance pandas
    python scripts/fetch_prices.py

Portfolio (fixed weights, set in src, not here):
    SPY  US equities (S&P 500 ETF)
    TLT  US Treasuries, 20y+ (bond ETF)
    GLD  Gold
    EFA  Developed-market equities ex-US

Output, in data/raw/:
    prices_<YYYY-MM-DD>.csv   date, then for each ticker: <T>_close (as traded)
                              and <T>_adj (adjusted for dividends and splits,
                              i.e. a total-return price)
    prices_<YYYY-MM-DD>.json  source, exact date range, row count, when fetched

No cleaning is done here: the raw download is saved as-is so every later
filter is visible in the analysis code.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "TLT", "GLD", "EFA"]
START = "2006-01-01"  # GLD launched Nov 2004, so 2006 gives every ETF a full history


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = yf.download(TICKERS, start=START, auto_adjust=False,
                      progress=False, group_by="column")
    if raw.empty:
        raise RuntimeError("Yahoo returned no data")

    cols = {}
    for t in TICKERS:
        cols[f"{t}_close"] = raw["Close"][t]
        cols[f"{t}_adj"] = raw["Adj Close"][t]
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    csv_path = out_dir / f"prices_{stamp}.csv"
    df.to_csv(csv_path)

    meta = {
        "taken_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Yahoo Finance via yfinance (yf.download, auto_adjust=False)",
        "tickers": TICKERS,
        "first_date": str(df.index.min().date()),
        "last_date": str(df.index.max().date()),
        "rows": int(len(df)),
        "missing_values_per_column": {c: int(df[c].isna().sum()) for c in df.columns},
        "columns": "<T>_close = closing price as traded; <T>_adj = Yahoo adjusted close (dividends and splits), used for returns",
    }
    (out_dir / f"prices_{stamp}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
