"""Price data loading with local caching.

We pull adjusted daily closes from Yahoo Finance (free) and cache them to CSV
so re-runs are instant and offline. Adjusted close already accounts for splits
and dividends, which is what you want for a total-return backtest.
"""
from __future__ import annotations

import os
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def get_prices(
    tickers: list[str],
    start: str = "2008-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Return a DataFrame of adjusted close prices [dates x tickers].

    Missing days are forward-filled (e.g. a holiday on one exchange) and any
    leading NaNs (asset didn't exist yet) are dropped per-column at use time.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    key = "_".join(sorted(tickers)) + f"_{start}_{end or 'latest'}"
    cache = os.path.join(DATA_DIR, f"{key}.csv")

    if use_cache and os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False
    )
    # yfinance returns a column MultiIndex; "Close" is adjusted when auto_adjust=True
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.sort_index().ffill()
    return _merge_cache(prices, cache)


def _merge_cache(fresh: pd.DataFrame, cache: str) -> pd.DataFrame:
    """NEVER let a failed download shrink or wipe the cache (D58; same rule as
    fetch_funding._merge_save, D47).

    On 2026-09-22 yfinance returned "possibly delisted; no price data found" for all six
    coins in the crypto basket. The old code wrote that empty frame straight over the cache,
    destroying 4,300 days of spot history in a gitignored file with no committed copy, and
    the paper tracker then failed to reproduce 26 of its own live-recorded rows. A transient
    vendor outage must never be able to do that.

    Rule: merge per column, keep the cached history wherever the fresh pull is missing or
    shorter, and write atomically so a crash mid-write cannot truncate the file either."""
    try:
        old = pd.read_csv(cache, index_col=0, parse_dates=True)
    except (FileNotFoundError, pd.errors.EmptyDataError, ValueError):
        old = pd.DataFrame()
    if old.empty and fresh.empty:
        return fresh
    if not old.empty:
        merged = {}
        for col in sorted(set(old.columns) | set(fresh.columns)):
            o = old[col].dropna() if col in old.columns else pd.Series(dtype=float)
            n = fresh[col].dropna() if col in fresh.columns else pd.Series(dtype=float)
            if len(n) < len(o):
                print(f"  {os.path.basename(cache)} [{col}]: download returned {len(n)}d "
                      f"< cached {len(o)}d — KEEPING cached history")
            merged[col] = n.combine_first(o)          # union of dates; fresh wins on overlap
        out = pd.DataFrame(merged).sort_index()
    else:
        out = fresh
    tmp = cache + ".tmp"
    out.to_csv(tmp)
    os.replace(tmp, cache)
    return out
