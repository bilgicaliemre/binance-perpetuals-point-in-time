"""Crypto FUNDING-RATE CARRY — harvest the perpetual-swap funding premium.

On a perpetual swap, longs pay shorts (positive funding) to keep the perp pinned to spot.
Persistently positive funding = over-leveraged, over-optimistic longs -> you are PAID to be
short (and price tends to mean-revert down); persistently negative funding = the reverse.
We harvest it CROSS-SECTIONALLY and dollar-neutral: long the most-negative-funding coins,
short the most-positive, inverse-vol sized. P&L = price move + funding collected.

Why it should persist AND diversify what we trade:
  - It is a CARRY / liquidity-provision premium in the most retail-driven, leverage-crazed,
    under-arbitraged liquid market (crypto) — the same inefficiency that made crypto-TREND work,
    but a DIFFERENT signal (positioning/carry, not trend) -> ~uncorrelated to it.
  - The catch is turnover: raw daily funding turns the book over ~260x/yr and dies on cost.
    But funding is PERSISTENT (regimes last 1-2 weeks), so SMOOTHING the signal + a no-trade
    buffer cut turnover ~15x while keeping the edge -> it survives realistic perp costs.

Data: Binance public funding-rate + perp-price history (free, no key) via scripts/fetch_funding.py.
No look-ahead: the signal at close t uses funding/prices up to t; the backtest shifts weights +1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def funding_carry_weights(funding: pd.DataFrame, prices: pd.DataFrame,
                          smooth: int = 7, vol_lookback: int = 30,
                          target_vol_per_asset: float = 0.50, max_lev: float = 3.0) -> pd.DataFrame:
    """Dollar-neutral, inverse-vol weights: long low/negative-funding coins, short high/positive.

    `smooth` averages funding over the past N days (it persists) to cut turnover. Caller applies
    a no-trade buffer and the funding-inclusive P&L.
    """
    fs = funding.rolling(smooth).mean() if smooth > 1 else funding
    z = fs.sub(fs.mean(axis=1), axis=0).div(fs.std(axis=1).replace(0.0, np.nan), axis=0)
    vol = prices.pct_change().rolling(vol_lookback).std() * np.sqrt(365)
    inv = (target_vol_per_asset / vol).clip(upper=max_lev)
    raw = (-z) * inv                                   # long low/neg funding
    raw = raw.sub(raw.mean(axis=1), axis=0)            # keep dollar-neutral after inverse-vol
    n = raw.abs().sum(axis=1).replace(0.0, np.nan)
    return raw.div(n, axis=0).fillna(0.0)


def funding_carry_pnl(weights: pd.DataFrame, prices: pd.DataFrame, funding: pd.DataFrame,
                      cost_bps: float | dict | pd.Series = 5.0) -> pd.DataFrame:
    """Daily net P&L: position (t-1) earns price move (t) and pays/collects funding (t), minus cost.

    cost_bps accepts a symbol->bps dict/Series for per-coin tiered costs (same contract as
    backtest.run_backtest: it must cover every traded column, missing symbols raise)."""
    eff = prices.pct_change() - funding                # fold funding collection into the return
    gross = (weights.shift(1) * eff).sum(axis=1)
    per_asset = (weights - weights.shift(1)).abs().fillna(0.0)
    turnover = per_asset.sum(axis=1)
    if isinstance(cost_bps, (dict, pd.Series)):
        bps = pd.Series(cost_bps, dtype=float).reindex(weights.columns)
        if bps.isna().any():
            raise ValueError(f"cost_bps dict is missing traded symbols: "
                             f"{sorted(bps[bps.isna()].index)[:8]}")
        cost = (per_asset * (bps / 1e4)).sum(axis=1)
    else:
        cost = turnover * cost_bps / 1e4
    net = gross - cost
    return pd.DataFrame({"gross": gross, "cost": cost, "net": net, "turnover": turnover})
