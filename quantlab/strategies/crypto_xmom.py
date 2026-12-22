"""Crypto CROSS-SECTIONAL MOMENTUM (relative strength) — the 5th edge.

Long the coins that have outperformed over the past ~month, short the laggards, dollar-neutral
across a broad coin set. This is RELATIVE (cross-sectional) momentum (Jegadeesh-Titman), NOT the
time-series trend of crypto-TREND (which trades each coin vs its own past and can be net long/
short). Different mechanism -> ~uncorrelated to crypto-trend (corr ~+0.1).

Why it works AND keeps working: under-reaction / herding to coin-specific information in the most
retail-driven, narrative-chasing market. Why we only found it now: it needs BREADTH — it FAILED on
6 coins (D27) and only worked once the universe broadened to ~40 perps (the same breadth lesson as
funding carry). Honest caveat: that 40-coin universe is CURRENT survivors -> survivorship bias;
size with that in mind and forward-validate.

No look-ahead: the signal at close t uses prices up to t (lagged `skip` days); the backtest shifts
weights +1 before they earn a return.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def crypto_xmom_weights(prices: pd.DataFrame, lookback: int = 30, skip: int = 2,
                        vol_lookback: int = 30, target_vol_per_asset: float = 0.15,
                        max_lev: float = 2.0) -> pd.DataFrame:
    """Dollar-neutral, inverse-vol weights: long past `lookback`-day winners / short losers.

    `skip` drops the most recent days (avoid the dead short-term-reversal zone). Cross-sectional
    z-score makes it relative + dollar-neutral; inverse-vol sizes each coin to equal risk.
    """
    rets = prices.pct_change()
    raw = prices.shift(skip) / prices.shift(lookback) - 1.0       # past return; positive = winner
    z = raw.sub(raw.mean(axis=1), axis=0).div(raw.std(axis=1).replace(0.0, np.nan), axis=0)
    vol = rets.rolling(vol_lookback).std() * np.sqrt(365)
    inv = (target_vol_per_asset / vol).clip(upper=max_lev)
    pos = z * inv
    pos = pos.sub(pos.mean(axis=1), axis=0)                       # keep dollar-neutral after inv-vol
    n = pos.abs().sum(axis=1).replace(0.0, np.nan)
    return pos.div(n, axis=0).fillna(0.0)
