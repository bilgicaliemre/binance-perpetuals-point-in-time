"""Diversified cross-asset trend-following (managed futures, solo-trader style).

This is the strategy Robert Carver and Andreas Clenow actually run. The idea:
trends exist in EVERY asset class (stocks, bonds, gold, commodities, currencies),
and trend signals across them are fairly uncorrelated — so trading a diversified
basket gives you many independent bets (the √breadth free lunch) and a much higher
Sharpe than trend on any single market.

Construction (deliberately simple/robust, Carver-style):
  - Forecast = average of the trend SIGN across several speeds (fast/medium/slow),
    so we're not betting on one magic lookback.
  - Size each position inversely to its own volatility (risk parity), so calm bonds
    and wild oil contribute equal risk.
  - Average across instruments; portfolio vol is then targeted in the backtest.
Why it should persist: part risk premium (trend-followers provide liquidity to
hedgers), part behavioral (slow reaction to new information). Survives because it
needs diversification + discipline, not speed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def diversified_trend_weights(
    prices: pd.DataFrame,
    lookbacks=(63, 126, 252),
    vol_lookback: int = 33,
    target_vol_per_asset: float = 0.15,
    max_leverage_per_asset: float = 2.0,
) -> pd.DataFrame:
    """v1: multi-speed, vol-scaled trend using a BINARY sign() forecast (crude)."""
    rets = prices.pct_change()
    forecast = sum(np.sign(prices.pct_change(L)) for L in lookbacks) / len(lookbacks)
    vol = rets.rolling(vol_lookback).std() * np.sqrt(252)
    inv_vol = (target_vol_per_asset / vol).clip(upper=max_leverage_per_asset)
    raw = forecast * inv_vol
    n = raw.notna().sum(axis=1).replace(0, np.nan)
    return raw.div(n, axis=0).fillna(0.0)


def _ewmac(prices: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    """One EWMAC trend forecast: fast minus slow EWMA of price, risk-normalized.

    Unlike sign() (which only says up/down), this is CONTINUOUS — it measures how
    STRONG the trend is, so we bet bigger on clear trends and smaller on weak ones.
    Capped at ±2 so one runaway market can't dominate.
    """
    raw = prices.ewm(span=fast, min_periods=fast).mean() - prices.ewm(span=slow, min_periods=slow).mean()
    price_vol = prices.pct_change().rolling(36).std() * prices   # vol in price units
    return (raw / price_vol).clip(-2, 2)


def diversified_trend_weights_v2(
    prices: pd.DataFrame,
    pairs=((16, 64), (32, 128), (64, 256)),
    vol_lookback: int = 33,
    target_vol_per_asset: float = 0.15,
    max_leverage_per_asset: float = 2.0,
) -> pd.DataFrame:
    """v2 (Carver-style): CONTINUOUS multi-speed EWMAC forecast, vol-scaled.

    Sizes positions by trend strength, not just direction. This is the main quality
    upgrade — same risk budget, but capital flows to the clearest trends.
    """
    rets = prices.pct_change()
    forecasts = [_ewmac(prices, f, s) for f, s in pairs]
    forecast = (sum(forecasts) / len(forecasts)) / 2.0          # rescale ~[-1, 1]
    vol = rets.rolling(vol_lookback).std() * np.sqrt(252)
    inv_vol = (target_vol_per_asset / vol).clip(upper=max_leverage_per_asset)
    raw = forecast * inv_vol
    n = raw.notna().sum(axis=1).replace(0, np.nan)
    return raw.div(n, axis=0).fillna(0.0)
