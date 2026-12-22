"""A small, honest, vectorized backtester.

Two rules it enforces so you don't lie to yourself:
  1. No look-ahead: weights decided using data up to the close of day t only
     earn the *return of day t+1*. We do this with a .shift(1).
  2. Trading isn't free: every change in target weights pays a cost proportional
     to turnover. Set cost_bps to your realistic round-trip cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def buffer_weights(target: pd.DataFrame, width: float = 0.05,
                   neutralize: bool = False, to_edge: bool = False) -> pd.DataFrame:
    """Apply a no-trade buffer to reduce turnover (and thus costs).

    Instead of chasing the target every day, we only move a position when it has
    drifted more than `width` (in weight units) from where we already hold it. Small
    daily wiggles are ignored — Carver's buffering — which lifts net return by cutting
    needless trading. Path-dependent, so we iterate day by day.

    TO_EDGE (D48): the original breach rule jumps the position ALL THE WAY to target the
    moment the band is crossed. Carver's actual rule trades only to the NEAREST EDGE of
    the band. The difference is not cosmetic: with a 0.05 band on a book whose median
    per-coin weight is ~0.02, "jump to target" means a coin can sit at the wrong SIGN for
    days (gap < width, so no trade) and then flip its whole position at once — the CHZ
    pathology found in the live dry-run. Trade-to-edge halves turnover with OOS Sharpe
    unchanged, and wins outright once real costs exceed ~15-20bps.

      *** to_edge is ONLY valid where gross is renormalized afterwards (i.e. the
      neutralize=True L/S sleeves). *** Trade-to-edge parks the position up to `width`
      SHORT of target; with no renormalization that is a permanent under-hold. Measured
      on the directional trend sleeve (neutralize=False, per-coin weight ~0.023 vs a 0.05
      band): mean gross 0.144 -> 0.086 (59% of intended risk) and OOS Sharpe 0.43 -> 0.09.
      So directional sleeves MUST leave this False. Enforced below.

    Two corrections from the 2026-07 deployment audit (D43):
      * FORCE-EXIT: whenever an asset's target is exactly 0 (e.g. a perp whose price
        feed ended -> NaN -> fillna(0)), always trade it flat, ignoring the buffer.
        Otherwise a small held weight (< width) can never be closed, so a delisted /
        renamed coin (MATIC->POL, EOS) freezes at a stale nonzero weight forever — and
        a live bot would try to short a contract that no longer trades.
      * NEUTRALIZE (dollar-neutral L/S sleeves only, opt-in): the per-asset band lets
        the long and short legs cross their thresholds on DIFFERENT days, so the held
        book drifts off net-zero and picks up an unintended directional beta (measured
        +0.2 corr to the crypto market on the funding sleeve). With neutralize=True we
        re-center each row to net-zero across its ACTIVE positions and renormalize gross,
        restoring the dollar-neutrality the signal was constructed with. Directional
        sleeves (trend) must leave this False.
    """
    if to_edge and not neutralize:
        raise ValueError("to_edge=True requires neutralize=True (which renormalizes gross); "
                         "without it the band becomes a permanent under-hold — see docstring")
    cols = target.columns
    prev = pd.Series(0.0, index=cols)
    rows = []
    for _, row in target.iterrows():
        if to_edge:
            # Inside the band -> unchanged; outside -> trade only to the nearest edge.
            new = prev.clip(lower=row - width, upper=row + width)
        else:
            move = (row - prev).abs() > width
            new = prev.where(~move, row)
        if neutralize:
            # Force-exit exact-zero targets — the delisting guard — only for the L/S sleeves.
            # Directional trend keeps the pure Carver buffer: its sign() forecasts can hit a
            # transient exact 0 on knife-edge days, and force-exiting those just churns turnover.
            new = new.where(~((row == 0.0) & (prev != 0.0)), 0.0)
        prev = new
        rows.append(prev.copy())
    out = pd.DataFrame(rows, index=target.index)

    if neutralize:
        active = out != 0.0
        n_active = active.sum(axis=1).replace(0, np.nan)
        out = out.sub((out.sum(axis=1) / n_active).fillna(0.0), axis=0).where(active, 0.0)
        gross = out.abs().sum(axis=1).replace(0.0, np.nan)
        out = out.div(gross, axis=0).fillna(0.0)
    return out


def run_backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float | dict | pd.Series = 2.0,
) -> pd.DataFrame:
    """Backtest target weights against prices.

    Args:
        prices: adjusted close [dates x assets]
        weights: target portfolio weights [dates x assets], decided at close of t
        cost_bps: cost per 1.0 of turnover, in basis points (2 bps ~ liquid ETF).
            A dict/Series maps symbol -> bps for per-asset costs (a flat scalar
            underprices illiquid tail coins by 2-3x — hyperresearch 2026-08); it
            must cover EVERY traded column — a silent default would underprice
            exactly the coins where cost matters most, so missing symbols raise.

    Returns a DataFrame with columns: gross, cost, net, turnover, equity.
    """
    rets = prices.pct_change().fillna(0.0)
    w = weights.reindex(prices.index).fillna(0.0)

    # Weights set at close of t earn the next day's return -> shift(1).
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)

    # Turnover = how much we moved the book today; cost paid same day.
    per_asset = (w - w.shift(1)).abs().fillna(0.0)
    turnover = per_asset.sum(axis=1)
    if isinstance(cost_bps, (dict, pd.Series)):
        bps = pd.Series(cost_bps, dtype=float).reindex(w.columns)
        if bps.isna().any():
            raise ValueError(f"cost_bps dict is missing traded symbols: "
                             f"{sorted(bps[bps.isna()].index)[:8]}")
        cost = (per_asset * (bps / 1e4)).sum(axis=1)
    else:
        cost = turnover * (cost_bps / 1e4)

    net = gross - cost
    equity = (1 + net).cumprod()

    return pd.DataFrame(
        {"gross": gross, "cost": cost, "net": net, "turnover": turnover, "equity": equity}
    )
