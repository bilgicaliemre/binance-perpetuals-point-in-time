"""The honest evaluation harness (Step 2).

The whole point: a backtest is only trustworthy if the strategy is judged on data
it was NOT designed around. So we split history chronologically:

  - IN-SAMPLE  (early years): where you're allowed to look, tinker, and design.
  - OUT-OF-SAMPLE (later years): the "final exam" — you only look ONCE. If the
    strategy falls apart here, it was overfit and you just saved your real money.

We never random-shuffle (that would leak the future into the past). We split by time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics

# ---------------------------------------------------------------------------
# FROZEN LIVE OUT-OF-SAMPLE LOCK (D36, pre-registered 2026-06-29)
# No model design or parameter selection may use data AFTER this date. Everything
# after FREEZE is the COMMON forward holdout for ALL models — old and new — so a
# model built later cannot gain a hindsight advantage over ones already being
# paper-tracked. The forward record is scripts/paper_track.py (inception 2026-06-24).
# When building a NEW edge: fit/grid-search on fit_window(df), then report its
# performance on the > FREEZE window alongside the others.
FREEZE = "2026-06-26"


def fit_window(df):
    """Truncate a price/return frame to the design-allowed window (<= FREEZE)."""
    return df.loc[:FREEZE]


def forward_window(df):
    """The frozen common forward holdout (> FREEZE) — the fair cross-model test bed."""
    return df.loc[df.index > FREEZE]


def vol_target(net: pd.Series, target: float = 0.10, window: int = 60, cap: float = 3.0) -> pd.Series:
    """Scale the strategy up/down daily so its risk stays near `target` annual vol.

    Uses only PAST volatility (shifted) -> no look-ahead. When markets get wild the
    leverage auto-shrinks; when they calm it scales back up.
    """
    realized = net.rolling(window).std() * np.sqrt(252)
    lev = (target / realized).clip(upper=cap).shift(1).fillna(0.0)
    return net * lev


def regime_scale(market: pd.Series, net: pd.Series, window: int = 200, off: float = 0.5) -> pd.Series:
    """Scale a strategy down when the market is below its long moving average.

    Momentum 'crashes' cluster in bear markets and their violent rebounds. Cutting
    exposure when the market trend is down (SPY < its `window`-day average) sidesteps
    the worst of that. Shifted by a day so it uses only past info (no look-ahead).
    """
    ma = market.rolling(window).mean()
    on = pd.Series(np.where(market > ma, 1.0, off), index=market.index)
    return net * on.reindex(net.index).shift(1).fillna(off)


def report(net: pd.Series, name: str, split: str, benchmark: pd.Series | None = None) -> None:
    """Print full / in-sample / out-of-sample metrics, plus benchmark comparison."""
    segments = {
        "FULL period": net,
        f"IN-SAMPLE  (< {split})": net[:split],
        f"OUT-OF-SAMPLE (>= {split})": net[split:],
    }
    print(f"\n################  {name}  ################")
    for label, seg in segments.items():
        if len(seg) < 30:
            continue
        s = metrics.summary(seg, label)
        print(f"\n  {label}")
        print(f"    return {s['ann_return']:7.2%}   vol {s['ann_vol']:6.2%}   "
              f"Sharpe {s['sharpe']:5.2f}   maxDD {s['max_drawdown']:7.2%}")

    if benchmark is not None:
        b = benchmark.reindex(net.index).fillna(0.0)
        corr = net.corr(b)
        print(f"\n  vs benchmark: correlation to market = {corr:+.2f}  "
              f"(near 0 = genuinely market-neutral / diversifying)")
