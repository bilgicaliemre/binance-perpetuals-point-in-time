"""Base-rate test for the extreme-funding signal (referee demand, exemplar 4.3.1).

PRE-REGISTERED SPEC (fixed before results; no tuning):
- Universe: all contracts in the point-in-time archive panels (load_panels()).
- SIGNAL: trailing 7-day mean funding < -1% per day (identical to the D52 guard
  threshold). Consecutive or near-consecutive signal days on one contract merge
  into one EPISODE when gaps are <= 7 calendar days; the episode date is its
  first day.
- FORWARD OUTCOMES per episode, from the episode date t0:
    * fwd60: close return from t0 to t0+60 calendar days (last available print
      if the contract stops trading inside the window).
    * CRASH: fwd60 <= -50%.
    * DEATH: the contract's final print in the whole panel falls within 90
      calendar days after t0 (proxy for delisting shortly after the episode).
- BASE RATE comparison: the unconditional probability of a -50%/60d move,
  measured over every contract-day with a valid 60-day-forward window, sampled
  weekly per contract to limit overlap.
- INVERSE question: of contracts that DIED during the sample (final print more
  than 30 days before the panel end), what share printed an episode within
  their final 60 trading days?

Run:  ./.venv/bin/python scripts/run_base_rate.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from run_pit_rebuild import load_panels

SIG = -0.01          # -1%/day trailing-7d mean funding
FWD = 60             # calendar days forward
CRASH = -0.50
DEATH_WIN = 90


def main():
    close, dvol, fund = load_panels()
    f7 = fund.rolling(7).mean()
    panel_end = close.index.max()
    episodes = []
    for sym in fund.columns:
        sig_days = f7.index[(f7[sym] < SIG).fillna(False)]
        if len(sig_days) == 0:
            continue
        # merge into episodes (gap <= 7 calendar days)
        starts = [sig_days[0]]
        for d_prev, d in zip(sig_days[:-1], sig_days[1:]):
            if (d - d_prev).days > 7:
                starts.append(d)
        px = close[sym].dropna()
        if px.empty:
            continue
        last_print = px.index.max()
        for t0 in starts:
            p0 = px.reindex([t0]).ffill().iloc[0] if t0 in px.index else px[px.index <= t0].iloc[-1] if (px.index <= t0).any() else np.nan
            if not np.isfinite(p0) or p0 <= 0:
                continue
            w = px[(px.index > t0) & (px.index <= t0 + pd.Timedelta(days=FWD))]
            p1 = w.iloc[-1] if len(w) else p0
            fwd = p1 / p0 - 1.0
            died = (last_print <= t0 + pd.Timedelta(days=DEATH_WIN)) and (last_print < panel_end - pd.Timedelta(days=30))
            episodes.append({"sym": sym, "t0": t0, "fwd60": fwd, "crash": fwd <= CRASH, "died": died})
    ep = pd.DataFrame(episodes)

    # unconditional base rate: weekly-sampled contract-days with a full forward window
    rets = []
    for sym in close.columns:
        px = close[sym].dropna()
        if len(px) < 90:
            continue
        px_w = px[::7]
        fwd_px = px.reindex(px_w.index + pd.Timedelta(days=FWD), method="ffill")
        ok = px_w.index + pd.Timedelta(days=FWD) <= px.index.max()
        r = (fwd_px.values[ok] / px_w.values[ok]) - 1.0
        rets.append(pd.Series(r))
    base = pd.concat(rets, ignore_index=True).dropna()

    # inverse: dead contracts and whether they advertised
    dead_syms = []
    for sym in close.columns:
        px = close[sym].dropna()
        if len(px) < 30:
            continue
        if px.index.max() < panel_end - pd.Timedelta(days=30):
            dead_syms.append(sym)
    advertised = 0
    for sym in dead_syms:
        px = close[sym].dropna()
        tail_start = px.index[-min(len(px), 60)]
        tail_sig = f7.loc[(f7.index >= tail_start) & (f7.index <= px.index.max()), sym]
        if (tail_sig < SIG).any():
            advertised += 1

    print(f"episodes: {len(ep)} on {ep['sym'].nunique()} contracts")
    print(f"P(-50%/60d | signal)   = {ep['crash'].mean():.3f}   ({int(ep['crash'].sum())}/{len(ep)})")
    print(f"P(-50%/60d) uncond.    = {(base <= CRASH).mean():.4f}  (n={len(base):,} weekly contract-days)")
    print(f"lift                   = {ep['crash'].mean() / max((base <= CRASH).mean(), 1e-9):.1f}x")
    print(f"P(death<=90d | signal) = {ep['died'].mean():.3f}   ({int(ep['died'].sum())}/{len(ep)})")
    print(f"median fwd60 | signal  = {ep['fwd60'].median():+.3f}   (uncond median {base.median():+.3f})")
    print(f"dead contracts: {len(dead_syms)};  advertised in final 60 trading days: {advertised} ({advertised/max(len(dead_syms),1):.0%})")


if __name__ == "__main__":
    main()
