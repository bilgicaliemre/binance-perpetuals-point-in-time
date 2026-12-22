"""PRE-REGISTERED conservative PIT variant of funding-carry / x-mom (D51 follow-up, one shot).

Spec was fixed BEFORE any of these numbers were seen (verification-pass pre-registration):
  PIT top-40-by-volume universe exactly as built in scripts/run_pit_rebuild.py, PLUS
    (i)   coin must be >= 365 calendar days old (listed) at universe formation;
    (ii)  per-coin |weight| capped at 30% of the sleeve's gross AFTER all other
          construction, renormalized (mirrors the live bot's MAX_POS_FRAC = 0.30);
    (iii) LONG-side exclusion of any coin whose trailing-7d mean daily funding < -1%
          (the doomed-coin signature; shorts unaffected).
  Grid: {funding, xmom} x {plain 0.05 buffer, D48 neutralize+to-edge} x {A=(i)+(ii)+(iii),
  B=(i)+(ii) only}, flat 10/15 bps, FULL >= 2021 / IS 2021-22 / OOS >= 2023.
  No other variants, no threshold iteration.

Deviation forced by the verification pass (Job 1 finding, reported both ways): the ORIGINAL
plain buffer has no force-exit (pre-D43 semantics). On a ROTATING universe that lets
ex-members linger at stale sub-band weights forever (funding pb: -0.37 cum OOS of unintended
out-of-universe P&L; xmom pb: +0.69 flattering). The static current-40 universe can never
hit this, so the like-for-like breaks down. This script's "plain" buffer therefore adds the
D43 force-exit (trade exact-zero targets flat) — what any live plain-buffer bot post-D43
would do — and the UNCAPPED reference rows are reported under BOTH plain semantics.

Implementation notes (locked, not tuned):
  * age(i): calendar days since first valid archive close >= 365 at month-end t (archive
    starts 2020-01, so pre-2020 listings are undercounted -> filter is conservative).
  * cap(ii): applied to the FINAL held weights (post-buffer), per day: iterate
    {clip |share| <= 0.30 of gross, renormalize gross back} to fixed point (<= 20 iters);
    deterministic waterfall, cap_eff = max(0.30, 1/n_active) when < 4 active coins.
    Net exposure is NOT re-neutralized after the cap (documented, not hidden).
  * excl(iii): trailing rolling(7).mean() of daily funding < -0.01 at t (same info set as
    the carry signal). Enforced at target level (long targets -> 0) AND on the held book
    post-buffer (a stale held long of an excluded coin is clamped to 0), then gross
    renormalized. Shorts untouched. x-mom gets the same exclusion (same mechanism test).

Run:  ./.venv/bin/python scripts/run_pit_capped.py
Out:  data/binance_vision/pit_capped_results.csv  (+ grid printed to stdout)
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_spec = importlib.util.spec_from_file_location(
    "run_pit_rebuild", os.path.join(ROOT, "scripts", "run_pit_rebuild.py"))
pitmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pitmod)

from quantlab.backtest import buffer_weights, run_backtest          # noqa: E402
from quantlab.strategies.funding_carry import funding_carry_pnl     # noqa: E402
from quantlab.evaluate import vol_target                            # noqa: E402
from quantlab import metrics                                        # noqa: E402

BV = os.path.join(ROOT, "data", "binance_vision")
FLOOR, SPLIT = "2021-01-01", "2023-01-01"
COST_FUND, COST_XMOM = 10.0, 15.0
MIN_AGE_D = 365
CAP = 0.30
EXTREME_FUNDING = -0.01          # trailing-7d mean daily funding below -1% -> no longs


# ------------------------------------------------------------------ universe (i)
def pit_mask_age(close, dvol, top_n=40, min_members=10):
    """run_pit_rebuild.pit_mask + the >=365d listing-age condition at formation."""
    valid = close.notna()
    hist = valid.cumsum()
    first = close.apply(lambda s: s.first_valid_index())
    alive = dvol.notna().rolling(pitmod.ALIVE_WINDOW_D, min_periods=1).max().astype(bool)
    med = dvol.rolling(pitmod.DVOL_WINDOW_D, min_periods=20).median()

    month_ends = close.index.to_series().groupby(close.index.to_period("M")).max().tolist()
    mask = pd.DataFrame(False, index=close.index, columns=close.columns)
    members, log = {}, []
    for i, t in enumerate(month_ends):
        age_ok = pd.Series({s: (pd.notna(first[s]) and (t - first[s]).days >= MIN_AGE_D)
                            for s in close.columns})
        elig = (hist.loc[t] >= pitmod.MIN_HISTORY_D) & alive.loc[t] & med.loc[t].notna() & age_ok
        top = med.loc[t][elig].nlargest(top_n).index
        if len(top) < min_members:
            continue
        if t == close.index[-1]:
            break
        start = close.index[close.index.get_loc(t) + 1]
        end = month_ends[i + 1] if i + 1 < len(month_ends) else close.index[-1]
        mask.loc[start:end, top] = True
        members[t] = set(top)
        log.append((t, len(top)))
    print(f"  PIT top-{top_n} AGE>=365: universes {log[0][0].date()} .. {log[-1][0].date()}, "
          f"{len(log)} month-ends, {mask.any().sum()} distinct symbols ever included")
    return mask, members


# ------------------------------------------------------------------ buffers
def buffer_plain_fe(target: pd.DataFrame, width: float = 0.05) -> pd.DataFrame:
    """Plain Carver buffer + D43 force-exit (any exact-zero target trades flat).
    Identical to quantlab.buffer_weights(neutralize=False) except for the force-exit,
    which the rotating universe requires (see module docstring)."""
    prev = pd.Series(0.0, index=target.columns)
    rows = []
    for _, row in target.iterrows():
        move = (row - prev).abs() > width
        new = prev.where(~move, row)
        new = new.where(~((row == 0.0) & (prev != 0.0)), 0.0)
        prev = new
        rows.append(prev.copy())
    return pd.DataFrame(rows, index=target.index)


def buffer_plain_orig(target: pd.DataFrame, width: float = 0.05) -> pd.DataFrame:
    """The unmodified pre-D43 plain buffer (reference rows only)."""
    return buffer_weights(target, width=width)


# ------------------------------------------------------------------ enforcement (ii)+(iii)
def enforce(w: pd.DataFrame, excl_long: pd.DataFrame | None, cap: float = CAP) -> pd.DataFrame:
    """Post-buffer held-book enforcement: (iii) clamp longs of excluded coins to 0 (if
    excl_long given), then (ii) cap each |weight| at `cap` of gross via a deterministic
    clip/renormalize fixed point that preserves the day's pre-enforcement gross."""
    out = w.copy()
    if excl_long is not None:
        out = out.where(~(excl_long.reindex_like(out).fillna(False) & (out > 0)), 0.0)
    g_pre = out.abs().sum(axis=1)
    a = out.to_numpy(copy=True)
    g = g_pre.to_numpy()
    for _ in range(20):
        with np.errstate(invalid="ignore", divide="ignore"):
            gr = np.abs(a).sum(axis=1)
            scale = np.where(gr > 0, g / gr, 0.0)
            a = a * scale[:, None]                                   # restore gross
            n_active = (a != 0).sum(axis=1)
            cap_eff = np.where(n_active >= 1, np.maximum(cap, 1.0 / np.maximum(n_active, 1)), cap)
            lim = cap_eff * g
            clipped = np.clip(a, -lim[:, None], lim[:, None])
        if np.nanmax(np.abs(clipped - a)) < 1e-12:
            a = clipped
            break
        a = clipped
    return pd.DataFrame(a, index=out.index, columns=out.columns)


# ------------------------------------------------------------------ sleeves
def funding_variant(close, fund, mask, plain: bool, use_excl: bool, plain_orig=False):
    fs = (fund.rolling(7).mean()).where(mask)
    z = fs.sub(fs.mean(axis=1), axis=0).div(fs.std(axis=1).replace(0.0, np.nan), axis=0)
    vol = close.pct_change().rolling(30).std() * np.sqrt(365)
    inv = (0.50 / vol).clip(upper=3.0)
    raw = ((-z) * inv).where(mask)
    raw = raw.sub(raw.mean(axis=1), axis=0)
    excl = (fund.rolling(7).mean() < EXTREME_FUNDING) if use_excl else None
    if excl is not None:
        raw = raw.where(~(excl & (raw > 0)), 0.0)                    # (iii) target level
    n = raw.abs().sum(axis=1).replace(0.0, np.nan)
    tgt = raw.div(n, axis=0).fillna(0.0)
    if plain:
        w = buffer_plain_orig(tgt) if plain_orig else buffer_plain_fe(tgt)
    else:
        w = buffer_weights(tgt, width=0.05, neutralize=True, to_edge=True)
    w = enforce(w, excl)                                             # (ii)+(iii) held book
    bt = funding_carry_pnl(w, close, fund, cost_bps=COST_FUND)
    return bt["net"], bt["turnover"]


def xmom_variant(close, fund, mask, plain: bool, use_excl: bool, plain_orig=False):
    rets = close.pct_change()
    raw = (close.shift(2) / close.shift(30) - 1.0).where(mask)
    z = raw.sub(raw.mean(axis=1), axis=0).div(raw.std(axis=1).replace(0.0, np.nan), axis=0)
    vol = rets.rolling(30).std() * np.sqrt(365)
    inv = (0.15 / vol).clip(upper=2.0)
    pos = (z * inv).where(mask)
    pos = pos.sub(pos.mean(axis=1), axis=0)
    excl = (fund.rolling(7).mean() < EXTREME_FUNDING) if use_excl else None
    if excl is not None:
        pos = pos.where(~(excl & (pos > 0)), 0.0)                    # (iii) target level
    n = pos.abs().sum(axis=1).replace(0.0, np.nan)
    tgt = pos.div(n, axis=0).fillna(0.0)
    if plain:
        w = buffer_plain_orig(tgt) if plain_orig else buffer_plain_fe(tgt)
    else:
        w = buffer_weights(tgt, width=0.05, neutralize=True, to_edge=True)
    w = enforce(w, excl)
    bt = run_backtest(close, w, cost_bps=COST_XMOM)
    return bt["net"], bt["turnover"]


# uncapped references (no age filter, no cap, no exclusion) — the D51 baselines
def funding_ref(close, fund, mask, plain, plain_orig=False):
    if plain and not plain_orig:
        fs = (fund.rolling(7).mean()).where(mask)
        z = fs.sub(fs.mean(axis=1), axis=0).div(fs.std(axis=1).replace(0.0, np.nan), axis=0)
        vol = close.pct_change().rolling(30).std() * np.sqrt(365)
        inv = (0.50 / vol).clip(upper=3.0)
        raw = ((-z) * inv).where(mask)
        raw = raw.sub(raw.mean(axis=1), axis=0)
        tgt = raw.div(raw.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        bt = funding_carry_pnl(buffer_plain_fe(tgt), close, fund, cost_bps=COST_FUND)
        return bt["net"], bt["turnover"]
    return pitmod.funding_net_pit(close, fund, mask, plain_buffer=plain)


def xmom_ref(close, fund, mask, plain, plain_orig=False):
    if plain and not plain_orig:
        rets = close.pct_change()
        raw = (close.shift(2) / close.shift(30) - 1.0).where(mask)
        z = raw.sub(raw.mean(axis=1), axis=0).div(raw.std(axis=1).replace(0.0, np.nan), axis=0)
        inv = (0.15 / (rets.rolling(30).std() * np.sqrt(365))).clip(upper=2.0)
        pos = (z * inv).where(mask)
        pos = pos.sub(pos.mean(axis=1), axis=0)
        tgt = pos.div(pos.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        bt = run_backtest(close, buffer_plain_fe(tgt), cost_bps=COST_XMOM)
        return bt["net"], bt["turnover"]
    return pitmod.xmom_net_pit(close, mask, plain_buffer=plain)


# ------------------------------------------------------------------ reporting
def rows_for(rows, variant, sleeve, net, tov, vol_targeted: bool):
    ann = 252 if vol_targeted else 365
    series = vol_target(net, 0.10).loc[FLOOR:] if vol_targeted else net.loc[FLOOR:]
    raw = net.loc[FLOOR:]
    for win, seg, rseg in [("FULL", series, raw),
                           ("IS", series.loc[:pd.Timestamp(SPLIT) - pd.Timedelta(days=1)],
                            raw.loc[:pd.Timestamp(SPLIT) - pd.Timedelta(days=1)]),
                           ("OOS", series.loc[SPLIT:], raw.loc[SPLIT:])]:
        seg, rseg = seg.dropna(), rseg.dropna()
        sh = seg.mean() / seg.std() * np.sqrt(ann) if len(seg) > 30 and seg.std() > 0 else np.nan
        shr = rseg.mean() / rseg.std() * np.sqrt(365) if len(rseg) > 30 and rseg.std() > 0 else np.nan
        cagr = (1 + seg).prod() ** (ann / len(seg)) - 1 if len(seg) > 30 else np.nan
        t = tov.reindex(seg.index).mean() * 365 if tov is not None else np.nan
        rows.append(dict(variant=variant, sleeve=sleeve, window=win, n_days=len(seg),
                         sharpe=round(sh, 3), sharpe_rawnet=round(shr, 3),
                         cagr=round(cagr, 4) if cagr == cagr else np.nan,
                         maxdd=round(metrics.max_drawdown(seg), 4) if len(seg) > 30 else np.nan,
                         turnover_x_yr=round(t, 1) if t == t else np.nan))


def main():
    close, dvol, fund = pitmod.load_panels()
    print("\nPIT universes ...")
    mask40, members40 = pitmod.pit_mask(close, dvol, 40)          # as-built (references)
    maskA, membersA = pit_mask_age(close, dvol, 40)               # (i) age >= 365

    keep = sorted((set().union(*members40.values()) | set().union(*membersA.values())
                   | set(pitmod.CURRENT40)) & set(close.columns))
    close, dvol, fund = close[keep], dvol[keep], fund[keep]
    mask40, maskA = mask40[keep], maskA[keep]

    dropped = sorted(set().union(*members40.values()) - set().union(*membersA.values()))
    print(f"  age filter drops {len(dropped)} symbols that the as-built PIT40 admitted "
          f"(young hot listings): {dropped[:12]} ...")

    rows = []
    grid = [
        # variant label                                sleeve    fn               mask   plain excl orig
        ("PIT40-UNCAPPED-plainORIG (D51 row)",         "funding", funding_ref,    mask40, True,  None, True),
        ("PIT40-UNCAPPED-plainFE (Job1-corrected)",    "funding", funding_ref,    mask40, True,  None, False),
        ("PIT40-UNCAPPED-D48 (D51 row)",               "funding", funding_ref,    mask40, False, None, False),
        ("PIT40-UNCAPPED-plainORIG (D51 row)",         "xmom",    xmom_ref,       mask40, True,  None, True),
        ("PIT40-UNCAPPED-plainFE (Job1-corrected)",    "xmom",    xmom_ref,       mask40, True,  None, False),
        ("PIT40-UNCAPPED-D48 (D51 row)",               "xmom",    xmom_ref,       mask40, False, None, False),
        ("CAPPED-A(i+ii+iii)-plain",                   "funding", funding_variant, maskA, True,  True, False),
        ("CAPPED-A(i+ii+iii)-D48",                     "funding", funding_variant, maskA, False, True, False),
        ("CAPPED-B(i+ii)-plain",                       "funding", funding_variant, maskA, True,  False, False),
        ("CAPPED-B(i+ii)-D48",                         "funding", funding_variant, maskA, False, False, False),
        ("CAPPED-A(i+ii+iii)-plain",                   "xmom",    xmom_variant,   maskA, True,  True, False),
        ("CAPPED-A(i+ii+iii)-D48",                     "xmom",    xmom_variant,   maskA, False, True, False),
        ("CAPPED-B(i+ii)-plain",                       "xmom",    xmom_variant,   maskA, True,  False, False),
        ("CAPPED-B(i+ii)-D48",                         "xmom",    xmom_variant,   maskA, False, False, False),
    ]
    for vname, sleeve, fn, mask, plain, excl, orig in grid:
        print(f"running {sleeve:8s} {vname} ...")
        if fn in (funding_ref, xmom_ref):
            net, tov = fn(close, fund, mask, plain, plain_orig=orig)
        else:
            net, tov = fn(close, fund, mask, plain, use_excl=excl, plain_orig=orig)
        rows_for(rows, vname, sleeve, net, tov, vol_targeted=(sleeve == "xmom"))

    out = pd.DataFrame(rows)
    dest = os.path.join(BV, "pit_capped_results.csv")
    out.to_csv(dest, index=False)
    print(f"\nwrote {dest}\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
