"""PIT (point-in-time) survivorship-clean rebuild of the three crypto sleeves.

The validated crypto backtests (D23 crypto-trend, D31/D35 funding carry, D39 x-mom) all
run on universes of perps listed on Binance TODAY -> survivorship-biased. This script
rebuilds all three on a PIT universe that includes DEAD coins (LUNA, SRM, FTT, ...) from
the data.binance.vision archive (see scripts/fetch_binance_vision.py) and compares.

PIT universe rule (pre-registered in the task, not tuned):
  At each month-end t: eligible = perps with >= 90 days of kline history as of t AND
  still trading at t (nonzero volume within the last 7 days). Rank eligible by trailing
  30-day median dollar volume (close*volume) computed with data <= t; take the top 40
  (top-20 variant too). The universe selected at t applies from t+1 until the next
  month-end. NO information after t touches the universe at t.

No look-ahead, how it is enforced (three layers):
  1. Universe at t: history count, alive flag and the 30d median dollar volume are all
     rolling statistics ending AT t; membership applies from t+1 onward.
  2. Signals at t use data <= t (rolling means/stds, shifted momentum, funding to t);
     the backtester earns weights(t) the return of t+1 via .shift(1) (quantlab.backtest /
     funding_carry_pnl are used UNCHANGED).
  3. Vol targeting uses realized vol .shift(1) (quantlab.evaluate.vol_target, unchanged).

Strategy logic is the ORIGINAL logic: quantlab.backtest.buffer_weights / run_backtest,
quantlab.strategies.funding_carry.funding_carry_pnl and quantlab.evaluate.vol_target are
imported and used as-is. The weight constructions (trend / funding / x-mom) are re-stated
here ONLY to insert the universe mask before the cross-sectional steps; with a full-True
mask they reproduce quantlab.strategies.* bit-for-bit — verified at startup by
verify_engines_match_originals(), which asserts max|diff| < 1e-12 against the original
functions on the original production CSVs.

Costs — IDENTICAL to the current production backtests so the comparison isolates the
universe effect: trend 10 bps (run_crypto.py), funding carry 10 bps (run_target20.py,
D35 honest blended), x-mom 15 bps (run_target20.py). Flat, no tiers.

Data hygiene (explicit): archive rows with volume == 0 are delisting placeholders (e.g.
LUNAUSDT prints close 0.008 / volume 0 after 2022-05-13) -> close set to NaN, and
close <= 0 -> NaN. pandas 3 pct_change(fill_method=None) semantics mean NaN gaps produce
NO return (a coin resuming after a halt contributes 0 that day, never a fake bridge
return). Dead coins leave the universe at the next month-end and their positions are
force-exited (neutralized sleeves: buffer_weights force-exit; trend: post-buffer zeroing).

Run:  ./.venv/bin/python scripts/run_pit_rebuild.py
Outputs: data/binance_vision/pit_rebuild_results.csv (+ diagnostics printed to stdout).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from quantlab import metrics
from quantlab.backtest import buffer_weights, run_backtest
from quantlab.evaluate import vol_target
from quantlab.strategies.funding_carry import funding_carry_weights, funding_carry_pnl
from quantlab.strategies.crypto_xmom import crypto_xmom_weights
from quantlab.strategies.trend import diversified_trend_weights
from quantlab.data import get_prices

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
BV = os.path.join(DATA, "binance_vision")

FLOOR, SPLIT_LS, SPLIT_TREND = "2021-01-01", "2023-01-01", "2021-01-01"
DATA_END = "2026-07-31"                                       # last day used in the paper
COST_TREND, COST_FUND, COST_XMOM = 10.0, 10.0, 15.0          # = production, flat
MIN_HISTORY_D, ALIVE_WINDOW_D, DVOL_WINDOW_D = 90, 7, 30

# The CURRENT production 40-perp universe (fetch_funding.py SYMS, D35) — the
# survivorship-biased benchmark, re-run on archive data for a same-data comparison.
CURRENT40 = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT", "DOGEUSDT",
             "ADAUSDT", "SOLUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "MATICUSDT", "TRXUSDT",
             "UNIUSDT", "ATOMUSDT", "XLMUSDT", "ETCUSDT", "FILUSDT", "NEARUSDT", "APTUSDT",
             "ARBUSDT", "OPUSDT", "INJUSDT", "AAVEUSDT", "RUNEUSDT", "FTMUSDT", "SANDUSDT",
             "ALGOUSDT", "EOSUSDT", "ICPUSDT", "THETAUSDT", "AXSUSDT", "GALAUSDT", "XTZUSDT",
             "EGLDUSDT", "MKRUSDT", "CHZUSDT", "ZECUSDT", "DASHUSDT"]
TREND6 = ["BTCUSDT", "ETHUSDT", "LTCUSDT", "XRPUSDT", "BCHUSDT", "DOGEUSDT"]   # D23 majors


# ------------------------------------------------------------------ data
def load_panels():
    close = pd.read_csv(os.path.join(BV, "close_wide.csv"), index_col=0, parse_dates=True)
    dvol = pd.read_csv(os.path.join(BV, "dollarvol_wide.csv"), index_col=0, parse_dates=True)
    fund = pd.read_csv(os.path.join(BV, "funding_daily_wide.csv"), index_col=0, parse_dates=True)
    close, dvol, fund = (x.loc[:DATA_END] for x in (close, dvol, fund))   # later downloads hold more days

    # hygiene: zero-volume placeholder rows + nonpositive closes -> NaN
    n_placeholder = int(((dvol.reindex_like(close) == 0) & close.notna()).sum().sum())
    close = close.where(dvol.reindex_like(close) > 0)
    close = close.where(close > 0)
    dvol = dvol.where(dvol > 0)
    fund = fund.reindex(index=close.index, columns=close.columns)
    print(f"panels: close {close.shape}; nulled {n_placeholder} zero-volume placeholder cells; "
          f"{close.notna().any().sum()} symbols with any valid close; "
          f"{fund.notna().any().sum()} with funding")
    return close, dvol, fund


# ------------------------------------------------------------------ PIT universe
def pit_mask(close: pd.DataFrame, dvol: pd.DataFrame, top_n: int, min_members: int = 10):
    """Boolean [date x symbol] membership mask. Universe chosen at month-end t from data
    <= t, in force from t+1 through the next month-end (no look-ahead)."""
    valid = close.notna()
    hist = valid.cumsum()                                            # history days as of t
    alive = dvol.notna().rolling(ALIVE_WINDOW_D, min_periods=1).max().astype(bool)
    med = dvol.rolling(DVOL_WINDOW_D, min_periods=20).median()

    month_ends = close.index.to_series().groupby(close.index.to_period("M")).max().tolist()
    mask = pd.DataFrame(False, index=close.index, columns=close.columns)
    members, log = {}, []
    for i, t in enumerate(month_ends):
        elig = (hist.loc[t] >= MIN_HISTORY_D) & alive.loc[t] & med.loc[t].notna()
        top = med.loc[t][elig].nlargest(top_n).index
        if len(top) < min_members:
            continue
        start = close.index[close.index.get_loc(t) + 1] if t != close.index[-1] else None
        if start is None:
            break
        end = month_ends[i + 1] if i + 1 < len(month_ends) else close.index[-1]
        mask.loc[start:end, top] = True
        members[t] = set(top)
        log.append((t, len(top)))
    print(f"  PIT top-{top_n}: universes from {log[0][0].date()} to {log[-1][0].date()}, "
          f"{len(log)} month-ends, {mask.any().sum()} distinct symbols ever included")
    return mask, members


# ------------------------------------------------------------------ masked engines
# Same math as quantlab.strategies.*, with the universe mask inserted before every
# cross-sectional statistic. Full-True mask == original functions (verified below).
def trend_net_pit(close: pd.DataFrame, mask: pd.DataFrame, cost_bps: float = COST_TREND,
                  width: float = 0.05):
    """D23 crypto-trend on a masked universe. Weekday calendar, as validated (D46).

    `width`: the original 0.05 no-trade buffer was designed for the 6-coin sleeve where
    per-coin weights are ~0.15-0.3. On a 40-coin universe per-coin weights are ~0.01-0.05,
    i.e. INSIDE the band, so the original width never trades at all (turnover ~0) — a
    mechanical degeneracy, not a survivorship result. Wide-universe trend variants pass
    width scaled by 6/N to keep the band-to-weight geometry of the validated sleeve."""
    px = close[close.index.dayofweek < 5]
    m = mask.reindex(px.index).fillna(False)
    pxf = px.ffill(limit=7)                       # bridge short holes; let dead coins go NaN
    rets = pxf.pct_change()
    forecast = sum(np.sign(pxf.pct_change(L)) for L in (63, 126, 252)) / 3.0
    vol = rets.rolling(33).std() * np.sqrt(252)
    inv = (0.15 / vol).clip(upper=2.0)
    raw = (forecast * inv).where(m)
    n = raw.notna().sum(axis=1).replace(0, np.nan)
    tgt = raw.div(n, axis=0).fillna(0.0)
    w = buffer_weights(tgt, width=width).where(m, 0.0)  # plain buffer + forced exit on universe drop
    bt = run_backtest(pxf, w, cost_bps=cost_bps)
    return bt["net"], bt["turnover"]


def funding_net_pit(close, fund, mask, cost_bps: float = COST_FUND,
                    smooth: int = 7, vol_lb: int = 30, tva: float = 0.50, max_lev: float = 3.0,
                    plain_buffer: bool = False):
    """D31/D35 funding carry on a masked universe (production D48 buffer), 7-day calendar.
    `plain_buffer=True` uses the original D31/D35 validation buffer (no neutralize/to_edge)
    — the config behind the DESIGN-quoted OOS 1.16 @10bps."""
    fs = (fund.rolling(smooth).mean() if smooth > 1 else fund).where(mask)
    z = fs.sub(fs.mean(axis=1), axis=0).div(fs.std(axis=1).replace(0.0, np.nan), axis=0)
    vol = close.pct_change().rolling(vol_lb).std() * np.sqrt(365)
    inv = (tva / vol).clip(upper=max_lev)
    raw = ((-z) * inv).where(mask)
    raw = raw.sub(raw.mean(axis=1), axis=0)
    n = raw.abs().sum(axis=1).replace(0.0, np.nan)
    tgt = raw.div(n, axis=0).fillna(0.0)
    w = (buffer_weights(tgt, width=0.05) if plain_buffer else
         buffer_weights(tgt, width=0.05, neutralize=True, to_edge=True))    # D48 production
    bt = funding_carry_pnl(w, close, fund, cost_bps=cost_bps)
    return bt["net"], bt["turnover"]


def xmom_net_pit(close, mask, cost_bps: float = COST_XMOM,
                 lookback: int = 30, skip: int = 2, vol_lb: int = 30,
                 tva: float = 0.15, max_lev: float = 2.0, plain_buffer: bool = False):
    """D39 x-sectional momentum on a masked universe (production D48 buffer), 7-day calendar.
    `plain_buffer=True` uses the original D39 validation buffer — the config behind the
    DESIGN-quoted OOS ~1.0 @15bps."""
    rets = close.pct_change()
    raw = (close.shift(skip) / close.shift(lookback) - 1.0).where(mask)
    z = raw.sub(raw.mean(axis=1), axis=0).div(raw.std(axis=1).replace(0.0, np.nan), axis=0)
    vol = rets.rolling(vol_lb).std() * np.sqrt(365)
    inv = (tva / vol).clip(upper=max_lev)
    pos = (z * inv).where(mask)
    pos = pos.sub(pos.mean(axis=1), axis=0)
    n = pos.abs().sum(axis=1).replace(0.0, np.nan)
    tgt = pos.div(n, axis=0).fillna(0.0)
    w = (buffer_weights(tgt, width=0.05) if plain_buffer else
         buffer_weights(tgt, width=0.05, neutralize=True, to_edge=True))    # D48 production
    bt = run_backtest(close, w, cost_bps=cost_bps)
    return bt["net"], bt["turnover"]


# ------------------------------------------------------------------ engine verification
def verify_engines_match_originals():
    """Full-True mask must reproduce the ORIGINAL quantlab functions bit-for-bit on the
    original production CSVs. This is the guarantee that any PIT-vs-current difference
    comes from the UNIVERSE, not from re-implementation drift."""
    print("verifying masked engines == quantlab originals (full-True mask) ...")
    f = pd.read_csv(os.path.join(DATA, "funding.csv"), index_col=0, parse_dates=True)
    p = pd.read_csv(os.path.join(DATA, "perp_close.csv"), index_col=0, parse_dates=True)
    full = pd.DataFrame(True, index=p.index, columns=p.columns)

    w0 = buffer_weights(funding_carry_weights(f, p, smooth=7), width=0.05,
                        neutralize=True, to_edge=True)
    n0 = funding_carry_pnl(w0, p, f, cost_bps=COST_FUND)["net"]
    n1 = funding_net_pit(p, f, full, cost_bps=COST_FUND)[0]
    d = (n0 - n1).abs().max()
    assert d < 1e-12, f"funding engine drift: {d}"
    print(f"  funding engine  max|diff| = {d:.2e}  PASS")

    w0 = buffer_weights(crypto_xmom_weights(p, lookback=30), width=0.05,
                        neutralize=True, to_edge=True)
    n0 = run_backtest(p, w0, cost_bps=COST_XMOM)["net"]
    n1 = xmom_net_pit(p, full, cost_bps=COST_XMOM)[0]
    d = (n0 - n1).abs().max()
    assert d < 1e-12, f"xmom engine drift: {d}"
    print(f"  x-mom engine    max|diff| = {d:.2e}  PASS")

    cal = get_prices(["SPY"], start="2014-01-01").index
    coins = ["BTC-USD", "ETH-USD", "LTC-USD", "XRP-USD", "BCH-USD", "DOGE-USD"]
    px = get_prices(coins, start="2014-01-01").reindex(cal).ffill().dropna(how="all")
    px = px.loc[px.notna().sum(axis=1) >= 2]
    w0 = buffer_weights(diversified_trend_weights(px), width=0.05)
    n0 = run_backtest(px, w0, cost_bps=COST_TREND)["net"]
    fullc = pd.DataFrame(True, index=px.index, columns=px.columns)
    n1 = trend_net_pit(px, fullc, cost_bps=COST_TREND)[0]
    d = (n0 - n1).abs().max()
    assert d < 1e-12, f"trend engine drift: {d}"
    print(f"  trend engine    max|diff| = {d:.2e}  PASS")


# ------------------------------------------------------------------ metrics helpers
def _sh(r, ann):
    return r.mean() / r.std() * np.sqrt(ann) if len(r) and r.std() > 0 else np.nan


def _cagr(r, ann):
    return (1 + r).prod() ** (ann / len(r)) - 1 if len(r) else np.nan


def seg_rows(rows, variant, sleeve, net, turnover, ann, floor, split, tail_note="", tov_ann=None):
    """FULL(>=floor) / IS(floor..<split) / OOS(>=split) rows, per-sleeve original conventions.

    `ann` = Sharpe/CAGR annualization (252 weekday-convention, 365 for funding's own script).
    `tov_ann` = turnover annualization = the series' actual calendar (365 for the 7-day
    L/S sleeves, 252 for weekday trend) so turnover matches the originally-quoted x/yr.
    """
    tov_ann = tov_ann or ann
    net = net.loc[floor:]
    tov = turnover.loc[floor:] if turnover is not None else None
    for win, seg in [("FULL", net),
                     ("IS", net.loc[: pd.Timestamp(split) - pd.Timedelta(days=1)]),
                     ("OOS", net.loc[split:])]:
        if len(seg) < 30:
            rows.append(dict(variant=variant, sleeve=sleeve, window=win, n_days=len(seg),
                             sharpe=np.nan, cagr=np.nan, maxdd=np.nan, turnover_x_yr=np.nan,
                             note=tail_note + " (window too short)"))
            continue
        t = tov.reindex(seg.index).mean() * tov_ann if tov is not None else np.nan
        rows.append(dict(variant=variant, sleeve=sleeve, window=win, n_days=len(seg),
                         sharpe=round(_sh(seg, ann), 3), cagr=round(_cagr(seg, ann), 4),
                         maxdd=round(metrics.max_drawdown(seg), 4),
                         turnover_x_yr=round(t, 1) if t == t else np.nan, note=tail_note))


def to_weekday(daily, cal):
    """Fold 7-day-calendar P&L onto the weekday calendar (weekend P&L -> Monday) — the
    exact helper from run_target20.py / _xmom40_validate.py."""
    pos = cal.searchsorted(daily.index, side="left")
    ok = pos < len(cal)
    tgt = pd.Series(pd.NaT, index=daily.index)
    tgt[ok] = cal[pos[ok]]
    return daily.groupby(tgt).sum()


def book_net(trend_raw, fund_raw, xmom_raw, cal):
    """Equal-risk crypto book: each RAW sleeve net vol-targeted ONCE to 10% on the weekday
    calendar, then 1/3 each — the run_target20.py / deploy.py construction (crypto_stream /
    funding_stream / crypto_xmom_stream). Pass FULL-history raw nets; slice the result."""
    tr = vol_target(trend_raw, 0.10)                      # trend is already weekday
    fu = vol_target(to_weekday(fund_raw, cal), 0.10)
    xm = vol_target(to_weekday(xmom_raw, cal), 0.10)
    df = pd.concat({"tr": tr, "fu": fu, "xm": xm}, axis=1).dropna()
    return (df["tr"] + df["fu"] + df["xm"]) / 3.0


# ------------------------------------------------------------------ diagnostics
def universe_diagnostics(members40, close):
    all_syms = sorted(set().union(*members40.values()))
    last = close.notna()[::-1].idxmax()                       # last valid close per symbol
    stale_cut = close.index.max() - pd.Timedelta(days=30)
    dead = [s for s in all_syms if last[s] < stale_cut]
    print(f"\n  PIT top-40 diagnostics: {len(all_syms)} symbols ever members; "
          f"{len(dead)} of them are DEAD/DELISTED today (would be invisible to the current universe):")
    print("   ", ", ".join(dead[:40]) + (" ..." if len(dead) > 40 else ""))
    # the LUNA smoke test: the whole point of the exercise
    luna_months = [t.date() for t, mm in members40.items() if "LUNAUSDT" in mm]
    print(f"  LUNAUSDT membership month-ends: {luna_months[:3]} .. {luna_months[-3:] if len(luna_months)>3 else ''} "
          f"({len(luna_months)} months — in the book INTO the May-2022 collapse: "
          f"{'YES' if any(str(d).startswith('2022-04') for d in luna_months) else 'no'})")
    return all_syms, dead


# ------------------------------------------------------------------ main
def main():
    verify_engines_match_originals()
    close, dvol, fund = load_panels()

    print("\nbuilding PIT universes ...")
    mask40, members40 = pit_mask(close, dvol, 40)
    mask20, _ = pit_mask(close, dvol, 20)
    all_syms, dead = universe_diagnostics(members40, close)

    # trim to symbols that ever matter (universe members + current-40 + trend majors)
    keep = sorted((set(all_syms) | set(CURRENT40) | set(TREND6)) & set(close.columns))
    close, dvol, fund = close[keep], dvol[keep], fund[keep]
    mask40, mask20 = mask40[keep], mask20[keep]

    static40 = pd.DataFrame(False, index=close.index, columns=close.columns)
    static40.loc[:, [s for s in CURRENT40 if s in close.columns]] = True
    static6 = pd.DataFrame(False, index=close.index, columns=close.columns)
    static6.loc[:, [s for s in TREND6 if s in close.columns]] = True
    # PIT top-6 (breadth-matched trend comparison: 6 coins then, 6 coins now)
    mask6, _ = pit_mask(close, dvol, 6, min_members=4)

    rows = []

    # ---------------- current-universe reference on ORIGINAL production data ----------------
    print("\nrunning CUR-ORIG (original production CSVs, original code paths) ...")
    f0 = pd.read_csv(os.path.join(DATA, "funding.csv"), index_col=0, parse_dates=True)
    p0 = pd.read_csv(os.path.join(DATA, "perp_close.csv"), index_col=0, parse_dates=True)
    full0 = pd.DataFrame(True, index=p0.index, columns=p0.columns)
    fund_orig, fund_orig_tov = funding_net_pit(p0, f0, full0)
    xmom_orig, xmom_orig_tov = xmom_net_pit(p0, full0)
    cal0 = get_prices(["SPY"], start="2014-01-01").index
    coins = ["BTC-USD", "ETH-USD", "LTC-USD", "XRP-USD", "BCH-USD", "DOGE-USD"]
    px0 = get_prices(coins, start="2014-01-01").reindex(cal0).ffill().dropna(how="all")
    px0 = px0.loc[px0.notna().sum(axis=1) >= 2]
    tr_orig, tr_orig_tov = trend_net_pit(px0, pd.DataFrame(True, index=px0.index, columns=px0.columns))

    seg_rows(rows, "CUR-ORIG", "trend", vol_target(tr_orig, 0.10).loc["2015-06-01":], tr_orig_tov,
             252, "2015-06-01", SPLIT_TREND, "6 yf coins, vol-tgt 10%, D23 conventions")
    seg_rows(rows, "CUR-ORIG", "funding", fund_orig, fund_orig_tov, 365, FLOOR, SPLIT_LS,
             "40-coin API CSVs, raw net, D31/D35 conventions")
    seg_rows(rows, "CUR-ORIG", "xmom", vol_target(xmom_orig, 0.10).loc[FLOOR:], xmom_orig_tov,
             252, FLOOR, SPLIT_LS, "40-coin API CSVs, vol-tgt 10%, D39 conventions", tov_ann=365)
    bk = book_net(tr_orig, fund_orig, xmom_orig, tr_orig.index)
    seg_rows(rows, "CUR-ORIG", "book", bk, None, 252, FLOOR, SPLIT_LS, "equal-risk 1/3 each @10% vol")

    # ---------------- the three archive-data variants ----------------
    wk_cal = close[close.index.dayofweek < 5].index
    for vname, m_ls, m_tr in [("CUR40-BV", static40, static6),
                              ("PIT40", mask40, mask40),
                              ("PIT20", mask20, mask20)]:
        print(f"running {vname} ...")
        tr, tr_tov = trend_net_pit(close, m_tr)
        fu, fu_tov = funding_net_pit(close, fund, m_ls)
        xm, xm_tov = xmom_net_pit(close, m_ls)
        trend_note = ("static 6 majors on archive data" if vname == "CUR40-BV"
                      else f"trend on the {vname} universe")
        # NB: archive data starts 2020-01, so the project's trend split (2021) leaves no
        # IS era after the 252d warmup -> use the 2023 LS split for trend sub-windows here;
        # CUR-ORIG trend above keeps the original D23 split for reference.
        seg_rows(rows, vname, "trend", vol_target(tr, 0.10).loc[FLOOR:], tr_tov, 252,
                 FLOOR, SPLIT_LS, trend_note + ", vol-tgt 10%, 2023 subsplit")
        seg_rows(rows, vname, "funding", fu.loc[FLOOR:], fu_tov, 365, FLOOR, SPLIT_LS, "raw net")
        seg_rows(rows, vname, "xmom", vol_target(xm, 0.10).loc[FLOOR:], xm_tov, 252,
                 FLOOR, SPLIT_LS, "vol-tgt 10%", tov_ann=365)
        bk = book_net(tr, fu, xm, wk_cal)
        seg_rows(rows, vname, "book", bk, None, 252, FLOOR, SPLIT_LS, "equal-risk 1/3 each @10% vol")

    # breadth-matched PIT trend (6 coins then vs 6 coins now)
    print("running PIT6 trend (breadth-matched) ...")
    tr6, tr6_tov = trend_net_pit(close, mask6)
    seg_rows(rows, "PIT6", "trend", vol_target(tr6, 0.10).loc[FLOOR:], tr6_tov, 252,
             FLOOR, SPLIT_LS, "PIT top-6 by dollar volume (breadth-matched to D23), 2023 subsplit")

    # ---- width-scaled trend on the wide PIT universes (the original 0.05 band never
    # trades at 40-coin breadth: per-coin weights ~0.01-0.05 sit INSIDE the band ->
    # turnover ~0, a mechanical degeneracy. Scale width by 6/N to keep band geometry.)
    for vname, m_tr, nn in [("PIT40-bw", mask40, 40), ("PIT20-bw", mask20, 20)]:
        print(f"running {vname} trend (width {0.05 * 6 / nn:.4f}) ...")
        tr, tr_tov = trend_net_pit(close, m_tr, width=0.05 * 6 / nn)
        seg_rows(rows, vname, "trend", vol_target(tr, 0.10).loc[FLOOR:], tr_tov, 252,
                 FLOOR, SPLIT_LS, f"buffer width scaled 0.05*6/{nn} (see trend_net_pit docstring)")

    # ---- plain-buffer (original D31/D35/D39 validation config) 2x2: the DESIGN-quoted
    # current-universe numbers (funding OOS 1.16 @10bps, xmom OOS ~1.0 @15bps) come from
    # this config, so the survivorship comparison is also run like-for-like on it.
    for vname, m_ls, dsrc in [("CUR-ORIG-pb", None, "orig"), ("CUR40-BV-pb", static40, "bv"),
                              ("PIT40-pb", mask40, "bv"), ("PIT20-pb", mask20, "bv")]:
        print(f"running {vname} ...")
        if dsrc == "orig":
            fu, fu_tov = funding_net_pit(p0, f0, full0, plain_buffer=True)
            xm, xm_tov = xmom_net_pit(p0, full0, plain_buffer=True)
        else:
            fu, fu_tov = funding_net_pit(close, fund, m_ls, plain_buffer=True)
            xm, xm_tov = xmom_net_pit(close, m_ls, plain_buffer=True)
        seg_rows(rows, vname, "funding", fu.loc[FLOOR:], fu_tov, 365, FLOOR, SPLIT_LS,
                 "raw net, PLAIN buffer (D35 validation config)")
        seg_rows(rows, vname, "xmom", vol_target(xm, 0.10).loc[FLOOR:], xm_tov, 252,
                 FLOOR, SPLIT_LS, "vol-tgt 10%, PLAIN buffer (D39 validation config)", tov_ann=365)

    out = pd.DataFrame(rows)
    dest = os.path.join(BV, "pit_rebuild_results.csv")
    out.to_csv(dest, index=False)
    print(f"\nwrote {dest}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
