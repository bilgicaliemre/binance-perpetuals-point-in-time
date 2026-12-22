"""Attribution and control tests for funding carry (Sections 4.2 to 4.5 of the paper).

All of this was run in December 2026, after the main results were known, on the same
evaluation window. The strategy rule is the one of run_pit_rebuild.py; only the set of
contracts it may trade changes. Needs only the archive panels (fetch_binance_vision.py).

Sections of the output
  0  engine check: the fast implementation below equals the original functions
  1  carry on both universes under several no-trade buffers
  2  bootstrap intervals with the corrected original buffer
  3  attribution of the point-in-time loss to groups of contracts and positions
  4  counterfactual universes: survivor list plus delisted contracts, and others
  5  lists fixed in advance: the point-in-time top 40 of one month-end, never updated
  6  the extreme-funding cases, long and short side
  7  base-rate test: interval, matched comparison, episodes inside the universe
  8  effect of tickers that stopped and later resumed trading

Usage: python scripts/run_diagnostics.py      (about one minute)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]

import run_pit_capped as cap  # noqa: E402
import run_pit_rebuild as pit  # noqa: E402
from sharpe_stats import paired_block_bootstrap  # noqa: E402

START, END = "2023-01-01", "2026-07-31"
OOS = slice(START, END)
OUT = []


def say(text=""):
    print(text, flush=True)
    OUT.append(str(text))


def sharpe(r, ann=365):
    return r.mean() / r.std() * np.sqrt(ann)


def target(close, fund, mask):
    """Target weights of the carry rule (Appendix A)."""
    signal = fund.rolling(7).mean().where(mask)
    z = signal.sub(signal.mean(axis=1), axis=0).div(signal.std(axis=1).replace(0, np.nan), axis=0)
    scale = (0.50 / (close.pct_change(fill_method=None).rolling(30).std() * np.sqrt(365))).clip(upper=3)
    raw = (-z * scale).where(mask)
    raw = raw.sub(raw.mean(axis=1), axis=0)
    return raw.div(raw.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def hold(tgt, kind="production", width=0.05):
    """Held weights: 'production', 'original' (keeps leavers) or 'corrected' (closes leavers)."""
    t = tgt.to_numpy()
    held = np.empty_like(t)
    prev = np.zeros(t.shape[1])
    for i, row in enumerate(t):
        if kind == "production":
            new = np.clip(prev, row - width, row + width)
        else:
            new = np.where(np.abs(row - prev) > width, row, prev)
        if kind != "original":
            new = np.where(row == 0.0, 0.0, new)
        held[i] = prev = new
    if kind == "production":
        active = held != 0.0
        n = np.maximum(active.sum(axis=1), 1)
        held = np.where(active, held - (held.sum(axis=1) / n)[:, None], 0.0)
        gross = np.abs(held).sum(axis=1)
        held = held / np.where(gross > 0, gross, 1.0)[:, None]
    return pd.DataFrame(held, tgt.index, tgt.columns)


def pnl(w, close, fund, cost_bps=10.0):
    """Daily net contribution of each contract: price, funding and cost."""
    lag, ret = w.shift(1), close.pct_change(fill_method=None)
    both = ret.notna() & fund.notna()                         # as in funding_carry_pnl
    price = (lag * ret).where(both).fillna(0.0)
    funding = -(lag * fund).where(both).fillna(0.0)
    cost = -(w - w.shift(1)).abs().fillna(0.0) * cost_bps / 1e4
    return price, funding, cost


def main():
    close, dvol, fund = pit.load_panels()
    mask, members = pit.pit_mask(close, dvol, 40)
    ever = set().union(*members.values()) | set(pit.CURRENT40)
    keep = [c for c in close.columns if c in ever]
    all_close, all_fund, all_mask = close, fund, mask
    close, fund, mask = close[keep], fund[keep], mask[keep]
    cols = pd.Index(keep)
    on_list = pd.Series(cols.isin(pit.CURRENT40), cols)
    last = close.notna()[::-1].idxmax()
    stopped = last < close.index.max() - pd.Timedelta(days=30)
    listed = pd.DataFrame(np.tile(on_list.values, (len(close), 1)), close.index, cols)
    dead = pd.DataFrame(np.tile(stopped.values, (len(close), 1)), close.index, cols)

    def run(m, kind="production", width=0.05):
        p, f, c = pnl(hold(target(close, fund, m), kind, width), close, fund)
        return (p + f + c).sum(axis=1)

    say("0. engine check: largest daily difference from the original functions")
    for name, m in (("survivor list", listed), ("point-in-time", mask)):
        a = pit.funding_net_pit(close, fund, m)[0]
        b = pit.funding_net_pit(close, fund, m, plain_buffer=True)[0]
        c = cap.funding_ref(close, fund, m, True)[0]
        say(f"   {name}: production {(a - run(m)).abs().max():.1e}, original "
            f"{(b - run(m, 'original')).abs().max():.1e}, corrected {(c - run(m, 'corrected')).abs().max():.1e}")

    say("\n1. carry Sharpe ratio by buffer (survivor list, point-in-time, difference)")
    series = {}
    for label, kind, width in (("production 0.05", "production", 0.05), ("production 0.02", "production", 0.02),
                               ("production 0.01", "production", 0.01), ("no buffer", "corrected", 0.0),
                               ("original 0.05", "original", 0.05), ("corrected 0.05", "corrected", 0.05)):
        a, b = run(listed, kind, width)[OOS], run(mask, kind, width)[OOS]
        series[label] = (a, b)
        growth = [(1 + x).prod() ** (365 / len(x)) - 1 for x in (a, b)]
        say(f"   {label:16s} {sharpe(a):+.2f} {sharpe(b):+.2f} {sharpe(a) - sharpe(b):.2f}"
            f"   compound annual return {growth[0]:+.1%} {growth[1]:+.1%}")

    early = slice("2021-01-01", "2022-12-31")
    for kind in ("production", "corrected"):
        say(f"   2021 to 2022, {kind}: {sharpe(run(listed, kind)[early]):+.2f} {sharpe(run(mask, kind)[early]):+.2f}")

    say("\n2. bootstrap of the difference (mean block 20 days, 2,000 draws, seeds 0 to 3)")
    for label in ("production 0.05", "corrected 0.05", "no buffer"):
        a, b = series[label]
        for seed in range(4):
            _, lo, hi, p = paired_block_bootstrap(a.values, b.values, seed=seed)
            say(f"   {label:16s} seed {seed}: {lo:.2f} to {hi:.2f}, share at or below zero {p:.4f}")

    say("\n3. attribution of the summed net daily return, evaluation window")
    group = pd.Series(np.where(on_list, "on the list", np.where(stopped, "off list, stopped", "off list, trading")), cols)
    extreme = (fund.rolling(7).mean() < -0.01).shift(1, fill_value=False)
    for kind in ("production", "corrected"):
        w = hold(target(close, fund, mask), kind)
        total = sum(pnl(w, close, fund))[OOS]
        ws = hold(target(close, fund, listed), kind)
        s_total = sum(pnl(ws, close, fund))[OOS].sum().sum()
        lag = w.shift(1).fillna(0.0)[OOS]
        say(f"   {kind}: survivor list {s_total:+.2f}, point-in-time {total.sum().sum():+.2f}")
        say("      by contract: " + ", ".join(f"{k} {v:+.2f}" for k, v in total.sum().groupby(group).sum().items()))
        ex = extreme[OOS]
        say(f"      by position: long with 7-day funding below -1% {total.where((lag > 0) & ex).sum().sum():+.2f}, "
            f"other long {total.where((lag > 0) & ~ex).sum().sum():+.2f}, short {total.where(lag < 0).sum().sum():+.2f}, "
            f"entry cost on flat days {total.where(lag == 0).sum().sum():+.2f}")
        rest = total.where(~((lag > 0) & ex), 0.0).sum(axis=1)
        say(f"      Sharpe ratio without the extreme-funding longs {sharpe(rest):+.2f}")
        by = total.sum().sort_values()
        say("      largest losses: " + ", ".join(f"{k} {v:+.2f}" for k, v in by.head(8).items()))
        say("      largest gains: " + ", ".join(f"{k} {v:+.2f}" for k, v in by.tail(5).items()))

    say("\n4. counterfactual universes (Sharpe ratio, production / corrected buffer)")
    for name, m in (("survivor list", listed), ("point-in-time top 40", mask),
                    ("survivor list + stopped members", listed | (mask & dead)),
                    ("survivor list + off-list members still trading", listed | (mask & ~listed & ~dead)),
                    ("survivor list + all members", listed | mask),
                    ("point-in-time without stopped contracts", mask & ~dead),
                    ("point-in-time, list members only", mask & listed)):
        say(f"   {name:48s} {sharpe(run(m)[OOS]):+.2f} / {sharpe(run(m, 'corrected')[OOS]):+.2f}")

    say("\n5. lists fixed in advance: top 40 of one month-end, held to the end")
    rows = []
    for t in sorted(members):
        if not pd.Timestamp("2021-01-31") <= t <= pd.Timestamp("2022-12-31"):
            continue
        fixed = pd.DataFrame(np.tile(cols.isin(members[t]), (len(close), 1)), close.index, cols)
        rows.append((t.date(), len(members[t] & set(pit.CURRENT40)), sharpe(run(fixed)[OOS]),
                     sharpe(run(fixed, "corrected")[OOS])))
        if t == pd.Timestamp("2022-12-31"):
            frozen, frozen_c = run(fixed)[OOS], run(fixed, "corrected")[OOS]
    fx = pd.DataFrame(rows, columns=["list date", "on survivor list", "production", "corrected"])
    say(fx.round(2).to_string(index=False))
    say(f"   {len(fx)} lists; production: median {fx.production.median():.2f}, range {fx.production.min():.2f} to "
        f"{fx.production.max():.2f}, {(fx.production > 0).sum()} above zero; corrected: median {fx.corrected.median():.2f}, "
        f"range {fx.corrected.min():.2f} to {fx.corrected.max():.2f}, {(fx.corrected > 0).sum()} above zero")
    a, b = series["production 0.05"]
    ac, bc = series["corrected 0.05"]
    for name, x, y in (("survivor list minus list of 31 December 2022", a, frozen),
                       ("list of 31 December 2022 minus point-in-time", frozen, b),
                       ("corrected buffer: survivor list minus that list", ac, frozen_c),
                       ("corrected buffer: that list minus point-in-time", frozen_c, bc)):
        for seed in range(4):
            _, lo, hi, p = paired_block_bootstrap(x.values, y.values, seed=seed)
            say(f"   {name}: {sharpe(x) - sharpe(y):.2f}, seed {seed}: {lo:.2f} to {hi:.2f}, share <= 0 {p:.3f}")

    say("\n6. extreme-funding cases, production buffer, calendar year (summed contributions)")
    w = hold(target(close, fund, mask))
    price, funding, cost = pnl(w, close, fund)
    lag = w.shift(1).fillna(0.0)
    for sym, year in (("LUNAUSDT", "2022"), ("TRBUSDT", "2023"), ("REEFUSDT", "2024"), ("MYXUSDT", "2025"),
                      ("LABUSDT", "2026"), ("1000PEPEUSDT", OOS), ("1000FLOKIUSDT", OOS)):
        y = slice(year, year) if isinstance(year, str) else year
        lo_, sh_ = lag[sym][y] > 0, lag[sym][y] < 0
        say(f"   {sym:14s} long: price {price[sym][y][lo_].sum():+.3f} funding {funding[sym][y][lo_].sum():+.3f} "
            f"({lo_.sum()} days); short: price {price[sym][y][sh_].sum():+.3f} funding {funding[sym][y][sh_].sum():+.3f} "
            f"({sh_.sum()} days)")
    f7 = fund.rolling(7).mean()
    for sym, lo_day, hi_day in (("LUNAUSDT", "2022-04-25", "2022-05-12"), ("TRBUSDT", "2023-08-01", "2024-01-10"),
                                ("REEFUSDT", "2024-08-25", "2024-10-25"), ("MYXUSDT", "2025-05-01", "2025-12-31"),
                                ("LABUSDT", "2026-05-20", "2026-07-10")):
        x = f7[sym][lo_day:hi_day]
        on = x.index[x < -0.01]
        first = [d for i, d in enumerate(on) if i == 0 or (d - on[i - 1]).days > 7]
        say(f"   {sym} lowest 7-day funding {x.min():.2%} a day; below -1% from: "
            + (", ".join(f"{d:%d %b %Y}" for d in first) or "never"))
    say("   LAB daily funding, percent: " + ", ".join(
        f"{d:%d %b} {v * 100:.1f}" for d, v in fund["LABUSDT"]["2026-05-26":"2026-07-08"].items()))

    say("\n7. base-rate test")
    f7 = all_fund.rolling(7).mean()
    end = all_close.index.max()
    base, eps = [], []
    for sym in all_close.columns:
        px = all_close[sym].dropna()
        vol = px.pct_change().rolling(30).std()
        if len(px) >= 90:
            wk = px[::7]
            ok = wk.index + pd.Timedelta(days=60) <= px.index.max()
            fut = px.reindex(wk.index + pd.Timedelta(days=60), method="ffill").to_numpy()
            base.append(pd.DataFrame({"vol": vol.reindex(wk.index).to_numpy(), "ret": fut / wk.to_numpy() - 1})[ok])
        days = f7.index[(f7[sym] < -0.01).to_numpy()]
        prev = None
        for d in days:
            if prev is None or (d - prev).days > 7:
                seen = px[px.index <= d]
                if len(seen):
                    fut = px[(px.index > d) & (px.index <= d + pd.Timedelta(days=60))]
                    r = (fut.iloc[-1] if len(fut) else seen.iloc[-1]) / seen.iloc[-1] - 1
                    eps.append((sym, d, r, vol.get(seen.index[-1], np.nan), bool(all_mask.at[d, sym])))
            prev = d
    base = pd.concat(base)
    eps = pd.DataFrame(eps, columns=["sym", "date", "ret", "vol", "member"])
    eps["crash"], base["crash"] = eps.ret <= -0.5, base.ret <= -0.5
    say(f"   episodes {len(eps)} on {eps.sym.nunique()} contracts, crash rate {eps.crash.mean():.1%}; "
        f"weekly observations {len(base):,}, crash rate {base.crash.mean():.1%}")
    g = eps.groupby("sym").crash.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    pick = rng.integers(len(g), size=(5000, len(g)))
    boot = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    say(f"   95% interval, resampling contracts: {np.percentile(boot, 2.5):.1%} to {np.percentile(boot, 97.5):.1%}")
    known = base.dropna(subset=["vol"])
    edges = known.vol.quantile(np.linspace(0, 1, 11)).to_numpy().copy()
    edges[0], edges[-1] = 0, np.inf
    rate = known.groupby(pd.cut(known.vol, edges, labels=False)).crash.mean()
    e = eps.dropna(subset=["vol"])
    match = pd.cut(e.vol, edges, labels=False).map(rate).mean()
    say(f"   matched on 30-day volatility decile: episodes {e.crash.mean():.1%} ({len(e)}), "
        f"comparison {match:.1%}, ratio {e.crash.mean() / match:.2f}")
    m = eps[eps.member]
    say(f"   episodes in a contract that was in the point-in-time top 40: {len(m)}, of which {m.crash.sum()} crashed")
    full = eps[eps.date + pd.Timedelta(days=60) <= end]
    say(f"   episodes with a complete 60-day window: {len(full)}, crash rate {full.crash.mean():.1%}")
    say("   episodes by year: " + ", ".join(f"{y}: {n}" for y, n in eps.date.dt.year.value_counts().sort_index().items()))

    say("\n8. tickers that stopped for more than seven days and resumed")
    names = []
    history = all_close.notna().cumsum()
    for sym in all_close.columns:
        idx = all_close.index[all_close[sym].notna()]
        gaps = np.flatnonzero(np.diff(idx.to_numpy()).astype("timedelta64[D]").astype(int) > 7)
        if len(gaps):
            names.append(sym)
            back = idx[gaps[-1] + 1]
            history.loc[back:, sym] -= history.at[idx[gaps[-1]], sym]
    say(f"   {len(names)}: " + ", ".join(f"{s}{'*' if s in set().union(*members.values()) else ''}" for s in names)
        + "   (* in the top 40 at some month-end)")
    m2 = all_mask.copy()
    med = dvol.rolling(30, min_periods=20).median()
    alive = dvol.notna().rolling(7, min_periods=1).max().astype(bool)
    ends = all_close.index.to_series().groupby(all_close.index.to_period("M")).max().tolist()
    m2[:] = False
    for i, t in enumerate(ends[:-1]):
        ok = (history.loc[t] >= 90) & alive.loc[t] & med.loc[t].notna()
        top = med.loc[t][ok].nlargest(40).index
        if len(top) >= 10:
            m2.loc[all_close.index[all_close.index.get_loc(t) + 1]:ends[i + 1], top] = True
    p, f, c = pnl(hold(target(all_close, all_fund, m2)), all_close, all_fund)
    say(f"   point-in-time carry with the 90-day rule restarted after a gap: {sharpe((p + f + c).sum(axis=1)[OOS]):+.2f}")

    with open(os.path.join(pit.BV, "diagnostics.txt"), "w") as fh:
        fh.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
