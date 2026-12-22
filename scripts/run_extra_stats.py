"""Extra statistics and Figure 2 for the paper (added 2026-12-21).

1. Paired block-bootstrap intervals for the Sharpe-ratio difference between the survivor
   list and the point-in-time top 40, for carry (both buffers) and momentum (production).
   Same settings as the carry interval already in the paper: mean block 20 days, 2,000 draws.
2. How much the two universes overlap at each formation date, and Figure 2.

Needs the cleaned panels built by fetch_binance_vision.py under data/binance_vision/.
Writes data/binance_vision/universe_overlap.csv, data/binance_vision/extra_stats.txt and
figures/figure2_universe_overlap.png. Runs the same strategy code as run_pit_rebuild.py;
it tests no new strategy.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from quantlab.evaluate import vol_target  # noqa: E402
from run_pit_rebuild import (BV, CURRENT40, FLOOR, SPLIT_LS, TREND6, book_net, funding_net_pit,  # noqa: E402
                             load_panels, pit_mask, trend_net_pit, xmom_net_pit)
from sharpe_stats import paired_block_bootstrap  # noqa: E402

END = "2026-07-31"


def sharpe(r, ann):
    return r.mean() / r.std() * np.sqrt(ann)


def main():
    lines = []

    def say(s):
        print(s)
        lines.append(s)

    close, dvol, fund = load_panels()
    mask40, members40 = pit_mask(close, dvol, 40)
    survivor = pd.DataFrame(False, index=close.index, columns=close.columns)
    survivor.loc[:, [s for s in CURRENT40 if s in survivor.columns]] = True

    # ---- 1. bootstrap intervals -------------------------------------------------
    series = {}
    for name, mask in (("survivor", survivor), ("pit", mask40)):
        series["carry_prod", name] = funding_net_pit(close, fund, mask)[0]
        series["carry_orig", name] = funding_net_pit(close, fund, mask, plain_buffer=True)[0]
        series["mom_prod", name] = vol_target(xmom_net_pit(close, mask)[0], 0.10).loc[FLOOR:]
    # equal-risk mix, built as in run_pit_rebuild.main (Table 1 row "Equal-risk mix")
    static6 = pd.DataFrame(False, index=close.index, columns=close.columns)
    static6.loc[:, [s for s in TREND6 if s in close.columns]] = True
    wk_cal = close[close.index.dayofweek < 5].index
    for name, m_ls, m_tr in (("survivor", survivor, static6), ("pit", mask40, mask40)):
        series["mix", name] = book_net(trend_net_pit(close, m_tr)[0], funding_net_pit(close, fund, m_ls)[0],
                                       xmom_net_pit(close, m_ls)[0], wk_cal)
    say("Paired stationary block bootstrap, mean block 20 days, 2,000 draws, %s to %s" % (SPLIT_LS, END))
    for key, ann in (("carry_prod", 365), ("carry_orig", 365), ("mom_prod", 252), ("mix", 252)):
        a = series[key, "survivor"].loc[SPLIT_LS:END]
        b = series[key, "pit"].loc[SPLIT_LS:END]
        a, b = a.align(b, join="inner")
        say(f"{key}: n={len(a)} Sharpe survivor {sharpe(a, ann):+.3f}, point-in-time {sharpe(b, ann):+.3f}, "
            f"difference {sharpe(a, ann) - sharpe(b, ann):.3f}")
        for seed in (0, 1, 2, 3):
            _, lo, hi, p = paired_block_bootstrap(a.values, b.values, ann=ann, seed=seed)
            say(f"    seed {seed}: 95% interval {lo:.2f} to {hi:.2f}; share of draws at or below zero {p:.4f}")

    # ---- 2. overlap of the two universes ---------------------------------------
    last = close.notna()[::-1].idxmax()
    stale = close.index.max() - pd.Timedelta(days=30)
    cur = set(CURRENT40)
    rows = []
    for t, mem in sorted(members40.items()):
        rows.append(dict(formation_date=t.date(), members=len(mem),
                         on_survivor_list=len(mem & cur),
                         stopped_by_panel_end=sum(last[s] < stale for s in mem)))
    ov = pd.DataFrame(rows)
    ov.to_csv(os.path.join(BV, "universe_overlap.csv"), index=False)
    full = ov[ov.members == 40]
    say(f"\nUniverse overlap: {len(ov)} formation dates, {len(full)} with 40 members "
        f"(first with 40: {full.formation_date.iloc[0]})")
    for label, sub in (("all dates", ov), ("2021 onward", ov[pd.to_datetime(ov.formation_date) >= "2020-12-31"]),
                       ("2023 onward", ov[pd.to_datetime(ov.formation_date) >= "2022-12-31"])):
        say(f"  {label}: members on survivor list, mean {sub.on_survivor_list.mean():.1f}, "
            f"min {sub.on_survivor_list.min()}, max {sub.on_survivor_list.max()}; "
            f"members that stopped trading by panel end, mean {sub.stopped_by_panel_end.mean():.1f}, "
            f"max {sub.stopped_by_panel_end.max()}; mean members {sub.members.mean():.1f}")
    say("  last formation date: " + ov.tail(1).to_string(index=False, header=False))

    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, ax = plt.subplots(figsize=(13 / 2.54, 6.2 / 2.54))
    x = pd.to_datetime(ov.formation_date)
    ax.plot(x, ov.members, color="0.7", lw=1.0, ls="--", label="members of the point-in-time universe")
    ax.plot(x, ov.on_survivor_list, color="black", lw=1.0, label="of which on the survivor list")
    ax.plot(x, ov.stopped_by_panel_end, color="0.5", lw=1.0, label="of which no longer trading on 31 July 2026")
    ax.grid(True, color="0.8", lw=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 62)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Formation date (month-end)")
    ax.set_ylabel("Number of contracts")
    ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "figure2_universe_overlap.png")
    fig.savefig(out, dpi=600)
    say("saved " + os.path.relpath(out, ROOT))
    with open(os.path.join(BV, "extra_stats.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
