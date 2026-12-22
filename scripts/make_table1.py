"""Rebuild Table 1 from the archive panels alone (no private files needed).

Prints and saves the Sharpe ratio and the compound annual return of every row for the
evaluation window, 1 January 2023 to 31 July 2026. The corrected buffer closes a contract
that leaves the universe; the original buffer does not (Section 4.5).

Usage: python scripts/make_table1.py      (about one minute)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]

import run_pit_capped as cap  # noqa: E402
import run_pit_rebuild as pit  # noqa: E402
from quantlab.evaluate import vol_target  # noqa: E402

START, END = "2023-01-01", "2026-07-31"


def stats(r, ann):
    r = r.loc[START:END].dropna()
    return r.mean() / r.std() * np.sqrt(ann), (1 + r).prod() ** (ann / len(r)) - 1


def main():
    close, dvol, fund = pit.load_panels()
    m40, _ = pit.pit_mask(close, dvol, 40)
    m20, _ = pit.pit_mask(close, dvol, 20)
    m6, _ = pit.pit_mask(close, dvol, 6, min_members=4)
    keep = sorted(set(m40.columns[m40.any()]) | set(m20.columns[m20.any()]) | set(m6.columns[m6.any()])
                  | set(pit.CURRENT40) | set(pit.TREND6))
    close, dvol, fund, m40, m20, m6 = (x[keep] for x in (close, dvol, fund, m40, m20, m6))

    def static(names):
        m = pd.DataFrame(False, index=close.index, columns=close.columns)
        m.loc[:, names] = True
        return m

    listed, six = static(pit.CURRENT40), static(pit.TREND6)
    universes = {"survivor list": (listed, six), "top 40": (m40, m40), "top 20": (m20, m20)}
    weekdays = close[close.index.dayofweek < 5].index
    rows = []

    def add(row, universe, series, ann):
        s, g = stats(series, ann)
        rows.append(dict(row=row, universe=universe, sharpe=round(s, 3), annual_return=round(g, 4)))

    for name, (m, mt) in universes.items():
        carry, mom = pit.funding_net_pit(close, fund, m)[0], pit.xmom_net_pit(close, m)[0]
        add("carry, production", name, carry, 365)
        add("carry, corrected", name, cap.funding_ref(close, fund, m, True)[0], 365)
        add("carry, original", name, pit.funding_net_pit(close, fund, m, plain_buffer=True)[0], 365)
        add("momentum, production", name, vol_target(mom, 0.10), 252)
        add("momentum, corrected", name, vol_target(cap.xmom_ref(close, fund, m, True)[0], 0.10), 252)
        add("momentum, original", name, vol_target(pit.xmom_net_pit(close, m, plain_buffer=True)[0], 0.10), 252)
        add("equal-risk mix", name, pit.book_net(pit.trend_net_pit(close, mt)[0], carry, mom, weekdays), 252)
    add("trend, six contracts", "survivor list", vol_target(pit.trend_net_pit(close, six)[0], 0.10), 252)
    add("trend, six contracts", "top 6", vol_target(pit.trend_net_pit(close, m6)[0], 0.10), 252)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(pit.BV, "table1.csv"), index=False)
    print(out.pivot(index="row", columns="universe", values="sharpe").to_string())
    print(out.pivot(index="row", columns="universe", values="annual_return").to_string())


if __name__ == "__main__":
    main()
