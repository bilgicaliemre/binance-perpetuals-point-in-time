"""Performance metrics. All take a daily *net return* series (not prices).

These are the numbers that tell you whether a strategy is real or noise.
Rule of thumb: a backtested Sharpe under ~1 rarely survives live trading once
you account for costs and slippage you didn't model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def ann_return(net: pd.Series) -> float:
    growth = (1 + net).prod()
    years = len(net) / TRADING_DAYS
    return growth ** (1 / years) - 1 if years > 0 else 0.0


def ann_vol(net: pd.Series) -> float:
    return net.std() * np.sqrt(TRADING_DAYS)


def sharpe(net: pd.Series, rf: float = 0.0) -> float:
    excess = net.mean() * TRADING_DAYS - rf
    vol = ann_vol(net)
    return excess / vol if vol > 0 else 0.0


def max_drawdown(net: pd.Series) -> float:
    equity = (1 + net).cumprod()
    dd = equity / equity.cummax() - 1
    return dd.min()


def calmar(net: pd.Series) -> float:
    mdd = abs(max_drawdown(net))
    return ann_return(net) / mdd if mdd > 0 else 0.0


def summary(net: pd.Series, name: str = "strategy") -> dict:
    return {
        "name": name,
        "ann_return": ann_return(net),
        "ann_vol": ann_vol(net),
        "sharpe": sharpe(net),
        "max_drawdown": max_drawdown(net),
        "calmar": calmar(net),
    }


def print_summary(net: pd.Series, name: str = "strategy") -> None:
    s = summary(net, name)
    print(f"\n=== {s['name']} ===")
    print(f"  Annualized return : {s['ann_return']:7.2%}")
    print(f"  Annualized vol    : {s['ann_vol']:7.2%}")
    print(f"  Sharpe ratio      : {s['sharpe']:7.2f}")
    print(f"  Max drawdown      : {s['max_drawdown']:7.2%}")
    print(f"  Calmar ratio      : {s['calmar']:7.2f}")
