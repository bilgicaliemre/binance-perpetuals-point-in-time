"""Figure 1: value of one dollar in funding carry, survivor list against point-in-time top 40.

Needs the cleaned panels built by fetch_binance_vision.py under data/binance_vision/.
Writes figures/figure1_carry_wealth.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from run_pit_rebuild import CURRENT40, funding_net_pit, load_panels, pit_mask  # noqa: E402

EPISODES = (("2022-05-12", "LUNA"), ("2023-12-29", "TRB"), ("2024-10-15", "REEF"),
            ("2025-09-10", "MYX"), ("2026-07-08", "LAB"))


def main():
    close, dvol, fund = load_panels()
    mask40, _ = pit_mask(close, dvol, top_n=40)
    survivor = pd.DataFrame(False, index=close.index, columns=close.columns)
    survivor.loc[:, [s for s in CURRENT40 if s in survivor.columns]] = True
    nets = {}
    for name, mask in (("survivor", survivor), ("pit", mask40)):
        nets[name], _ = funding_net_pit(close, fund, mask)   # production buffer
    eq = pd.DataFrame({k: (1 + v.fillna(0.0)).cumprod() for k, v in nets.items()}).loc["2020-06-01":]

    # Ledger style: grey-scale line art, 8 pt Arial, 1 pt data lines, 1/2 pt black frame,
    # faint 1/4 pt gridlines. The figure is 13 cm wide, the width it has in the paper.
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, ax = plt.subplots(figsize=(13 / 2.54, 7.4 / 2.54))
    for key, color, label in (("survivor", "black", "survivor list (40 contracts chosen in 2026)"),
                              ("pit", "0.55", "point-in-time top 40")):
        ax.plot(eq.index, eq[key], color=color, lw=1.0, label=f"{label}: {eq[key].iloc[-1]:.2f}")
    ax.grid(True, color="0.8", lw=0.25)
    ax.set_axisbelow(True)
    top = ax.get_ylim()[1]
    for day, tag in EPISODES:
        day = pd.Timestamp(day)
        ax.axvline(day, color="0.35", lw=0.5, ls=":")
        ax.text(day, top * 0.985, tag, fontsize=8, color="black", ha="center", va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_xlabel("Year")
    ax.set_ylabel("Value of $1 in funding carry")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=8, frameon=True,
              facecolor="white", edgecolor="none", framealpha=1.0)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "figure1_carry_wealth.png")
    fig.savefig(out, dpi=600)
    print("saved", out, "| end values: survivor %.2f, point-in-time %.2f"
          % (eq["survivor"].iloc[-1], eq["pit"].iloc[-1]))


if __name__ == "__main__":
    main()
