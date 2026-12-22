# Point-in-time reconstruction of Binance USDT-margined perpetual futures

Code and frozen results for the paper "Universe selection in perpetual-futures backtests: a point-in-time reconstruction on Binance" (Ali Emre Bilgiç).

## What is here

| Path | Contents |
|---|---|
| `scripts/fetch_binance_vision.py` | Downloads every USDT-margined perpetual from https://data.binance.vision and builds the daily panels |
| `scripts/run_pit_rebuild.py` | Point-in-time universe and the three strategies (functions used by the other scripts) |
| `scripts/run_pit_capped.py` | Stale-weight correction and the defensive variant |
| `scripts/make_table1.py` | Table 1 from the archive alone |
| `scripts/run_diagnostics.py` | Buffer sensitivity, controls (Table 2), attribution, base-rate checks (Sections 4.1 to 4.5) |
| `scripts/run_base_rate.py` | Base-rate test of extreme-funding episodes (Table 3) |
| `scripts/sharpe_stats.py` | Paired block bootstrap, probabilistic and deflated Sharpe ratio |
| `scripts/make_figure1.py` | Figure 1 |
| `quantlab/` | Backtest, metrics, volatility targeting and strategy weights |
| `data/binance_vision/pit_rebuild_results.csv`, `pit_capped_results.csv` | Frozen results behind Table 1 |
| `verification/verification_output_2026-09-28.txt` | Output of a read-only check that recomputed the results from the archive (the checking script itself is not included) |
| `figures/figure1_carry_wealth.png` | Figure 1 |
| `scripts/run_extra_stats.py` | Bootstrap intervals of Section 4.2 (carry, momentum, equal-risk mix) and Figure 2 |
| `data/binance_vision/extra_stats.txt`, `universe_overlap.csv` | Output of that script |
| `data/binance_vision/table1.csv`, `diagnostics.txt` | Output of `make_table1.py` and `run_diagnostics.py` |
| `figures/figure2_universe_overlap.png` | Figure 2 |

The raw Binance files are not redistributed. The download script rebuilds them.

## Reproduce

```
pip install -r requirements.txt
python scripts/fetch_binance_vision.py        # about 40,000 small files
python scripts/make_figure1.py                # Figure 1; prints end values 8.24 and 0.59
python scripts/make_table1.py                 # Table 1
python scripts/run_diagnostics.py             # Table 2 and the controls
python scripts/run_base_rate.py               # Table 3
python scripts/run_extra_stats.py             # bootstrap intervals and Figure 2
python scripts/sharpe_stats.py                # PSR and DSR of Section 4.7 (reads no data)
```

The paper uses data to 31 July 2026. The strategy scripts cut the panels at that date. A download made later may still differ if Binance revises its archive.

## Known gaps

- The code behind Table 4 and the start-date comparison of Section 4.7 is not included, nor is the script of the verification pass (only its output).
- pandas 3 or later is needed: earlier versions fill gaps in `pct_change` by default, which changes a few returns after interruptions.
- `run_pit_capped.py` calls the defensive variant pre-registered. Its rules were fixed before it was run, but after the main results on the same window were known, so the paper treats it as in-sample.

- `run_pit_rebuild.py` as a whole also recomputes the "originally validated" rows (labelled CUR-ORIG in the results file) from the author's own API cache (`data/funding.csv`, `data/perp_close.csv`) and from Yahoo prices. Those files are not in this package, so running the full script stops at that step. The point-in-time and survivor-list functions it defines (`load_panels`, `pit_mask`, `funding_net_pit`, `xmom_net_pit`, `trend_net_pit`) run on the archive alone.
- Comments in the scripts cite entries such as "D51". These refer to the author's private decision log.
- Tested with Python 3.13, pandas 3.0, numpy 2.4, scipy 1.18.

## AI use

The code in this package was written by Anthropic Claude models under the author's direction. See the paper's statement on AI use.

## Licence

Code: MIT (see `LICENSE`). Result files and figure: CC BY 4.0.
