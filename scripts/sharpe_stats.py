"""Sharpe-ratio statistics used in the paper.

1. paired_block_bootstrap: paired stationary block bootstrap (Politis and Romano 1994)
   of the difference in annualised Sharpe ratio between two daily return series.
2. psr / expected_max_sharpe: probabilistic and deflated Sharpe ratio
   (Bailey and Lopez de Prado 2014).

Run with no arguments to reproduce the PSR and DSR values of Section 4.7 from the
moments of the Table 1 trend series (n = 935, annual Sharpe 0.642, skewness +1.34,
kurtosis 16.1). That mode reads no data.
"""
import math

import numpy as np
from scipy.stats import norm

EULER_GAMMA = 0.5772156649


def paired_block_bootstrap(a, b, ann=365, mean_block=20, draws=2000, seed=0):
    """Return (gaps, lower, upper, share_nonpositive) for Sharpe(a) - Sharpe(b).

    a, b: 1-D arrays of daily returns on the same days. Both series are resampled
    with the same day indices, in blocks whose length is geometric with the given mean.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = len(a)
    rng = np.random.default_rng(seed)
    p_new = 1.0 / mean_block
    ix = np.empty((draws, n), dtype=np.int64)
    ix[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        jump = rng.random(draws) < p_new
        ix[:, t] = np.where(jump, rng.integers(n, size=draws), (ix[:, t - 1] + 1) % n)

    def sharpe(x):
        return x.mean(axis=1) / x.std(axis=1, ddof=1) * math.sqrt(ann)

    gaps = sharpe(a[ix]) - sharpe(b[ix])
    return gaps, np.percentile(gaps, 2.5), np.percentile(gaps, 97.5), float((gaps <= 0).mean())


def psr(daily_sharpe, n, skewness, kurt, benchmark_ann=0.0, ann=252):
    """Probability that the true Sharpe ratio exceeds the benchmark (kurt is non-excess)."""
    b = benchmark_ann / math.sqrt(ann)
    z = (daily_sharpe - b) * math.sqrt(n - 1) / math.sqrt(
        1 - skewness * daily_sharpe + (kurt - 1) / 4 * daily_sharpe ** 2)
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials, trial_sd):
    """Expected largest annual Sharpe ratio among n_trials independent trials with no skill."""
    return trial_sd * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
                       + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * math.e)))


if __name__ == "__main__":
    n, sr_ann, sk, ku = 935, 0.642, 1.34, 16.1
    d = sr_ann / math.sqrt(252)
    print(f"PSR against zero: {psr(d, n, sk, ku):.3f}")
    for trials in (70, 88):
        for sd in (0.3, 0.5, 0.7):
            e = expected_max_sharpe(trials, sd)
            print(f"N={trials} sd={sd}: expected best null Sharpe {e:.2f}, DSR {psr(d, n, sk, ku, e):.3f}")
