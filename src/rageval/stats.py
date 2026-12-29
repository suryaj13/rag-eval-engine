"""Is config B really better than config A, or is the gap noise?

Every retrieval metric here is a mean over queries, and both configs answer the *same*
queries, so the right comparison is paired: look at the per-query differences d_i = b_i - a_i.

- **p-value: paired randomization (sign-flip) test.** Under the null hypothesis that A and B
  are interchangeable, each d_i is equally likely to have either sign. The p-value is the share
  of random sign assignments whose mean |d| is at least the observed one (two-sided). It is the
  test Smucker, Allan & Carterette (CIKM 2007) recommend for IR metrics. With 16 or fewer
  non-zero differences it enumerates every assignment, so the p-value is exact.
- **95% interval: paired bootstrap.** Resample queries with replacement and take the 2.5th and
  97.5th percentiles of the mean difference.

Both are seeded, so a rerun prints the same numbers.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

EXACT_MAX = 16  # enumerate all 2^n sign flips up to this many non-zero differences


@dataclass(frozen=True)
class PairedComparison:
    n: int
    mean_a: float
    mean_b: float
    ci_low: float  # bootstrap interval for mean(b - a)
    ci_high: float
    p_value: float
    wins: int  # queries where b scored higher than a
    losses: int
    ties: int
    exact: bool  # p-value from full enumeration rather than random flips

    @property
    def diff(self) -> float:
        return self.mean_b - self.mean_a

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


def _as_pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"need two equal-length 1-D score lists, got {a.shape} and {b.shape}")
    if not len(a):
        raise ValueError("need at least one query")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("scores must be finite")
    return a, b


def randomization_p_value(d: np.ndarray, n_resamples: int, rng: np.random.Generator,
                          ) -> tuple[float, bool]:
    """Two-sided sign-flip p-value for mean(d) != 0; returns (p, exact)."""
    nz = d[d != 0]
    if not len(nz):
        return 1.0, True
    observed = abs(nz.mean())
    tol = 1e-12 * max(1.0, float(np.abs(nz).max()))  # float sums of the same terms can differ
    if len(nz) <= EXACT_MAX:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(nz))))
        means = np.abs(signs @ nz) / len(nz)
        return float((means >= observed - tol).mean()), True
    hits = 0
    for start in range(0, n_resamples, 2000):  # chunked to bound memory on big query sets
        m = min(2000, n_resamples - start)
        signs = rng.choice((1.0, -1.0), size=(m, len(nz)))
        hits += int((np.abs(signs @ nz) / len(nz) >= observed - tol).sum())
    # +1 counts the observed assignment itself, so p is never reported as exactly 0
    return (hits + 1) / (n_resamples + 1), False


def bootstrap_ci(d: np.ndarray, n_resamples: int, rng: np.random.Generator,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for mean(d), resampling queries with replacement."""
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, 2000):
        m = min(2000, n_resamples - start)
        idx = rng.integers(0, len(d), size=(m, len(d)))
        means[start:start + m] = d[idx].mean(axis=1)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(means, [tail, 100 - tail])
    return float(lo), float(hi)


def compare_paired(a, b, n_resamples: int = 10_000, seed: int = 0) -> PairedComparison:
    """Compare per-query scores `b` against baseline `a` (same queries, same order)."""
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")
    a, b = _as_pair(a, b)
    d = b - a
    rng = np.random.default_rng(seed)
    p, exact = randomization_p_value(d, n_resamples, rng)
    lo, hi = bootstrap_ci(d, n_resamples, rng)
    return PairedComparison(
        n=len(d), mean_a=float(a.mean()), mean_b=float(b.mean()), ci_low=lo, ci_high=hi,
        p_value=p, wins=int((d > 0).sum()), losses=int((d < 0).sum()),
        ties=int((d == 0).sum()), exact=exact,
    )


COMPARE_HEADER = (
    "| config | vs baseline | {metric} | diff | 95% CI | p | wins / losses / ties |\n"
    "|---|---|---|---|---|---|---|"
)


def compare_row(config: str, baseline: str, c: PairedComparison) -> str:
    p = f"{c.p_value:.4f}" if c.p_value >= 1e-4 else "<0.0001"
    mark = " *" if c.significant() else ""
    return (f"| {config} | {baseline} | {c.mean_b:.3f} vs {c.mean_a:.3f} | {c.diff:+.3f}{mark} "
            f"| [{c.ci_low:+.3f}, {c.ci_high:+.3f}] | {p} | {c.wins} / {c.losses} / {c.ties} |")
