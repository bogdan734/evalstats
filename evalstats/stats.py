"""Dependency-free statistics for comparing two evaluation runs on the same items."""

import math
import random
from collections.abc import Sequence
from statistics import NormalDist


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError(f"need n > 0 and 0 <= successes <= n, got successes={successes}, n={n}")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value.

    b counts items system A got right and B got wrong, c the reverse. Items both systems
    agree on carry no information about which system is better, so they are not an input.
    """
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(
    diffs: Sequence[float], *, resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-item score differences."""
    if not diffs:
        raise ValueError("diffs is empty")
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    low = means[int(resamples * alpha / 2)]
    high = means[min(resamples - 1, int(resamples * (1 - alpha / 2)))]
    return low, high


def _z_sum(alpha: float, power: float) -> float:
    normal = NormalDist()
    return normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)


def minimum_detectable_effect(
    n: int, sd_diff: float, *, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest mean paired difference a test on n items detects with the given power.

    sd_diff is the standard deviation of the per-item differences. For 0/1 scores it is
    about the square root of the share of items on which the two systems disagree.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    return _z_sum(alpha, power) * sd_diff / math.sqrt(n)


def required_n(delta: float, sd_diff: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Number of items needed to detect a mean paired difference of delta."""
    if delta <= 0:
        raise ValueError(f"delta must be positive, got {delta}")
    return math.ceil((_z_sum(alpha, power) * sd_diff / delta) ** 2)


def bayes_paired(
    *,
    both: int,
    only_baseline: int,
    only_candidate: int,
    neither: int,
    draws: int = 20_000,
    seed: int = 0,
) -> tuple[float, tuple[float, float], float]:
    """Bayesian comparison of two runs scored 0/1 on the same items, for small sets where intervals
    built on the normal approximation are too narrow (Bowyer et al., 2025).

    The four outcomes per item get a uniform Dirichlet prior; the accuracy gain of the candidate is
    the share it alone solves minus the share the baseline alone solves. Returns the posterior mean
    gain, its 95% credible interval and the probability that the candidate is better."""
    rng = random.Random(seed)
    counts = (both, only_baseline, only_candidate, neither)
    gains = []
    for _ in range(draws):
        g = [rng.gammavariate(c + 1, 1.0) for c in counts]
        gains.append((g[2] - g[1]) / sum(g))
    gains.sort()
    return (
        sum(gains) / draws,
        (gains[int(0.025 * draws)], gains[int(0.975 * draws) - 1]),
        sum(x > 0 for x in gains) / draws,
    )
