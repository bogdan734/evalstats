import pytest
from scipy.stats import binomtest

from evalstats.stats import (
    mcnemar_exact,
    minimum_detectable_effect,
    paired_bootstrap_ci,
    required_n,
    wilson_interval,
)


def test_wilson_known_value():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)


@pytest.mark.parametrize("successes,n", [(0, 0), (11, 10), (-1, 10)])
def test_wilson_rejects_bad_input(successes, n):
    with pytest.raises(ValueError):
        wilson_interval(successes, n)


def test_mcnemar_matches_scipy_binomtest():
    assert mcnemar_exact(3, 12) == pytest.approx(binomtest(3, 15, 0.5).pvalue)


def test_mcnemar_no_discordant_is_one():
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_rejects_negative_counts():
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 4)


def test_bootstrap_deterministic_and_brackets_mean():
    diffs = [1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0] * 10
    first = paired_bootstrap_ci(diffs, resamples=2000, seed=1)
    second = paired_bootstrap_ci(diffs, resamples=2000, seed=1)
    mean = sum(diffs) / len(diffs)
    assert first == second
    assert first[0] <= mean <= first[1]


def test_bootstrap_zero_diffs_zero_width():
    assert paired_bootstrap_ci([0.0] * 50, resamples=500) == (0.0, 0.0)


def test_bootstrap_rejects_empty():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([])


def test_mde_required_n_roundtrip():
    sd = 0.3
    n = 500
    delta = minimum_detectable_effect(n, sd)
    assert abs(required_n(delta, sd) - n) <= 1


def test_bayes_paired_is_symmetric_when_the_runs_tie():
    from evalstats.stats import bayes_paired

    mean, (low, high), p_better = bayes_paired(
        both=50, only_baseline=10, only_candidate=10, neither=30
    )
    assert mean == pytest.approx(0.0, abs=0.01)
    assert low == pytest.approx(-high, abs=0.01)
    assert p_better == pytest.approx(0.5, abs=0.03)


def test_bayes_paired_is_sure_when_only_the_candidate_fixes_items():
    from evalstats.stats import bayes_paired

    _, (low, _), p_better = bayes_paired(both=40, only_baseline=0, only_candidate=15, neither=45)
    assert low > 0 and p_better > 0.999


def test_on_a_tiny_set_only_the_bayesian_interval_admits_the_candidate_may_be_worse():
    from evalstats.stats import bayes_paired, paired_bootstrap_ci

    diffs = [1.0] * 3 + [0.0] * 7  # ten items: the candidate fixed three and broke none
    boot_low, _ = paired_bootstrap_ci(diffs, resamples=10_000, seed=0)
    _, (low, _), p_better = bayes_paired(both=4, only_baseline=0, only_candidate=3, neither=3)
    assert boot_low == 0.0  # resampling these ten items can never produce a loss
    assert low < 0 < p_better < 0.97
