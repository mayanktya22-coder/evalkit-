"""Tests for bootstrap confidence intervals and the paired bootstrap test."""

import pytest

from evalkit.stats import bootstrap_ci, paired_bootstrap_test


def test_bootstrap_ci_constant_values() -> None:
    interval = bootstrap_ci([0.5, 0.5, 0.5], n_resamples=200)
    assert interval.mean == pytest.approx(0.5)
    assert interval.low == pytest.approx(0.5)
    assert interval.high == pytest.approx(0.5)
    assert interval.confidence == pytest.approx(0.95)
    assert interval.n_resamples == 200


def test_bootstrap_ci_contains_mean_and_is_seeded() -> None:
    values = [0.0, 0.5, 1.0, 1.0, 0.2]
    first = bootstrap_ci(values, n_resamples=500, seed=7)
    second = bootstrap_ci(values, n_resamples=500, seed=7)
    other = bootstrap_ci(values, n_resamples=500, seed=8)

    assert first == second
    assert first.low <= first.mean <= first.high
    assert first.low <= other.low <= other.high
    assert first.mean == pytest.approx(sum(values) / len(values))


def test_bootstrap_ci_single_value() -> None:
    interval = bootstrap_ci([1.0], n_resamples=10)
    assert interval.low == 1.0
    assert interval.high == 1.0


def test_bootstrap_ci_validates_inputs() -> None:
    with pytest.raises(ValueError, match="At least one value"):
        bootstrap_ci([])
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_ci([0.5], confidence=1.0)
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_ci([0.5], n_resamples=0)


def test_paired_bootstrap_identical_scores() -> None:
    result = paired_bootstrap_test([1.0, 0.5, 0.0], [1.0, 0.5, 0.0], n_resamples=200)
    assert result.mean_difference == pytest.approx(0.0)
    assert result.ci_low == pytest.approx(0.0)
    assert result.ci_high == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)
    assert result.significant is False


def test_paired_bootstrap_detects_clear_difference() -> None:
    scores_a = [1.0, 1.0, 1.0, 1.0, 1.0, 0.9]
    scores_b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.1]
    result = paired_bootstrap_test(
        scores_a, scores_b, n_resamples=500, seed=1, alpha=0.05
    )

    assert result.n_pairs == 6
    assert result.mean_difference == pytest.approx(0.966667, abs=1e-5)
    assert result.ci_low > 0.0
    assert result.p_value < 0.05
    assert result.significant is True
    assert result.mean_a == pytest.approx(0.983333, abs=1e-5)
    assert result.mean_b == pytest.approx(0.0166667, abs=1e-5)


def test_paired_bootstrap_is_symmetric() -> None:
    scores_a = [1.0, 0.8, 0.9, 0.4]
    scores_b = [0.5, 0.7, 0.6, 0.5]
    forward = paired_bootstrap_test(scores_a, scores_b, n_resamples=400, seed=3)
    backward = paired_bootstrap_test(scores_b, scores_a, n_resamples=400, seed=3)

    assert forward.mean_difference == pytest.approx(-backward.mean_difference)
    assert forward.p_value == pytest.approx(backward.p_value)


def test_paired_bootstrap_validates_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_test([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="At least one"):
        paired_bootstrap_test([], [])
    with pytest.raises(ValueError, match="alpha"):
        paired_bootstrap_test([1.0], [0.0], alpha=0.0)
    with pytest.raises(ValueError, match="confidence"):
        paired_bootstrap_test([1.0], [0.0], confidence=0.0)
