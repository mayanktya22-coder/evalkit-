"""Bootstrap confidence intervals and paired bootstrap significance tests."""

from __future__ import annotations

import random
from collections.abc import Sequence

from pydantic import BaseModel

DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 0


class ConfidenceInterval(BaseModel):
    """A bootstrap confidence interval around a mean."""

    mean: float
    low: float
    high: float
    confidence: float
    n_resamples: int


class PairedBootstrapResult(BaseModel):
    """Result of a two-sided paired bootstrap test on mean differences."""

    n_pairs: int
    mean_a: float
    mean_b: float
    mean_difference: float
    ci_low: float
    ci_high: float
    confidence: float
    p_value: float
    alpha: float
    significant: bool
    n_resamples: int


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Return a percentile from sorted values with linear interpolation."""
    if not sorted_values:
        raise ValueError("Cannot take a percentile of no values.")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    weight = position - lower_index
    lower = sorted_values[lower_index]
    upper = sorted_values[upper_index]
    return lower + (upper - lower) * weight


def _check_resample_settings(confidence: float, n_resamples: int) -> None:
    """Validate confidence level and resample count."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1.")


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> ConfidenceInterval:
    """Return a percentile bootstrap confidence interval for the mean."""
    data = [float(value) for value in values]
    if not data:
        raise ValueError("At least one value is needed for a bootstrap interval.")
    _check_resample_settings(confidence, n_resamples)

    rng = random.Random(seed)
    total = len(data)
    means: list[float] = []
    for _ in range(n_resamples):
        resample_sum = 0.0
        for _ in range(total):
            resample_sum += data[rng.randrange(total)]
        means.append(resample_sum / total)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    return ConfidenceInterval(
        mean=sum(data) / total,
        low=_percentile(means, alpha),
        high=_percentile(means, 1.0 - alpha),
        confidence=confidence,
        n_resamples=n_resamples,
    )


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> PairedBootstrapResult:
    """Test whether mean(scores_a - scores_b) differs from zero.

    Scores must be aligned pair by pair. Each resample draws pairs with
    replacement and keeps the pairing. The p-value is two-sided: it is
    twice the share of resampled mean differences on the other side of
    zero, with a +1 correction, capped at 1.0.
    """
    first = [float(value) for value in scores_a]
    second = [float(value) for value in scores_b]
    if len(first) != len(second):
        raise ValueError("scores_a and scores_b must have the same length.")
    if not first:
        raise ValueError("At least one score pair is needed.")
    _check_resample_settings(confidence, n_resamples)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    differences = [a - b for a, b in zip(first, second)]
    observed = sum(differences) / len(differences)

    rng = random.Random(seed)
    total = len(differences)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        resample_sum = 0.0
        for _ in range(total):
            resample_sum += differences[rng.randrange(total)]
        boot_means.append(resample_sum / total)

    if observed == 0.0:
        p_value = 1.0
    else:
        if observed > 0.0:
            extreme = sum(1 for mean in boot_means if mean <= 0.0)
        else:
            extreme = sum(1 for mean in boot_means if mean >= 0.0)
        p_value = min(1.0, 2.0 * (extreme + 1) / (n_resamples + 1))

    sorted_means = sorted(boot_means)
    tail = (1.0 - confidence) / 2.0
    return PairedBootstrapResult(
        n_pairs=total,
        mean_a=sum(first) / total,
        mean_b=sum(second) / total,
        mean_difference=observed,
        ci_low=_percentile(sorted_means, tail),
        ci_high=_percentile(sorted_means, 1.0 - tail),
        confidence=confidence,
        p_value=p_value,
        alpha=alpha,
        significant=p_value < alpha,
        n_resamples=n_resamples,
    )
