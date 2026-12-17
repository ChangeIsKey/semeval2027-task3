"""Small, dependency-free implementations of the Task 1b metrics."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence


def period_sort_key(period_label: str) -> tuple[float, str]:
    """Sort periods chronologically using the first year in their labels.

    For example, ``1880-1883`` is placed before ``1884-1887``.  The text is
    retained as a secondary key so sorting remains deterministic.
    """
    match = re.search(r"\d{4}", period_label)
    if match is None:
        return math.inf, period_label
    return int(match.group()), period_label


def jensen_shannon_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Measure how different two period-level sense distributions are.

    Jensen-Shannon divergence compares each distribution with their midpoint::

        JSD(P, Q) = 1/2 KL(P || M) + 1/2 KL(Q || M),  M = (P + Q) / 2

    The task uses the square root of this base-2 divergence (the same value
    returned by ``scipy.spatial.distance.jensenshannon(..., base=2)``).  The
    result is 0 when the sense distributions are identical and approaches 1
    as they become completely different.

    We normalize the inputs here as a safety measure, although the pipeline
    normally passes probabilities that already sum to one.
    """
    if len(p) != len(q) or not p:
        raise ValueError("Distributions must have equal non-zero length")
    if any(value < 0 for value in (*p, *q)):
        raise ValueError("Distribution values cannot be negative")
    p_total = sum(p)
    q_total = sum(q)
    if p_total <= 0 or q_total <= 0:
        raise ValueError("Distributions must have positive mass")
    p_norm = [value / p_total for value in p]
    q_norm = [value / q_total for value in q]
    midpoint = [(left + right) / 2.0 for left, right in zip(p_norm, q_norm)]

    def kl_divergence(values: Sequence[float]) -> float:
        """Compute KL(values || midpoint), treating 0*log(0) as zero."""
        total = 0.0
        for value, middle in zip(values, midpoint):
            if value > 0:
                total += value * math.log2(value / middle)
        return total

    divergence = 0.5 * kl_divergence(p_norm) + 0.5 * kl_divergence(q_norm)
    return math.sqrt(max(0.0, divergence))


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Turn numeric scores into one-based ranks, averaging tied positions.

    Example: values ``[0.1, 0.5, 0.5]`` receive ranks ``[1, 2.5, 2.5]``.
    """
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(indexed):
        end = position + 1
        while end < len(indexed) and indexed[end][1] == indexed[position][1]:
            end += 1
        average_rank = ((position + 1) + end) / 2.0
        for original_index, _ in indexed[position:end]:
            ranks[original_index] = average_rank
        position = end
    return ranks


def spearman_correlation(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Compare the predicted and gold semantic-change rankings.

    Spearman correlation is ordinary Pearson correlation calculated over the
    ranks rather than the raw scores.  A value of 1 means identical ordering,
    0 means no monotonic relationship, and -1 means reversed ordering.  A
    constant list has no meaningful ranking, so ``None`` is returned.
    """
    if len(x) != len(y) or len(x) < 2:
        return None
    x_rank = _average_ranks(x)
    y_rank = _average_ranks(y)
    x_mean = sum(x_rank) / len(x_rank)
    y_mean = sum(y_rank) / len(y_rank)
    numerator = sum(
        (left - x_mean) * (right - y_mean)
        for left, right in zip(x_rank, y_rank)
    )
    x_scale = math.sqrt(sum((value - x_mean) ** 2 for value in x_rank))
    y_scale = math.sqrt(sum((value - y_mean) ** 2 for value in y_rank))
    if x_scale == 0 or y_scale == 0:
        return None
    # Floating-point roundoff can otherwise produce values such as
    # 1.0000000000000002 for a perfect correlation.
    correlation = numerator / (x_scale * y_scale)
    return max(-1.0, min(1.0, correlation))

