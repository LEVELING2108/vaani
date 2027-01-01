"""Scores for a ranked list, given which of its results are right."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import log2

import numpy as np

RESAMPLES = 5_000


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


def hit(right: Sequence[bool], k: int) -> float:
    """1 if a right result is among the first k. One is enough to answer the question."""
    return float(any(right[:k]))


def reciprocal_rank(right: Sequence[bool]) -> float:
    """1 if the first result is right, 1/2 if the second is the first right one, and so on."""
    return next((1 / rank for rank, good in enumerate(right, start=1) if good), 0.0)


def ndcg(right: Sequence[bool], total_right: int, k: int) -> float:
    """How close the order is to the best one, where every right result comes first."""
    gain = sum(1 / log2(rank + 1) for rank, good in enumerate(right[:k], start=1) if good)
    best = sum(1 / log2(rank + 1) for rank in range(1, min(total_right, k) + 1))
    return gain / best


def confidence_interval(values: Sequence[float], seed: int = 0) -> Interval:
    """Mean and the range it would fall in 95 times out of 100 with other questions.

    Each value must stand on its own. The same question in three languages does not, so
    average those first.
    """
    numbers = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(len(numbers), size=(RESAMPLES, len(numbers)))
    low, high = np.percentile(numbers[picks].mean(axis=1), [2.5, 97.5])
    return Interval(float(numbers.mean()), float(low), float(high))


def share_interval(values: Sequence[float]) -> Interval:
    """The same for shares between 0 and 1, also when every answer passes or every one fails.

    Drawing again from equal values always gives the same mean, as if 5 out of 5 were certain,
    so those cases get the exact (Clopper-Pearson) interval.
    """
    bound = float(0.025 ** (1 / len(values)))
    if all(value == 1 for value in values):
        return Interval(1.0, bound, 1.0)
    if all(value == 0 for value in values):
        return Interval(0.0, 0.0, 1 - bound)
    return confidence_interval(values)
