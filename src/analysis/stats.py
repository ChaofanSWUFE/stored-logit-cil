"""Statistical summary utilities for paired continual-learning comparisons."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from statistics import fmean, stdev

from scipy.stats import t as student_t


def exact_sign_flip_p(deltas: Sequence[float]) -> float:
    """Compute the two-sided exact paired sign-flip permutation p-value."""
    values = tuple(float(v) for v in deltas)
    if not values:
        raise ValueError("deltas must be non-empty.")
    observed = abs(sum(values))
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        if abs(sum(s * v for s, v in zip(signs, values, strict=True))) >= observed:
            extreme += 1
    return extreme / float(2 ** len(values))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Holm step-down multiplicity correction to a sequence of p-values."""
    n = len(p_values)
    ranked = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * n
    running = 0.0
    for rank, (orig_idx, pval) in enumerate(ranked):
        running = max(running, min(1.0, (n - rank) * float(pval)))
        adjusted[orig_idx] = running
    return adjusted


def leave_one_out_means(values: Sequence[float]) -> list[float]:
    """Compute leave-one-unit-out means."""
    vals = tuple(float(v) for v in values)
    if len(vals) < 2:
        raise ValueError("Leave-one-out requires at least two values.")
    return [fmean(vals[:i] + vals[i + 1 :]) for i in range(len(vals))]


def paired_summary(
    deltas: Sequence[float],
    *,
    scale: float = 1.0,
) -> dict[str, object]:
    """Summarize paired differences with mean, 95% Student-t CI, and positive count.

    Args:
        deltas: Paired differences (one per independent unit).
        scale: Multiplicative factor (e.g., ``100.0`` to convert fractions to pp).
    """
    vals = [float(v) * scale for v in deltas]
    n = len(vals)
    if n == 0:
        raise ValueError("deltas must be non-empty.")
    mean = fmean(vals)
    out: dict[str, object] = {
        "n": n,
        "mean": mean,
        "n_pos": sum(v > 0.0 for v in vals),
        "n_neg": sum(v < 0.0 for v in vals),
        "values": vals,
    }
    if n >= 2:
        half = float(student_t.ppf(0.975, df=n - 1)) * stdev(vals) / math.sqrt(n)
        out["ci95"] = [mean - half, mean + half]
    if 2 <= n <= 16:
        out["exact_sign_flip_p"] = exact_sign_flip_p(vals)
    return out
