"""Unit tests for per-task offset optimization, probes, and source comparison."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp, softmax

from src.analysis.offsets import (
    compare_calibration_sources,
    evaluate_logits,
    fit_group_offsets_newton,
    fit_last_task_offset,
    fit_per_task_offsets,
    linear_task_order_control,
    random_partition_control,
    shared_within_correct_decomposition,
    small_sample_offset_resampling,
)


def _synthetic_logits(seed: int = 0, n_per_class: int = 10, n_tasks: int = 4, per_task: int = 5):
    rng = np.random.default_rng(seed)
    n_classes = n_tasks * per_task
    labels = np.repeat(np.arange(n_classes), n_per_class)
    logits = rng.normal(0.0, 1.0, size=(len(labels), n_classes))
    logits[np.arange(len(labels)), labels] += 3.0
    # Inject a strong recency bias on later tasks.
    task_of_class = np.arange(n_classes) // per_task
    logits += task_of_class * 1.2
    return logits, labels


def test_lbfgs_and_newton_offsets_agree_and_preserve_within_task_acc() -> None:
    n_tasks, per_task = 4, 5
    logits, labels = _synthetic_logits(seed=7, n_per_class=20, n_tasks=n_tasks, per_task=per_task)
    task_of_class = np.arange(n_tasks * per_task) // per_task

    b_lbfgs = fit_per_task_offsets(logits, labels, n_tasks=n_tasks)
    assert math.isclose(b_lbfgs[0], 0.0, abs_tol=1e-12)

    agg = np.column_stack(
        [logsumexp(logits[:, task_of_class == k], axis=1) for k in range(n_tasks)]
    )
    prior = np.full(n_tasks, 1.0 / n_tasks)
    b_newton = fit_group_offsets_newton(agg, prior)
    assert np.allclose(b_lbfgs, b_newton, atol=1e-4)

    # First-order optimality: mean predicted task mass equals task frequency.
    probs = softmax(agg + b_lbfgs, axis=1).mean(axis=0)
    assert np.allclose(probs, prior, atol=1e-5)

    # Within-task accuracy W is strictly invariant to per-task additive offsets.
    raw = evaluate_logits(logits, labels, n_tasks=n_tasks)
    adj = evaluate_logits(logits + b_lbfgs[task_of_class], labels, n_tasks=n_tasks)
    assert math.isclose(raw["W"], adj["W"], abs_tol=1e-12)
    assert adj["A"] >= raw["A"]

    # Last-task offset modifies only the last task entry.
    b_last = fit_last_task_offset(logits, labels, n_tasks=n_tasks)
    assert np.allclose(b_last[:-1], 0.0)


def test_shared_decomposition_exact_additivity() -> None:
    n_tasks, per_task = 4, 5
    zu, y = _synthetic_logits(seed=1, n_per_class=10, n_tasks=n_tasks, per_task=per_task)
    zm, _ = _synthetic_logits(seed=2, n_per_class=10, n_tasks=n_tasks, per_task=per_task)
    decomp = shared_within_correct_decomposition(zu, zm, y, n_tasks=n_tasks)

    diff = evaluate_logits(zm, y, n_tasks=n_tasks)["A"] - evaluate_logits(zu, y, n_tasks=n_tasks)["A"]
    assert math.isclose(decomp["shared_pp"] + decomp["other_pp"], diff, abs_tol=1e-9)
    assert math.isclose(
        decomp["old_to_other_old_pp"] + decomp["old_to_new_pp"] + decomp["new_to_old_pp"],
        decomp["shared_pp"],
        abs_tol=1e-9,
    )


def test_random_partition_control_and_source_comparison() -> None:
    z, y = _synthetic_logits(seed=10, n_per_class=10, n_tasks=4, per_task=5)
    cz, cy = _synthetic_logits(seed=11, n_per_class=10, n_tasks=4, per_task=5)
    res_a = random_partition_control(z, y, cz, cy, order_id=1, n_tasks=4, repeats=10)
    res_b = random_partition_control(z, y, cz, cy, order_id=1, n_tasks=4, repeats=10)
    assert res_a == res_b

    # Construct a memorized buffer whose logits have no recency bias (all confident).
    rng = np.random.default_rng(12)
    buf_z = rng.normal(0.0, 0.2, size=cz.shape)
    buf_z[np.arange(len(cy)), cy] += 10.0
    src = compare_calibration_sources(z, y, buf_z, cy, cz, cy, n_tasks=4)
    assert src["matched"] > src["buffer"]
    assert math.isclose(src["matched_minus_buffer"], src["matched"] - src["buffer"], abs_tol=1e-9)


def test_small_sample_and_linear_order_controls_deterministic() -> None:
    n_tasks, per_task = 10, 4
    z, y = _synthetic_logits(seed=21, n_per_class=5, n_tasks=n_tasks, per_task=per_task)
    cz, cy = _synthetic_logits(seed=22, n_per_class=50, n_tasks=n_tasks, per_task=per_task)

    s1 = small_sample_offset_resampling(z, y, cz, cy, order_id=8, n_tasks=n_tasks, repeats=5)
    s2 = small_sample_offset_resampling(z, y, cz, cy, order_id=8, n_tasks=n_tasks, repeats=5)
    assert s1 == s2
    assert set(s1) == {"class", "task", "random"}

    l1 = linear_task_order_control(z, y, cz, cy, n_tasks=n_tasks, n_permutations=5)
    l2 = linear_task_order_control(z, y, cz, cy, n_tasks=n_tasks, n_permutations=5)
    assert l1 == l2
    assert set(l1) == {"last", "shuffled", "trend", "all"}
    assert all(0.0 <= v <= 100.0 for v in l1.values())
