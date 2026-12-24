"""Post-training per-task offset solver and competition/partition diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax

from src.analysis.stats import paired_summary
from src.generate_configs import IN100_OFFSET_PAIRS, PIPELINES

SMALL_SAMPLE_SEED = 20261223


def fit_per_task_offsets(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    n_tasks: int = 10,
) -> np.ndarray:
    """Fit one additive offset per task (task 0 fixed at 0) by minimizing calibration CE.

    Solves the smooth convex objective in Eq. (6) using L-BFGS-B.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_classes = z.shape[1]
    per_task = n_classes // n_tasks
    task_of_class = np.arange(n_classes) // per_task
    onehot = np.eye(n_tasks, dtype=np.float64)[y // per_task]
    idx = np.arange(len(y))

    def objective(free: np.ndarray) -> tuple[float, np.ndarray]:
        offsets = np.concatenate(([0.0], free))
        logp = log_softmax(z + offsets[task_of_class], axis=1)
        loss = -float(logp[idx, y].mean())
        task_prob = np.exp(logp).reshape(len(y), n_tasks, per_task).sum(axis=2)
        grad = (task_prob - onehot).mean(axis=0)[1:]
        return loss, grad

    result = minimize(objective, np.zeros(n_tasks - 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Per-task offset optimization failed: {result.message}")
    return np.concatenate(([0.0], result.x))


def fit_group_offsets_newton(
    group_logits: np.ndarray,
    prior: np.ndarray,
    *,
    max_iter: int = 80,
    tol: float = 1e-10,
) -> np.ndarray:
    """Solve the first-order optimality condition for group offsets via Newton's method.

    Enforces ``mean_x P(group g | x) == prior[g]`` with ``b[0] == 0``.
    """
    g_logits = np.asarray(group_logits, dtype=np.float64)
    target = np.asarray(prior, dtype=np.float64)
    b = np.zeros(target.size, dtype=np.float64)
    for _ in range(max_iter):
        p = softmax(g_logits + b, axis=1)
        grad = p.mean(axis=0) - target
        if np.max(np.abs(grad)) < tol:
            return b
        mean_p = p.mean(axis=0)
        hess = np.diag(mean_p) - (p.T @ p) / float(len(p))
        step = np.linalg.solve(hess[1:, 1:], grad[1:])
        b[1:] -= step / max(1.0, float(np.max(np.abs(step))) / 2.0)
    raise RuntimeError("Newton group-offset solver failed to converge.")


def fit_offsets_for_partition(
    logits: np.ndarray,
    labels: np.ndarray,
    group_of_class: np.ndarray,
) -> np.ndarray:
    """Fit additive group offsets for an arbitrary class-to-group partition."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    group = np.asarray(group_of_class, dtype=np.int64)
    n_groups = int(group.max()) + 1
    agg = np.column_stack([logsumexp(z[:, group == g], axis=1) for g in range(n_groups)])
    freq = np.bincount(group[y], minlength=n_groups) / float(len(y))
    return fit_group_offsets_newton(agg, freq)[group]


def fit_last_task_offset(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    n_tasks: int = 10,
) -> np.ndarray:
    """Fit a single additive offset for the most recent task only (post hoc control)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_classes = z.shape[1]
    per_task = n_classes // n_tasks
    last_mask = (np.arange(n_classes) // per_task) == (n_tasks - 1)
    is_last = ((y // per_task) == (n_tasks - 1)).astype(np.float64)
    idx = np.arange(len(y))

    def objective(free: np.ndarray) -> tuple[float, np.ndarray]:
        shift = np.zeros(n_classes, dtype=np.float64)
        shift[last_mask] = free[0]
        logp = log_softmax(z + shift, axis=1)
        loss = -float(logp[idx, y].mean())
        p_last = np.exp(logp)[:, last_mask].sum(axis=1)
        grad = np.array([(p_last - is_last).mean()], dtype=np.float64)
        return loss, grad

    result = minimize(objective, np.zeros(1, dtype=np.float64), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Last-task offset optimization failed: {result.message}")
    offsets = np.zeros(n_tasks, dtype=np.float64)
    offsets[-1] = float(result.x[0])
    return offsets


def evaluate_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    n_tasks: int = 10,
) -> dict[str, float]:
    """Compute A, W, G, T_pred, and directional task errors in percentage points."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    per_task = z.shape[1] // n_tasks
    task = y // per_task
    pred = z.argmax(axis=1)
    block = z.reshape(len(y), n_tasks, per_task)[np.arange(len(y)), task]
    a = float((pred == y).mean() * 100.0)
    w = float((block.argmax(axis=1) + task * per_task == y).mean() * 100.0)
    pred_task = pred // per_task
    return {
        "A": a,
        "W": w,
        "G": w - a,
        "T": float((pred_task == task).mean() * 100.0),
        "old_to_newer": float((pred_task > task).mean() * 100.0),
        "new_to_older": float((pred_task < task).mean() * 100.0),
    }


def shared_within_correct_decomposition(
    logits_u: np.ndarray,
    logits_m: np.ndarray,
    labels: np.ndarray,
    *,
    n_tasks: int = 10,
) -> dict[str, float]:
    """Decompose M - U into images both arms classify correctly within task vs remaining images."""
    zu = np.asarray(logits_u, dtype=np.float64)
    zm = np.asarray(logits_m, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    per_task = zu.shape[1] // n_tasks
    task = y // per_task
    idx = np.arange(len(y))
    within_u = zu.reshape(-1, n_tasks, per_task)[idx, task].argmax(axis=1) == (y % per_task)
    within_m = zm.reshape(-1, n_tasks, per_task)[idx, task].argmax(axis=1) == (y % per_task)
    both = within_u & within_m

    pred_u = zu.argmax(axis=1)
    pred_m = zm.argmax(axis=1)
    ok_u = pred_u == y
    ok_m = pred_m == y
    diff = ok_m.astype(np.float64) - ok_u.astype(np.float64)

    old = task < (n_tasks - 1)
    last_task = n_tasks - 1

    def lost_to_old(pred: np.ndarray) -> np.ndarray:
        pt = pred // per_task
        return old & (pt < last_task) & (pt != task)

    def lost_to_new(pred: np.ndarray) -> np.ndarray:
        return old & ((pred // per_task) == last_task)

    shared_pp = float(100.0 * (diff * both).mean())
    other_pp = float(100.0 * (diff * ~both).mean())
    old_to_other_old_pp = float(
        100.0 * ((both & lost_to_old(pred_u)).mean() - (both & lost_to_old(pred_m)).mean())
    )
    old_to_new_pp = float(
        100.0 * ((both & lost_to_new(pred_u)).mean() - (both & lost_to_new(pred_m)).mean())
    )
    new_to_old_pp = float(100.0 * (diff * both * ~old).mean())
    return {
        "shared_rate": float(100.0 * both.mean()),
        "shared_pp": shared_pp,
        "other_pp": other_pp,
        "shared_acc_diff": float(100.0 * diff[both].mean()) if both.any() else 0.0,
        "old_to_other_old_pp": old_to_other_old_pp,
        "old_to_new_pp": old_to_new_pp,
        "new_to_old_pp": new_to_old_pp,
    }


def random_partition_control(
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    calib_logits: np.ndarray,
    calib_labels: np.ndarray,
    *,
    order_id: int,
    n_tasks: int = 10,
    repeats: int = 100,
    seed: int = SMALL_SAMPLE_SEED,
) -> dict[str, float]:
    """Compare true task grouping against random 10-group partitions with 9 free offsets."""
    z = np.asarray(test_logits, dtype=np.float64)
    y = np.asarray(test_labels, dtype=np.int64)
    cz = np.asarray(calib_logits, dtype=np.float64)
    cy = np.asarray(calib_labels, dtype=np.int64)
    n_classes = z.shape[1]
    per_task = n_classes // n_tasks
    true_group = np.arange(n_classes) // per_task

    # Shift each calibration image by a constant for numerical stability.
    prob = np.exp(cz - cz.max(axis=1, keepdims=True))
    onehot = np.eye(n_tasks, dtype=np.float64)
    prior = np.bincount(cy // per_task, minlength=n_tasks) / float(len(cy))

    def eval_group(group: np.ndarray) -> float:
        mass = np.log(prob @ onehot[group])
        b = fit_group_offsets_newton(mass, prior)[group]
        return float(100.0 * np.mean((z + b).argmax(axis=1) == y))

    rng = np.random.default_rng(seed + 1000 + order_id)
    rand_scores = [eval_group(rng.permutation(true_group)) for _ in range(repeats)]
    rng = np.random.default_rng(seed + 1000 + order_id)
    # Match the exact draw sequence: first generate all full permutations, then fix_last.
    _ = [rng.permutation(true_group) for _ in range(repeats)]
    n_old_classes = (n_tasks - 1) * per_task
    fix_last_scores = [
        eval_group(np.r_[rng.permutation(true_group[:n_old_classes]), true_group[n_old_classes:]])
        for _ in range(repeats)
    ]
    return {
        "true": eval_group(true_group),
        "random": float(np.mean(rand_scores)),
        "fix_last": float(np.mean(fix_last_scores)),
    }


def compare_calibration_sources(
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    buffer_logits: np.ndarray,
    buffer_labels: np.ndarray,
    matched_logits: np.ndarray,
    matched_labels: np.ndarray,
    *,
    n_tasks: int = 10,
) -> dict[str, float]:
    """Compare test accuracy after fitting per-task offsets on buffer vs matched images."""
    n_classes = test_logits.shape[1]
    per_task = n_classes // n_tasks
    task_of_class = np.arange(n_classes) // per_task
    raw_acc = evaluate_logits(test_logits, test_labels, n_tasks=n_tasks)["A"]
    b_buf = fit_per_task_offsets(buffer_logits, buffer_labels, n_tasks=n_tasks)
    b_mat = fit_per_task_offsets(matched_logits, matched_labels, n_tasks=n_tasks)
    buf_acc = evaluate_logits(test_logits + b_buf[task_of_class], test_labels, n_tasks=n_tasks)["A"]
    mat_acc = evaluate_logits(test_logits + b_mat[task_of_class], test_labels, n_tasks=n_tasks)["A"]
    return {
        "raw": raw_acc,
        "buffer": buf_acc,
        "matched": mat_acc,
        "matched_minus_buffer": mat_acc - buf_acc,
    }


def _subset_calibrated_accuracy(
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    calib_logits: np.ndarray,
    calib_labels: np.ndarray,
    draws: list[np.ndarray],
    *,
    n_tasks: int,
) -> list[float]:
    """Evaluate per-task offsets on each drawn calibration subset (accuracy in %)."""
    z = np.asarray(test_logits, dtype=np.float64).reshape(-1, n_tasks, test_logits.shape[1] // n_tasks)
    y = np.asarray(test_labels, dtype=np.int64)
    cz = np.asarray(calib_logits, dtype=np.float64)
    cy = np.asarray(calib_labels, dtype=np.int64)
    per_task = z.shape[2]
    scores = logsumexp(cz.reshape(-1, n_tasks, per_task), axis=2)
    top = z.max(axis=2)
    within = z[np.arange(len(y)), y // per_task].argmax(axis=1) == (y % per_task)

    accs: list[float] = []
    for r in draws:
        counts = np.bincount(cy[r] // per_task, minlength=n_tasks)
        keep = counts > 0
        b = np.full(n_tasks, -np.inf)
        b[keep] = fit_group_offsets_newton(scores[r][:, keep], counts[keep] / len(r))
        accs.append(float(100.0 * np.mean(within & ((top + b).argmax(axis=1) == y // per_task))))
    return accs


def small_sample_offset_resampling(
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    calib_logits: np.ndarray,
    calib_labels: np.ndarray,
    *,
    order_id: int,
    n_tasks: int = 10,
    repeats: int = 200,
    seed: int = SMALL_SAMPLE_SEED,
) -> dict[str, float]:
    """Table S23 Panel A: fit offsets on 100-image subsets of the held-out pool.

    Three strategies are compared with ``repeats`` draws each (shared RNG stream
    ``default_rng(seed + order_id)`` in class -> task -> random draw order):
      - ``class``: one image per class (``n_classes`` images);
      - ``task``: equal count per task (``n_classes`` images in total);
      - ``random``: uniform random draw without replacement of ``n_classes`` images.
    """
    cy = np.asarray(calib_labels, dtype=np.int64)
    n_classes = test_logits.shape[1]
    per_task = n_classes // n_tasks
    ids = [np.flatnonzero(cy == c) for c in range(n_classes)]
    sizes = {len(ix) for ix in ids}
    if len(sizes) != 1:
        raise ValueError("small_sample_offset_resampling requires equal calibration counts per class.")
    per_class_pool = next(iter(sizes))

    rng = np.random.default_rng(seed + order_id)
    cols = np.arange(n_classes)
    id_matrix = np.stack(ids)
    by_class = np.stack([id_matrix[cols, rng.integers(per_class_pool, size=n_classes)] for _ in range(repeats)])
    by_task = np.stack(
        [
            np.concatenate([rng.choice(g, per_task, replace=False) for g in id_matrix.reshape(n_tasks, -1)])
            for _ in range(repeats)
        ]
    )
    rand_draws = np.stack([rng.choice(len(cy), n_classes, replace=False) for _ in range(repeats)])

    out: dict[str, float] = {}
    for name, draws in (("class", by_class), ("task", by_task), ("random", rand_draws)):
        vals = _subset_calibrated_accuracy(
            test_logits, test_labels, calib_logits, calib_labels, list(draws), n_tasks=n_tasks
        )
        out[name] = float(np.mean(vals))
    return out


def _solve_linear_order_offsets(logmass: np.ndarray, rank: np.ndarray) -> np.ndarray:
    """Fit two-parameter offsets: one linear slope over the first n_tasks-1 tasks and one last-task intercept."""
    n_groups = logmass.shape[1]
    n_old = n_groups - 1
    x = np.zeros((n_groups, 2), dtype=np.float64)
    x[:n_old, 0] = rank - (n_old - 1) / 2.0
    x[n_old, 1] = 1.0
    prior = np.full(n_groups, 1.0 / n_groups, dtype=np.float64)
    theta = np.zeros(2, dtype=np.float64)
    for _ in range(80):
        b = x @ theta
        p = softmax(logmass + b, axis=1)
        grad = (p.mean(axis=0) - prior) @ x
        if np.max(np.abs(grad)) < 1e-9:
            return b
        mean_p = p.mean(axis=0)
        hess = x.T @ (np.diag(mean_p) - (p.T @ p) / float(len(p))) @ x
        step = np.linalg.solve(hess, grad)
        theta -= step / max(1.0, float(np.max(np.abs(x @ step))) / 2.0)
    raise RuntimeError("Linear task-order offset solver failed to converge.")


def linear_task_order_control(
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    calib_logits: np.ndarray,
    calib_labels: np.ndarray,
    *,
    n_tasks: int = 10,
    n_permutations: int = 50,
    seed: int = SMALL_SAMPLE_SEED,
) -> dict[str, float]:
    """Table S23 Panel B: last-task, permuted linear, arrival-order linear, and per-task offsets."""
    cz = np.asarray(calib_logits, dtype=np.float64)
    cy = np.asarray(calib_labels, dtype=np.int64)
    z = np.asarray(test_logits, dtype=np.float64)
    y = np.asarray(test_labels, dtype=np.int64)
    per_task = z.shape[1] // n_tasks
    task_of_class = np.arange(n_tasks * per_task) // per_task

    logmass = logsumexp(cz.reshape(-1, n_tasks, per_task), axis=2)
    rng = np.random.default_rng(seed)
    ranks = [np.arange(n_tasks - 1)] + [rng.permutation(n_tasks - 1) for _ in range(n_permutations)]

    z_blocks = z.reshape(-1, n_tasks, per_task)
    top = z_blocks.max(axis=2)
    within = z_blocks[np.arange(len(y)), y // per_task].argmax(axis=1) == (y % per_task)

    rank_accs: list[float] = []
    for r in ranks:
        b = _solve_linear_order_offsets(logmass, r)
        rank_accs.append(float(100.0 * np.mean(within & ((top + b).argmax(axis=1) == y // per_task))))

    b_last = fit_last_task_offset(cz, cy, n_tasks=n_tasks)
    b_all = fit_per_task_offsets(cz, cy, n_tasks=n_tasks)
    return {
        "last": evaluate_logits(z + b_last[task_of_class], y, n_tasks=n_tasks)["A"],
        "shuffled": float(np.mean(rank_accs[1:])),
        "trend": rank_accs[0],
        "all": evaluate_logits(z + b_all[task_of_class], y, n_tasks=n_tasks)["A"],
    }


def _eval_npz(npz_path: Path, *, n_tasks: int = 10) -> dict[str, Any]:
    with np.load(npz_path) as data:
        test = data["test_logits"].astype(np.float64)
        y = data["test_labels"].astype(np.int64)
        calib = data["calib_logits"].astype(np.float64)
        cy = data["calib_labels"].astype(np.int64)
    n_classes = test.shape[1]
    per_task = n_classes // n_tasks
    task_of_class = np.arange(n_classes) // per_task

    out: dict[str, Any] = {
        "raw": evaluate_logits(test, y, n_tasks=n_tasks),
        "_logits": {"raw": test},
        "_labels": y,
        "_calib_logits": calib,
        "_calib_labels": cy,
    }
    b_last = fit_last_task_offset(calib, cy, n_tasks=n_tasks)
    z_last = test + b_last[task_of_class]
    out["last50"] = evaluate_logits(z_last, y, n_tasks=n_tasks)
    out["_logits"]["last50"] = z_last

    for per_class in (50, 20):
        keep = np.concatenate([np.flatnonzero(cy == c)[:per_class] for c in range(n_classes)])
        b = fit_per_task_offsets(calib[keep], cy[keep], n_tasks=n_tasks)
        z_adj = test + b[task_of_class]
        out[f"offset{per_class}"] = evaluate_logits(z_adj, y, n_tasks=n_tasks)
        out["_logits"][f"offset{per_class}"] = z_adj
    return out


def _resolve_run_dir(runs_dir: Path, order_id: int, seed: int, pipe: str, arm: str) -> Path:
    return runs_dir / f"offset_in100_o{order_id}_s{seed}_{pipe}_{arm}"


def analyze_offset_suite(
    runs_dir: Path,
    *,
    orders: list[int] | None = None,
    include_probes: bool = False,
) -> dict[str, Any]:
    """Run the full held-out offset evaluation and optional Table 6 / S13 / S23 probes."""
    selected_pairs = [
        (oid, seed) for oid, seed in IN100_OFFSET_PAIRS if not orders or oid in orders
    ]
    report: dict[str, Any] = {
        "contrasts": {},
        "shared_probe": {},
        "partition_probe": {},
        "small_sample_resampling": {},
        "linear_order_control": {},
    }
    stages = ("raw", "last50", "offset50", "offset20")
    contrasts = (("m", "u"), ("sf", "u"), ("m", "sf"))
    missing_runs: list[str] = []

    for pipe in PIPELINES:
        pair_data: dict[int, dict[str, dict[str, Any]]] = {}
        for oid, seed in selected_pairs:
            arms_done: dict[str, dict[str, Any]] = {}
            for arm in ("u", "m", "sf"):
                run_dir = _resolve_run_dir(runs_dir, oid, seed, pipe, arm)
                npz = run_dir / "final_logits.npz"
                if npz.is_file():
                    arms_done[arm] = _eval_npz(npz)
                else:
                    missing_runs.append(run_dir.name)
            if arms_done:
                pair_data[oid] = arms_done

        for stage in stages:
            for left, right in contrasts:
                both = [
                    pair_data[oid]
                    for oid in sorted(pair_data)
                    if left in pair_data[oid] and right in pair_data[oid]
                ]
                if not both:
                    continue
                key = f"{pipe}|{stage}|{left}-{right}"
                report["contrasts"][key] = {
                    metric: paired_summary([p[left][stage][metric] - p[right][stage][metric] for p in both])
                    for metric in ("A", "W", "G", "T")
                }

        if include_probes:
            both_oids = [
                oid for oid in sorted(pair_data) if "u" in pair_data[oid] and "m" in pair_data[oid]
            ]
            if both_oids:
                for stage in ("raw", "last50", "offset50"):
                    decomp = [
                        shared_within_correct_decomposition(
                            pair_data[oid]["u"]["_logits"][stage],
                            pair_data[oid]["m"]["_logits"][stage],
                            pair_data[oid]["u"]["_labels"],
                        )
                        for oid in both_oids
                    ]
                    report["shared_probe"][f"{pipe}|{stage}"] = {
                        k: paired_summary([d[k] for d in decomp])
                        for k in ("shared_rate", "shared_pp", "other_pp", "shared_acc_diff", "old_to_other_old_pp", "old_to_new_pp", "new_to_old_pp")
                    }
                part_rows: list[dict[str, float]] = []
                for oid in both_oids:
                    pu = random_partition_control(
                        pair_data[oid]["u"]["_logits"]["raw"],
                        pair_data[oid]["u"]["_labels"],
                        pair_data[oid]["u"]["_calib_logits"],
                        pair_data[oid]["u"]["_calib_labels"],
                        order_id=oid,
                    )
                    pm = random_partition_control(
                        pair_data[oid]["m"]["_logits"]["raw"],
                        pair_data[oid]["m"]["_labels"],
                        pair_data[oid]["m"]["_calib_logits"],
                        pair_data[oid]["m"]["_calib_labels"],
                        order_id=oid,
                    )
                    part_rows.append(
                        {
                            "random": pm["random"] - pu["random"],
                            "fix_last": pm["fix_last"] - pu["fix_last"],
                            "true": pm["true"] - pu["true"],
                            "true_minus_fix_last": (pm["true"] - pu["true"]) - (pm["fix_last"] - pu["fix_last"]),
                        }
                    )
                report["partition_probe"][pipe] = {
                    k: paired_summary([r[k] for r in part_rows])
                    for k in ("random", "fix_last", "true", "true_minus_fix_last")
                }

                ss_rows: dict[str, dict[str, list[float]]] = {
                    mode: {"u": [], "m": []} for mode in ("class", "task", "random")
                }
                lin_rows: dict[str, dict[str, list[float]]] = {
                    key: {"u": [], "m": []} for key in ("last", "shuffled", "trend", "all")
                }
                for oid in both_oids:
                    for arm in ("u", "m"):
                        raw = pair_data[oid][arm]["_logits"]["raw"]
                        lbl = pair_data[oid][arm]["_labels"]
                        cz = pair_data[oid][arm]["_calib_logits"]
                        cy = pair_data[oid][arm]["_calib_labels"]
                        ss = small_sample_offset_resampling(
                            raw, lbl, cz, cy, order_id=oid
                        )
                        for mode in ss_rows:
                            ss_rows[mode][arm].append(ss[mode])
                        lc = linear_task_order_control(raw, lbl, cz, cy)
                        for key in lin_rows:
                            lin_rows[key][arm].append(lc[key])
                for mode, vals in ss_rows.items():
                    report["small_sample_resampling"][f"{pipe}|{mode}"] = {
                        "u": float(np.mean(vals["u"])),
                        "m": float(np.mean(vals["m"])),
                        "m-u": paired_summary([m - u for m, u in zip(vals["m"], vals["u"])]),
                    }
                for key, vals in lin_rows.items():
                    report["linear_order_control"][f"{pipe}|{key}"] = {
                        "u": float(np.mean(vals["u"])),
                        "m": float(np.mean(vals["m"])),
                        "m-u": paired_summary([m - u for m, u in zip(vals["m"], vals["u"])]),
                    }
    report["coverage"] = {
        "expected_run_dirs": len(selected_pairs) * len(PIPELINES) * 3,
        "missing_run_dirs": missing_runs,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit post-training per-task offsets and evaluate paired contrasts."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--orders", type=int, nargs="*", default=None)
    parser.add_argument("--include-probes", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = analyze_offset_suite(
        args.runs_dir,
        orders=args.orders,
        include_probes=args.include_probes,
    )
    for key, stats_map in sorted(report["contrasts"].items()):
        a = stats_map["A"]
        ci = a.get("ci95")
        ci_str = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""
        print(f"{key:24s} n={a['n']} dA={a['mean']:+6.2f}{ci_str} ({a['n_pos']}/{a['n']})")
    if args.include_probes:
        for pipe, pdata in sorted(report["partition_probe"].items()):
            diff = pdata["true_minus_fix_last"]
            ci = diff.get("ci95")
            ci_str = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""
            print(
                f"partition|{pipe}: random={pdata['random']['mean']:+.2f} "
                f"fix_last={pdata['fix_last']['mean']:+.2f} "
                f"true={pdata['true']['mean']:+.2f} "
                f"true-fix_last={diff['mean']:+.2f}{ci_str}"
            )
        for key, entry in sorted(report["small_sample_resampling"].items()):
            d = entry["m-u"]
            ci = d.get("ci95")
            ci_str = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""
            print(
                f"small_sample|{key:10s}: {entry['u']:.2f}->{entry['m']:.2f}  "
                f"M-U={d['mean']:+.2f}{ci_str} ({d['n_pos']}/{d['n']})"
            )
        for key, entry in sorted(report["linear_order_control"].items()):
            d = entry["m-u"]
            ci = d.get("ci95")
            ci_str = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""
            print(
                f"order_ctrl|{key:14s}: {entry['u']:.2f}->{entry['m']:.2f}  "
                f"M-U={d['mean']:+.2f}{ci_str}"
            )
    missing = report["coverage"]["missing_run_dirs"]
    if missing:
        print(
            f"WARNING: {len(missing)}/{report['coverage']['expected_run_dirs']} run directories "
            f"missing final_logits.npz (partial pairs excluded; see coverage in JSON)."
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
