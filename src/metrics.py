"""Trajectory metrics, four-outcome error decomposition, and evaluation routines."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_trajectory_metrics(accuracy_matrix: list[list[float]]) -> dict[str, float]:
    """Compute FAA, AIA_time, AF, acquisition, old-task, and new-task accuracies.

    Follows Eq. (4) of the paper, where ``accuracy_matrix[t][k]`` is the all-class
    accuracy on task ``k`` after training on task ``t`` (0-indexed, values in [0, 1]).
    """
    n_tasks = len(accuracy_matrix)
    if n_tasks == 0:
        raise ValueError("accuracy_matrix must be non-empty.")

    aia_curve: list[float] = []
    for t, row in enumerate(accuracy_matrix):
        if len(row) != n_tasks:
            raise ValueError("accuracy_matrix must be square.")
        aia_curve.append(sum(row[: t + 1]) / float(t + 1))

    faa = aia_curve[-1]
    aia_time = sum(aia_curve) / float(n_tasks)
    acquisition = sum(accuracy_matrix[t][t] for t in range(n_tasks)) / float(n_tasks)
    final_new = float(accuracy_matrix[-1][-1])

    if n_tasks == 1:
        af = 0.0
        final_old = 0.0
    else:
        forgetting = [
            max(accuracy_matrix[j][k] for j in range(k, n_tasks))
            - accuracy_matrix[-1][k]
            for k in range(n_tasks - 1)
        ]
        af = sum(max(0.0, v) for v in forgetting) / float(n_tasks - 1)
        final_old = sum(accuracy_matrix[-1][:-1]) / float(n_tasks - 1)

    return {
        "faa": float(faa),
        "aia_time": float(aia_time),
        "af": float(af),
        "acquisition": float(acquisition),
        "final_old_accuracy": float(final_old),
        "final_new_accuracy": float(final_new),
    }


def compute_fourway_outcomes(
    all_class_acc: float,
    within_task_acc: float,
    task_pred_acc: float,
) -> dict[str, float]:
    """Decompose predictions into the four disjoint outcomes of Eq. (5).

    Values are fractions in [0, 1] satisfying:
    ``A + G + (T_pred - A) + (1 - T_pred - G) == 1``.
    """
    gap = within_task_acc - all_class_acc
    wrong_class_only = task_pred_acc - all_class_acc
    wrong_both = 1.0 - task_pred_acc - gap
    total = all_class_acc + gap + wrong_class_only + wrong_both
    if not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ValueError(f"Four-outcome shares must sum to 1.0, got {total}.")
    e_comp = gap / within_task_acc if within_task_acc > 0.0 else 0.0
    return {
        "both_correct": float(all_class_acc),
        "wrong_task_only": float(gap),
        "wrong_class_only": float(wrong_class_only),
        "both_wrong": float(wrong_both),
        "task_prediction": float(task_pred_acc),
        "competition_ratio": float(e_comp),
    }


def evaluate_seen_tasks(
    model: nn.Module,
    test_stream: Any,
    task_ids: list[int],
    task_classes_by_id: dict[int, list[int]],
    class_to_task: dict[int, int],
    seen_classes: list[int],
    device: torch.device,
    *,
    batch_size: int = 64,
    num_workers: int = 4,
) -> dict[str, Any]:
    """Evaluate all seen tasks in one ``no_grad`` pass.

    Returns unweighted per-task all-class accuracies (whose mean equals ``aia``/``FAA``)
    along with sample-weighted ``seen_class_accuracy``, ``within_task_accuracy`` (W),
    ``task_prediction_accuracy`` (T_pred), and ``oracle_gap`` (G = W - A).
    """
    was_training = model.training
    model.eval()

    seen_tensor = torch.tensor(seen_classes, dtype=torch.long, device=device)
    max_class = int(seen_tensor.max().item()) + 1
    class_to_task_lut = torch.full((max_class,), -1, dtype=torch.long, device=device)
    for class_id, tid in class_to_task.items():
        if class_id < max_class:
            class_to_task_lut[class_id] = int(tid)

    per_task_accs: list[float] = []
    total_samples = 0
    total_seen_correct = 0
    total_within_correct = 0
    total_task_correct = 0

    pin_memory = device.type == "cuda"
    with torch.no_grad():
        for tid in task_ids:
            loader = DataLoader(
                test_stream[tid].dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            task_classes = task_classes_by_id[tid]
            task_class_tensor = torch.tensor(task_classes, dtype=torch.long, device=device)
            task_full_correct = 0
            task_seen_correct = 0
            task_within = 0
            task_pred_ok = 0
            task_total = 0
            for batch in loader:
                x = batch[0].to(device, non_blocking=True)
                y = batch[1].to(device, non_blocking=True)
                logits = model(x)

                # Full-head prediction across all C outputs (matches main training metrics).
                pred_full = logits.argmax(dim=-1)
                task_full_correct += int((pred_full == y).sum().item())

                # Seen-class prediction (without task identity) for W/G/T_pred diagnostics.
                seen_logits = logits.index_select(1, seen_tensor)
                pred_seen_global = seen_tensor[seen_logits.argmax(dim=-1)]
                task_seen_correct += int((pred_seen_global == y).sum().item())
                pred_task = class_to_task_lut[pred_seen_global]
                task_pred_ok += int((pred_task == tid).sum().item())

                # Within-task prediction (evaluation-only diagnostic).
                within_logits = logits.index_select(1, task_class_tensor)
                pred_within_global = task_class_tensor[within_logits.argmax(dim=-1)]
                task_within += int((pred_within_global == y).sum().item())

                task_total += int(y.size(0))

            per_task_accs.append(task_full_correct / max(task_total, 1))
            total_samples += task_total
            total_seen_correct += task_seen_correct
            total_within_correct += task_within
            total_task_correct += task_pred_ok

    if was_training:
        model.train()

    denom = max(total_samples, 1)
    seen_acc = total_seen_correct / denom
    within_acc = total_within_correct / denom
    task_pred_acc = total_task_correct / denom
    return {
        "task_accuracies": per_task_accs,
        "aia": sum(per_task_accs) / max(len(per_task_accs), 1),
        "seen_class_accuracy": seen_acc,
        "within_task_accuracy": within_acc,
        "task_prediction_accuracy": task_pred_acc,
        "oracle_gap": within_acc - seen_acc,
    }
