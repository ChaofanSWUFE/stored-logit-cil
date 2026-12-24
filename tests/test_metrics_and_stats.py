"""Unit tests for trajectory metrics, four-outcome shares, and paired statistics."""

from __future__ import annotations

import math

from src.analysis.stats import exact_sign_flip_p, holm_adjust, paired_summary
from src.metrics import compute_fourway_outcomes, compute_trajectory_metrics


def test_trajectory_metrics_exact_values() -> None:
    # 3 tasks with known accuracies.
    acc_matrix = [
        [0.9, 0.0, 0.0],
        [0.7, 0.8, 0.0],
        [0.5, 0.6, 0.7],
    ]
    out = compute_trajectory_metrics(acc_matrix)
    assert math.isclose(out["faa"], 0.6, abs_tol=1e-9)
    assert math.isclose(out["aia_time"], (0.9 + 0.75 + 0.6) / 3.0, abs_tol=1e-9)
    assert math.isclose(out["acquisition"], (0.9 + 0.8 + 0.7) / 3.0, abs_tol=1e-9)
    assert math.isclose(out["af"], (0.4 + 0.2) / 2.0, abs_tol=1e-9)
    assert math.isclose(out["final_old_accuracy"], 0.55, abs_tol=1e-9)
    assert math.isclose(out["final_new_accuracy"], 0.7, abs_tol=1e-9)


def test_fourway_outcomes_sum_to_one() -> None:
    out = compute_fourway_outcomes(all_class_acc=0.47, within_task_acc=0.94, task_pred_acc=0.51)
    total = (
        out["both_correct"]
        + out["wrong_task_only"]
        + out["wrong_class_only"]
        + out["both_wrong"]
    )
    assert math.isclose(total, 1.0, abs_tol=1e-9)
    assert math.isclose(out["wrong_task_only"], 0.47, abs_tol=1e-9)
    assert math.isclose(out["wrong_class_only"], 0.04, abs_tol=1e-9)
    assert math.isclose(out["both_wrong"], 0.02, abs_tol=1e-9)
    assert math.isclose(out["competition_ratio"], 0.5, abs_tol=1e-9)


def test_exact_sign_flip_and_holm_adjustment() -> None:
    p5 = exact_sign_flip_p([1.0, 2.0, 3.0, 4.0, 5.0])
    p7 = exact_sign_flip_p([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert math.isclose(p5, 2.0 / 32.0, abs_tol=1e-12)
    assert math.isclose(p7, 2.0 / 128.0, abs_tol=1e-12)
    assert holm_adjust([p7, p7]) == [p7 * 2.0, p7 * 2.0]

    summary = paired_summary([0.1, 0.2, 0.3, 0.4, 0.5], scale=100.0)
    assert summary["n"] == 5
    assert summary["n_pos"] == 5
    assert math.isclose(float(summary["mean"]), 30.0, abs_tol=1e-9)
    ci = summary["ci95"]
    assert isinstance(ci, list) and ci[0] < 30.0 < ci[1]
