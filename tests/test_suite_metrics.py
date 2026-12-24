"""Tests for suite contrast analysis: isolation, coverage, and completeness guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.analysis.suite_metrics import analyze_suite
from src.config import validate_config
from src.generate_configs import generate_suite


def _write_fake_metrics(run_dir: Path, *, faa: float, n_tasks: int = 10) -> None:
    """Write minimal synthetic metrics.jsonl rows for unit-testing aggregation logic."""
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in range(n_tasks):
        rows.append(
            {
                "task_id": t,
                "aia": faa,
                "af": 0.1,
                "current_task_accuracy": 0.8,
                "old_task_accuracy_mean": 0.7,
                "within_task_accuracy": min(1.0, faa + 0.05),
                "task_prediction_accuracy": faa,
            }
        )
    (run_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def _make_metrics_for_suite(configs_dir: Path, runs_dir: Path) -> None:
    for yp in configs_dir.glob("*.yaml"):
        cfg = yaml.safe_load(yp.read_text(encoding="utf-8"))
        meta = cfg.get("metadata") or {}
        suite = meta.get("suite")
        arm = meta.get("arm")
        # Give different suites distinct fake offsets so any key collision is observable.
        if suite == "seen_ce" and arm == "m":
            faa = 0.80
        elif suite == "slow_learner" and arm == "m":
            faa = 0.60
        elif arm in ("u", "klu", "mf_b50", "u_b50"):
            faa = 0.70
        else:
            faa = 0.72
        _write_fake_metrics(runs_dir / cfg["run_id"], faa=faa)


def test_recipes_transfer_isolates_seen_ce_slow_learner_and_kl(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    runs_dir = tmp_path / "runs"
    generate_suite("recipes_transfer", cfg_dir)
    target = cfg_dir / "recipes_transfer"
    _make_metrics_for_suite(target, runs_dir)

    report = analyze_suite(target, runs_dir)
    contrasts = report["contrasts"]

    # Seen-class CE and slow learner must both exist with their own distinct values.
    assert "seen_ce|cifar100|rn|m-u" in contrasts
    assert "slow_learner|cifar100|rn|m-u" in contrasts
    assert contrasts["seen_ce|cifar100|rn|m-u"]["faa"]["mean"] == pytest.approx(10.0)
    assert contrasts["slow_learner|cifar100|rn|m-u"]["faa"]["mean"] == pytest.approx(-10.0)

    # Extended KL contrasts (S union N and norm matching) must be present.
    for suffix in ("klm-klu", "klsn-klu", "klsn-klm", "klm_nm-klm", "klm_nm-klu"):
        assert f"kl|cifar100|rn|{suffix}" in contrasts
    # Checkpoint controls keep separate pipeline labels.
    assert "checkpoint_controls|cifar100|deit|m-u" in contrasts


def test_static_beta_generates_nonempty_paired_contrasts(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    runs_dir = tmp_path / "runs"
    generate_suite("static_beta", cfg_dir)
    target = cfg_dir / "static_beta"
    _make_metrics_for_suite(target, runs_dir)

    report = analyze_suite(target, runs_dir)
    for pipe in ("rn", "vit"):
        for c in ("m_b2-u", "m_b8-u", "m_b32-u", "m_b2-m"):
            assert f"static_beta|imagenet100|{pipe}|{c}" in report["contrasts"]
    for cov in report["coverage"].values():
        assert cov["orders_included"] == cov["orders_expected"] == 3


def test_incomplete_order_is_excluded_and_reported(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    runs_dir = tmp_path / "runs"
    cfg_dir.mkdir()
    for oid in (1, 2):
        for arm in ("u", "m"):
            run_id = f"demo_o{oid}_{arm}"
            cfg = validate_config(
                {
                    "run_id": run_id,
                    "dataset": "cifar100",
                    "seed": oid * 10,
                    "model": {"backbone": "resnet18_imagenet", "num_classes": 100},
                    "baseline": {"mse_mask": "none" if arm == "u" else "seen_at_storage"},
                    "metadata": {"suite": "demo", "dataset": "cifar100", "pipeline": "rn", "order_id": oid, "arm": arm},
                }
            )
            (cfg_dir / f"{run_id}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            # Order 1: m-u = +0.10 (0.80 - 0.70). Order 2 would be +0.50, but its 'm' run is missing.
            _write_fake_metrics(runs_dir / run_id, faa=0.80 if arm == "m" else 0.70)

    # Remove order 2's m metrics.jsonl so order 2 is incomplete.
    (runs_dir / "demo_o2_m" / "metrics.jsonl").unlink()

    report = analyze_suite(cfg_dir, runs_dir, contrasts=(("m", "u"),))
    key = "demo|cifar100|rn|m-u"
    assert key in report["contrasts"]
    assert report["contrasts"][key]["faa"]["n"] == 1
    assert report["contrasts"][key]["faa"]["mean"] == pytest.approx(10.0)
    cov = report["coverage"][key]
    assert cov["orders_expected"] == 2 and cov["orders_included"] == 1
    assert cov["incomplete_orders"] == [2]
    assert cov["missing_runs"] == ["demo_o2_m"]


def test_duplicate_config_cell_raises_value_error(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    runs_dir = tmp_path / "runs"
    cfg_dir.mkdir()
    for rid in ("dup_a", "dup_b"):
        cfg = validate_config(
            {
                "run_id": rid,
                "dataset": "cifar100",
                "seed": 7,
                "model": {"backbone": "resnet18_imagenet", "num_classes": 100},
                "metadata": {"suite": "demo", "dataset": "cifar100", "pipeline": "rn", "order_id": 1, "arm": "m"},
            }
        )
        (cfg_dir / f"{rid}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate config cell"):
        analyze_suite(cfg_dir, runs_dir)
