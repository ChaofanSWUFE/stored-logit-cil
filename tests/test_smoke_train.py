"""Synthetic end-to-end training smoke tests covering every supported loss branch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

import src.train as train_mod
from src.config import validate_config
from src.datasets import BenchmarkInfo


@dataclass
class _FakeExp:
    dataset: TensorDataset
    classes_in_this_experience: list[int]


@dataclass
class _FakeBenchmark:
    train_stream: list[_FakeExp]
    test_stream: list[_FakeExp]


class _TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.stem(x))


def _make_fake_benchmark(n_tasks: int = 2, cpt: int = 3) -> _FakeBenchmark:
    gen = torch.Generator().manual_seed(0)
    train_stream: list[_FakeExp] = []
    test_stream: list[_FakeExp] = []
    for t in range(n_tasks):
        classes = list(range(t * cpt, (t + 1) * cpt))
        tx = torch.randn(12, 3, 8, 8, generator=gen)
        ty = torch.tensor([classes[i % cpt] for i in range(12)], dtype=torch.long)
        ex = torch.randn(6, 3, 8, 8, generator=gen)
        ey = torch.tensor([classes[i % cpt] for i in range(6)], dtype=torch.long)
        train_stream.append(_FakeExp(TensorDataset(tx, ty), classes))
        test_stream.append(_FakeExp(TensorDataset(ex, ey), classes))
    return _FakeBenchmark(train_stream=train_stream, test_stream=test_stream)


@pytest.mark.parametrize(
    "case_name,baseline_overrides,extra_overrides",
    [
        ("u", {"mse_mask": "none"}, {}),
        ("m", {"mse_mask": "seen_at_storage"}, {}),
        ("sn", {"mse_mask": "current_seen"}, {}),
        ("sf", {"mse_mask": "storage_or_unseen"}, {}),
        ("kl_m", {"mse_mask": "seen_at_storage", "distill_loss": "kl"}, {}),
        ("seen_ce", {"mse_mask": "seen_at_storage", "ce_on_seen_classes_only": True, "current_ce_on_seen_classes_only": True}, {}),
        ("normmatch", {"mse_mask": "seen_at_storage", "parameter_norm_match": True}, {}),
        ("probe", {"mse_mask": "seen_at_storage"}, {"component_probe": True, "deterministic": True, "save_checkpoint": True}),
    ],
)
def test_synthetic_end_to_end_training_branches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case_name: str,
    baseline_overrides: dict[str, Any],
    extra_overrides: dict[str, Any],
) -> None:
    def _fake_bench(cfg: dict[str, Any]):
        return _make_fake_benchmark(n_tasks=2, cpt=3), BenchmarkInfo(
            dataset="cifar100", n_experiences=2, seed=0, dataset_root=tmp_path
        )

    monkeypatch.setattr(train_mod, "create_benchmark", _fake_bench)
    monkeypatch.setattr(train_mod, "build_model", lambda cfg: _TinyCNN(num_classes=6))

    raw = {
        "run_id": f"smoke_{case_name}",
        "dataset": "cifar100",
        "n_experiences": 2,
        "seed": 0,
        "model": {"backbone": "resnet18_imagenet", "num_classes": 6, "pretrained": False},
        "train": {"epochs": 1, "batch_size": 4, "lr": 0.01, "use_amp": False},
        "baseline": {"mem_size": 8, **baseline_overrides},
        "runtime": {"device": "cpu", "num_workers": 0},
        **extra_overrides,
    }
    cfg = validate_config(raw)
    run_dir = train_mod.train_experiment(cfg, output_dir=tmp_path)

    assert (run_dir / "config_resolved.yaml").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "summary.csv").is_file()
    assert (run_dir / "replay_composition.jsonl").is_file()

    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 2
    if case_name == "normmatch":
        assert (run_dir / "norm_match.jsonl").is_file()
    if case_name == "probe":
        assert (run_dir / "component_probe.jsonl").is_file()
        assert (run_dir / "checkpoint.pt").is_file()
