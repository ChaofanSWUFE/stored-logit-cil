"""Unit tests for the local S/N/F component probe."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.probe import add_cross_entropies, component_losses, measure_components


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(6, 8)
        self.fc = nn.Linear(8, 9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.relu(self.stem(x)))


def test_component_probe_identities() -> None:
    torch.manual_seed(0)
    net = _TinyNet()
    x = torch.randn(4, 6)
    y = torch.tensor([0, 1, 3, 4])
    logits = net(x)
    stored = torch.randn(4, 9).detach()
    storage = torch.zeros(4, 9, dtype=torch.bool)
    storage[:, :3] = True
    seen = torch.zeros(9, dtype=torch.bool)
    seen[:6] = True

    losses = component_losses(logits - stored, storage, seen)
    assert math.isclose(
        losses["full"].item(),
        (losses["s"] + losses["n"] + losses["f"]).item(),
        rel_tol=1e-6,
        abs_tol=1e-6,
    )
    losses = add_cross_entropies(losses, logits, y, logits, y)
    stats = measure_components(net, losses)

    for comp in ("s", "n", "f", "full"):
        all_n = stats[f"all_{comp}_norm"]
        head_n = stats[f"head_{comp}_norm"]
        body_n = stats[f"backbone_{comp}_norm"]
        assert math.isclose(all_n**2, head_n**2 + body_n**2, rel_tol=1e-5, abs_tol=1e-6)
    # Parameter .grad must remain untouched.
    assert all(p.grad is None for p in net.parameters())
