"""Unit tests for the deterministic reservoir replay buffer."""

from __future__ import annotations

import torch

from src.buffer import ReplayBuffer


def test_deterministic_streams_identical_across_different_logits() -> None:
    buf_a = ReplayBuffer(max_size=10)
    buf_b = ReplayBuffer(max_size=10)
    buf_a.set_deterministic_rngs(update_seed=1007, sample_seed=1013)
    buf_b.set_deterministic_rngs(update_seed=1007, sample_seed=1013)

    x = torch.randn(25, 3, 4, 4)
    y = torch.arange(25) % 5
    logits_a = torch.randn(25, 5)
    logits_b = torch.randn(25, 5) * 10.0

    buf_a.update(x, y, logits_a, seen_classes=[0, 1])
    buf_b.update(x, y, logits_b, seen_classes=[0, 1])

    assert len(buf_a) == len(buf_b) == 10
    assert buf_a.reservoir_update_sha256 == buf_b.reservoir_update_sha256
    assert buf_a.sampler_state_sha256 == buf_b.sampler_state_sha256

    idx_a = buf_a.sample_indices(4)
    idx_b = buf_b.sample_indices(4)
    assert idx_a == idx_b

    bx_a, by_a, _, mask_a = buf_a.gather_with_seen_class_masks(idx_a, torch.device("cpu"))
    bx_b, by_b, _, mask_b = buf_b.gather_with_seen_class_masks(idx_b, torch.device("cpu"))
    assert torch.equal(bx_a, bx_b)
    assert torch.equal(by_a, by_b)
    assert torch.equal(mask_a, mask_b)


def test_logits_stored_as_cpu_fp32() -> None:
    buf = ReplayBuffer(max_size=4)
    x = torch.randn(2, 3)
    y = torch.tensor([0, 1])
    logits_fp16 = torch.randn(2, 6, dtype=torch.float16)
    buf.update(x, y, logits_fp16, seen_classes=[0, 1])
    _, _, stored, masks = buf.gather_with_seen_class_masks([0, 1], torch.device("cpu"))
    assert stored.dtype == torch.float32
    assert masks.dtype == torch.bool
    assert int(masks[0].sum().item()) == 2
