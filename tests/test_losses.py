"""Unit tests for support masks, MSE/KL distillation, seen-class CE, and norm matching."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from src.losses import (
    derive_support_mask,
    parameter_norm_match,
    replay_logit_kl_loss,
    replay_logit_mse_loss,
    seen_class_cross_entropy,
)


def test_support_masks_partition_and_modes() -> None:
    storage = torch.tensor(
        [
            [True, True, False, False, False, False],
            [True, True, True, True, False, False],
        ]
    )
    currently_seen = torch.tensor([True, True, True, True, False, False])

    m_s = derive_support_mask(storage, currently_seen, "seen_at_storage")
    m_sn = derive_support_mask(storage, currently_seen, "current_seen")
    m_sf = derive_support_mask(storage, currently_seen, "storage_or_unseen")

    n_mask = (~storage) & currently_seen.unsqueeze(0)
    f_mask = (~storage) & (~currently_seen.unsqueeze(0))

    assert torch.equal(m_s, storage)
    assert torch.equal(m_sn, storage | n_mask)
    assert torch.equal(m_sf, storage | f_mask)
    # Disjoint partition covers all coordinates.
    assert not (storage & n_mask).any()
    assert not (storage & f_mask).any()
    assert not (n_mask & f_mask).any()
    assert (storage | n_mask | f_mask).all()


def test_mse_denominator_scaling_identity_and_additivity() -> None:
    torch.manual_seed(0)
    cur = torch.randn(4, 12)
    stored = torch.randn(4, 12)
    storage = torch.zeros(4, 12, dtype=torch.bool)
    storage[:, :4] = True
    currently_seen = torch.zeros(12, dtype=torch.bool)
    currently_seen[:8] = True

    q = storage.float().mean().item()
    loss_u = replay_logit_mse_loss(cur, stored)
    loss_mf = replay_logit_mse_loss(cur, stored, seen_class_mask=storage, denominator="full")
    loss_ma = replay_logit_mse_loss(cur, stored, seen_class_mask=storage, denominator="active")
    assert math.isclose(loss_ma.item(), loss_mf.item() / q, rel_tol=1e-6, abs_tol=1e-6)

    n_mask = (~storage) & currently_seen.unsqueeze(0)
    f_mask = (~storage) & (~currently_seen.unsqueeze(0))
    loss_n = replay_logit_mse_loss(cur, stored, seen_class_mask=n_mask, denominator="full")
    loss_f = replay_logit_mse_loss(cur, stored, seen_class_mask=f_mask, denominator="full")
    assert math.isclose(loss_u.item(), (loss_mf + loss_n + loss_f).item(), rel_tol=1e-6, abs_tol=1e-6)


def test_kl_distillation_zero_at_match_and_renormalized_support() -> None:
    torch.manual_seed(1)
    stored = torch.randn(4, 10)
    mask = torch.zeros(4, 10, dtype=torch.bool)
    mask[:, :5] = True

    # Zero KL when current equals stored.
    zero_loss = replay_logit_kl_loss(stored, stored, support_mask=mask, temperature=2.0)
    assert math.isclose(zero_loss.item(), 0.0, abs_tol=1e-6)

    # Changing masked-out coordinates must not affect masked KL or produce NaN gradients.
    cur = torch.randn(4, 10, requires_grad=True)
    cur_perturbed = cur.clone()
    with torch.no_grad():
        cur_perturbed[:, 5:] += 50.0
    loss_a = replay_logit_kl_loss(cur, stored, support_mask=mask, temperature=2.0)
    loss_b = replay_logit_kl_loss(cur_perturbed, stored, support_mask=mask, temperature=2.0)
    assert math.isclose(loss_a.item(), loss_b.item(), rel_tol=1e-6, abs_tol=1e-6)
    loss_a.backward()
    assert cur.grad is not None
    assert torch.isfinite(cur.grad).all()
    assert torch.all(cur.grad[:, 5:] == 0.0)


def test_seen_class_cross_entropy_gives_zero_grad_to_unseen() -> None:
    logits = torch.randn(6, 10, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 4, 2])
    loss = seen_class_cross_entropy(logits, labels, [0, 1, 2, 3, 4])
    loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[:, 5:] == 0.0)
    assert logits.grad[:, :5].abs().sum().item() > 0.0


def test_parameter_norm_match_exact_norm_and_error_guards() -> None:
    torch.manual_seed(2)
    layer = nn.Linear(8, 6)
    x = torch.randn(4, 8)
    stored = torch.randn(4, 6)
    mask = torch.zeros(4, 6, dtype=torch.bool)
    mask[:, :2] = True

    out = layer(x)
    full_loss = replay_logit_mse_loss(out, stored)
    masked_loss = replay_logit_mse_loss(out, stored, seen_class_mask=mask, denominator="full")
    params = tuple(p for p in layer.parameters() if p.requires_grad)

    matched, rec = parameter_norm_match(full_loss, masked_loss, params, loss_scale=1.0)
    assert rec["degenerate"] is False
    assert rec["relative_error"] < 1e-5
    assert math.isclose(float(rec["applied_effective_norm"]), float(rec["full_norm"]), rel_tol=1e-5)
    assert len(matched) == len(params)

    # Degenerate zero-gradient case.
    same = layer(x).detach()
    zero_full = replay_logit_mse_loss(layer(x), layer(x).detach())
    zero_mask = replay_logit_mse_loss(layer(x), layer(x).detach(), seen_class_mask=mask, denominator="full")
    _, deg_rec = parameter_norm_match(zero_full, zero_mask, params)
    assert deg_rec["degenerate"] is True

    # Near-zero masked norm relative to full norm must raise ValueError.
    out2 = layer(x)
    tiny_stored = out2.detach().clone()
    tiny_stored[:, 2:] += 100.0
    full_big = replay_logit_mse_loss(out2, tiny_stored)
    mask_zero = replay_logit_mse_loss(out2, tiny_stored, seen_class_mask=mask, denominator="full")
    with pytest.raises(ValueError):
        parameter_norm_match(full_big, mask_zero, params)
