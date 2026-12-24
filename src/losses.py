"""Stored-logit replay losses, support masks, and same-state gradient-norm matching."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import MSE_DENOMINATORS


def derive_support_mask(
    storage_mask: torch.Tensor,
    currently_seen: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Construct the binary coordinate mask for stored-logit distillation.

    Given a per-example storage mask ``S`` (classes seen when the example entered
    memory) and a global vector ``S union N`` (classes seen up to the current stage):
      - ``seen_at_storage`` returns ``S`` (drops ``N union F``).
      - ``current_seen`` returns ``S union N`` (drops only ``F``).
      - ``storage_or_unseen`` returns ``S union F`` (drops only ``N``).

    Args:
        storage_mask: Boolean tensor of shape ``[B, C]``.
        currently_seen: Boolean tensor of shape ``[C]``.
        mode: One of ``seen_at_storage``, ``current_seen``, or ``storage_or_unseen``.

    Returns:
        Boolean tensor of shape ``[B, C]``.
    """
    storage = storage_mask.bool()
    seen_now = currently_seen.bool().unsqueeze(0).expand_as(storage)
    if mode == "seen_at_storage":
        return storage
    if mode == "current_seen":
        return storage | seen_now
    if mode == "storage_or_unseen":
        return storage | ~seen_now
    raise ValueError(f"Unknown distillation support mode: {mode}")


def replay_logit_mse_loss(
    current_logits: torch.Tensor,
    stored_logits: torch.Tensor,
    *,
    seen_class_mask: torch.Tensor | None = None,
    denominator: str = "full",
) -> torch.Tensor:
    """Compute stored-logit MSE in FP32 with an explicit denominator.

    Args:
        current_logits: Model outputs ``[B, C]``.
        stored_logits: Cached target logits ``[B, C]``.
        seen_class_mask: Optional binary mask ``[B, C]``. When ``None``, all ``B*C``
            coordinates are matched.
        denominator: ``full`` divides by ``B*C`` (keeping scale fixed when masking);
            ``active`` divides by the number of retained coordinates (scaling by ``1/q``).
    """
    current = current_logits.float()
    stored = stored_logits.float()
    if current.shape != stored.shape:
        raise ValueError("current_logits and stored_logits must have identical shapes.")
    if seen_class_mask is None:
        return F.mse_loss(current, stored)
    if seen_class_mask.shape != current.shape:
        raise ValueError("seen_class_mask must match logits shape.")
    if denominator not in MSE_DENOMINATORS:
        raise ValueError(
            f"Invalid MSE denominator '{denominator}'. Allowed: {MSE_DENOMINATORS}"
        )
    mask = seen_class_mask.to(device=current.device, dtype=current.dtype)
    active_count = mask.sum()
    if active_count.item() <= 0:
        raise ValueError("seen_class_mask must contain at least one active coordinate.")
    squared_error = (current - stored).square() * mask
    if denominator == "active":
        return squared_error.sum() / active_count
    return squared_error.sum() / current.numel()


def replay_logit_kl_loss(
    current_logits: torch.Tensor,
    stored_logits: torch.Tensor,
    *,
    support_mask: torch.Tensor | None = None,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Compute temperature-scaled KL distillation over an optional support subset.

    Computes ``T^2 * KL(softmax(z / T) || softmax(f / T))`` averaged per example.
    When ``support_mask`` is provided, both softmax distributions are renormalized
    strictly over the retained coordinates.
    """
    if temperature <= 0.0:
        raise ValueError("KL temperature must be positive.")
    current = current_logits.float() / temperature
    stored = stored_logits.float() / temperature
    if current.shape != stored.shape:
        raise ValueError("current_logits and stored_logits must have identical shapes.")

    keep: torch.Tensor | None = None
    if support_mask is not None:
        keep = support_mask.bool()
        if keep.shape != current.shape:
            raise ValueError("support_mask must match logits shape.")
        if not keep.any(dim=1).all():
            raise ValueError("Each example in support_mask must keep at least one class.")
        current = current.masked_fill(~keep, float("-inf"))
        stored = stored.masked_fill(~keep, float("-inf"))

    log_q = F.log_softmax(current, dim=1)
    log_p = F.log_softmax(stored, dim=1)
    if keep is not None:
        # Zero out masked entries before multiplying to avoid 0 * (-inf) = NaN gradients.
        log_q = log_q.masked_fill(~keep, 0.0)
        log_p = log_p.masked_fill(~keep, 0.0)
    p = log_p.exp()
    if keep is not None:
        p = p * keep.to(p.dtype)
    return (p * (log_p - log_q)).sum(dim=1).mean() * (temperature**2)


def seen_class_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    seen_classes: list[int],
) -> torch.Tensor:
    """Compute cross-entropy restricted to classes seen up to the current stage."""
    if not seen_classes:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    seen_idx = torch.tensor(seen_classes, device=logits.device, dtype=torch.long)
    masked_logits = logits[:, seen_idx]
    label_map = torch.full(
        (logits.shape[1],), -1, device=logits.device, dtype=torch.long
    )
    label_map[seen_idx] = torch.arange(len(seen_classes), device=logits.device)
    local_labels = label_map[labels]
    valid_mask = local_labels >= 0
    if not valid_mask.any():
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    return F.cross_entropy(masked_logits[valid_mask], local_labels[valid_mask])


def parameter_norm_match(
    full_loss: torch.Tensor,
    masked_loss: torch.Tensor,
    parameters: tuple[nn.Parameter, ...],
    *,
    loss_scale: float = 1.0,
) -> tuple[tuple[torch.Tensor, ...], dict[str, float | bool]]:
    """Rescale the masked distillation gradient to match ``||g_U||_2`` at the same state.

    Evaluates ``g_U`` and ``g_M`` on the shared autograd graph without differentiating
    through the scalar ratio ``||g_U||_2 / ||g_M||_2`` or clipping it. When AMP is
    active, gradients are unscaled by ``loss_scale`` in FP32 before taking norms.
    """
    gradients: list[tuple[torch.Tensor, ...]] = []
    norms: list[float] = []
    for loss in (full_loss, masked_loss):
        raw = torch.autograd.grad(
            loss * loss_scale,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        values = tuple(
            torch.zeros_like(p, dtype=torch.float32)
            if g is None
            else g.detach().float() / loss_scale
            for p, g in zip(parameters, raw, strict=True)
        )
        norm = math.sqrt(sum(g.square().sum() for g in values).item())
        if not math.isfinite(norm):
            raise ValueError("Non-finite gradient norm encountered in norm matching.")
        gradients.append(values)
        norms.append(norm)

    full_norm, masked_norm = norms
    degenerate = full_norm == 0.0 and masked_norm == 0.0
    if not degenerate and masked_norm <= max(1e-12, full_norm * 1e-6):
        raise ValueError(
            f"Masked gradient norm ({masked_norm:.3e}) is too small relative to "
            f"unmasked norm ({full_norm:.3e}) for reliable norm matching."
        )
    scale = 1.0 if degenerate else full_norm / masked_norm
    matched = (
        gradients[1]
        if degenerate
        else tuple((g / masked_norm) * full_norm for g in gradients[1])
    )
    applied_norm = math.sqrt(sum(g.square().sum() for g in matched).item())
    relative_error = abs(applied_norm - full_norm) / max(full_norm, 1e-12)
    if not math.isfinite(relative_error) or relative_error > 0.05:
        raise ValueError(
            f"Norm-matching relative error ({relative_error:.4f}) exceeded 5%."
        )
    return matched, {
        "full_norm": full_norm,
        "masked_norm": masked_norm,
        "scale": scale,
        "relative_error": relative_error,
        "applied_effective_norm": applied_norm,
        "clipped": False,
        "degenerate": degenerate,
        "measurement_loss_scale": loss_scale,
    }
