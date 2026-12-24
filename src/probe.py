"""Local component probe decomposing stored-logit residuals and gradients into S, N, and F."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import locate_linear_head_path


def component_losses(
    residual: torch.Tensor,
    storage_mask: torch.Tensor,
    currently_seen: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Decompose unweighted squared-error residuals normalized by ``B * C``.

    Partitions coordinates into classes seen at storage (``S``), learned after storage
    (``N``), and still unseen (``F``), plus centered/mean residual components.
    """
    r = residual.float()
    s = storage_mask.bool()
    u = ~s
    seen = currently_seen.bool()
    q = s.float().mean(dim=1)
    ms = (r * s).sum(dim=1) / s.sum(dim=1).clamp_min(1)
    mu = (r * u).sum(dim=1) / u.sum(dim=1).clamp_min(1)
    return {
        "s_centered": ((r - ms[:, None]).square() * s).mean(),
        "u_centered": ((r - mu[:, None]).square() * u).mean(),
        "between": (q * (1.0 - q) * (ms - mu).square()).mean(),
        "shift": (q * ms + (1.0 - q) * mu).square().mean(),
        "s": (r.square() * s).mean(),
        "n": (r.square() * (u & seen[None, :])).mean(),
        "f": (r.square() * (u & ~seen[None, :])).mean(),
        "full": r.square().mean(),
    }


def add_cross_entropies(
    losses: dict[str, torch.Tensor],
    current_logits: torch.Tensor,
    current_labels: torch.Tensor,
    replay_logits: torch.Tensor,
    replay_labels: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Attach current-task and replay cross-entropy terms for alignment checks."""
    return {
        **losses,
        "current_ce": F.cross_entropy(current_logits, current_labels),
        "replay_ce": F.cross_entropy(replay_logits, replay_labels),
    }


def measure_components(
    model: nn.Module,
    losses: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Measure component losses, gradient norms (all/head/backbone), and CE alignments.

    Uses ``torch.autograd.grad`` with ``retain_graph=True`` so parameter ``.grad``
    buffers remain untouched.
    """
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    params = tuple(p for _, p in named)
    head_path = locate_linear_head_path(model)
    head_indices = [i for i, (name, _) in enumerate(named) if name.startswith(f"{head_path}.")]
    if not head_indices:
        raise ValueError("Component probe could not find trainable classification head parameters.")
    groups = {
        "all": list(range(len(params))),
        "head": head_indices,
        "backbone": [i for i in range(len(params)) if i not in head_indices],
    }

    references = {
        key: torch.autograd.grad(losses[key], params, retain_graph=True, allow_unused=True)
        for key in ("current_ce", "replay_ce")
        if key in losses
    }

    result: dict[str, float] = {}
    for name, loss in losses.items():
        gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        result[f"component_{name}_loss"] = float(loss.detach().item())
        for group, indices in groups.items():
            zero = torch.zeros((), device=loss.device, dtype=torch.float32)
            norm = sum(
                (gs[i].detach().float().square().sum() for i in indices if gs[i] is not None),
                zero,
            ).sqrt()
            result[f"{group}_{name}_norm"] = float(norm.item())
            for ref_name, ref in references.items():
                ref_norm = sum(
                    (ref[i].detach().float().square().sum() for i in indices if ref[i] is not None),
                    zero,
                ).sqrt()
                dot = sum(
                    (
                        (gs[i].detach().float() * ref[i].detach().float()).sum()
                        for i in indices
                        if gs[i] is not None and ref[i] is not None
                    ),
                    zero,
                )
                result[f"{group}_{name}_{ref_name}_dot"] = float(dot.item())
                result[f"{group}_{name}_{ref_name}_cos"] = float(
                    (dot / (norm * ref_norm).clamp_min(1e-12)).item()
                )
    return result
