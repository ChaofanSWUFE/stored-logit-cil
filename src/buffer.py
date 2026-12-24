"""Deterministic reservoir replay buffer with per-example storage-time class masks."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence

import torch


def _tensor_digest_payload(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().cpu().contiguous()
    header = json.dumps(
        {"dtype": str(value.dtype), "shape": list(value.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return header + b"\0" + value.numpy().tobytes()


def _sequence_sha256(payloads: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    for payload in payloads:
        digest.update(len(payload).to_bytes(8, byteorder="big", signed=False))
        digest.update(payload)
    return digest.hexdigest()


class ReplayBuffer:
    """Reservoir sampling buffer storing augmented inputs, labels, logits, and ``S`` masks.

    Stored logits are always cast to FP32 on CPU so that AMP half-precision outputs
    do not contaminate downstream distillation losses.
    """

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self.xs: list[torch.Tensor] = []
        self.ys: list[torch.Tensor] = []
        self.logits: list[torch.Tensor] = []
        self.seen_class_masks: list[torch.Tensor] = []
        self._count = 0
        self._rng_update: random.Random | None = None
        self._rng_sample: random.Random | None = None
        self._reservoir_update_sha256 = "0" * 64
        self._audit_enabled = False

    def set_deterministic_rngs(
        self,
        *,
        update_seed: int | None,
        sample_seed: int | None,
    ) -> None:
        """Bind isolated RNG streams for reservoir updates and replay sampling."""
        self._rng_update = (
            random.Random(update_seed) if update_seed is not None else None
        )
        self._rng_sample = (
            random.Random(sample_seed) if sample_seed is not None else None
        )
        self._audit_enabled = update_seed is not None and sample_seed is not None

    def _chain_update_hash(
        self,
        *,
        stream_index: int,
        buffer_slot: int | None,
        accepted: bool,
        sample: torch.Tensor,
        label: torch.Tensor,
        seen_class_mask: torch.Tensor,
    ) -> None:
        metadata = json.dumps(
            {
                "accepted": accepted,
                "buffer_slot": buffer_slot,
                "stream_index": stream_index,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self._reservoir_update_sha256 = _sequence_sha256(
            (
                self._reservoir_update_sha256.encode("ascii"),
                metadata,
                _tensor_digest_payload(sample),
                _tensor_digest_payload(label),
                _tensor_digest_payload(seen_class_mask),
            )
        )

    def update(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        logits: torch.Tensor,
        *,
        seen_classes: list[int] | None = None,
    ) -> None:
        """Insert a batch into the reservoir buffer along with its storage-time mask."""
        if self.max_size <= 0:
            return
        rng = self._rng_update if self._rng_update is not None else random
        for i in range(x.size(0)):
            self._count += 1
            xi = x[i].detach().cpu()
            yi = y[i].detach().cpu()
            li = logits[i].detach().to(device="cpu", dtype=torch.float32)
            seen_mask = torch.ones(li.shape[-1], dtype=torch.bool)
            if seen_classes is not None:
                seen_mask.fill_(False)
                seen_mask[seen_classes] = True

            buffer_slot: int | None = None
            accepted = False
            if len(self.xs) < self.max_size:
                buffer_slot = len(self.xs)
                accepted = True
                self.xs.append(xi)
                self.ys.append(yi)
                self.logits.append(li)
                self.seen_class_masks.append(seen_mask)
            else:
                j = rng.randint(0, self._count - 1)
                if j < self.max_size:
                    buffer_slot = j
                    accepted = True
                    self.xs[j] = xi
                    self.ys[j] = yi
                    self.logits[j] = li
                    self.seen_class_masks[j] = seen_mask

            if self._audit_enabled:
                self._chain_update_hash(
                    stream_index=self._count - 1,
                    buffer_slot=buffer_slot,
                    accepted=accepted,
                    sample=xi,
                    label=yi,
                    seen_class_mask=seen_mask,
                )

    def sample_indices(self, n: int) -> list[int]:
        """Uniformly sample up to ``n`` buffer indices without replacement."""
        sample_n = min(n, len(self.xs))
        rng = self._rng_sample if self._rng_sample is not None else random
        return rng.sample(range(len(self.xs)), sample_n)

    def gather(
        self,
        indices: list[int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble ``(x, y, stored_logits)`` on ``device`` for the given indices."""
        bx = torch.stack([self.xs[i] for i in indices]).to(device)
        by = torch.stack([self.ys[i] for i in indices]).to(device)
        bl = torch.stack([self.logits[i] for i in indices]).to(device)
        return bx, by, bl

    def gather_with_seen_class_masks(
        self,
        indices: list[int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble ``(x, y, stored_logits, seen_class_masks)`` on ``device``."""
        bx, by, bl = self.gather(indices, device)
        masks = torch.stack([self.seen_class_masks[i] for i in indices]).to(device)
        return bx, by, bl, masks

    @property
    def reservoir_update_sha256(self) -> str:
        """SHA-256 digest chaining reservoir update decisions (excluding stored logits)."""
        return self._reservoir_update_sha256

    @property
    def sampler_state_sha256(self) -> str:
        """SHA-256 digest of the replay sampling RNG state without advancing it."""
        rng = self._rng_sample if self._rng_sample is not None else random
        return hashlib.sha256(repr(rng.getstate()).encode("ascii")).hexdigest()

    def summarize_composition(
        self,
        *,
        old_classes: set[int] | None = None,
        new_classes: set[int] | None = None,
    ) -> dict[str, float]:
        """Summarize the number of examples and class fractions in the buffer."""
        if not self.ys:
            return {
                "buffer_count": 0.0,
                "buffer_unique_labels": 0.0,
                "buffer_old_fraction": 0.0,
                "buffer_new_fraction": 0.0,
                "buffer_other_fraction": 0.0,
            }
        labels = [int(y.item()) for y in self.ys]
        total = float(len(labels))
        old_count = 0
        new_count = 0
        other_count = 0
        for label in labels:
            if old_classes is not None and label in old_classes:
                old_count += 1
            elif new_classes is not None and label in new_classes:
                new_count += 1
            else:
                other_count += 1
        return {
            "buffer_count": total,
            "buffer_unique_labels": float(len(set(labels))),
            "buffer_old_fraction": old_count / total,
            "buffer_new_fraction": new_count / total,
            "buffer_other_fraction": other_count / total,
        }

    def __len__(self) -> int:
        return len(self.xs)
