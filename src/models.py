"""Model factory for the pre-trained vision backbones used in the paper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

DEFAULT_TIMM_TAGS: dict[str, str] = {
    "vit_tiny": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    "vit_base": "vit_base_patch16_224.augreg_in21k",
}


class _ResizeInputWrapper(nn.Module):
    """Resize inputs to 224x224 before forwarding through an ImageNet backbone."""

    def __init__(self, backbone: nn.Module, target_size: int = 224) -> None:
        super().__init__()
        self.backbone = backbone
        self.target_size = int(target_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.target_size, self.target_size):
            x = F.interpolate(
                x,
                size=(self.target_size, self.target_size),
                mode="bilinear",
                align_corners=False,
            )
        return self.backbone(x)


def locate_linear_head_path(model: nn.Module) -> str:
    """Locate the deepest linear classification head named fc, head, or classifier."""
    candidate_names = {"fc", "head", "classifier"}
    best_path: str | None = None
    for module_name, module in model.named_modules():
        if not module_name or not isinstance(module, nn.Linear):
            continue
        leaf_name = module_name.rsplit(".", 1)[-1]
        if leaf_name not in candidate_names:
            continue
        if best_path is None or len(module_name.split(".")) > len(best_path.split(".")):
            best_path = module_name
    if best_path is None:
        raise ValueError(
            "Unable to locate linear classification head (expected fc/head/classifier)."
        )
    return best_path


def _load_local_torchvision_checkpoint(model: nn.Module, checkpoint_path: str) -> None:
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Local checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint must contain a state_dict: {path}")
    state_dict = {
        str(name).removeprefix("module."): value for name, value in payload.items()
    }
    model.load_state_dict(state_dict, strict=True)


def _build_resnet18_imagenet(
    *,
    num_classes: int,
    dataset: str,
    pretrained: bool,
    checkpoint_path: str | None,
) -> nn.Module:
    if pretrained and checkpoint_path is not None:
        raise ValueError("pretrained and checkpoint_path cannot both be set.")
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    if checkpoint_path is not None:
        _load_local_torchvision_checkpoint(model, checkpoint_path)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if dataset == "cifar100":
        return _ResizeInputWrapper(model, target_size=224)
    return model


def _build_timm_vit(
    *,
    backbone: str,
    num_classes: int,
    pretrained: bool,
    timm_model_name: str | None,
    checkpoint_path: str | None,
    pretrained_cfg_overlay: dict[str, Any] | None,
    grad_checkpointing: bool,
) -> nn.Module:
    model_name = timm_model_name or DEFAULT_TIMM_TAGS[backbone]
    kwargs: dict[str, Any] = {
        "pretrained": pretrained,
        "num_classes": num_classes,
        "img_size": 224,
    }
    if checkpoint_path is not None:
        kwargs["checkpoint_path"] = checkpoint_path
    if pretrained_cfg_overlay is not None:
        kwargs["pretrained_cfg_overlay"] = pretrained_cfg_overlay
    model = timm.create_model(model_name, **kwargs)
    if grad_checkpointing:
        model.set_grad_checkpointing(True)
    return model


def build_model(config: dict[str, Any]) -> nn.Module:
    """Build a model with a fixed C-way linear head from a validated config."""
    model_cfg = config["model"]
    backbone = str(model_cfg["backbone"])
    num_classes = int(model_cfg["num_classes"])
    pretrained = bool(model_cfg.get("pretrained", True))
    checkpoint_path = model_cfg.get("checkpoint_path")
    dataset = str(config.get("dataset", ""))

    if backbone == "resnet18_imagenet":
        return _build_resnet18_imagenet(
            num_classes=num_classes,
            dataset=dataset,
            pretrained=pretrained,
            checkpoint_path=checkpoint_path,
        )
    if backbone in {"vit_tiny", "vit_base"}:
        return _build_timm_vit(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
            timm_model_name=model_cfg.get("timm_model_name"),
            checkpoint_path=checkpoint_path,
            pretrained_cfg_overlay=model_cfg.get("pretrained_cfg_overlay"),
            grad_checkpointing=bool(model_cfg.get("grad_checkpointing", False)),
        )
    raise ValueError(f"Unsupported backbone: {backbone}")
