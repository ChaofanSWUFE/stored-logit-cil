"""Configuration loading, defaults, and strict schema validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

SUPPORT_MODES: tuple[str, ...] = (
    "none",
    "seen_at_storage",
    "current_seen",
    "storage_or_unseen",
)
MSE_DENOMINATORS: tuple[str, ...] = ("full", "active")
DISTILL_LOSSES: tuple[str, ...] = ("mse", "kl")
SUPPORTED_DATASETS: tuple[str, ...] = (
    "cifar100",
    "imagenet100",
    "cub200",
    "imagenet-r",
    "imagenet-a",
    "stanford-cars",
)
SUPPORTED_BACKBONES: tuple[str, ...] = (
    "resnet18_imagenet",
    "vit_tiny",
    "vit_base",
)
INPUT_PROTOCOLS: tuple[str, ...] = ("native", "imagenet224")

DEFAULT_CONFIG: dict[str, Any] = {
    "run_id": None,
    "dataset": None,
    "dataset_root": None,
    "n_experiences": 10,
    "seed": 0,
    "class_order_seed": None,
    "dataset_split_seed": 0,
    "fixed_class_order": None,
    "fixed_class_order_path": None,
    "input_protocol": "native",
    "train_holdout_per_class": 0,
    "deterministic": False,
    "prefix_tasks": None,
    "component_probe": False,
    "save_checkpoint": False,
    "replay_deterministic_sampling": True,
    "replay_deterministic_update": True,
    "model": {
        "backbone": None,
        "num_classes": 100,
        "pretrained": True,
        "timm_model_name": None,
        "checkpoint_path": None,
        "pretrained_cfg_overlay": None,
        "grad_checkpointing": False,
    },
    "train": {
        "epochs": 20,
        "batch_size": 64,
        "lr": 0.005,
        "head_lr": None,
        "momentum": 0.9,
        "weight_decay": 0.0,
        "use_amp": True,
    },
    "baseline": {
        "mem_size": 2000,
        "alpha": 0.1,
        "beta": 0.5,
        "distill_loss": "mse",
        "kl_temperature": 2.0,
        "mse_mask": "none",
        "mse_denominator": "full",
        "parameter_norm_match": False,
        "ce_on_seen_classes_only": False,
        "current_ce_on_seen_classes_only": False,
    },
    "runtime": {
        "device": "cuda:0",
        "num_workers": 4,
    },
    "metadata": {},
}

_NESTED_SECTIONS = ("model", "train", "baseline", "runtime")
_ALLOWED_TOP_KEYS = set(DEFAULT_CONFIG.keys())
_ALLOWED_NESTED_KEYS = {
    section: set(DEFAULT_CONFIG[section].keys()) for section in _NESTED_SECTIONS
}


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        if key in _NESTED_SECTIONS and isinstance(value, dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _check_unknown_keys(raw: dict[str, Any]) -> None:
    unknown_top = sorted(set(raw.keys()) - _ALLOWED_TOP_KEYS)
    if unknown_top:
        raise ValueError(f"Unknown top-level config keys: {unknown_top}")
    for section in _NESTED_SECTIONS:
        if section not in raw:
            continue
        sub = raw[section]
        if not isinstance(sub, dict):
            raise ValueError(f"Config section '{section}' must be a mapping.")
        unknown_sub = sorted(set(sub.keys()) - _ALLOWED_NESTED_KEYS[section])
        if unknown_sub:
            raise ValueError(f"Unknown keys in '{section}': {unknown_sub}")
    if "metadata" in raw and not isinstance(raw["metadata"], dict):
        raise ValueError("Config section 'metadata' must be a mapping.")


def validate_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Merge defaults and strictly validate an experiment configuration."""
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping.")
    _check_unknown_keys(raw)
    cfg = _deep_merge(DEFAULT_CONFIG, raw)

    dataset = cfg["dataset"]
    if not isinstance(dataset, str) or dataset.lower() not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Allowed: {SUPPORTED_DATASETS}"
        )
    cfg["dataset"] = dataset.lower()

    if cfg["input_protocol"] not in INPUT_PROTOCOLS:
        raise ValueError(
            f"Unsupported input_protocol '{cfg['input_protocol']}'. "
            f"Allowed: {INPUT_PROTOCOLS}"
        )

    n_exp = cfg["n_experiences"]
    if isinstance(n_exp, bool) or not isinstance(n_exp, int) or n_exp <= 0:
        raise ValueError("n_experiences must be a positive integer.")

    seed = cfg["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    if cfg["class_order_seed"] is not None:
        if isinstance(cfg["class_order_seed"], bool) or not isinstance(
            cfg["class_order_seed"], int
        ):
            raise ValueError("class_order_seed must be an integer or null.")

    if isinstance(cfg["dataset_split_seed"], bool) or not isinstance(
        cfg["dataset_split_seed"], int
    ):
        raise ValueError("dataset_split_seed must be an integer.")

    if cfg["fixed_class_order"] is not None and cfg["fixed_class_order_path"] is not None:
        raise ValueError(
            "fixed_class_order and fixed_class_order_path cannot both be set."
        )

    holdout = cfg["train_holdout_per_class"]
    if isinstance(holdout, bool) or not isinstance(holdout, int) or holdout < 0:
        raise ValueError("train_holdout_per_class must be a non-negative integer.")

    prefix = cfg["prefix_tasks"]
    if prefix is not None:
        if isinstance(prefix, bool) or not isinstance(prefix, int) or not (1 <= prefix <= n_exp):
            raise ValueError(
                f"prefix_tasks must be an integer in [1, {n_exp}] or null."
            )

    model_cfg = cfg["model"]
    backbone = model_cfg["backbone"]
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported model.backbone '{backbone}'. Allowed: {SUPPORTED_BACKBONES}"
        )
    num_classes = model_cfg["num_classes"]
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError("model.num_classes must be a positive integer.")
    if model_cfg["pretrained"] and model_cfg["checkpoint_path"] is not None:
        raise ValueError(
            "model.pretrained and model.checkpoint_path cannot both be set."
        )

    train_cfg = cfg["train"]
    if isinstance(train_cfg["epochs"], bool) or not isinstance(train_cfg["epochs"], int) or train_cfg["epochs"] <= 0:
        raise ValueError("train.epochs must be a positive integer.")
    if isinstance(train_cfg["batch_size"], bool) or not isinstance(train_cfg["batch_size"], int) or train_cfg["batch_size"] <= 0:
        raise ValueError("train.batch_size must be a positive integer.")
    if float(train_cfg["lr"]) <= 0.0:
        raise ValueError("train.lr must be positive.")
    if train_cfg["head_lr"] is not None and float(train_cfg["head_lr"]) <= 0.0:
        raise ValueError("train.head_lr must be positive or null.")
    if float(train_cfg["momentum"]) < 0.0:
        raise ValueError("train.momentum must be non-negative.")
    if float(train_cfg["weight_decay"]) < 0.0:
        raise ValueError("train.weight_decay must be non-negative.")

    bl = cfg["baseline"]
    if isinstance(bl["mem_size"], bool) or not isinstance(bl["mem_size"], int) or bl["mem_size"] < 0:
        raise ValueError("baseline.mem_size must be a non-negative integer.")
    if float(bl["alpha"]) < 0.0:
        raise ValueError("baseline.alpha must be non-negative.")
    if float(bl["beta"]) < 0.0:
        raise ValueError("baseline.beta must be non-negative.")
    if bl["distill_loss"] not in DISTILL_LOSSES:
        raise ValueError(
            f"Invalid baseline.distill_loss '{bl['distill_loss']}'. "
            f"Allowed: {DISTILL_LOSSES}"
        )
    if float(bl["kl_temperature"]) <= 0.0:
        raise ValueError("baseline.kl_temperature must be positive.")
    if bl["mse_mask"] not in SUPPORT_MODES:
        raise ValueError(
            f"Invalid baseline.mse_mask '{bl['mse_mask']}'. Allowed: {SUPPORT_MODES}"
        )
    if bl["mse_denominator"] not in MSE_DENOMINATORS:
        raise ValueError(
            f"Invalid baseline.mse_denominator '{bl['mse_denominator']}'. "
            f"Allowed: {MSE_DENOMINATORS}"
        )
    if bl["parameter_norm_match"] and bl["mse_mask"] == "none":
        raise ValueError(
            "baseline.parameter_norm_match=true requires a masked support "
            "(baseline.mse_mask != 'none')."
        )

    runtime_cfg = cfg["runtime"]
    if isinstance(runtime_cfg["num_workers"], bool) or not isinstance(
        runtime_cfg["num_workers"], int
    ) or runtime_cfg["num_workers"] < 0:
        raise ValueError("runtime.num_workers must be a non-negative integer.")

    return cfg


def load_config(
    path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration file, apply optional overrides, and validate."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {cfg_path}")
    if overrides:
        raw = _deep_merge(raw, overrides)
    return validate_config(raw)


def dump_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """Write a configuration dictionary to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    return out_path
