"""Unit tests for config validation and the declarative suite generator."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_config, validate_config
from src.generate_configs import SUITES, generate_suite

EXPECTED_COUNTS = {
    "cifar100_component": 210,
    "imagenet100_support": 36,
    "imagenet100_normmatch": 28,
    "component_probe": 4,
    "four_arm": 96,
    "static_beta": 30,
    "imagenet100_offsets": 30,
    "recipes_transfer": 248,
}


def test_schema_validation_rejects_invalid_configs() -> None:
    base = {
        "dataset": "cifar100",
        "model": {"backbone": "resnet18_imagenet", "num_classes": 100},
    }
    cfg = validate_config(base)
    assert cfg["baseline"]["mse_denominator"] == "full"

    with pytest.raises(ValueError, match="Unknown top-level"):
        validate_config({**base, "bogus_key": 1})

    with pytest.raises(ValueError, match="mse_mask"):
        validate_config({**base, "baseline": {"mse_mask": "invalid"}})

    with pytest.raises(ValueError, match="parameter_norm_match"):
        validate_config({**base, "baseline": {"parameter_norm_match": True, "mse_mask": "none"}})


def test_generator_produces_valid_clean_configs(tmp_path: Path) -> None:
    assert set(SUITES.keys()) == set(EXPECTED_COUNTS.keys())
    for suite_name, expected in EXPECTED_COUNTS.items():
        paths = generate_suite(suite_name, tmp_path)
        assert len(paths) == expected
        for path in paths:
            text = path.read_text(encoding="utf-8")
            assert "/home/" not in text and "/Users/" not in text and "~/" not in text, (
                f"User-specific path leaked into {path}"
            )
            cfg = load_config(path)
            assert cfg["model"]["checkpoint_path"] is None
            assert cfg["model"]["pretrained_cfg_overlay"] is None
            order_path = cfg.get("fixed_class_order_path")
            if order_path is not None:
                assert Path(order_path).is_file(), f"Missing class order: {order_path}"


def test_example_configs_are_valid() -> None:
    examples = sorted(Path("configs/examples").glob("*.yaml"))
    assert len(examples) == 7
    for path in examples:
        cfg = load_config(path)
        order_path = cfg.get("fixed_class_order_path")
        if order_path is not None:
            assert Path(order_path).is_file(), f"Missing class order: {order_path}"
