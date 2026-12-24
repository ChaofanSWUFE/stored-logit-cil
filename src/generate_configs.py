"""Declarative YAML config generator for all controlled vision suites in the paper."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path
from typing import Any

from src.config import dump_config, validate_config

PIPELINES = ("rn", "vit")

# Exact frozen seeds and class-order files matching the paper.
C100_SEEDS: dict[int, tuple[int, ...]] = {
    1: (235524199, 604717161, 726207697),
    2: (273178405, 725278836, 1086574640),
    3: (939781018, 1494926324, 1867088480),
    4: (128948184, 643021955, 723797120),
    5: (575672428, 934740505, 1514821603),
}

IN100_SUPPORT_SEEDS: dict[int, tuple[int, ...]] = {
    1: (380286043, 1046393546, 1236356477),
    2: (416151448, 454674231, 531387718),
    3: (1654451320, 1826329731, 1914896595),
}

IN100_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 801672745),
    (2, 1982377523),
    (3, 1078471058),
    (4, 1213180375),
    (5, 1232458940),
    (6, 1261875866),
    (7, 615771557),
)

IN100_OFFSET_PAIRS: tuple[tuple[int, int], ...] = (
    (8, 1387299525),
    (9, 656217352),
    (10, 1152104245),
    (11, 306976595),
    (12, 644591708),
)

TRANSFER_SPECS: dict[str, tuple[str, str, int, int]] = {
    "cub": ("cub200", "data/cub200", 10, 200),
    "inr": ("imagenet-r", "data/imagenet-r", 10, 200),
    "cars": ("stanford-cars", "data/stanford-cars", 7, 196),
    "ina": ("imagenet-a", "data/imagenet-a", 10, 200),
}

TIMM_TAGS: dict[str, str] = {
    "vit": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    "deit": "deit_tiny_patch16_224.fb_in1k",
    "v21k": "vit_tiny_patch16_224.augreg_in21k",
    "vitb": "vit_base_patch16_224.augreg_in21k",
}

MASKS: dict[str, str] = {
    "u": "none",
    "m": "seen_at_storage",
    "sn": "current_seen",
    "sf": "storage_or_unseen",
}


def _transfer_seeds() -> list[tuple[int, int, int]]:
    """Generate the 3 class-order seeds x 2 optimization seeds deterministically."""
    rng = random.Random(20261107)
    order_seeds = [rng.randrange(1, 2**31) for _ in range(3)]
    return [
        (order_idx + 1, order_seeds[order_idx], rng.randrange(1, 2**31))
        for order_idx in range(3)
        for _ in range(2)
    ]


def _model_block(pipeline: str, num_classes: int, *, grad_checkpointing: bool = False) -> dict[str, Any]:
    if pipeline == "rn":
        return {
            "backbone": "resnet18_imagenet",
            "num_classes": num_classes,
            "pretrained": True,
        }
    backbone = "vit_base" if pipeline == "vitb" else "vit_tiny"
    block: dict[str, Any] = {
        "backbone": backbone,
        "num_classes": num_classes,
        "pretrained": True,
        "timm_model_name": TIMM_TAGS[pipeline],
    }
    if grad_checkpointing:
        block["grad_checkpointing"] = True
    return block


def _base_config(
    *,
    run_id: str,
    dataset: str,
    dataset_root: str,
    n_experiences: int,
    seed: int,
    pipeline: str,
    num_classes: int,
    input_protocol: str,
    fixed_class_order_path: str | None = None,
    class_order_seed: int | None = None,
    mem_size: int = 2000,
    beta: float = 0.5,
    mse_mask: str = "none",
    mse_denominator: str = "full",
    distill_loss: str = "mse",
    parameter_norm_match: bool = False,
    seen_ce: bool = False,
    lr: float = 0.005,
    head_lr: float | None = None,
    epochs: int = 20,
    grad_checkpointing: bool = False,
    holdout: int = 0,
    deterministic: bool = False,
    prefix_tasks: int | None = None,
    component_probe: bool = False,
    save_checkpoint: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "run_id": run_id,
        "dataset": dataset,
        "dataset_root": dataset_root,
        "n_experiences": n_experiences,
        "seed": seed,
        "input_protocol": input_protocol,
        "train_holdout_per_class": holdout,
        "deterministic": deterministic,
        "component_probe": component_probe,
        "save_checkpoint": save_checkpoint,
        "replay_deterministic_sampling": True,
        "replay_deterministic_update": True,
        "model": _model_block(pipeline, num_classes, grad_checkpointing=grad_checkpointing),
        "train": {
            "epochs": epochs,
            "batch_size": 64,
            "lr": lr,
            "head_lr": head_lr,
            "momentum": 0.9,
            "weight_decay": 0.0,
            "use_amp": True,
        },
        "baseline": {
            "mem_size": mem_size,
            "alpha": 0.1,
            "beta": beta,
            "distill_loss": distill_loss,
            "kl_temperature": 2.0,
            "mse_mask": mse_mask,
            "mse_denominator": mse_denominator,
            "parameter_norm_match": parameter_norm_match,
            "ce_on_seen_classes_only": seen_ce,
            "current_ce_on_seen_classes_only": seen_ce,
        },
        "runtime": {
            "device": "cuda:0",
            "num_workers": 4,
        },
        "metadata": metadata or {},
    }
    if fixed_class_order_path is not None:
        cfg["fixed_class_order_path"] = fixed_class_order_path
    if class_order_seed is not None:
        cfg["class_order_seed"] = class_order_seed
        cfg["dataset_split_seed"] = 0
    if prefix_tasks is not None:
        cfg["prefix_tasks"] = prefix_tasks
    return cfg


def suite_cifar100_component() -> list[tuple[str, dict[str, Any]]]:
    """CIFAR-100 component study: 5 orders x 3 seeds x 2 pipelines x 7 arms (210 configs)."""
    arms = (
        ("u_b00", "none", "full", 0.0),
        ("u_b10", "none", "full", 0.1),
        ("mf_b10", "seen_at_storage", "full", 0.1),
        ("ma_b10", "seen_at_storage", "active", 0.1),
        ("u_b50", "none", "full", 0.5),
        ("mf_b50", "seen_at_storage", "full", 0.5),
        ("ma_b50", "seen_at_storage", "active", 0.5),
    )
    items: list[tuple[str, dict[str, Any]]] = []
    for order_id, seeds in C100_SEEDS.items():
        for seed in seeds:
            for pipeline in PIPELINES:
                for arm, mask, denom, beta in arms:
                    run_id = f"c100_comp_o{order_id}_s{seed}_{pipeline}_{arm}"
                    cfg = _base_config(
                        run_id=run_id,
                        dataset="cifar100",
                        dataset_root="data",
                        n_experiences=10,
                        seed=seed,
                        pipeline=pipeline,
                        num_classes=100,
                        input_protocol="imagenet224",
                        fixed_class_order_path=f"configs/class_orders/cifar100_order{order_id}.json",
                        beta=beta,
                        mse_mask=mask,
                        mse_denominator=denom,
                        metadata={
                            "suite": "cifar100_component",
                            "dataset": "cifar100",
                            "order_id": order_id,
                            "pipeline": pipeline,
                            "arm": arm,
                        },
                    )
                    items.append((run_id, cfg))
    return items


def suite_imagenet100_support() -> list[tuple[str, dict[str, Any]]]:
    """ImageNet-100 support replication: 3 orders x 3 seeds x 2 pipelines x 2 arms (36 configs)."""
    items: list[tuple[str, dict[str, Any]]] = []
    for order_id, seeds in IN100_SUPPORT_SEEDS.items():
        for seed in seeds:
            for pipeline in PIPELINES:
                for arm, mask in (("u_b50", "none"), ("mf_b50", "seen_at_storage")):
                    run_id = f"in100_sup_o{order_id}_s{seed}_{pipeline}_{arm}"
                    cfg = _base_config(
                        run_id=run_id,
                        dataset="imagenet100",
                        dataset_root="data/imagenet-100",
                        n_experiences=10,
                        seed=seed,
                        pipeline=pipeline,
                        num_classes=100,
                        input_protocol="native",
                        fixed_class_order_path=f"configs/class_orders/imagenet100_support_order{order_id}.json",
                        beta=0.5,
                        mse_mask=mask,
                        mse_denominator="full",
                        save_checkpoint=True,
                        metadata={
                            "suite": "imagenet100_support",
                            "dataset": "imagenet100",
                            "order_id": order_id,
                            "pipeline": pipeline,
                            "arm": arm,
                        },
                    )
                    items.append((run_id, cfg))
    return items


def suite_imagenet100_normmatch() -> list[tuple[str, dict[str, Any]]]:
    """Same-state gradient-norm matching: 7 pairs x 2 pipelines x 2 arms (28 configs)."""
    items: list[tuple[str, dict[str, Any]]] = []
    for order_id, seed in IN100_PAIRS:
        for pipeline in PIPELINES:
            for arm, mask, nm in (("u", "none", False), ("nm", "seen_at_storage", True)):
                run_id = f"in100_nm_o{order_id}_s{seed}_{pipeline}_{arm}"
                cfg = _base_config(
                    run_id=run_id,
                    dataset="imagenet100",
                    dataset_root="data/imagenet-100",
                    n_experiences=10,
                    seed=seed,
                    pipeline=pipeline,
                    num_classes=100,
                    input_protocol="native",
                    fixed_class_order_path=f"configs/class_orders/imagenet100_pair_order{order_id}.json",
                    mse_mask=mask,
                    parameter_norm_match=nm,
                    save_checkpoint=True,
                    metadata={
                        "suite": "imagenet100_normmatch",
                        "dataset": "imagenet100",
                        "order_id": order_id,
                        "pipeline": pipeline,
                        "arm": arm,
                    },
                )
                items.append((run_id, cfg))
    return items


def suite_component_probe() -> list[tuple[str, dict[str, Any]]]:
    """Task-3 local residual and gradient-norm probe (Figure 3): 4 masked trajectories."""
    specs = (
        ("c100", "cifar100", "data", "imagenet224", "configs/class_orders/cifar100_order1.json", 424245),
        ("in100", "imagenet100", "data/imagenet-100", "native", "configs/class_orders/imagenet100_support_order1.json", 424244),
    )
    items: list[tuple[str, dict[str, Any]]] = []
    for short, dataset, root, proto, order_path, seed in specs:
        for pipeline in PIPELINES:
            run_id = f"probe_{short}_{pipeline}_m_s{seed}"
            cfg = _base_config(
                run_id=run_id,
                dataset=dataset,
                dataset_root=root,
                n_experiences=10,
                seed=seed,
                pipeline=pipeline,
                num_classes=100,
                input_protocol=proto,
                fixed_class_order_path=order_path,
                mse_mask="seen_at_storage",
                deterministic=True,
                prefix_tasks=3,
                component_probe=True,
                metadata={
                    "suite": "component_probe",
                    "dataset": dataset,
                    "order_id": 1,
                    "pipeline": pipeline,
                    "arm": "m",
                },
            )
            items.append((run_id, cfg))
    return items


def suite_four_arm() -> list[tuple[str, dict[str, Any]]]:
    """Four-arm attribution (U, M, S+N, S+F): CIFAR-100 (40) + ImageNet-100 (56) = 96 configs."""
    items: list[tuple[str, dict[str, Any]]] = []
    for order_id, seeds in C100_SEEDS.items():
        seed = seeds[0]
        for pipeline in PIPELINES:
            for arm in ("u", "m", "sn", "sf"):
                run_id = f"fourarm_c100_o{order_id}_s{seed}_{pipeline}_{arm}"
                cfg = _base_config(
                    run_id=run_id,
                    dataset="cifar100",
                    dataset_root="data",
                    n_experiences=10,
                    seed=seed,
                    pipeline=pipeline,
                    num_classes=100,
                    input_protocol="imagenet224",
                    fixed_class_order_path=f"configs/class_orders/cifar100_order{order_id}.json",
                    mse_mask=MASKS[arm],
                    metadata={
                        "suite": "four_arm",
                        "dataset": "cifar100",
                        "order_id": order_id,
                        "pipeline": pipeline,
                        "arm": arm,
                    },
                )
                items.append((run_id, cfg))
    for order_id, seed in IN100_PAIRS:
        for pipeline in PIPELINES:
            for arm in ("u", "m", "sn", "sf"):
                run_id = f"fourarm_in100_o{order_id}_s{seed}_{pipeline}_{arm}"
                cfg = _base_config(
                    run_id=run_id,
                    dataset="imagenet100",
                    dataset_root="data/imagenet-100",
                    n_experiences=10,
                    seed=seed,
                    pipeline=pipeline,
                    num_classes=100,
                    input_protocol="native",
                    fixed_class_order_path=f"configs/class_orders/imagenet100_pair_order{order_id}.json",
                    mse_mask=MASKS[arm],
                    metadata={
                        "suite": "four_arm",
                        "dataset": "imagenet100",
                        "order_id": order_id,
                        "pipeline": pipeline,
                        "arm": arm,
                    },
                )
                items.append((run_id, cfg))
    return items


def suite_static_beta() -> list[tuple[str, dict[str, Any]]]:
    """Static masked amplification (beta in {2, 8, 32}) with U and M controls: 3 pairs x 2 x 5 = 30 configs."""
    arms = (
        ("u", 0.5, "none"),
        ("m", 0.5, "seen_at_storage"),
        ("m_b2", 2.0, "seen_at_storage"),
        ("m_b8", 8.0, "seen_at_storage"),
        ("m_b32", 32.0, "seen_at_storage"),
    )
    items: list[tuple[str, dict[str, Any]]] = []
    for order_id, seed in IN100_PAIRS[:3]:
        for pipeline in PIPELINES:
            for arm, beta, mask in arms:
                run_id = f"static_in100_o{order_id}_s{seed}_{pipeline}_{arm}"
                cfg = _base_config(
                    run_id=run_id,
                    dataset="imagenet100",
                    dataset_root="data/imagenet-100",
                    n_experiences=10,
                    seed=seed,
                    pipeline=pipeline,
                    num_classes=100,
                    input_protocol="native",
                    fixed_class_order_path=f"configs/class_orders/imagenet100_pair_order{order_id}.json",
                    beta=beta,
                    mse_mask=mask,
                    metadata={
                        "suite": "static_beta",
                        "dataset": "imagenet100",
                        "order_id": order_id,
                        "pipeline": pipeline,
                        "arm": arm,
                    },
                )
                items.append((run_id, cfg))
    return items


def suite_imagenet100_offsets() -> list[tuple[str, dict[str, Any]]]:
    """Held-out per-task offset suite (orders 8-12): 5 pairs x 2 pipelines x 3 arms (30 configs)."""
    items: list[tuple[str, dict[str, Any]]] = []
    for order_id, seed in IN100_OFFSET_PAIRS:
        for pipeline in PIPELINES:
            for arm in ("u", "m", "sf"):
                run_id = f"offset_in100_o{order_id}_s{seed}_{pipeline}_{arm}"
                cfg = _base_config(
                    run_id=run_id,
                    dataset="imagenet100",
                    dataset_root="data/imagenet-100",
                    n_experiences=10,
                    seed=seed,
                    pipeline=pipeline,
                    num_classes=100,
                    input_protocol="native",
                    fixed_class_order_path=f"configs/class_orders/imagenet100_offset_order{order_id}.json",
                    mse_mask=MASKS[arm],
                    holdout=50,
                    save_checkpoint=True,
                    metadata={
                        "suite": "imagenet100_offsets",
                        "dataset": "imagenet100",
                        "order_id": order_id,
                        "pipeline": pipeline,
                        "arm": arm,
                    },
                )
                items.append((run_id, cfg))
    return items


def suite_recipes_transfer() -> list[tuple[str, dict[str, Any]]]:
    """Recipe controls, checkpoint controls, and transfer benchmarks (Table 8 and S15-S17, 248 configs)."""
    items: list[tuple[str, dict[str, Any]]] = []

    # 1. KL distillation (T=2, beta=0.5): C100 four arms (40 configs) + IN100 u/m (12 configs)
    for order_id, seeds in C100_SEEDS.items():
        seed = seeds[0]
        for pipeline in PIPELINES:
            for arm_label, mask, param_nm in (
                ("klu", "none", False),
                ("klm", "seen_at_storage", False),
                ("klsn", "current_seen", False),
                ("klm_nm", "seen_at_storage", True),
            ):
                run_id = f"kl_c100_o{order_id}_s{seed}_{pipeline}_{arm_label}"
                items.append(
                    (
                        run_id,
                        _base_config(
                            run_id=run_id,
                            dataset="cifar100",
                            dataset_root="data",
                            n_experiences=10,
                            seed=seed,
                            pipeline=pipeline,
                            num_classes=100,
                            input_protocol="imagenet224",
                            fixed_class_order_path=f"configs/class_orders/cifar100_order{order_id}.json",
                            distill_loss="kl",
                            mse_mask=mask,
                            parameter_norm_match=param_nm,
                            metadata={"suite": "kl", "dataset": "cifar100", "order_id": order_id, "pipeline": pipeline, "arm": arm_label},
                        ),
                    )
                )
    for order_id, seeds in IN100_SUPPORT_SEEDS.items():
        seed = seeds[0]
        for pipeline in PIPELINES:
            for arm in ("u", "m"):
                run_id = f"kl_in100_o{order_id}_s{seed}_{pipeline}_kl{arm}"
                items.append(
                    (
                        run_id,
                        _base_config(
                            run_id=run_id,
                            dataset="imagenet100",
                            dataset_root="data/imagenet-100",
                            n_experiences=10,
                            seed=seed,
                            pipeline=pipeline,
                            num_classes=100,
                            input_protocol="native",
                            fixed_class_order_path=f"configs/class_orders/imagenet100_support_order{order_id}.json",
                            distill_loss="kl",
                            mse_mask=MASKS[arm],
                            metadata={"suite": "kl", "dataset": "imagenet100", "order_id": order_id, "pipeline": pipeline, "arm": f"kl{arm}"},
                        ),
                    )
                )

    # 2. Seen-class cross-entropy: C100 5 orders (20 configs)
    for order_id, seeds in C100_SEEDS.items():
        seed = seeds[0]
        for pipeline in PIPELINES:
            for arm in ("u", "m"):
                run_id = f"seence_c100_o{order_id}_s{seed}_{pipeline}_{arm}"
                items.append(
                    (
                        run_id,
                        _base_config(
                            run_id=run_id,
                            dataset="cifar100",
                            dataset_root="data",
                            n_experiences=10,
                            seed=seed,
                            pipeline=pipeline,
                            num_classes=100,
                            input_protocol="imagenet224",
                            fixed_class_order_path=f"configs/class_orders/cifar100_order{order_id}.json",
                            mse_mask=MASKS[arm],
                            seen_ce=True,
                            metadata={"suite": "seen_ce", "dataset": "cifar100", "order_id": order_id, "pipeline": pipeline, "arm": arm},
                        ),
                    )
                )

    # 3. Slow learner (SLCA learning rates 1e-4 / 1e-2): C100 5 orders + IN100 3 orders (32 configs)
    for order_id, seeds in C100_SEEDS.items():
        seed = seeds[0]
        for pipeline in PIPELINES:
            for arm in ("u", "m"):
                run_id = f"slca_c100_o{order_id}_s{seed}_{pipeline}_{arm}"
                items.append(
                    (
                        run_id,
                        _base_config(
                            run_id=run_id,
                            dataset="cifar100",
                            dataset_root="data",
                            n_experiences=10,
                            seed=seed,
                            pipeline=pipeline,
                            num_classes=100,
                            input_protocol="imagenet224",
                            fixed_class_order_path=f"configs/class_orders/cifar100_order{order_id}.json",
                            mse_mask=MASKS[arm],
                            lr=1e-4,
                            head_lr=1e-2,
                            metadata={"suite": "slow_learner", "dataset": "cifar100", "order_id": order_id, "pipeline": pipeline, "arm": arm},
                        ),
                    )
                )
    for order_id, seeds in IN100_SUPPORT_SEEDS.items():
        seed = seeds[0]
        for pipeline in PIPELINES:
            for arm in ("u", "m"):
                run_id = f"slca_in100_o{order_id}_s{seed}_{pipeline}_{arm}"
                items.append(
                    (
                        run_id,
                        _base_config(
                            run_id=run_id,
                            dataset="imagenet100",
                            dataset_root="data/imagenet-100",
                            n_experiences=10,
                            seed=seed,
                            pipeline=pipeline,
                            num_classes=100,
                            input_protocol="native",
                            fixed_class_order_path=f"configs/class_orders/imagenet100_support_order{order_id}.json",
                            mse_mask=MASKS[arm],
                            lr=1e-4,
                            head_lr=1e-2,
                            metadata={"suite": "slow_learner", "dataset": "imagenet100", "order_id": order_id, "pipeline": pipeline, "arm": arm},
                        ),
                    )
                )

    # 4. Transfer benchmarks: CUB-200, ImageNet-R, Stanford Cars, ImageNet-A (96 configs)
    t_seeds = _transfer_seeds()
    for short, (dataset, root, n_tasks, n_classes) in TRANSFER_SPECS.items():
        for order_id, order_seed, seed in t_seeds:
            for pipeline in PIPELINES:
                for arm in ("u", "m"):
                    run_id = f"transfer_{short}_o{order_id}_s{seed}_{pipeline}_{arm}"
                    items.append(
                        (
                            run_id,
                            _base_config(
                                run_id=run_id,
                                dataset=dataset,
                                dataset_root=root,
                                n_experiences=n_tasks,
                                seed=seed,
                                pipeline=pipeline,
                                num_classes=n_classes,
                                input_protocol="native",
                                class_order_seed=order_seed,
                                mem_size=1000,
                                mse_mask=MASKS[arm],
                                metadata={
                                    "suite": "transfer",
                                    "dataset": short,
                                    "order_id": order_id,
                                    "order_seed": order_seed,
                                    "pipeline": pipeline,
                                    "arm": arm,
                                },
                            ),
                        )
                    )

    # 5. ViT-B/16 slow learner on CUB-200 and ImageNet-R (12 configs)
    for short in ("cub", "inr"):
        dataset, root, n_tasks, n_classes = TRANSFER_SPECS[short]
        seen_orders: set[int] = set()
        for order_id, order_seed, seed in t_seeds:
            if order_id in seen_orders:
                continue
            seen_orders.add(order_id)
            for arm in ("u", "m"):
                run_id = f"vitb_{short}_o{order_id}_s{seed}_{arm}"
                items.append(
                    (
                        run_id,
                        _base_config(
                            run_id=run_id,
                            dataset=dataset,
                            dataset_root=root,
                            n_experiences=n_tasks,
                            seed=seed,
                            pipeline="vitb",
                            num_classes=n_classes,
                            input_protocol="native",
                            class_order_seed=order_seed,
                            mem_size=1000,
                            mse_mask=MASKS[arm],
                            lr=1e-4,
                            head_lr=1e-2,
                            epochs=50,
                            grad_checkpointing=True,
                            metadata={
                                "suite": "vitb_slow_learner",
                                "dataset": short,
                                "order_id": order_id,
                                "order_seed": order_seed,
                                "pipeline": "vitb",
                                "arm": arm,
                            },
                        ),
                    )
                )

    # 6. ViT checkpoint controls: DeiT-Tiny (IN-1K) and ViT-Tiny (IN-21K-only) (36 configs)
    for order_id in (1, 2, 3):
        seed = C100_SEEDS[order_id][0]
        for ckpt in ("deit", "v21k"):
            for arm in ("u", "m"):
                run_id = f"ckpt_c100_o{order_id}_s{seed}_{ckpt}_{arm}"
                items.append(
                    (
                        run_id,
                        _base_config(
                            run_id=run_id,
                            dataset="cifar100",
                            dataset_root="data",
                            n_experiences=10,
                            seed=seed,
                            pipeline=ckpt,
                            num_classes=100,
                            input_protocol="imagenet224",
                            fixed_class_order_path=f"configs/class_orders/cifar100_order{order_id}.json",
                            mse_mask=MASKS[arm],
                            metadata={"suite": "checkpoint_controls", "dataset": "cifar100", "order_id": order_id, "pipeline": ckpt, "arm": arm},
                        ),
                    )
                )
    for order_id, seeds in IN100_SUPPORT_SEEDS.items():
        for seed in seeds[:2]:
            for ckpt in ("deit", "v21k"):
                for arm in ("u", "m"):
                    run_id = f"ckpt_in100_o{order_id}_s{seed}_{ckpt}_{arm}"
                    items.append(
                        (
                            run_id,
                            _base_config(
                                run_id=run_id,
                                dataset="imagenet100",
                                dataset_root="data/imagenet-100",
                                n_experiences=10,
                                seed=seed,
                                pipeline=ckpt,
                                num_classes=100,
                                input_protocol="native",
                                fixed_class_order_path=f"configs/class_orders/imagenet100_support_order{order_id}.json",
                                mse_mask=MASKS[arm],
                                metadata={"suite": "checkpoint_controls", "dataset": "imagenet100", "order_id": order_id, "pipeline": ckpt, "arm": arm},
                            ),
                        )
                    )

    return items


SUITES = {
    "cifar100_component": suite_cifar100_component,
    "imagenet100_support": suite_imagenet100_support,
    "imagenet100_normmatch": suite_imagenet100_normmatch,
    "component_probe": suite_component_probe,
    "four_arm": suite_four_arm,
    "static_beta": suite_static_beta,
    "imagenet100_offsets": suite_imagenet100_offsets,
    "recipes_transfer": suite_recipes_transfer,
}


def generate_suite(name: str, out_dir: Path) -> list[Path]:
    """Generate and validate all YAML configs for a named suite."""
    target = out_dir / name
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for run_id, cfg in SUITES[name]():
        validated = validate_config(copy.deepcopy(cfg))
        path = target / f"{run_id}.yaml"
        dump_config(validated, path)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate YAML configs for main-text controlled vision suites."
    )
    parser.add_argument(
        "--suite",
        required=True,
        choices=[*sorted(SUITES.keys()), "all"],
        help="Suite name to generate, or 'all'.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("configs/generated"),
        help="Output base directory for generated YAMLs.",
    )
    args = parser.parse_args()

    selected = sorted(SUITES.keys()) if args.suite == "all" else [args.suite]
    total = 0
    for suite_name in selected:
        paths = generate_suite(suite_name, args.out_dir)
        total += len(paths)
        print(f"[generate] {suite_name}: {len(paths)} configs -> {args.out_dir / suite_name}")
    print(f"[done] total={total} configs")


if __name__ == "__main__":
    main()
