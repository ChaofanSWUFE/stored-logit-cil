"""Benchmark factory for the six controlled vision datasets used in the paper."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from avalanche.benchmarks import SplitCIFAR100, nc_benchmark
from avalanche.benchmarks.datasets import ImageNet
from avalanche.benchmarks.utils.classification_dataset import (
    _taskaware_classification_subset,
)
from torchvision import transforms
from torchvision.datasets import ImageFolder

DATASET_ROOT_ENV_VAR = "DATASET_ROOT"
HOLDOUT_SPLIT_SEED = 20261222

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Standard 100-class subset of ILSVRC2012 (10 WordNet superclasses x 10 classes).
IMAGENET100_CLASS_IDS: tuple[int, ...] = (
    # Birds
    7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    # Dogs
    151, 152, 153, 154, 155, 156, 157, 158, 159, 160,
    # Insects
    300, 301, 302, 303, 304, 305, 306, 307, 308, 309,
    # Primates
    365, 366, 367, 368, 369, 370, 371, 372, 373, 374,
    # Fish
    389, 390, 391, 392, 393, 394, 395, 396, 397, 398,
    # Vehicles
    407, 408, 409, 436, 511, 555, 569, 609, 654, 671,
    # Furniture
    423, 424, 559, 765, 831, 832, 833, 834, 835, 846,
    # Food
    924, 925, 926, 927, 928, 929, 930, 931, 932, 933,
    # Musical instruments
    401, 402, 420, 486, 513, 541, 546, 558, 579, 889,
    # Natural scenes / structures
    970, 971, 972, 973, 974, 975, 976, 977, 978, 979,
)

assert len(IMAGENET100_CLASS_IDS) == 100
assert len(set(IMAGENET100_CLASS_IDS)) == 100


@dataclass(frozen=True, slots=True)
class BenchmarkInfo:
    """Metadata describing an instantiated continual-learning benchmark."""

    dataset: str
    n_experiences: int
    seed: int
    dataset_root: Path


class ImageFolderWithFixedClassToIdx(ImageFolder):
    """ImageFolder preserving a pre-defined mapping from WNID directory to global index."""

    def __init__(
        self,
        root: str | Path,
        *,
        class_to_idx: dict[str, int],
        **kwargs: Any,
    ) -> None:
        self._fixed_class_to_idx = dict(class_to_idx)
        super().__init__(root=root, **kwargs)

    def find_classes(self, directory: str | Path) -> tuple[list[str], dict[str, int]]:
        classes = sorted(self._fixed_class_to_idx.keys())
        return classes, self._fixed_class_to_idx


def _imagenet_transforms(*, random_resized_crop: bool) -> tuple[transforms.Compose, transforms.Compose]:
    if random_resized_crop:
        train_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        eval_tf = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.Resize(256, antialias=True),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        eval_tf = transforms.Compose(
            [
                transforms.Resize(256, antialias=True),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return train_tf, eval_tf


def holdout_indices_per_class(
    targets: list[int] | tuple[int, ...],
    per_class: int,
) -> list[int]:
    """Select ``per_class`` deterministic training indices per class for held-out calibration."""
    by_class: dict[int, list[int]] = {}
    for index, target in enumerate(targets):
        by_class.setdefault(int(target), []).append(index)
    rng = random.Random(HOLDOUT_SPLIT_SEED)
    held_out: list[int] = []
    for class_id in sorted(by_class):
        if len(by_class[class_id]) <= per_class:
            raise ValueError(
                f"Class {class_id} has too few samples to hold out {per_class} images."
            )
        held_out.extend(rng.sample(by_class[class_id], per_class))
    return sorted(held_out)


def _load_fixed_class_order(config: dict[str, Any]) -> list[int] | None:
    inline = config.get("fixed_class_order")
    order_path = config.get("fixed_class_order_path")
    if inline is not None and order_path is not None:
        raise ValueError(
            "fixed_class_order and fixed_class_order_path cannot both be set."
        )
    if inline is not None:
        return [int(c) for c in inline]
    if order_path is None:
        return None
    path = Path(str(order_path))
    if not path.is_file():
        raise FileNotFoundError(f"Class-order file not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Class-order file must contain a JSON/YAML list: {path}")
    return [int(c) for c in payload]


def _resolve_dataset_root(config: dict[str, Any]) -> Path:
    raw_root = config.get("dataset_root") or os.environ.get(DATASET_ROOT_ENV_VAR)
    if not raw_root:
        raise ValueError(
            f"No dataset root configured. Set 'dataset_root' or {DATASET_ROOT_ENV_VAR}."
        )
    root = Path(str(raw_root))
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset root does not exist: {root}. "
            "Please download the dataset manually as documented in README.md."
        )
    return root


def _build_class_order(
    *,
    class_count: int,
    seed: int,
    fixed_class_order: list[int] | None,
    dataset_name: str,
) -> list[int]:
    if fixed_class_order is not None:
        if len(fixed_class_order) != class_count or sorted(fixed_class_order) != list(
            range(class_count)
        ):
            raise ValueError(
                f"{dataset_name} fixed_class_order must be a permutation of 0..{class_count - 1}."
            )
        return list(fixed_class_order)
    order = list(range(class_count))
    random.Random(seed).shuffle(order)
    return order


def _stratified_train_test_indices(
    *,
    targets: list[int] | tuple[int, ...],
    seed: int,
    train_fraction: float = 0.8,
) -> tuple[list[int], list[int]]:
    by_class: dict[int, list[int]] = {}
    for idx, target in enumerate(targets):
        by_class.setdefault(int(target), []).append(idx)
    rng = random.Random(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for class_id in sorted(by_class):
        indices = list(by_class[class_id])
        rng.shuffle(indices)
        split_at = max(1, int(round(len(indices) * train_fraction)))
        if len(indices) > 1:
            split_at = min(split_at, len(indices) - 1)
        train_idx.extend(indices[:split_at])
        test_idx.extend(indices[split_at:])
    return sorted(train_idx), sorted(test_idx)


def _collect_subset_indices(
    targets: list[int] | tuple[int, ...],
    class_ids: list[int],
) -> list[int]:
    allowed = set(class_ids)
    return [idx for idx, target in enumerate(targets) if int(target) in allowed]


def _resolve_wnid_root(dataset_root: Path, name: str) -> Path:
    candidate = dataset_root if dataset_root.name == name else dataset_root / name
    if not candidate.is_dir():
        raise FileNotFoundError(
            f"Expected {name} directory with WordNet class folders at: {candidate}"
        )
    if not any(p.is_dir() for p in candidate.iterdir()):
        raise ValueError(f"{name} directory contains no class folders: {candidate}")
    return candidate


def create_benchmark(config: dict[str, Any]) -> tuple[Any, BenchmarkInfo]:
    """Create an Avalanche class-incremental benchmark from a validated config."""
    dataset = str(config["dataset"]).lower()
    seed = int(config["seed"])
    n_experiences = int(config.get("n_experiences", 10))
    order_seed = config.get("class_order_seed")
    class_order_seed = seed if order_seed is None else int(order_seed)
    dataset_split_seed = int(config.get("dataset_split_seed", 0))
    fixed_class_order = _load_fixed_class_order(config)
    input_protocol = str(config.get("input_protocol", "native"))
    holdout_per_class = int(config.get("train_holdout_per_class", 0))
    dataset_root = _resolve_dataset_root(config)

    info = BenchmarkInfo(
        dataset=dataset,
        n_experiences=n_experiences,
        seed=seed,
        dataset_root=dataset_root,
    )

    if dataset == "cifar100":
        if fixed_class_order is not None:
            if len(fixed_class_order) != 100 or len(set(fixed_class_order)) != 100:
                raise ValueError(
                    "cifar100 fixed_class_order must be a permutation of 0..99."
                )
            order = list(fixed_class_order)
        else:
            order = list(range(100))
            random.Random(seed).shuffle(order)
        tf_kwargs: dict[str, Any] = {}
        if input_protocol == "imagenet224":
            train_tf, eval_tf = _imagenet_transforms(random_resized_crop=False)
            tf_kwargs = {"train_transform": train_tf, "eval_transform": eval_tf}
        benchmark = SplitCIFAR100(
            n_experiences=n_experiences,
            seed=seed,
            fixed_class_order=order,
            dataset_root=dataset_root,
            **tf_kwargs,
        )
        return benchmark, info

    if dataset == "imagenet100":
        imagenet_root = dataset_root / "imagenet"
        train_dir = imagenet_root / "train"
        val_dir = imagenet_root / "val"
        if not train_dir.is_dir() or not val_dir.is_dir():
            raise FileNotFoundError(
                f"Expected <root>/imagenet/{{train,val}} under: {dataset_root}. "
                "Use src/data_prep/prepare_imagenet100.py to build this layout."
            )
        if fixed_class_order is not None:
            allowed = set(IMAGENET100_CLASS_IDS)
            if len(fixed_class_order) != 100 or set(fixed_class_order) != allowed:
                raise ValueError(
                    "imagenet100 fixed_class_order must be a permutation of IMAGENET100_CLASS_IDS."
                )
            order = list(fixed_class_order)
        else:
            order = list(IMAGENET100_CLASS_IDS)
            random.Random(seed).shuffle(order)

        train_tf, eval_tf = _imagenet_transforms(random_resized_crop=True)
        wnid_map_path = imagenet_root / "imagenet100_wnid_to_global_idx.json"
        if wnid_map_path.is_file():
            wnid_to_idx = json.loads(wnid_map_path.read_text(encoding="utf-8"))
            train_wnids = {
                p.name for p in train_dir.iterdir() if p.is_dir() and p.name in wnid_to_idx
            }
            val_wnids = {
                p.name for p in val_dir.iterdir() if p.is_dir() and p.name in wnid_to_idx
            }
            present = sorted(train_wnids & val_wnids)
            if not present:
                raise ValueError(
                    "No overlapping WNID directories found in imagenet/{train,val}."
                )
            class_to_idx = {wnid: int(wnid_to_idx[wnid]) for wnid in present}
            train_ds = ImageFolderWithFixedClassToIdx(
                root=train_dir, class_to_idx=class_to_idx
            )
            test_ds = ImageFolderWithFixedClassToIdx(
                root=val_dir, class_to_idx=class_to_idx
            )
        else:
            train_ds = ImageNet(root=imagenet_root)
            test_ds = ImageNet(root=imagenet_root, split="val")

        train_indices = _collect_subset_indices(train_ds.targets, order)
        if holdout_per_class > 0:
            held_out = set(holdout_indices_per_class(train_ds.targets, holdout_per_class))
            train_indices = [idx for idx in train_indices if idx not in held_out]
        test_indices = _collect_subset_indices(test_ds.targets, order)
        benchmark = nc_benchmark(
            _taskaware_classification_subset(train_ds, indices=train_indices),
            _taskaware_classification_subset(test_ds, indices=test_indices),
            n_experiences=n_experiences,
            task_labels=False,
            shuffle=False,
            fixed_class_order=order,
            class_ids_from_zero_from_first_exp=True,
            train_transform=train_tf,
            eval_transform=eval_tf,
        )
        return benchmark, info

    if dataset in {"imagenet-r", "imagenet-a"}:
        root = _resolve_wnid_root(dataset_root, dataset)
        full_ds = ImageFolder(root=root)
        order = _build_class_order(
            class_count=len(full_ds.classes),
            seed=class_order_seed,
            fixed_class_order=fixed_class_order,
            dataset_name=dataset,
        )
        train_idx, test_idx = _stratified_train_test_indices(
            targets=full_ds.targets,
            seed=dataset_split_seed,
        )
        train_tf, eval_tf = _imagenet_transforms(random_resized_crop=True)
        benchmark = nc_benchmark(
            _taskaware_classification_subset(full_ds, indices=train_idx),
            _taskaware_classification_subset(full_ds, indices=test_idx),
            n_experiences=n_experiences,
            task_labels=False,
            shuffle=False,
            fixed_class_order=order,
            class_ids_from_zero_from_first_exp=True,
            train_transform=train_tf,
            eval_transform=eval_tf,
        )
        return benchmark, info

    if dataset in {"cub200", "stanford-cars"}:
        train_tf, eval_tf = _imagenet_transforms(random_resized_crop=True)
        if dataset == "cub200":
            cub_root = dataset_root / "CUB_200_2011"
            image_root = cub_root / "images"
            if not image_root.is_dir():
                raise FileNotFoundError(
                    f"Expected CUB_200_2011/images under: {dataset_root}"
                )
            full_ds = ImageFolder(root=image_root)
            id_to_path = dict(
                line.split()
                for line in (cub_root / "images.txt").read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            train_paths = {
                id_to_path[image_id]
                for image_id, is_train in (
                    line.split()
                    for line in (cub_root / "train_test_split.txt")
                    .read_text(encoding="utf-8")
                    .splitlines()
                    if line.strip()
                )
                if is_train == "1"
            }
            train_idx: list[int] = []
            test_idx: list[int] = []
            for index, (path, _) in enumerate(full_ds.samples):
                rel = Path(path).relative_to(image_root).as_posix()
                (train_idx if rel in train_paths else test_idx).append(index)
            train_base, test_base = full_ds, full_ds
        else:
            train_dir = dataset_root / "train"
            test_dir = dataset_root / "test"
            if not train_dir.is_dir() or not test_dir.is_dir():
                raise FileNotFoundError(
                    f"Expected stanford-cars {{train,test}} folders under: {dataset_root}. "
                    "Use src/data_prep/prepare_stanford_cars.py to prepare this layout."
                )
            train_base = ImageFolder(root=train_dir)
            test_base = ImageFolder(root=test_dir)
            if train_base.class_to_idx != test_base.class_to_idx:
                raise ValueError(
                    "stanford-cars train/ and test/ class mappings do not match."
                )
            train_idx = list(range(len(train_base)))
            test_idx = list(range(len(test_base)))

        order = _build_class_order(
            class_count=len(train_base.classes),
            seed=class_order_seed,
            fixed_class_order=fixed_class_order,
            dataset_name=dataset,
        )
        benchmark = nc_benchmark(
            _taskaware_classification_subset(train_base, indices=train_idx),
            _taskaware_classification_subset(test_base, indices=test_idx),
            n_experiences=n_experiences,
            task_labels=False,
            shuffle=False,
            fixed_class_order=order,
            class_ids_from_zero_from_first_exp=True,
            train_transform=train_tf,
            eval_transform=eval_tf,
        )
        return benchmark, info

    raise ValueError(f"Unsupported dataset: {dataset}")
