"""Export final-model logits on the ImageNet-100 test and held-out calibration splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.datasets import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageFolderWithFixedClassToIdx,
    holdout_indices_per_class,
)
from src.models import build_model

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


@torch.no_grad()
def _collect_logits(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    position_map: dict[int, int],
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    outputs: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True)).float().cpu()
        outputs.append(logits)
        labels.append(torch.tensor([position_map[int(v)] for v in y], dtype=torch.long))
    return torch.cat(outputs).numpy(), torch.cat(labels).numpy()


def export_run_logits(
    run_dir: Path,
    *,
    batch_size: int = 250,
    num_workers: int = 4,
    overwrite: bool = False,
) -> Path:
    """Export ``final_logits.npz`` from a completed run with ``checkpoint.pt``."""
    target = run_dir / "final_logits.npz"
    if target.exists() and not overwrite:
        print(f"[skip] {target} already exists.")
        return target

    cfg_path = run_dir / "config_resolved.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing resolved config: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if str(cfg.get("dataset")).lower() != "imagenet100":
        raise ValueError(f"export_logits currently expects imagenet100, got {cfg.get('dataset')}")
    holdout_per_class = int(cfg.get("train_holdout_per_class", 0))
    if holdout_per_class <= 0:
        raise ValueError(f"{run_dir.name} has train_holdout_per_class={holdout_per_class} <= 0.")

    imagenet_root = Path(str(cfg["dataset_root"])) / "imagenet"
    wnid_map_path = imagenet_root / "imagenet100_wnid_to_global_idx.json"
    wnid_to_idx = {
        k: int(v)
        for k, v in json.loads(wnid_map_path.read_text(encoding="utf-8")).items()
    }
    order_path = Path(str(cfg["fixed_class_order_path"]))
    order = json.loads(order_path.read_text(encoding="utf-8"))
    position_map = {int(class_id): pos for pos, class_id in enumerate(order)}

    payload = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    expected_last_task = int(cfg["n_experiences"]) - 1
    if int(payload["task_id"]) != expected_last_task:
        raise ValueError(
            f"{run_dir.name} checkpoint task_id={payload['task_id']} != {expected_last_task}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    train_ds = ImageFolderWithFixedClassToIdx(
        imagenet_root / "train", class_to_idx=wnid_to_idx, transform=EVAL_TRANSFORM
    )
    val_ds = ImageFolderWithFixedClassToIdx(
        imagenet_root / "val", class_to_idx=wnid_to_idx, transform=EVAL_TRANSFORM
    )
    calib_ds = Subset(train_ds, holdout_indices_per_class(train_ds.targets, holdout_per_class))

    test_logits, test_labels = _collect_logits(
        model, val_ds, position_map, device=device, batch_size=batch_size, num_workers=num_workers
    )
    calib_logits, calib_labels = _collect_logits(
        model, calib_ds, position_map, device=device, batch_size=batch_size, num_workers=num_workers
    )

    recomputed_acc = float((test_logits.argmax(axis=1) == test_labels).mean())
    recorded_acc = float(np.mean(payload["accuracy_matrix"][-1]))
    if abs(recomputed_acc - recorded_acc) > 0.002:
        raise RuntimeError(
            f"{run_dir.name}: recomputed accuracy {recomputed_acc:.4f} differs from "
            f"recorded accuracy {recorded_acc:.4f} by more than 0.2 pp."
        )

    np.savez_compressed(
        target,
        test_logits=test_logits,
        test_labels=test_labels,
        calib_logits=calib_logits,
        calib_labels=calib_labels,
    )
    print(
        f"[export] {run_dir.name}: recomputed={recomputed_acc:.4f} "
        f"recorded={recorded_acc:.4f} -> {target}"
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export final-model test and held-out calibration logits."
    )
    parser.add_argument("run_dirs", type=Path, nargs="+", help="Run directories to export.")
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for run_dir in args.run_dirs:
        export_run_logits(
            run_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
