"""Minimal training runner for stored-logit replay experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.buffer import ReplayBuffer
from src.config import dump_config, load_config
from src.datasets import create_benchmark
from src.losses import (
    derive_support_mask,
    parameter_norm_match,
    replay_logit_kl_loss,
    replay_logit_mse_loss,
    seen_class_cross_entropy,
)
from src.metrics import compute_trajectory_metrics, evaluate_seen_tasks
from src.models import build_model, locate_linear_head_path
from src.probe import add_cross_entropies, component_losses, measure_components


def _get_classes_in_experience(exp: Any) -> list[int]:
    classes = getattr(exp, "classes_in_this_experience", None)
    if classes is not None:
        return sorted(int(c) for c in classes)
    return sorted({int(exp.dataset[i][1]) for i in range(len(exp.dataset))})


def _select_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[train] WARN: CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _create_optimizer(model: nn.Module, train_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    lr = float(train_cfg["lr"])
    head_lr = train_cfg.get("head_lr")
    momentum = float(train_cfg["momentum"])
    weight_decay = float(train_cfg["weight_decay"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Model has no trainable parameters.")
    if head_lr is not None:
        head_prefix = locate_linear_head_path(model) + "."
        head_params = [
            p
            for name, p in model.named_parameters()
            if p.requires_grad and name.startswith(head_prefix)
        ]
        head_ids = {id(p) for p in head_params}
        body_params = [p for p in trainable if id(p) not in head_ids]
        if not head_params or not body_params:
            raise ValueError("head_lr requires both trainable backbone and head parameters.")
        return torch.optim.SGD(
            [
                {"params": body_params, "lr": lr},
                {"params": head_params, "lr": float(head_lr)},
            ],
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    return torch.optim.SGD(
        trainable,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def _write_summary_csv(path: Path, record: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record.keys()))
        writer.writeheader()
        writer.writerow(record)


def train_experiment(
    config: dict[str, Any],
    *,
    output_dir: str | Path = "outputs/runs",
) -> Path:
    """Run one continual-learning experiment from a validated config dictionary."""
    run_id = str(config.get("run_id") or f"{config['dataset']}_{config['model']['backbone']}_s{config['seed']}")
    cfg = dict(config)
    cfg["run_id"] = run_id

    seed = int(cfg["seed"])
    deterministic = bool(cfg.get("deterministic", False))
    if deterministic:
        if torch.cuda.is_available() and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = _select_device(str(cfg["runtime"]["device"]))
    print(
        f"[train] run_id={run_id} dataset={cfg['dataset']} "
        f"backbone={cfg['model']['backbone']} seed={seed} device={device}"
    )

    benchmark, info = create_benchmark(cfg)
    prefix_tasks = cfg.get("prefix_tasks")
    n_tasks = int(prefix_tasks) if prefix_tasks is not None else info.n_experiences
    num_classes = int(cfg["model"]["num_classes"])
    print(f"[train] benchmark={info.dataset} n_tasks={n_tasks} num_classes={num_classes}")

    model = build_model(cfg).to(device)

    train_cfg = cfg["train"]
    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    use_amp = bool(train_cfg["use_amp"])
    num_workers = int(cfg["runtime"]["num_workers"])

    bl = cfg["baseline"]
    mem_size = int(bl["mem_size"])
    alpha = float(bl["alpha"])
    beta = float(bl["beta"])
    distill_loss = str(bl["distill_loss"])
    kl_temperature = float(bl["kl_temperature"])
    mse_mask = str(bl["mse_mask"])
    mse_denominator = str(bl["mse_denominator"])
    use_param_norm_match = bool(bl["parameter_norm_match"])
    ce_on_seen_only = bool(bl["ce_on_seen_classes_only"])
    cur_ce_on_seen_only = bool(bl["current_ce_on_seen_classes_only"])
    component_probe = bool(cfg.get("component_probe", False))
    save_checkpoint = bool(cfg.get("save_checkpoint", False))

    replay_buf = ReplayBuffer(mem_size)
    det_update = bool(cfg.get("replay_deterministic_update", True))
    det_sample = bool(cfg.get("replay_deterministic_sampling", True))
    if det_update or det_sample:
        replay_buf.set_deterministic_rngs(
            update_seed=seed * 1000 + 7 if det_update else None,
            sample_seed=seed * 1000 + 13 if det_sample else None,
        )

    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config_resolved.yaml")

    task_classes_by_id = {
        tid: _get_classes_in_experience(benchmark.train_stream[tid])
        for tid in range(n_tasks)
    }
    class_to_task = {
        class_id: tid
        for tid, class_ids in task_classes_by_id.items()
        for class_id in class_ids
    }

    seen_classes: list[int] = []
    accuracy_matrix: list[list[float]] = []
    metrics_records: list[dict[str, Any]] = []
    replay_composition_records: list[dict[str, Any]] = []
    norm_match_records: list[dict[str, Any]] = []
    probe_records: list[dict[str, Any]] = []

    for task_id in range(n_tasks):
        train_exp = benchmark.train_stream[task_id]
        new_classes = task_classes_by_id[task_id]
        old_classes = list(seen_classes)
        seen_classes.extend(c for c in new_classes if c not in seen_classes)

        print(f"\n[task {task_id}/{n_tasks}] new={len(new_classes)} seen={len(seen_classes)}")

        replay_composition_records.append(
            {
                "run_id": run_id,
                "task_id": task_id,
                "buffer_max_size": mem_size,
                **replay_buf.summarize_composition(
                    old_classes=set(old_classes),
                    new_classes=set(new_classes),
                ),
            }
        )

        optimizer = _create_optimizer(model, train_cfg)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = (
            torch.amp.GradScaler("cuda")
            if use_amp and device.type == "cuda"
            else None
        )
        train_loader = DataLoader(
            train_exp.dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        n_train_batches = len(train_loader)
        model.train()

        for epoch in range(epochs):
            epoch_loss = 0.0
            batch_id = 0
            for batch in train_loader:
                x = batch[0].to(device, non_blocking=True)
                y = batch[1].to(device, non_blocking=True)
                optimizer.zero_grad()
                matched_grads: tuple[torch.Tensor, ...] | None = None

                # Keep current-task forward in AMP when enabled, and compute all losses in FP32.
                with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                    logits = model(x)

                if cur_ce_on_seen_only:
                    loss = seen_class_cross_entropy(logits.float(), y, seen_classes)
                else:
                    loss = F.cross_entropy(logits.float(), y)

                if len(replay_buf) > 0:
                    replay_indices = replay_buf.sample_indices(batch_size)
                    stored_seen_mask: torch.Tensor | None = None
                    support_mask: torch.Tensor | None = None
                    if mse_mask != "none" or component_probe:
                        bx, by, bl_stored, stored_seen_mask = (
                            replay_buf.gather_with_seen_class_masks(replay_indices, device)
                        )
                        if mse_mask != "none":
                            seen_now = torch.zeros(num_classes, device=device, dtype=torch.bool)
                            seen_now[seen_classes] = True
                            support_mask = derive_support_mask(
                                stored_seen_mask, seen_now, mse_mask
                            )
                    else:
                        bx, by, bl_stored = replay_buf.gather(replay_indices, device)

                    bout = model(bx)
                    replay_ce = (
                        seen_class_cross_entropy(bout.float(), by, seen_classes)
                        if ce_on_seen_only
                        else F.cross_entropy(bout.float(), by)
                    )
                    if distill_loss == "kl":
                        selected_distill = replay_logit_kl_loss(
                            bout,
                            bl_stored,
                            support_mask=support_mask,
                            temperature=kl_temperature,
                        )
                    else:
                        selected_distill = replay_logit_mse_loss(
                            bout,
                            bl_stored,
                            seen_class_mask=support_mask,
                            denominator=mse_denominator,
                        )

                    probe_position = (
                        (task_id == 1 and epoch == 0 and batch_id == 0)
                        or (
                            task_id in (0, 1, 2)
                            and epoch == epochs - 1
                            and batch_id == n_train_batches - 1
                        )
                    )
                    if component_probe and probe_position and stored_seen_mask is not None:
                        currently_seen = torch.zeros(num_classes, device=device, dtype=torch.bool)
                        currently_seen[seen_classes] = True
                        probe_losses = add_cross_entropies(
                            component_losses(
                                bout - bl_stored.detach(),
                                stored_seen_mask,
                                currently_seen,
                            ),
                            logits.float(),
                            y,
                            bout.float(),
                            by,
                        )
                        probe_records.append(
                            {
                                "task_id": task_id,
                                "epoch": epoch,
                                "batch_id": batch_id,
                                **measure_components(model, probe_losses),
                            }
                        )

                    effective_distill = selected_distill
                    if use_param_norm_match:
                        full_distill = (
                            replay_logit_kl_loss(bout, bl_stored, temperature=kl_temperature)
                            if distill_loss == "kl"
                            else replay_logit_mse_loss(bout, bl_stored)
                        )
                        trainable_params = tuple(p for p in model.parameters() if p.requires_grad)
                        loss_scale = float(scaler.get_scale()) if scaler is not None else 1.0
                        matched_grads, nm_record = parameter_norm_match(
                            full_distill,
                            selected_distill,
                            trainable_params,
                            loss_scale=loss_scale,
                        )
                        effective_distill = selected_distill.detach() * float(nm_record["scale"])
                        norm_match_records.append(
                            {
                                "task_id": task_id,
                                "epoch": epoch,
                                "batch_id": batch_id,
                                **nm_record,
                            }
                        )

                    loss = loss + alpha * replay_ce + beta * effective_distill

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if matched_grads is not None:
                    injection_scale = beta * (float(scaler.get_scale()) if scaler is not None else 1.0)
                    trainable_params = tuple(p for p in model.parameters() if p.requires_grad)
                    for param, grad in zip(trainable_params, matched_grads, strict=True):
                        if param.grad is None:
                            param.grad = grad.to(dtype=param.dtype) * injection_scale
                        else:
                            param.grad.add_(grad.to(dtype=param.dtype), alpha=injection_scale)

                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                if epoch == epochs - 1:
                    with torch.no_grad():
                        replay_buf.update(
                            x,
                            y,
                            logits.detach(),
                            seen_classes=list(seen_classes),
                        )

                epoch_loss += float(loss.detach().item())
                batch_id += 1

            scheduler.step()
            log_interval = max(1, epochs // 5)
            if epoch == 0 or (epoch + 1) % log_interval == 0:
                avg_loss = epoch_loss / max(batch_id, 1)
                print(f"  epoch {epoch + 1}/{epochs} loss={avg_loss:.4f}")

        if det_update and det_sample:
            print(
                f"  [replay] task {task_id} "
                f"reservoir={replay_buf.reservoir_update_sha256} "
                f"sampler={replay_buf.sampler_state_sha256}"
            )

        # Evaluate without disturbing the training RNG state.
        eval_task_ids = list(range(task_id + 1))
        device_ids = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=device_ids):
            eval_out = evaluate_seen_tasks(
                model,
                benchmark.test_stream,
                eval_task_ids,
                task_classes_by_id,
                class_to_task,
                seen_classes,
                device,
                batch_size=batch_size,
                num_workers=num_workers,
            )

        row = [0.0] * n_tasks
        for k, acc in zip(eval_task_ids, eval_out["task_accuracies"], strict=True):
            row[k] = float(acc)
        accuracy_matrix.append(row)

        partial_traj = compute_trajectory_metrics(
            [r[: task_id + 1] for r in accuracy_matrix]
        )
        metrics_records.append(
            {
                "run_id": run_id,
                "dataset": info.dataset,
                "backbone": str(cfg["model"]["backbone"]),
                "seed": seed,
                "task_id": task_id,
                "aia": round(eval_out["aia"], 6),
                "af": round(partial_traj["af"], 6),
                "current_task_accuracy": round(row[task_id], 6),
                "old_task_accuracy_mean": round(partial_traj["final_old_accuracy"], 6),
                "seen_class_accuracy": round(eval_out["seen_class_accuracy"], 6),
                "within_task_accuracy": round(eval_out["within_task_accuracy"], 6),
                "task_prediction_accuracy": round(eval_out["task_prediction_accuracy"], 6),
                "oracle_gap": round(eval_out["oracle_gap"], 6),
            }
        )
        print(
            f"  [eval] task {task_id}: AIA={eval_out['aia']:.4f} "
            f"W={eval_out['within_task_accuracy']:.4f} "
            f"T={eval_out['task_prediction_accuracy']:.4f} "
            f"G={eval_out['oracle_gap']:.4f}"
        )

        if save_checkpoint:
            torch.save(
                {
                    "task_id": task_id,
                    "model_state_dict": model.state_dict(),
                    "accuracy_matrix": accuracy_matrix,
                },
                run_dir / "checkpoint.pt",
            )

    final_metrics = compute_trajectory_metrics(accuracy_matrix)
    final_eval = metrics_records[-1]
    summary = {
        "run_id": run_id,
        "dataset": info.dataset,
        "backbone": str(cfg["model"]["backbone"]),
        "seed": seed,
        "status": "completed",
        "n_tasks": n_tasks,
        "mse_mask": mse_mask,
        "mse_denominator": mse_denominator,
        "distill_loss": distill_loss,
        "alpha": alpha,
        "beta": beta,
        "parameter_norm_match": use_param_norm_match,
        "faa": round(final_metrics["faa"], 6),
        "aia_time": round(final_metrics["aia_time"], 6),
        "af": round(final_metrics["af"], 6),
        "acquisition": round(final_metrics["acquisition"], 6),
        "old_task_accuracy_mean": round(final_metrics["final_old_accuracy"], 6),
        "new_task_accuracy": round(final_metrics["final_new_accuracy"], 6),
        "within_task_accuracy": final_eval["within_task_accuracy"],
        "task_prediction_accuracy": final_eval["task_prediction_accuracy"],
        "oracle_gap": final_eval["oracle_gap"],
    }

    _write_jsonl(run_dir / "metrics.jsonl", metrics_records)
    _write_summary_csv(run_dir / "summary.csv", summary)
    _write_jsonl(run_dir / "replay_composition.jsonl", replay_composition_records)
    _write_jsonl(run_dir / "norm_match.jsonl", norm_match_records)
    _write_jsonl(run_dir / "component_probe.jsonl", probe_records)

    print(
        f"[done] run_dir={run_dir} FAA={summary['faa']:.4f} "
        f"AF={summary['af']:.4f} W={summary['within_task_accuracy']:.4f} "
        f"T={summary['task_prediction_accuracy']:.4f}"
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a stored-logit continual-learning experiment."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/runs"),
        help="Directory where run artifacts are written.",
    )
    parser.add_argument("--device", type=str, default=None, help="Override runtime.device.")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs.")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Override dataset_root.",
    )
    args = parser.parse_args()

    overrides: dict[str, Any] = {}
    if args.device is not None:
        overrides.setdefault("runtime", {})["device"] = args.device
    if args.epochs is not None:
        overrides.setdefault("train", {})["epochs"] = args.epochs
    if args.dataset_root is not None:
        overrides["dataset_root"] = args.dataset_root

    cfg = load_config(args.config, overrides=overrides or None)
    train_experiment(cfg, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
