"""Standalone class-incremental text classification script (CLINC150 and Banking77)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# dataset -> (num_classes, num_tasks, classes_per_task, buffer_size, n_train, n_test)
DATASETS: dict[str, tuple[int, int, int, int, int, int]] = {
    "clinc": (150, 15, 10, 750, 15000, 4500),
    "banking77": (77, 7, 11, 385, 10003, 3080),
}
EPOCHS = 5
BATCH_SIZE = 32
MAX_LEN = 32
ALPHA = 0.1
BETA = 0.5
LR_ENCODER = 3e-5
LR_HEAD = 1e-3
OOS_NAME = "oos"


def load_parquet_split(path: Path, intent_names: list[str]) -> tuple[list[str], np.ndarray]:
    """Load text examples and integer intent IDs, dropping the out-of-scope class."""
    table = pq.read_table(path).to_pydict()
    keep = [i for i, y in enumerate(table["intent"]) if intent_names[y] != OOS_NAME]
    texts = [table["text"][i] for i in keep]
    labels = np.array([table["intent"][i] for i in keep])
    return texts, labels


class TextClassifier(torch.nn.Module):
    """Transformer encoder with a fixed C-way linear head on the CLS token."""

    def __init__(self, model_name: str, num_classes: int) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state[:, 0]
        return self.head(hidden)


@torch.no_grad()
def evaluate_text(
    net: TextClassifier,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    n_seen_tasks: int,
    classes_per_task: int,
) -> tuple[list[float], list[float]]:
    """Return per-task Class-IL and Task-IL accuracies (percentages)."""
    net.eval()
    logits = torch.cat(
        [
            net(input_ids[i : i + 256], attention_mask[i : i + 256])
            for i in range(0, len(input_ids), 256)
        ]
    )
    cil: list[float] = []
    til: list[float] = []
    for task in range(n_seen_tasks):
        sel = (labels // classes_per_task) == task
        seen = logits[sel, : n_seen_tasks * classes_per_task]
        cil.append(100.0 * float((seen.argmax(dim=1) == labels[sel]).float().mean().item()))
        start = task * classes_per_task
        within = logits[sel, start : start + classes_per_task]
        til.append(
            100.0
            * float((within.argmax(dim=1) + start == labels[sel]).float().mean().item())
        )
    net.train()
    return cil, til


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run stored-logit replay on text intent classification."
    )
    parser.add_argument("--arm", choices=("u", "m", "sn", "sf"), required=True)
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="clinc")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Directory with train/test parquet and intent_names.json.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--device", default=None, help="Device string (defaults to cuda if available).")
    parser.add_argument("--smoke", action="store_true", help="Run only 2 tasks and 1 epoch.")
    args = parser.parse_args()

    n_classes, n_tasks_full, cpt, buffer_size, n_train, n_test = DATASETS[args.dataset]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    intent_names = json.loads((args.data / "intent_names.json").read_text(encoding="utf-8"))
    train_x, train_y = load_parquet_split(args.data / "train.parquet", intent_names)
    test_x, test_y = load_parquet_split(args.data / "test.parquet", intent_names)
    kept_classes = sorted(set(train_y.tolist()))
    if len(kept_classes) != n_classes or len(train_x) != n_train or len(test_x) != n_test:
        raise ValueError(
            f"Unexpected split counts for {args.dataset}: "
            f"classes={len(kept_classes)}, train={len(train_x)}, test={len(test_x)}."
        )

    order = np.random.RandomState(args.seed).permutation(kept_classes)
    remap = {int(c): idx for idx, c in enumerate(order)}
    train_y = np.array([remap[int(c)] for c in train_y])
    test_y = np.array([remap[int(c)] for c in test_y])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tr = tokenizer(train_x, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    te = tokenizer(test_x, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    tr_ids, tr_mask = tr["input_ids"].to(device), tr["attention_mask"].to(device)
    te_ids, te_mask = te["input_ids"].to(device), te["attention_mask"].to(device)
    tr_y = torch.tensor(train_y, device=device)
    te_y = torch.tensor(test_y, device=device)

    net = TextClassifier(args.model, n_classes).to(device).train()
    optimizer = torch.optim.AdamW(
        [
            {"params": net.encoder.parameters(), "lr": LR_ENCODER},
            {"params": net.head.parameters(), "lr": LR_HEAD},
        ],
        weight_decay=0.0,
    )

    buf_idx = torch.zeros(buffer_size, dtype=torch.long, device=device)
    buf_logits = torch.zeros(buffer_size, n_classes, device=device)
    buf_task = torch.zeros(buffer_size, dtype=torch.long, device=device)
    n_stored = 0
    n_seen_examples = 0
    cols = torch.arange(n_classes, device=device)

    cil_matrix: list[list[float]] = []
    til_matrix: list[list[float]] = []
    n_tasks = 2 if args.smoke else n_tasks_full
    epochs = 1 if args.smoke else EPOCHS

    for task in range(n_tasks):
        task_idx = torch.nonzero((tr_y // cpt) == task).squeeze(1)
        for epoch in range(epochs):
            perm = task_idx[torch.randperm(len(task_idx), device=device)]
            for start in range(0, len(perm), BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                logits = net(tr_ids[idx], tr_mask[idx])
                loss = F.cross_entropy(logits, tr_y[idx])
                if n_stored > 0:
                    pick = torch.randint(0, n_stored, (BATCH_SIZE,), device=device)
                    ridx = buf_idx[pick]
                    rlogits = net(tr_ids[ridx], tr_mask[ridx])
                    err = (rlogits - buf_logits[pick]) ** 2
                    if args.arm != "u":
                        support = cols[None, :] < ((buf_task[pick] + 1) * cpt)[:, None]
                        seen_now = cols < (task + 1) * cpt
                        if args.arm == "sn":
                            support = support | seen_now[None, :]
                        elif args.arm == "sf":
                            support = support | ~seen_now[None, :]
                        err = err * support.float()
                    loss = loss + ALPHA * F.cross_entropy(rlogits, tr_y[ridx]) + BETA * err.mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if epoch == epochs - 1:
                    stored = logits.detach()
                    for j in range(len(idx)):
                        n_seen_examples += 1
                        slot = (
                            n_stored
                            if n_stored < buffer_size
                            else random.randrange(n_seen_examples)
                        )
                        if slot < buffer_size:
                            buf_idx[slot] = idx[j]
                            buf_logits[slot] = stored[j]
                            buf_task[slot] = task
                            n_stored = min(n_stored + 1, buffer_size)

        cil, til = evaluate_text(net, te_ids, te_mask, te_y, task + 1, cpt)
        cil_matrix.append(cil)
        til_matrix.append(til)
        print(
            f"task {task + 1}/{n_tasks}: Class-IL {np.mean(cil):.2f}  Task-IL {np.mean(til):.2f}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": args.arm,
        "seed": args.seed,
        "model": args.model,
        "dataset": args.dataset,
        "smoke": args.smoke,
        "recipe": {
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "max_len": MAX_LEN,
            "buffer_size": buffer_size,
            "alpha": ALPHA,
            "beta": BETA,
            "lr_encoder": LR_ENCODER,
            "lr_head": LR_HEAD,
            "n_tasks": n_tasks_full,
            "classes_per_task": cpt,
        },
        "class_order": [int(c) for c in order],
        "cil": cil_matrix,
        "til": til_matrix,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
