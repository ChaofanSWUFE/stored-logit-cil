"""Paired 5-order analysis for the text intent classification experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

from src.analysis.stats import paired_summary

SEEDS = (0, 1, 2, 3, 4)
OUTCOMES = ("faa", "acquisition", "af", "w_final", "gap_final")


def _load_outcome(path: Path, *, arm: str, seed: int, n_tasks: int, dataset: str, model: str) -> tuple[dict[str, float], list[int]]:
    rec = json.loads(path.read_text(encoding="utf-8"))
    if (rec["arm"], rec["seed"], rec["smoke"], rec["dataset"], rec["model"]) != (
        arm,
        seed,
        False,
        dataset,
        model,
    ):
        raise ValueError(f"Metadata mismatch in {path}")
    cil, til = rec["cil"], rec["til"]
    if len(cil) != n_tasks:
        raise ValueError(f"{path} has {len(cil)} tasks; expected {n_tasks}")
    faa = fmean(cil[-1]) / 100.0
    w = fmean(til[-1]) / 100.0
    return (
        {
            "faa": faa,
            "acquisition": fmean(cil[t][t] for t in range(n_tasks)) / 100.0,
            "af": fmean(max(cil[k][t] for k in range(t, n_tasks)) - cil[-1][t] for t in range(n_tasks - 1)) / 100.0,
            "w_final": w,
            "gap_final": w - faa,
        },
        rec["class_order"],
    )


def analyze_text_dir(
    results_dir: Path,
    *,
    dataset: str,
    model: str,
    n_tasks: int,
    arms: tuple[str, ...],
) -> dict[str, object]:
    """Summarize paired contrasts across the 5 class orders."""
    runs: dict[tuple[str, int], dict[str, float]] = {}
    orders: dict[int, list[int]] = {}
    for seed in SEEDS:
        for arm in arms:
            path = results_dir / f"{arm}_s{seed}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing text run output: {path}")
            vals, order = _load_outcome(
                path, arm=arm, seed=seed, n_tasks=n_tasks, dataset=dataset, model=model
            )
            if orders.setdefault(seed, order) != order:
                raise ValueError(f"Class-order mismatch across arms for seed {seed}")
            runs[(arm, seed)] = vals

    pairs = [("m", "u")]
    if set(arms) >= {"u", "m", "sn", "sf"}:
        pairs.extend([("sn", "m"), ("u", "sf"), ("sf", "m"), ("u", "sn")])

    report: dict[str, object] = {"dataset": dataset, "model": model, "contrasts": {}}
    contrasts_map: dict[str, object] = {}
    for left, right in pairs:
        contrasts_map[f"{left}-{right}"] = {
            k: paired_summary([runs[(left, s)][k] - runs[(right, s)][k] for s in SEEDS], scale=100.0)
            for k in OUTCOMES
        }
    report["contrasts"] = contrasts_map
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze paired 5-order text classification results."
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("clinc", "banking77"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arms", nargs="+", default=["u", "m"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    n_tasks = 15 if args.dataset == "clinc" else 7
    report = analyze_text_dir(
        args.results_dir,
        dataset=args.dataset,
        model=args.model,
        n_tasks=n_tasks,
        arms=tuple(args.arms),
    )
    for name, metrics_map in report["contrasts"].items():  # type: ignore[union-attr]
        faa = metrics_map["faa"]
        gap = metrics_map["gap_final"]
        ci = faa.get("ci95")
        ci_str = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""
        print(
            f"{args.dataset}|{args.model}|{name:6s} dFAA={faa['mean']:+6.2f}{ci_str} "
            f"({faa['n_pos']}/{faa['n']}) dG={gap['mean']:+6.2f}"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
