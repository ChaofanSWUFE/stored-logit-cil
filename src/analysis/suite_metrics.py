"""Paired analysis for completed vision suites using metrics.jsonl outputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import yaml

from src.analysis.stats import paired_summary
from src.metrics import compute_fourway_outcomes

OUTCOMES = (
    "faa",
    "aia_time",
    "af",
    "acquisition",
    "final_old_accuracy",
    "within_task_accuracy",
    "task_prediction_accuracy",
    "oracle_gap",
    "competition_ratio",
    "wrong_class_only",
    "both_wrong",
)

DEFAULT_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("m", "u"),
    ("mf_b50", "u_b50"),
    ("mf_b10", "u_b10"),
    ("ma_b50", "mf_b50"),
    ("ma_b10", "mf_b10"),
    ("nm", "u"),
    ("sn", "m"),
    ("u", "sf"),
    ("sf", "m"),
    ("u", "sn"),
    ("klm", "klu"),
    ("klsn", "klu"),
    ("klsn", "klm"),
    ("klm_nm", "klm"),
    ("klm_nm", "klu"),
    ("m_b2", "u"),
    ("m_b8", "u"),
    ("m_b32", "u"),
    ("m_b2", "m"),
)


def read_run_outcomes(run_dir: Path) -> dict[str, float]:
    """Read trajectory and final-state diagnostic metrics from one run directory."""
    metrics_path = run_dir / "metrics.jsonl"
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Empty metrics.jsonl in {run_dir}")

    # Reconstruct trajectory metrics directly from per-task curves.
    aia_curve = [float(r["aia"]) for r in rows]
    af_curve = [float(r["af"]) for r in rows]
    cur_curve = [float(r["current_task_accuracy"]) for r in rows]
    old_curve = [float(r["old_task_accuracy_mean"]) for r in rows]
    last = rows[-1]
    w = float(last["within_task_accuracy"])
    a = float(last["aia"])
    t_pred = float(last["task_prediction_accuracy"])
    fourway = compute_fourway_outcomes(a, w, t_pred)

    return {
        "faa": a,
        "aia_time": fmean(aia_curve),
        "af": af_curve[-1],
        "acquisition": fmean(cur_curve),
        "final_old_accuracy": old_curve[-1],
        "within_task_accuracy": w,
        "task_prediction_accuracy": t_pred,
        "oracle_gap": fourway["wrong_task_only"],
        "competition_ratio": fourway["competition_ratio"],
        "wrong_class_only": fourway["wrong_class_only"],
        "both_wrong": fourway["both_wrong"],
    }


def _collect_suite_table(
    configs_dir: Path,
) -> dict[tuple[str, str, str, int, int], dict[str, str]]:
    """Group configs by (suite, dataset, pipeline, order_id, seed) -> {arm: run_id}.

    Raises ValueError if two configs map to the same (cell, arm), so runs from
    different experimental suites can never silently overwrite each other.
    """
    table: dict[tuple[str, str, str, int, int], dict[str, str]] = defaultdict(dict)
    for cfg_path in sorted(configs_dir.glob("*.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        meta = cfg.get("metadata") or {}
        suite = str(meta.get("suite", ""))
        key = (
            suite,
            str(meta.get("dataset", cfg["dataset"])),
            str(meta.get("pipeline", cfg["model"]["backbone"])),
            int(meta.get("order_id", 1)),
            int(cfg["seed"]),
        )
        arm = str(meta.get("arm", cfg["baseline"]["mse_mask"]))
        run_id = str(cfg["run_id"])
        if arm in table[key] and table[key][arm] != run_id:
            raise ValueError(
                f"Duplicate config cell key={key} arm='{arm}': "
                f"{table[key][arm]} vs {run_id}"
            )
        table[key][arm] = run_id
    return table


def analyze_suite(
    configs_dir: Path,
    runs_dir: Path,
    contrasts: tuple[tuple[str, str], ...] = DEFAULT_CONTRASTS,
) -> dict[str, Any]:
    """Compute paired contrasts (averaged over complete seed sets within each order).

    Only orders for which every expected (order_id, seed) pair has completed
    outputs for both arms are included in cross-order summaries. Missing runs and
    incomplete orders are recorded under ``report["coverage"]`` and never filled
    with partial data.
    """
    table = _collect_suite_table(configs_dir)

    # Group by (suite, dataset, pipeline) -> arm -> order_id -> {seed: run_id}
    grouped_arms: dict[tuple[str, str, str], dict[str, dict[int, dict[int, str]]]] = (
        defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    )
    for (suite, dataset, pipeline, order_id, seed), arms in sorted(table.items()):
        for arm, run_id in arms.items():
            grouped_arms[(suite, dataset, pipeline)][arm][order_id][seed] = run_id

    report: dict[str, Any] = {"contrasts": {}, "coverage": {}}
    for (suite, dataset, pipeline), arms_map in sorted(grouped_arms.items()):
        for treat, ctrl in contrasts:
            if treat not in arms_map or ctrl not in arms_map:
                continue
            t_orders, c_orders = arms_map[treat], arms_map[ctrl]
            # Expected paired (order_id, seed) units present in the config table for both arms.
            exp_seeds: dict[int, set[int]] = {}
            for oid in sorted(set(t_orders) | set(c_orders)):
                seeds = set(t_orders.get(oid, {})) & set(c_orders.get(oid, {}))
                if seeds:
                    exp_seeds[oid] = seeds
            if not exp_seeds:
                continue

            per_order_diffs: dict[int, list[dict[str, float]]] = {}
            incomplete_orders: list[int] = []
            missing_run_ids: set[str] = set()
            for oid, expected in sorted(exp_seeds.items()):
                pairs: list[tuple[dict[str, float], dict[str, float]]] = []
                order_ok = True
                for seed in sorted(expected):
                    t_id = t_orders[oid][seed]
                    c_id = c_orders[oid][seed]
                    t_path = runs_dir / t_id / "metrics.jsonl"
                    c_path = runs_dir / c_id / "metrics.jsonl"
                    if not t_path.is_file() or not c_path.is_file():
                        order_ok = False
                        if not t_path.is_file():
                            missing_run_ids.add(t_id)
                        if not c_path.is_file():
                            missing_run_ids.add(c_id)
                        continue
                    a = read_run_outcomes(runs_dir / t_id)
                    b = read_run_outcomes(runs_dir / c_id)
                    pairs.append((a, b))
                if order_ok and len(pairs) == len(expected):
                    per_order_diffs[oid] = [
                        {m: a[m] - b[m] for m in OUTCOMES} for a, b in pairs
                    ]
                else:
                    incomplete_orders.append(oid)

            key_parts = ([suite] if suite else []) + [dataset, pipeline]
            key = f"{'|'.join(key_parts)}|{treat}-{ctrl}"
            report["coverage"][key] = {
                "orders_expected": len(exp_seeds),
                "orders_included": len(per_order_diffs),
                "incomplete_orders": incomplete_orders,
                "missing_runs": sorted(missing_run_ids),
            }
            if not per_order_diffs:
                continue
            per_order = {
                oid: {m: fmean(d[m] for d in diffs) for m in OUTCOMES}
                for oid, diffs in sorted(per_order_diffs.items())
            }
            report["contrasts"][key] = {
                m: paired_summary([per_order[oid][m] for oid in sorted(per_order)], scale=100.0)
                for m in OUTCOMES
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze paired contrasts for a generated vision suite."
    )
    parser.add_argument("--configs-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = analyze_suite(args.configs_dir, args.runs_dir)
    for key, stats_map in sorted(report["contrasts"].items()):
        faa = stats_map["faa"]
        gap = stats_map["oracle_gap"]
        w = stats_map["within_task_accuracy"]
        t_pred = stats_map["task_prediction_accuracy"]
        ci = faa.get("ci95")
        ci_str = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""
        cov = report["coverage"][key]
        warn = (
            f"  WARNING: {len(cov['incomplete_orders'])}/{cov['orders_expected']} orders incomplete"
            if cov["incomplete_orders"]
            else ""
        )
        print(
            f"{key:52s} n={faa['n']:2d} dFAA={faa['mean']:+6.2f}{ci_str} "
            f"({faa['n_pos']}/{faa['n']}) dW={w['mean']:+6.2f} "
            f"dT={t_pred['mean']:+6.2f} dG={gap['mean']:+6.2f}{warn}"
        )
    all_missing = sorted(
        {r for cov in report["coverage"].values() for r in cov["missing_runs"]}
    )
    skipped_keys = [
        k
        for k, cov in sorted(report["coverage"].items())
        if cov["orders_included"] == 0
    ]
    if all_missing or skipped_keys:
        print(
            f"WARNING: {len(all_missing)} run directories missing metrics.jsonl; "
            f"{len(skipped_keys)} contrasts omitted due to incomplete orders. "
            "See 'coverage' in the JSON report."
        )
        for key in skipped_keys:
            print(f"  omitted: {key} -> missing_runs={report['coverage'][key]['missing_runs'][:6]}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
