"""Multi-seed training and evaluation orchestrator for SCPT-RL.

Runs ``scripts/train.py`` and ``scripts/eval.py`` across multiple seeds
(default: 42, 43, 44) and writes an aggregated ``multi_seed_summary.json``
reporting mean ± std of held-out geometric-mean HPWL ratio, per-board HPWL
ratios, courtyard/pad overlaps, and infeasibility rates.

Usage::

    python scripts/run_seeds.py --config configs/default.yaml \\
        --out-dir runs/v3_seeds --seeds 42 43 44 --no-wandb
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("scpt.run_seeds")


def _mean_std(vals: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    mean = sum(clean) / len(clean)
    if len(clean) < 2:
        return {"mean": mean, "std": 0.0, "n": len(clean)}
    var = sum((x - mean) ** 2 for x in clean) / (len(clean) - 1)
    return {"mean": mean, "std": math.sqrt(var), "n": len(clean)}


def aggregate_seed_results(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed ``eval.py`` JSON payloads into mean ± std statistics."""
    gmeans = [r["hpwl_ratio_gmean"] for r in seed_results if r.get("hpwl_ratio_gmean") is not None]
    overlaps = [r["mean_overlap_mm2"] for r in seed_results if r.get("mean_overlap_mm2") is not None]
    infeas = [r["infeasible_rate"] for r in seed_results if r.get("infeasible_rate") is not None]
    bc_losses = [r["bc_eval_loss"] for r in seed_results if r.get("bc_eval_loss") is not None]

    per_board_buckets: dict[str, dict[str, list[float]]] = {}
    for res in seed_results:
        for b in res.get("per_board", []):
            name = Path(b["board"]).stem
            bucket = per_board_buckets.setdefault(
                name,
                {"hpwl_ratio": [], "final_overlap_mm2": [], "final_pad_overlap_mm2": [], "infeasible_rate": []},
            )
            if b.get("hpwl_ratio") is not None:
                bucket["hpwl_ratio"].append(float(b["hpwl_ratio"]))
            if b.get("final_overlap_mm2") is not None:
                bucket["final_overlap_mm2"].append(float(b["final_overlap_mm2"]))
            if b.get("final_pad_overlap_mm2") is not None:
                bucket["final_pad_overlap_mm2"].append(float(b["final_pad_overlap_mm2"]))
            if b.get("infeasible_rate") is not None:
                bucket["infeasible_rate"].append(float(b["infeasible_rate"]))

    per_board_summary = {
        name: {metric: _mean_std(vals) for metric, vals in metrics.items()}
        for name, metrics in sorted(per_board_buckets.items())
    }

    return {
        "n_seeds": len(seed_results),
        "seeds": [r.get("seed") for r in seed_results],
        "hpwl_ratio_gmean": _mean_std(gmeans),
        "mean_overlap_mm2": _mean_std(overlaps),
        "infeasible_rate": _mean_std(infeas),
        "bc_eval_loss": _mean_std(bc_losses),
        "per_board": per_board_summary,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run multi-seed SCPT-RL training and evaluation")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--out-dir", default="runs/multi_seed", help="Parent output directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Random seeds to run")
    parser.add_argument("--eval-split", choices=["eval", "train", "all"], default="eval")
    parser.add_argument("--random-episodes", type=int, default=3)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--max-runtime-minutes", type=float, default=None)
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_results: list[dict[str, Any]] = []
    for seed in args.seeds:
        seed_dir = out_dir / f"seed_{seed}"
        train_cmd = [
            sys.executable,
            str(repo_root / "scripts" / "train.py"),
            "--config", args.config,
            "--run-dir", str(seed_dir),
            "--seed", str(seed),
        ]
        if args.no_wandb:
            train_cmd.append("--no-wandb")
        if args.max_runtime_minutes is not None:
            train_cmd.extend(["--max-runtime-minutes", str(args.max_runtime_minutes)])

        logger.info("=== Seed %d: training ===", seed)
        subprocess.run(train_cmd, check=True)

        best_ckpt = seed_dir / "checkpoints" / "best.pt"
        ckpt_to_eval = best_ckpt if best_ckpt.exists() else (seed_dir / "checkpoints" / "latest.pt")
        eval_json = seed_dir / "eval_best.json"
        eval_cmd = [
            sys.executable,
            str(repo_root / "scripts" / "eval.py"),
            "--checkpoint", str(ckpt_to_eval),
            "--config", args.config,
            "--split", args.eval_split,
            "--seed", str(seed),
            "--precision", "fp32",
            "--mode", "greedy",
            "--n-episodes", "1",
            "--random-episodes", str(args.random_episodes),
            "--output", str(eval_json),
        ]
        logger.info("=== Seed %d: fp32 greedy evaluation ===", seed)
        subprocess.run(eval_cmd, check=True)

        with eval_json.open() as f:
            seed_results.append(json.load(f))

    summary = aggregate_seed_results(seed_results)
    summary_path = out_dir / "multi_seed_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Multi-seed summary written to %s", summary_path)
    gm = summary["hpwl_ratio_gmean"]
    if gm["mean"] is not None:
        logger.info(
            "Aggregate held-out HPWL/expert gmean (%d seeds): %.3f ± %.3f",
            gm["n"], gm["mean"], gm["std"] or 0.0,
        )
    return summary


if __name__ == "__main__":
    main()
