#!/usr/bin/env python3
"""Per-rule PCB design scorecard across expert layouts, random baselines, and checkpoints.

Implements Section 5 ("Measure first"): runs every domain rule metric across a
board split, reports median / p90 / max values on the expert layouts (so rule
budgets are calibrated to what engineers actually satisfy), and optionally
compares against random-legal rollouts or a trained SCPT-RL checkpoint.

Usage::

    python scripts/scorecard.py --config configs/expanded.yaml --split all --random-episodes 1
    python scripts/scorecard.py --config configs/expanded.yaml --checkpoint runs/exp/checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pcb_parser

from scpt.env.pcb_env import EnvConfig, PcbPlacementEnv, env_config_from_ns
from scpt.rules import RuleConfig, evaluate_board_rules
from scpt.semantics import annotate_design_semantics
from scpt.utils import load_cfg


METRIC_SPECS: list[tuple[str, str, str, str]] = [
    # (label, metric_key, count_key, units)
    ("Edge clearance viol",   "edge_clearance_viol_mm",      "n_edge_checked",  "mm"),
    ("Keepout overlap",       "keepout_overlap_mm2",         "n_keepout_zones", "mm²"),
    ("HV creepage viol",      "hv_creepage_viol_mm2",        "n_hv_parts",      "mm²"),
    ("Edge-IO edge dist",     "edge_io_mean_mm",             "n_edge_io",       "mm"),
    ("Decap -> IC power pin", "decap_mean_dist_mm",          "n_decap",         "mm"),
    ("Bulk cap -> reg/conn",  "bulk_cap_mean_dist_mm",       "n_bulk_cap",      "mm"),
    ("Protection -> conn",    "protection_mean_dist_mm",     "n_protection",    "mm"),
    ("Prot order viol rate",  "protection_order_viol_rate",  "n_protection_order_checked", "frac"),
    ("Domain hull overlap",   "domain_hull_overlap_frac",    "n_analog",        "frac"),
    ("Domain intrusion rate", "domain_intrusion_rate",       "n_analog",        "frac"),
    ("Crystal -> IC pin",     "crystal_mean_dist_mm",        "n_crystal",       "mm"),
    ("Diff-pair asym",        "diff_pair_asym_mm",           "n_diff_pairs",    "mm"),
    ("Orient inconsistency",  "orient_inconsistency",        "n_edge_checked",  "frac"),
    ("Thermal crowding",      "thermal_crowding",            "n_hot_parts",     "score"),
]

NORM_COST_KEYS: list[str] = [
    "c_edge_clearance",
    "c_keepout",
    "c_hv_creepage",
    "c_edge_io",
    "c_decap",
    "c_bulk_cap",
    "c_protection",
    "c_domain_sep",
    "c_crystal",
    "c_diff_pair",
    "c_orient",
    "c_thermal",
]


def _resolve_boards(args) -> list[str]:
    if args.boards:
        return list(args.boards)
    cfg = load_cfg(args.config)
    train_b = list(getattr(cfg.env, "board_paths", []))
    eval_b = list(getattr(cfg.eval, "board_paths", [])) if hasattr(cfg, "eval") else []
    if args.split == "train":
        return train_b
    if args.split == "eval":
        return eval_b
    seen: set[str] = set()
    merged: list[str] = []
    for p in train_b + eval_b:
        if p not in seen:
            seen.add(p)
            merged.append(p)
    return merged


def _summarize(scores: list[dict[str, Any]], key: str, count_key: str) -> dict[str, Any]:
    vals = [
        float(s[key])
        for s in scores
        if s.get(key) is not None and int(s.get(count_key, 1)) > 0 and math.isfinite(float(s[key]))
    ]
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def _fmt(v: float | None, prec: int = 2) -> str:
    if v is None:
        return "   n/a"
    return f"{v:6.{prec}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-rule PCB design scorecard")
    parser.add_argument("--config", default="configs/expanded.yaml", help="YAML config")
    parser.add_argument("--split", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--boards", nargs="+", default=[])
    parser.add_argument("--random-episodes", type=int, default=0, help="Compare against N random-legal rollouts")
    parser.add_argument("--checkpoint", default=None, help="Optional trained checkpoint to compare against expert")
    parser.add_argument("--lock-mechanical", action="store_true", help="Lock enclosure parts during random/policy rollouts")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    boards = _resolve_boards(args)
    rcfg = RuleConfig()

    expert_scores: list[dict[str, Any]] = []
    random_scores: list[dict[str, Any]] = []
    policy_scores: list[dict[str, Any]] = []

    cfg = load_cfg(args.config) if Path(args.config).is_file() else None
    if cfg is not None:
        env_cfg = env_config_from_ns(cfg.env)
    else:
        env_cfg = EnvConfig(
            grid_resolution_mm=0.5,
            max_grid_cells=12000,
            min_spacing_mm=0.2,
            n_rotations=4,
            mask_geometry="courtyard_fallback",
            filter_non_components=True,
        )
    if args.lock_mechanical:
        env_cfg.lock_mechanical_parts = True

    loaded_model = None
    if args.checkpoint and cfg is not None:
        import sys
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from scripts.eval import _build_and_load
        loaded_model = _build_and_load(args.checkpoint, cfg)

    for bp in boards:
        env = PcbPlacementEnv(bp, env_cfg)
        expert_design = json.loads(env._expert_json)
        sem = annotate_design_semantics(expert_design)
        es = evaluate_board_rules(expert_design, sem, rcfg)
        es["board"] = bp
        expert_scores.append(es)

        if args.random_episodes > 0:
            rng = np.random.default_rng(42)
            for _ in range(args.random_episodes):
                obs, _ = env.reset(seed=42)
                done = False
                while not done:
                    legal = np.flatnonzero(obs["action_mask"] > 0.5)
                    if len(legal) == 0:
                        break
                    obs, _, t, tr, _ = env.step(int(rng.choice(legal)))
                    done = t or tr
                rs = evaluate_board_rules(env.current_design(), sem, rcfg)
                rs["board"] = bp
                random_scores.append(rs)

        if loaded_model is not None:
            from scpt.training.eval_utils import evaluate_episode
            enc, pol, _vh, _lam, _cn, d_m, pd_m, _nr = loaded_model
            pol.eval()
            enc.eval()
            evaluate_episode(pol, enc, env, d=d_m, pair_dim=pd_m, stochastic=False, precision="fp32")
            ps = evaluate_board_rules(env.current_design(), sem, rcfg)
            ps["board"] = bp
            policy_scores.append(ps)

    print("\n" + "=" * 96)
    print(f"SCPT-RL Per-Rule PCB Scorecard ({len(boards)} boards, split={args.split})")
    print("=" * 96)
    header = f"{'Rule':24s} {'Boards':>6s} | {'Exp p50':>7s} {'Exp p90':>7s} {'Exp mean':>8s}"
    if random_scores:
        header += f" | {'Rand p50':>8s} {'Rand mean':>9s}"
    if policy_scores:
        header += f" | {'Pol p50':>8s} {'Pol mean':>9s}"
    header += "  (units)"
    print(header)
    print("-" * len(header))

    summary_out: dict[str, Any] = {"n_boards": len(boards), "rules": {}, "norm_costs_p90": {}}
    for label, key, ckey, units in METRIC_SPECS:
        esum = _summarize(expert_scores, key, ckey)
        prec = 3 if units == "frac" else 2
        row = f"{label:24s} {esum['n']:6d} | {_fmt(esum['p50'], prec):>7s} {_fmt(esum['p90'], prec):>7s} {_fmt(esum['mean'], prec):>8s}"
        entry: dict[str, Any] = {"expert": esum}
        if random_scores:
            rsum = _summarize(random_scores, key, ckey)
            row += f" | {_fmt(rsum['p50'], prec):>8s} {_fmt(rsum['mean'], prec):>9s}"
            entry["random"] = rsum
        if policy_scores:
            psum = _summarize(policy_scores, key, ckey)
            row += f" | {_fmt(psum['p50'], prec):>8s} {_fmt(psum['mean'], prec):>9s}"
            entry["policy"] = psum
        row += f"  ({units})"
        print(row)
        summary_out["rules"][key] = entry

    print("\nNormalized Cost Budgets (Expert p50 / p90 across applicable boards):")
    ckey_for_norm = {
        "c_edge_clearance": "n_edge_checked",
        "c_keepout": "n_keepout_zones",
        "c_hv_creepage": "n_hv_parts",
        "c_edge_io": "n_edge_io",
        "c_decap": "n_decap",
        "c_bulk_cap": "n_bulk_cap",
        "c_protection": "n_protection",
        "c_domain_sep": "n_analog",
        "c_crystal": "n_crystal",
        "c_diff_pair": "n_diff_pairs",
        "c_orient": "n_edge_checked",
        "c_thermal": "n_hot_parts",
    }
    for nk in NORM_COST_KEYS:
        esum = _summarize(expert_scores, nk, ckey_for_norm[nk])
        summary_out["norm_costs_p90"][nk] = esum
        line = f"  {nk:18s} (n={esum['n']:2d}): exp_p50={_fmt(esum['p50'], 4)}  exp_p90={_fmt(esum['p90'], 4)}  exp_mean={_fmt(esum['mean'], 4)}"
        if random_scores:
            rsum = _summarize(random_scores, nk, ckey_for_norm[nk])
            line += f"  | rand_mean={_fmt(rsum['mean'], 4)}"
        if policy_scores:
            psum = _summarize(policy_scores, nk, ckey_for_norm[nk])
            line += f"  | pol_mean={_fmt(psum['mean'], 4)}"
        print(line)
    print("=" * 96 + "\n")

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
