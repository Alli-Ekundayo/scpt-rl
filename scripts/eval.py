"""SCPT-RL evaluation script.

Evaluates a trained checkpoint against held-out (or specified) KiCad boards and reports:
  - Per-board expert HPWL, greedy/stochastic HPWL, HPWL / expert ratio
  - Per-board true component overlap (mm², min_spacing=0) vs expert overlap
  - Feasibility (terminated normally vs infeasible)
  - Aggregate geometric-mean HPWL ratio and composite selection score
  - Optional uniform random-legal baseline (--random-episodes)
  - BC eval loss vs uniform-random baseline
  - Optional post-placement routing with pcb_router (--route)

Usage::

    python scripts/eval.py --checkpoint runs/scpt-rl/checkpoints/best.pt \\
                           --config configs/default.yaml

    # Evaluate on held-out + training boards with random baseline:
    python scripts/eval.py --checkpoint ... --config configs/default.yaml \\
                           --split all --random-episodes 5 --output results.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from scpt.training.eval_utils import (
    evaluate_episode,
    evaluate_random_baseline,
    prepare_eval_obs,
    select_action,
)
from scpt.utils import (
    configure_torch_backends,
    load_cfg as _load_cfg,
    seed_everything,
    select_device as _select_device,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("scpt.eval")


# ---------------------------------------------------------------------------
# Model construction + checkpoint loading
# ---------------------------------------------------------------------------

def _build_and_load(ckpt_path: str, cfg: SimpleNamespace):
    """Construct models and load weights from checkpoint.

    Returns (encoder, policy, value_heads, lambdas, constraint_names, model_d, model_pair_dim, n_rotations).
    """
    from scpt.model.gnn_encoder import DEFAULT_NODE_DIMS, HeteroPCBEncoder
    from scpt.model.scpt_transformer import SCPTPolicy
    from scpt.model.value_heads import ValueHeads

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Prefer config baked into the checkpoint over the CLI config.
    if "cfg" in ckpt and ckpt["cfg"]:
        ckpt_cfg_dict = ckpt["cfg"]
        model_d = ckpt_cfg_dict.get("model", {}).get("d", cfg.model.d)
        model_pair_dim = ckpt_cfg_dict.get("model", {}).get("pair_dim", cfg.model.pair_dim)
        model_n_heads = ckpt_cfg_dict.get("model", {}).get("n_heads", cfg.model.n_heads)
        model_n_layers = ckpt_cfg_dict.get("model", {}).get("n_layers", cfg.model.n_layers)
        model_gnn_layers = ckpt_cfg_dict.get("model", {}).get("gnn_layers", getattr(cfg.model, "gnn_layers", 2))
        max_query_tokens = ckpt_cfg_dict.get("model", {}).get(
            "max_query_tokens", getattr(cfg.model, "max_query_tokens", 65536)
        )
        use_null_slot = bool(ckpt_cfg_dict.get("model", {}).get("use_null_slot", getattr(cfg.model, "use_null_slot", True)))
        use_distance_bias = bool(ckpt_cfg_dict.get("model", {}).get("use_distance_bias", getattr(cfg.model, "use_distance_bias", True)))
        use_pair_features = bool(ckpt_cfg_dict.get("model", {}).get("use_pair_features", getattr(cfg.model, "use_pair_features", True)))
        use_hpwl_potential = bool(ckpt_cfg_dict.get("model", {}).get("use_hpwl_potential", False))
        n_rotations = max(1, int(ckpt_cfg_dict.get("env", {}).get("n_rotations", getattr(cfg.env, "n_rotations", 1))))
        constraint_names = ckpt_cfg_dict.get("ppo", {}).get("constraint_names", list(cfg.ppo.constraint_names))
    else:
        model_d = cfg.model.d
        model_pair_dim = cfg.model.pair_dim
        model_n_heads = cfg.model.n_heads
        model_n_layers = cfg.model.n_layers
        model_gnn_layers = int(getattr(cfg.model, "gnn_layers", 2))
        max_query_tokens = getattr(cfg.model, "max_query_tokens", 65536)
        use_null_slot = bool(getattr(cfg.model, "use_null_slot", True))
        use_distance_bias = bool(getattr(cfg.model, "use_distance_bias", True))
        use_pair_features = bool(getattr(cfg.model, "use_pair_features", True))
        use_hpwl_potential = bool(getattr(cfg.model, "use_hpwl_potential", False))
        n_rotations = max(1, int(getattr(cfg.env, "n_rotations", 1)))
        constraint_names = list(cfg.ppo.constraint_names)

    # Infer n_rotations & use_hpwl_potential from state_dict keys when loading checkpoints.
    pol_sd = ckpt.get("policy_state", {})
    if "logit_head.weight" in pol_sd:
        n_rotations = int(pol_sd["logit_head.weight"].shape[0])
    if "hpwl_beta_head.weight" in pol_sd:
        use_hpwl_potential = True
    elif pol_sd and "hpwl_beta_head.weight" not in pol_sd:
        use_hpwl_potential = False

    # Infer encoder MP layers from checkpoint keys if absent in cfg.
    enc_sd = ckpt.get("encoder_state", {})
    if enc_sd:
        mp_indices = {
            int(k.split(".")[1])
            for k in enc_sd
            if k.startswith("mp_layers.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
        }
        model_gnn_layers = (max(mp_indices) + 1) if mp_indices else 0

    device = _select_device()
    encoder = HeteroPCBEncoder(
        node_dims=DEFAULT_NODE_DIMS,
        hidden=model_d,
        n_mp_layers=model_gnn_layers,
    ).to(device)
    policy = SCPTPolicy(
        d=model_d,
        pair_dim=model_pair_dim,
        n_heads=model_n_heads,
        n_layers=model_n_layers,
        max_query_tokens=max_query_tokens,
        n_rotations=n_rotations,
        use_null_slot=use_null_slot,
        use_distance_bias=use_distance_bias,
        use_pair_features=use_pair_features,
        use_hpwl_potential=use_hpwl_potential,
    ).to(device)
    value_heads = ValueHeads(d=model_d, constraint_names=constraint_names).to(device)

    if enc_sd:
        encoder.load_state_dict(enc_sd)
    policy.load_state_dict(pol_sd)
    value_heads.load_state_dict(ckpt["value_heads_state"])

    lambdas = ckpt.get("lambdas", {})
    outer_iter = ckpt.get("outer_iter", "?")
    logger.info(
        "Loaded checkpoint (outer_iter=%s, n_rotations=%d, gnn_layers=%d)",
        outer_iter, n_rotations, model_gnn_layers,
    )
    return encoder, policy, value_heads, lambdas, constraint_names, model_d, model_pair_dim, n_rotations


# Backward-compatible aliases.
_prepare_obs = prepare_eval_obs
_sample_action = select_action
eval_episode = evaluate_episode


def eval_bc_details(
    policy,
    board_paths: list[str],
    cfg: SimpleNamespace,
    model_d: int,
    model_pair_dim: int,
    n_rotations: int = 1,
    encoder=None,
    precision: str = "auto",
) -> tuple[float | None, float | None]:
    """Compute (BC eval loss, uniform-random baseline) under expert supervision."""
    try:
        from scpt.training.bc_pretrain import BCDataset, eval_bc_loss, uniform_bc_loss

        bc_cfg = SimpleNamespace(
            grid_resolution_mm=cfg.env.grid_resolution_mm,
            max_grid_cells=getattr(cfg.env, "max_grid_cells", None),
            min_spacing_mm=cfg.env.min_spacing_mm,
            n_rotations=n_rotations,
            mask_geometry=getattr(cfg.env, "mask_geometry", "courtyard_fallback"),
            filter_non_components=bool(getattr(cfg.env, "filter_non_components", True)),
            lock_mechanical_parts=bool(getattr(cfg.env, "lock_mechanical_parts", False)),
            parent_first_ordering=bool(getattr(cfg.env, "parent_first_ordering", True)),
            edge_clearance_mm=float(getattr(cfg.env, "edge_clearance_mm", 0.0)),
            enforce_keepouts=bool(getattr(cfg.env, "enforce_keepouts", True)),
            enforce_edge_parts=bool(getattr(cfg.env, "enforce_edge_parts", False)),
            edge_io_band_mm=float(getattr(cfg.env, "edge_io_band_mm", 3.5)),
            enforce_hv_creepage=bool(getattr(cfg.env, "enforce_hv_creepage", False)),
            hv_creepage_mm=float(getattr(cfg.env, "hv_creepage_mm", 2.0)),
            enforce_parent_rings=bool(getattr(cfg.env, "enforce_parent_rings", False)),
            decap_ring_mm=float(getattr(cfg.env, "decap_ring_mm", 8.0)),
            crystal_ring_mm=float(getattr(cfg.env, "crystal_ring_mm", 10.0)),
            protection_ring_mm=float(getattr(cfg.env, "protection_ring_mm", 14.0)),
            diff_pair_ring_mm=float(getattr(cfg.env, "diff_pair_ring_mm", 12.0)),
            use_hpwl_potential=bool(getattr(policy, "use_hpwl_potential", False)),
            d=model_d,
            pair_dim=model_pair_dim,
            epochs=1,
            lr=1e-3,
            augment_d4=False,
            spatial_label_sigma_cells=0.0,
            precision=precision,
        )
        dataset = BCDataset(board_paths=board_paths, cfg=bc_cfg)
        if len(dataset) == 0:
            return None, None
        return eval_bc_loss(policy, dataset, bc_cfg, encoder=encoder), uniform_bc_loss(dataset)
    except Exception as e:
        logger.warning("BC eval failed: %s", e)
        return None, None


def eval_bc(
    policy,
    board_paths: list[str],
    cfg: SimpleNamespace,
    model_d: int,
    model_pair_dim: int,
    encoder=None,
) -> float | None:
    loss, _ = eval_bc_details(policy, board_paths, cfg, model_d, model_pair_dim, encoder=encoder)
    return loss


def _resolve_board_paths(args, cfg: SimpleNamespace) -> list[str]:
    if args.boards:
        return list(args.boards)
    eval_boards = (
        list(cfg.eval.board_paths)
        if hasattr(cfg, "eval") and hasattr(cfg.eval, "board_paths") and cfg.eval.board_paths
        else []
    )
    train_boards = list(getattr(cfg.env, "board_paths", []))
    if args.split == "eval":
        return eval_boards if eval_boards else train_boards
    if args.split == "train":
        return train_boards
    # "all": unique union preserving order (train first, then held-out).
    seen: set[str] = set()
    merged: list[str] = []
    for p in train_boards + eval_boards:
        if p not in seen:
            seen.add(p)
            merged.append(p)
    return merged


def _gmean(vals: list[float]) -> float | None:
    pos = [max(v, 1e-6) for v in vals if v is not None and math.isfinite(v)]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="SCPT-RL evaluation")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--boards", nargs="+", action="extend", default=[], metavar="PATH",
        help="Explicit KiCad .kicad_pcb board paths (overrides --split)",
    )
    parser.add_argument(
        "--split", choices=["eval", "train", "all"], default="eval",
        help="Board split from config when --boards is omitted (default: eval = held-out boards)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stochastic/random rollouts")
    parser.add_argument(
        "--precision", default="fp32", choices=["auto", "bf16", "fp16", "fp32"],
        help="Evaluation compute precision (default: fp32 for deterministic greedy argmax)",
    )
    parser.add_argument("--output", default=None, help="Write JSON results to this path")
    parser.add_argument("--n-episodes", type=int, default=2, help="Stochastic (or single-mode) episodes per board")
    parser.add_argument(
        "--random-episodes", type=int, default=0,
        help="Optional random-legal baseline episodes per board (default: 0 = off)",
    )
    parser.add_argument(
        "--mode", choices=["both", "greedy", "stochastic"], default="both",
        help="Evaluation rollout mode (default: both greedy + stochastic)",
    )
    parser.add_argument("--route", action="store_true", help="Evaluate post-placement routability with pcb_router")
    parser.add_argument("--route-iterations", type=int, default=2, help="Router rip-up iterations (default: 2)")
    parser.add_argument("--route-grid-scale", type=int, default=2, help="Router grid resolution scale (default: 2)")
    args = parser.parse_args(argv)

    seed_everything(args.seed)
    # Disable TF32 when running fp32 eval so matmuls keep full 23-bit mantissa determinism.
    configure_torch_backends(allow_tf32=(args.precision != "fp32"))
    cfg = _load_cfg(args.config)
    board_paths = _resolve_board_paths(args, cfg)

    (
        encoder, policy, value_heads, ckpt_lambdas,
        constraint_names, model_d, model_pair_dim, n_rotations,
    ) = _build_and_load(args.checkpoint, cfg)
    policy.eval()
    value_heads.eval()
    encoder.eval()

    # BC eval loss + uniform-random baseline.
    bc_loss, bc_uniform = None, None
    if board_paths:
        bc_loss, bc_uniform = eval_bc_details(
            policy, board_paths, cfg, model_d, model_pair_dim,
            n_rotations=n_rotations, encoder=encoder, precision=args.precision,
        )
        if bc_loss is not None:
            logger.info("BC eval loss: %.4f (uniform baseline %.4f)", bc_loss, bc_uniform or float("nan"))

    # RL episode rollouts.
    board_results = []
    all_rewards: list[float] = []
    all_step_rewards: list[float] = []
    all_costs: dict[str, list[float]] = {}
    all_hpwl_ratios: list[float] = []
    all_overlaps: list[float] = []
    all_infeasible: list[float] = []
    stoch_all_rewards: list[float] = []
    stoch_all_step_rewards: list[float] = []
    stoch_all_costs: dict[str, list[float]] = {}

    run_greedy = args.mode in ("both", "greedy")
    run_stoch = args.mode in ("both", "stochastic")
    n_greedy = 1 if args.mode == "both" else args.n_episodes
    n_stoch = args.n_episodes if run_stoch else 0

    if board_paths:
        try:
            from scpt.env.pcb_env import PcbPlacementEnv, env_config_from_ns
            from scpt.rules import evaluate_board_rules
            env_cfg = env_config_from_ns(cfg.env)
            env_cfg.n_rotations = n_rotations
            all_policy_rule_scores: list[dict[str, Any]] = []
            all_expert_rule_scores: list[dict[str, Any]] = []
            for board_path in board_paths:
                board_ep_rewards: list[float] = []
                board_ep_step_rewards: list[float] = []
                board_ep_costs: dict[str, list[float]] = {}
                board_hpwls: list[float] = []
                board_ratios: list[float] = []
                board_overlaps: list[float] = []
                board_pad_overlaps: list[float] = []
                board_infeas: list[float] = []
                board_placed_fracs: list[float] = []
                board_stoch_rewards: list[float] = []
                board_stoch_step_rewards: list[float] = []
                board_stoch_costs: dict[str, list[float]] = {}
                try:
                    env = PcbPlacementEnv(board_path, env_cfg)
                    greedy_design_json: str | None = None
                    greedy_design_dict: dict[str, Any] | None = None
                    if run_greedy:
                        for ep_idx in range(n_greedy):
                            ep = evaluate_episode(
                                policy, encoder, env, model_d, model_pair_dim,
                                stochastic=False, precision=args.precision,
                            )
                            if ep_idx == 0:
                                greedy_design_json = json.dumps(env.current_design())
                                greedy_design_dict = json.loads(greedy_design_json)
                            board_ep_rewards.append(ep["reward"])
                            board_ep_step_rewards.append(ep["mean_step_reward"])
                            if not ep["infeasible"]:
                                if ep["final_hpwl_mm"] is not None:
                                    board_hpwls.append(ep["final_hpwl_mm"])
                                if ep["hpwl_ratio"] is not None:
                                    board_ratios.append(ep["hpwl_ratio"])
                                    all_hpwl_ratios.append(ep["hpwl_ratio"])
                            if ep["final_overlap_mm2"] is not None:
                                board_overlaps.append(ep["final_overlap_mm2"])
                                all_overlaps.append(ep["final_overlap_mm2"])
                            if ep.get("final_pad_overlap_mm2") is not None:
                                board_pad_overlaps.append(ep["final_pad_overlap_mm2"])
                            inf_v = 1.0 if ep["infeasible"] else 0.0
                            board_infeas.append(inf_v)
                            all_infeasible.append(inf_v)
                            board_placed_fracs.append(float(ep.get("placed_fraction", 1.0)))
                            for k, v in ep["costs"].items():
                                board_ep_costs.setdefault(k, []).append(v)
                                all_costs.setdefault(k, []).append(v)
                            all_rewards.append(ep["reward"])
                            all_step_rewards.append(ep["mean_step_reward"])
                            hr_s = f"{ep['hpwl_ratio']:.2f}x" if (not ep["infeasible"] and ep["hpwl_ratio"] is not None) else "N/A"
                            hpwl_s = f"{ep['final_hpwl_mm']:.1f}mm" if (not ep["infeasible"] and ep["final_hpwl_mm"] is not None) else "N/A"
                            ov_s = f"{ep['final_overlap_mm2']:.2f}mm²" if ep["final_overlap_mm2"] is not None else "n/a"
                            pov_s = f"{ep['final_pad_overlap_mm2']:.2f}mm²" if ep.get("final_pad_overlap_mm2") is not None else "n/a"
                            logger.info(
                                "  %s [greedy ep%d]: return=%.3f  hpwl=%s (%s exp)  crtyd_ov=%s (exp %.1fmm²)  pad_ov=%s  steps=%d/%d%s",
                                Path(board_path).name, ep_idx,
                                ep["reward"], hpwl_s, hr_s,
                                ov_s, env.expert_overlap_mm2, pov_s,
                                ep["placed_count"], ep["total_components"],
                                "" if ep["terminated_normally"] else " [INFEASIBLE]",
                            )
                    if run_stoch:
                        for ep_idx in range(n_stoch):
                            ep = evaluate_episode(
                                policy, encoder, env, model_d, model_pair_dim,
                                stochastic=True, precision=args.precision,
                            )
                            board_stoch_rewards.append(ep["reward"])
                            board_stoch_step_rewards.append(ep["mean_step_reward"])
                            for k, v in ep["costs"].items():
                                board_stoch_costs.setdefault(k, []).append(v)
                                stoch_all_costs.setdefault(k, []).append(v)
                            stoch_all_rewards.append(ep["reward"])
                            stoch_all_step_rewards.append(ep["mean_step_reward"])
                            if not run_greedy:
                                board_ep_rewards.append(ep["reward"])
                                board_ep_step_rewards.append(ep["mean_step_reward"])
                                if not ep["infeasible"]:
                                    if ep["final_hpwl_mm"] is not None:
                                        board_hpwls.append(ep["final_hpwl_mm"])
                                    if ep["hpwl_ratio"] is not None:
                                        board_ratios.append(ep["hpwl_ratio"])
                                        all_hpwl_ratios.append(ep["hpwl_ratio"])
                                if ep["final_overlap_mm2"] is not None:
                                    board_overlaps.append(ep["final_overlap_mm2"])
                                    all_overlaps.append(ep["final_overlap_mm2"])
                                if ep.get("final_pad_overlap_mm2") is not None:
                                    board_pad_overlaps.append(ep["final_pad_overlap_mm2"])
                                inf_v = 1.0 if ep["infeasible"] else 0.0
                                board_infeas.append(inf_v)
                                all_infeasible.append(inf_v)
                                board_placed_fracs.append(float(ep.get("placed_fraction", 1.0)))
                                for k, v in ep["costs"].items():
                                    board_ep_costs.setdefault(k, []).append(v)
                                    all_costs.setdefault(k, []).append(v)
                                all_rewards.append(ep["reward"])
                                all_step_rewards.append(ep["mean_step_reward"])
                            hr_s = f"{ep['hpwl_ratio']:.2f}x" if (not ep["infeasible"] and ep["hpwl_ratio"] is not None) else "N/A"
                            hpwl_s = f"{ep['final_hpwl_mm']:.1f}mm" if (not ep["infeasible"] and ep["final_hpwl_mm"] is not None) else "N/A"
                            ov_s = f"{ep['final_overlap_mm2']:.2f}mm²" if ep["final_overlap_mm2"] is not None else "n/a"
                            logger.info(
                                "  %s [stoch  ep%d]: return=%.3f  hpwl=%s (%s exp)  crtyd_ov=%s  steps=%d/%d%s",
                                Path(board_path).name, ep_idx,
                                ep["reward"], hpwl_s, hr_s, ov_s,
                                ep["placed_count"], ep["total_components"],
                                "" if ep["terminated_normally"] else " [INFEASIBLE]",
                            )

                    board_entry: dict[str, Any] = {
                        "board": board_path,
                        "mean_reward": sum(board_ep_rewards) / len(board_ep_rewards),
                        "mean_step_reward": sum(board_ep_step_rewards) / len(board_ep_step_rewards),
                        "n_episodes": len(board_ep_rewards),
                        "expert_hpwl_mm": env.expert_hpwl_mm,
                        "expert_overlap_mm2": env.expert_overlap_mm2,
                        "expert_pad_overlap_mm2": env.expert_pad_overlap_mm2,
                        "final_hpwl_mm": (sum(board_hpwls) / len(board_hpwls)) if board_hpwls else None,
                        "hpwl_ratio": (sum(board_ratios) / len(board_ratios)) if board_ratios else None,
                        "final_overlap_mm2": (sum(board_overlaps) / len(board_overlaps)) if board_overlaps else None,
                        "final_pad_overlap_mm2": (sum(board_pad_overlaps) / len(board_pad_overlaps)) if board_pad_overlaps else None,
                        "infeasible_rate": (sum(board_infeas) / len(board_infeas)) if board_infeas else 0.0,
                        "placed_fraction": (sum(board_placed_fracs) / len(board_placed_fracs)) if board_placed_fracs else 1.0,
                        "mean_costs": {k: sum(v) / len(v) for k, v in board_ep_costs.items()},
                    }
                    if greedy_design_dict is not None:
                        pol_rules = evaluate_board_rules(
                            greedy_design_dict, semantics=env.current_semantics(), cfg=env._rule_cfg
                        )
                        exp_rules = evaluate_board_rules(
                            json.loads(env._expert_json), semantics=env.current_semantics(), cfg=env._rule_cfg
                        )
                        board_entry["rule_scorecard"] = {
                            "policy": pol_rules,
                            "expert": exp_rules,
                        }
                        all_policy_rule_scores.append(pol_rules)
                        all_expert_rule_scores.append(exp_rules)
                    if args.random_episodes > 0:
                        board_entry["random_baseline"] = evaluate_random_baseline(
                            env, n_episodes=args.random_episodes, seed=args.seed
                        )
                    if run_stoch:
                        board_entry["stochastic"] = {
                            "mean_reward": sum(board_stoch_rewards) / len(board_stoch_rewards),
                            "mean_step_reward": sum(board_stoch_step_rewards) / len(board_stoch_step_rewards),
                            "n_episodes": len(board_stoch_rewards),
                            "mean_costs": {k: sum(v) / len(v) for k, v in board_stoch_costs.items()},
                        }
                    if args.route:
                        import time
                        try:
                            from scpt.rust_bridge.router_client import route
                            if greedy_design_json is not None:
                                design_json = greedy_design_json
                                routed_mode = "greedy"
                            else:
                                design_json = json.dumps(env.current_design())
                                routed_mode = "stochastic"
                            t_route_0 = time.perf_counter()
                            routed_json = route(
                                design_json,
                                num_iterations=args.route_iterations,
                                grid_scale=args.route_grid_scale,
                            )
                            t_route = time.perf_counter() - t_route_0
                            routed_data = json.loads(routed_json)
                            r_stats = routed_data.get("routes", {}).get("stats", {})
                            r_stats["route_time_s"] = round(t_route, 3)
                            r_stats["routed_mode"] = routed_mode
                            # Deterministic expert routing baseline for apples-to-apples comparison
                            exp_routed = json.loads(
                                route(
                                    env._expert_json,
                                    num_iterations=args.route_iterations,
                                    grid_scale=args.route_grid_scale,
                                )
                            )
                            exp_r = exp_routed.get("routes", {}).get("stats", {})
                            r_stats["expert_routed_nets"] = exp_r.get("num_routed_nets", 0)
                            r_stats["expert_wirelength_mm"] = exp_r.get("wirelength_mm", 0.0)
                            r_stats["expert_num_vias"] = exp_r.get("num_vias", 0)
                            e_wl = float(exp_r.get("wirelength_mm", 0.0))
                            p_wl = float(r_stats.get("wirelength_mm", 0.0))
                            r_stats["routed_wl_ratio"] = round(p_wl / e_wl, 3) if (e_wl > 1e-3 and p_wl > 1e-3) else None
                            board_entry["routing_stats"] = r_stats
                            wl_r_s = f" ({r_stats['routed_wl_ratio']:.2f}x exp)" if r_stats.get("routed_wl_ratio") else ""
                            logger.info(
                                "  %s routed [%s]: %d/%d nets (exp %d/%d) wirelength=%.1fmm%s vias=%d (exp %d) time=%.2fs",
                                Path(board_path).name,
                                routed_mode,
                                r_stats.get("num_routed_nets", 0),
                                r_stats.get("total_nets", 0),
                                r_stats.get("expert_routed_nets", 0),
                                r_stats.get("total_nets", 0),
                                p_wl,
                                wl_r_s,
                                r_stats.get("num_vias", 0),
                                r_stats.get("expert_num_vias", 0),
                                t_route,
                            )
                        except Exception as route_err:
                            logger.warning("Routing failed for %s: %s", board_path, route_err)
                            board_entry["routing_error"] = str(route_err)
                    board_results.append(board_entry)
                except Exception as e:
                    logger.warning("Failed to evaluate %s: %s", board_path, e)
                    board_results.append({"board": board_path, "error": str(e)})
        except ImportError as e:
            logger.warning("pcb_parser not available (%s) — skipping RL eval", e)

    # Aggregate per-rule PCB scorecard (Policy vs Expert across applicable boards).
    rule_scorecard_summary: dict[str, Any] = {}
    if board_paths and locals().get("all_policy_rule_scores"):
        pol_list = locals()["all_policy_rule_scores"]
        exp_list = locals()["all_expert_rule_scores"]
        rule_specs = [
            ("edge_clearance_viol_mm", "n_edge_checked", "Edge clearance viol", "mm"),
            ("keepout_overlap_mm2", "n_keepout_zones", "Keepout overlap", "mm²"),
            ("edge_io_mean_mm", "n_edge_io", "Edge-IO edge dist", "mm"),
            ("decap_mean_dist_mm", "n_decap", "Decap -> IC power pin", "mm"),
            ("bulk_cap_mean_dist_mm", "n_bulk_cap", "Bulk cap -> reg/conn", "mm"),
            ("protection_mean_dist_mm", "n_protection", "Protection -> conn", "mm"),
            ("protection_order_viol_rate", "n_protection_order_checked", "Prot order viol rate", "frac"),
            ("domain_hull_overlap_frac", "n_analog", "Domain hull overlap", "frac"),
            ("domain_intrusion_rate", "n_analog", "Domain intrusion rate", "frac"),
            ("crystal_mean_dist_mm", "n_crystal", "Crystal -> IC pin", "mm"),
            ("diff_pair_asym_mm", "n_diff_pairs", "Diff-pair asym", "mm"),
            ("orient_inconsistency", "n_edge_checked", "Orient inconsistency", "frac"),
        ]
        for key, ckey, label, unit in rule_specs:
            p_vals = [float(s[key]) for s in pol_list if s.get(key) is not None and int(s.get(ckey, 1)) > 0]
            e_vals = [float(s[key]) for s in exp_list if s.get(key) is not None and int(s.get(ckey, 1)) > 0]
            if p_vals and e_vals:
                p_mean = sum(p_vals) / len(p_vals)
                e_mean = sum(e_vals) / len(e_vals)
                rule_scorecard_summary[key] = {
                    "label": label,
                    "unit": unit,
                    "n_boards": len(e_vals),
                    "policy_mean": round(p_mean, 4),
                    "expert_mean": round(e_mean, 4),
                    "ratio_vs_expert": round(p_mean / e_mean, 3) if e_mean > 1e-6 else None,
                }

    # Aggregate.
    results: dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "split": args.split if not args.boards else "custom",
        "mode": args.mode,
        "seed": args.seed,
        "n_rotations": n_rotations,
        "n_boards": len(board_paths),
        "n_episodes_total": len(all_rewards),
        "mean_reward": sum(all_rewards) / len(all_rewards) if all_rewards else None,
        "mean_step_reward": sum(all_step_rewards) / len(all_step_rewards) if all_step_rewards else None,
        "hpwl_ratio_gmean": _gmean(all_hpwl_ratios),
        "mean_overlap_mm2": (sum(all_overlaps) / len(all_overlaps)) if all_overlaps else None,
        "infeasible_rate": (sum(all_infeasible) / len(all_infeasible)) if all_infeasible else None,
        "bc_eval_loss": bc_loss,
        "bc_uniform_baseline": bc_uniform,
        "checkpoint_lambdas": ckpt_lambdas,
        "constraint_names": constraint_names,
        "mean_costs": {k: sum(v) / len(v) for k, v in all_costs.items()},
        "rule_scorecard": rule_scorecard_summary,
        "per_board": board_results,
    }
    if run_stoch and stoch_all_rewards:
        results["stochastic"] = {
            "n_episodes_total": len(stoch_all_rewards),
            "mean_reward": sum(stoch_all_rewards) / len(stoch_all_rewards),
            "mean_step_reward": sum(stoch_all_step_rewards) / len(stoch_all_step_rewards),
            "mean_costs": {k: sum(v) / len(v) for k, v in stoch_all_costs.items()},
        }

    _print_summary(results)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info("Results written to %s", out_path)

    return results


def _print_summary(results: dict) -> None:
    print("\n" + "=" * 72)
    print("SCPT-RL Evaluation Summary")
    print("=" * 72)
    print(f"  Checkpoint    : {results['checkpoint']}")
    print(f"  Boards        : {results['n_boards']}  (split={results.get('split')}, mode={results.get('mode')}, R={results.get('n_rotations', 1)})")
    if results["mean_reward"] is not None:
        step_str = (
            f"  | step={results['mean_step_reward']:.4f}"
            if results.get("mean_step_reward") is not None else ""
        )
        print(f"  Greedy return : {results['mean_reward']:.4f}{step_str}  (n={results['n_episodes_total']})")
    if results.get("hpwl_ratio_gmean") is not None:
        print(
            f"  HPWL/expert   : {results['hpwl_ratio_gmean']:.3f}x (gmean)  | "
            f"overlap={results['mean_overlap_mm2']:.2f} mm²  | "
            f"infeasible={100.0 * (results.get('infeasible_rate') or 0.0):.1f}%"
        )
    if results.get("stochastic"):
        st = results["stochastic"]
        print(
            f"  Stoch return  : {st['mean_reward']:.4f}  | step={st['mean_step_reward']:.4f}"
            f"  (n={st['n_episodes_total']})"
        )
    if results["bc_eval_loss"] is not None:
        base = results.get("bc_uniform_baseline")
        base_str = f"  (uniform baseline={base:.4f})" if base is not None else ""
        print(f"  BC eval loss  : {results['bc_eval_loss']:.4f}{base_str}")
    if results.get("per_board"):
        print("  Per-board (greedy):")
        for b in results["per_board"]:
            if "error" in b:
                print(f"    {Path(b['board']).name:35s} | ERROR: {b['error']}")
                continue
            infeas_rate = float(b.get("infeasible_rate") or 0.0)
            if infeas_rate >= 1.0 or b.get("hpwl_ratio") is None:
                hpwl_col = "   N/A"
                hr = "INFEAS"
            else:
                hpwl_col = f"{b['final_hpwl_mm']:6.1f}" if b.get("final_hpwl_mm") is not None else "   n/a"
                hr = f"{b['hpwl_ratio']:.2f}x"
            ov = f"{b['final_overlap_mm2']:.2f}" if b.get("final_overlap_mm2") is not None else "n/a"
            pov = f"{b['final_pad_overlap_mm2']:.2f}" if b.get("final_pad_overlap_mm2") is not None else "n/a"
            rb = b.get("random_baseline")
            rb_s = f" | rand={rb['mean_hpwl_ratio']:.2f}x" if (rb and rb.get("mean_hpwl_ratio")) else ""
            inf_s = f" [infeas {100.0 * infeas_rate:.0f}%]" if infeas_rate > 0.0 else ""
            print(
                f"    {Path(b['board']).name:35s} | HPWL={hpwl_col}mm ({hr:6s})"
                f" | crtyd={ov:>6s}mm² pad={pov:>5s}mm² (exp {b.get('expert_overlap_mm2') or 0:4.1f}){rb_s}{inf_s}"
            )
    if results.get("rule_scorecard"):
        print("  Per-Rule PCB Scorecard (Greedy Policy vs Expert):")
        print(f"    {'Rule':24s} {'N':>3s} | {'Policy':>8s} {'Expert':>8s} {'Pol/Exp':>8s}  (unit)")
        for entry in results["rule_scorecard"].values():
            ratio_s = f"{entry['ratio_vs_expert']:.2f}x" if entry.get("ratio_vs_expert") is not None else "   n/a"
            print(
                f"    {entry['label']:24s} {entry['n_boards']:3d} | "
                f"{entry['policy_mean']:8.3f} {entry['expert_mean']:8.3f} {ratio_s:>8s}  ({entry['unit']})"
            )
    if results["checkpoint_lambdas"]:
        print("  Lambdas (at checkpoint):")
        for k, v in results["checkpoint_lambdas"].items():
            print(f"    λ_{k}: {v:.6f}")
    has_routing = any("routing_stats" in b for b in results.get("per_board", []))
    if has_routing:
        print("  Post-Placement Routing (Policy vs Expert):")
        for b in results["per_board"]:
            if "routing_stats" in b:
                rs = b["routing_stats"]
                b_name = Path(b["board"]).name
                mode_tag = rs.get("routed_mode", "greedy")
                n_r = rs.get("num_routed_nets", 0)
                n_e = rs.get("expert_routed_nets", n_r)
                n_t = rs.get("total_nets", 0)
                wl_r = f"{rs['routed_wl_ratio']:.2f}x" if rs.get("routed_wl_ratio") else "  n/a"
                print(
                    f"    {b_name:28s} [{mode_tag:6s}] | Nets: {n_r:3d}/{n_t:<3d} (exp {n_e:3d}) | "
                    f"WL: {rs.get('wirelength_mm', 0.0):6.1f}mm ({wl_r}) | "
                    f"Vias: {rs.get('num_vias', 0):3d} (exp {rs.get('expert_num_vias', 0):3d}) | "
                    f"Time: {rs.get('route_time_s', 0.0):.2f}s"
                )
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
