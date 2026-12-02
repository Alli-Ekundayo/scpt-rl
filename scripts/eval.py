"""SCPT-RL evaluation script.

Evaluates a trained checkpoint against a set of KiCad board files and reports:
  - Mean episode reward
  - Constraint violations (phi_c per constraint)
  - Lambda (dual variable) values at checkpoint time
  - BC eval loss (how far the policy drifted from the expert)
  - Per-board statistics (components placed, reward, costs)

Usage::

    python scripts/eval.py --checkpoint runs/scpt-rl/checkpoints/iter_001000.pt \\
                           --config configs/default.yaml \\
                           --boards path/to/board.kicad_pcb [...]

    # Output as JSON:
    python scripts/eval.py --checkpoint ... --output results.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from scpt.utils import load_cfg as _load_cfg, select_device as _select_device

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

    Returns (encoder, policy, value_heads, lambdas, constraint_names, model_d, model_pair_dim).
    """
    from scpt.model.gnn_encoder import HeteroPCBEncoder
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
        constraint_names = ckpt_cfg_dict.get("ppo", {}).get("constraint_names", list(cfg.ppo.constraint_names))
    else:
        model_d = cfg.model.d
        model_pair_dim = cfg.model.pair_dim
        model_n_heads = cfg.model.n_heads
        model_n_layers = cfg.model.n_layers
        constraint_names = list(cfg.ppo.constraint_names)

    device = _select_device()
    encoder = HeteroPCBEncoder(
        node_dims={"component": 6, "pad": 4, "net": 6},
        hidden=model_d,
    ).to(device)
    policy = SCPTPolicy(d=model_d, pair_dim=model_pair_dim, n_heads=model_n_heads, n_layers=model_n_layers).to(device)
    value_heads = ValueHeads(d=model_d, constraint_names=constraint_names).to(device)

    if "encoder_state" in ckpt:
        encoder.load_state_dict(ckpt["encoder_state"])
    policy.load_state_dict(ckpt["policy_state"])
    value_heads.load_state_dict(ckpt["value_heads_state"])

    lambdas = ckpt.get("lambdas", {})
    outer_iter = ckpt.get("outer_iter", "?")
    logger.info("Loaded checkpoint (outer_iter=%s)", outer_iter)
    return encoder, policy, value_heads, lambdas, constraint_names, model_d, model_pair_dim


# ---------------------------------------------------------------------------
# Rollout evaluation
# ---------------------------------------------------------------------------

def _prepare_obs(env, obs: dict, encoder, d: int, pair_dim: int) -> dict:
    from scpt.model.gnn_encoder import encode_design, placed_positions_xy
    from scpt.training.data import build_pair_features

    device = next(encoder.parameters()).device
    prepared = {
        "grid_xy": torch.as_tensor(obs["grid_xy"], dtype=torch.float32, device=device),
        "action_mask": torch.as_tensor(obs["action_mask"], dtype=torch.float32, device=device),
    }
    design = env.current_design() if hasattr(env, "current_design") else None
    if design is None:
        prepared["z_star"] = torch.zeros(d, device=device)
        prepared["Z_placed"] = torch.zeros(0, d, device=device)
        prepared["F_pair"] = torch.zeros(0, pair_dim, device=device)
        prepared["placed_xy"] = torch.zeros(0, 2, device=device)
        return prepared

    active_idx = env.current_active_index() if hasattr(env, "current_active_index") else None
    placed_indices = list(env.current_placed_indices()) if hasattr(env, "current_placed_indices") else []
    if active_idx is None:
        prepared["z_star"] = torch.zeros(d, device=device)
        prepared["Z_placed"] = torch.zeros(0, d, device=device)
        prepared["F_pair"] = torch.zeros(0, pair_dim, device=device)
        prepared["placed_xy"] = torch.zeros(0, 2, device=device)
        return prepared

    _, z_star, Z_placed = encode_design(design, encoder, active_idx, placed_indices)
    pair_features = build_pair_features(design, active_idx, placed_indices)
    if pair_features.shape[-1] != pair_dim:
        F_pair = torch.zeros(len(placed_indices), pair_dim, device=device)
        if pair_features.numel() > 0:
            cols = min(pair_dim, pair_features.shape[-1])
            F_pair[:, :cols] = pair_features[:, :cols].to(device)
    else:
        F_pair = pair_features.to(device)

    prepared["z_star"] = z_star.to(device)
    prepared["Z_placed"] = Z_placed.to(device)
    prepared["F_pair"] = F_pair
    prepared["placed_xy"] = placed_positions_xy(design, placed_indices).to(device)
    return prepared



@torch.no_grad()
def _sample_action(policy, obs: dict, stochastic: bool = False) -> int:
    """Sample action from the policy (greedy argmax or categorical sample)."""
    logits = policy(
        obs["z_star"],
        obs["Z_placed"],
        obs["F_pair"],
        obs["grid_xy"],
        obs["action_mask"],
        placed_xy=obs.get("placed_xy"),
    )
    if torch.isneginf(logits).all():
        logits = torch.zeros_like(logits)
    if stochastic:
        dist = torch.distributions.Categorical(logits=logits)
        return int(dist.sample().item())
    return int(logits.argmax().item())


def eval_episode(
    policy,
    encoder,
    env,
    d: int,
    pair_dim: int,
    stochastic: bool = False,
) -> dict[str, Any]:
    """Run one full episode under greedy or stochastic rollout. Returns per-episode stats."""
    obs, _ = env.reset()
    obs = _prepare_obs(env, obs, encoder, d, pair_dim)
    done = False
    total_reward = 0.0
    total_costs: dict[str, float] = {}
    steps = 0
    info: dict[str, Any] = {}

    while not done:
        action = _sample_action(policy, obs, stochastic=stochastic)
        obs, reward, terminated, truncated, info = env.step(action)
        obs = _prepare_obs(env, obs, encoder, d, pair_dim)
        done = terminated or truncated
        total_reward += float(reward)
        steps += 1
        for k, v in info.get("costs", {}).items():
            total_costs[k] = total_costs.get(k, 0.0) + float(v)

    return {
        "reward": total_reward,
        "mean_step_reward": total_reward / max(steps, 1),
        "steps": steps,
        "costs": total_costs,
        "terminated_normally": not info.get("infeasible", False),
        "stochastic": stochastic,
    }


def eval_bc_details(
    policy,
    board_paths: list[str],
    cfg: SimpleNamespace,
    model_d: int,
    model_pair_dim: int,
    encoder=None,
) -> tuple[float | None, float | None]:
    """Compute (BC eval loss, uniform-random baseline) under expert supervision."""
    try:
        from scpt.training.bc_pretrain import BCDataset, eval_bc_loss, uniform_bc_loss

        bc_cfg = SimpleNamespace(
            grid_resolution_mm=cfg.env.grid_resolution_mm,
            min_spacing_mm=cfg.env.min_spacing_mm,
            d=model_d,
            pair_dim=model_pair_dim,
            epochs=1,
            lr=1e-3,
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
    """Compute BC eval loss under expert supervision (teacher forcing).

    Note: BC loss measures distance from expert actions along expert trajectories,
    which differs from the reward/costs obtained during autonomous rollouts.
    """
    loss, _ = eval_bc_details(policy, board_paths, cfg, model_d, model_pair_dim, encoder=encoder)
    return loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="SCPT-RL evaluation")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--boards", nargs="+", action="extend", default=[], metavar="PATH",
        help="KiCad .kicad_pcb board paths to evaluate on (defaults to env.board_paths in config)",
    )
    parser.add_argument("--output", default=None, help="Write JSON results to this path")
    parser.add_argument("--n-episodes", type=int, default=2, help="Stochastic (or single-mode) episodes per board")
    parser.add_argument(
        "--mode", choices=["both", "greedy", "stochastic"], default="both",
        help="Evaluation rollout mode (default: both greedy + stochastic)",
    )
    parser.add_argument("--route", action="store_true", help="Evaluate post-placement routability with pcb_router")
    parser.add_argument("--route-iterations", type=int, default=2, help="Router rip-up iterations (default: 2)")
    parser.add_argument("--route-grid-scale", type=int, default=2, help="Router grid resolution scale (default: 2)")
    args = parser.parse_args(argv)

    cfg = _load_cfg(args.config)
    board_paths = list(args.boards) if args.boards else list(getattr(cfg.env, "board_paths", []))

    encoder, policy, value_heads, ckpt_lambdas, constraint_names, model_d, model_pair_dim = _build_and_load(args.checkpoint, cfg)
    policy.eval()
    value_heads.eval()
    encoder.eval()

    d = model_d
    pair_dim = model_pair_dim

    # BC eval loss + uniform-random baseline.
    bc_loss, bc_uniform = None, None
    if board_paths:
        bc_loss, bc_uniform = eval_bc_details(policy, board_paths, cfg, model_d, model_pair_dim, encoder=encoder)
        if bc_loss is not None:
            logger.info("BC eval loss: %.4f (uniform baseline %.4f)", bc_loss, bc_uniform or float("nan"))

    # RL episode rollouts.
    board_results = []
    all_rewards: list[float] = []
    all_step_rewards: list[float] = []
    all_costs: dict[str, list[float]] = {}
    stoch_all_rewards: list[float] = []
    stoch_all_step_rewards: list[float] = []
    stoch_all_costs: dict[str, list[float]] = {}

    run_greedy = args.mode in ("both", "greedy")
    run_stoch = args.mode in ("both", "stochastic")
    # Env transitions are deterministic, so 1 greedy episode suffices in "both" mode.
    n_greedy = 1 if args.mode == "both" else args.n_episodes
    n_stoch = args.n_episodes if run_stoch else 0

    if board_paths:
        try:
            from scpt.env.pcb_env import PcbPlacementEnv, EnvConfig
            env_cfg = EnvConfig(
                grid_resolution_mm=cfg.env.grid_resolution_mm,
                min_spacing_mm=cfg.env.min_spacing_mm,
                infeasible_penalty=getattr(cfg.env, "infeasible_penalty", 15.0),
                spread_shaping_weight=getattr(cfg.env, "spread_shaping_weight", 0.1),
            )
            for board_path in board_paths:
                board_ep_rewards: list[float] = []
                board_ep_step_rewards: list[float] = []
                board_ep_costs: dict[str, list[float]] = {}
                board_stoch_rewards: list[float] = []
                board_stoch_step_rewards: list[float] = []
                board_stoch_costs: dict[str, list[float]] = {}
                try:
                    env = PcbPlacementEnv(board_path, env_cfg)
                    if run_greedy:
                        for ep_idx in range(n_greedy):
                            ep = eval_episode(policy, encoder, env, d, pair_dim, stochastic=False)
                            board_ep_rewards.append(ep["reward"])
                            board_ep_step_rewards.append(ep["mean_step_reward"])
                            for k, v in ep["costs"].items():
                                board_ep_costs.setdefault(k, []).append(v)
                                all_costs.setdefault(k, []).append(v)
                            all_rewards.append(ep["reward"])
                            all_step_rewards.append(ep["mean_step_reward"])
                            logger.info(
                                "  %s [greedy ep%d]: return=%.3f step_r=%.3f steps=%d%s",
                                Path(board_path).name, ep_idx,
                                ep["reward"], ep["mean_step_reward"], ep["steps"],
                                "" if ep["terminated_normally"] else " [INFEASIBLE]",
                            )
                    if run_stoch:
                        for ep_idx in range(n_stoch):
                            ep = eval_episode(policy, encoder, env, d, pair_dim, stochastic=True)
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
                                for k, v in ep["costs"].items():
                                    board_ep_costs.setdefault(k, []).append(v)
                                    all_costs.setdefault(k, []).append(v)
                                all_rewards.append(ep["reward"])
                                all_step_rewards.append(ep["mean_step_reward"])
                            logger.info(
                                "  %s [stoch  ep%d]: return=%.3f step_r=%.3f steps=%d%s",
                                Path(board_path).name, ep_idx,
                                ep["reward"], ep["mean_step_reward"], ep["steps"],
                                "" if ep["terminated_normally"] else " [INFEASIBLE]",
                            )

                    board_entry: dict[str, Any] = {
                        "board": board_path,
                        "mean_reward": sum(board_ep_rewards) / len(board_ep_rewards),
                        "mean_step_reward": sum(board_ep_step_rewards) / len(board_ep_step_rewards),
                        "n_episodes": len(board_ep_rewards),
                        "mean_costs": {k: sum(v) / len(v) for k, v in board_ep_costs.items()},
                    }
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
                            design_json = json.dumps(env.current_design())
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
                            board_entry["routing_stats"] = r_stats
                            logger.info(
                                "  %s routed: completion=%.1f%% wirelength=%.1fmm vias=%d time=%.2fs",
                                Path(board_path).name,
                                r_stats.get("completion_rate", 0.0) * 100.0,
                                r_stats.get("wirelength_mm", 0.0),
                                r_stats.get("num_vias", 0),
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

    # Aggregate.
    results: dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "mode": args.mode,
        "n_boards": len(board_paths),
        "n_episodes_total": len(all_rewards),
        "mean_reward": sum(all_rewards) / len(all_rewards) if all_rewards else None,
        "mean_step_reward": sum(all_step_rewards) / len(all_step_rewards) if all_step_rewards else None,
        "bc_eval_loss": bc_loss,
        "bc_uniform_baseline": bc_uniform,
        "checkpoint_lambdas": ckpt_lambdas,
        "constraint_names": constraint_names,
        "mean_costs": {k: sum(v) / len(v) for k, v in all_costs.items()},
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
    print("\n" + "=" * 60)
    print("SCPT-RL Evaluation Summary")
    print("=" * 60)
    print(f"  Checkpoint   : {results['checkpoint']}")
    print(f"  Boards       : {results['n_boards']}  (mode={results.get('mode', 'greedy')})")
    if results["mean_reward"] is not None:
        step_str = (
            f"  | step={results['mean_step_reward']:.4f}"
            if results.get("mean_step_reward") is not None else ""
        )
        print(f"  Greedy return: {results['mean_reward']:.4f}{step_str}  (n={results['n_episodes_total']})")
    if results.get("stochastic"):
        st = results["stochastic"]
        print(
            f"  Stoch return : {st['mean_reward']:.4f}  | step={st['mean_step_reward']:.4f}"
            f"  (n={st['n_episodes_total']})"
        )
    if results["bc_eval_loss"] is not None:
        base = results.get("bc_uniform_baseline")
        base_str = f"  (uniform baseline={base:.4f})" if base is not None else ""
        print(f"  BC eval loss : {results['bc_eval_loss']:.4f}{base_str}")
    if results["mean_costs"]:
        print("  Mean costs (greedy):")
        for k, v in results["mean_costs"].items():
            print(f"    {k}: {v:.4f}")
    if results["checkpoint_lambdas"]:
        print("  Lambdas (at checkpoint):")
        for k, v in results["checkpoint_lambdas"].items():
            print(f"    λ_{k}: {v:.6f}")
    has_routing = any("routing_stats" in b for b in results.get("per_board", []))
    if has_routing:
        print("  Post-Placement Routing:")
        for b in results["per_board"]:
            if "routing_stats" in b:
                rs = b["routing_stats"]
                b_name = Path(b["board"]).name
                print(
                    f"    {b_name:25s} | Completion: {rs.get('completion_rate', 0.0)*100.0:5.1f}% | "
                    f"WL: {rs.get('wirelength_mm', 0.0):6.1f}mm | Vias: {rs.get('num_vias', 0):3d} | "
                    f"Time: {rs.get('route_time_s', 0.0):.2f}s"
                )
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
