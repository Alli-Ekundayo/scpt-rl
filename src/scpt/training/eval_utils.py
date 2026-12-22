"""Shared rollout evaluation and checkpoint-selection utilities for SCPT-RL.

Used by both ``scripts/train.py`` (periodic held-out greedy evaluation and
best-checkpoint tracking) and ``scripts/eval.py`` (offline benchmark reports).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scpt.env.pcb_env import EnvConfig, PcbPlacementEnv
from scpt.model.gnn_encoder import build_graph_edges, encode_design, placed_positions_xy
from scpt.training.data import build_pair_features
from scpt.utils import get_autocast_context


def prepare_eval_obs(
    env: PcbPlacementEnv,
    obs: dict,
    encoder: torch.nn.Module | None,
    d: int,
    pair_dim: int,
    edge_index: dict[str, torch.Tensor] | None = None,
    precision: str = "fp32",
    use_hpwl_potential: bool = False,
) -> dict[str, torch.Tensor]:
    """Prepare policy input tensors from an env observation (including GNN edges)."""
    device = next(encoder.parameters()).device if encoder is not None else torch.device("cpu")
    prepared: dict[str, torch.Tensor] = {
        "grid_xy": torch.as_tensor(obs["grid_xy"], dtype=torch.float32, device=device),
        "action_mask": torch.as_tensor(obs["action_mask"], dtype=torch.float32, device=device),
    }
    if use_hpwl_potential and hasattr(env, "compute_current_hpwl_map"):
        prepared["hpwl_map"] = torch.as_tensor(
            env.compute_current_hpwl_map(obs["action_mask"]),
            dtype=torch.float32,
            device=device,
        )
    design = env.current_design() if hasattr(env, "current_design") else None
    active_idx = env.current_active_index() if hasattr(env, "current_active_index") else None
    placed_indices = list(env.current_placed_indices()) if hasattr(env, "current_placed_indices") else []

    if design is None or active_idx is None or encoder is None:
        prepared["z_star"] = torch.zeros(d, dtype=torch.float32, device=device)
        prepared["Z_placed"] = torch.zeros(0, d, dtype=torch.float32, device=device)
        prepared["F_pair"] = torch.zeros(0, pair_dim, dtype=torch.float32, device=device)
        prepared["placed_xy"] = torch.zeros(0, 2, dtype=torch.float32, device=device)
        return prepared

    semantics = env.current_semantics() if hasattr(env, "current_semantics") else None
    with torch.no_grad(), get_autocast_context(device, precision):
        _, z_star, Z_placed = encode_design(
            design, encoder, active_idx, placed_indices, edge_index=edge_index, semantics=semantics
        )
    z_star = z_star.float().to(device)
    Z_placed = Z_placed.float().to(device)

    pair_features = build_pair_features(design, active_idx, placed_indices, semantics=semantics)
    if pair_features.shape[-1] != pair_dim:
        F_pair = torch.zeros(len(placed_indices), pair_dim, dtype=torch.float32, device=device)
        if pair_features.numel() > 0:
            cols = min(pair_dim, pair_features.shape[-1])
            F_pair[:, :cols] = pair_features[:, :cols].to(device)
    else:
        F_pair = pair_features.to(device)

    prepared["z_star"] = z_star
    prepared["Z_placed"] = Z_placed
    prepared["F_pair"] = F_pair
    prepared["placed_xy"] = placed_positions_xy(design, placed_indices).to(device)
    return prepared


@torch.no_grad()
def select_action(
    policy: torch.nn.Module,
    obs: dict[str, torch.Tensor],
    stochastic: bool = False,
    precision: str = "fp32",
) -> int:
    """Select an action (greedy argmax or categorical sample) from the policy."""
    device = next(policy.parameters()).device
    with get_autocast_context(device, precision):
        logits = policy(
            obs["z_star"].to(device),
            obs["Z_placed"].to(device),
            obs["F_pair"].to(device),
            obs["grid_xy"].to(device),
            obs["action_mask"].to(device),
            placed_xy=obs["placed_xy"].to(device) if obs.get("placed_xy") is not None else None,
            hpwl_map=obs["hpwl_map"].to(device=device, dtype=torch.float32) if obs.get("hpwl_map") is not None else None,
        )
    logits = logits.float()
    if torch.isneginf(logits).all():
        logits = torch.zeros_like(logits)
    if stochastic:
        dist = torch.distributions.Categorical(logits=logits)
        return int(dist.sample().item())
    return int(logits.argmax().item())


def evaluate_episode(
    policy: torch.nn.Module,
    encoder: torch.nn.Module | None,
    env: PcbPlacementEnv,
    d: int,
    pair_dim: int,
    stochastic: bool = False,
    precision: str = "fp32",
    edge_index: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run one full episode under greedy or stochastic rollout and return full metrics."""
    # Greedy evaluation defaults to fp32 when precision="auto" to avoid bf16 logit ties.
    eff_precision = "fp32" if (not stochastic and str(precision).strip().lower() == "auto") else precision
    obs, _ = env.reset()
    edges = edge_index
    if edges is None and hasattr(env, "current_design"):
        edges = build_graph_edges(env.current_design())

    use_hpwl_potential = bool(getattr(policy, "use_hpwl_potential", False))
    prepared = prepare_eval_obs(
        env, obs, encoder, d, pair_dim, edge_index=edges, precision=eff_precision,
        use_hpwl_potential=use_hpwl_potential,
    )
    done = False
    total_reward = 0.0
    total_costs: dict[str, float] = {}
    steps = 0
    info: dict[str, Any] = {}

    while not done:
        action = select_action(policy, prepared, stochastic=stochastic, precision=eff_precision)
        obs, reward, terminated, truncated, info = env.step(action)
        prepared = prepare_eval_obs(
            env, obs, encoder, d, pair_dim, edge_index=edges, precision=eff_precision,
            use_hpwl_potential=use_hpwl_potential,
        )
        done = terminated or truncated
        total_reward += float(reward)
        steps += 1
        for k, v in info.get("costs", {}).items():
            total_costs[k] = total_costs.get(k, 0.0) + float(v)

    ep_metrics = info.get("episode_metrics")
    if ep_metrics is None and hasattr(env, "_compute_episode_metrics"):
        ep_metrics = env._compute_episode_metrics(infeasible=bool(info.get("infeasible", False)))
    ep_metrics = ep_metrics or {}

    return {
        "reward": total_reward,
        "mean_step_reward": total_reward / max(steps, 1),
        "steps": steps,
        "costs": total_costs,
        "terminated_normally": not bool(info.get("infeasible", ep_metrics.get("infeasible", False))),
        "stochastic": stochastic,
        "final_hpwl_mm": ep_metrics.get("final_hpwl_mm"),
        "partial_hpwl_mm": ep_metrics.get("partial_hpwl_mm"),
        "expert_hpwl_mm": ep_metrics.get("expert_hpwl_mm"),
        "hpwl_ratio": ep_metrics.get("hpwl_ratio"),
        "final_overlap_mm2": ep_metrics.get("final_overlap_mm2"),
        "expert_overlap_mm2": ep_metrics.get("expert_overlap_mm2"),
        "final_pad_overlap_mm2": ep_metrics.get("final_pad_overlap_mm2"),
        "expert_pad_overlap_mm2": ep_metrics.get("expert_pad_overlap_mm2"),
        "final_clearance_mm2": ep_metrics.get("final_clearance_mm2"),
        "board_area_mm2": ep_metrics.get("board_area_mm2"),
        "placed_count": ep_metrics.get("placed_count", steps),
        "total_components": ep_metrics.get("total_components", steps),
        "placed_fraction": ep_metrics.get("placed_fraction", 1.0),
        "infeasible": bool(info.get("infeasible", ep_metrics.get("infeasible", False))),
        "mask_tier_counts": ep_metrics.get("mask_tier_counts", {}),
    }


def evaluate_random_baseline(
    env: PcbPlacementEnv,
    n_episodes: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate a uniform random-legal policy on ``env``."""
    rng = np.random.default_rng(seed)
    hpwls: list[float] = []
    ratios: list[float] = []
    overlaps: list[float] = []
    pad_overlaps: list[float] = []
    returns: list[float] = []
    infeas = 0

    for _ in range(max(1, int(n_episodes))):
        obs, _ = env.reset()
        done = False
        ep_ret = 0.0
        info: dict[str, Any] = {}
        while not done:
            legal = np.flatnonzero(obs["action_mask"] > 0.5)
            if len(legal) == 0:
                break
            action = int(rng.choice(legal))
            obs, reward, term, trunc, info = env.step(action)
            ep_ret += float(reward)
            done = term or trunc
        em = info.get("episode_metrics") or (
            env._compute_episode_metrics(infeasible=bool(info.get("infeasible", False)))
            if hasattr(env, "_compute_episode_metrics")
            else {}
        )
        ep_infeas = bool(em.get("infeasible", False))
        returns.append(ep_ret)
        if not ep_infeas and em.get("final_hpwl_mm") is not None:
            hpwls.append(float(em["final_hpwl_mm"]))
        if not ep_infeas and em.get("hpwl_ratio") is not None:
            ratios.append(float(em["hpwl_ratio"]))
        if em.get("final_overlap_mm2") is not None:
            overlaps.append(float(em["final_overlap_mm2"]))
        if em.get("final_pad_overlap_mm2") is not None:
            pad_overlaps.append(float(em["final_pad_overlap_mm2"]))
        if ep_infeas:
            infeas += 1

    n_ep = max(len(returns), 1)
    return {
        "n_episodes": n_ep,
        "mean_return": sum(returns) / n_ep,
        "mean_hpwl_mm": (sum(hpwls) / len(hpwls)) if hpwls else None,
        "mean_hpwl_ratio": (sum(ratios) / len(ratios)) if ratios else None,
        "mean_overlap_mm2": (sum(overlaps) / len(overlaps)) if overlaps else None,
        "mean_pad_overlap_mm2": (sum(pad_overlaps) / len(pad_overlaps)) if pad_overlaps else None,
        "infeasible_rate": infeas / n_ep,
    }


def _geometric_mean(values: list[float]) -> float | None:
    positives = [max(float(v), 1e-6) for v in values if v is not None and math.isfinite(float(v))]
    if not positives:
        return None
    return math.exp(sum(math.log(v) for v in positives) / len(positives))


def route_design_stats(
    design_json: str,
    num_iterations: int = 2,
    grid_scale: int = 2,
) -> dict[str, Any] | None:
    """Route a serialized SCPT design via deterministic ``pcb_router`` and return stats."""
    try:
        from scpt.rust_bridge.router_client import route
        routed_json = route(
            design_json,
            num_iterations=int(num_iterations),
            grid_scale=int(grid_scale),
        )
        return json.loads(routed_json).get("routes", {}).get("stats", {})
    except Exception:
        return None


def expert_routing_baselines(
    eval_envs: list[PcbPlacementEnv],
    num_iterations: int = 2,
    grid_scale: int = 2,
) -> dict[str, dict[str, Any]]:
    """Compute and cache deterministic expert routing stats for held-out boards once."""
    cache: dict[str, dict[str, Any]] = {}
    for env in eval_envs:
        bp = str(getattr(env, "board_path", ""))
        expert_json = getattr(env, "_expert_json", None)
        if not bp or not expert_json:
            continue
        stats = route_design_stats(expert_json, num_iterations=num_iterations, grid_scale=grid_scale)
        if stats is not None:
            cache[bp] = stats
    return cache


def evaluate_policy_on_boards(
    policy: torch.nn.Module,
    encoder: torch.nn.Module | None,
    envs_or_paths: list[PcbPlacementEnv | str | Path],
    env_cfg: EnvConfig | None,
    d: int,
    pair_dim: int,
    stochastic: bool = False,
    n_episodes: int = 1,
    precision: str = "fp32",
    overlap_penalty_weight: float = 50.0,
    max_excess_overlap_frac: float = 0.002,
    route_eval: bool = False,
    route_iterations: int = 2,
    route_grid_scale: int = 2,
    expert_route_cache: dict[str, dict[str, Any]] | None = None,
    route_wl_weight: float = 0.30,
    route_via_weight: float = 0.05,
    route_completion_penalty: float = 10.0,
) -> dict[str, Any]:
    """Evaluate a policy across multiple boards and compute a hard-gated selection score.

    The ``selection_score`` (lower is better) uses a lexicographic compliance gate so
    overlap-cheating checkpoints can NEVER beat courtyard-compliant layouts:
      - **Compliant** (``infeasible_rate == 0.0`` and
        ``mean_excess_overlap_frac <= max_excess_overlap_frac``):
        - When ``route_eval=False``: ``selection_score = eff_gmean``.
        - When ``route_eval=True``: blends geometric-mean HPWL ratio with
          deterministic ``pcb_router`` routed wirelength ratio, via ratio, and
          any completion deficit relative to the expert layout's routed baseline.
      - **Non-compliant** (excess courtyard overlap above expert exceeds budget, or
        any board deadlocks):
        ``selection_score = 100.0 + base_score + overlap_penalty_weight * mean_excess_ov + 20.0 * mean_infeas``.
    """
    was_pol_training = policy.training
    was_enc_training = encoder.training if encoder is not None else False
    policy.eval()
    if encoder is not None:
        encoder.eval()

    per_board: list[dict[str, Any]] = []
    ratios_for_gmean: list[float] = []
    eff_ratios: list[float] = []
    overlaps: list[float] = []
    expert_overlaps: list[float] = []
    excess_overlaps_mm2: list[float] = []
    pad_overlaps: list[float] = []
    excess_overlap_fracs: list[float] = []
    boards_exceeding_expert = 0
    returns: list[float] = []
    infeasible_flags: list[float] = []
    routed_wl_ratios: list[float] = []
    routed_via_ratios: list[float] = []
    routed_comp_deficits: list[float] = []

    try:
        for item in envs_or_paths:
            env = item if isinstance(item, PcbPlacementEnv) else PcbPlacementEnv(item, env_cfg)
            board_path_str = str(getattr(env, "board_path", "board"))
            board_name = Path(board_path_str).stem
            ep_runs = [
                evaluate_episode(
                    policy, encoder, env, d, pair_dim,
                    stochastic=stochastic, precision=precision,
                )
                for _ in range(max(1, int(n_episodes)))
            ]
            mean_ret = sum(e["reward"] for e in ep_runs) / len(ep_runs)
            # Only report HPWL / HPWL-ratio from COMPLETE (feasible) layouts.
            feasible_runs = [e for e in ep_runs if not e["infeasible"]]
            hpwls = [e["final_hpwl_mm"] for e in feasible_runs if e["final_hpwl_mm"] is not None]
            ratios = [e["hpwl_ratio"] for e in feasible_runs if e["hpwl_ratio"] is not None]
            ovs = [e["final_overlap_mm2"] for e in ep_runs if e["final_overlap_mm2"] is not None]
            pad_ovs = [e["final_pad_overlap_mm2"] for e in ep_runs if e.get("final_pad_overlap_mm2") is not None]
            inf_rate = sum(1.0 for e in ep_runs if e["infeasible"]) / len(ep_runs)

            mean_hpwl = (sum(hpwls) / len(hpwls)) if hpwls else None
            mean_ratio = (sum(ratios) / len(ratios)) if ratios else None
            mean_ov = (sum(ovs) / len(ovs)) if ovs else None
            mean_pad_ov = (sum(pad_ovs) / len(pad_ovs)) if pad_ovs else None
            exp_hpwl = ep_runs[0].get("expert_hpwl_mm")
            exp_ov = ep_runs[0].get("expert_overlap_mm2") or 0.0
            exp_pad_ov = ep_runs[0].get("expert_pad_overlap_mm2") or 0.0
            board_area = ep_runs[0].get("board_area_mm2") or 1.0

            returns.append(mean_ret)
            infeasible_flags.append(inf_rate)
            expert_overlaps.append(exp_ov)
            excess_ov_mm2 = None
            if mean_ov is not None:
                overlaps.append(mean_ov)
                excess_ov_mm2 = max(0.0, mean_ov - exp_ov)
                excess_overlaps_mm2.append(excess_ov_mm2)
                excess_overlap_fracs.append(excess_ov_mm2 / max(board_area, 1.0))
                if excess_ov_mm2 > 1e-3:
                    boards_exceeding_expert += 1
            if mean_pad_ov is not None:
                pad_overlaps.append(mean_pad_ov)
            if mean_ratio is not None and inf_rate == 0.0:
                ratios_for_gmean.append(mean_ratio)
                eff_ratios.append(mean_ratio)
            elif mean_ratio is not None:
                # Blend feasible runs with infeasible penalty ratio for partial deadlocks.
                eff_ratios.append((1.0 - inf_rate) * mean_ratio + inf_rate * 5.0)
            else:
                eff_ratios.append(5.0 if inf_rate > 0.0 else 1.0)

            board_route_info: dict[str, Any] | None = None
            if route_eval and inf_rate == 0.0 and hasattr(env, "current_design"):
                pol_r = route_design_stats(
                    json.dumps(env.current_design()),
                    num_iterations=route_iterations,
                    grid_scale=route_grid_scale,
                )
                exp_r = (expert_route_cache or {}).get(board_path_str)
                if exp_r is None and hasattr(env, "_expert_json"):
                    exp_r = route_design_stats(
                        env._expert_json,
                        num_iterations=route_iterations,
                        grid_scale=route_grid_scale,
                    )
                    if expert_route_cache is not None and exp_r is not None:
                        expert_route_cache[board_path_str] = exp_r
                if pol_r is not None and exp_r is not None:
                    p_wl = float(pol_r.get("wirelength_mm", 0.0))
                    e_wl = float(exp_r.get("wirelength_mm", 0.0))
                    p_vias = float(pol_r.get("num_vias", 0.0))
                    e_vias = float(exp_r.get("num_vias", 0.0))
                    p_comp = float(pol_r.get("completion_rate", 0.0))
                    e_comp = float(exp_r.get("completion_rate", 0.0))
                    wl_ratio = (p_wl / e_wl) if (e_wl > 1e-3 and p_wl > 1e-3) else None
                    via_ratio = (p_vias + 1.0) / (e_vias + 1.0)
                    comp_def = max(0.0, e_comp - p_comp)
                    if wl_ratio is not None:
                        routed_wl_ratios.append(wl_ratio)
                    routed_via_ratios.append(via_ratio)
                    routed_comp_deficits.append(comp_def)
                    board_route_info = {
                        "policy_routed_nets": pol_r.get("num_routed_nets", 0),
                        "expert_routed_nets": exp_r.get("num_routed_nets", 0),
                        "total_nets": pol_r.get("total_nets", 0),
                        "policy_wl_mm": p_wl,
                        "expert_wl_mm": e_wl,
                        "routed_wl_ratio": wl_ratio,
                        "policy_vias": int(p_vias),
                        "expert_vias": int(e_vias),
                        "via_ratio": via_ratio,
                        "completion_deficit": comp_def,
                    }

            per_board.append({
                "board": board_path_str,
                "board_name": board_name,
                "mean_return": mean_ret,
                "final_hpwl_mm": mean_hpwl,
                "expert_hpwl_mm": exp_hpwl,
                "hpwl_ratio": mean_ratio,
                "final_overlap_mm2": mean_ov,
                "expert_overlap_mm2": exp_ov,
                "excess_overlap_mm2": excess_ov_mm2,
                "final_pad_overlap_mm2": mean_pad_ov,
                "expert_pad_overlap_mm2": exp_pad_ov,
                "infeasible_rate": inf_rate,
                "placed_fraction": sum(e["placed_fraction"] for e in ep_runs) / len(ep_runs),
                "routing": board_route_info,
            })
    finally:
        policy.train(was_pol_training)
        if encoder is not None:
            encoder.train(was_enc_training)

    gmean_ratio = _geometric_mean(ratios_for_gmean)
    eff_gmean = _geometric_mean(eff_ratios)
    mean_excess_ov = (
        sum(excess_overlap_fracs) / len(excess_overlap_fracs)
        if excess_overlap_fracs
        else 0.0
    )
    mean_excess_ov_mm2 = (
        sum(excess_overlaps_mm2) / len(excess_overlaps_mm2)
        if excess_overlaps_mm2
        else 0.0
    )
    mean_infeas = (sum(infeasible_flags) / len(infeasible_flags)) if infeasible_flags else 0.0
    overlap_compliant = (
        mean_infeas == 0.0 and mean_excess_ov <= float(max_excess_overlap_frac)
    )
    base_hpwl = eff_gmean if eff_gmean is not None else float("inf")

    routed_wl_gmean = _geometric_mean(routed_wl_ratios)
    mean_via_ratio = (sum(routed_via_ratios) / len(routed_via_ratios)) if routed_via_ratios else None
    mean_comp_deficit = (sum(routed_comp_deficits) / len(routed_comp_deficits)) if routed_comp_deficits else None

    if route_eval and routed_wl_gmean is not None and math.isfinite(base_hpwl):
        w_r = max(0.0, min(1.0, float(route_wl_weight)))
        base_score = (
            (1.0 - w_r) * base_hpwl
            + w_r * routed_wl_gmean
            + float(route_via_weight) * max(0.0, (mean_via_ratio or 1.0) - 1.0)
            + float(route_completion_penalty) * (mean_comp_deficit or 0.0)
        )
    else:
        base_score = base_hpwl

    if overlap_compliant:
        selection_score = base_score
    else:
        selection_score = (
            100.0
            + base_score
            + overlap_penalty_weight * mean_excess_ov
            + 20.0 * mean_infeas
        )

    return {
        "n_boards": len(per_board),
        "mean_return": (sum(returns) / len(returns)) if returns else None,
        "hpwl_ratio_gmean": gmean_ratio,
        "routed_wl_ratio_gmean": routed_wl_gmean,
        "routed_via_ratio_mean": mean_via_ratio,
        "routed_completion_deficit_mean": mean_comp_deficit,
        "mean_overlap_mm2": (sum(overlaps) / len(overlaps)) if overlaps else None,
        "mean_expert_overlap_mm2": (sum(expert_overlaps) / len(expert_overlaps)) if expert_overlaps else None,
        "mean_excess_overlap_mm2": mean_excess_ov_mm2,
        "mean_pad_overlap_mm2": (sum(pad_overlaps) / len(pad_overlaps)) if pad_overlaps else None,
        "mean_excess_overlap_frac": mean_excess_ov,
        "n_boards_exceeding_expert_overlap": boards_exceeding_expert,
        "overlap_compliant": overlap_compliant,
        "infeasible_rate": mean_infeas,
        "selection_score": selection_score,
        "per_board": per_board,
    }
