"""SCPT-RL training entrypoint.

Two-phase training loop:
  Phase 1 — BC warm-start: imitate expert placements (and rotations) from KiCad
            board files, evaluated on a held-out BC validation split.
  Phase 2 — PPO-EAL fine-tuning: policy-gradient with augmented-Lagrangian
            constraint enforcement, per-board completed-episode metrics, and
            periodic held-out greedy evaluation with best-checkpoint selection.

Usage::

    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --no-wandb --seed 42

Checkpoints are written to <run_dir>/checkpoints/:
  - iter_000000.pt  (post-BC reference checkpoint, same seed)
  - iter_NNNNNN.pt  (every `checkpoint_interval` outer iterations)
  - best.pt         (lowest held-out greedy selection score)
  - latest.pt       (final checkpoint reached)
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from scpt.utils import (
    configure_torch_backends,
    load_cfg as _load_cfg,
    ns_to_dict as _ns_to_dict,
    resolve_amp_dtype,
    seed_everything,
    select_device as _select_device,
    validate_cfg,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("scpt.train")


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_models(cfg: SimpleNamespace):
    """Instantiate heterogeneous GNN encoder, SCPT policy, and value heads."""
    from scpt.model.gnn_encoder import DEFAULT_NODE_DIMS, HeteroPCBEncoder
    from scpt.model.scpt_transformer import SCPTPolicy
    from scpt.model.value_heads import ValueHeads

    n_rotations = max(1, int(getattr(cfg.env, "n_rotations", 1)))
    gnn_layers = int(getattr(cfg.model, "gnn_layers", 2))
    max_query_tokens = getattr(cfg.model, "max_query_tokens", 65536)
    use_null_slot = bool(getattr(cfg.model, "use_null_slot", True))
    use_distance_bias = bool(getattr(cfg.model, "use_distance_bias", True))
    use_pair_features = bool(getattr(cfg.model, "use_pair_features", True))
    use_hpwl_potential = bool(getattr(cfg.model, "use_hpwl_potential", False))

    encoder = HeteroPCBEncoder(
        node_dims=DEFAULT_NODE_DIMS,
        hidden=cfg.model.d,
        n_mp_layers=gnn_layers,
    )
    policy = SCPTPolicy(
        d=cfg.model.d,
        pair_dim=cfg.model.pair_dim,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        max_query_tokens=max_query_tokens,
        n_rotations=n_rotations,
        use_null_slot=use_null_slot,
        use_distance_bias=use_distance_bias,
        use_pair_features=use_pair_features,
        use_hpwl_potential=use_hpwl_potential,
    )
    value_heads = ValueHeads(
        d=cfg.model.d,
        constraint_names=list(cfg.ppo.constraint_names),
    )
    logger.info(
        "Encoder (%d MP layers): %d params | Policy (R=%d, chunk=%s): %d params | ValueHeads: %d params",
        gnn_layers,
        sum(p.numel() for p in encoder.parameters()),
        n_rotations,
        max_query_tokens,
        sum(p.numel() for p in policy.parameters()),
        sum(p.numel() for p in value_heads.parameters()),
    )
    return encoder, policy, value_heads


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    run_dir: Path,
    encoder: torch.nn.Module,
    policy: torch.nn.Module,
    value_heads: torch.nn.Module,
    dual_updater,
    outer_iter: int,
    cfg: SimpleNamespace,
    filename: str | None = None,
    extra: dict[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    bc_ref_path: str | None = None,
) -> Path:
    """Save a checkpoint. Returns the path written."""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / (filename if filename is not None else f"iter_{outer_iter:06d}.pt")
    payload: dict[str, Any] = {
        "outer_iter": outer_iter,
        "encoder_state": encoder.state_dict(),
        "policy_state": policy.state_dict(),
        "value_heads_state": value_heads.state_dict(),
        "lambdas": dual_updater.lambdas if dual_updater is not None else {},
        "ema": dict(dual_updater._ema) if dual_updater is not None else {},
        "cfg": _ns_to_dict(cfg),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if bc_ref_path is not None:
        payload["bc_ref_path"] = str(bc_ref_path)
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    logger.info("Checkpoint → %s", path)
    return path


def load_checkpoint(
    path: str | Path,
    encoder: torch.nn.Module,
    policy: torch.nn.Module,
    value_heads: torch.nn.Module,
    dual_updater,
    optimizer: torch.optim.Optimizer | None = None,
    out_meta: dict[str, Any] | None = None,
) -> int:
    """Load weights (and optional optimizer state) from a checkpoint. Returns outer_iter."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

    if "encoder_state" in ckpt and encoder is not None:
        encoder.load_state_dict(ckpt["encoder_state"])

    policy.load_state_dict(ckpt["policy_state"])
    value_heads.load_state_dict(ckpt["value_heads_state"])
    for k, v in ckpt.get("lambdas", {}).items():
        if k in dual_updater._lambdas:
            dual_updater._lambdas[k] = v
    for k, v in ckpt.get("ema", {}).items():
        if k in dual_updater._ema:
            dual_updater._ema[k] = v
    if optimizer is not None and "optimizer_state" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state"])
            logger.info("Restored optimizer state from %s", path)
        except Exception as exc:
            logger.warning("Could not restore optimizer state (%s); continuing with fresh optimizer", exc)
    if out_meta is not None:
        if "bc_ref_path" in ckpt:
            out_meta["bc_ref_path"] = ckpt["bc_ref_path"]
    outer_iter = ckpt.get("outer_iter", 0)
    logger.info("Loaded checkpoint from %s (outer_iter=%d)", path, outer_iter)
    return outer_iter


# ---------------------------------------------------------------------------
# Phase 1: BC warm-start
# ---------------------------------------------------------------------------

def _build_bc_cfg(cfg: SimpleNamespace) -> SimpleNamespace:
    """Construct the bc_cfg namespace needed by BCDataset / bc_pretrain / eval_bc_loss."""
    bc_ns = getattr(cfg, "bc", None)
    bc_rings = getattr(bc_ns, "enforce_parent_rings", None) if bc_ns is not None else None
    enforce_parent_rings = bool(
        getattr(cfg.env, "enforce_parent_rings", False) if bc_rings is None else bc_rings
    )
    return SimpleNamespace(
        grid_resolution_mm=cfg.env.grid_resolution_mm,
        max_grid_cells=getattr(cfg.env, "max_grid_cells", None),
        min_spacing_mm=cfg.env.min_spacing_mm,
        n_rotations=max(1, int(getattr(cfg.env, "n_rotations", 1))),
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
        enforce_parent_rings=enforce_parent_rings,
        decap_ring_mm=float(getattr(cfg.env, "decap_ring_mm", 8.0)),
        crystal_ring_mm=float(getattr(cfg.env, "crystal_ring_mm", 10.0)),
        protection_ring_mm=float(getattr(cfg.env, "protection_ring_mm", 14.0)),
        diff_pair_ring_mm=float(getattr(cfg.env, "diff_pair_ring_mm", 12.0)),
        use_hpwl_potential=bool(getattr(cfg.model, "use_hpwl_potential", False)),
        d=cfg.model.d,
        pair_dim=cfg.model.pair_dim,
        epochs=getattr(cfg.bc, "epochs", 1),
        lr=getattr(cfg.bc, "lr", 1e-3),
        weight_decay=float(getattr(cfg.bc, "weight_decay", 0.0)),
        bc_batch_size=getattr(cfg.bc, "batch_size", 32),
        augment_d4=bool(getattr(cfg.bc, "augment_d4", False)),
        spatial_label_sigma_cells=float(getattr(cfg.bc, "spatial_label_sigma_cells", 0.0)),
        patience=getattr(cfg.bc, "patience", None),
        max_steps_per_board_per_epoch=getattr(cfg.bc, "max_steps_per_board_per_epoch", None),
        precision=getattr(cfg, "precision", "auto"),
        eval_precision=getattr(cfg, "eval_precision", "fp32"),
    )


def run_bc_phase(
    policy: torch.nn.Module,
    cfg: SimpleNamespace,
    use_wandb: bool,
    log_path: Path | None = None,
    encoder: torch.nn.Module | None = None,
) -> None:
    """Behavioural-cloning warm-start phase with held-out BC validation."""
    from scpt.training.bc_pretrain import BCDataset, bc_pretrain, eval_bc_loss, uniform_bc_loss

    board_paths = list(cfg.bc.board_paths) if hasattr(cfg.bc, "board_paths") else []
    if not board_paths:
        logger.warning("bc.board_paths is empty — skipping BC phase")
        return

    val_board_paths = (
        list(cfg.bc.val_board_paths)
        if hasattr(cfg.bc, "val_board_paths") and cfg.bc.val_board_paths
        else []
    )

    bc_cfg = _build_bc_cfg(cfg)

    logger.info("Building BC train dataset from %d board(s)…", len(board_paths))
    train_dataset = BCDataset(board_paths=board_paths, cfg=bc_cfg)
    logger.info("BC train dataset: %d episodes, %d steps", len(train_dataset), len(train_dataset.all_steps()))

    val_dataset = None
    if val_board_paths:
        logger.info("Building held-out BC val dataset from %d board(s)…", len(val_board_paths))
        # Never augment the validation split — keep val loss directly comparable to uniform baseline.
        val_cfg = SimpleNamespace(**vars(bc_cfg))
        val_cfg.augment_d4 = False
        val_cfg.spatial_label_sigma_cells = 0.0
        val_cfg.precision = getattr(bc_cfg, "eval_precision", "fp32")
        val_dataset = BCDataset(board_paths=val_board_paths, cfg=val_cfg)
        logger.info("BC val dataset: %d episodes, %d steps", len(val_dataset), len(val_dataset.all_steps()))

    train_baseline = uniform_bc_loss(train_dataset)
    history = bc_pretrain(
        policy, train_dataset, bc_cfg, encoder=encoder, val_dataset=val_dataset
    ) or []

    eval_cfg = SimpleNamespace(**vars(bc_cfg))
    eval_cfg.spatial_label_sigma_cells = 0.0
    eval_cfg.precision = getattr(bc_cfg, "eval_precision", "fp32")
    train_eval_loss = eval_bc_loss(policy, train_dataset, eval_cfg, encoder=encoder)
    if val_dataset is not None and len(val_dataset.all_steps()) > 0:
        val_loss = eval_bc_loss(policy, val_dataset, eval_cfg, encoder=encoder)
        val_baseline = uniform_bc_loss(val_dataset)
        eval_split = "val"
    else:
        val_loss = train_eval_loss
        val_baseline = train_baseline
        eval_split = "train"

    logger.info(
        "BC complete. train_eval_loss=%.4f (uniform %.4f) | %s_eval_loss=%.4f (uniform %.4f)",
        train_eval_loss, train_baseline, eval_split, val_loss, val_baseline,
    )
    if val_loss > val_baseline - 0.1:
        logger.warning(
            "BC %s eval loss %.4f is within 0.1 nats of uniform-random (%.4f).",
            eval_split, val_loss, val_baseline,
        )
    if log_path is not None:
        for epoch, tl in enumerate(history):
            _append_jsonl(log_path, {"bc_epoch": epoch + 1, "bc/train_loss": tl, "phase": "bc_train"})
        _append_jsonl(log_path, {
            "iter": 0,
            "bc/train_eval_loss": train_eval_loss,
            "bc/eval_loss": val_loss,
            "bc/eval_split": eval_split,
            "bc/uniform_baseline": val_baseline,
            "bc/train_uniform_baseline": train_baseline,
            "phase": "bc",
        })
    if use_wandb:
        try:
            import wandb
            wandb.log({
                "bc/train_eval_loss": train_eval_loss,
                "bc/eval_loss": val_loss,
                "bc/uniform_baseline": val_baseline,
                "phase": "bc_done",
            })
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Phase 2: PPO-EAL loop
# ---------------------------------------------------------------------------

def _summarize_completed_episodes(completed: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate completed-episode return, HPWL (feasible only), overlap, and infeasibility."""
    if not completed:
        return {
            "episodes_completed": 0,
            "episode_return_mean": None,
            "episode_hpwl_mm_mean": None,
            "episode_hpwl_ratio_mean": None,
            "episode_overlap_mm2_mean": None,
            "episode_pad_overlap_mm2_mean": None,
            "episode_placed_fraction_mean": None,
            "episode_infeasible_rate": None,
        }
    rets = [float(e["return"]) for e in completed if e.get("return") is not None]
    # Only average HPWL metrics across COMPLETE (feasible) placements.
    feasible = [e for e in completed if not e.get("infeasible", False)]
    hpwls = [float(e["final_hpwl_mm"]) for e in feasible if e.get("final_hpwl_mm") is not None]
    ratios = [float(e["hpwl_ratio"]) for e in feasible if e.get("hpwl_ratio") is not None]
    ovs = [float(e["final_overlap_mm2"]) for e in completed if e.get("final_overlap_mm2") is not None]
    pad_ovs = [float(e["final_pad_overlap_mm2"]) for e in completed if e.get("final_pad_overlap_mm2") is not None]
    placed_fracs = [float(e["placed_fraction"]) for e in completed if e.get("placed_fraction") is not None]
    infeas = [1.0 if e.get("infeasible", False) else 0.0 for e in completed]
    return {
        "episodes_completed": len(completed),
        "episode_return_mean": (sum(rets) / len(rets)) if rets else None,
        "episode_hpwl_mm_mean": (sum(hpwls) / len(hpwls)) if hpwls else None,
        "episode_hpwl_ratio_mean": (sum(ratios) / len(ratios)) if ratios else None,
        "episode_overlap_mm2_mean": (sum(ovs) / len(ovs)) if ovs else None,
        "episode_pad_overlap_mm2_mean": (sum(pad_ovs) / len(pad_ovs)) if pad_ovs else None,
        "episode_placed_fraction_mean": (sum(placed_fracs) / len(placed_fracs)) if placed_fracs else None,
        "episode_infeasible_rate": (sum(infeas) / len(infeas)) if infeas else None,
    }


def _run_heldout_eval(
    *,
    policy: torch.nn.Module,
    encoder: torch.nn.Module,
    value_heads: torch.nn.Module,
    dual_updater,
    eval_envs: list,
    cfg: SimpleNamespace,
    run_dir: Path,
    outer_iter: int,
    best_state: dict[str, Any],
    log_path: Path | None,
    use_wandb: bool,
    optimizer: torch.optim.Optimizer | None = None,
    bc_ref_path: str | None = None,
    expert_route_cache: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Evaluate greedy policy on held-out boards in fp32, log metrics, and update best.pt."""
    if not eval_envs:
        return
    from scpt.training.eval_utils import evaluate_policy_on_boards

    # Default held-out greedy eval to true IEEE fp32 (no bf16 / no TF32 truncation)
    # so greedy argmax and best.pt selection are strictly reproducible.
    eval_precision = str(getattr(cfg, "eval_precision", "fp32"))
    eval_ns = getattr(cfg, "eval", None)
    max_excess_ov_frac = float(getattr(eval_ns, "max_excess_overlap_frac", 0.002))
    route_eval = bool(getattr(eval_ns, "route_eval", False))
    route_iterations = int(getattr(eval_ns, "route_iterations", 2))
    route_grid_scale = int(getattr(eval_ns, "route_grid_scale", 2))
    route_wl_weight = float(getattr(eval_ns, "route_wl_weight", 0.30))
    route_via_weight = float(getattr(eval_ns, "route_via_weight", 0.05))
    prev_tf32 = bool(getattr(cfg, "allow_tf32", True))
    if eval_precision == "fp32":
        configure_torch_backends(allow_tf32=False)
    try:
        summary = evaluate_policy_on_boards(
            policy=policy,
            encoder=encoder,
            envs_or_paths=eval_envs,
            env_cfg=None,
            d=cfg.model.d,
            pair_dim=cfg.model.pair_dim,
            stochastic=False,
            n_episodes=1,
            precision=eval_precision,
            max_excess_overlap_frac=max_excess_ov_frac,
            route_eval=route_eval,
            route_iterations=route_iterations,
            route_grid_scale=route_grid_scale,
            expert_route_cache=expert_route_cache,
            route_wl_weight=route_wl_weight,
            route_via_weight=route_via_weight,
        )
    finally:
        if eval_precision == "fp32":
            configure_torch_backends(allow_tf32=prev_tf32)
    score = float(summary["selection_score"])
    is_best = score < best_state["score"]
    if is_best:
        best_state["score"] = score
        best_state["iter"] = outer_iter
        save_checkpoint(
            run_dir, encoder, policy, value_heads, dual_updater, outer_iter, cfg,
            filename="best.pt",
            optimizer=optimizer,
            bc_ref_path=bc_ref_path,
            extra={
                "best_score": score,
                "best_iter": outer_iter,
                "heldout_eval": summary,
            },
        )

    gmean_str = (
        f"{summary['hpwl_ratio_gmean']:.3f}x"
        if summary["hpwl_ratio_gmean"] is not None
        else "n/a"
    )
    route_str = ""
    if summary.get("routed_wl_ratio_gmean") is not None:
        via_s = f"{summary['routed_via_ratio_mean']:.2f}x" if summary.get("routed_via_ratio_mean") is not None else "n/a"
        route_str = f"  routed_wl={summary['routed_wl_ratio_gmean']:.3f}x  vias={via_s}"
    ov_str = (
        f"{summary['mean_overlap_mm2']:.2f}mm²"
        if summary["mean_overlap_mm2"] is not None
        else "n/a"
    )
    ex_ov_str = f"{summary.get('mean_excess_overlap_mm2', 0.0):.2f}mm²"
    gate_tag = "OK" if summary.get("overlap_compliant", False) else "OVERLAP-EXCEEDED"
    logger.info(
        "[%05d] Held-out greedy (%d boards): score=%.4f [%s]  hpwl_gmean=%s%s  overlap=%s (excess=%s)  infeas=%.1f%%%s",
        outer_iter,
        summary["n_boards"],
        score,
        gate_tag,
        gmean_str,
        route_str,
        ov_str,
        ex_ov_str,
        100.0 * summary["infeasible_rate"],
        "  ★ NEW BEST" if is_best else f"  (best={best_state['score']:.4f} @ iter {best_state['iter']})",
    )

    if log_path is not None:
        rec = {
            "iter": outer_iter,
            "phase": "eval",
            "eval/heldout_score": score,
            "eval/heldout_hpwl_ratio_gmean": summary["hpwl_ratio_gmean"],
            "eval/heldout_routed_wl_ratio_gmean": summary.get("routed_wl_ratio_gmean"),
            "eval/heldout_routed_via_ratio_mean": summary.get("routed_via_ratio_mean"),
            "eval/heldout_routed_completion_deficit": summary.get("routed_completion_deficit_mean"),
            "eval/heldout_overlap_mm2_mean": summary["mean_overlap_mm2"],
            "eval/heldout_excess_overlap_mm2_mean": summary.get("mean_excess_overlap_mm2"),
            "eval/heldout_overlap_compliant": bool(summary.get("overlap_compliant", False)),
            "eval/heldout_infeasible_rate": summary["infeasible_rate"],
            "eval/heldout_return_mean": summary["mean_return"],
            "eval/is_best": is_best,
            "eval/per_board": {
                b["board_name"]: {
                    "hpwl_ratio": b["hpwl_ratio"],
                    "final_hpwl_mm": b["final_hpwl_mm"],
                    "final_overlap_mm2": b["final_overlap_mm2"],
                    "excess_overlap_mm2": b.get("excess_overlap_mm2"),
                    "infeasible_rate": b["infeasible_rate"],
                    "routing": b.get("routing"),
                }
                for b in summary["per_board"]
            },
        }
        _append_jsonl(log_path, rec)

    if use_wandb:
        try:
            import wandb
            wb = {
                "eval/heldout_score": score,
                "eval/heldout_hpwl_ratio_gmean": summary["hpwl_ratio_gmean"],
                "eval/heldout_overlap_mm2_mean": summary["mean_overlap_mm2"],
                "eval/heldout_excess_overlap_mm2_mean": summary.get("mean_excess_overlap_mm2"),
                "eval/heldout_overlap_compliant": float(bool(summary.get("overlap_compliant", False))),
                "eval/heldout_infeasible_rate": summary["infeasible_rate"],
            }
            if summary.get("routed_wl_ratio_gmean") is not None:
                wb["eval/heldout_routed_wl_ratio_gmean"] = summary["routed_wl_ratio_gmean"]
            if summary.get("routed_via_ratio_mean") is not None:
                wb["eval/heldout_routed_via_ratio_mean"] = summary["routed_via_ratio_mean"]
            for b in summary["per_board"]:
                bn = b["board_name"]
                if b["hpwl_ratio"] is not None:
                    wb[f"eval/hpwl_ratio/{bn}"] = b["hpwl_ratio"]
                if b["final_overlap_mm2"] is not None:
                    wb[f"eval/overlap_mm2/{bn}"] = b["final_overlap_mm2"]
            wandb.log(wb, step=outer_iter)
        except Exception:
            pass


class _SmoothWeightedBoardScheduler:
    """Deterministic smooth weighted round-robin scheduler over training boards.

    Guarantees each board receives its exact target share in every window without
    random droughts. With ``mode="round_robin"`` (or ``power=0``), reduces to
    plain 1:1 round-robin. With ``mode="proportional"``, weights each board by
    ``n_placeable ** power`` (e.g. ``power=0.75``) so large boards receive the
    majority of PPO updates instead of being starved by 4-9 part boards.
    """

    def __init__(self, envs: list, mode: str = "proportional", power: float = 0.75):
        self.envs = list(envs)
        self.mode = str(mode).strip().lower()
        if self.mode == "round_robin" or power <= 0.0:
            self.weights = [1.0 for _ in self.envs]
        else:
            self.weights = [
                float(max(getattr(e, "n_placeable", 1), 1)) ** float(power)
                for e in self.envs
            ]
        self._total = sum(self.weights) or 1.0
        self._current = [0.0 for _ in self.envs]

    def next_env(self, outer_iter: int):
        if self.mode == "round_robin":
            return self.envs[outer_iter % len(self.envs)]
        best_idx = 0
        best_val = float("-inf")
        for i, w in enumerate(self.weights):
            self._current[i] += w
            if self._current[i] > best_val:
                best_val = self._current[i]
                best_idx = i
        self._current[best_idx] -= self._total
        return self.envs[best_idx]


def run_ppo_phase(
    encoder,
    policy: torch.nn.Module,
    value_heads: torch.nn.Module,
    cfg: SimpleNamespace,
    run_dir: Path,
    use_wandb: bool,
    log_path: Path | None = None,
    resume_from: str | None = None,
    bc_ref_from: str | None = None,
) -> None:
    """PPO-EAL fine-tuning phase."""
    from scpt.agent.ppo_eal import PPOEALTrainer

    board_paths = list(cfg.env.board_paths) if hasattr(cfg.env, "board_paths") else []
    if not board_paths:
        logger.warning("env.board_paths is empty — skipping PPO-EAL phase")
        return

    dual_alpha_raw = cfg.ppo.dual_alpha
    if isinstance(dual_alpha_raw, SimpleNamespace):
        dual_alpha_raw = _ns_to_dict(dual_alpha_raw)

    ppo_cfg = SimpleNamespace(
        d=cfg.model.d,
        pair_dim=cfg.model.pair_dim,
        clip_eps=cfg.ppo.clip_eps,
        gamma=cfg.ppo.gamma,
        gae_lambda=cfg.ppo.gae_lambda,
        sigma=cfg.ppo.sigma,
        constraint_names=list(cfg.ppo.constraint_names),
        constraint_budgets=_ns_to_dict(cfg.ppo.constraint_budgets),
        lr=cfg.ppo.lr,
        critic_lr=getattr(cfg.ppo, "critic_lr", cfg.ppo.lr),
        constraint_critic_lr=getattr(cfg.ppo, "constraint_critic_lr", cfg.ppo.lr / 5.0),
        critic_warmup_iters=getattr(cfg.ppo, "critic_warmup_iters", 0),
        kl_coef=getattr(cfg.ppo, "kl_coef", 0.0),
        bc_aux_coef=float(getattr(cfg.ppo, "bc_aux_coef", 0.0)),
        bc_aux_batch_size=int(getattr(cfg.ppo, "bc_aux_batch_size", 8)),
        bc_aux_sigma_cells=float(getattr(cfg.bc, "spatial_label_sigma_cells", 1.5)) if hasattr(cfg, "bc") else 1.5,
        seed=int(getattr(cfg, "seed", 42)),
        normalize_loss_by_lambda=bool(getattr(cfg.ppo, "normalize_loss_by_lambda", False)),
        epochs=cfg.ppo.epochs,
        minibatch_size=cfg.ppo.minibatch_size,
        finish_episode=bool(getattr(cfg.ppo, "finish_episode", False)),
        max_steps_per_iter=getattr(cfg.ppo, "max_steps_per_iter", None),
        target_kl=getattr(cfg.ppo, "target_kl", None),
        dual_alpha=dual_alpha_raw,
        dual_ema_decay=cfg.ppo.dual_ema_decay,
        dual_max_lambda=float(getattr(cfg.ppo, "dual_max_lambda", 100.0)),
        precision=getattr(cfg, "precision", "auto"),
    )

    trainer = PPOEALTrainer(policy, value_heads, ppo_cfg, encoder=encoder)
    start_iter = 0
    resume_meta: dict[str, Any] = {}
    bc_ref_path_str: str | None = None

    if resume_from:
        start_iter = load_checkpoint(
            resume_from,
            encoder,
            policy,
            value_heads,
            trainer.dual_updater,
            optimizer=trainer.optimizer,
            out_meta=resume_meta,
        )
        trainer._update_count = start_iter

        # Locate the true iter-0 BC reference checkpoint so resuming never
        # re-anchors KL to an intermediate PPO checkpoint.
        candidate_refs = [
            bc_ref_from,
            resume_meta.get("bc_ref_path"),
            str(Path(resume_from).parent / "iter_000000.pt"),
            str(run_dir / "checkpoints" / "iter_000000.pt"),
        ]
        for cand in candidate_refs:
            if cand and Path(cand).is_file():
                bc_ref_path_str = str(Path(cand).resolve())
                break
    else:
        iter0_path = save_checkpoint(
            run_dir, encoder, policy, value_heads, trainer.dual_updater, 0, cfg,
            optimizer=trainer.optimizer,
        )
        bc_ref_path_str = str(iter0_path.resolve())

    if ppo_cfg.kl_coef > 0.0:
        if resume_from and bc_ref_path_str and Path(bc_ref_path_str).is_file():
            trainer.set_bc_reference_from_checkpoint(bc_ref_path_str)
            logger.info(
                "Anchored KL-to-BC reference from iter-0 checkpoint %s (kl_coef=%.4f)",
                bc_ref_path_str, ppo_cfg.kl_coef,
            )
        else:
            trainer.set_bc_reference()
            logger.info("Anchored KL-to-BC reference policy (kl_coef=%.4f)", ppo_cfg.kl_coef)

    # Optional auxiliary BC supervision pool (unaugmented, fast) to prevent BC drift during PPO.
    if ppo_cfg.bc_aux_coef > 0.0 and hasattr(cfg, "bc") and getattr(cfg.bc, "board_paths", None):
        try:
            from scpt.training.bc_pretrain import BCDataset
            aux_bc_cfg = _build_bc_cfg(cfg)
            aux_bc_cfg.augment_d4 = False
            aux_ds = BCDataset(board_paths=list(cfg.bc.board_paths), cfg=aux_bc_cfg)
            aux_steps = aux_ds.all_steps()
            if aux_steps:
                trainer.set_bc_aux_steps(aux_steps)
                logger.info(
                    "Enabled auxiliary BC anchor during PPO (%d steps, bc_aux_coef=%.4f, batch=%d)",
                    len(aux_steps), ppo_cfg.bc_aux_coef, ppo_cfg.bc_aux_batch_size,
                )
        except Exception as exc:
            logger.warning("Could not build auxiliary BC anchor dataset (%s); continuing without it", exc)

    if ppo_cfg.critic_warmup_iters > start_iter:
        logger.info(
            "Critic warmup enabled for first %d outer iters (policy/encoder/dual frozen)",
            ppo_cfg.critic_warmup_iters,
        )

    # Build training envs.
    envs = _build_envs(board_paths, cfg)
    if not envs:
        logger.error("No environments could be constructed — aborting PPO phase")
        return

    # Build held-out eval envs (for best-checkpoint selection).
    eval_board_paths = (
        list(cfg.eval.board_paths)
        if hasattr(cfg, "eval") and hasattr(cfg.eval, "board_paths") and cfg.eval.board_paths
        else []
    )
    eval_envs = _build_envs(eval_board_paths, cfg) if eval_board_paths else []

    # Cache deterministic expert routing baselines ONCE when eval.route_eval is enabled.
    expert_route_cache: dict[str, dict[str, Any]] | None = None
    if eval_envs and bool(getattr(getattr(cfg, "eval", None), "route_eval", False)):
        from scpt.training.eval_utils import expert_routing_baselines
        r_iters = int(getattr(cfg.eval, "route_iterations", 2))
        r_scale = int(getattr(cfg.eval, "route_grid_scale", 2))
        logger.info("Caching deterministic expert routing baselines for %d held-out board(s)…", len(eval_envs))
        expert_route_cache = expert_routing_baselines(eval_envs, num_iterations=r_iters, grid_scale=r_scale)
        logger.info("Cached expert routing baselines for %d/%d held-out boards", len(expert_route_cache), len(eval_envs))

    n_iters = cfg.ppo.n_outer_iters
    n_steps = cfg.ppo.n_steps_per_iter
    ckpt_interval = getattr(cfg.ppo, "checkpoint_interval", 100)
    eval_interval = getattr(cfg.ppo, "eval_interval", ckpt_interval)
    log_interval = getattr(cfg.ppo, "log_interval", 10)

    # Evaluate held-out baseline at start_iter.
    best_state: dict[str, Any] = {"score": float("inf"), "iter": start_iter}
    if eval_envs:
        _run_heldout_eval(
            policy=policy,
            encoder=encoder,
            value_heads=value_heads,
            dual_updater=trainer.dual_updater,
            eval_envs=eval_envs,
            cfg=cfg,
            run_dir=run_dir,
            outer_iter=start_iter,
            best_state=best_state,
            log_path=log_path,
            use_wandb=use_wandb,
            optimizer=trainer.optimizer,
            bc_ref_path=bc_ref_path_str,
            expert_route_cache=expert_route_cache,
        )

    max_minutes = getattr(cfg.ppo, "max_runtime_minutes", None)
    deadline = time.monotonic() + 60.0 * float(max_minutes) if max_minutes else None
    stop_requested = {"flag": False}

    def _request_stop(signum, _frame):
        logger.warning("Received signal %s — will checkpoint and stop after this iteration", signum)
        stop_requested["flag"] = True

    try:
        signal.signal(signal.SIGTERM, _request_stop)
    except (ValueError, OSError):
        pass

    # Held-out BC drift-check dataset (uses bc.val_board_paths if present, else bc.board_paths).
    bc_drift_ds = None
    bc_drift_cfg = None
    bc_drift_paths = (
        list(cfg.bc.val_board_paths)
        if hasattr(cfg, "bc") and hasattr(cfg.bc, "val_board_paths") and cfg.bc.val_board_paths
        else (list(cfg.bc.board_paths) if hasattr(cfg, "bc") and hasattr(cfg.bc, "board_paths") else [])
    )

    board_sampling = str(getattr(cfg.ppo, "board_sampling", "round_robin"))
    board_sampling_power = float(getattr(cfg.ppo, "board_sampling_power", 0.75))
    scheduler = _SmoothWeightedBoardScheduler(envs, mode=board_sampling, power=board_sampling_power)
    logger.info(
        "PPO-EAL: %d outer iters × %d steps/iter (finish_episode=%s, sampling=%s, power=%.2f, target_kl=%s)",
        n_iters, n_steps, ppo_cfg.finish_episode, board_sampling, board_sampling_power, ppo_cfg.target_kl,
    )

    last_iter = start_iter
    for outer_iter in range(start_iter, n_iters):
        if stop_requested["flag"] or (deadline is not None and time.monotonic() > deadline):
            logger.warning("Stopping early at iter %d (time budget / signal)", outer_iter)
            break
        t0 = time.perf_counter()

        env = scheduler.next_env(outer_iter)
        board_stem = Path(getattr(env, "board_path", f"env{outer_iter % len(envs)}")).stem
        try:
            diag = trainer.update(env, n_steps=n_steps)
        except KeyboardInterrupt:
            logger.warning("Interrupted at iter %d — saving checkpoint", outer_iter)
            break
        last_iter = outer_iter + 1

        elapsed = time.perf_counter() - t0
        reward_mean = diag.get("reward_mean", float("nan"))
        phi_c = diag.get("phi_c", {})
        lambdas = diag.get("lambdas", {})
        ep_summary = _summarize_completed_episodes(diag.get("completed_episodes", []))

        if (outer_iter + 1) % log_interval == 0 or outer_iter == 0:
            phi_str = "  ".join(f"{k}={v:.3f}" for k, v in phi_c.items())
            lam_str = "  ".join(f"λ_{k}={v:.4f}" for k, v in lambdas.items())
            warmup_tag = " [WARMUP]" if diag.get("critic_warmup") else ""
            ep_str = ""
            if ep_summary["episodes_completed"] > 0:
                hr = ep_summary["episode_hpwl_ratio_mean"]
                ov = ep_summary["episode_overlap_mm2_mean"]
                hr_s = f"{hr:.2f}x" if hr is not None else "n/a"
                ov_s = f"{ov:.2f}mm²" if ov is not None else "n/a"
                ep_str = (
                    f"  ep_ret={ep_summary['episode_return_mean']:.2f}"
                    f"  hpwl={hr_s}  ov={ov_s}"
                )
            logger.info(
                "[%05d/%d]%s (%s)%s  vL=%.2f  ent=%.2f  kl=%.3f  %s  %s  (%.2fs)",
                outer_iter + 1, n_iters, warmup_tag, board_stem, ep_str,
                diag.get("value_loss", float("nan")),
                diag.get("entropy", float("nan")),
                diag.get("kl_to_bc", 0.0),
                phi_str, lam_str, elapsed,
            )

        if log_path is not None:
            record = {
                "iter": outer_iter + 1,
                "board": board_stem,
                "ppo/reward_mean": reward_mean,
                "ppo/policy_loss": diag.get("policy_loss", float("nan")),
                "ppo/value_loss": diag.get("value_loss", float("nan")),
                "ppo/entropy": diag.get("entropy", float("nan")),
                "ppo/kl_to_bc": diag.get("kl_to_bc", 0.0),
                "ppo/bc_aux_loss": diag.get("bc_aux_loss", 0.0),
                "ppo/approx_kl": diag.get("approx_kl", 0.0),
                "ppo/clip_frac": diag.get("clip_frac", 0.0),
                "ppo/epochs_run": diag.get("epochs_run", cfg.ppo.epochs),
                "ppo/early_stopped_kl": bool(diag.get("early_stopped_kl", False)),
                "ppo/rollout_steps": diag.get("rollout_steps", n_steps),
                "ppo/critic_warmup": bool(diag.get("critic_warmup", False)),
                "ppo/episode_return_mean": ep_summary["episode_return_mean"],
                "ppo/episode_hpwl_mm_mean": ep_summary["episode_hpwl_mm_mean"],
                "ppo/episode_hpwl_ratio_mean": ep_summary["episode_hpwl_ratio_mean"],
                "ppo/episode_overlap_mm2_mean": ep_summary["episode_overlap_mm2_mean"],
                "ppo/episode_pad_overlap_mm2_mean": ep_summary["episode_pad_overlap_mm2_mean"],
                "ppo/episode_placed_fraction_mean": ep_summary["episode_placed_fraction_mean"],
                "ppo/episode_infeasible_rate": ep_summary["episode_infeasible_rate"],
                "ppo/episodes_completed": ep_summary["episodes_completed"],
            }
            for k, v in phi_c.items():
                record[f"ppo/phi_c/{k}"] = v
            for k, v in lambdas.items():
                record[f"ppo/lambda/{k}"] = v
            for k, v in diag.get("j_c", {}).items():
                record[f"ppo/j_c/{k}"] = v
            for k, v in diag.get("c_adv_mean", {}).items():
                record[f"ppo/c_adv_mean/{k}"] = v
            _append_jsonl(log_path, record)

        if use_wandb:
            _wandb_log_iter(outer_iter, board_stem, diag, ep_summary)

        # Periodic held-out greedy eval & best-checkpoint selection.
        if eval_envs and eval_interval > 0 and (outer_iter + 1) % eval_interval == 0:
            _run_heldout_eval(
                policy=policy,
                encoder=encoder,
                value_heads=value_heads,
                dual_updater=trainer.dual_updater,
                eval_envs=eval_envs,
                cfg=cfg,
                run_dir=run_dir,
                outer_iter=outer_iter + 1,
                best_state=best_state,
                log_path=log_path,
                use_wandb=use_wandb,
                optimizer=trainer.optimizer,
                bc_ref_path=bc_ref_path_str,
                expert_route_cache=expert_route_cache,
            )

        if (outer_iter + 1) % ckpt_interval == 0:
            save_checkpoint(
                run_dir, encoder, policy, value_heads, trainer.dual_updater, outer_iter + 1, cfg,
                optimizer=trainer.optimizer,
                bc_ref_path=bc_ref_path_str,
            )

            # Log held-out BC eval loss at each checkpoint to track BC drift.
            if bc_drift_paths and log_path is not None:
                try:
                    from scpt.training.bc_pretrain import BCDataset, eval_bc_loss as _eval_bc_loss
                    if bc_drift_ds is None:
                        bc_drift_cfg = _build_bc_cfg(cfg)
                        bc_drift_cfg.augment_d4 = False
                        bc_drift_cfg.spatial_label_sigma_cells = 0.0
                        bc_drift_cfg.precision = getattr(bc_drift_cfg, "eval_precision", "fp32")
                        bc_drift_ds = BCDataset(board_paths=bc_drift_paths, cfg=bc_drift_cfg)
                    if len(bc_drift_ds) > 0:
                        _bc_loss = _eval_bc_loss(policy, bc_drift_ds, bc_drift_cfg, encoder=encoder)
                        _append_jsonl(log_path, {
                            "iter": outer_iter + 1,
                            "bc/eval_loss": _bc_loss,
                            "phase": "ppo",
                        })
                        logger.info("[%05d] BC eval loss (drift check): %.4f", outer_iter + 1, _bc_loss)
                        if use_wandb:
                            try:
                                import wandb
                                wandb.log({"bc/eval_loss": _bc_loss}, step=outer_iter + 1)
                            except Exception:
                                pass
                except Exception as _bc_e:
                    logger.warning("BC eval loss check failed: %s", _bc_e)

    # Final held-out eval if last_iter didn't just run one.
    if eval_envs and (eval_interval <= 0 or last_iter % eval_interval != 0):
        _run_heldout_eval(
            policy=policy,
            encoder=encoder,
            value_heads=value_heads,
            dual_updater=trainer.dual_updater,
            eval_envs=eval_envs,
            cfg=cfg,
            run_dir=run_dir,
            outer_iter=last_iter,
            best_state=best_state,
            log_path=log_path,
            use_wandb=use_wandb,
            optimizer=trainer.optimizer,
            bc_ref_path=bc_ref_path_str,
            expert_route_cache=expert_route_cache,
        )

    final_path = save_checkpoint(
        run_dir, encoder, policy, value_heads, trainer.dual_updater, last_iter, cfg,
        optimizer=trainer.optimizer,
        bc_ref_path=bc_ref_path_str,
    )
    try:
        shutil.copyfile(final_path, final_path.parent / "latest.pt")
    except OSError as e:
        logger.warning("Could not write latest.pt: %s", e)
    if eval_envs and best_state["score"] < float("inf"):
        logger.info(
            "PPO-EAL complete (%d/%d iters). Best held-out checkpoint: iter %d (score=%.4f)",
            last_iter, n_iters, best_state["iter"], best_state["score"],
        )
    else:
        logger.info("PPO-EAL complete (%d/%d iters).", last_iter, n_iters)


def _build_envs(board_paths: list[str], cfg: SimpleNamespace):
    """Try to build PcbPlacementEnv instances; fall back gracefully if Rust wheel missing."""
    try:
        from scpt.env.pcb_env import PcbPlacementEnv, env_config_from_ns
        env_cfg = env_config_from_ns(cfg.env)
        envs = []
        for p in board_paths:
            try:
                envs.append(PcbPlacementEnv(p, env_cfg))
                logger.info("Env ready: %s", p)
            except Exception as e:
                logger.warning("Could not build env for %s: %s", p, e)
        return envs
    except ImportError as e:
        logger.error("pcb_parser not available: %s — cannot build envs", e)
        return []


def _wandb_log_iter(outer_iter: int, board_stem: str, diag: dict, ep_summary: dict[str, Any]) -> None:
    try:
        import wandb
        log: dict[str, Any] = {
            "ppo/reward_mean": diag.get("reward_mean", float("nan")),
            "ppo/policy_loss": diag.get("policy_loss", float("nan")),
            "ppo/value_loss": diag.get("value_loss", float("nan")),
            "ppo/entropy": diag.get("entropy", float("nan")),
            "ppo/kl_to_bc": diag.get("kl_to_bc", 0.0),
            "ppo/approx_kl": diag.get("approx_kl", 0.0),
            "ppo/clip_frac": diag.get("clip_frac", 0.0),
            "ppo/episodes_completed": ep_summary["episodes_completed"],
            "iter": outer_iter + 1,
        }
        if ep_summary["episode_return_mean"] is not None:
            log["ppo/episode_return_mean"] = ep_summary["episode_return_mean"]
            log[f"ppo/episode_return/{board_stem}"] = ep_summary["episode_return_mean"]
        if ep_summary["episode_hpwl_ratio_mean"] is not None:
            log["ppo/episode_hpwl_ratio_mean"] = ep_summary["episode_hpwl_ratio_mean"]
            log[f"ppo/episode_hpwl_ratio/{board_stem}"] = ep_summary["episode_hpwl_ratio_mean"]
        if ep_summary["episode_overlap_mm2_mean"] is not None:
            log["ppo/episode_overlap_mm2_mean"] = ep_summary["episode_overlap_mm2_mean"]
            log[f"ppo/episode_overlap_mm2/{board_stem}"] = ep_summary["episode_overlap_mm2_mean"]
        for k, v in diag.get("phi_c", {}).items():
            log[f"ppo/phi_c/{k}"] = v
        for k, v in diag.get("lambdas", {}).items():
            log[f"ppo/lambda/{k}"] = v
        for k, v in diag.get("j_c", {}).items():
            log[f"ppo/j_c/{k}"] = v
        for k, v in diag.get("c_adv_mean", {}).items():
            log[f"ppo/c_adv_mean/{k}"] = v
        wandb.log(log, step=outer_iter + 1)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SCPT-RL training loop")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--run-dir", default="runs/scpt-rl", help="Directory for logs + checkpoints")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--bc-ref", default=None, help="Optional iter-0 BC checkpoint for KL anchoring on --resume")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (overrides config)")
    parser.add_argument(
        "--precision", default=None, choices=["auto", "bf16", "fp16", "fp32"],
        help="Compute precision on CUDA (overrides config)",
    )
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument("--bc-only", action="store_true", help="Run BC phase only")
    parser.add_argument("--ppo-only", action="store_true", help="Run PPO phase only (skip BC)")
    parser.add_argument(
        "--max-runtime-minutes", type=float, default=None,
        help="Optional wall-clock budget for PPO phase; saves checkpoint cleanly when reached",
    )
    parser.add_argument(
        "--device", default=None,
        help="Explicit PyTorch device (e.g. cuda:0, cuda:1, cpu) for multi-GPU Kaggle T4x2 runs",
    )
    parser.add_argument(
        "--n-iters", type=int, default=None,
        help="Optional override for ppo.n_outer_iters",
    )
    args = parser.parse_args(argv)

    cfg = _load_cfg(args.config)
    if args.max_runtime_minutes is not None:
        cfg.ppo.max_runtime_minutes = args.max_runtime_minutes
    if args.n_iters is not None:
        cfg.ppo.n_outer_iters = int(args.n_iters)
    seed = args.seed if args.seed is not None else int(getattr(cfg, "seed", 42))
    precision = args.precision if args.precision is not None else str(getattr(cfg, "precision", "auto"))
    allow_tf32 = bool(getattr(cfg, "allow_tf32", True))
    cfg.seed = seed
    cfg.precision = precision
    cfg.allow_tf32 = allow_tf32

    validate_cfg(cfg, [
        "model.d", "model.pair_dim", "model.n_heads", "model.n_layers",
        "ppo.clip_eps", "ppo.gamma", "ppo.gae_lambda", "ppo.sigma",
        "ppo.constraint_names", "ppo.constraint_budgets", "ppo.lr",
        "ppo.epochs", "ppo.minibatch_size", "ppo.dual_alpha", "ppo.dual_ema_decay",
        "ppo.n_outer_iters", "ppo.n_steps_per_iter",
        "env.grid_resolution_mm", "env.min_spacing_mm",
    ])
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    if log_path.exists() and not args.resume:
        log_path.unlink()

    seed_everything(seed)
    configure_torch_backends(allow_tf32=allow_tf32)
    device = torch.device(args.device) if args.device else _select_device()
    amp_dtype = resolve_amp_dtype(device, precision)
    logger.info(
        "Using device: %s | seed=%d | precision=%s (amp=%s) | tf32=%s",
        device, seed, precision, amp_dtype or "fp32", allow_tf32,
    )

    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=getattr(cfg, "wandb_project", "scpt-rl"),
                name=getattr(cfg, "wandb_run_name", None),
                config=_ns_to_dict(cfg),
            )
            logger.info("W&B run: %s", wandb.run.url if wandb.run else "(offline)")
        except Exception as e:
            logger.warning("W&B init failed (%s) — proceeding without it", e)
            use_wandb = False

    encoder, policy, value_heads = build_models(cfg)
    encoder.to(device)
    policy.to(device)
    value_heads.to(device)

    if not args.ppo_only:
        logger.info("=== Phase 1: BC warm-start ===")
        run_bc_phase(policy, cfg, use_wandb, log_path=log_path, encoder=encoder)
        if args.bc_only:
            save_checkpoint(run_dir, encoder, policy, value_heads, None, 0, cfg)

    if not args.bc_only:
        logger.info("=== Phase 2: PPO-EAL fine-tuning ===")
        run_ppo_phase(
            encoder, policy, value_heads, cfg, run_dir, use_wandb,
            log_path=log_path, resume_from=args.resume, bc_ref_from=args.bc_ref,
        )

    if use_wandb:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
