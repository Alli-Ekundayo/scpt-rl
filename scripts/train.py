"""SCPT-RL training entrypoint.

Two-phase training loop:
  Phase 1 — BC warm-start: imitate expert placements from KiCad board files.
  Phase 2 — PPO-EAL fine-tuning: policy-gradient with augmented-Lagrangian
             constraint enforcement (clearance, HPWL, partition-cut budget).

Usage::

    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --no-wandb

Checkpoints are written to <run_dir>/checkpoints/ every `checkpoint_interval`
outer iterations and at the end of training.

W&B is optional — if ``wandb`` is unavailable or ``--no-wandb`` is passed,
metrics are only printed to stdout.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from scpt.utils import (
    load_cfg as _load_cfg,
    ns_to_dict as _ns_to_dict,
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
    """Instantiate policy and value heads from config."""
    from scpt.model.gnn_encoder import HeteroPCBEncoder
    from scpt.model.scpt_transformer import SCPTPolicy
    from scpt.model.value_heads import ValueHeads

    encoder = HeteroPCBEncoder(
        node_dims={"component": 6, "pad": 4, "net": 6},
        hidden=cfg.model.d,
    )
    policy = SCPTPolicy(
        d=cfg.model.d,
        pair_dim=cfg.model.pair_dim,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        max_query_tokens=getattr(cfg.model, "max_query_tokens", 4096),
    )
    value_heads = ValueHeads(
        d=cfg.model.d,
        constraint_names=list(cfg.ppo.constraint_names),
    )
    logger.info(
        "Encoder: %d params | Policy: %d params | ValueHeads: %d params",
        sum(p.numel() for p in encoder.parameters()),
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
) -> Path:
    """Save a checkpoint. Returns the path written."""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"iter_{outer_iter:06d}.pt"
    torch.save(
        {
            "outer_iter": outer_iter,
            "encoder_state": encoder.state_dict(),
            "policy_state": policy.state_dict(),
            "value_heads_state": value_heads.state_dict(),
            "lambdas": dual_updater.lambdas,
            "ema": dual_updater._ema,
            "cfg": _ns_to_dict(cfg),
        },
        path,
    )
    logger.info("Checkpoint → %s", path)
    return path


def load_checkpoint(
    path: str | Path,
    encoder: torch.nn.Module,
    policy: torch.nn.Module,
    value_heads: torch.nn.Module,
    dual_updater,
) -> int:
    """Load weights from a checkpoint. Returns the outer_iter it was saved at."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

    if "encoder_state" in ckpt and encoder is not None:
        encoder.load_state_dict(ckpt["encoder_state"])

    policy.load_state_dict(ckpt["policy_state"])
    value_heads.load_state_dict(ckpt["value_heads_state"])
    for k, v in ckpt.get("lambdas", {}).items():
        dual_updater._lambdas[k] = v
    for k, v in ckpt.get("ema", {}).items():
        dual_updater._ema[k] = v
    outer_iter = ckpt.get("outer_iter", 0)
    logger.info("Loaded checkpoint from %s (outer_iter=%d)", path, outer_iter)
    return outer_iter


# ---------------------------------------------------------------------------
# Phase 1: BC warm-start
# ---------------------------------------------------------------------------

def run_bc_phase(
    policy: torch.nn.Module,
    cfg: SimpleNamespace,
    use_wandb: bool,
    log_path: Path | None = None,
    encoder: torch.nn.Module | None = None,
) -> None:
    """Behavioural-cloning warm-start phase."""
    from scpt.training.bc_pretrain import BCDataset, bc_pretrain, eval_bc_loss, uniform_bc_loss

    board_paths = list(cfg.bc.board_paths) if hasattr(cfg.bc, "board_paths") else []
    if not board_paths:
        logger.warning("bc.board_paths is empty — skipping BC phase")
        return

    bc_cfg = SimpleNamespace(
        grid_resolution_mm=cfg.env.grid_resolution_mm,
        min_spacing_mm=cfg.env.min_spacing_mm,
        d=cfg.model.d,
        pair_dim=cfg.model.pair_dim,
        epochs=cfg.bc.epochs,
        lr=cfg.bc.lr,
    )

    logger.info("Building BC dataset from %d board(s)…", len(board_paths))
    dataset = BCDataset(board_paths=board_paths, cfg=bc_cfg)
    logger.info("BC dataset: %d episodes, %d steps", len(dataset), len(dataset.all_steps()))

    baseline = uniform_bc_loss(dataset)
    history = bc_pretrain(policy, dataset, bc_cfg, encoder=encoder) or []

    val_loss = eval_bc_loss(policy, dataset, bc_cfg, encoder=encoder)
    logger.info("BC complete. eval_loss=%.4f (uniform-random baseline %.4f)", val_loss, baseline)
    if val_loss > baseline - 0.1:
        logger.warning(
            "BC eval loss %.4f is within 0.1 nats of a uniform-random policy (%.4f) — "
            "the policy has not learned the expert placements.", val_loss, baseline,
        )
    if log_path is not None:
        for epoch, tl in enumerate(history):
            _append_jsonl(log_path, {"bc_epoch": epoch + 1, "bc/train_loss": tl, "phase": "bc_train"})
        _append_jsonl(log_path, {
            "iter": 0, "bc/eval_loss": val_loss, "bc/uniform_baseline": baseline, "phase": "bc",
        })
    if use_wandb:
        try:
            import wandb
            wandb.log({"bc/eval_loss": val_loss, "phase": "bc_done"})
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Phase 2: PPO-EAL loop
# ---------------------------------------------------------------------------

def _build_bc_cfg(cfg: SimpleNamespace) -> SimpleNamespace:
    """Construct the bc_cfg namespace needed by BCDataset / eval_bc_loss."""
    return SimpleNamespace(
        grid_resolution_mm=cfg.env.grid_resolution_mm,
        min_spacing_mm=cfg.env.min_spacing_mm,
        d=cfg.model.d,
        pair_dim=cfg.model.pair_dim,
        epochs=getattr(cfg.bc, "epochs", 1),
        lr=getattr(cfg.bc, "lr", 1e-3),
    )


def run_ppo_phase(
    encoder,
    policy: torch.nn.Module,
    value_heads: torch.nn.Module,
    cfg: SimpleNamespace,
    run_dir: Path,
    use_wandb: bool,
    log_path: Path | None = None,
    resume_from: str | None = None,
) -> None:
    """PPO-EAL fine-tuning phase."""
    from scpt.agent.ppo_eal import PPOEALTrainer

    board_paths = list(cfg.env.board_paths) if hasattr(cfg.env, "board_paths") else []
    if not board_paths:
        logger.warning("env.board_paths is empty — skipping PPO-EAL phase")
        return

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
        # Separate LR for constraint critics (default: lr/5 if not in config).
        constraint_critic_lr=getattr(cfg.ppo, "constraint_critic_lr", cfg.ppo.lr / 5.0),
        critic_warmup_iters=getattr(cfg.ppo, "critic_warmup_iters", 0),
        kl_coef=getattr(cfg.ppo, "kl_coef", 0.0),
        epochs=cfg.ppo.epochs,
        minibatch_size=cfg.ppo.minibatch_size,
        dual_alpha=cfg.ppo.dual_alpha,
        dual_ema_decay=cfg.ppo.dual_ema_decay,
    )


    trainer = PPOEALTrainer(policy, value_heads, ppo_cfg, encoder=encoder)
    start_iter = 0

    if resume_from:
        start_iter = load_checkpoint(resume_from, encoder, policy, value_heads, trainer.dual_updater)
        trainer._update_count = start_iter

    if ppo_cfg.kl_coef > 0.0:
        trainer.set_bc_reference()
        logger.info("Anchored KL-to-BC reference policy (kl_coef=%.4f)", ppo_cfg.kl_coef)
    if ppo_cfg.critic_warmup_iters > start_iter:
        logger.info(
            "Critic warmup enabled for first %d outer iters (policy/encoder/dual frozen)",
            ppo_cfg.critic_warmup_iters,
        )

    # Build envs (one per board for now; multi-env can be added later).
    envs = _build_envs(board_paths, cfg)
    if not envs:
        logger.error("No environments could be constructed — aborting PPO phase")
        return

    n_iters = cfg.ppo.n_outer_iters
    n_steps = cfg.ppo.n_steps_per_iter
    ckpt_interval = getattr(cfg.ppo, "checkpoint_interval", 100)
    log_interval = getattr(cfg.ppo, "log_interval", 10)

    # Wall-clock budget (e.g. Kaggle's 12h session limit).  When it runs out —
    # or on SIGTERM / Ctrl-C — we save a checkpoint at the current iteration
    # instead of losing everything since the last periodic checkpoint.
    max_minutes = getattr(cfg.ppo, "max_runtime_minutes", None)
    deadline = time.monotonic() + 60.0 * float(max_minutes) if max_minutes else None
    stop_requested = {"flag": False}

    def _request_stop(signum, _frame):
        logger.warning("Received signal %s — will checkpoint and stop after this iteration", signum)
        stop_requested["flag"] = True

    try:
        signal.signal(signal.SIGTERM, _request_stop)
    except (ValueError, OSError):  # not in main thread (e.g. notebook)
        pass

    # BC drift-check dataset is built once and reused at every checkpoint.
    bc_drift_ds = None
    bc_drift_cfg = None

    logger.info("PPO-EAL: %d outer iters × %d steps/iter", n_iters, n_steps)

    last_iter = start_iter
    for outer_iter in range(start_iter, n_iters):
        if stop_requested["flag"] or (deadline is not None and time.monotonic() > deadline):
            logger.warning("Stopping early at iter %d (time budget / signal)", outer_iter)
            break
        t0 = time.perf_counter()

        # Round-robin over envs each outer iter.
        env = envs[outer_iter % len(envs)]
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

        if (outer_iter + 1) % log_interval == 0 or outer_iter == 0:
            phi_str = "  ".join(f"{k}={v:.3f}" for k, v in phi_c.items())
            lam_str = "  ".join(f"λ_{k}={v:.4f}" for k, v in lambdas.items())
            warmup_tag = " [WARMUP]" if diag.get("critic_warmup") else ""
            logger.info(
                "[%05d/%d]%s reward=%.4f  vL=%.2f  ent=%.2f  kl=%.3f  %s  %s  (%.2fs)",
                outer_iter + 1, n_iters, warmup_tag, reward_mean,
                diag.get("value_loss", float("nan")),
                diag.get("entropy", float("nan")),
                diag.get("kl_to_bc", 0.0),
                phi_str, lam_str, elapsed,
            )

        if log_path is not None:
            ep_returns = diag.get("episode_returns", [])
            record = {
                "iter": outer_iter + 1,
                # Which board this iteration trained on — rewards are NOT
                # comparable across boards, so plots should group by this.
                "board": Path(getattr(env, "board_path", f"env{outer_iter % len(envs)}")).stem,
                "ppo/reward_mean": reward_mean,
                "ppo/policy_loss": diag.get("policy_loss", float("nan")),
                "ppo/value_loss": diag.get("value_loss", float("nan")),
                "ppo/entropy": diag.get("entropy", float("nan")),
                "ppo/kl_to_bc": diag.get("kl_to_bc", 0.0),
                "ppo/approx_kl": diag.get("approx_kl", 0.0),
                "ppo/clip_frac": diag.get("clip_frac", 0.0),
                "ppo/critic_warmup": bool(diag.get("critic_warmup", False)),
                "ppo/episode_return_mean": (sum(ep_returns) / len(ep_returns)) if ep_returns else None,
                "ppo/episodes_completed": len(ep_returns),
            }
            for k, v in phi_c.items():
                record[f"ppo/phi_c/{k}"] = v
            for k, v in lambdas.items():
                record[f"ppo/lambda/{k}"] = v
            # Raw cost mean and GAE advantage mean — key for distinguishing
            # "j_c is itself large" vs "critic is producing noisy advantages".
            for k, v in diag.get("j_c", {}).items():
                record[f"ppo/j_c/{k}"] = v
            for k, v in diag.get("c_adv_mean", {}).items():
                record[f"ppo/c_adv_mean/{k}"] = v
            _append_jsonl(log_path, record)

        if use_wandb:
            _wandb_log_iter(outer_iter, diag)

        if (outer_iter + 1) % ckpt_interval == 0:
            save_checkpoint(run_dir, encoder, policy, value_heads, trainer.dual_updater, outer_iter + 1, cfg)

            # Log BC eval loss at each checkpoint so visualize.py can plot
            # BC drift over PPO training (not just the single pretraining point).
            bc_board_paths = list(cfg.bc.board_paths) if hasattr(cfg, "bc") and hasattr(cfg.bc, "board_paths") else []
            if bc_board_paths and log_path is not None:
                try:
                    from scpt.training.bc_pretrain import BCDataset, eval_bc_loss as _eval_bc_loss
                    if bc_drift_ds is None:
                        bc_drift_cfg = _build_bc_cfg(cfg)
                        bc_drift_ds = BCDataset(board_paths=bc_board_paths, cfg=bc_drift_cfg)
                    _bc_cfg = bc_drift_cfg
                    _bc_ds = bc_drift_ds
                    if len(_bc_ds) > 0:
                        _bc_loss = _eval_bc_loss(policy, _bc_ds, _bc_cfg, encoder=encoder)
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

    # Final checkpoint at the iteration actually reached (may be < n_iters
    # if the time budget ran out or the run was interrupted).
    final_path = save_checkpoint(run_dir, encoder, policy, value_heads, trainer.dual_updater, last_iter, cfg)
    try:
        import shutil
        shutil.copyfile(final_path, final_path.parent / "latest.pt")
    except OSError as e:
        logger.warning("Could not write latest.pt: %s", e)
    logger.info("PPO-EAL complete (%d/%d iters).", last_iter, n_iters)


def _build_envs(board_paths: list[str], cfg: SimpleNamespace):
    """Try to build PcbPlacementEnv instances; fall back gracefully if Rust wheel missing."""
    try:
        from scpt.env.pcb_env import PcbPlacementEnv, EnvConfig
        env_cfg = EnvConfig(
            grid_resolution_mm=cfg.env.grid_resolution_mm,
            min_spacing_mm=cfg.env.min_spacing_mm,
            expert_cut_cost=getattr(cfg.env, "expert_cut_cost", 1.0),
            infeasible_penalty=getattr(cfg.env, "infeasible_penalty", 15.0),
            spread_shaping_weight=getattr(cfg.env, "spread_shaping_weight", 0.1),
        )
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


def _wandb_log_iter(outer_iter: int, diag: dict) -> None:
    try:
        import wandb
        log = {
            "ppo/reward_mean": diag.get("reward_mean", float("nan")),
            "ppo/policy_loss": diag.get("policy_loss", float("nan")),
            "ppo/value_loss": diag.get("value_loss", float("nan")),
            "ppo/entropy": diag.get("entropy", float("nan")),
            "ppo/kl_to_bc": diag.get("kl_to_bc", 0.0),
            "ppo/approx_kl": diag.get("approx_kl", 0.0),
            "ppo/clip_frac": diag.get("clip_frac", 0.0),
            "iter": outer_iter + 1,
        }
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
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument("--bc-only", action="store_true", help="Run BC phase only")
    parser.add_argument("--ppo-only", action="store_true", help="Run PPO phase only (skip BC)")
    parser.add_argument(
        "--max-runtime-minutes", type=float, default=None,
        help="Optional wall-clock budget for PPO phase; saves checkpoint cleanly when reached",
    )
    args = parser.parse_args(argv)

    cfg = _load_cfg(args.config)
    if args.max_runtime_minutes is not None:
        cfg.ppo.max_runtime_minutes = args.max_runtime_minutes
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

    device = _select_device()
    logger.info("Using device: %s", device)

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

    if not args.bc_only:
        logger.info("=== Phase 2: PPO-EAL fine-tuning ===")
        run_ppo_phase(encoder, policy, value_heads, cfg, run_dir, use_wandb, log_path=log_path, resume_from=args.resume)

    if use_wandb:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
