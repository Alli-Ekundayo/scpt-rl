"""SCPT-RL training visualizations.

Plots produced:
  1. reward_curve     — Episode reward vs outer iteration
  2. lambda_curve     — Lagrangian multipliers (λ) over training
  3. phi_c_curve      — Constraint violations (φ_c) over training
  4. j_c_breakdown    — j_c (raw cost) vs c_adv_mean (critic estimate) per constraint
  5. policy_loss      — Total PPO-EAL loss over training
  6. bc_loss_curve    — BC pretraining loss per epoch (if BC log provided)
  7. placement_heatmap— Heatmap of where the policy places components on a
                         fixed grid (requires running a rollout)

Usage::

    # From a W&B run history (JSON export):
    python scripts/visualize.py --log-json runs/scpt-rl/log.jsonl --out-dir plots/

    # Minimal: pass rewards + lambdas as positional data:
    python scripts/visualize.py --log-json runs/scpt-rl/log.jsonl

    # Placement heatmap (needs checkpoint + board):
    python scripts/visualize.py --heatmap \\
        --checkpoint runs/scpt-rl/checkpoints/iter_001000.pt \\
        --config configs/default.yaml \\
        --board path/to/board.kicad_pcb

The log file should be a JSONL file with one JSON object per iteration,
containing at minimum: ``iter``, ``ppo/reward_mean``.  Constraint keys
like ``ppo/phi_c/c_hpwl`` and ``ppo/lambda/c_hpwl`` are optional.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger("scpt.visualize")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ---------------------------------------------------------------------------
# Shared plot style
# ---------------------------------------------------------------------------

_STYLE = {
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "text.color": "#c9d1d9",
    "grid.color": "#21262d",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.8,
    "legend.framealpha": 0.15,
    "legend.edgecolor": "#30363d",
    "font.family": "DejaVu Sans",
}

_PALETTE = [
    "#58a6ff",  # blue
    "#3fb950",  # green
    "#f78166",  # red-orange
    "#d2a8ff",  # purple
    "#ffa657",  # amber
    "#79c0ff",  # light blue
]


def _apply_style() -> None:
    plt.rcParams.update(_STYLE)


# ---------------------------------------------------------------------------
# Log loading
# ---------------------------------------------------------------------------

def load_log(path: str) -> list[dict]:
    """Load a JSONL training log. Each line must be a JSON object."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning("Skipping malformed log line: %s", e)
    return records


def _extract_series(records: list[dict], key: str) -> tuple[list[int], list[float]]:
    """Extract (iters, values) for a given key from the log records."""
    iters, values = [], []
    for rec in records:
        if key in rec and "iter" in rec:
            try:
                iters.append(int(rec["iter"]))
                values.append(float(rec[key]))
            except (ValueError, TypeError):
                pass
    return iters, values


# ---------------------------------------------------------------------------
# Individual plot functions
# ---------------------------------------------------------------------------

def plot_reward_curve(records: list[dict], out_dir: Path) -> Path | None:
    """Plot per-step reward mean vs outer iteration (grouped by board when logged)."""
    _apply_style()
    iters, rewards = _extract_series(records, "ppo/reward_mean")
    if not iters:
        logger.warning("No ppo/reward_mean data found in log — skipping reward curve")
        return None

    # Group by board if the log records which board each iteration trained on.
    by_board: dict[str, tuple[list[int], list[float]]] = {}
    for rec in records:
        if "ppo/reward_mean" in rec and "iter" in rec and rec.get("board"):
            try:
                it = int(rec["iter"])
                val = float(rec["ppo/reward_mean"])
            except (ValueError, TypeError):
                continue
            xs, ys = by_board.setdefault(str(rec["board"]), ([], []))
            xs.append(it)
            ys.append(val)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    if by_board and len(by_board) <= 10:
        for i, board_name in enumerate(sorted(by_board)):
            xs, ys = by_board[board_name]
            color = _PALETTE[i % len(_PALETTE)]
            ax.plot(xs, ys, color=color, alpha=0.35, linewidth=1.0)
            if len(ys) >= 2:
                _add_ema_line(ax, xs, ys, color=color, alpha_ema=0.15, label=board_name)
            else:
                ax.scatter(xs, ys, color=color, label=board_name)
        ax.set_title("SCPT-RL — Per-Step Reward over Training (by Board)")
        ax.legend(fontsize=8, ncol=2)
    else:
        ax.plot(iters, rewards, color=_PALETTE[0], alpha=0.30, linewidth=0.9, label=f"Per-iter ({len(by_board) or 1} boards)")
        _add_ema_line(ax, iters, rewards, color=_PALETTE[1], alpha_ema=0.05, label="Overall EMA (α=0.05)")
        ax.set_title(f"SCPT-RL — Per-Step Reward over Training ({len(by_board) or 1} boards)")
        ax.legend(fontsize=9)

    ax.set_xlabel("Outer Iteration")
    ax.set_ylabel("Per-Step Reward (mean)")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    out = out_dir / "reward_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_episode_return_curve(records: list[dict], out_dir: Path) -> Path | None:
    """Plot completed-episode return vs outer iteration (grouped by board when logged)."""
    _apply_style()
    by_board: dict[str, tuple[list[int], list[float]]] = {}
    all_xs, all_ys = [], []
    for rec in records:
        val = rec.get("ppo/episode_return_mean")
        if val is None or "iter" not in rec:
            continue
        try:
            it = int(rec["iter"])
            fv = float(val)
        except (ValueError, TypeError):
            continue
        all_xs.append(it)
        all_ys.append(fv)
        if rec.get("board"):
            xs, ys = by_board.setdefault(str(rec["board"]), ([], []))
            xs.append(it)
            ys.append(fv)

    if not all_xs:
        return None

    fig, ax = plt.subplots(figsize=(10, 4.5))
    if by_board and len(by_board) <= 10:
        for i, board_name in enumerate(sorted(by_board)):
            xs, ys = by_board[board_name]
            color = _PALETTE[i % len(_PALETTE)]
            ax.plot(xs, ys, color=color, alpha=0.35, linewidth=1.0)
            if len(ys) >= 2:
                _add_ema_line(ax, xs, ys, color=color, alpha_ema=0.15, label=board_name)
            else:
                ax.scatter(xs, ys, color=color, label=board_name)
        ax.legend(fontsize=8, ncol=2)
    else:
        ax.plot(all_xs, all_ys, color=_PALETTE[0], alpha=0.30, linewidth=0.9, label=f"Episode return ({len(by_board) or 1} boards)")
        _add_ema_line(ax, all_xs, all_ys, color=_PALETTE[1], alpha_ema=0.05, label="Overall EMA (α=0.05)")
        ax.legend(fontsize=9)

    ax.set_xlabel("Outer Iteration")
    ax.set_ylabel("Completed Episode Return")
    ax.set_title("SCPT-RL — Completed Episode Return over Training")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    out = out_dir / "episode_return_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_episode_quality_curves(records: list[dict], out_dir: Path) -> Path | None:
    """Plot completed-episode HPWL/expert ratio (feasible episodes only) and overlap per board."""
    _apply_style()
    ratio_by_board: dict[str, tuple[list[int], list[float]]] = {}
    infeas_by_board: dict[str, list[int]] = {}
    ov_by_board: dict[str, tuple[list[int], list[float]]] = {}
    for rec in records:
        if "iter" not in rec:
            continue
        it = int(rec["iter"])
        board = str(rec.get("board") or "all")
        infeas_rate = rec.get("ppo/episode_infeasible_rate")
        is_all_infeas = infeas_rate is not None and float(infeas_rate) >= 1.0 - 1e-9
        hr = rec.get("ppo/episode_hpwl_ratio_mean")
        if is_all_infeas:
            infeas_by_board.setdefault(board, []).append(it)
        elif hr is not None:
            xs, ys = ratio_by_board.setdefault(board, ([], []))
            xs.append(it)
            ys.append(float(hr))
        ov = rec.get("ppo/episode_overlap_mm2_mean")
        if ov is not None:
            xs, ys = ov_by_board.setdefault(board, ([], []))
            xs.append(it)
            ys.append(float(ov))

    if not ratio_by_board and not ov_by_board and not infeas_by_board:
        return None

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 4.5))
    all_boards = sorted(set(ratio_by_board) | set(infeas_by_board))
    many_boards = len(all_boards) > 10
    if many_boards:
        all_r_pts = sorted(
            (x, y) for xs, ys in ratio_by_board.values() for x, y in zip(xs, ys)
        )
        all_inf_xs = sorted(x for xs in infeas_by_board.values() for x in xs)
        for i, board in enumerate(all_boards):
            color = _PALETTE[i % len(_PALETTE)]
            if board in ratio_by_board:
                xs, ys = ratio_by_board[board]
                ax_l.plot(xs, ys, color=color, alpha=0.14, linewidth=0.8)
        if all_r_pts:
            r_xs = [p[0] for p in all_r_pts]
            r_ys = [p[1] for p in all_r_pts]
            _add_ema_line(ax_l, r_xs, r_ys, color=_PALETTE[0], alpha_ema=0.05, label=f"Overall EMA ({len(all_boards)} boards)")
        if all_inf_xs:
            ax_l.scatter(
                all_inf_xs,
                [0.0] * len(all_inf_xs),
                color="#f78166",
                marker="x",
                s=36,
                zorder=4,
                label=f"Infeasible ({len(all_inf_xs)})",
            )
    else:
        for i, board in enumerate(all_boards):
            color = _PALETTE[i % len(_PALETTE)]
            if board in ratio_by_board:
                xs, ys = ratio_by_board[board]
                ax_l.plot(xs, ys, color=color, alpha=0.35, linewidth=1.0)
                if len(ys) >= 2:
                    _add_ema_line(ax_l, xs, ys, color=color, alpha_ema=0.15, label=board)
                else:
                    ax_l.scatter(xs, ys, color=color, label=board)
            if board in infeas_by_board:
                inf_xs = infeas_by_board[board]
                # Flag 100%-infeasible iterations explicitly rather than plotting partial HPWL.
                label = f"{board} [INFEASIBLE]" if board not in ratio_by_board else None
                ax_l.scatter(
                    inf_xs,
                    [0.0] * len(inf_xs),
                    color=color,
                    marker="x",
                    s=36,
                    zorder=4,
                    label=label,
                )
    ax_l.axhline(1.0, color="#f78166", linestyle="--", linewidth=1.0, label="Expert (=1.0)")
    ax_l.set_xlabel("Outer Iteration")
    ax_l.set_ylabel("Final HPWL / Expert HPWL (complete layouts)")
    ax_l.set_title(
        f"Completed-Episode Wirelength ({len(all_boards)} boards)"
        if many_boards
        else "Completed-Episode Wirelength (Feasible Only, by Board)"
    )
    ax_l.legend(fontsize=8 if not many_boards else 9, ncol=2 if not many_boards else 1)
    ax_l.grid(True, alpha=0.4)

    ov_boards = sorted(ov_by_board)
    if len(ov_boards) > 10:
        all_ov_pts = sorted(
            (x, y) for xs, ys in ov_by_board.values() for x, y in zip(xs, ys)
        )
        for i, board in enumerate(ov_boards):
            xs, ys = ov_by_board[board]
            color = _PALETTE[i % len(_PALETTE)]
            ax_r.plot(xs, ys, color=color, alpha=0.14, linewidth=0.8)
        if all_ov_pts:
            _add_ema_line(
                ax_r,
                [p[0] for p in all_ov_pts],
                [p[1] for p in all_ov_pts],
                color=_PALETTE[2],
                alpha_ema=0.05,
                label=f"Overall EMA ({len(ov_boards)} boards)",
            )
    else:
        for i, board in enumerate(ov_boards):
            xs, ys = ov_by_board[board]
            color = _PALETTE[i % len(_PALETTE)]
            ax_r.plot(xs, ys, color=color, alpha=0.35, linewidth=1.0)
            if len(ys) >= 2:
                _add_ema_line(ax_r, xs, ys, color=color, alpha_ema=0.15, label=board)
            else:
                ax_r.scatter(xs, ys, color=color, label=board)
    ax_r.set_xlabel("Outer Iteration")
    ax_r.set_ylabel("True Overlap (mm²)")
    ax_r.set_title(
        f"Completed-Episode Component Overlap ({len(ov_boards)} boards)"
        if len(ov_boards) > 10
        else "Completed-Episode Component Overlap (by Board)"
    )
    ax_r.legend(fontsize=8 if len(ov_boards) <= 10 else 9, ncol=2 if len(ov_boards) <= 10 else 1)
    ax_r.grid(True, alpha=0.4)

    fig.suptitle("SCPT-RL — Completed Episode Quality Metrics", y=1.02)
    fig.tight_layout()
    out = out_dir / "episode_quality_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_heldout_eval_curves(records: list[dict], out_dir: Path) -> Path | None:
    """Plot periodic held-out greedy evaluation metrics and best-checkpoint marker."""
    _apply_style()
    eval_recs = [r for r in records if r.get("phase") == "eval" and "iter" in r]
    if not eval_recs:
        return None

    iters = [int(r["iter"]) for r in eval_recs]
    gmeans = [r.get("eval/heldout_hpwl_ratio_gmean") for r in eval_recs]
    scores = [r.get("eval/heldout_score") for r in eval_recs]
    ovs = [r.get("eval/heldout_overlap_mm2_mean") for r in eval_recs]
    best_iters = [int(r["iter"]) for r in eval_recs if r.get("eval/is_best")]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 4.5))
    valid_gm = [(x, y) for x, y in zip(iters, gmeans) if y is not None]
    if valid_gm:
        ax_l.plot([p[0] for p in valid_gm], [p[1] for p in valid_gm],
                  color=_PALETTE[0], marker="o", markersize=4, label="Held-out HPWL/exp (gmean)")
    valid_sc = [(x, y) for x, y in zip(iters, scores) if y is not None]
    if valid_sc:
        ax_l.plot([p[0] for p in valid_sc], [p[1] for p in valid_sc],
                  color=_PALETTE[4], linestyle="--", marker="s", markersize=3, label="Selection score")
        if best_iters:
            last_best = best_iters[-1]
            best_y = dict(valid_sc).get(last_best)
            if best_y is not None:
                ax_l.scatter([last_best], [best_y], color=_PALETTE[1], marker="*", s=140, zorder=5,
                             label=f"best.pt (iter {last_best})")
    ax_l.axhline(1.0, color="#f78166", linestyle=":", linewidth=1.0, label="Expert (=1.0)")
    ax_l.set_xlabel("Outer Iteration")
    ax_l.set_ylabel("Ratio / Score (lower is better)")
    ax_l.set_title("Held-Out Greedy Wirelength & Selection Score")
    ax_l.legend(fontsize=8)
    ax_l.grid(True, alpha=0.4)

    valid_ov = [(x, y) for x, y in zip(iters, ovs) if y is not None]
    if valid_ov:
        ax_r.plot([p[0] for p in valid_ov], [p[1] for p in valid_ov],
                  color=_PALETTE[2], marker="o", markersize=4, label="Mean overlap (mm²)")
    ax_r.set_xlabel("Outer Iteration")
    ax_r.set_ylabel("True Overlap (mm²)")
    ax_r.set_title("Held-Out Greedy Component Overlap")
    ax_r.legend(fontsize=8)
    ax_r.grid(True, alpha=0.4)

    fig.suptitle("SCPT-RL — Held-Out Greedy Evaluation", y=1.02)
    fig.tight_layout()
    out = out_dir / "heldout_eval_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_lambda_curve(records: list[dict], out_dir: Path) -> Path | None:
    """Plot Lagrangian multipliers (λ) per constraint over training."""
    _apply_style()
    # Discover constraint names from keys like "ppo/lambda/<name>".
    constraint_keys = sorted({
        k.replace("ppo/lambda/", "")
        for rec in records
        for k in rec
        if k.startswith("ppo/lambda/")
    })
    if not constraint_keys:
        logger.warning("No ppo/lambda/* keys found — skipping lambda curve")
        return None

    fig, ax = plt.subplots(figsize=(9, 4))
    for i, name in enumerate(constraint_keys):
        iters, vals = _extract_series(records, f"ppo/lambda/{name}")
        ax.plot(iters, vals, color=_PALETTE[i % len(_PALETTE)], label=f"λ_{name}")
    ax.set_xlabel("Outer Iteration")
    ax.set_ylabel("λ (Lagrange Multiplier)")
    ax.set_title("SCPT-RL — Lagrangian Multipliers over Training")
    ax.legend()
    ax.grid(True, alpha=0.4)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    out = out_dir / "lambda_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_phi_c_curve(records: list[dict], out_dir: Path) -> Path | None:
    """Plot constraint violations (φ_c) per constraint over training."""
    _apply_style()
    constraint_keys = sorted({
        k.replace("ppo/phi_c/", "")
        for rec in records
        for k in rec
        if k.startswith("ppo/phi_c/")
    })
    if not constraint_keys:
        logger.warning("No ppo/phi_c/* keys found — skipping phi_c curve")
        return None

    fig, ax = plt.subplots(figsize=(9, 4))
    for i, name in enumerate(constraint_keys):
        iters, vals = _extract_series(records, f"ppo/phi_c/{name}")
        ax.plot(iters, vals, color=_PALETTE[i % len(_PALETTE)], label=f"φ_c({name})")
    ax.axhline(0.0, color="#f78166", linestyle="--", linewidth=1.0, alpha=0.7, label="Feasibility boundary")
    ax.set_xlabel("Outer Iteration")
    ax.set_ylabel("φ_c (Constraint Violation)")
    ax.set_title("SCPT-RL — Constraint Violations over Training")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    out = out_dir / "phi_c_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_j_c_breakdown(records: list[dict], out_dir: Path) -> Path | None:
    """Plot j_c (raw per-step cost mean) and c_adv_mean (critic diagnostic)
    separately per constraint.

    Dual ascent uses phi_c = j_c - budget; c_adv_mean is logged separately as
    a critic-calibration diagnostic (should approach 0 as the cost critic
    converges).
    """
    _apply_style()
    constraint_keys = sorted({
        k.replace("ppo/j_c/", "")
        for rec in records
        for k in rec
        if k.startswith("ppo/j_c/")
    })
    if not constraint_keys:
        logger.warning("No ppo/j_c/* keys found — skipping j_c breakdown plot"
                       " (requires train.py from commit a1b608f+)")
        return None

    n = len(constraint_keys)
    fig, axes = plt.subplots(n, 2, figsize=(13, 3.5 * n), squeeze=False)

    for row, name in enumerate(constraint_keys):
        # Left: j_c
        ax_l = axes[row][0]
        iters_j, vals_j = _extract_series(records, f"ppo/j_c/{name}")
        ax_l.plot(iters_j, vals_j, color=_PALETTE[0], label=f"j_c({name})")
        ax_l.axhline(0.0, color="#f78166", linestyle="--", linewidth=1.0, alpha=0.7)
        ax_l.set_xlabel("Outer Iteration")
        ax_l.set_ylabel("Raw cost mean (per step)")
        ax_l.set_title(f"{name} — j_c (raw constraint cost)")
        ax_l.legend()
        ax_l.grid(True, alpha=0.4)

        # Right: c_adv_mean
        ax_r = axes[row][1]
        iters_a, vals_a = _extract_series(records, f"ppo/c_adv_mean/{name}")
        ax_r.plot(iters_a, vals_a, color=_PALETTE[2], label=f"c_adv_mean({name})")
        ax_r.axhline(0.0, color="#f78166", linestyle="--", linewidth=1.0, alpha=0.7)
        ax_r.set_xlabel("Outer Iteration")
        ax_r.set_ylabel("GAE advantage mean")
        ax_r.set_title(f"{name} — c_adv_mean (critic estimate; should→0 as critic converges)")
        ax_r.legend()
        ax_r.grid(True, alpha=0.4)

    fig.suptitle("SCPT-RL — phi_c Decomposition: j_c vs c_adv_mean", y=1.01)
    fig.tight_layout()
    out = out_dir / "j_c_breakdown.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_policy_loss(records: list[dict], out_dir: Path) -> Path | None:
    """Plot total PPO-EAL loss over training."""
    _apply_style()
    iters, losses = _extract_series(records, "ppo/policy_loss")
    if not iters:
        logger.warning("No ppo/policy_loss data found — skipping policy loss curve")
        return None

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(iters, losses, color=_PALETTE[3], label="Policy Loss (PPO-EAL, mean/minibatch)")
    ax.set_xlabel("Outer Iteration")
    ax.set_ylabel("Mean Minibatch Loss")
    ax.set_title("SCPT-RL — Policy (PPO-EAL) Loss over Training")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    out = out_dir / "policy_loss.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_critic_and_policy_health(records: list[dict], out_dir: Path) -> Path | None:
    """Plot critic MSE loss, policy entropy, and KL-to-BC anchor over training."""
    _apply_style()
    v_iters, v_vals = _extract_series(records, "ppo/value_loss")
    e_iters, e_vals = _extract_series(records, "ppo/entropy")
    k_iters, k_vals = _extract_series(records, "ppo/kl_to_bc")
    # Filter out warmup zeros from entropy/KL panels so active-PPO scale is legible.
    e_pairs = [(rec["iter"], float(rec["ppo/entropy"])) for rec in records
               if "ppo/entropy" in rec and "iter" in rec and not rec.get("ppo/critic_warmup")
               and np.isfinite(float(rec["ppo/entropy"]))]
    k_pairs = [(rec["iter"], float(rec["ppo/kl_to_bc"])) for rec in records
               if "ppo/kl_to_bc" in rec and "iter" in rec and not rec.get("ppo/critic_warmup")
               and np.isfinite(float(rec["ppo/kl_to_bc"]))]

    panels = []
    if v_iters:
        panels.append(("value_loss", v_iters, v_vals))
    if e_pairs:
        panels.append(("entropy", [p[0] for p in e_pairs], [p[1] for p in e_pairs]))
    if k_pairs and any(v > 0.0 for _, v in k_pairs):
        panels.append(("kl_to_bc", [p[0] for p in k_pairs], [p[1] for p in k_pairs]))
    if not panels:
        return None

    fig, axes = plt.subplots(1, len(panels), figsize=(6.0 * len(panels), 4.0), squeeze=False)
    for col, (kind, xs, ys) in enumerate(panels):
        ax = axes[0][col]
        if kind == "value_loss":
            ax.plot(xs, ys, color=_PALETTE[2], alpha=0.5, linewidth=1.0, label="Value MSE (raw)")
            _add_ema_line(ax, xs, ys, color=_PALETTE[4], alpha_ema=0.1, label="EMA (α=0.1)")
            if max(ys) > 20 * max(min(ys), 1e-3):
                ax.set_yscale("symlog", linthresh=1.0)
            ax.set_ylabel("Critic MSE Loss")
            ax.set_title("Critic Value Loss")
        elif kind == "entropy":
            ax.plot(xs, ys, color=_PALETTE[0], alpha=0.6, linewidth=1.2, label="Policy entropy (nats)")
            _add_ema_line(ax, xs, ys, color=_PALETTE[1], alpha_ema=0.1, label="EMA (α=0.1)")
            ax.set_ylabel("Entropy (nats)")
            ax.set_title("Policy Entropy (nats)")
        else:
            ax.plot(xs, ys, color=_PALETTE[3], alpha=0.7, linewidth=1.2, label="KL(π || π_BC)")
            _add_ema_line(ax, xs, ys, color=_PALETTE[0], alpha_ema=0.1, label="EMA (α=0.1)")
            ax.set_ylabel("KL Divergence (nats)")
            ax.set_title("KL Divergence to BC Reference")
        ax.set_xlabel("Outer Iteration")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)

    fig.suptitle("SCPT-RL — Critic & Policy Health Diagnostics", y=1.02)
    fig.tight_layout()
    out = out_dir / "critic_and_policy_health.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_bc_loss_curve(records: list[dict], out_dir: Path) -> Path | None:
    """Plot BC pretraining loss per epoch (when logged) and PPO-phase BC drift.

    Also overlays the uniform-random baseline ln(#legal cells) when recorded
    in the log so it is immediately clear whether BC beat random guessing.
    """
    _apply_style()

    train_epochs, train_losses = [], []
    bc_iters, bc_losses = [], []
    ppo_iters, ppo_losses = [], []
    uniform_baseline: float | None = None

    for rec in records:
        if "bc/uniform_baseline" in rec and rec["bc/uniform_baseline"] is not None:
            try:
                uniform_baseline = float(rec["bc/uniform_baseline"])
            except (ValueError, TypeError):
                pass
        if rec.get("phase") == "bc_train" and "bc/train_loss" in rec and "bc_epoch" in rec:
            try:
                train_epochs.append(int(rec["bc_epoch"]))
                train_losses.append(float(rec["bc/train_loss"]))
            except (ValueError, TypeError):
                pass
            continue
        if "bc/eval_loss" not in rec or "iter" not in rec:
            continue
        try:
            it = int(rec["iter"])
            loss = float(rec["bc/eval_loss"])
        except (ValueError, TypeError):
            continue
        if rec.get("phase") == "ppo":
            ppo_iters.append(it)
            ppo_losses.append(loss)
        else:
            bc_iters.append(it)
            bc_losses.append(loss)

    if not train_epochs and not bc_iters and not ppo_iters:
        return None

    if train_epochs:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 4.2))
        ax_l.plot(train_epochs, train_losses, color=_PALETTE[0], marker="o", markersize=3, label="BC train loss")
        if uniform_baseline is not None:
            ax_l.axhline(
                uniform_baseline, color="#f78166", linestyle="--", linewidth=1.2,
                label=f"Uniform-random baseline ({uniform_baseline:.2f})",
            )
        ax_l.set_xlabel("BC Epoch")
        ax_l.set_ylabel("Cross-Entropy Loss (BC)")
        ax_l.set_title("BC Warm-Start Training Loss")
        ax_l.legend()
        ax_l.grid(True, alpha=0.4)
        ax = ax_r
    else:
        fig, ax = plt.subplots(figsize=(9, 4))

    if ppo_iters:
        ax.plot(
            ppo_iters, ppo_losses,
            color=_PALETTE[4], marker="o", markersize=4,
            label="BC eval loss (PPO drift, per checkpoint)",
        )
        _add_ema_line(ax, ppo_iters, ppo_losses, color=_PALETTE[1], label="EMA (α=0.05)")

    if bc_iters:
        ax.scatter(
            bc_iters, bc_losses,
            color=_PALETTE[2], marker="*", s=120, zorder=5,
            label=f"BC pretraining eval (iter 0, loss={bc_losses[0]:.4f})",
        )
    if uniform_baseline is not None:
        ax.axhline(
            uniform_baseline, color="#f78166", linestyle="--", linewidth=1.2,
            label=f"Uniform-random baseline ({uniform_baseline:.2f})",
        )

    ax.set_xlabel("Outer PPO Iteration")
    ax.set_ylabel("Cross-Entropy Loss (BC)")
    ax.set_title("BC Eval Loss: pretraining anchor + PPO drift")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    out = out_dir / "bc_loss_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def _prepare_viz_obs(env, obs: dict, encoder, d: int, pair_dim: int) -> dict:
    """Build complete policy inputs (z_star, Z_placed, F_pair, placed_xy) for visualization rollouts."""
    import torch
    from scpt.model.gnn_encoder import encode_design, placed_positions_xy
    from scpt.training.data import build_pair_features

    prepared = dict(obs)
    design = getattr(env, "state", None).design if getattr(env, "state", None) is not None else None
    active_idx = env.current_active_index() if hasattr(env, "current_active_index") else None
    placed_indices = env.current_placed_indices() if hasattr(env, "current_placed_indices") else []

    if design is not None and encoder is not None and active_idx is not None:
        with torch.no_grad():
            _, z_star, Z_placed = encode_design(design, encoder, active_idx, placed_indices)
        pair_features = build_pair_features(design, active_idx, placed_indices)
        if pair_features.shape[-1] != pair_dim:
            F_pair = torch.zeros(len(placed_indices), pair_dim)
            if pair_features.numel() > 0:
                cols = min(pair_dim, pair_features.shape[-1])
                F_pair[:, :cols] = pair_features[:, :cols]
        else:
            F_pair = pair_features
        placed_xy = placed_positions_xy(design, placed_indices)
    else:
        z_star = torch.zeros(d)
        Z_placed = torch.zeros(len(placed_indices), d)
        F_pair = torch.zeros(len(placed_indices), pair_dim)
        placed_xy = torch.zeros(len(placed_indices), 2)

    prepared["z_star"] = z_star
    prepared["Z_placed"] = Z_placed
    prepared["F_pair"] = F_pair
    prepared["placed_xy"] = placed_xy
    return prepared


def plot_placement_heatmap(
    policy,
    board_path: str,
    cfg: SimpleNamespace,
    out_dir: Path,
    n_episodes: int = 10,
    encoder=None,
    stochastic: bool = False,
) -> Path | None:
    """Run n_episodes rollouts and heatmap where components get placed."""
    import torch

    _apply_style()

    try:
        from scpt.env.pcb_env import EnvConfig, PcbPlacementEnv, decode_action
        n_rotations = int(getattr(policy, "n_rotations", getattr(cfg.env, "n_rotations", 1)))
        env_cfg = EnvConfig(
            grid_resolution_mm=cfg.env.grid_resolution_mm,
            min_spacing_mm=cfg.env.min_spacing_mm,
            n_rotations=n_rotations,
        )
        env = PcbPlacementEnv(board_path, env_cfg)
    except Exception as e:
        logger.warning("Cannot build env for heatmap: %s", e)
        return None

    H, W = env.H, env.W
    counts = np.zeros((H, W), dtype=np.float32)
    # Track per-component placement coordinates and single-episode cell collisions
    comp_positions: dict[str, list[tuple[int, int]]] = {}
    same_episode_collisions = 0

    d = cfg.model.d
    pair_dim = cfg.model.pair_dim

    policy.eval()
    if encoder is not None:
        encoder.eval()

    with torch.no_grad():
        for ep in range(n_episodes):
            obs, _ = env.reset()
            obs = _prepare_viz_obs(env, obs, encoder, d, pair_dim)
            done = False
            ep_cell_comps: dict[tuple[int, int], list[str]] = {}

            while not done:
                active_idx = env.current_active_index() if hasattr(env, "current_active_index") else None
                ref_des = (
                    env.state.design["components"][active_idx]["ref_des"]
                    if (active_idx is not None and getattr(env, "state", None) is not None)
                    else f"C{active_idx}"
                )

                z_star = obs["z_star"]
                Z_placed = obs["Z_placed"]
                F_pair = obs["F_pair"]
                grid_xy = torch.as_tensor(obs["grid_xy"], dtype=torch.float32)
                action_mask = torch.as_tensor(obs["action_mask"], dtype=torch.float32)
                placed_xy = obs.get("placed_xy")
                hpwl_map = (
                    torch.as_tensor(env.compute_current_hpwl_map(obs["action_mask"]), dtype=torch.float32)
                    if (getattr(policy, "use_hpwl_potential", False) and hasattr(env, "compute_current_hpwl_map"))
                    else None
                )
                logits = policy(z_star, Z_placed, F_pair, grid_xy, action_mask, placed_xy=placed_xy, hpwl_map=hpwl_map)
                if torch.isneginf(logits).all():
                    logits = torch.zeros_like(logits)
                if stochastic:
                    action = int(torch.distributions.Categorical(logits=logits).sample().item())
                else:
                    action = int(logits.argmax().item())
                row, col, _, _ = decode_action(action, H, W, env.n_rotations)
                if 0 <= row < H and 0 <= col < W:
                    counts[row, col] += 1
                    comp_positions.setdefault(ref_des, []).append((col, row))
                    ep_cell_comps.setdefault((row, col), []).append(ref_des)

                obs, _, terminated, truncated, _ = env.step(action)
                obs = _prepare_viz_obs(env, obs, encoder, d, pair_dim)
                done = terminated or truncated

            # Check if multiple components in the SAME episode landed in the exact same cell
            for cell, comps in ep_cell_comps.items():
                if len(comps) > 1:
                    same_episode_collisions += (len(comps) - 1)

    # 2-panel visualization: left = density heatmap, right = per-component location map
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    im = ax1.imshow(
        counts,
        origin="upper",
        cmap="hot",
        aspect="auto",
        interpolation="nearest",
    )
    fig.colorbar(im, ax=ax1, label="Placement count")
    mode_tag = "stochastic" if stochastic else "greedy"
    ax1.set_title(
        f"Placement Density Heatmap\n({n_episodes} ep · {mode_tag} · {Path(board_path).name})",
        fontsize=11,
    )
    ax1.set_xlabel("Grid Column (X)")
    ax1.set_ylabel("Grid Row (Y)")

    # Right panel: component-specific placement coordinates
    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h", "X", "P"]
    color_palette = _PALETTE

    comp_names = sorted(comp_positions.keys())
    for idx, ref in enumerate(comp_names):
        coords = comp_positions[ref]
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        m = markers[idx % len(markers)]
        c = color_palette[idx % len(color_palette)]
        ax2.scatter(xs, ys, label=ref, color=c, marker=m, s=60, alpha=0.85, edgecolors="none")

    ax2.set_xlim(-1, W)
    ax2.set_ylim(H, -1)  # upper origin to match imshow
    ax2.set_xlabel("Grid Column (X)")
    ax2.set_ylabel("Grid Row (Y)")
    ax2.grid(True, alpha=0.3)

    collision_text = (
        f"Intra-episode cell overlaps: {same_episode_collisions}"
        if same_episode_collisions > 0
        else "No intra-episode cell overlaps (100% distinct cell placement)"
    )
    ax2.set_title(
        f"Per-Component Placement Locations\n({collision_text})",
        fontsize=11,
    )
    ax2.legend(loc="upper right", bbox_to_anchor=(1.35, 1.0), fontsize=9)

    fig.tight_layout()
    out = out_dir / "placement_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


# ---------------------------------------------------------------------------
# Helper: EMA overlay
# ---------------------------------------------------------------------------

def _add_ema_line(ax, xs: list, ys: list, color: str, alpha_ema: float = 0.05, **kwargs) -> None:
    """Add an exponential moving average series to an axis."""
    if len(ys) < 2:
        return
    ema = []
    v = ys[0]
    for y in ys:
        v = (1 - alpha_ema) * v + alpha_ema * y
        ema.append(v)
    ax.plot(xs, ema, color=color, linestyle="--", linewidth=1.2, **kwargs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SCPT-RL training visualizations")
    parser.add_argument("--log-json", default=None, metavar="JSONL",
                        help="JSONL training log file (one JSON object per line)")
    parser.add_argument("--out-dir", default="plots", help="Output directory for PNG files")
    parser.add_argument("--heatmap", action="store_true", help="Generate placement heatmap")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint for heatmap")
    parser.add_argument("--config", default=None, help="YAML config for heatmap")
    parser.add_argument("--board", default=None, help="Board path for heatmap")
    parser.add_argument("--heatmap-episodes", type=int, default=10,
                        help="Episodes per heatmap rollout (default: 10)")
    parser.add_argument("--stochastic", action="store_true",
                        help="Sample actions stochastically in placement heatmap instead of argmax")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Log-based plots.
    if args.log_json:
        records = load_log(args.log_json)
        logger.info("Loaded %d log records from %s", len(records), args.log_json)
        plot_reward_curve(records, out_dir)
        plot_episode_return_curve(records, out_dir)
        plot_episode_quality_curves(records, out_dir)
        plot_heldout_eval_curves(records, out_dir)
        plot_lambda_curve(records, out_dir)
        plot_phi_c_curve(records, out_dir)
        plot_j_c_breakdown(records, out_dir)
        plot_policy_loss(records, out_dir)
        plot_critic_and_policy_health(records, out_dir)
        plot_bc_loss_curve(records, out_dir)
    elif not args.heatmap:
        parser.print_help()
        print("\nProvide --log-json or --heatmap (or both).")
        sys.exit(1)

    # Heatmap.
    if args.heatmap:
        if not (args.checkpoint and args.config and args.board):
            print("--heatmap requires --checkpoint, --config, and --board")
            sys.exit(1)

        from scpt.utils import load_cfg as _load_cfg
        from scpt.model.scpt_transformer import SCPTPolicy

        cfg = _load_cfg(args.config)

        import torch
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        ckpt_cfg_dict = ckpt.get("cfg", {})
        model_d = ckpt_cfg_dict.get("model", {}).get("d", cfg.model.d)
        model_pair_dim = ckpt_cfg_dict.get("model", {}).get("pair_dim", cfg.model.pair_dim)
        model_n_heads = ckpt_cfg_dict.get("model", {}).get("n_heads", cfg.model.n_heads)
        model_n_layers = ckpt_cfg_dict.get("model", {}).get("n_layers", cfg.model.n_layers)
        pol_sd = ckpt["policy_state"]
        n_rotations = (
            int(pol_sd["logit_head.weight"].shape[0])
            if "logit_head.weight" in pol_sd
            else int(ckpt_cfg_dict.get("env", {}).get("n_rotations", getattr(cfg.env, "n_rotations", 1)))
        )

        use_hpwl_potential = "hpwl_beta_head.weight" in pol_sd
        policy = SCPTPolicy(
            d=model_d, pair_dim=model_pair_dim, n_heads=model_n_heads,
            n_layers=model_n_layers, n_rotations=n_rotations,
            use_hpwl_potential=use_hpwl_potential,
        )
        policy.load_state_dict(pol_sd)

        encoder = None
        if "encoder_state" in ckpt and ckpt["encoder_state"] is not None:
            from scpt.model.gnn_encoder import DEFAULT_NODE_DIMS, HeteroPCBEncoder
            enc_sd = ckpt["encoder_state"]
            mp_indices = {
                int(k.split(".")[1])
                for k in enc_sd
                if k.startswith("mp_layers.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
            }
            n_mp_layers = (max(mp_indices) + 1) if mp_indices else 0
            encoder = HeteroPCBEncoder(
                node_dims=DEFAULT_NODE_DIMS,
                hidden=model_d,
                n_mp_layers=n_mp_layers,
            )
            encoder.load_state_dict(enc_sd)
            encoder.eval()

        plot_placement_heatmap(
            policy,
            args.board,
            cfg,
            out_dir,
            n_episodes=args.heatmap_episodes,
            encoder=encoder,
            stochastic=args.stochastic,
        )

    logger.info("All plots written to %s/", out_dir)


if __name__ == "__main__":
    main()
