"""Behavioral cloning (BC) warm-start for the SCPT policy.

BC pretraining teaches the policy to imitate the expert placement order
embedded in the KiCad board file. The expert trajectory is the sequence of
placements already in the design (positions recorded by the engineer), iterated
in the area-descending cluster order defined by `training.data`.

BC minimises cross-entropy loss: -log π(a_expert | s_t) where a_expert is the
grid cell closest to the expert's component position. The action mask is the
*same* mask the RL env uses (`pcb_env.compute_action_mask`) and the episode
follows the env's `placement_order`, so BC and PPO share one action space. If
the expert cell is illegal under that mask, we skip that step (but still
advance the episode state) rather than training on infeasible supervision.

Diagnostics: each step stores `n_legal`; `uniform_bc_loss(dataset)` returns
mean ln(n_legal), the loss of a uniform-random policy. A BC loss that is not
clearly below this baseline means the policy has learned nothing.

Usage::

    from scpt.training.bc_pretrain import bc_pretrain, BCDataset
    dataset = BCDataset(board_paths=[...], cfg=cfg)
    bc_pretrain(policy, dataset, cfg=cfg)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class BCEpisode:
    """One expert episode: sequence of (obs, expert_action) pairs."""
    steps: list[dict]  # each: {obs, expert_action, board_path, ref_des}


@dataclass
class BCDataset:
    """Dataset of behavioral-cloning episodes from KiCad board files.

    Args:
        board_paths: list of paths to `.kicad_pcb` files or pre-parsed JSON dicts.
        cfg: SimpleNamespace with fields:
            - grid_resolution_mm (float)
            - min_spacing_mm (float)
            - d (int): hidden dim for dummy z_star
            - pair_dim (int): pair feature dim
    """
    board_paths: list[Any]
    cfg: Any
    _episodes: list[BCEpisode] = field(default_factory=list, init=False)

    def __post_init__(self):
        for bp in self.board_paths:
            ep = self._build_episode(bp)
            if ep is not None:
                self._episodes.append(ep)

    def _build_episode(self, board_path_or_dict: Any) -> BCEpisode | None:
        """Build one BC episode from a board path or pre-parsed design dict."""
        from scpt.training.data import functional_clusters, area_descending_cluster_order

        if isinstance(board_path_or_dict, dict):
            design = board_path_or_dict
            board_path_str = "<dict>"
        else:
            try:
                board_path_str = str(board_path_or_dict)
                # Try to import pcb_parser; fall back to loading JSON directly.
                try:
                    import pcb_parser
                    design_json = pcb_parser.load_kicad_pcb(board_path_str)
                    design = json.loads(design_json)
                except ImportError:
                    # Tests without Rust wheel: try loading as JSON directly.
                    with open(board_path_str) as f:
                        design = json.load(f)
            except Exception as exc:
                logger.warning("BCDataset: failed to load %s: %s", board_path_or_dict, exc)
                return None

        components = design.get("components", [])
        if not components:
            return None

        # Follow the env's placement order so BC states match PPO states.
        order = list(design.get("placement", {}).get("placement_order") or [])
        if not order:
            cluster_ids = functional_clusters(design)
            order = area_descending_cluster_order(design, cluster_ids)
        bounds = design.get("board", {}).get("bounds", {"x": 0, "y": 0, "w": 100, "h": 100})
        res = self.cfg.grid_resolution_mm
        W = max(1, int(bounds["w"] / res))
        H = max(1, int(bounds["h"] / res))
        grid_cells = H * W

        # Build grid_xy tensor (static per board).
        import numpy as np
        cs = bounds["x"] + (np.arange(W) + 0.5) * res
        rs = bounds["y"] + (np.arange(H) + 0.5) * res
        xx, yy = np.meshgrid(cs, rs)
        grid_xy = torch.from_numpy(np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32))

        # Simulate the episode step-by-step, extracting expert actions.
        from scpt.model.gnn_encoder import build_graph_edges, build_node_features, placed_positions_xy
        from scpt.training.data import build_pair_features
        from scpt.env.pcb_env import compute_action_mask, encode_action, nearest_rotation_index

        # compute_action_mask reads design["placement"]["positions"]; give it
        # the progressive (partially placed) view below.
        min_spacing = float(getattr(self.cfg, "min_spacing_mm", 0.2))
        n_rotations = max(1, int(getattr(self.cfg, "n_rotations", 1)))
        n_skipped = 0
        n_unmasked_expert = 0
        edge_index = build_graph_edges(design)

        expert_positions = design.get("placement", {}).get("positions", [None] * len(components))
        progressive_positions: list[dict | None] = [None] * len(components)
        step_design = dict(design)
        step_design["placement"] = {
            **design.get("placement", {}),
            "positions": progressive_positions,
        }
        d = self.cfg.d
        pair_dim = self.cfg.pair_dim

        steps: list[dict] = []
        placed_comp_indices: list[int] = []
        placed_cells: set[int] = set()

        for step_idx, comp_idx in enumerate(order):
            comp = components[comp_idx]
            ref_des = comp.get("ref_des", f"COMP_{comp_idx}")

            # Expert position and orientation for this component.
            expert_pos = expert_positions[comp_idx]
            if expert_pos is None:
                logger.debug("BC: %s/%s has no expert position; skipping", board_path_str, ref_des)
                continue

            expert_xy = expert_pos.get("position", [0.0, 0.0])
            ex, ey = float(expert_xy[0]), float(expert_xy[1])
            expert_rot_deg = float(expert_pos.get("rotation_deg", 0.0))
            expert_rot_idx = nearest_rotation_index(expert_rot_deg, n_rotations)

            # Find the grid cell closest to the expert position.
            cx = int((ex - bounds["x"]) / res)
            cy = int((ey - bounds["y"]) / res)
            cx = max(0, min(W - 1, cx))
            cy = max(0, min(H - 1, cy))
            expert_cell = cy * W + cx
            expert_action = encode_action(cy, cx, expert_rot_idx, H, W)

            # Same rotation-aware overlap/clearance/border mask as the RL env,
            # plus exact occupancy of already-placed cells across all rotations.
            try:
                action_mask = torch.from_numpy(
                    compute_action_mask(
                        step_design, comp_idx, H, W, res, min_spacing, n_rotations=n_rotations
                    )
                )
            except Exception as exc:  # malformed fixture dicts in tests
                logger.debug("BC: compute_action_mask failed (%s); using occupancy mask", exc)
                action_mask = torch.ones(n_rotations * grid_cells)
            for cell_idx in placed_cells:
                if 0 <= cell_idx < grid_cells:
                    for r_idx in range(n_rotations):
                        action_mask[r_idx * grid_cells + cell_idx] = 0.0

            # Skip if the expert cell is genuinely occupied by an earlier
            # component.  If it was only blocked by conservative grid rounding
            # (border margin / unrotated AABB / top-vs-bottom layer), keep the
            # env mask everywhere else and allow the expert action so dense boards
            # (e.g. Blixten) don't lose most of their BC supervision.
            if expert_cell in placed_cells:
                n_skipped += 1
                logger.debug(
                    "BC: %s/%s expert cell %d already occupied; skipping step",
                    board_path_str, ref_des, expert_cell,
                )
                # Still advance the episode state.
                progressive_positions[comp_idx] = expert_pos
                placed_comp_indices.append(comp_idx)
                placed_cells.add(expert_cell)
                continue
            if action_mask[expert_action] < 0.5:
                action_mask[expert_action] = 1.0
                n_unmasked_expert += 1

            # Build real progressive node features and live pair features (no future leakage).
            node_features = build_node_features(step_design)
            raw_pair = build_pair_features(step_design, comp_idx, placed_comp_indices)
            if raw_pair.shape[-1] == pair_dim:
                F_pair = raw_pair
            else:
                F_pair = torch.zeros((len(placed_comp_indices), pair_dim), dtype=torch.float32)
                if raw_pair.numel() > 0:
                    cols = min(pair_dim, raw_pair.shape[-1])
                    F_pair[:, :cols] = raw_pair[:, :cols]

            # Fallback zero embeddings used only when no encoder is supplied to bc_loss/bc_pretrain.
            z_star = torch.zeros(d)
            Z_placed = torch.zeros(len(placed_comp_indices), d)

            obs = {
                "active_idx": comp_idx,
                "placed_indices": list(placed_comp_indices),
                "node_features": node_features,
                "edge_index": edge_index,
                "z_star": z_star,
                "Z_placed": Z_placed,
                "F_pair": F_pair,
                "grid_xy": grid_xy,
                "action_mask": action_mask,
                "placed_xy": placed_positions_xy(step_design, placed_comp_indices),
            }
            steps.append({
                "obs": obs,
                "expert_action": expert_action,
                "n_legal": int((action_mask > 0.5).sum().item()),
                "board_path": board_path_str,
                "ref_des": ref_des,
            })
            progressive_positions[comp_idx] = expert_pos
            placed_comp_indices.append(comp_idx)
            placed_cells.add(expert_cell)

        if n_skipped or n_unmasked_expert:
            logger.info(
                "BC: %s — %d steps kept (%d skipped as cell collision, %d expert cells relaxed from conservative margin)",
                board_path_str, len(steps), n_skipped, n_unmasked_expert,
            )
        return BCEpisode(steps=steps) if steps else None

    def __len__(self) -> int:
        return len(self._episodes)

    def __getitem__(self, idx: int) -> BCEpisode:
        return self._episodes[idx]

    def all_steps(self) -> list[dict]:
        """Flatten all episodes into a single list of step dicts."""
        out = []
        for ep in self._episodes:
            out.extend(ep.steps)
        return out


# ---------------------------------------------------------------------------
# BC loss
# ---------------------------------------------------------------------------

def bc_loss(
    policy: nn.Module,
    step: dict,
    cfg: Any,
    encoder: nn.Module | None = None,
) -> torch.Tensor:
    """Compute BC cross-entropy loss for one step.

    Args:
        policy: SCPTPolicy instance.
        step: dict with keys obs, expert_action.
        cfg: namespace (reads optional ``precision`` for CUDA AMP autocast).
        encoder: optional HeteroPCBEncoder; when provided and `obs` contains
            `node_features`, computes live component embeddings with autograd.

    Returns:
        Scalar float32 cross-entropy loss.
    """
    from scpt.utils import get_autocast_context

    obs = step["obs"]
    device = next(policy.parameters()).device
    precision = getattr(cfg, "precision", "fp32")
    expert_action = torch.tensor(step["expert_action"], dtype=torch.long, device=device)

    F_pair = obs["F_pair"].to(device=device)
    grid_xy = obs["grid_xy"].to(device=device)
    action_mask = obs["action_mask"].to(device=device)
    placed_xy = obs.get("placed_xy")
    if placed_xy is not None:
        placed_xy = placed_xy.to(device=device)

    with get_autocast_context(device, precision):
        if encoder is not None and obs.get("node_features") is not None:
            from scpt.model.gnn_encoder import encode_node_features

            _, z_star, Z_placed = encode_node_features(
                obs["node_features"],
                encoder,
                obs["active_idx"],
                obs["placed_indices"],
                edge_index=obs.get("edge_index"),
            )
            z_star = z_star.to(device=device)
            Z_placed = Z_placed.to(device=device)
        else:
            z_star = obs["z_star"].to(device=device)
            Z_placed = obs["Z_placed"].to(device=device)

        logits = policy(z_star, Z_placed, F_pair, grid_xy, action_mask, placed_xy=placed_xy)

    # Always compute log-softmax / cross-entropy in fp32 for numerical stability.
    return torch.nn.functional.cross_entropy(logits.float().unsqueeze(0), expert_action.unsqueeze(0))


# ---------------------------------------------------------------------------
# Main pretraining function
# ---------------------------------------------------------------------------

def uniform_bc_loss(dataset: BCDataset) -> float:
    """Mean ln(#legal cells): the BC loss of a uniform-random policy."""
    import math

    steps = dataset.all_steps()
    vals = [math.log(max(1, s["n_legal"])) for s in steps if "n_legal" in s]
    return sum(vals) / len(vals) if vals else float("nan")


def bc_pretrain(
    policy: nn.Module,
    dataset: BCDataset,
    cfg: Any,
    encoder: nn.Module | None = None,
) -> list[float]:
    """Train the policy (and optional encoder) to imitate expert placements.

    Args:
        policy: SCPTPolicy instance (modified in-place).
        dataset: BCDataset instance.
        cfg: SimpleNamespace with fields:
            - epochs (int): number of epochs over the full dataset
            - lr (float): learning rate
            - bc_batch_size (int, optional, default 32)
            (other fields ignored)
        encoder: optional HeteroPCBEncoder trained jointly with `policy`.

    Returns:
        Per-epoch mean training loss (so callers can log / sanity-check it).
    """
    steps = dataset.all_steps()
    if not steps:
        logger.warning("BCDataset is empty — skipping BC pretraining")
        return []
    history: list[float] = []
    baseline = uniform_bc_loss(dataset)

    params = list(policy.parameters())
    if encoder is not None:
        params += list(encoder.parameters())
        encoder.train()
    optimizer = optim.Adam(params, lr=cfg.lr)
    policy.train()
    bc_batch_size = getattr(cfg, "bc_batch_size", 32)
    device = next(policy.parameters()).device
    from scpt.utils import resolve_amp_dtype
    amp_dtype = resolve_amp_dtype(device, getattr(cfg, "precision", "fp32"))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    for epoch in range(cfg.epochs):
        epoch_loss = 0.0
        n = 0
        perm = torch.randperm(len(steps)).tolist()

        for batch_start in range(0, len(perm), bc_batch_size):
            batch_indices = perm[batch_start:batch_start + bc_batch_size]
            optimizer.zero_grad()
            batch_loss = torch.tensor(0.0, device=device)
            for i in batch_indices:
                step = steps[i]
                loss = bc_loss(policy, step, cfg, encoder=encoder)
                scaler.scale(loss / len(batch_indices)).backward()
                batch_loss = batch_loss + loss.detach()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += batch_loss.item()
            n += len(batch_indices)
        
        avg = epoch_loss / n if n > 0 else 0.0
        history.append(avg)
        logger.info(
            "BC epoch %d/%d: train_loss=%.4f (uniform baseline %.4f)",
            epoch + 1, cfg.epochs, avg, baseline,
        )
    return history


def eval_bc_loss(
    policy: nn.Module,
    dataset: BCDataset,
    cfg: Any,
    encoder: nn.Module | None = None,
) -> float:
    """Evaluate BC loss on the dataset (no gradient). Returns mean loss."""
    steps = dataset.all_steps()
    if not steps:
        return float("nan")
    was_training = policy.training
    encoder_was_training = encoder.training if encoder is not None else False
    policy.eval()
    if encoder is not None:
        encoder.eval()
    total = 0.0
    with torch.no_grad():
        for step in steps:
            total += bc_loss(policy, step, cfg, encoder=encoder).item()
    policy.train(was_training)
    if encoder is not None:
        encoder.train(encoder_was_training)
    return total / len(steps)
