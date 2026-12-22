"""Behavioral cloning (BC) warm-start for the SCPT policy.

BC pretraining teaches the policy to imitate the expert placement order
embedded in the KiCad board file. The expert trajectory is the sequence of
placements already in the design (positions recorded by the engineer), iterated
in the same placement order and action space as ``PcbPlacementEnv``.

v3 generalization upgrades:
- **D4 dihedral augmentation** (``augment_d4=True``): exact 8x group of
  90-degree rotations x horizontal reflections preserving HPWL, overlaps, and
  mask legality so the policy learns relational placement instead of memorizing
  raw coordinates.
- **Spatial Gaussian label smoothing** (``spatial_label_sigma_cells``):
  training-time soft cross-entropy over legal cells in a 3-sigma window around
  the expert cell (same rotation) so BC generalizes across unseen grids instead
  of overfitting single grid pixels. Validation always evaluates exact NLL for
  direct comparison to ``uniform_bc_loss``.
- **AdamW weight decay + balanced per-board epoch sampling + val early stopping**
  (restoring best validation-loss weights before PPO starts).

Usage::

    from scpt.training.bc_pretrain import bc_pretrain, BCDataset
    dataset = BCDataset(board_paths=[...], cfg=cfg)
    bc_pretrain(policy, dataset, cfg=cfg, encoder=encoder, val_dataset=val_ds)
"""
from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# D4 dihedral geometric augmentation (exact symmetry group of a PCB layout)
# ---------------------------------------------------------------------------

def _d4_rotate_uv(u: float, v: float, k_rot: int) -> tuple[float, float]:
    """Rotate offset (u, v) by k_rot * 90 deg in KiCad y-down CCW convention."""
    k = k_rot % 4
    if k == 0:
        return u, v
    if k == 1:
        return v, -u
    if k == 2:
        return -u, -v
    return -v, u


def augment_design_d4(design: dict[str, Any], k_rot: int = 0, flip_x: bool = False) -> dict[str, Any]:
    """Apply an exact D4 symmetry (optional x-flip, then ``k_rot * 90°`` CCW) to a design.

    Preserves HPWL, pairwise pad/courtyard overlaps, and action-mask legality
    identically:
    - Board bounds rotate around board center ``(cx, cy)``.
    - Component positions map via ``T(x, y) = c + R(90*k) M_x(p - c)``.
    - When ``flip_x`` is True, local pad & courtyard x-coordinates negate
      (``[-lx, ly]``) and orientations map to ``(-theta + 90*k) % 360``.
    - When ``flip_x`` is False, local coordinates stay unchanged and
      orientations map to ``(theta + 90*k) % 360``.
    """
    k = int(k_rot) % 4
    if k == 0 and not flip_x:
        return design

    aug = copy.deepcopy(design)
    bounds = aug.get("board", {}).get("bounds", {"x": 0.0, "y": 0.0, "w": 100.0, "h": 100.0})
    bx = float(bounds["x"])
    by = float(bounds["y"])
    bw = float(bounds["w"])
    bh = float(bounds["h"])
    cx = bx + bw * 0.5
    cy = by + bh * 0.5

    new_w, new_h = (bh, bw) if (k % 2 == 1) else (bw, bh)
    aug.setdefault("board", {})["bounds"] = {
        "x": cx - new_w * 0.5,
        "y": cy - new_h * 0.5,
        "w": new_w,
        "h": new_h,
    }

    def _transform_pt(pt: list[float] | tuple[float, ...]) -> list[float]:
        u = float(pt[0]) - cx
        v = float(pt[1]) - cy
        if flip_x:
            u = -u
        u2, v2 = _d4_rotate_uv(u, v, k)
        return [cx + u2, cy + v2]

    # Transform board outline and keep-out polygons identically so hard keepout
    # masks stay exact across all 8 D4 symmetries.
    outline = aug.get("board", {}).get("outline")
    if isinstance(outline, dict) and outline.get("points"):
        outline["points"] = [_transform_pt(pt) for pt in outline["points"]]
    for ko in aug.get("board", {}).get("keepouts", []):
        if isinstance(ko, dict) and isinstance(ko.get("polygon"), dict) and ko["polygon"].get("points"):
            ko["polygon"]["points"] = [_transform_pt(pt) for pt in ko["polygon"]["points"]]

    if flip_x:
        for comp in aug.get("components", []):
            fp = comp.get("footprint", {})
            for pad in fp.get("pads", []):
                if "local_pos" in pad:
                    lp = pad["local_pos"]
                    pad["local_pos"] = [-float(lp[0]), float(lp[1])]
            crtyd = fp.get("courtyard", {})
            pts = crtyd.get("points", [])
            if pts:
                crtyd["points"] = [[-float(pt[0]), float(pt[1])] for pt in pts]

    positions = aug.get("placement", {}).get("positions", [])
    for pos in positions:
        if pos is None:
            continue
        px, py = float(pos["position"][0]), float(pos["position"][1])
        u = px - cx
        v = py - cy
        if flip_x:
            u = -u
        u2, v2 = _d4_rotate_uv(u, v, k)
        pos["position"] = [cx + u2, cy + v2]
        orig_rot = float(pos.get("rotation_deg", 0.0))
        new_rot = ((-orig_rot if flip_x else orig_rot) + 90.0 * k) % 360.0
        pos["rotation_deg"] = new_rot

    return aug


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class BCEpisode:
    """One expert episode: sequence of (obs, expert_action) pairs."""
    steps: list[dict]  # each: {obs, expert_action, board_path, ref_des, ...}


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
            - augment_d4 (bool, optional): expand each board across all 8 D4 symmetries
            - max_grid_cells (int | None, optional): adaptive grid cap matching env
            - mask_geometry (str, optional): "pad_hull" or "courtyard"
            - filter_non_components (bool, optional): filter logos & stitching vias
    """
    board_paths: list[Any]
    cfg: Any
    _episodes: list[BCEpisode] = field(default_factory=list, init=False)

    def __post_init__(self):
        augment_d4 = bool(getattr(self.cfg, "augment_d4", False))
        symmetries = (
            [(k, flip) for flip in (False, True) for k in range(4)]
            if augment_d4
            else [(0, False)]
        )
        for bp in self.board_paths:
            design, board_path_str = self._load_design(bp)
            if design is None:
                continue
            for k_rot, flip_x in symmetries:
                aug_design = augment_design_d4(design, k_rot=k_rot, flip_x=flip_x)
                aug_tag = f"r{k_rot * 90}{'_fx' if flip_x else ''}"
                ep = self._build_episode_from_design(
                    aug_design, board_path_str, aug_tag=aug_tag
                )
                if ep is not None:
                    self._episodes.append(ep)

    def _load_design(self, board_path_or_dict: Any) -> tuple[dict | None, str]:
        if isinstance(board_path_or_dict, dict):
            return board_path_or_dict, "<dict>"
        board_path_str = str(board_path_or_dict)
        try:
            try:
                import pcb_parser
                design_json = pcb_parser.load_kicad_pcb(board_path_str)
                design = json.loads(design_json)
            except ImportError:
                with open(board_path_str) as f:
                    design = json.load(f)
            return design, board_path_str
        except Exception as exc:
            logger.warning("BCDataset: failed to load %s: %s", board_path_or_dict, exc)
            return None, board_path_str

    def _build_episode(self, board_path_or_dict: Any) -> BCEpisode | None:
        """Build one unaugmented BC episode (retained for backward compatibility)."""
        design, board_path_str = self._load_design(board_path_or_dict)
        if design is None:
            return None
        return self._build_episode_from_design(design, board_path_str)

    def _build_episode_from_design(
        self,
        design: dict,
        board_path_str: str,
        aug_tag: str = "r0",
    ) -> BCEpisode | None:
        """Build one BC episode from an already-loaded (and optionally augmented) design dict."""
        import numpy as np
        from scpt.env.pcb_env import (
            _rotate_xy,
            compute_action_hpwl_map,
            compute_action_mask,
            effective_grid_resolution,
            encode_action,
            filter_placeable_order,
            nearest_rotation_index,
            resolve_placement_schedule,
        )
        from scpt.model.gnn_encoder import build_graph_edges, build_node_features, placed_positions_xy
        from scpt.semantics import annotate_design_semantics
        from scpt.training.data import area_descending_cluster_order, build_pair_features, functional_clusters

        components = design.get("components", [])
        if not components:
            return None

        filter_non_comps = bool(getattr(self.cfg, "filter_non_components", True))
        lock_mech = bool(getattr(self.cfg, "lock_mechanical_parts", False))
        parent_first = bool(getattr(self.cfg, "parent_first_ordering", True))
        raw_order = list(design.get("placement", {}).get("placement_order") or [])
        if not raw_order:
            cluster_ids = functional_clusters(design)
            raw_order = area_descending_cluster_order(design, cluster_ids)
            design = dict(design)
            design["placement"] = {**design.get("placement", {}), "placement_order": raw_order}
        base_valid = filter_placeable_order(design, filter_non_components=filter_non_comps)

        # Strip excluded non-component pad refs from nets (matching PcbPlacementEnv).
        placeable_set = set(base_valid)
        if len(placeable_set) < len(components):
            design = dict(design)
            design["nets"] = [
                {
                    **net,
                    "pads": [
                        pr for pr in net.get("pads", [])
                        if isinstance(pr, (list, tuple)) and len(pr) >= 2 and int(pr[0]) in placeable_set
                    ],
                }
                for net in design.get("nets", [])
            ]

        semantics = annotate_design_semantics(design)
        locked_indices, order = resolve_placement_schedule(
            design,
            semantics,
            filter_non_components=filter_non_comps,
            lock_mechanical_parts=lock_mech,
            parent_first_ordering=parent_first,
        )

        bounds = design.get("board", {}).get("bounds", {"x": 0, "y": 0, "w": 100, "h": 100})
        max_grid_cells = getattr(self.cfg, "max_grid_cells", None)
        res = effective_grid_resolution(bounds, self.cfg.grid_resolution_mm, max_grid_cells)
        W = max(1, int(bounds["w"] / res))
        H = max(1, int(bounds["h"] / res))
        grid_cells = H * W

        cs = bounds["x"] + (np.arange(W) + 0.5) * res
        rs = bounds["y"] + (np.arange(H) + 0.5) * res
        xx, yy = np.meshgrid(cs, rs)
        grid_xy = torch.from_numpy(np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32))

        min_spacing = float(getattr(self.cfg, "min_spacing_mm", 0.2))
        n_rotations = max(1, int(getattr(self.cfg, "n_rotations", 1)))
        mask_geometry = str(getattr(self.cfg, "mask_geometry", "courtyard_fallback"))
        edge_clearance_mm = float(getattr(self.cfg, "edge_clearance_mm", 0.0))
        enforce_keepouts = bool(getattr(self.cfg, "enforce_keepouts", True))
        enforce_edge_parts = bool(getattr(self.cfg, "enforce_edge_parts", False))
        edge_io_band_mm = float(getattr(self.cfg, "edge_io_band_mm", 3.5))
        hv_creepage_mm = (
            float(getattr(self.cfg, "hv_creepage_mm", 2.0))
            if bool(getattr(self.cfg, "enforce_hv_creepage", False))
            else 0.0
        )
        enforce_parent_rings = bool(getattr(self.cfg, "enforce_parent_rings", False))
        decap_ring_mm = float(getattr(self.cfg, "decap_ring_mm", 8.0))
        crystal_ring_mm = float(getattr(self.cfg, "crystal_ring_mm", 10.0))
        protection_ring_mm = float(getattr(self.cfg, "protection_ring_mm", 14.0))
        diff_pair_ring_mm = float(getattr(self.cfg, "diff_pair_ring_mm", 12.0))
        use_hpwl_potential = bool(getattr(self.cfg, "use_hpwl_potential", False))
        n_skipped = 0
        n_unmasked_expert = 0
        edge_index = build_graph_edges(design)

        comp_net_pads: list[list[tuple[int, float, float]]] = []
        net_bbox: list[list[float]] = []
        if use_hpwl_potential:
            nets = design.get("nets", [])
            comp_net_pads = [[] for _ in range(len(components))]
            for net_idx, net in enumerate(nets):
                for pr in net.get("pads", []):
                    if not isinstance(pr, (list, tuple)) or len(pr) < 2:
                        continue
                    ci, pi = int(pr[0]), int(pr[1])
                    if 0 <= ci < len(components):
                        pads = components[ci].get("footprint", {}).get("pads", [])
                        if 0 <= pi < len(pads):
                            lp = pads[pi].get("local_pos", (0.0, 0.0))
                            comp_net_pads[ci].append((net_idx, float(lp[0]), float(lp[1])))
            net_bbox = [[float("inf"), float("-inf"), float("inf"), float("-inf"), 0.0] for _ in range(len(nets))]

        def _update_net_bbox(ci: int, pos_dict: dict) -> None:
            if not use_hpwl_potential or ci >= len(comp_net_pads):
                return
            px, py = float(pos_dict["position"][0]), float(pos_dict["position"][1])
            rot = float(pos_dict.get("rotation_deg", 0.0))
            for net_idx, lx, ly in comp_net_pads[ci]:
                nb = net_bbox[net_idx]
                rx, ry = _rotate_xy(lx, ly, rot)
                wx, wy = px + rx, py + ry
                if wx < nb[0]:
                    nb[0] = wx
                if wx > nb[1]:
                    nb[1] = wx
                if wy < nb[2]:
                    nb[2] = wy
                if wy > nb[3]:
                    nb[3] = wy
                nb[4] += 1.0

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
        placed_cells_by_side: set[tuple[bool, int]] = set()

        # Pre-place enclosure-locked parts before step 0 (matches PcbPlacementEnv.reset()).
        for li in locked_indices:
            lp = expert_positions[li] if li < len(expert_positions) else None
            if lp is None:
                continue
            progressive_positions[li] = lp
            placed_comp_indices.append(li)
            lxy = lp.get("position", [0.0, 0.0])
            lcx = max(0, min(W - 1, int((float(lxy[0]) - bounds["x"]) / res)))
            lcy = max(0, min(H - 1, int((float(lxy[1]) - bounds["y"]) / res)))
            placed_cells_by_side.add((bool(lp.get("bottom_layer", False)), lcy * W + lcx))
            _update_net_bbox(li, lp)

        for comp_idx in order:
            comp = components[comp_idx]
            ref_des = comp.get("ref_des", f"COMP_{comp_idx}")

            expert_pos = expert_positions[comp_idx] if comp_idx < len(expert_positions) else None
            if expert_pos is None:
                logger.debug("BC: %s/%s has no expert position; skipping", board_path_str, ref_des)
                continue

            expert_xy = expert_pos.get("position", [0.0, 0.0])
            ex, ey = float(expert_xy[0]), float(expert_xy[1])
            expert_rot_deg = float(expert_pos.get("rotation_deg", 0.0))
            expert_bot = bool(expert_pos.get("bottom_layer", False))
            expert_rot_idx = nearest_rotation_index(expert_rot_deg, n_rotations)

            cx = int((ex - bounds["x"]) / res)
            cy = int((ey - bounds["y"]) / res)
            cx = max(0, min(W - 1, cx))
            cy = max(0, min(H - 1, cy))
            expert_cell = cy * W + cx
            expert_action = encode_action(cy, cx, expert_rot_idx, H, W)

            try:
                action_mask = torch.from_numpy(
                    compute_action_mask(
                        step_design,
                        comp_idx,
                        H,
                        W,
                        res,
                        min_spacing,
                        n_rotations=n_rotations,
                        active_bottom_layer=expert_bot,
                        mask_geometry=mask_geometry,
                        semantics=semantics,
                        edge_clearance_mm=edge_clearance_mm,
                        enforce_keepouts=enforce_keepouts,
                        enforce_edge_parts=enforce_edge_parts,
                        edge_io_band_mm=edge_io_band_mm,
                        hv_creepage_mm=hv_creepage_mm,
                        enforce_parent_rings=enforce_parent_rings,
                        decap_ring_mm=decap_ring_mm,
                        crystal_ring_mm=crystal_ring_mm,
                        protection_ring_mm=protection_ring_mm,
                        diff_pair_ring_mm=diff_pair_ring_mm,
                    )
                )
            except Exception as exc:
                logger.debug("BC: compute_action_mask failed (%s); using occupancy mask", exc)
                action_mask = torch.ones(n_rotations * grid_cells)

            for side, cell_idx in placed_cells_by_side:
                if side == expert_bot and 0 <= cell_idx < grid_cells:
                    for r_idx in range(n_rotations):
                        action_mask[r_idx * grid_cells + cell_idx] = 0.0

            if (expert_bot, expert_cell) in placed_cells_by_side:
                n_skipped += 1
                progressive_positions[comp_idx] = expert_pos
                placed_comp_indices.append(comp_idx)
                placed_cells_by_side.add((expert_bot, expert_cell))
                _update_net_bbox(comp_idx, expert_pos)
                continue
            if action_mask[expert_action] < 0.5:
                action_mask[expert_action] = 1.0
                n_unmasked_expert += 1

            hpwl_map_t = None
            if use_hpwl_potential:
                hpwl_np = compute_action_hpwl_map(
                    bounds, H, W, res, n_rotations, action_mask.numpy(),
                    comp_net_pads[comp_idx], net_bbox,
                )
                hpwl_map_t = torch.from_numpy(hpwl_np).to(torch.float16)

            node_features = build_node_features(step_design, semantics=semantics)
            raw_pair = build_pair_features(step_design, comp_idx, placed_comp_indices, semantics=semantics)
            if raw_pair.shape[-1] == pair_dim:
                F_pair = raw_pair
            else:
                F_pair = torch.zeros((len(placed_comp_indices), pair_dim), dtype=torch.float32)
                if raw_pair.numel() > 0:
                    cols = min(pair_dim, raw_pair.shape[-1])
                    F_pair[:, :cols] = raw_pair[:, :cols]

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
            if hpwl_map_t is not None:
                obs["hpwl_map"] = hpwl_map_t
            steps.append({
                "obs": obs,
                "expert_action": expert_action,
                "H": H,
                "W": W,
                "n_rotations": n_rotations,
                "n_legal": int((action_mask > 0.5).sum().item()),
                "board_path": board_path_str,
                "aug_tag": aug_tag,
                "ref_des": ref_des,
            })
            progressive_positions[comp_idx] = expert_pos
            placed_comp_indices.append(comp_idx)
            placed_cells_by_side.add((expert_bot, expert_cell))
            _update_net_bbox(comp_idx, expert_pos)

        if (n_skipped or n_unmasked_expert) and aug_tag == "r0":
            logger.info(
                "BC: %s — %d steps kept (%d skipped as same-side cell collision, %d expert cells relaxed)",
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
# BC loss (exact NLL or spatially smoothed Gaussian cross-entropy)
# ---------------------------------------------------------------------------

def bc_loss(
    policy: nn.Module,
    step: dict,
    cfg: Any,
    encoder: nn.Module | None = None,
    use_spatial_smoothing: bool = True,
) -> torch.Tensor:
    """Compute BC cross-entropy loss for one step.

    When ``use_spatial_smoothing=True`` and ``cfg.spatial_label_sigma_cells > 0``,
    uses a normalized Gaussian target distribution over legal cells in a
    3-sigma window around the expert cell (at the expert's orientation).
    """
    from scpt.env.pcb_env import decode_action
    from scpt.utils import get_autocast_context

    obs = step["obs"]
    device = next(policy.parameters()).device
    precision = getattr(cfg, "precision", "fp32")
    expert_action_int = int(step["expert_action"])

    F_pair = obs["F_pair"].to(device=device)
    grid_xy = obs["grid_xy"].to(device=device)
    action_mask = obs["action_mask"].to(device=device)
    placed_xy = obs.get("placed_xy")
    if placed_xy is not None:
        placed_xy = placed_xy.to(device=device)
    hpwl_map = obs.get("hpwl_map")
    if hpwl_map is not None:
        hpwl_map = hpwl_map.to(device=device, dtype=torch.float32)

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

        logits = policy(
            z_star, Z_placed, F_pair, grid_xy, action_mask,
            placed_xy=placed_xy, hpwl_map=hpwl_map,
        )

    logits_f32 = logits.float()
    sigma = float(getattr(cfg, "spatial_label_sigma_cells", 0.0)) if use_spatial_smoothing else 0.0
    H = step.get("H")
    W = step.get("W")
    n_rot = step.get("n_rotations", 1)

    if sigma > 0.0 and H is not None and W is not None and H * W * n_rot == logits_f32.numel():
        ey, ex, erot, _ = decode_action(expert_action_int, H, W, n_rot)
        radius = max(1, int(math.ceil(3.0 * sigma)))
        r0 = max(0, ey - radius)
        r1 = min(H, ey + radius + 1)
        c0 = max(0, ex - radius)
        c1 = min(W, ex + radius + 1)

        log_probs = F.log_softmax(logits_f32, dim=-1)
        rot_offset = erot * (H * W)
        ys = torch.arange(r0, r1, device=device, dtype=torch.float32)
        xs = torch.arange(c0, c1, device=device, dtype=torch.float32)
        dy2 = (ys - float(ey)).pow(2).unsqueeze(1)
        dx2 = (xs - float(ex)).pow(2).unsqueeze(0)
        weights = torch.exp(-(dy2 + dx2) / (2.0 * sigma * sigma))  # (hr, wc)

        row_idx = torch.arange(r0, r1, device=device, dtype=torch.long).unsqueeze(1)
        col_idx = torch.arange(c0, c1, device=device, dtype=torch.long).unsqueeze(0)
        flat_idx = (rot_offset + row_idx * W + col_idx).reshape(-1)
        win_mask = (action_mask[flat_idx] > 0.5) & torch.isfinite(log_probs[flat_idx])
        win_w = torch.where(win_mask, weights.reshape(-1), torch.zeros_like(weights.reshape(-1)))
        w_sum = win_w.sum()
        if w_sum > 1e-8:
            win_w = win_w / w_sum
            safe_lp = torch.where(win_mask, log_probs[flat_idx], torch.zeros_like(win_w))
            return -(win_w * safe_lp).sum()

    expert_action = torch.tensor(expert_action_int, dtype=torch.long, device=device)
    return F.cross_entropy(logits_f32.unsqueeze(0), expert_action.unsqueeze(0))


# ---------------------------------------------------------------------------
# Main pretraining function
# ---------------------------------------------------------------------------

def uniform_bc_loss(dataset: BCDataset) -> float:
    """Mean ln(#legal cells): the BC loss of a uniform-random policy."""
    steps = dataset.all_steps()
    vals = [math.log(max(1, s["n_legal"])) for s in steps if "n_legal" in s]
    return sum(vals) / len(vals) if vals else float("nan")


def _sample_epoch_steps(
    steps: list[dict],
    max_per_board: int | None,
) -> list[dict]:
    """Return shuffled epoch step list, optionally balanced per board."""
    if not max_per_board or max_per_board <= 0:
        perm = torch.randperm(len(steps)).tolist()
        return [steps[i] for i in perm]

    by_board: dict[str, list[dict]] = {}
    for s in steps:
        by_board.setdefault(str(s.get("board_path", "<board>")), []).append(s)

    selected: list[dict] = []
    for board_steps in by_board.values():
        k = min(len(board_steps), int(max_per_board))
        perm = torch.randperm(len(board_steps)).tolist()[:k]
        selected.extend(board_steps[i] for i in perm)

    perm_all = torch.randperm(len(selected)).tolist()
    return [selected[i] for i in perm_all]


def bc_pretrain(
    policy: nn.Module,
    dataset: BCDataset,
    cfg: Any,
    encoder: nn.Module | None = None,
    val_dataset: BCDataset | None = None,
) -> list[float]:
    """Train the policy (and optional encoder) to imitate expert placements.

    Uses AdamW with optional ``weight_decay``, spatial Gaussian label smoothing
    (``spatial_label_sigma_cells``), balanced per-board sampling
    (``max_steps_per_board_per_epoch``), and validation-loss early stopping
    (``patience``) when ``val_dataset`` is supplied.

    Returns:
        Per-epoch mean training loss.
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
    weight_decay = float(getattr(cfg, "weight_decay", 0.0))
    optimizer = optim.AdamW(params, lr=cfg.lr, weight_decay=weight_decay)
    policy.train()
    bc_batch_size = getattr(cfg, "bc_batch_size", 32)
    max_per_board = getattr(cfg, "max_steps_per_board_per_epoch", None)
    patience_raw = getattr(cfg, "patience", None)
    patience = int(patience_raw) if patience_raw is not None else None
    device = next(policy.parameters()).device

    from scpt.utils import resolve_amp_dtype
    amp_dtype = resolve_amp_dtype(device, getattr(cfg, "precision", "fp32"))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    has_val = val_dataset is not None and len(val_dataset.all_steps()) > 0
    val_baseline = uniform_bc_loss(val_dataset) if has_val else None
    best_val_loss = float("inf")
    best_policy_sd: dict[str, torch.Tensor] | None = None
    best_encoder_sd: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(cfg.epochs):
        policy.train()
        if encoder is not None:
            encoder.train()
        epoch_loss = 0.0
        n = 0
        epoch_steps = _sample_epoch_steps(steps, max_per_board)

        for batch_start in range(0, len(epoch_steps), bc_batch_size):
            batch_steps = epoch_steps[batch_start:batch_start + bc_batch_size]
            optimizer.zero_grad()
            batch_loss = torch.tensor(0.0, device=device)
            for step in batch_steps:
                loss = bc_loss(policy, step, cfg, encoder=encoder, use_spatial_smoothing=True)
                scaler.scale(loss / len(batch_steps)).backward()
                batch_loss = batch_loss + loss.detach()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += batch_loss.item()
            n += len(batch_steps)

        avg = epoch_loss / n if n > 0 else 0.0
        history.append(avg)

        if has_val:
            val_loss = eval_bc_loss(policy, val_dataset, cfg, encoder=encoder)
            improved = val_loss < best_val_loss - 1e-4
            if improved:
                best_val_loss = val_loss
                best_policy_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                if encoder is not None:
                    best_encoder_sd = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            logger.info(
                "BC epoch %d/%d: train_loss=%.4f | val_loss=%.4f (uniform %.4f)%s",
                epoch + 1, cfg.epochs, avg, val_loss, val_baseline or float("nan"),
                " ★" if improved else "",
            )
            if patience is not None and no_improve >= patience:
                logger.info(
                    "BC early stopping at epoch %d/%d (best val_loss=%.4f)",
                    epoch + 1, cfg.epochs, best_val_loss,
                )
                break
        else:
            logger.info(
                "BC epoch %d/%d: train_loss=%.4f (uniform baseline %.4f)",
                epoch + 1, cfg.epochs, avg, baseline,
            )

    if best_policy_sd is not None:
        policy.load_state_dict({k: v.to(device=device) for k, v in best_policy_sd.items()})
        if encoder is not None and best_encoder_sd is not None:
            encoder.load_state_dict({k: v.to(device=device) for k, v in best_encoder_sd.items()})
        logger.info("Restored best BC validation weights (val_loss=%.4f)", best_val_loss)

    return history


def eval_bc_loss(
    policy: nn.Module,
    dataset: BCDataset,
    cfg: Any,
    encoder: nn.Module | None = None,
) -> float:
    """Evaluate exact (unsmoothed) BC NLL loss on the dataset (no gradient)."""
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
            total += bc_loss(
                policy, step, cfg, encoder=encoder, use_spatial_smoothing=False
            ).item()
    policy.train(was_training)
    if encoder is not None:
        encoder.train(encoder_was_training)
    return total / len(steps)
