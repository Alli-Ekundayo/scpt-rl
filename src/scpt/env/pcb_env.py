"""Gymnasium env for SCPT-RL placement.

Wraps the `pcb_parser` Rust wheel (PyO3) to provide:
- `reset()` / `step(action)` / `action_mask` per Gymnasium API
- Rotation-aware Minkowski-sum action masking (prevents component overlap)
- Normalized Tier 0/1/2 cost computation via pcb_parser primitives
- Action space: Discrete(n_rotations * H * W) — flat (rotation, y, x) index
- Completed-episode metrics (final HPWL, expert HPWL ratio, true overlap mm²)

The design state lives in Python as a dict (parsed from the JSON returned by
pcb_parser.load_kicad_pcb). Each step mutates the placement in the dict and
re-serializes to JSON for geometry calls.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import pcb_parser


# ---------------------------------------------------------------------------
# Action encoding / decoding helpers (shared by env, BC, eval, bake, viz)
# ---------------------------------------------------------------------------

def rotation_angles(n_rotations: int) -> tuple[float, ...]:
    """Return allowed discrete rotation angles in degrees (e.g. (0, 90, 180, 270))."""
    r = max(1, int(n_rotations))
    if r == 1:
        return (0.0,)
    step = 360.0 / float(r)
    return tuple(i * step for i in range(r))


def encode_action(cell_y: int, cell_x: int, rot_idx: int, H: int, W: int) -> int:
    """Encode (cell_y, cell_x, rot_idx) into a flat action index."""
    return int(rot_idx) * (H * W) + int(cell_y) * W + int(cell_x)


def decode_action(action: int, H: int, W: int, n_rotations: int = 1) -> tuple[int, int, int, float]:
    """Decode a flat action index into ``(cell_y, cell_x, rot_idx, rotation_deg)``."""
    n_cells = H * W
    r = max(1, int(n_rotations))
    if r <= 1:
        rot_idx = 0
        cell_idx = int(action)
    else:
        rot_idx = int(action) // n_cells
        cell_idx = int(action) % n_cells
    cell_y = cell_idx // W
    cell_x = cell_idx % W
    rot_deg = float(rot_idx) * (360.0 / float(r)) if r > 1 else 0.0
    return cell_y, cell_x, rot_idx, rot_deg


def nearest_rotation_index(rotation_deg: float, n_rotations: int) -> int:
    """Snap a continuous orientation (degrees) to the nearest discrete rotation index."""
    r = max(1, int(n_rotations))
    if r <= 1:
        return 0
    step = 360.0 / float(r)
    return int(round((float(rotation_deg) % 360.0) / step)) % r


# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------

@dataclass
class EnvConfig:
    """Hyperparameters that don't change per-episode."""
    grid_resolution_mm: float = 0.5
    min_spacing_mm: float = 0.2
    expert_cut_cost: float = 1.0
    # Number of discrete orientations in the action space:
    # 1 = fixed 0 deg (legacy), 4 = {0, 90, 180, 270} deg.
    n_rotations: int = 1
    # Penalty applied when the mask leaves 0 legal cells (episode terminates).
    # Kept O(15) rather than 100 so rare deadlocks stay commensurate with
    # episode returns (-2 to -50) instead of injecting 1000x MSE outliers into
    # the reward critic.
    infeasible_penalty: float = 15.0
    w_orient: float = 1.0
    w_decap: float = 1.0
    w_therm: float = 1.0
    w_sym: float = 1.0
    decap_radius_mm: float = 2.0
    max_components: int = 10_000
    # Reward shaping weight for the centroid-spread penalty.
    # c_spread is in [0, 1] (0 = perfectly spread, 1 = point-mass).
    # A weight of 0.1 adds a term of at most 0.1 to the magnitude of the
    # per-step reward (which itself is O(-1) from HPWL / board_diag).
    spread_shaping_weight: float = 0.1


# ---------------------------------------------------------------------------
# Footprint geometry & rotation-aware Minkowski-sum action mask
# ---------------------------------------------------------------------------

def _mask_margin_cells(min_spacing_mm: float, res: float) -> int:
    """Grid-cell padding derived from `min_spacing_mm`.

    Uses `floor(min_spacing_mm / res)` instead of `max(1, ceil(...))`: when
    `min_spacing_mm < res` (e.g. 0.2 mm on a 0.5 mm grid), forcing a 1-cell
    margin adds +1.0 mm to every footprint's width and height, inflating small
    passives by >10x and making dense boards like Blixten infeasible. Sub-cell
    spacing is enforced continuously via the Lagrangian `c_clearance` cost.
    """
    return max(0, int(math.floor(min_spacing_mm / max(res, 1e-6))))


def _rotate_xy(x: float, y: float, rot_deg: float) -> tuple[float, float]:
    """Rotate (x, y) by `rot_deg` around the origin (matches rust geometry.rs)."""
    if rot_deg == 0.0:
        return x, y
    rad = math.radians(rot_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return x * c - y * s, x * s + y * c


def _get_component_local_aabb(
    comp: dict,
    rot_deg: float,
    res: float,
) -> tuple[float, float, float, float]:
    """Signed local AABB ``(min_x, min_y, max_x, max_y)`` in mm after rotation.

    Assumes ``footprint.courtyard.points`` and ``footprint.pads[*].local_pos``
    are in local footprint coordinates (as guaranteed by ``pcb_parser``).

    Tries:
    1. Courtyard polygon vertices rotated by ``rot_deg``.
    2. Pad local positions rotated by ``rot_deg`` expanded by 0.25 mm radius.
    3. Conservative fallback of ``[-res, +res]`` (1 grid cell half-extent).
    """
    courtyard_pts = comp.get("footprint", {}).get("courtyard", {}).get("points", [])
    if courtyard_pts:
        rxs: list[float] = []
        rys: list[float] = []
        for pt in courtyard_pts:
            rx, ry = _rotate_xy(float(pt[0]), float(pt[1]), rot_deg)
            rxs.append(rx)
            rys.append(ry)
        return min(rxs), min(rys), max(rxs), max(rys)

    pads = comp.get("footprint", {}).get("pads", [])
    pxs: list[float] = []
    pys: list[float] = []
    for p in pads:
        if "local_pos" in p:
            rx, ry = _rotate_xy(float(p["local_pos"][0]), float(p["local_pos"][1]), rot_deg)
            pxs.append(rx)
            pys.append(ry)
    if pxs and pys:
        pad_half = 0.25
        return min(pxs) - pad_half, min(pys) - pad_half, max(pxs) + pad_half, max(pys) + pad_half

    fallback = max(float(res), 0.5)
    return -fallback, -fallback, fallback, fallback


def _get_component_half_extents(
    comp: dict,
    res: float,
    margin_cells: int,
    rot_deg: float = 0.0,
) -> tuple[int, int]:
    """Derive half-width and half-height (in grid cells) for a component footprint.

    Retained for boundary calculations and unit-test compatibility.
    """
    min_x, min_y, max_x, max_y = _get_component_local_aabb(comp, rot_deg, res)
    span_w = max_x - min_x
    span_h = max_y - min_y
    half_w = int(math.floor(span_w / (2.0 * max(res, 1e-6)))) + margin_cells
    half_h = int(math.floor(span_h / (2.0 * max(res, 1e-6)))) + margin_cells
    return half_w, half_h


def compute_action_mask(
    design: dict,
    active_comp_idx: int,
    H: int,
    W: int,
    res: float,
    min_spacing_mm: float,
    n_rotations: int = 1,
) -> np.ndarray:
    """Rotation-aware Minkowski-sum overlap + board-boundary mask (1 = legal).

    Returns a flat float32 array of shape ``(n_rotations * H * W,)`` indexed as
    ``rot_idx * (H * W) + row * W + col``.

    For each candidate rotation ``rot_deg`` of the active component ``A``:
    1. **Board boundary guard:** masks cells whose centre would push ``A``'s
       rotated AABB past any board edge (clamped on tiny fixtures so at least
       one cell along each axis remains legal).
    2. **Minkowski-sum overlap guard:** for each already-placed component ``B``
       (at its actual placed position and orientation), masks every cell centre
       ``(x_c, y_r)`` where ``A``'s rotated AABB placed at ``(x_c, y_r)`` would
       overlap ``B``'s rotated world AABB (expanded once by ``margin_mm``).
       Because ``A``'s own signed local AABB is folded in, two bodies cannot
       overlap on any legal cell, even for asymmetric or rotated footprints.

    Pure function of the design dict so the env and BC pretraining share it.
    """
    n_rot = max(1, int(n_rotations))
    angles = rotation_angles(n_rot)
    mask_3d = np.ones((n_rot, H, W), dtype=np.float32)

    margin_cells = _mask_margin_cells(min_spacing_mm, res)
    margin_mm = margin_cells * res
    board_bounds = design["board"]["bounds"]
    bx = float(board_bounds["x"])
    by = float(board_bounds["y"])
    bw = float(board_bounds["w"])
    bh = float(board_bounds["h"])
    eps = 1e-9

    components = design["components"]
    active_comp = components[active_comp_idx]
    active_aabbs = [_get_component_local_aabb(active_comp, deg, res) for deg in angles]

    # Guard 1: active component's own rotated footprint vs. board boundary.
    for r_idx, (a_min_x, a_min_y, a_max_x, a_max_y) in enumerate(active_aabbs):
        # Cell c has centre bx + (c + 0.5) * res.
        # Need bx + (c + 0.5)*res + a_min_x >= bx + margin_mm  and
        #      bx + (c + 0.5)*res + a_max_x <= bx + bw - margin_mm.
        c_left = max(0, int(math.ceil((-a_min_x + margin_mm - eps) / res - 0.5)))
        c_right_excl = min(W, int(math.floor((bw - a_max_x - margin_mm + eps) / res - 0.5)) + 1)
        r_top = max(0, int(math.ceil((-a_min_y + margin_mm - eps) / res - 0.5)))
        r_bot_excl = min(H, int(math.floor((bh - a_max_y - margin_mm + eps) / res - 0.5)) + 1)

        # On diminutive boards / test fixtures, clamp so the active component
        # is never 100% locked out purely by board-edge exclusion.
        if c_left >= c_right_excl:
            mid_c = W // 2
            c_left, c_right_excl = mid_c, min(W, mid_c + 1)
        if r_top >= r_bot_excl:
            mid_r = H // 2
            r_top, r_bot_excl = mid_r, min(H, mid_r + 1)

        if r_top > 0:
            mask_3d[r_idx, :r_top, :] = 0.0
        if r_bot_excl < H:
            mask_3d[r_idx, r_bot_excl:, :] = 0.0
        if c_left > 0:
            mask_3d[r_idx, :, :c_left] = 0.0
        if c_right_excl < W:
            mask_3d[r_idx, :, c_right_excl:] = 0.0

    # Guard 2: Minkowski sum against every already-placed component.
    positions = design["placement"]["positions"]
    for i, p in enumerate(positions):
        if p is None or i == active_comp_idx:
            continue
        pos = p["position"]
        px, py = float(pos[0]), float(pos[1])
        p_rot = float(p.get("rotation_deg", 0.0))
        b_min_x, b_min_y, b_max_x, b_max_y = _get_component_local_aabb(components[i], p_rot, res)
        world_bx0 = px + b_min_x
        world_bx1 = px + b_max_x
        world_by0 = py + b_min_y
        world_by1 = py + b_max_y

        # Exact centre cell of placed component (always blocked even for zero-area dummies).
        cx = int((px - bx) / res)
        cy = int((py - by) / res)

        for r_idx, (a_min_x, a_min_y, a_max_x, a_max_y) in enumerate(active_aabbs):
            # Overlap occurs iff x_lo < x_c < x_hi and y_lo < y_r < y_hi.
            x_lo = world_bx0 - a_max_x - margin_mm
            x_hi = world_bx1 - a_min_x + margin_mm
            y_lo = world_by0 - a_max_y - margin_mm
            y_hi = world_by1 - a_min_y + margin_mm

            c_min = max(0, int(math.floor((x_lo - bx + eps) / res - 0.5)) + 1)
            c_max = min(W, int(math.ceil((x_hi - bx - eps) / res - 0.5)))
            r_min = max(0, int(math.floor((y_lo - by + eps) / res - 0.5)) + 1)
            r_max = min(H, int(math.ceil((y_hi - by - eps) / res - 0.5)))

            if r_min < r_max and c_min < c_max:
                mask_3d[r_idx, r_min:r_max, c_min:c_max] = 0.0
            if 0 <= cy < H and 0 <= cx < W:
                mask_3d[r_idx, cy, cx] = 0.0

    return mask_3d.ravel()


@dataclass
class _EnvState:
    """Mutable per-episode state."""
    design_json: str
    design: dict
    H: int
    W: int
    placement_order: list[int]
    step_idx: int = 0
    placed_count: int = 0


class PcbPlacementEnv(gym.Env):
    """Gymnasium env for SCPT-RL placement.

    Action space: ``Discrete(n_rotations * H * W)`` — flat ``(rot_idx, y, x)`` index.
    Observation: dict with keys ``action_mask``, ``grid_xy``, ``placed_comp_indices``.
    """
    metadata = {"render_modes": []}

    def __init__(self, board_path: str | Path, cfg: EnvConfig | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.board_path = str(board_path)
        self.n_rotations = max(1, int(self.cfg.n_rotations))

        # Initial parse (contains the human expert's placement).
        self._initial_json = pcb_parser.load_kicad_pcb(self.board_path)
        initial = json.loads(self._initial_json)

        # Compute grid dims from board bounds.
        bounds = initial["board"]["bounds"]
        if bounds["w"] <= 0.0 or bounds["h"] <= 0.0:
            outline_pts = initial.get("board", {}).get("outline", {}).get("points", [])
            if len(outline_pts) >= 2:
                xs = [p[0] for p in outline_pts]
                ys = [p[1] for p in outline_pts]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                if max_x > min_x and max_y > min_y:
                    bounds = {"x": min_x, "y": min_y, "w": max_x - min_x, "h": max_y - min_y}
                    initial["board"]["bounds"] = bounds
                    self._initial_json = json.dumps(initial)

        self.board_bounds = dict(bounds)
        self.board_area = float(bounds["w"]) * float(bounds["h"])
        self.board_diag = math.sqrt(float(bounds["w"]) ** 2 + float(bounds["h"]) ** 2)
        self.W = max(1, int(bounds["w"] / self.cfg.grid_resolution_mm))
        self.H = max(1, int(bounds["h"] / self.cfg.grid_resolution_mm))

        # Expert baselines on the parsed board (using the expert's real positions + rotations).
        self.expert_hpwl_mm = float(pcb_parser.hpwl(self._initial_json))
        self.expert_overlap_mm2 = float(pcb_parser.clearance_cost(self._initial_json, 0.0))

        n_actions = self.n_rotations * self.H * self.W
        self.action_space = gym.spaces.Discrete(n_actions)

        # Observation space: dict of flat arrays sized per grid.
        self.observation_space = gym.spaces.Dict({
            "action_mask": gym.spaces.Box(0.0, 1.0, shape=(n_actions,), dtype=np.float32),
            "grid_xy": gym.spaces.Box(-1e6, 1e6, shape=(self.H * self.W, 2), dtype=np.float32),
            "placed_comp_indices": gym.spaces.Box(0, self.cfg.max_components, shape=(self.cfg.max_components,), dtype=np.int64),
        })

        # Pre-compute static grid coordinates (don't change across episodes).
        cs = bounds["x"] + (np.arange(self.W) + 0.5) * self.cfg.grid_resolution_mm
        rs = bounds["y"] + (np.arange(self.H) + 0.5) * self.cfg.grid_resolution_mm
        xx, yy = np.meshgrid(cs, rs)
        self._grid_xy = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)

        self.state: _EnvState | None = None

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # Reload fresh JSON and clear expert positions so each episode starts
        # with an unplaced board (no expert-position leakage into masks/costs/encoder).
        design = json.loads(self._initial_json)
        n_comps = len(design.get("components", []))
        design["placement"]["positions"] = [None] * n_comps
        design_json = json.dumps(design)
        placement_order = design["placement"]["placement_order"]
        self.state = _EnvState(
            design_json=design_json,
            design=design,
            H=self.H,
            W=self.W,
            placement_order=placement_order,
            step_idx=0,
            placed_count=0,
        )
        return self._build_obs(), {}

    def step(self, action: int):
        if self.state is None:
            raise RuntimeError("step() called before reset()")
        st = self.state

        # Action is flat (rot_idx, cell_y, cell_x) index. Convert to world coords + orientation.
        cell_y, cell_x, _rot_idx, rotation_deg = decode_action(
            int(action), st.H, st.W, self.n_rotations
        )
        bounds = st.design["board"]["bounds"]
        x = bounds["x"] + (cell_x + 0.5) * self.cfg.grid_resolution_mm
        y = bounds["y"] + (cell_y + 0.5) * self.cfg.grid_resolution_mm

        # Active component for this step.
        if st.step_idx >= len(st.placement_order):
            # Already all placed — treat as no-op with zero reward
            return self._build_obs(), 0.0, True, False, {"costs": {}, "done_reason": "already_done"}

        active_idx = st.placement_order[st.step_idx]
        active_ref_des = st.design["components"][active_idx]["ref_des"]

        # Apply placement by mutating the design dict.
        st.design["placement"]["positions"][active_idx] = {
            "component_idx": active_idx,
            "position": [x, y],
            "rotation_deg": rotation_deg,
            "bottom_layer": False,
        }
        st.placed_count += 1
        st.step_idx += 1

        # Re-serialize for Rust geometry calls.
        st.design_json = json.dumps(st.design)

        # Compute normalized costs.
        costs = self._compute_costs(active_ref_des, bounds)

        # Check infeasibility for next step.
        next_active_idx = (
            st.placement_order[st.step_idx] if st.step_idx < len(st.placement_order) else None
        )
        if next_active_idx is not None:
            next_ref_des = st.design["components"][next_active_idx]["ref_des"]
            mask = self._compute_mask(next_ref_des)
            if mask.sum() == 0:
                costs["c_infeasible"] = self.cfg.infeasible_penalty
                ep_metrics = self._compute_episode_metrics(infeasible=True)
                return self._build_obs(), -self.cfg.infeasible_penalty, True, False, {
                    "costs": costs,
                    "infeasible": True,
                    "episode_metrics": ep_metrics,
                }

        # Reward signal:
        # c_hpwl is already normalized by board_diag in _compute_costs(), so
        # both the reward critic and the c_hpwl constraint critic share the
        # same O(0.1–1) per-step dimensionless scale across all board sizes.
        reward = (
            -costs.get("c_hpwl", 0.0)
            - self.cfg.spread_shaping_weight * costs.get("c_spread", 0.0)
        )

        terminated = st.placed_count == len(st.placement_order)
        info: dict = {"costs": costs}
        if terminated:
            info["episode_metrics"] = self._compute_episode_metrics(infeasible=False)
        return self._build_obs(), reward, terminated, False, info

    def current_design(self) -> dict:
        if self.state is None:
            raise RuntimeError("current_design() called before reset()")
        return self.state.design

    def current_active_index(self) -> int | None:
        if self.state is None:
            raise RuntimeError("current_active_index() called before reset()")
        if self.state.step_idx >= len(self.state.placement_order):
            return None
        return self.state.placement_order[self.state.step_idx]

    def current_placed_indices(self) -> list[int]:
        if self.state is None:
            raise RuntimeError("current_placed_indices() called before reset()")
        return list(self.state.placement_order[: self.state.step_idx])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _compute_episode_metrics(self, infeasible: bool) -> dict:
        """Compute full-board episode quality metrics at episode end."""
        st = self.state
        final_hpwl_mm = float(pcb_parser.hpwl(st.design_json))
        final_overlap_mm2 = float(pcb_parser.clearance_cost(st.design_json, 0.0))
        final_clearance_mm2 = float(pcb_parser.clearance_cost(st.design_json, self.cfg.min_spacing_mm))
        hpwl_ratio = (
            final_hpwl_mm / self.expert_hpwl_mm
            if self.expert_hpwl_mm > 1e-6
            else None
        )
        n_total = len(st.placement_order)
        return {
            "final_hpwl_mm": final_hpwl_mm,
            "expert_hpwl_mm": self.expert_hpwl_mm,
            "hpwl_ratio": hpwl_ratio,
            "final_overlap_mm2": final_overlap_mm2,
            "expert_overlap_mm2": self.expert_overlap_mm2,
            "final_clearance_mm2": final_clearance_mm2,
            "board_area_mm2": self.board_area,
            "placed_count": st.placed_count,
            "total_components": n_total,
            "placed_fraction": st.placed_count / max(n_total, 1),
            "infeasible": bool(infeasible),
        }

    def _compute_costs(self, moved_ref_des: str, bounds: dict | None = None) -> dict[str, float]:
        """Call pcb_parser primitives for the current design state.

        Normalisation
        -------------
        * ``c_clearance``: raw output of ``clearance_cost`` (mm²) divided by
          ``board_area`` → dimensionless overlap fraction per step.
        * ``c_hpwl``: incremental HPWL (mm) divided by ``board_diag`` →
          dimensionless per-step wirelength in board-diagonal units, matching
          the reward scale so the constraint critic and per-step budget are
          comparable across boards of any size.
        * ``c_spread``: ``max(0, 1 - (std_x + std_y) / board_diag)`` in [0, 1],
          used as reward shaping (not a Lagrangian constraint).
        """
        if bounds is None:
            bounds = self.state.design["board"]["bounds"]
        board_area = bounds["w"] * bounds["h"]
        board_diag = math.sqrt(bounds["w"] ** 2 + bounds["h"] ** 2)
        raw_clearance = pcb_parser.clearance_cost(
            self.state.design_json, self.cfg.min_spacing_mm
        )
        raw_hpwl_inc = pcb_parser.hpwl_incremental(
            self.state.design_json, moved_ref_des
        )

        # Centroid spread: std of placed component x- and y-positions,
        # normalised by the board diagonal so it is in [0, 1].
        placed_positions = [
            p["position"]
            for p in self.state.design["placement"]["positions"]
            if p is not None
        ]
        if len(placed_positions) >= 2:
            xs = [p[0] for p in placed_positions]
            ys = [p[1] for p in placed_positions]
            spread = (
                float(np.std(xs)) + float(np.std(ys))
            ) / max(board_diag, 1.0)
            c_spread = max(0.0, 1.0 - spread)
        else:
            c_spread = 0.0

        return {
            # Dimensionless: overlap_area_mm2 / board_area_mm2.
            "c_clearance": raw_clearance / max(board_area, 1.0),
            # Dimensionless: incremental HPWL (mm) / board diagonal (mm).
            "c_hpwl": raw_hpwl_inc / max(board_diag, 1.0),
            # v1: partition cut not exposed yet — always 0.0.
            "c_partition": 0.0,
            "b_partition": 1.15 * self.cfg.expert_cut_cost,
            # Centroid clustering penalty: 0 = spread, 1 = all at one point.
            "c_spread": c_spread,
            # v1: Tier 2 sub-scores not exposed yet via PyO3 — use 0.
            "r_tier2": 0.0,
        }

    def _compute_mask(self, active_ref_des: str) -> np.ndarray:
        """Rotation-aware overlap + clearance mask over the placement grid.

        Thin wrapper around :func:`compute_action_mask` (shared with BC
        pretraining so expert supervision uses the exact same action space).
        """
        active_order_idx = (
            self.state.step_idx
            if self.state.step_idx < len(self.state.placement_order)
            else 0
        )
        active_comp_idx = self.state.placement_order[active_order_idx]
        n_rot = getattr(self, "n_rotations", max(1, int(getattr(self.cfg, "n_rotations", 1))))
        return compute_action_mask(
            self.state.design,
            active_comp_idx,
            self.H,
            self.W,
            self.cfg.grid_resolution_mm,
            self.cfg.min_spacing_mm,
            n_rotations=n_rot,
        )

    def _build_obs(self) -> dict[str, np.ndarray]:
        st = self.state
        # Placed component indices.
        placed = []
        for i, p in enumerate(st.design["placement"]["positions"]):
            if p is not None:
                placed.append(i)
        max_components = self.cfg.max_components
        placed_arr = np.zeros(max_components, dtype=np.int64)
        for j, idx in enumerate(placed):
            if j >= max_components:
                break
            placed_arr[j] = idx

        # Action mask for the next active component (or all-zero if done).
        if st.step_idx < len(st.placement_order):
            next_idx = st.placement_order[st.step_idx]
            next_ref_des = st.design["components"][next_idx]["ref_des"]
            action_mask = self._compute_mask(next_ref_des)
        else:
            action_mask = np.zeros(self.n_rotations * self.H * self.W, dtype=np.float32)

        return {
            "action_mask": action_mask,
            "grid_xy": self._grid_xy.copy(),
            "placed_comp_indices": placed_arr,
        }
