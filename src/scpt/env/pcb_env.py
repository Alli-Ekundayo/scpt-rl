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
    # Optional cap on H * W grid cells; when set, large boards automatically
    # coarsen grid resolution to sqrt(board_area / max_grid_cells) so the
    # action space stays tractable (None = fixed grid_resolution_mm).
    max_grid_cells: int | None = None
    min_spacing_mm: float = 0.2
    expert_cut_cost: float = 1.0
    # Number of discrete orientations in the action space:
    # 1 = fixed 0 deg (legacy), 4 = {0, 90, 180, 270} deg.
    n_rotations: int = 1
    # Collision envelope used for the hard Minkowski-sum action mask:
    # - "pad_hull": physical copper/pad envelope (prevents real copper overlap
    #   while keeping dense boards like Blixten feasible; courtyard spacing is
    #   enforced softly via Lagrangian c_clearance).
    # - "courtyard": strict IPC courtyard AABB (legacy v2 behavior).
    mask_geometry: str = "pad_hull"
    # Filter non-electrical footprints (0-pad silkscreen logos and Vias:*
    # stitching-via footprints) from placement_order when electrical components exist.
    filter_non_components: bool = True
    # Normalize per-step telescoping partial-HPWL delta by each board's own
    # expert mean step HPWL (expert_hpwl_mm / N_placeable) so expert = 1.0
    # across all board sizes and c_hpwl budgets bind uniformly.
    normalize_hpwl_by_expert: bool = True
    # Measure c_clearance as excess courtyard-spacing area above 1.1x the
    # expert layout's own courtyard density (0 excess on clean boards; avoids
    # penalising irreducible human courtyard overlap on ultra-dense boards).
    clearance_excess_over_expert: bool = True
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
    # per-step reward (which itself is O(-1) from normalized c_hpwl).
    spread_shaping_weight: float = 0.1


# ---------------------------------------------------------------------------
# Footprint geometry & rotation-aware Minkowski-sum action mask
# ---------------------------------------------------------------------------

def is_non_component_footprint(comp: dict) -> bool:
    """Return True for non-electrical graphic logos and routing stitching-via footprints."""
    pads = comp.get("footprint", {}).get("pads", [])
    if not pads:
        return True
    fp_name = (comp.get("footprint_name") or "").strip().lower()
    if fp_name.startswith("vias:") or fp_name.startswith("via:"):
        return True
    ref_base = str(comp.get("ref_des", "")).split("#", 1)[0].strip().lower()
    if len(pads) == 1 and (ref_base in ("gnd-via", "via") or ref_base.startswith("gnd-via")):
        return True
    return False


def filter_placeable_order(design: dict, filter_non_components: bool = True) -> list[int]:
    """Return placement_order with optional removal of logos and stitching vias.

    Falls back to the full placement_order if filtering would remove every
    component (e.g. synthetic padless unit-test fixtures).
    """
    components = design.get("components", [])
    order = list(design.get("placement", {}).get("placement_order") or range(len(components)))
    if not filter_non_components or not components:
        return order
    kept = [
        idx for idx in order
        if 0 <= idx < len(components) and not is_non_component_footprint(components[idx])
    ]
    return kept if kept else order


def effective_grid_resolution(
    bounds: dict,
    base_res_mm: float,
    max_grid_cells: int | None = None,
) -> float:
    """Return effective grid spacing in mm, optionally coarsened to cap H * W."""
    res = max(float(base_res_mm), 1e-3)
    if max_grid_cells is None or max_grid_cells <= 0:
        return res
    w = max(float(bounds.get("w", 0.0)), res)
    h = max(float(bounds.get("h", 0.0)), res)
    area = w * h
    if (w / res) * (h / res) <= float(max_grid_cells):
        return res
    # Round up to nearest 0.05 mm so grid dimensions stay clean and <= max_grid_cells.
    raw = math.sqrt(area / float(max_grid_cells))
    return max(res, math.ceil(raw * 20.0) / 20.0)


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
    """Rotate (x, y) by `rot_deg` around the origin in KiCad's PCB convention
    (+x right, +y down, positive angles counter-clockwise on screen; matches rust geometry.rs)."""
    if rot_deg == 0.0:
        return x, y
    rad = math.radians(-rot_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return x * c - y * s, x * s + y * c


def _pad_inscribed_radius(pad: dict) -> float:
    """Isotropic pad half-extent (mm) matching rust `pad_hull_aabb`."""
    sz = pad.get("size")
    if isinstance(sz, (list, tuple)) and len(sz) >= 2:
        sw, sh = float(sz[0]), float(sz[1])
        if sw > 0.0 and sh > 0.0:
            return max(0.15, min(0.40, 0.5 * min(sw, sh)))
    return 0.20


def _get_component_body_aabb(
    comp: dict,
    rot_deg: float,
    res: float,
    mask_geometry: str = "pad_hull",
) -> tuple[float, float, float, float]:
    """Signed local AABB ``(min_x, min_y, max_x, max_y)`` in mm for the hard mask.

    When ``mask_geometry == "pad_hull"`` (v3 default):
      1. Rotated pad centers expanded by isotropic inscribed radius (matches Rust
         ``pad_overlap_cost``).
      2. Courtyard polygon vertices rotated by ``rot_deg`` (for padless fixtures).
      3. Conservative fallback of ``[-res, +res]``.

    When ``mask_geometry == "courtyard"`` (legacy v2):
      Delegates to :func:`_get_component_local_aabb`.
    """
    if mask_geometry == "courtyard":
        return _get_component_local_aabb(comp, rot_deg, res)

    pads = comp.get("footprint", {}).get("pads", [])
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    found_pad = False
    for p in pads:
        if "local_pos" in p:
            rx, ry = _rotate_xy(float(p["local_pos"][0]), float(p["local_pos"][1]), rot_deg)
            r = _pad_inscribed_radius(p)
            if rx - r < min_x:
                min_x = rx - r
            if rx + r > max_x:
                max_x = rx + r
            if ry - r < min_y:
                min_y = ry - r
            if ry + r > max_y:
                max_y = ry + r
            found_pad = True
    if found_pad:
        return min_x, min_y, max_x, max_y

    return _get_component_local_aabb(comp, rot_deg, res)


def _get_component_local_aabb(
    comp: dict,
    rot_deg: float,
    res: float,
) -> tuple[float, float, float, float]:
    """Signed local courtyard AABB ``(min_x, min_y, max_x, max_y)`` in mm after rotation.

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
    mask_geometry: str = "pad_hull",
) -> tuple[int, int]:
    """Derive half-width and half-height (in grid cells) for a component footprint.

    Retained for boundary calculations and unit-test compatibility.
    """
    min_x, min_y, max_x, max_y = _get_component_body_aabb(comp, rot_deg, res, mask_geometry=mask_geometry)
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
    active_bottom_layer: bool | None = None,
    mask_geometry: str = "pad_hull",
) -> np.ndarray:
    """Rotation- and layer-aware Minkowski-sum overlap + board-boundary mask (1 = legal).

    Returns a flat float32 array of shape ``(n_rotations * H * W,)`` indexed as
    ``rot_idx * (H * W) + row * W + col``.

    For each candidate rotation ``rot_deg`` of the active component ``A``:
    1. **Board boundary guard:** masks cells whose centre would push ``A``'s
       rotated body AABB past any board edge (clamped on tiny fixtures so at
       least one cell along each axis remains legal).
    2. **Same-side Minkowski-sum overlap guard:** for each already-placed
       component ``B`` on the *same* board side (``bottom_layer`` matches),
       masks every cell centre ``(x_c, y_r)`` where ``A``'s rotated body AABB
       placed at ``(x_c, y_r)`` would overlap ``B``'s rotated world body AABB
       (expanded once by ``margin_mm``). Opposite-side placements (e.g. bottom
       decoupling caps beneath top ICs) are legally permitted.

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
    positions = design["placement"]["positions"]
    active_comp = components[active_comp_idx]
    if active_bottom_layer is None:
        cur_p = positions[active_comp_idx] if active_comp_idx < len(positions) else None
        active_bot = bool(cur_p.get("bottom_layer", False)) if isinstance(cur_p, dict) else False
    else:
        active_bot = bool(active_bottom_layer)

    active_aabbs = [
        _get_component_body_aabb(active_comp, deg, res, mask_geometry=mask_geometry)
        for deg in angles
    ]

    # Guard 1: active component's own rotated body vs. board boundary.
    for r_idx, (a_min_x, a_min_y, a_max_x, a_max_y) in enumerate(active_aabbs):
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

    # Guard 2: same-side Minkowski sum against every already-placed component.
    for i, p in enumerate(positions):
        if p is None or i == active_comp_idx:
            continue
        if bool(p.get("bottom_layer", False)) != active_bot:
            continue
        pos = p["position"]
        px, py = float(pos[0]), float(pos[1])
        p_rot = float(p.get("rotation_deg", 0.0))
        b_min_x, b_min_y, b_max_x, b_max_y = _get_component_body_aabb(
            components[i], p_rot, res, mask_geometry=mask_geometry
        )
        world_bx0 = px + b_min_x
        world_bx1 = px + b_max_x
        world_by0 = py + b_min_y
        world_by1 = py + b_max_y

        # Exact centre cell of placed same-side component (always blocked).
        cx = int((px - bx) / res)
        cy = int((py - by) / res)

        for r_idx, (a_min_x, a_min_y, a_max_x, a_max_y) in enumerate(active_aabbs):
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
    # Incremental trackers (zero-JSON fast step path matching Rust geometry.rs):
    # net_bbox[n] = [min_x, max_x, min_y, max_y, count]
    net_bbox: list[list[float]] | None = None
    # placed_crtyd_boxes entries: (wx0, wy0, wx1, wy1, bottom_layer)
    placed_crtyd_boxes: list[tuple[float, float, float, float, bool]] | None = None
    running_clearance_mm2: float = 0.0
    placed_xs: list[float] | None = None
    placed_ys: list[float] | None = None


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
        self.grid_resolution_mm = effective_grid_resolution(
            bounds, self.cfg.grid_resolution_mm, self.cfg.max_grid_cells
        )
        self.W = max(1, int(bounds["w"] / self.grid_resolution_mm))
        self.H = max(1, int(bounds["h"] / self.grid_resolution_mm))

        # Preserve each component's native board side (top vs bottom copper) from
        # the KiCad parse so reset() never loses bottom-layer assignments.
        raw_positions = initial.get("placement", {}).get("positions", [])
        n_comps_total = len(initial.get("components", []))
        self._comp_bottom_layer: list[bool] = [
            bool(raw_positions[i].get("bottom_layer", False))
            if (i < len(raw_positions) and isinstance(raw_positions[i], dict))
            else False
            for i in range(n_comps_total)
        ]

        # Placeable order (optionally excluding 0-pad logos & Vias:* stitching vias).
        self._placement_order: list[int] = filter_placeable_order(
            initial, filter_non_components=self.cfg.filter_non_components
        )
        self.n_placeable: int = len(self._placement_order)

        # Strip excluded non-component pad refs from nets so complete-net hpwl()
        # never drops a real net (e.g. GND on ATMEGA328) due to a filtered Gnd-Via,
        # and so sum_t hpwl_partial_delta telescopes identically to final hpwl().
        placeable_set = set(self._placement_order)
        if len(placeable_set) < n_comps_total:
            for net in initial.get("nets", []):
                net["pads"] = [
                    pr for pr in net.get("pads", [])
                    if isinstance(pr, (list, tuple)) and len(pr) >= 2 and int(pr[0]) in placeable_set
                ]
            self._initial_json = json.dumps(initial)

        # Expert baselines computed over the exact set of placeable components so
        # expert vs policy comparisons are strictly apples-to-apples.
        expert_design = json.loads(self._initial_json)
        expert_design["placement"]["positions"] = [
            pos if (i in placeable_set) else None
            for i, pos in enumerate(expert_design["placement"]["positions"])
        ]
        self._expert_json = json.dumps(expert_design)
        self.expert_hpwl_mm = float(pcb_parser.hpwl(self._expert_json))
        self.expert_overlap_mm2 = float(pcb_parser.clearance_cost(self._expert_json, 0.0))
        self.expert_pad_overlap_mm2 = (
            float(pcb_parser.pad_overlap_cost(self._expert_json, 0.0))
            if hasattr(pcb_parser, "pad_overlap_cost")
            else 0.0
        )
        self.expert_clearance_mm2 = float(
            pcb_parser.clearance_cost(self._expert_json, self.cfg.min_spacing_mm)
        )
        self.expert_clearance_frac = self.expert_clearance_mm2 / max(self.board_area, 1.0)
        self.expert_step_hpwl_mm = (
            self.expert_hpwl_mm / max(self.n_placeable, 1)
            if self.expert_hpwl_mm > 1e-6
            else max(self.board_diag, 1.0)
        )

        n_actions = self.n_rotations * self.H * self.W
        self.action_space = gym.spaces.Discrete(n_actions)

        # Observation space: dict of flat arrays sized per grid.
        self.observation_space = gym.spaces.Dict({
            "action_mask": gym.spaces.Box(0.0, 1.0, shape=(n_actions,), dtype=np.float32),
            "grid_xy": gym.spaces.Box(-1e6, 1e6, shape=(self.H * self.W, 2), dtype=np.float32),
            "placed_comp_indices": gym.spaces.Box(0, self.cfg.max_components, shape=(self.cfg.max_components,), dtype=np.int64),
        })

        # Pre-compute static grid coordinates (don't change across episodes).
        cs = bounds["x"] + (np.arange(self.W) + 0.5) * self.grid_resolution_mm
        rs = bounds["y"] + (np.arange(self.H) + 0.5) * self.grid_resolution_mm
        xx, yy = np.meshgrid(cs, rs)
        self._grid_xy = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)

        # Precompute per-component net pad adjacency & per-rotation local AABBs
        # so step() computes exact telescoping partial-HPWL delta and same-side
        # courtyard clearance incrementally in O(deg + P) without re-serializing
        # multi-megabyte design JSONs on every step.
        comps = initial.get("components", [])
        nets = initial.get("nets", [])
        self._n_nets: int = len(nets)
        self._comp_net_pads: list[list[tuple[int, float, float]]] = [[] for _ in range(len(comps))]
        for net_idx, net in enumerate(nets):
            for pr in net.get("pads", []):
                if not isinstance(pr, (list, tuple)) or len(pr) < 2:
                    continue
                ci, pi = int(pr[0]), int(pr[1])
                if 0 <= ci < len(comps):
                    pads = comps[ci].get("footprint", {}).get("pads", [])
                    if 0 <= pi < len(pads):
                        lp = pads[pi].get("local_pos", (0.0, 0.0))
                        self._comp_net_pads[ci].append((net_idx, float(lp[0]), float(lp[1])))

        self._crtyd_aabb_cache: dict[tuple[int, float], tuple[float, float, float, float]] = {}
        for ci, comp in enumerate(comps):
            for deg in rotation_angles(self.n_rotations):
                # Match Rust courtyard_aabb fallback (courtyard -> pads±0.25 -> ±0.5)
                self._crtyd_aabb_cache[(ci, deg)] = _get_component_local_aabb(comp, deg, 0.5)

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
        placement_order = list(self._placement_order)
        design["placement"]["placement_order"] = placement_order
        inf = float("inf")
        self.state = _EnvState(
            design_json="",
            design=design,
            H=self.H,
            W=self.W,
            placement_order=placement_order,
            step_idx=0,
            placed_count=0,
            net_bbox=[[inf, -inf, inf, -inf, 0.0] for _ in range(self._n_nets)],
            placed_crtyd_boxes=[],
            running_clearance_mm2=0.0,
            placed_xs=[],
            placed_ys=[],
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
        x = bounds["x"] + (cell_x + 0.5) * self.grid_resolution_mm
        y = bounds["y"] + (cell_y + 0.5) * self.grid_resolution_mm

        # Active component for this step.
        if st.step_idx >= len(st.placement_order):
            # Already all placed — treat as no-op with zero reward
            return self._build_obs(), 0.0, True, False, {"costs": {}, "done_reason": "already_done"}

        active_idx = st.placement_order[st.step_idx]
        active_ref_des = st.design["components"][active_idx]["ref_des"]
        active_bottom = (
            self._comp_bottom_layer[active_idx]
            if active_idx < len(self._comp_bottom_layer)
            else False
        )

        # Apply placement by mutating the design dict (preserving native board side).
        st.design["placement"]["positions"][active_idx] = {
            "component_idx": active_idx,
            "position": [x, y],
            "rotation_deg": rotation_deg,
            "bottom_layer": active_bottom,
        }
        st.placed_count += 1
        st.step_idx += 1

        # Compute normalized costs incrementally (zero per-step JSON serialization).
        costs = self._compute_costs(
            active_ref_des,
            bounds,
            active_comp_idx=active_idx,
            placed_xy=(x, y),
            rotation_deg=rotation_deg,
            bottom_layer=active_bottom,
        )

        # Check infeasibility for next step (reuse computed mask in _build_obs).
        next_active_idx = (
            st.placement_order[st.step_idx] if st.step_idx < len(st.placement_order) else None
        )
        next_mask: np.ndarray | None = None
        if next_active_idx is not None:
            next_ref_des = st.design["components"][next_active_idx]["ref_des"]
            next_mask = self._compute_mask(next_ref_des)
            if next_mask.sum() == 0:
                costs["c_infeasible"] = self.cfg.infeasible_penalty
                ep_metrics = self._compute_episode_metrics(infeasible=True)
                return self._build_obs(action_mask=next_mask), -self.cfg.infeasible_penalty, True, False, {
                    "costs": costs,
                    "infeasible": True,
                    "episode_metrics": ep_metrics,
                }

        # Reward signal:
        # c_hpwl is exact telescoping partial-HPWL delta normalized by this board's
        # expert step HPWL (expert mean = 1.0 on every board size), so reward and
        # constraint critics stay O(1) across tiny and large boards alike.
        reward = (
            -costs.get("c_hpwl", 0.0)
            - self.cfg.spread_shaping_weight * costs.get("c_spread", 0.0)
        )

        terminated = st.placed_count == len(st.placement_order)
        info: dict = {"costs": costs}
        if terminated:
            info["episode_metrics"] = self._compute_episode_metrics(infeasible=False)
        return self._build_obs(action_mask=next_mask), reward, terminated, False, info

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
        """Compute full-board episode quality metrics at episode end (verified via Rust).

        When ``infeasible=True``, ``final_hpwl_mm`` and ``hpwl_ratio`` are set
        to ``None`` (partial wirelength is stored separately under
        ``partial_hpwl_mm``) so incomplete deadlocked layouts never report
        flattering partial-net HPWL ratios.
        """
        st = self.state
        # Serialize once at episode end for authoritative Rust geometry metrics.
        st.design_json = json.dumps(st.design)
        raw_hpwl_mm = float(pcb_parser.hpwl(st.design_json))
        final_overlap_mm2 = float(pcb_parser.clearance_cost(st.design_json, 0.0))
        final_pad_overlap_mm2 = (
            float(pcb_parser.pad_overlap_cost(st.design_json, 0.0))
            if hasattr(pcb_parser, "pad_overlap_cost")
            else 0.0
        )
        final_clearance_mm2 = float(pcb_parser.clearance_cost(st.design_json, self.cfg.min_spacing_mm))
        if infeasible:
            final_hpwl_mm = None
            hpwl_ratio = None
        else:
            final_hpwl_mm = raw_hpwl_mm
            hpwl_ratio = (
                raw_hpwl_mm / self.expert_hpwl_mm
                if self.expert_hpwl_mm > 1e-6
                else None
            )
        n_total = len(st.placement_order)
        return {
            "final_hpwl_mm": final_hpwl_mm,
            "partial_hpwl_mm": raw_hpwl_mm,
            "expert_hpwl_mm": self.expert_hpwl_mm,
            "hpwl_ratio": hpwl_ratio,
            "final_overlap_mm2": final_overlap_mm2,
            "expert_overlap_mm2": self.expert_overlap_mm2,
            "final_pad_overlap_mm2": final_pad_overlap_mm2,
            "expert_pad_overlap_mm2": self.expert_pad_overlap_mm2,
            "final_clearance_mm2": final_clearance_mm2,
            "board_area_mm2": self.board_area,
            "placed_count": st.placed_count,
            "total_components": n_total,
            "placed_fraction": st.placed_count / max(n_total, 1),
            "infeasible": bool(infeasible),
        }

    def _compute_costs(
        self,
        moved_ref_des: str,
        bounds: dict | None = None,
        active_comp_idx: int | None = None,
        placed_xy: tuple[float, float] | None = None,
        rotation_deg: float = 0.0,
        bottom_layer: bool = False,
    ) -> dict[str, float]:
        """Compute normalized step costs (exact incremental fast path matching Rust).

        Normalisation
        -------------
        * ``c_clearance``: same-side courtyard ``clearance_cost`` (mm²) divided by
          ``board_area`` (optionally excess above ``1.1x`` the expert board's
          own courtyard clearance fraction so dense human layouts don't saturate
          λ while open boards enforce full IPC courtyards).
        * ``c_hpwl``: exact telescoping partial-HPWL delta (mm) divided by this
          board's ``expert_step_hpwl_mm`` (= ``expert_hpwl_mm / N_placeable``),
          so expert mean per-step ``c_hpwl == 1.0`` across all board sizes.
        * ``c_spread``: ``max(0, 1 - (std_x + std_y) / board_diag)`` in [0, 1],
          used as reward shaping (not a Lagrangian constraint).
        """
        st = self.state
        if bounds is None:
            bounds = st.design["board"]["bounds"]
        board_area = bounds["w"] * bounds["h"]
        board_diag = math.sqrt(bounds["w"] ** 2 + bounds["h"] ** 2)

        if (
            active_comp_idx is not None
            and placed_xy is not None
            and st.net_bbox is not None
            and st.placed_crtyd_boxes is not None
        ):
            px, py = placed_xy
            # 1. Incremental exact telescoping partial-HPWL delta over touched nets.
            touched_before: dict[int, float] = {}
            for net_idx, lx, ly in self._comp_net_pads[active_comp_idx]:
                nb = st.net_bbox[net_idx]
                if net_idx not in touched_before:
                    touched_before[net_idx] = (
                        (nb[1] - nb[0]) + (nb[3] - nb[2]) if nb[4] >= 2.0 else 0.0
                    )
                rx, ry = _rotate_xy(lx, ly, rotation_deg)
                wx = px + rx
                wy = py + ry
                if wx < nb[0]:
                    nb[0] = wx
                if wx > nb[1]:
                    nb[1] = wx
                if wy < nb[2]:
                    nb[2] = wy
                if wy > nb[3]:
                    nb[3] = wy
                nb[4] += 1.0
            raw_hpwl_delta = 0.0
            for net_idx, before_hpwl in touched_before.items():
                nb = st.net_bbox[net_idx]
                after_hpwl = (nb[1] - nb[0]) + (nb[3] - nb[2]) if nb[4] >= 2.0 else 0.0
                if after_hpwl > before_hpwl:
                    raw_hpwl_delta += after_hpwl - before_hpwl

            # 2. Incremental exact same-side courtyard clearance (O(P) vs O(P^2) + JSON).
            local_box = self._crtyd_aabb_cache.get((active_comp_idx, rotation_deg))
            if local_box is None:
                local_box = _get_component_local_aabb(
                    st.design["components"][active_comp_idx], rotation_deg, 0.5
                )
            half = self.cfg.min_spacing_mm * 0.5
            ax0 = px + local_box[0] - half
            ay0 = py + local_box[1] - half
            ax1 = px + local_box[2] + half
            ay1 = py + local_box[3] + half
            added_ov = 0.0
            for bx0, by0, bx1, by1, b_bot in st.placed_crtyd_boxes:
                if b_bot != bottom_layer:
                    continue
                dx = (ax1 if ax1 < bx1 else bx1) - (ax0 if ax0 > bx0 else bx0)
                if dx > 0.0:
                    dy = (ay1 if ay1 < by1 else by1) - (ay0 if ay0 > by0 else by0)
                    if dy > 0.0:
                        added_ov += dx * dy
            st.placed_crtyd_boxes.append((ax0, ay0, ax1, ay1, bottom_layer))
            st.running_clearance_mm2 += added_ov
            raw_clearance = st.running_clearance_mm2

            st.placed_xs.append(px)
            st.placed_ys.append(py)
            if len(st.placed_xs) >= 2:
                spread = (
                    float(np.std(st.placed_xs)) + float(np.std(st.placed_ys))
                ) / max(board_diag, 1.0)
                c_spread = max(0.0, 1.0 - spread)
            else:
                c_spread = 0.0
        else:
            st.design_json = json.dumps(st.design)
            raw_clearance = pcb_parser.clearance_cost(
                st.design_json, self.cfg.min_spacing_mm
            )
            if active_comp_idx is not None and hasattr(pcb_parser, "hpwl_partial_delta"):
                raw_hpwl_delta = float(
                    pcb_parser.hpwl_partial_delta(st.design_json, int(active_comp_idx))
                )
            else:
                raw_hpwl_delta = float(
                    pcb_parser.hpwl_incremental(st.design_json, moved_ref_des)
                )
            placed_positions = [
                p["position"]
                for p in st.design["placement"]["positions"]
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

        if self.cfg.normalize_hpwl_by_expert and getattr(self, "expert_step_hpwl_mm", 0.0) > 1e-6:
            c_hpwl = raw_hpwl_delta / self.expert_step_hpwl_mm
        else:
            c_hpwl = raw_hpwl_delta / max(board_diag, 1.0)

        c_clearance_raw = raw_clearance / max(board_area, 1.0)
        if self.cfg.clearance_excess_over_expert:
            expert_base = float(getattr(self, "expert_clearance_frac", 0.0))
            c_clearance = max(0.0, c_clearance_raw - 1.1 * expert_base)
        else:
            c_clearance = c_clearance_raw

        return {
            # Dimensionless: same-side courtyard violation fraction (excess above 1.1x expert).
            "c_clearance": c_clearance,
            "c_clearance_raw": c_clearance_raw,
            # Dimensionless: telescoping partial-HPWL delta / expert_step_hpwl_mm (expert = 1.0).
            "c_hpwl": c_hpwl,
            # v1: partition cut not exposed yet — always 0.0.
            "c_partition": 0.0,
            "b_partition": 1.15 * self.cfg.expert_cut_cost,
            # Centroid clustering penalty: 0 = spread, 1 = all at one point.
            "c_spread": c_spread,
            # v1: Tier 2 sub-scores not exposed yet via PyO3 — use 0.
            "r_tier2": 0.0,
        }

    def _compute_mask(self, active_ref_des: str) -> np.ndarray:
        """Rotation- and layer-aware overlap mask over the placement grid.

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
        res = getattr(self, "grid_resolution_mm", self.cfg.grid_resolution_mm)
        comp_bottom = getattr(self, "_comp_bottom_layer", None)
        active_bot = (
            comp_bottom[active_comp_idx]
            if (comp_bottom is not None and active_comp_idx < len(comp_bottom))
            else False
        )
        mask_geom = getattr(self.cfg, "mask_geometry", "pad_hull")
        return compute_action_mask(
            self.state.design,
            active_comp_idx,
            self.H,
            self.W,
            res,
            self.cfg.min_spacing_mm,
            n_rotations=n_rot,
            active_bottom_layer=active_bot,
            mask_geometry=mask_geom,
        )

    def _build_obs(self, action_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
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
        if action_mask is None:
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
