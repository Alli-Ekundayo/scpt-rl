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

import copy
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pcb_parser

from scpt.rules import RuleConfig, placement_keepout_boxes, step_domain_costs
from scpt.semantics import (
    DesignSemantics,
    annotate_design_semantics,
    parent_first_placement_order,
)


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


def compute_action_hpwl_map(
    bounds: dict,
    H: int,
    W: int,
    res: float,
    n_rotations: int,
    action_mask: np.ndarray,
    comp_net_pads: list[tuple[int, float, float]],
    net_bbox: list[list[float]],
    *,
    max_norm_val: float = 10.0,
) -> np.ndarray:
    """Vectorized normalized exact incremental partial-HPWL over all legal actions.

    Returns a float32 array of shape ``(n_rotations * H * W,)`` where:
      - Legal actions hold ``clip((ΔHPWL(r, y, x) - min_legal) / board_diag, 0, max_norm_val)``.
        Thus the best 1-step wirelength action has potential 0.0, and the scale is
        strictly board-size-invariant and D4-equivariant.
      - Illegal actions (and all actions when no connected nets are already placed)
        hold 0.0.
    """
    n_cells = H * W
    out = np.zeros(n_rotations * n_cells, dtype=np.float32)
    mask_arr = np.asarray(action_mask)
    legal_flat = np.flatnonzero(mask_arr > 0.5)
    if legal_flat.size <= 1 or not comp_net_pads:
        return out

    net_pads: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for net_idx, lx, ly in comp_net_pads:
        net_pads[net_idx].append((lx, ly))

    bx, by = float(bounds["x"]), float(bounds["y"])
    board_diag = max(math.hypot(float(bounds["w"]), float(bounds["h"])), 1.0)
    angles = rotation_angles(n_rotations)
    rot_cos = np.array([math.cos(math.radians(-deg)) for deg in angles], dtype=np.float64)
    rot_sin = np.array([math.sin(math.radians(-deg)) for deg in angles], dtype=np.float64)

    rot_ids = legal_flat // n_cells
    cell_ids = legal_flat % n_cells
    cy = cell_ids // W
    cx = cell_ids % W
    cand_x = bx + (cx.astype(np.float64) + 0.5) * float(res)
    cand_y = by + (cy.astype(np.float64) + 0.5) * float(res)
    c_arr = rot_cos[rot_ids]
    s_arr = rot_sin[rot_ids]

    delta_hpwl = np.zeros(legal_flat.size, dtype=np.float64)
    has_connected = False

    for net_idx, local_pads in net_pads.items():
        if net_idx < 0 or net_idx >= len(net_bbox):
            continue
        nb = net_bbox[net_idx]
        existing_cnt = nb[4]
        if existing_cnt == 0.0 and len(local_pads) < 2:
            continue
        has_connected = True
        if existing_cnt > 0.0:
            cur_x0, cur_x1, cur_y0, cur_y1 = nb[0], nb[1], nb[2], nb[3]
            old_hpwl = (cur_x1 - cur_x0) + (cur_y1 - cur_y0) if existing_cnt >= 2.0 else 0.0
            nx0 = np.full(legal_flat.size, cur_x0, dtype=np.float64)
            nx1 = np.full(legal_flat.size, cur_x1, dtype=np.float64)
            ny0 = np.full(legal_flat.size, cur_y0, dtype=np.float64)
            ny1 = np.full(legal_flat.size, cur_y1, dtype=np.float64)
        else:
            old_hpwl = 0.0
            nx0 = np.full(legal_flat.size, np.inf, dtype=np.float64)
            nx1 = np.full(legal_flat.size, -np.inf, dtype=np.float64)
            ny0 = np.full(legal_flat.size, np.inf, dtype=np.float64)
            ny1 = np.full(legal_flat.size, -np.inf, dtype=np.float64)

        for lx, ly in local_pads:
            wx = cand_x + (lx * c_arr - ly * s_arr)
            wy = cand_y + (lx * s_arr + ly * c_arr)
            np.minimum(nx0, wx, out=nx0)
            np.maximum(nx1, wx, out=nx1)
            np.minimum(ny0, wy, out=ny0)
            np.maximum(ny1, wy, out=ny1)

        delta_hpwl += ((nx1 - nx0) + (ny1 - ny0)) - old_hpwl

    if not has_connected:
        return out

    min_val = float(delta_hpwl.min())
    norm = np.clip((delta_hpwl - min_val) / board_diag, 0.0, float(max_norm_val))
    out[legal_flat] = norm.astype(np.float32)
    return out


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
    # - "courtyard_fallback" (v4 default): strict same-side courtyard non-overlap
    #   by default (0 mm² courtyard overlap on boards that fit), falling back to
    #   "pad_hull" ONLY on steps where strict courtyard masking leaves 0 legal cells
    #   (prevents deadlocks on ultra-dense / oversized-module boards like Blixten).
    # - "courtyard": strict IPC courtyard AABB (no fallback).
    # - "pad_hull": physical copper/pad envelope only (v3 behavior).
    mask_geometry: str = "courtyard_fallback"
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
    bulk_cap_radius_mm: float = 8.0
    protection_radius_mm: float = 5.0
    crystal_radius_mm: float = 5.0
    max_components: int = 10_000
    # Reward shaping weight for the centroid-spread penalty.
    # c_spread is in [0, 1] (0 = perfectly spread, 1 = point-mass).
    # A weight of 0.1 adds a term of at most 0.1 to the magnitude of the
    # per-step reward (which itself is O(-1) from normalized c_hpwl).
    spread_shaping_weight: float = 0.1
    # --- v5 domain-aware PCB placement rules ---
    # Lock enclosure-fixed parts (mounting holes, fiducials, displays, external/edge
    # connectors) at their expert poses before step 0 so the policy places the
    # remaining electrical circuitry cleanly around fixed mechanical interfaces.
    lock_mechanical_parts: bool = False
    # Place protection parts immediately after their connector (first when locked),
    # and decaps/crystals/bulk caps immediately after their parent IC/regulator.
    parent_first_ordering: bool = True
    # Hard board-edge clearance inset (mm) for non-edge, non-mechanical parts.
    edge_clearance_mm: float = 0.0
    # Enforce board placement keepouts + derived RF module antenna keepouts & facing.
    enforce_keepouts: bool = True
    # Restrict unlocked edge-mounted parts (USB/RJ45/buttons/LEDs) to perimeter band.
    enforce_edge_parts: bool = False
    edge_io_band_mm: float = 3.5
    # Enforce per-pair HV-LV creepage & elevated netclass clearances in the mask.
    enforce_hv_creepage: bool = False
    hv_creepage_mm: float = 2.0
    # v6 parent-anchored proximity ring masks (hard-mask decaps near parent IC
    # power pins, crystals near IC clock pins, protection parts near connectors,
    # and diff-pair partner passives near their partner, with 2x -> unringed fallback).
    enforce_parent_rings: bool = False
    decap_ring_mm: float = 8.0
    crystal_ring_mm: float = 10.0
    protection_ring_mm: float = 14.0
    diff_pair_ring_mm: float = 12.0
    # Gentle reward shaping for secondary soft rules (crystal, bulk cap, diff pair) in r_tier2.
    tier2_shaping_weight: float = 0.0
    tier2_w_crystal: float = 1.0
    tier2_w_bulk_cap: float = 0.5
    tier2_w_diff_pair: float = 1.0
    tier2_w_thermal: float = 0.0


def env_config_from_ns(env_ns: Any) -> EnvConfig:
    """Build an ``EnvConfig`` from a YAML config namespace (``cfg.env``)."""
    return EnvConfig(
        grid_resolution_mm=float(getattr(env_ns, "grid_resolution_mm", 0.5)),
        max_grid_cells=getattr(env_ns, "max_grid_cells", None),
        min_spacing_mm=float(getattr(env_ns, "min_spacing_mm", 0.2)),
        n_rotations=max(1, int(getattr(env_ns, "n_rotations", 1))),
        mask_geometry=str(getattr(env_ns, "mask_geometry", "courtyard_fallback")),
        filter_non_components=bool(getattr(env_ns, "filter_non_components", True)),
        normalize_hpwl_by_expert=bool(getattr(env_ns, "normalize_hpwl_by_expert", True)),
        clearance_excess_over_expert=bool(getattr(env_ns, "clearance_excess_over_expert", True)),
        expert_cut_cost=float(getattr(env_ns, "expert_cut_cost", 1.0)),
        infeasible_penalty=float(getattr(env_ns, "infeasible_penalty", 15.0)),
        spread_shaping_weight=float(getattr(env_ns, "spread_shaping_weight", 0.1)),
        decap_radius_mm=float(getattr(env_ns, "decap_radius_mm", 2.0)),
        bulk_cap_radius_mm=float(getattr(env_ns, "bulk_cap_radius_mm", 8.0)),
        protection_radius_mm=float(getattr(env_ns, "protection_radius_mm", 5.0)),
        crystal_radius_mm=float(getattr(env_ns, "crystal_radius_mm", 5.0)),
        lock_mechanical_parts=bool(getattr(env_ns, "lock_mechanical_parts", False)),
        parent_first_ordering=bool(getattr(env_ns, "parent_first_ordering", True)),
        edge_clearance_mm=float(getattr(env_ns, "edge_clearance_mm", 0.0)),
        enforce_keepouts=bool(getattr(env_ns, "enforce_keepouts", True)),
        enforce_edge_parts=bool(getattr(env_ns, "enforce_edge_parts", False)),
        edge_io_band_mm=float(getattr(env_ns, "edge_io_band_mm", 3.5)),
        enforce_hv_creepage=bool(getattr(env_ns, "enforce_hv_creepage", False)),
        hv_creepage_mm=float(getattr(env_ns, "hv_creepage_mm", 2.0)),
        enforce_parent_rings=bool(getattr(env_ns, "enforce_parent_rings", False)),
        decap_ring_mm=float(getattr(env_ns, "decap_ring_mm", 8.0)),
        crystal_ring_mm=float(getattr(env_ns, "crystal_ring_mm", 10.0)),
        protection_ring_mm=float(getattr(env_ns, "protection_ring_mm", 14.0)),
        diff_pair_ring_mm=float(getattr(env_ns, "diff_pair_ring_mm", 12.0)),
        tier2_shaping_weight=float(getattr(env_ns, "tier2_shaping_weight", 0.0)),
        tier2_w_crystal=float(getattr(env_ns, "tier2_w_crystal", 1.0)),
        tier2_w_bulk_cap=float(getattr(env_ns, "tier2_w_bulk_cap", 0.5)),
        tier2_w_diff_pair=float(getattr(env_ns, "tier2_w_diff_pair", 1.0)),
        tier2_w_thermal=float(getattr(env_ns, "tier2_w_thermal", 0.0)),
    )


def resolve_placement_schedule(
    design: dict,
    semantics: DesignSemantics,
    *,
    filter_non_components: bool = True,
    lock_mechanical_parts: bool = False,
    parent_first_ordering: bool = True,
) -> tuple[list[int], list[int]]:
    """Return ``(locked_indices, active_placement_order)`` shared by env and BC.

    Guarantees at least 1 active component whenever the board has >= 1 placeable
    component: if locking connectors/displays/mounting holes would lock every
    part on a tiny board, connectors are unlocked first (and then all parts if
    still empty).
    """
    base_order = filter_placeable_order(design, filter_non_components=filter_non_components)
    raw_positions = design.get("placement", {}).get("positions", [])
    locked: list[int] = []
    if lock_mechanical_parts and base_order:
        candidates = [
            i for i in base_order
            if i < len(semantics.components)
            and semantics.components[i].is_mechanical_locked
            and i < len(raw_positions)
            and raw_positions[i] is not None
        ]
        if len(candidates) >= len(base_order):
            # Tiny board where every part is a connector/mounting hole: keep only
            # pure mechanical/display locked, or unlock all if still empty.
            candidates = [
                i for i in candidates
                if semantics.components[i].role in ("mechanical", "display")
            ]
        if len(candidates) >= len(base_order):
            candidates = []
        locked = candidates

    locked_set = set(locked)
    if parent_first_ordering:
        # Identify giant unlocked macro modules (>15% of board area) so small
        # locked-connector passives never fragment the board before they fit.
        bounds = design.get("board", {}).get("bounds", {})
        board_area = max(float(bounds.get("w", 0.0)) * float(bounds.get("h", 0.0)), 1.0)
        comps = design.get("components", [])
        priority_macros: set[int] = set()
        for i in base_order:
            if i in locked_set or i >= len(comps):
                continue
            bx0, by0, bx1, by1 = _get_component_local_aabb(comps[i], 0.0, 0.5)
            is_large_mech = (
                i < len(semantics.components)
                and semantics.components[i].role in ("connector", "display")
                and (bx1 - bx0) * (by1 - by0) > 0.03 * board_area
            )
            if (bx1 - bx0) * (by1 - by0) > 0.08 * board_area or is_large_mech:
                priority_macros.add(i)
        active = parent_first_placement_order(
            base_order,
            semantics,
            locked_indices=locked_set,
            priority_macros=priority_macros,
        )
    else:
        active = [i for i in base_order if i not in locked_set]
    return locked, active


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
    mask_geometry: str = "courtyard_fallback",
) -> tuple[float, float, float, float]:
    """Signed local AABB ``(min_x, min_y, max_x, max_y)`` in mm for the hard mask.

    When ``mask_geometry in ("courtyard", "courtyard_fallback")``:
      Delegates to :func:`_get_component_local_aabb` (rotated courtyard polygon,
      falling back to pads ± 0.25 mm for footprints without a courtyard).

    When ``mask_geometry == "pad_hull"``:
      1. Rotated pad centers expanded by isotropic inscribed radius (matches Rust
         ``pad_overlap_cost``).
      2. Courtyard polygon vertices rotated by ``rot_deg`` (for padless fixtures).
      3. Conservative fallback of ``[-res, +res]``.
    """
    if mask_geometry in ("courtyard", "courtyard_fallback"):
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
    mask_geometry: str = "courtyard_fallback",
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


def _pad_world_xy_env(comp: dict, pad_idx: int, pos: dict) -> tuple[float, float]:
    px, py = float(pos["position"][0]), float(pos["position"][1])
    rot = float(pos.get("rotation_deg", 0.0))
    pads = comp.get("footprint", {}).get("pads", [])
    if 0 <= pad_idx < len(pads):
        lp = pads[pad_idx].get("local_pos", (0.0, 0.0))
        rx, ry = _rotate_xy(float(lp[0]), float(lp[1]), rot)
        return px + rx, py + ry
    return px, py


def _parent_ring_anchors(
    design: dict,
    active_comp_idx: int,
    semantics: DesignSemantics | None,
    *,
    decap_ring_mm: float = 8.0,
    crystal_ring_mm: float = 10.0,
    protection_ring_mm: float = 14.0,
    diff_pair_ring_mm: float = 12.0,
) -> tuple[list[tuple[float, float]], float] | None:
    """Return ``(anchor_world_xy_list, ring_radius_mm)`` for parent-anchored parts."""
    if semantics is None or active_comp_idx >= len(semantics.components):
        return None
    components = design.get("components", [])
    positions = design.get("placement", {}).get("positions", [])
    cs = semantics.components[active_comp_idx]

    if cs.role == "decap" and decap_ring_mm > 0.0:
        anchors: list[tuple[float, float]] = []
        for link in semantics.decap_links:
            if link.cap_idx != active_comp_idx:
                continue
            for ic_idx, ic_pad_idx in link.parent_power_pads:
                if ic_idx < len(positions) and positions[ic_idx] is not None:
                    anchors.append(_pad_world_xy_env(components[ic_idx], ic_pad_idx, positions[ic_idx]))
        if anchors:
            return anchors, float(decap_ring_mm)

    if cs.role == "crystal" and crystal_ring_mm > 0.0:
        anchors = []
        for link in semantics.crystal_links:
            if link.crystal_idx != active_comp_idx:
                continue
            ic_idx = link.parent_ic_idx
            if ic_idx < len(positions) and positions[ic_idx] is not None:
                for p_idx in link.ic_pad_indices:
                    anchors.append(_pad_world_xy_env(components[ic_idx], p_idx, positions[ic_idx]))
        if anchors:
            return anchors, float(crystal_ring_mm)

    if cs.role in ("esd_tvs", "fuse") and protection_ring_mm > 0.0:
        anchors = []
        for link in semantics.protection_links:
            if link.prot_idx != active_comp_idx:
                continue
            ci = link.connector_idx
            if ci < len(positions) and positions[ci] is not None:
                anchors.append(_pad_world_xy_env(components[ci], link.connector_pad_idx, positions[ci]))
        if anchors:
            return anchors, float(protection_ring_mm)

    if diff_pair_ring_mm > 0.0 and semantics.diff_pair_links:
        anchors = []
        for a, b in semantics.diff_pair_links:
            partner = b if a == active_comp_idx else (a if b == active_comp_idx else -1)
            if partner >= 0 and partner < len(positions) and positions[partner] is not None:
                pos = positions[partner]["position"]
                anchors.append((float(pos[0]), float(pos[1])))
        if anchors:
            return anchors, float(diff_pair_ring_mm)

    return None


def compute_action_mask(
    design: dict,
    active_comp_idx: int,
    H: int,
    W: int,
    res: float,
    min_spacing_mm: float,
    n_rotations: int = 1,
    active_bottom_layer: bool | None = None,
    mask_geometry: str = "courtyard_fallback",
    *,
    semantics: DesignSemantics | None = None,
    edge_clearance_mm: float = 0.0,
    enforce_keepouts: bool = False,
    enforce_edge_parts: bool = False,
    edge_io_band_mm: float = 3.5,
    hv_creepage_mm: float = 0.0,
    enforce_parent_rings: bool = False,
    decap_ring_mm: float = 8.0,
    crystal_ring_mm: float = 10.0,
    protection_ring_mm: float = 14.0,
    diff_pair_ring_mm: float = 12.0,
    return_tier: bool = False,
) -> np.ndarray | tuple[np.ndarray, str]:
    """Rotation-, layer-, and domain-aware hard PCB action mask (1 = legal).

    Returns a flat float32 array of shape ``(n_rotations * H * W,)`` indexed as
    ``rot_idx * (H * W) + row * W + col``.

    When ``mask_geometry == "courtyard_fallback"`` (v4–v6 default), uses a
    strict guaranteed-feasible fallback hierarchy:
      1. Full hard mask: ``courtyard * pad_hull`` + edge clearance +
         board/antenna keep-outs + RF outward facing + edge-part band +
         HV–LV creepage + parent-anchored proximity rings (1× radius).
      1b. Widen parent rings to 2× radius if 1× ring leaves 0 legal cells.
      1c. Relax parent rings while keeping all other v5 hard rules.
      2. Relax soft-edge/creepage/edge-clearance while keeping keep-outs +
         ``courtyard * pad_hull``.
      3. Relax keep-outs to ``courtyard * pad_hull``.
      4. Physical copper non-overlap (``pad_hull``) so episodes never deadlock
         and never overlap copper pads.

    Pure function of the design dict (+ optional precomputed ``semantics``) so
    ``PcbPlacementEnv`` and ``BCDataset`` share the exact same mask.
    """
    has_v5_rules = (
        edge_clearance_mm > 0.0
        or enforce_keepouts
        or enforce_edge_parts
        or hv_creepage_mm > 0.0
        or enforce_parent_rings
    )

    if mask_geometry == "courtyard_fallback":
        # Base physical copper pad mask (Tier 4 fallback guarantees 0 pad overlap).
        pad_mask_base = compute_action_mask(
            design,
            active_comp_idx,
            H,
            W,
            res,
            min_spacing_mm,
            n_rotations=n_rotations,
            active_bottom_layer=active_bottom_layer,
            mask_geometry="pad_hull",
        )
        if has_v5_rules:
            # Tier 1: Full v6 hard rules (including 1x parent proximity rings) * pad_hull.
            crtyd_v6 = compute_action_mask(
                design,
                active_comp_idx,
                H,
                W,
                res,
                min_spacing_mm,
                n_rotations=n_rotations,
                active_bottom_layer=active_bottom_layer,
                mask_geometry="courtyard",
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
            tier1 = crtyd_v6 * pad_mask_base
            if float(tier1.sum()) > 0.0:
                return (tier1, "tier1_full") if return_tier else tier1
            # Tier 1b: Widen parent rings to 2x radius before dropping rings.
            if enforce_parent_rings:
                crtyd_ring2 = compute_action_mask(
                    design,
                    active_comp_idx,
                    H,
                    W,
                    res,
                    min_spacing_mm,
                    n_rotations=n_rotations,
                    active_bottom_layer=active_bottom_layer,
                    mask_geometry="courtyard",
                    semantics=semantics,
                    edge_clearance_mm=edge_clearance_mm,
                    enforce_keepouts=enforce_keepouts,
                    enforce_edge_parts=enforce_edge_parts,
                    edge_io_band_mm=edge_io_band_mm,
                    hv_creepage_mm=hv_creepage_mm,
                    enforce_parent_rings=True,
                    decap_ring_mm=2.0 * decap_ring_mm,
                    crystal_ring_mm=2.0 * crystal_ring_mm,
                    protection_ring_mm=2.0 * protection_ring_mm,
                    diff_pair_ring_mm=2.0 * diff_pair_ring_mm,
                )
                tier1b = crtyd_ring2 * pad_mask_base
                if float(tier1b.sum()) > 0.0:
                    return (tier1b, "tier1b_ring2x") if return_tier else tier1b
                # Tier 1c: Drop parent rings while preserving all other hard rules.
                crtyd_no_ring = compute_action_mask(
                    design,
                    active_comp_idx,
                    H,
                    W,
                    res,
                    min_spacing_mm,
                    n_rotations=n_rotations,
                    active_bottom_layer=active_bottom_layer,
                    mask_geometry="courtyard",
                    semantics=semantics,
                    edge_clearance_mm=edge_clearance_mm,
                    enforce_keepouts=enforce_keepouts,
                    enforce_edge_parts=enforce_edge_parts,
                    edge_io_band_mm=edge_io_band_mm,
                    hv_creepage_mm=hv_creepage_mm,
                    enforce_parent_rings=False,
                )
                tier1c = crtyd_no_ring * pad_mask_base
                if float(tier1c.sum()) > 0.0:
                    return (tier1c, "tier1c_no_ring") if return_tier else tier1c
            # Tier 2: Keep board/antenna keep-outs + courtyard*pad, relax edge/creepage.
            if enforce_keepouts and (edge_clearance_mm > 0.0 or enforce_edge_parts or hv_creepage_mm > 0.0):
                crtyd_ko = compute_action_mask(
                    design,
                    active_comp_idx,
                    H,
                    W,
                    res,
                    min_spacing_mm,
                    n_rotations=n_rotations,
                    active_bottom_layer=active_bottom_layer,
                    mask_geometry="courtyard",
                    semantics=semantics,
                    enforce_keepouts=True,
                )
                tier2 = crtyd_ko * pad_mask_base
                if float(tier2.sum()) > 0.0:
                    return (tier2, "tier2_keepout") if return_tier else tier2
        # Tier 3: Courtyard intersected with pad_hull.
        crtyd_mask = compute_action_mask(
            design,
            active_comp_idx,
            H,
            W,
            res,
            min_spacing_mm,
            n_rotations=n_rotations,
            active_bottom_layer=active_bottom_layer,
            mask_geometry="courtyard",
        )
        tier3 = crtyd_mask * pad_mask_base
        if float(tier3.sum()) > 0.0:
            return (tier3, "tier3_crtyd_pad") if return_tier else tier3
        # Tier 4: Pad-hull (with keep-outs if feasible).
        if enforce_keepouts:
            pad_ko = compute_action_mask(
                design,
                active_comp_idx,
                H,
                W,
                res,
                min_spacing_mm,
                n_rotations=n_rotations,
                active_bottom_layer=active_bottom_layer,
                mask_geometry="pad_hull",
                semantics=semantics,
                enforce_keepouts=True,
            )
            if float(pad_ko.sum()) > 0.0:
                return (pad_ko, "tier4_pad_ko") if return_tier else pad_ko
        return (pad_mask_base, "tier4_pad_fallback") if return_tier else pad_mask_base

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

    sem_a = (
        semantics.components[active_comp_idx]
        if (semantics is not None and active_comp_idx < len(semantics.components))
        else None
    )

    active_aabbs = [
        _get_component_body_aabb(active_comp, deg, res, mask_geometry=mask_geometry)
        for deg in angles
    ]

    # Guard 1: active component's own rotated body vs. board boundary (+ edge clearance).
    apply_edge_clr = (
        edge_clearance_mm > 0.0
        and (
            sem_a is None
            or (
                not sem_a.is_edge_part
                and sem_a.role not in ("mechanical", "connector", "rf_module", "display")
            )
        )
    )
    edge_inset_mm = max(margin_mm, float(edge_clearance_mm)) if apply_edge_clr else margin_mm

    for r_idx, (a_min_x, a_min_y, a_max_x, a_max_y) in enumerate(active_aabbs):
        c_left = max(0, int(math.ceil((-a_min_x + edge_inset_mm - eps) / res - 0.5)))
        c_right_excl = min(W, int(math.floor((bw - a_max_x - edge_inset_mm + eps) / res - 0.5)) + 1)
        r_top = max(0, int(math.ceil((-a_min_y + edge_inset_mm - eps) / res - 0.5)))
        r_bot_excl = min(H, int(math.floor((bh - a_max_y - edge_inset_mm + eps) / res - 0.5)) + 1)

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

    # Guard 2: same-side Minkowski sum against every already-placed component
    # (+ HV-LV creepage & elevated netclass clearance when enabled).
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

        pair_margin = margin_mm
        if hv_creepage_mm > 0.0 and semantics is not None and sem_a is not None and i < len(semantics.components):
            sem_b = semantics.components[i]
            if sem_a.has_high_voltage != sem_b.has_high_voltage:
                pair_margin = max(pair_margin, float(hv_creepage_mm))
            nc_clr = min(3.0, max(sem_a.max_netclass_clearance_mm, sem_b.max_netclass_clearance_mm))
            if nc_clr > max(min_spacing_mm, 0.25):
                pair_margin = max(pair_margin, nc_clr)

        # Exact centre cell of placed same-side component (always blocked).
        cx = int((px - bx) / res)
        cy = int((py - by) / res)

        for r_idx, (a_min_x, a_min_y, a_max_x, a_max_y) in enumerate(active_aabbs):
            x_lo = world_bx0 - a_max_x - pair_margin
            x_hi = world_bx1 - a_min_x + pair_margin
            y_lo = world_by0 - a_max_y - pair_margin
            y_hi = world_by1 - a_min_y + pair_margin

            c_min = max(0, int(math.floor((x_lo - bx + eps) / res - 0.5)) + 1)
            c_max = min(W, int(math.ceil((x_hi - bx - eps) / res - 0.5)))
            r_min = max(0, int(math.floor((y_lo - by + eps) / res - 0.5)) + 1)
            r_max = min(H, int(math.ceil((y_hi - by - eps) / res - 0.5)))

            if r_min < r_max and c_min < c_max:
                mask_3d[r_idx, r_min:r_max, c_min:c_max] = 0.0
            if 0 <= cy < H and 0 <= cx < W:
                mask_3d[r_idx, cy, cx] = 0.0

    # Guard 3: Board placement keep-outs + RF module antenna keep-out & facing.
    if enforce_keepouts:
        ko_boxes = placement_keepout_boxes(design, semantics, include_rf_antenna_keepouts=True)
        for (kx0, ky0, kx1, ky1), sides, owner in ko_boxes:
            if owner == active_comp_idx:
                continue
            if owner is None and sem_a is not None and sem_a.role == "rf_module":
                # RF module's own antenna is intended to extend over board antenna keepouts.
                continue
            if active_bot not in sides:
                continue
            for r_idx, (a_min_x, a_min_y, a_max_x, a_max_y) in enumerate(active_aabbs):
                x_lo = kx0 - a_max_x
                x_hi = kx1 - a_min_x
                y_lo = ky0 - a_max_y
                y_hi = ky1 - a_min_y
                c_min = max(0, int(math.floor((x_lo - bx + eps) / res - 0.5)) + 1)
                c_max = min(W, int(math.ceil((x_hi - bx - eps) / res - 0.5)))
                r_min = max(0, int(math.floor((y_lo - by + eps) / res - 0.5)) + 1)
                r_max = min(H, int(math.ceil((y_hi - by - eps) / res - 0.5)))
                if r_min < r_max and c_min < c_max:
                    mask_3d[r_idx, r_min:r_max, c_min:c_max] = 0.0

        # If placing an RF module with a derived antenna overhang:
        # (a) force the antenna normal to face the board edge it sits near, and
        # (b) forbid placing it so its front clearance zone covers any already-placed part.
        if sem_a is not None and sem_a.antenna_keepout is not None:
            spec = sem_a.antenna_keepout
            lx0, ly0, lx1, ly1 = spec.local_box
            onx, ony = spec.outward_normal
            fc = spec.front_clearance_mm
            ex0 = lx0 + min(0.0, onx * fc)
            ex1 = lx1 + max(0.0, onx * fc)
            ey0 = ly0 + min(0.0, ony * fc)
            ey1 = ly1 + max(0.0, ony * fc)
            ant_corners = [(ex0, ey0), (ex1, ey0), (ex1, ey1), (ex0, ey1)]
            rf_edge_tol = max(edge_io_band_mm + 6.0, 10.0)

            for r_idx, deg in enumerate(angles):
                a_min_x, a_min_y, a_max_x, a_max_y = active_aabbs[r_idx]
                nx, ny = _rotate_xy(onx, ony, deg)
                # (a) Antenna outward normal must face the adjacent board edge.
                if abs(nx) >= abs(ny):
                    if nx > 0.0:
                        c_req = max(0, int(math.ceil((bw - rf_edge_tol - a_max_x) / res - 0.5)))
                        if c_req > 0:
                            mask_3d[r_idx, :, :min(W, c_req)] = 0.0
                    else:
                        c_req = min(W, int(math.floor((rf_edge_tol - a_min_x) / res - 0.5)) + 1)
                        if c_req < W:
                            mask_3d[r_idx, :, max(0, c_req):] = 0.0
                else:
                    if ny > 0.0:
                        r_req = max(0, int(math.ceil((bh - rf_edge_tol - a_max_y) / res - 0.5)))
                        if r_req > 0:
                            mask_3d[r_idx, :min(H, r_req), :] = 0.0
                    else:
                        r_req = min(H, int(math.floor((rf_edge_tol - a_min_y) / res - 0.5)) + 1)
                        if r_req < H:
                            mask_3d[r_idx, max(0, r_req):, :] = 0.0

                # (b) Nothing already placed on either side may sit in front of the antenna.
                r_corners = [_rotate_xy(cx_, cy_, deg) for cx_, cy_ in ant_corners]
                k_min_x = min(pt[0] for pt in r_corners)
                k_max_x = max(pt[0] for pt in r_corners)
                k_min_y = min(pt[1] for pt in r_corners)
                k_max_y = max(pt[1] for pt in r_corners)
                for i, p in enumerate(positions):
                    if p is None or i == active_comp_idx:
                        continue
                    px, py = float(p["position"][0]), float(p["position"][1])
                    p_rot = float(p.get("rotation_deg", 0.0))
                    b0, b1, b2, b3 = _get_component_local_aabb(components[i], p_rot, res)
                    x_lo = (px + b0) - k_max_x
                    x_hi = (px + b2) - k_min_x
                    y_lo = (py + b1) - k_max_y
                    y_hi = (py + b3) - k_min_y
                    c_min = max(0, int(math.floor((x_lo - bx + eps) / res - 0.5)) + 1)
                    c_max = min(W, int(math.ceil((x_hi - bx - eps) / res - 0.5)))
                    r_min = max(0, int(math.floor((y_lo - by + eps) / res - 0.5)) + 1)
                    r_max = min(H, int(math.ceil((y_hi - by - eps) / res - 0.5)))
                    if r_min < r_max and c_min < c_max:
                        mask_3d[r_idx, r_min:r_max, c_min:c_max] = 0.0

    # Guard 4: Restrict unlocked edge-mounted parts (USB/RJ45/buttons/LEDs) to perimeter band.
    if enforce_edge_parts and sem_a is not None and sem_a.is_edge_part and sem_a.antenna_keepout is None:
        band = max(float(edge_io_band_mm), res)
        for r_idx, (a_min_x, a_min_y, a_max_x, a_max_y) in enumerate(active_aabbs):
            c_left_excl = min(W, max(0, int(math.floor((band - a_min_x) / res - 0.5)) + 1))
            c_right_start = max(0, min(W, int(math.ceil((bw - band - a_max_x) / res - 0.5))))
            r_top_excl = min(H, max(0, int(math.floor((band - a_min_y) / res - 0.5)) + 1))
            r_bot_start = max(0, min(H, int(math.ceil((bh - band - a_max_y) / res - 0.5))))
            if r_top_excl < r_bot_start and c_left_excl < c_right_start:
                mask_3d[r_idx, r_top_excl:r_bot_start, c_left_excl:c_right_start] = 0.0

    # Guard 5: Parent-anchored proximity ring mask for decaps, crystals,
    # protection parts, and diff-pair partner passives whose parent is already placed.
    if enforce_parent_rings and semantics is not None:
        ring_spec = _parent_ring_anchors(
            design,
            active_comp_idx,
            semantics,
            decap_ring_mm=decap_ring_mm,
            crystal_ring_mm=crystal_ring_mm,
            protection_ring_mm=protection_ring_mm,
            diff_pair_ring_mm=diff_pair_ring_mm,
        )
        if ring_spec is not None:
            anchors, ring_mm = ring_spec
            xs_grid = bx + (np.arange(W, dtype=np.float32) + 0.5) * res
            ys_grid = by + (np.arange(H, dtype=np.float32) + 0.5) * res
            ring_ok = np.zeros((H, W), dtype=bool)
            r2 = float(ring_mm) ** 2
            for ax_, ay_ in anchors:
                d2 = (xs_grid[None, :] - float(ax_)) ** 2 + (ys_grid[:, None] - float(ay_)) ** 2
                ring_ok |= (d2 <= r2)
            mask_3d[:, ~ring_ok] = 0.0

    flat = mask_3d.ravel()
    return (flat, f"direct_{mask_geometry}") if return_tier else flat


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
    mask_tier_counts: dict[str, int] | None = None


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
        base_placeable = filter_placeable_order(
            initial, filter_non_components=self.cfg.filter_non_components
        )

        # Strip excluded non-component pad refs from nets so complete-net hpwl()
        # never drops a real net (e.g. GND on ATMEGA328) due to a filtered Gnd-Via,
        # and so sum_t hpwl_partial_delta telescopes identically to final hpwl().
        all_valid_set = set(base_placeable)
        if len(all_valid_set) < n_comps_total:
            for net in initial.get("nets", []):
                net["pads"] = [
                    pr for pr in net.get("pads", [])
                    if isinstance(pr, (list, tuple)) and len(pr) >= 2 and int(pr[0]) in all_valid_set
                ]
            self._initial_json = json.dumps(initial)

        # Annotate semantic roles, functional domains, pins, keepouts & parent-child links.
        self._semantics: DesignSemantics = annotate_design_semantics(initial)
        self._rule_cfg = RuleConfig(
            edge_clearance_mm=max(float(self.cfg.edge_clearance_mm), 0.5),
            edge_io_margin_mm=float(self.cfg.edge_io_band_mm),
            hv_creepage_mm=float(self.cfg.hv_creepage_mm),
            decap_radius_mm=float(self.cfg.decap_radius_mm),
            bulk_cap_radius_mm=float(self.cfg.bulk_cap_radius_mm),
            protection_radius_mm=float(self.cfg.protection_radius_mm),
            crystal_radius_mm=float(self.cfg.crystal_radius_mm),
        )

        # Resolve enclosure-locked indices and parent-first placement schedule.
        self._locked_indices, self._placement_order = resolve_placement_schedule(
            initial,
            self._semantics,
            filter_non_components=self.cfg.filter_non_components,
            lock_mechanical_parts=self.cfg.lock_mechanical_parts,
            parent_first_ordering=self.cfg.parent_first_ordering,
        )
        self.n_locked: int = len(self._locked_indices)
        self.n_placeable: int = len(self._placement_order)
        self._locked_positions: dict[int, dict] = {
            i: copy.deepcopy(raw_positions[i])
            for i in self._locked_indices
            if i < len(raw_positions) and isinstance(raw_positions[i], dict)
        }

        # Expert baselines computed over ALL real components (locked + placeable) so
        # expert vs policy comparisons remain strictly full-board apples-to-apples.
        expert_design = json.loads(self._initial_json)
        expert_design["placement"]["positions"] = [
            pos if (i in all_valid_set) else None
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
            # Also cache exact locked expert rotation if different from discrete angles
            if ci in self._locked_positions:
                ldeg = float(self._locked_positions[ci].get("rotation_deg", 0.0))
                self._crtyd_aabb_cache[(ci, ldeg)] = _get_component_local_aabb(comp, ldeg, 0.5)

        # Compute exact initial partial-HPWL contributed by pre-placed locked parts
        # so telescoping `locked_base_hpwl_mm + sum_t raw_hpwl_delta == final_hpwl_mm`
        # holds identically and `expert_step_hpwl_mm` normalizes expert mean to 1.0.
        self.locked_base_hpwl_mm: float = 0.0
        if self._locked_positions:
            inf = float("inf")
            init_nb = [[inf, -inf, inf, -inf, 0.0] for _ in range(self._n_nets)]
            for ci, lp_dict in self._locked_positions.items():
                lpx, lpy = float(lp_dict["position"][0]), float(lp_dict["position"][1])
                lrot = float(lp_dict.get("rotation_deg", 0.0))
                for net_idx, lx, ly in self._comp_net_pads[ci]:
                    nb = init_nb[net_idx]
                    rx, ry = _rotate_xy(lx, ly, lrot)
                    wx, wy = lpx + rx, lpy + ry
                    if wx < nb[0]:
                        nb[0] = wx
                    if wx > nb[1]:
                        nb[1] = wx
                    if wy < nb[2]:
                        nb[2] = wy
                    if wy > nb[3]:
                        nb[3] = wy
                    nb[4] += 1.0
            self.locked_base_hpwl_mm = sum(
                (nb[1] - nb[0]) + (nb[3] - nb[2]) for nb in init_nb if nb[4] >= 2.0
            )

        remaining_expert_hpwl = max(self.expert_hpwl_mm - self.locked_base_hpwl_mm, 0.0)
        self.expert_step_hpwl_mm = (
            remaining_expert_hpwl / max(self.n_placeable, 1)
            if remaining_expert_hpwl > 1e-6
            else (
                self.expert_hpwl_mm / max(self.n_placeable, 1)
                if self.expert_hpwl_mm > 1e-6
                else max(self.board_diag, 1.0)
            )
        )

        self.state: _EnvState | None = None

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # Reload fresh JSON, clear unlocked positions, and pre-place any
        # enclosure-locked mechanical parts (mounting holes, displays, connectors).
        design = json.loads(self._initial_json)
        n_comps = len(design.get("components", []))
        design["placement"]["positions"] = [None] * n_comps
        placement_order = list(self._placement_order)
        design["placement"]["placement_order"] = placement_order
        inf = float("inf")
        net_bbox = [[inf, -inf, inf, -inf, 0.0] for _ in range(self._n_nets)]
        placed_crtyd_boxes: list[tuple[float, float, float, float, bool]] = []
        running_clearance_mm2 = 0.0
        placed_xs: list[float] = []
        placed_ys: list[float] = []
        half = self.cfg.min_spacing_mm * 0.5

        for ci in self._locked_indices:
            lp_dict = self._locked_positions.get(ci)
            if lp_dict is None:
                continue
            design["placement"]["positions"][ci] = copy.deepcopy(lp_dict)
            px, py = float(lp_dict["position"][0]), float(lp_dict["position"][1])
            rot = float(lp_dict.get("rotation_deg", 0.0))
            bot = bool(lp_dict.get("bottom_layer", False))
            for net_idx, lx, ly in self._comp_net_pads[ci]:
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
            local_box = self._crtyd_aabb_cache.get((ci, rot))
            if local_box is None:
                local_box = _get_component_local_aabb(design["components"][ci], rot, 0.5)
            ax0 = px + local_box[0] - half
            ay0 = py + local_box[1] - half
            ax1 = px + local_box[2] + half
            ay1 = py + local_box[3] + half
            for bx0, by0, bx1, by1, b_bot in placed_crtyd_boxes:
                if b_bot != bot:
                    continue
                dx = (ax1 if ax1 < bx1 else bx1) - (ax0 if ax0 > bx0 else bx0)
                if dx > 0.0:
                    dy = (ay1 if ay1 < by1 else by1) - (ay0 if ay0 > by0 else by0)
                    if dy > 0.0:
                        running_clearance_mm2 += dx * dy
            placed_crtyd_boxes.append((ax0, ay0, ax1, ay1, bot))
            placed_xs.append(px)
            placed_ys.append(py)

        self.state = _EnvState(
            design_json="",
            design=design,
            H=self.H,
            W=self.W,
            placement_order=placement_order,
            step_idx=0,
            placed_count=0,
            net_bbox=net_bbox,
            placed_crtyd_boxes=placed_crtyd_boxes,
            running_clearance_mm2=running_clearance_mm2,
            placed_xs=placed_xs,
            placed_ys=placed_ys,
            mask_tier_counts={},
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
            - self.cfg.tier2_shaping_weight * costs.get("r_tier2", 0.0)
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
        locked = getattr(self, "_locked_indices", [])
        return list(locked) + list(self.state.placement_order[: self.state.step_idx])

    def current_semantics(self) -> DesignSemantics | None:
        return getattr(self, "_semantics", None)

    def compute_current_hpwl_map(self, action_mask: np.ndarray) -> np.ndarray:
        """Compute normalized per-action exact ΔHPWL map for the active component."""
        st = self.state
        if (
            st is None
            or st.step_idx >= len(st.placement_order)
            or st.net_bbox is None
            or not getattr(self, "_comp_net_pads", None)
        ):
            return np.zeros(self.n_rotations * self.H * self.W, dtype=np.float32)
        active_idx = st.placement_order[st.step_idx]
        return compute_action_hpwl_map(
            st.design["board"]["bounds"],
            st.H,
            st.W,
            float(self.grid_resolution_mm),
            self.n_rotations,
            action_mask,
            self._comp_net_pads[active_idx],
            st.net_bbox,
        )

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
            "mask_tier_counts": dict(st.mask_tier_counts) if st.mask_tier_counts else {},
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

        sem = getattr(self, "_semantics", None)
        rule_cfg = getattr(self, "_rule_cfg", None)
        if sem is not None and active_comp_idx is not None:
            dom_costs = step_domain_costs(st.design, active_comp_idx, sem, cfg=rule_cfg)
        else:
            dom_costs = {
                "c_decap": 0.0,
                "c_decap_active": 0.0,
                "c_bulk_cap": 0.0,
                "c_bulk_cap_active": 0.0,
                "c_protection": 0.0,
                "c_protection_active": 0.0,
                "c_domain_sep": 0.0,
                "c_domain_sep_active": 0.0,
                "c_crystal": 0.0,
                "c_crystal_active": 0.0,
                "c_edge_io": 0.0,
                "c_edge_io_active": 0.0,
                "c_diff_pair": 0.0,
                "c_diff_pair_active": 0.0,
                "c_thermal": 0.0,
                "c_thermal_active": 0.0,
            }

        r_tier2 = (
            float(getattr(self.cfg, "tier2_w_crystal", 1.0)) * dom_costs["c_crystal"]
            + float(getattr(self.cfg, "tier2_w_bulk_cap", 0.5)) * dom_costs["c_bulk_cap"]
            + float(getattr(self.cfg, "tier2_w_diff_pair", 1.0)) * dom_costs.get("c_diff_pair", 0.0)
            + float(getattr(self.cfg, "tier2_w_thermal", 0.0)) * dom_costs["c_thermal"]
        )

        out_costs = {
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
            # Tier 2 secondary electrical/DFM shaping (crystal, bulk cap, thermal).
            "r_tier2": r_tier2,
        }
        out_costs.update(dom_costs)
        return out_costs

    def _compute_mask(self, active_ref_des: str) -> np.ndarray:
        """Rotation-, layer-, and domain-aware hard mask over the placement grid.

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
        mask_geom = getattr(self.cfg, "mask_geometry", "courtyard_fallback")
        hv_cr = (
            float(getattr(self.cfg, "hv_creepage_mm", 2.0))
            if bool(getattr(self.cfg, "enforce_hv_creepage", False))
            else 0.0
        )
        mask, tier_name = compute_action_mask(
            self.state.design,
            active_comp_idx,
            self.H,
            self.W,
            res,
            self.cfg.min_spacing_mm,
            n_rotations=n_rot,
            active_bottom_layer=active_bot,
            mask_geometry=mask_geom,
            semantics=getattr(self, "_semantics", None),
            edge_clearance_mm=float(getattr(self.cfg, "edge_clearance_mm", 0.0)),
            enforce_keepouts=bool(getattr(self.cfg, "enforce_keepouts", True)),
            enforce_edge_parts=bool(getattr(self.cfg, "enforce_edge_parts", False)),
            edge_io_band_mm=float(getattr(self.cfg, "edge_io_band_mm", 3.5)),
            hv_creepage_mm=hv_cr,
            enforce_parent_rings=bool(getattr(self.cfg, "enforce_parent_rings", False)),
            decap_ring_mm=float(getattr(self.cfg, "decap_ring_mm", 8.0)),
            crystal_ring_mm=float(getattr(self.cfg, "crystal_ring_mm", 10.0)),
            protection_ring_mm=float(getattr(self.cfg, "protection_ring_mm", 14.0)),
            diff_pair_ring_mm=float(getattr(self.cfg, "diff_pair_ring_mm", 12.0)),
            return_tier=True,
        )
        if getattr(self.state, "mask_tier_counts", None) is None:
            self.state.mask_tier_counts = {}
        self.state.mask_tier_counts[tier_name] = self.state.mask_tier_counts.get(tier_name, 0) + 1
        return mask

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
