"""Per-rule PCB design metrics, scorecard, and incremental step-cost evaluators.

Evaluates both hard geometric rules and soft PCB engineering best practices:
  Hard / Geometric:
    1. edge_clearance  — non-edge parts inset >= edge_clearance_mm from outline
    2. keepout         — board forbids_placement keepouts + RF antenna keepouts
    3. hv_creepage     — extra creepage/clearance between HV and LV components
    4. edge_io         — edge-mounted parts sitting along the board perimeter

  Soft / Electrical & DFM:
    5. decap           — small power-GND caps close to nearest IC power pin on same rail
    6. bulk_cap        — bulk/electrolytic caps close to regulator or power connector
    7. protection      — ESD/TVS/fuses near connector pin AND ordered connector -> prot -> IC
    8. domain_sep      — analog vs noisy (switching power / RF) domain separation
    9. crystal         — crystal/oscillator close to connected IC clock pins
   10. diff_pair       — differential-pair HPWL length symmetry
   11. orient          — consistent axis orientation within functional clusters
   12. thermal         — thermal spacing between heat-dissipating ICs / regulators

All functions are pure Python on the SCPT PcbDesign dict + DesignSemantics so
they can be evaluated identically on expert layouts, random baselines, BC-only
checkpoints, PPO checkpoints, and step-by-step inside PcbPlacementEnv.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from scpt.semantics import DesignSemantics, annotate_design_semantics
from scpt.training.data import functional_clusters


@dataclass
class RuleConfig:
    """Physical distance thresholds (mm) for PCB design rule evaluation."""
    edge_clearance_mm: float = 0.5
    edge_io_margin_mm: float = 3.0
    hv_creepage_mm: float = 2.0
    decap_radius_mm: float = 2.0
    bulk_cap_radius_mm: float = 8.0
    protection_radius_mm: float = 5.0
    crystal_radius_mm: float = 5.0
    domain_sep_mm: float = 4.0
    thermal_radius_mm: float = 3.0


# ---------------------------------------------------------------------------
# Geometry helpers (consistent with Rust geometry.rs and pcb_env.py)
# ---------------------------------------------------------------------------

def _rotate_xy(x: float, y: float, rot_deg: float) -> tuple[float, float]:
    if rot_deg == 0.0:
        return x, y
    rad = math.radians(-rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    return x * c - y * s, x * s + y * c


def _comp_world_aabb(
    comp: dict[str, Any],
    pos: dict[str, Any],
    expand_mm: float = 0.0,
) -> tuple[float, float, float, float]:
    px, py = float(pos["position"][0]), float(pos["position"][1])
    rot = float(pos.get("rotation_deg", 0.0))
    pts = comp.get("footprint", {}).get("courtyard", {}).get("points", [])
    if pts:
        rxs = []
        rys = []
        for pt in pts:
            rx, ry = _rotate_xy(float(pt[0]), float(pt[1]), rot)
            rxs.append(px + rx)
            rys.append(py + ry)
        x0, x1, y0, y1 = min(rxs), max(rxs), min(rys), max(rys)
    else:
        pads = comp.get("footprint", {}).get("pads", [])
        if pads:
            rxs = []
            rys = []
            for p in pads:
                lp = p.get("local_pos", (0.0, 0.0))
                rx, ry = _rotate_xy(float(lp[0]), float(lp[1]), rot)
                rxs.append(px + rx)
                rys.append(py + ry)
            x0, x1 = min(rxs) - 0.25, max(rxs) + 0.25
            y0, y1 = min(rys) - 0.25, max(rys) + 0.25
        else:
            x0, x1 = px - 0.5, px + 0.5
            y0, y1 = py - 0.5, py + 0.5
    return x0 - expand_mm, y0 - expand_mm, x1 + expand_mm, y1 + expand_mm


def _pad_world_xy(
    comp: dict[str, Any],
    pad_idx: int,
    pos: dict[str, Any],
) -> tuple[float, float]:
    px, py = float(pos["position"][0]), float(pos["position"][1])
    rot = float(pos.get("rotation_deg", 0.0))
    pads = comp.get("footprint", {}).get("pads", [])
    if 0 <= pad_idx < len(pads):
        lp = pads[pad_idx].get("local_pos", (0.0, 0.0))
        rx, ry = _rotate_xy(float(lp[0]), float(lp[1]), rot)
        return px + rx, py + ry
    return px, py


def _aabb_overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    dx = min(a[2], b[2]) - max(a[0], b[0])
    if dx <= 0.0:
        return 0.0
    dy = min(a[3], b[3]) - max(a[1], b[1])
    if dy <= 0.0:
        return 0.0
    return dx * dy


def _aabb_distance(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy)


def _poly_aabb(pts: list[Any]) -> tuple[float, float, float, float] | None:
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _world_antenna_keepout_box(
    comp_sem,
    pos: dict[str, Any],
) -> tuple[float, float, float, float] | None:
    """Project an RF module's local antenna overhang + front clearance into world AABB."""
    spec = comp_sem.antenna_keepout
    if spec is None:
        return None
    px, py = float(pos["position"][0]), float(pos["position"][1])
    rot = float(pos.get("rotation_deg", 0.0))
    lx0, ly0, lx1, ly1 = spec.local_box
    nx, ny = spec.outward_normal
    fc = spec.front_clearance_mm
    # Extend box forward by front_clearance_mm along outward normal
    ex0 = lx0 + min(0.0, nx * fc)
    ex1 = lx1 + max(0.0, nx * fc)
    ey0 = ly0 + min(0.0, ny * fc)
    ey1 = ly1 + max(0.0, ny * fc)
    corners = [(ex0, ey0), (ex1, ey0), (ex1, ey1), (ex0, ey1)]
    wxs = []
    wys = []
    for cx, cy in corners:
        rx, ry = _rotate_xy(cx, cy, rot)
        wxs.append(px + rx)
        wys.append(py + ry)
    return min(wxs), min(wys), max(wxs), max(wys)


def placement_keepout_boxes(
    design: dict[str, Any],
    semantics: DesignSemantics | None = None,
    include_rf_antenna_keepouts: bool = True,
) -> list[tuple[tuple[float, float, float, float], set[bool], int | None]]:
    """Return list of `(world_aabb, affected_bottom_layers, owner_comp_idx_or_None)`.

    `owner_comp_idx` is set for RF-module derived antenna keepouts so the RF module
    itself is not blocked by its own antenna zone while all other parts are.
    """
    out: list[tuple[tuple[float, float, float, float], set[bool], int | None]] = []
    for ko in design.get("board", {}).get("keepouts", []):
        if not ko.get("forbids_placement", False):
            continue
        pts = ko.get("polygon", {}).get("points", [])
        box = _poly_aabb(pts)
        if box is None or (box[2] - box[0]) < 0.2 or (box[3] - box[1]) < 0.2:
            continue
        layers_raw = ko.get("layers", [])
        if isinstance(layers_raw, dict):
            layers_raw = list(layers_raw.values())
        sides: set[bool] = set()
        for l in layers_raw:
            ls = str(l).lower()
            if "f_cu" in ls or "f.cu" in ls:
                sides.add(False)
            if "b_cu" in ls or "b.cu" in ls:
                sides.add(True)
        if not sides:
            sides = {False, True}
        out.append((box, sides, None))

    if include_rf_antenna_keepouts and semantics is not None:
        positions = design.get("placement", {}).get("positions", [])
        for cs in semantics.components:
            if cs.antenna_keepout is None:
                continue
            if cs.comp_idx < len(positions) and positions[cs.comp_idx] is not None:
                box = _world_antenna_keepout_box(cs, positions[cs.comp_idx])
                if box is not None:
                    # Antenna keepouts forbid components on BOTH sides of the board
                    out.append((box, {False, True}, cs.comp_idx))
    return out


# ---------------------------------------------------------------------------
# Full-board per-rule scorecard
# ---------------------------------------------------------------------------

def evaluate_board_rules(
    design: dict[str, Any],
    semantics: DesignSemantics | None = None,
    cfg: RuleConfig | None = None,
) -> dict[str, Any]:
    """Compute a complete per-rule PCB engineering scorecard on ``design``.

    Returns a flat dict of both physical (mm / mm² / rate) metrics and
    scale-invariant normalized costs (`c_*`) ready for constraint calibration
    and eval reporting.
    """
    rcfg = cfg or RuleConfig()
    sem = semantics if semantics is not None else annotate_design_semantics(design)
    components = design.get("components", [])
    positions = design.get("placement", {}).get("positions", [])
    nets = design.get("nets", [])
    bounds = design.get("board", {}).get("bounds", {"x": 0.0, "y": 0.0, "w": 100.0, "h": 100.0})
    bx, by = float(bounds.get("x", 0.0)), float(bounds.get("y", 0.0))
    bw, bh = max(float(bounds.get("w", 1.0)), 1.0), max(float(bounds.get("h", 1.0)), 1.0)
    board_area = bw * bh
    board_diag = math.hypot(bw, bh)

    placed_indices = [
        i for i in range(len(components))
        if i < len(positions) and positions[i] is not None
    ]
    aabbs: dict[int, tuple[float, float, float, float]] = {
        i: _comp_world_aabb(components[i], positions[i], 0.0)
        for i in placed_indices
    }

    # --- 1. Board-edge clearance (non-edge, non-mechanical parts) ---
    edge_viols_mm: list[float] = []
    n_edge_checked = 0
    for i in placed_indices:
        cs = sem.components[i]
        if cs.is_edge_part or cs.role in ("mechanical", "connector", "rf_module", "display"):
            continue
        n_edge_checked += 1
        x0, y0, x1, y1 = aabbs[i]
        min_margin = min(x0 - bx, (bx + bw) - x1, y0 - by, (by + bh) - y1)
        viol = max(0.0, rcfg.edge_clearance_mm - min_margin)
        edge_viols_mm.append(viol)
    edge_clr_viol_mean_mm = (sum(edge_viols_mm) / len(edge_viols_mm)) if edge_viols_mm else 0.0
    edge_clr_viol_count = sum(1 for v in edge_viols_mm if v > 1e-3)

    # --- 2. Keep-out zones (board placement keepouts + RF antenna keepouts) ---
    ko_boxes = placement_keepout_boxes(design, sem, include_rf_antenna_keepouts=True)
    ko_overlap_mm2 = 0.0
    ko_viol_parts = 0
    for i in placed_indices:
        cs = sem.components[i]
        bot = bool(positions[i].get("bottom_layer", False))
        part_ov = 0.0
        for box, sides, owner in ko_boxes:
            if owner == i:
                continue
            if owner is None and cs.role == "rf_module":
                # RF modules naturally extend their own antenna over board antenna keepouts
                continue
            if bot not in sides:
                continue
            part_ov += _aabb_overlap_area(aabbs[i], box)
        if part_ov > 1e-4:
            ko_viol_parts += 1
            ko_overlap_mm2 += part_ov

    # RF antenna outward-normal facing check (should point toward nearest edge)
    rf_facing_checked = 0
    rf_facing_viols = 0
    for i in placed_indices:
        cs = sem.components[i]
        if cs.antenna_keepout is None:
            continue
        rf_facing_checked += 1
        pos = positions[i]
        px, py = float(pos["position"][0]), float(pos["position"][1])
        rot = float(pos.get("rotation_deg", 0.0))
        nx, ny = _rotate_xy(cs.antenna_keepout.outward_normal[0], cs.antenna_keepout.outward_normal[1], rot)
        # Distance to board edge in the direction of the antenna normal vs opposite
        d_left = px - bx
        d_right = (bx + bw) - px
        d_top = py - by
        d_bot = (by + bh) - py
        if abs(nx) >= abs(ny):
            d_front = d_right if nx > 0 else d_left
            d_back = d_left if nx > 0 else d_right
        else:
            d_front = d_bot if ny > 0 else d_top
            d_back = d_top if ny > 0 else d_bot
        if d_front > d_back + 5.0 and d_front > 15.0:
            rf_facing_viols += 1

    # --- 3. HV-LV creepage ---
    hv_parts = [i for i in placed_indices if sem.components[i].has_high_voltage]
    lv_parts = [i for i in placed_indices if not sem.components[i].has_high_voltage]
    hv_viol_mm2 = 0.0
    hv_viol_pairs = 0
    if hv_parts and lv_parts:
        half_cr = rcfg.hv_creepage_mm * 0.5
        for hi in hv_parts:
            ha = _comp_world_aabb(components[hi], positions[hi], half_cr)
            h_bot = bool(positions[hi].get("bottom_layer", False))
            for li in lv_parts:
                if bool(positions[li].get("bottom_layer", False)) != h_bot:
                    continue
                la = _comp_world_aabb(components[li], positions[li], half_cr)
                ov = _aabb_overlap_area(ha, la)
                if ov > 1e-4:
                    hv_viol_mm2 += ov
                    hv_viol_pairs += 1

    # --- 4. Edge-mounted I/O perimeter distance ---
    edge_io_dists_mm: list[float] = []
    edge_io_excess_mm: list[float] = []
    for i in placed_indices:
        if not sem.components[i].is_edge_part:
            continue
        x0, y0, x1, y1 = aabbs[i]
        d_edge = max(0.0, min(x0 - bx, (bx + bw) - x1, y0 - by, (by + bh) - y1))
        edge_io_dists_mm.append(d_edge)
        edge_io_excess_mm.append(max(0.0, d_edge - rcfg.edge_io_margin_mm))

    # --- 5. Decoupling cap -> nearest IC power pin on same rail ---
    decap_dists_mm: list[float] = []
    decap_excess_mm: list[float] = []
    for link in sem.decap_links:
        ci = link.cap_idx
        if ci not in aabbs:
            continue
        c_xy = (float(positions[ci]["position"][0]), float(positions[ci]["position"][1]))
        best_d = float("inf")
        for ic_idx, ic_pad_idx in link.parent_power_pads:
            if ic_idx not in aabbs:
                continue
            p_xy = _pad_world_xy(components[ic_idx], ic_pad_idx, positions[ic_idx])
            d = math.hypot(c_xy[0] - p_xy[0], c_xy[1] - p_xy[1])
            if d < best_d:
                best_d = d
        if math.isfinite(best_d):
            decap_dists_mm.append(best_d)
            decap_excess_mm.append(max(0.0, best_d - rcfg.decap_radius_mm))

    # --- 6. Bulk cap -> nearest regulator / power-entry connector ---
    bulk_dists_mm: list[float] = []
    bulk_excess_mm: list[float] = []
    for link in sem.bulk_cap_links:
        ci = link.cap_idx
        if ci not in aabbs:
            continue
        best_d = float("inf")
        for pid in link.parent_indices:
            if pid not in aabbs:
                continue
            d = _aabb_distance(aabbs[ci], aabbs[pid])
            if d < best_d:
                best_d = d
        if math.isfinite(best_d):
            bulk_dists_mm.append(best_d)
            bulk_excess_mm.append(max(0.0, best_d - rcfg.bulk_cap_radius_mm))

    # --- 7. Protection parts (ESD/TVS/fuse) -> connector pin + topological order ---
    prot_dists_mm: list[float] = []
    prot_excess_mm: list[float] = []
    prot_order_checked = 0
    prot_order_viols = 0
    for link in sem.protection_links:
        pi = link.prot_idx
        ci = link.connector_idx
        if pi not in aabbs or ci not in aabbs:
            continue
        p_xy = (float(positions[pi]["position"][0]), float(positions[pi]["position"][1]))
        c_xy = _pad_world_xy(components[ci], link.connector_pad_idx, positions[ci])
        d_cp = math.hypot(p_xy[0] - c_xy[0], p_xy[1] - c_xy[1])
        prot_dists_mm.append(d_cp)
        prot_excess_mm.append(max(0.0, d_cp - rcfg.protection_radius_mm))

        # Check ordering: connector -> protection -> IC
        for ic_idx in link.downstream_ic_indices:
            if ic_idx not in aabbs:
                continue
            prot_order_checked += 1
            ic_xy = (float(positions[ic_idx]["position"][0]), float(positions[ic_idx]["position"][1]))
            d_ci = math.hypot(ic_xy[0] - c_xy[0], ic_xy[1] - c_xy[1])
            # Violation if protection is farther from connector than the IC it protects!
            if d_cp > d_ci + 1.0:
                prot_order_viols += 1

    # --- 8. Domain separation (analog vs noisy power/RF) ---
    # Penalise overlap between domain bounding outlines AND cross-domain parts
    # sitting strictly inside the opposing domain's region (requiring >=2 parts
    # to define an opposing region so an LDO beside its analog IC isn't penalized).
    analog_ids = [i for i in placed_indices if sem.components[i].domain == "analog"]
    noisy_ids = [i for i in placed_indices if sem.components[i].domain in ("power", "rf")]
    domain_hull_ov_frac = 0.0
    domain_intrusion_rate = 0.0
    if analog_ids and noisy_ids:
        a_hull = (
            min(aabbs[i][0] for i in analog_ids),
            min(aabbs[i][1] for i in analog_ids),
            max(aabbs[i][2] for i in analog_ids),
            max(aabbs[i][3] for i in analog_ids),
        )
        n_hull = (
            min(aabbs[i][0] for i in noisy_ids),
            min(aabbs[i][1] for i in noisy_ids),
            max(aabbs[i][2] for i in noisy_ids),
            max(aabbs[i][3] for i in noisy_ids),
        )
        domain_hull_ov_frac = _aabb_overlap_area(a_hull, n_hull) / board_area
        intrusions = 0
        checked = 0
        if len(noisy_ids) >= 2:
            for ai in analog_ids:
                cx = float(positions[ai]["position"][0])
                cy = float(positions[ai]["position"][1])
                checked += 1
                if n_hull[0] <= cx <= n_hull[2] and n_hull[1] <= cy <= n_hull[3]:
                    intrusions += 1
        if len(analog_ids) >= 2:
            for ni in noisy_ids:
                cx = float(positions[ni]["position"][0])
                cy = float(positions[ni]["position"][1])
                checked += 1
                if a_hull[0] <= cx <= a_hull[2] and a_hull[1] <= cy <= a_hull[3]:
                    intrusions += 1
        domain_intrusion_rate = (intrusions / checked) if checked > 0 else 0.0

    # --- 9. Crystal -> connected IC clock pins ---
    xtal_dists_mm: list[float] = []
    xtal_excess_mm: list[float] = []
    for link in sem.crystal_links:
        xi = link.crystal_idx
        ic_idx = link.parent_ic_idx
        if xi not in aabbs or ic_idx not in aabbs:
            continue
        x_xy = (float(positions[xi]["position"][0]), float(positions[xi]["position"][1]))
        best_d = float("inf")
        for pad_idx in link.ic_pad_indices:
            p_xy = _pad_world_xy(components[ic_idx], pad_idx, positions[ic_idx])
            d = math.hypot(x_xy[0] - p_xy[0], x_xy[1] - p_xy[1])
            if d < best_d:
                best_d = d
        if math.isfinite(best_d):
            xtal_dists_mm.append(best_d)
            xtal_excess_mm.append(max(0.0, best_d - rcfg.crystal_radius_mm))

    # --- 10. Differential-pair length symmetry ---
    net_hpwl: dict[str, float] = {}
    for net in nets:
        pts_w = []
        for pr in net.get("pads", []):
            if isinstance(pr, (list, tuple)) and len(pr) >= 2:
                ci, pi = int(pr[0]), int(pr[1])
                if ci in aabbs:
                    pts_w.append(_pad_world_xy(components[ci], pi, positions[ci]))
        if len(pts_w) >= 2:
            xs = [p[0] for p in pts_w]
            ys = [p[1] for p in pts_w]
            net_hpwl[net.get("name", "")] = (max(xs) - min(xs)) + (max(ys) - min(ys))

    seen_dp: set[tuple[str, str]] = set()
    dp_asym_mm: list[float] = []
    for net in nets:
        nm = net.get("name", "")
        partner = net.get("diff_pair_id")
        if not partner or nm not in net_hpwl or partner not in net_hpwl:
            continue
        key = tuple(sorted((nm, partner)))
        if key in seen_dp:
            continue
        seen_dp.add(key)
        dp_asym_mm.append(abs(net_hpwl[nm] - net_hpwl[partner]))

    # --- 11. Orientation axis consistency among same-role passives within clusters ---
    # Comparing a 64-pin QFP IC at 0° to a 0402 resistor at 90° is meaningless;
    # only check axis alignment across 2-pin passives of the same role in a cluster.
    clusters = functional_clusters(design) if components else []
    passive_orient_roles = {"passive", "decap", "inductor", "esd_tvs", "fuse"}
    by_cluster_role: dict[tuple[int, str], list[int]] = {}
    for i in placed_indices:
        if i < len(clusters) and sem.components[i].role in passive_orient_roles:
            by_cluster_role.setdefault((clusters[i], sem.components[i].role), []).append(i)
    orient_mismatches = 0
    orient_checked = 0
    for members in by_cluster_role.values():
        if len(members) < 2:
            continue
        # Horizontal (0/180) vs Vertical (90/270) axis
        axes = [int(round(float(positions[i].get("rotation_deg", 0.0)) / 90.0)) % 2 for i in members]
        n0 = axes.count(0)
        n1 = len(axes) - n0
        orient_mismatches += min(n0, n1)
        orient_checked += len(axes)
    orient_inconsistency = (2.0 * orient_mismatches / orient_checked) if orient_checked > 0 else 0.0

    # --- 12. Thermal crowding between power-dissipating heat sources ---
    hot_ids = [
        i for i in placed_indices
        if sem.components[i].role in ("regulator", "rf_module")
        or (sem.components[i].role == "ic" and sem.components[i].domain == "power")
    ]
    thermal_penalties: list[float] = []
    for idx_a in range(len(hot_ids)):
        ia = hot_ids[idx_a]
        for ib in hot_ids[idx_a + 1:]:
            if bool(positions[ia].get("bottom_layer", False)) != bool(positions[ib].get("bottom_layer", False)):
                continue
            d = _aabb_distance(aabbs[ia], aabbs[ib])
            if d < rcfg.thermal_radius_mm:
                thermal_penalties.append((rcfg.thermal_radius_mm - d) / rcfg.thermal_radius_mm)
    thermal_crowding = (sum(thermal_penalties) / max(len(hot_ids), 1)) if len(hot_ids) >= 2 else 0.0

    # Aggregate normalized costs (all >= 0, dimensionless, 0 = fully satisfied)
    decap_mean_mm = (sum(decap_dists_mm) / len(decap_dists_mm)) if decap_dists_mm else None
    decap_excess_mean_mm = (sum(decap_excess_mm) / len(decap_excess_mm)) if decap_excess_mm else 0.0
    bulk_mean_mm = (sum(bulk_dists_mm) / len(bulk_dists_mm)) if bulk_dists_mm else None
    bulk_excess_mean_mm = (sum(bulk_excess_mm) / len(bulk_excess_mm)) if bulk_excess_mm else 0.0
    prot_mean_mm = (sum(prot_dists_mm) / len(prot_dists_mm)) if prot_dists_mm else None
    prot_excess_mean_mm = (sum(prot_excess_mm) / len(prot_excess_mm)) if prot_excess_mm else 0.0
    prot_order_viol_rate = (prot_order_viols / prot_order_checked) if prot_order_checked > 0 else 0.0
    xtal_mean_mm = (sum(xtal_dists_mm) / len(xtal_dists_mm)) if xtal_dists_mm else None
    xtal_excess_mean_mm = (sum(xtal_excess_mm) / len(xtal_excess_mm)) if xtal_excess_mm else 0.0
    dp_asym_mean_mm = (sum(dp_asym_mm) / len(dp_asym_mm)) if dp_asym_mm else None
    edge_io_mean_mm = (sum(edge_io_dists_mm) / len(edge_io_dists_mm)) if edge_io_dists_mm else None
    edge_io_excess_mean_mm = (sum(edge_io_excess_mm) / len(edge_io_excess_mm)) if edge_io_excess_mm else 0.0

    c_edge_clearance = edge_clr_viol_mean_mm / max(rcfg.edge_clearance_mm, 0.1)
    c_keepout = ko_overlap_mm2 / board_area
    c_hv_creepage = hv_viol_mm2 / board_area
    c_edge_io = edge_io_excess_mean_mm / board_diag
    c_decap = decap_excess_mean_mm / board_diag
    c_bulk_cap = bulk_excess_mean_mm / board_diag
    c_protection = (prot_excess_mean_mm / board_diag) + 0.5 * prot_order_viol_rate
    c_domain_sep = 0.5 * domain_hull_ov_frac + 0.5 * domain_intrusion_rate
    c_crystal = xtal_excess_mean_mm / board_diag
    c_diff_pair = ((dp_asym_mean_mm or 0.0) / board_diag)
    c_orient = orient_inconsistency
    c_thermal = thermal_crowding

    return {
        # Counts (applicability on this board)
        "n_edge_checked": n_edge_checked,
        "n_keepout_zones": len(ko_boxes),
        "n_hv_parts": len(hv_parts),
        "n_edge_io": len(edge_io_dists_mm),
        "n_decap": len(decap_dists_mm),
        "n_bulk_cap": len(bulk_dists_mm),
        "n_protection": len(prot_dists_mm),
        "n_protection_order_checked": prot_order_checked,
        "n_analog": len(analog_ids),
        "n_noisy": len(noisy_ids),
        "n_crystal": len(xtal_dists_mm),
        "n_diff_pairs": len(dp_asym_mm),
        "n_hot_parts": len(hot_ids),
        # Physical metrics
        "edge_clearance_viol_mm": round(edge_clr_viol_mean_mm, 4),
        "edge_clearance_viol_count": edge_clr_viol_count,
        "keepout_overlap_mm2": round(ko_overlap_mm2, 3),
        "keepout_viol_parts": ko_viol_parts,
        "rf_antenna_facing_viol_rate": (rf_facing_viols / rf_facing_checked) if rf_facing_checked > 0 else 0.0,
        "hv_creepage_viol_mm2": round(hv_viol_mm2, 3),
        "hv_creepage_viol_pairs": hv_viol_pairs,
        "edge_io_mean_mm": round(edge_io_mean_mm, 3) if edge_io_mean_mm is not None else None,
        "decap_mean_dist_mm": round(decap_mean_mm, 3) if decap_mean_mm is not None else None,
        "decap_excess_mm": round(decap_excess_mean_mm, 3),
        "bulk_cap_mean_dist_mm": round(bulk_mean_mm, 3) if bulk_mean_mm is not None else None,
        "protection_mean_dist_mm": round(prot_mean_mm, 3) if prot_mean_mm is not None else None,
        "protection_order_viol_rate": round(prot_order_viol_rate, 4),
        "domain_hull_overlap_frac": round(domain_hull_ov_frac, 4),
        "domain_intrusion_rate": round(domain_intrusion_rate, 4),
        "crystal_mean_dist_mm": round(xtal_mean_mm, 3) if xtal_mean_mm is not None else None,
        "diff_pair_asym_mm": round(dp_asym_mean_mm, 3) if dp_asym_mean_mm is not None else None,
        "orient_inconsistency": round(orient_inconsistency, 4),
        "thermal_crowding": round(thermal_crowding, 4),
        # Normalized dimensionless rule costs
        "c_edge_clearance": c_edge_clearance,
        "c_keepout": c_keepout,
        "c_hv_creepage": c_hv_creepage,
        "c_edge_io": c_edge_io,
        "c_decap": c_decap,
        "c_bulk_cap": c_bulk_cap,
        "c_protection": c_protection,
        "c_domain_sep": c_domain_sep,
        "c_crystal": c_crystal,
        "c_diff_pair": c_diff_pair,
        "c_orient": c_orient,
        "c_thermal": c_thermal,
    }


def step_domain_costs(
    design: dict[str, Any],
    active_idx: int,
    semantics: DesignSemantics,
    cfg: RuleConfig | None = None,
) -> dict[str, float]:
    """Fast O(deg) incremental soft-rule costs for placing ``active_idx``.

    Only evaluates the rules directly touched by ``active_idx`` so per-step
    overhead inside ``PcbPlacementEnv.step()`` stays negligible (< 0.1 ms).
    """
    rcfg = cfg or RuleConfig()
    components = design.get("components", [])
    positions = design.get("placement", {}).get("positions", [])
    if active_idx >= len(positions) or positions[active_idx] is None:
        return {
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

    bounds = design.get("board", {}).get("bounds", {"x": 0.0, "y": 0.0, "w": 100.0, "h": 100.0})
    bx, by = float(bounds.get("x", 0.0)), float(bounds.get("y", 0.0))
    bw, bh = max(float(bounds.get("w", 1.0)), 1.0), max(float(bounds.get("h", 1.0)), 1.0)
    board_diag = math.hypot(bw, bh)
    pos = positions[active_idx]
    ax, ay = float(pos["position"][0]), float(pos["position"][1])
    a_bot = bool(pos.get("bottom_layer", False))
    a_box = _comp_world_aabb(components[active_idx], pos, 0.0)
    cs = semantics.components[active_idx]

    c_decap = 0.0
    c_decap_active = 0.0
    if cs.role == "decap":
        for link in semantics.decap_links:
            if link.cap_idx != active_idx:
                continue
            best_d = float("inf")
            for ic_idx, ic_pad_idx in link.parent_power_pads:
                if ic_idx < len(positions) and positions[ic_idx] is not None:
                    px, py = _pad_world_xy(components[ic_idx], ic_pad_idx, positions[ic_idx])
                    d = math.hypot(ax - px, ay - py)
                    if d < best_d:
                        best_d = d
            if math.isfinite(best_d):
                c_decap = max(0.0, best_d - rcfg.decap_radius_mm) / board_diag
                c_decap_active = 1.0
            break

    c_bulk_cap = 0.0
    c_bulk_cap_active = 0.0
    if cs.role == "bulk_cap":
        for link in semantics.bulk_cap_links:
            if link.cap_idx != active_idx:
                continue
            best_d = float("inf")
            for pid in link.parent_indices:
                if pid < len(positions) and positions[pid] is not None:
                    d = _aabb_distance(a_box, _comp_world_aabb(components[pid], positions[pid], 0.0))
                    if d < best_d:
                        best_d = d
            if math.isfinite(best_d):
                c_bulk_cap = max(0.0, best_d - rcfg.bulk_cap_radius_mm) / board_diag
                c_bulk_cap_active = 1.0
            break

    c_protection = 0.0
    c_protection_active = 0.0
    if cs.role in ("esd_tvs", "fuse"):
        p_terms = []
        for link in semantics.protection_links:
            if link.prot_idx != active_idx:
                continue
            ci = link.connector_idx
            if ci >= len(positions) or positions[ci] is None:
                continue
            cx, cy = _pad_world_xy(components[ci], link.connector_pad_idx, positions[ci])
            d_cp = math.hypot(ax - cx, ay - cy)
            term = max(0.0, d_cp - rcfg.protection_radius_mm) / board_diag
            for ic_idx in link.downstream_ic_indices:
                if ic_idx < len(positions) and positions[ic_idx] is not None:
                    ic_xy = positions[ic_idx]["position"]
                    d_ci = math.hypot(float(ic_xy[0]) - cx, float(ic_xy[1]) - cy)
                    if d_cp > d_ci + 1.0:
                        term += 0.5
                        break
            p_terms.append(term)
        if p_terms:
            c_protection = sum(p_terms) / len(p_terms)
            c_protection_active = 1.0
    elif cs.role in ("ic", "regulator", "rf_module"):
        # If protection parts were placed before this downstream IC (e.g. under
        # parent-first ordering right after a locked connector), check the
        # connector -> protection -> IC ordering now that the IC has a pose.
        order_viols = 0
        order_checked = 0
        for link in semantics.protection_links:
            if active_idx not in link.downstream_ic_indices:
                continue
            pi = link.prot_idx
            ci = link.connector_idx
            if pi >= len(positions) or positions[pi] is None:
                continue
            if ci >= len(positions) or positions[ci] is None:
                continue
            cx, cy = _pad_world_xy(components[ci], link.connector_pad_idx, positions[ci])
            px, py = float(positions[pi]["position"][0]), float(positions[pi]["position"][1])
            d_cp = math.hypot(px - cx, py - cy)
            d_ci = math.hypot(ax - cx, ay - cy)
            order_checked += 1
            if d_cp > d_ci + 1.0:
                order_viols += 1
        if order_checked > 0:
            c_protection = 0.5 * (order_viols / order_checked)
            c_protection_active = 1.0

    c_crystal = 0.0
    c_crystal_active = 0.0
    if cs.role == "crystal":
        for link in semantics.crystal_links:
            if link.crystal_idx != active_idx:
                continue
            ic_idx = link.parent_ic_idx
            if ic_idx < len(positions) and positions[ic_idx] is not None:
                best_d = float("inf")
                for pad_idx in link.ic_pad_indices:
                    px, py = _pad_world_xy(components[ic_idx], pad_idx, positions[ic_idx])
                    d = math.hypot(ax - px, ay - py)
                    if d < best_d:
                        best_d = d
                if math.isfinite(best_d):
                    c_crystal = max(0.0, best_d - rcfg.crystal_radius_mm) / board_diag
                    c_crystal_active = 1.0
            break

    c_domain_sep = 0.0
    c_domain_sep_active = 0.0
    if cs.domain in ("analog", "power", "rf"):
        board_area = bw * bh
        own_domains = ("analog",) if cs.domain == "analog" else ("power", "rf")
        opp_domains = ("power", "rf") if cs.domain == "analog" else ("analog",)
        own_prev_boxes = []
        opp_boxes = []
        for oi, op in enumerate(positions):
            if op is None or oi == active_idx:
                continue
            dom = semantics.components[oi].domain
            if dom in own_domains:
                own_prev_boxes.append(_comp_world_aabb(components[oi], op, 0.0))
            elif dom in opp_domains:
                opp_boxes.append(_comp_world_aabb(components[oi], op, 0.0))
        if opp_boxes:
            opp_hull = (
                min(b[0] for b in opp_boxes),
                min(b[1] for b in opp_boxes),
                max(b[2] for b in opp_boxes),
                max(b[3] for b in opp_boxes),
            )
            prev_ov = 0.0
            if own_prev_boxes:
                prev_hull = (
                    min(b[0] for b in own_prev_boxes),
                    min(b[1] for b in own_prev_boxes),
                    max(b[2] for b in own_prev_boxes),
                    max(b[3] for b in own_prev_boxes),
                )
                prev_ov = _aabb_overlap_area(prev_hull, opp_hull) / board_area
                new_hull = (
                    min(prev_hull[0], a_box[0]),
                    min(prev_hull[1], a_box[1]),
                    max(prev_hull[2], a_box[2]),
                    max(prev_hull[3], a_box[3]),
                )
            else:
                new_hull = a_box
            new_ov = _aabb_overlap_area(new_hull, opp_hull) / board_area
            delta_ov = max(0.0, new_ov - prev_ov)
            inside = 0.0
            if len(opp_boxes) >= 2 and (opp_hull[0] <= ax <= opp_hull[2] and opp_hull[1] <= ay <= opp_hull[3]):
                inside = 1.0
            c_domain_sep = 0.5 * delta_ov + 0.5 * inside
            c_domain_sep_active = 1.0

    c_edge_io = 0.0
    c_edge_io_active = 0.0
    if cs.is_edge_part:
        x0, y0, x1, y1 = a_box
        d_edge = max(0.0, min(x0 - bx, (bx + bw) - x1, y0 - by, (by + bh) - y1))
        c_edge_io = max(0.0, d_edge - rcfg.edge_io_margin_mm) / board_diag
        c_edge_io_active = 1.0

    c_diff_pair = 0.0
    c_diff_pair_active = 0.0
    nets_all = design.get("nets", [])
    if nets_all:
        # Check whether active_idx participates in any differential pair net
        # whose partner net already has >= 2 placed pads.
        dp_asyms: list[float] = []
        net_by_name_local: dict[str, dict[str, Any]] | None = None
        for net in nets_all:
            partner_name = net.get("diff_pair_id")
            if not partner_name:
                continue
            pads_a = net.get("pads", [])
            if not any(isinstance(pr, (list, tuple)) and len(pr) >= 2 and int(pr[0]) == active_idx for pr in pads_a):
                continue
            if net_by_name_local is None:
                net_by_name_local = {n.get("name", ""): n for n in nets_all if n.get("name")}
            partner_net = net_by_name_local.get(partner_name)
            if partner_net is None:
                continue
            pts_a = [
                _pad_world_xy(components[int(pr[0])], int(pr[1]), positions[int(pr[0])])
                for pr in pads_a
                if isinstance(pr, (list, tuple)) and len(pr) >= 2
                and 0 <= int(pr[0]) < len(positions) and positions[int(pr[0])] is not None
            ]
            pts_b = [
                _pad_world_xy(components[int(pr[0])], int(pr[1]), positions[int(pr[0])])
                for pr in partner_net.get("pads", [])
                if isinstance(pr, (list, tuple)) and len(pr) >= 2
                and 0 <= int(pr[0]) < len(positions) and positions[int(pr[0])] is not None
            ]
            if len(pts_a) >= 2 and len(pts_b) >= 2:
                ha = (max(p[0] for p in pts_a) - min(p[0] for p in pts_a)) + (max(p[1] for p in pts_a) - min(p[1] for p in pts_a))
                hb = (max(p[0] for p in pts_b) - min(p[0] for p in pts_b)) + (max(p[1] for p in pts_b) - min(p[1] for p in pts_b))
                dp_asyms.append(abs(ha - hb) / board_diag)
        if dp_asyms:
            c_diff_pair = sum(dp_asyms) / len(dp_asyms)
            c_diff_pair_active = 1.0

    c_thermal = 0.0
    c_thermal_active = 0.0
    is_hot = (
        cs.role in ("regulator", "rf_module")
        or (cs.role == "ic" and cs.domain == "power")
    )
    if is_hot:
        other_hot_present = False
        for oi, op in enumerate(positions):
            if op is None or oi == active_idx or bool(op.get("bottom_layer", False)) != a_bot:
                continue
            ocs = semantics.components[oi]
            o_hot = (
                ocs.role in ("regulator", "rf_module")
                or (ocs.role == "ic" and ocs.domain == "power")
            )
            if not o_hot:
                continue
            other_hot_present = True
            d = _aabb_distance(a_box, _comp_world_aabb(components[oi], op, 0.0))
            if d < rcfg.thermal_radius_mm:
                c_thermal += (rcfg.thermal_radius_mm - d) / rcfg.thermal_radius_mm
        if other_hot_present:
            c_thermal_active = 1.0

    return {
        "c_decap": c_decap,
        "c_decap_active": c_decap_active,
        "c_bulk_cap": c_bulk_cap,
        "c_bulk_cap_active": c_bulk_cap_active,
        "c_protection": c_protection,
        "c_protection_active": c_protection_active,
        "c_domain_sep": c_domain_sep,
        "c_domain_sep_active": c_domain_sep_active,
        "c_crystal": c_crystal,
        "c_crystal_active": c_crystal_active,
        "c_edge_io": c_edge_io,
        "c_edge_io_active": c_edge_io_active,
        "c_diff_pair": c_diff_pair,
        "c_diff_pair_active": c_diff_pair_active,
        "c_thermal": c_thermal,
        "c_thermal_active": c_thermal_active,
    }
