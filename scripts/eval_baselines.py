#!/usr/bin/env python3
"""Comprehensive baseline, legality-audit, SA, timing, and common-net routing evaluator.

Implements every empirical comparison required for IJCAI 2027 evaluation under
the exact same ``PcbPlacementEnv`` ordering and ``courtyard_fallback`` mask:

  1. ``expert``           -- Native human KiCad layout (HPWL, overlap, 10-rule scorecard, routing).
  2. ``expert_legalized`` -- Expert replayed under ``courtyard_fallback``; rejected moves snap
                             to the nearest legal cell (logs exact rejection rate + Tier 1-4 counts).
  3. ``random_legal``     -- Uniform random-legal baseline (multi-seed).
  4. ``greedy``           -- Vectorized min-ΔHPWL constructive baseline under identical ordering & mask.
  5. ``sa_matched``       -- Simulated Annealing under ``courtyard_fallback`` at matched wall-clock budget.
  6. ``sa_10x``           -- Simulated Annealing under ``courtyard_fallback`` at 10x wall-clock budget.
  7. ``--checkpoints``    -- Any trained SCPT-RL checkpoints (BC, PPO-best, ablations) in strict fp32
                             with CUDA-synchronized inference wall-clock vs. N.

Across ALL methods, computes:
  - Stratified geometric-mean HPWL ratios (Small <=12, Medium 20-69, Large 84-177, OOD >=200)
    with 1,000-resample bootstrap 95% confidence intervals over boards.
  - Per-board Tier 1 / 1b / 1c / 2 / 3 / 4 mask trigger counts.
  - Calibrated 10-rule PCB engineering scorecard (policy / expert mean).
  - Deterministic ``pcb_router`` verification with **common-net-normalized** routed wirelength
    and via count ratios over ``routed_nets(method) ∩ routed_nets(expert)``.
  - Measured placement wall-clock time (seconds) vs. component count N.

Usage::

    python scripts/eval_baselines.py \
        --config configs/kaggle_ijcai.yaml \
        --split test \
        --methods expert expert_legalized random_legal greedy sa_matched sa_10x \
        --route \
        --output results/baselines_test.json

    # Include trained checkpoints:
    python scripts/eval_baselines.py \
        --config configs/kaggle_ijcai.yaml \
        --split test \
        --methods expert expert_legalized greedy sa_matched sa_10x \
        --checkpoints bc=runs/v6_s42/checkpoints/iter_000000.pt v6_s42=runs/v6_s42/checkpoints/best.pt \
        --route \
        --output results/full_comparison_test.json
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Ensure repo root is importable (so `from scripts.eval import _build_and_load`
# works when invoked as `python3 scripts/eval_baselines.py` without PYTHONPATH).
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from scpt.env.pcb_env import (
    EnvConfig,
    PcbPlacementEnv,
    _rotate_xy,
    compute_action_mask,
    decode_action,
    encode_action,
    env_config_from_ns,
    nearest_rotation_index,
    rotation_angles,
)
from scpt.rules import (
    RuleConfig,
    _aabb_overlap_area,
    _comp_world_aabb,
    _pad_world_xy,
    evaluate_board_rules,
)
from scpt.utils import configure_torch_backends, load_cfg, seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("scpt.eval_baselines")

# Calibrated 10-rule keys (pre-hoc calibration filter excludes metrics whose
# native expert violation rate > 0.40: orientation_inconsistency, protection_order_viol).
CALIBRATED_SCORECARD_KEYS: tuple[str, ...] = (
    "edge_clearance_viol_mm",
    "keepout_overlap_mm2",
    "hv_creepage_viol_mm2",
    "edge_io_mean_mm",
    "protection_mean_dist_mm",
    "bulk_cap_mean_dist_mm",
    "domain_hull_overlap_frac",
    "domain_intrusion_rate",
    "decap_mean_dist_mm",
    "crystal_mean_dist_mm",
    "diff_pair_asym_mm",
)


# ---------------------------------------------------------------------------
# Statistics helpers (geometric mean + bootstrap 95% CIs over boards)
# ---------------------------------------------------------------------------

def geomean(vals: list[float]) -> float | None:
    pos = [float(v) for v in vals if v is not None and math.isfinite(v) and v > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def bootstrap_ci(
    vals: list[float],
    stat_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float | None]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return {"point": None, "ci_lo": None, "ci_hi": None, "n": 0}
    point = stat_fn(clean)
    if len(clean) == 1:
        return {"point": point, "ci_lo": point, "ci_hi": point, "n": 1}
    rng = np.random.default_rng(seed)
    arr = np.asarray(clean, dtype=np.float64)
    samples = []
    n = len(arr)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s = stat_fn(arr[idx].tolist())
        if s is not None and math.isfinite(s):
            samples.append(s)
    if not samples:
        return {"point": point, "ci_lo": None, "ci_hi": None, "n": n}
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "ci_lo": float(lo), "ci_hi": float(hi), "n": n}


def size_tier(n_parts: int) -> str:
    if n_parts <= 12:
        return "small"
    if n_parts <= 79:
        return "medium"
    if n_parts <= 250:
        return "large"
    return "ood_mega"


# ---------------------------------------------------------------------------
# Common-net-normalized deterministic routing helper
# ---------------------------------------------------------------------------

def route_design_detailed(
    design_json: str,
    num_iterations: int = 4,
    grid_scale: int = 2,
) -> dict[str, Any] | None:
    """Run deterministic pcb_router and extract per-net wirelength & via counts."""
    try:
        import pcb_router
    except ImportError:
        return None
    t0 = time.perf_counter()
    try:
        out_json = pcb_router.route(
            design_json,
            num_iterations=int(num_iterations),
            grid_scale=int(grid_scale),
        )
        routes = json.loads(out_json).get("routes", {})
    except Exception as exc:
        logger.warning("pcb_router failed: %s", exc)
        return None
    elapsed = time.perf_counter() - t0
    stats = routes.get("stats", {})
    per_net_wl: dict[str, float] = defaultdict(float)
    per_net_vias: dict[str, int] = defaultdict(int)
    for seg in routes.get("segments", []):
        name = str(seg.get("net_name", seg.get("net", "")))
        sx, sy = seg["start"]
        ex, ey = seg["end"]
        per_net_wl[name] += math.hypot(float(ex) - float(sx), float(ey) - float(sy))
    for via in routes.get("vias", []):
        name = str(via.get("net_name", via.get("net", "")))
        per_net_vias[name] += 1
    routed_net_names = sorted(k for k, wl in per_net_wl.items() if wl > 0.0)
    return {
        "stats": stats,
        "per_net_wl": dict(per_net_wl),
        "per_net_vias": dict(per_net_vias),
        "routed_net_names": routed_net_names,
        "route_wall_s": elapsed,
    }


def compare_routing_common_nets(
    cand: dict[str, Any] | None,
    expert: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare routed WL and via counts strictly on nets completed by BOTH layouts."""
    if cand is None or expert is None:
        return {}
    c_stats = cand["stats"]
    e_stats = expert["stats"]
    common = sorted(set(cand["routed_net_names"]) & set(expert["routed_net_names"]))
    c_wl_common = sum(cand["per_net_wl"].get(n, 0.0) for n in common)
    e_wl_common = sum(expert["per_net_wl"].get(n, 0.0) for n in common)
    c_vias_common = sum(cand["per_net_vias"].get(n, 0) for n in common)
    e_vias_common = sum(expert["per_net_vias"].get(n, 0) for n in common)

    c_wl_all = float(c_stats.get("wirelength_mm", 0.0))
    e_wl_all = float(e_stats.get("wirelength_mm", 0.0))
    c_vias_all = int(c_stats.get("num_vias", 0))
    e_vias_all = int(e_stats.get("num_vias", 0))

    return {
        "total_nets": int(c_stats.get("total_nets", 0)),
        "cand_routed_nets": int(c_stats.get("num_routed_nets", 0)),
        "expert_routed_nets": int(e_stats.get("num_routed_nets", 0)),
        "common_routed_nets": len(common),
        "cand_completion_rate": float(c_stats.get("completion_rate", 0.0)),
        "expert_completion_rate": float(e_stats.get("completion_rate", 0.0)),
        "common_wl_mm": c_wl_common,
        "expert_common_wl_mm": e_wl_common,
        "common_wl_ratio": (c_wl_common / e_wl_common) if e_wl_common > 1e-6 else None,
        "common_vias": c_vias_common,
        "expert_common_vias": e_vias_common,
        "common_via_ratio": (c_vias_common / e_vias_common) if e_vias_common > 0 else None,
        "all_wl_ratio": (c_wl_all / e_wl_all) if e_wl_all > 1e-6 else None,
        "all_via_ratio": (c_vias_all / e_vias_all) if e_vias_all > 0 else None,
        "route_wall_s": float(cand.get("route_wall_s", 0.0)),
    }


# ---------------------------------------------------------------------------
# Fast vectorized partial-HPWL evaluation over all legal actions (Greedy)
# ---------------------------------------------------------------------------

def _greedy_min_hpwl_action(env: PcbPlacementEnv, action_mask: np.ndarray) -> int:
    """Select the legal (rot, y, x) cell minimizing exact incremental partial-HPWL."""
    st = env.state
    active_idx = st.placement_order[st.step_idx]
    legal_flat = np.flatnonzero(action_mask > 0.5)
    if legal_flat.size == 0:
        return 0
    if legal_flat.size == 1:
        return int(legal_flat[0])

    H, W = st.H, st.W
    n_cells = H * W
    bounds = st.design["board"]["bounds"]
    bx, by = float(bounds["x"]), float(bounds["y"])
    res = float(env.grid_resolution_mm)
    angles = rotation_angles(env.n_rotations)

    rot_ids = legal_flat // n_cells
    cell_ids = legal_flat % n_cells
    cy = cell_ids // W
    cx = cell_ids % W
    cand_x = bx + (cx.astype(np.float64) + 0.5) * res
    cand_y = by + (cy.astype(np.float64) + 0.5) * res

    # Group pads of active_idx by net_idx, keeping only nets that already have >=1 pad
    # (or have >=2 pads on this same component).
    net_pads: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for net_idx, lx, ly in env._comp_net_pads[active_idx]:
        net_pads[net_idx].append((lx, ly))

    # Precompute rotated pad offsets per rotation
    rot_cos = np.array([math.cos(math.radians(-deg)) for deg in angles], dtype=np.float64)
    rot_sin = np.array([math.sin(math.radians(-deg)) for deg in angles], dtype=np.float64)
    c_arr = rot_cos[rot_ids]
    s_arr = rot_sin[rot_ids]

    delta_hpwl = np.zeros(legal_flat.size, dtype=np.float64)
    has_connected_placed_net = False

    for net_idx, local_pads in net_pads.items():
        nb = st.net_bbox[net_idx]
        existing_cnt = nb[4]
        if existing_cnt == 0.0 and len(local_pads) < 2:
            continue
        has_connected_placed_net = True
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

    # Tie-breaker: if no already-placed nets exist (e.g. step 0 with no locked parts),
    # prefer board center; otherwise tiny center tie-break (1e-6 * dist) for determinism.
    center_x = bx + 0.5 * float(bounds["w"])
    center_y = by + 0.5 * float(bounds["h"])
    center_dist = np.hypot(cand_x - center_x, cand_y - center_y)
    if not has_connected_placed_net:
        score = center_dist
    else:
        score = delta_hpwl + 1e-6 * center_dist
    best_pos = int(np.argmin(score))
    return int(legal_flat[best_pos])


def _greedy_shaped_action(
    env: PcbPlacementEnv,
    action_mask: np.ndarray,
    w_soft: float = 1.0,
) -> int:
    """Select the legal (rot, y, x) cell minimizing the exact shaped CMDP step cost.

    Gives Greedy access to the exact same normalized objective terms that SCPT-RL
    trains on under the identical hard mask:
      score = c_hpwl + w_spr * c_spread + w_t2 * r_tier2
              + w_soft * (c_decap + c_protection + c_domain_sep)
    """
    st = env.state
    active_idx = st.placement_order[st.step_idx]
    legal_flat = np.flatnonzero(action_mask > 0.5)
    if legal_flat.size == 0:
        return 0
    if legal_flat.size == 1:
        return int(legal_flat[0])

    H, W = st.H, st.W
    n_cells = H * W
    bounds = st.design["board"]["bounds"]
    bx, by = float(bounds["x"]), float(bounds["y"])
    bw, bh = max(float(bounds["w"]), 1.0), max(float(bounds["h"]), 1.0)
    board_diag = math.hypot(bw, bh)
    board_area = bw * bh
    res = float(env.grid_resolution_mm)
    angles = rotation_angles(env.n_rotations)

    rot_ids = legal_flat // n_cells
    cell_ids = legal_flat % n_cells
    cy = cell_ids // W
    cx = cell_ids % W
    cand_x = bx + (cx.astype(np.float64) + 0.5) * res
    cand_y = by + (cy.astype(np.float64) + 0.5) * res
    n_leg = legal_flat.size

    # 1. Exact incremental ΔHPWL normalized identically to PcbPlacementEnv.step()
    net_pads: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for net_idx, lx, ly in env._comp_net_pads[active_idx]:
        net_pads[net_idx].append((lx, ly))

    rot_cos = np.array([math.cos(math.radians(-deg)) for deg in angles], dtype=np.float64)
    rot_sin = np.array([math.sin(math.radians(-deg)) for deg in angles], dtype=np.float64)
    c_arr = rot_cos[rot_ids]
    s_arr = rot_sin[rot_ids]

    delta_hpwl = np.zeros(n_leg, dtype=np.float64)
    has_connected_placed_net = False
    for net_idx, local_pads in net_pads.items():
        nb = st.net_bbox[net_idx]
        existing_cnt = nb[4]
        if existing_cnt == 0.0 and len(local_pads) < 2:
            continue
        has_connected_placed_net = True
        if existing_cnt > 0.0:
            cur_x0, cur_x1, cur_y0, cur_y1 = nb[0], nb[1], nb[2], nb[3]
            old_hpwl = (cur_x1 - cur_x0) + (cur_y1 - cur_y0) if existing_cnt >= 2.0 else 0.0
            nx0 = np.full(n_leg, cur_x0, dtype=np.float64)
            nx1 = np.full(n_leg, cur_x1, dtype=np.float64)
            ny0 = np.full(n_leg, cur_y0, dtype=np.float64)
            ny1 = np.full(n_leg, cur_y1, dtype=np.float64)
        else:
            old_hpwl = 0.0
            nx0 = np.full(n_leg, np.inf, dtype=np.float64)
            nx1 = np.full(n_leg, -np.inf, dtype=np.float64)
            ny0 = np.full(n_leg, np.inf, dtype=np.float64)
            ny1 = np.full(n_leg, -np.inf, dtype=np.float64)
        for lx, ly in local_pads:
            wx = cand_x + (lx * c_arr - ly * s_arr)
            wy = cand_y + (lx * s_arr + ly * c_arr)
            np.minimum(nx0, wx, out=nx0)
            np.maximum(nx1, wx, out=nx1)
            np.minimum(ny0, wy, out=ny0)
            np.maximum(ny1, wy, out=ny1)
        delta_hpwl += ((nx1 - nx0) + (ny1 - ny0)) - old_hpwl

    if env.cfg.normalize_hpwl_by_expert and getattr(env, "expert_step_hpwl_mm", 0.0) > 1e-6:
        c_hpwl = delta_hpwl / float(env.expert_step_hpwl_mm)
    else:
        c_hpwl = delta_hpwl / max(board_diag, 1.0)

    # 2. Exact vectorized c_spread = max(0, 1 - (std_x + std_y) / board_diag)
    w_spr = float(getattr(env.cfg, "spread_shaping_weight", 0.1))
    c_spread = np.zeros(n_leg, dtype=np.float64)
    if w_spr > 0.0 and len(st.placed_xs) >= 1:
        k = len(st.placed_xs) + 1
        sx = float(sum(st.placed_xs))
        sx2 = float(sum(x * x for x in st.placed_xs))
        sy = float(sum(st.placed_ys))
        sy2 = float(sum(y * y for y in st.placed_ys))
        mx = (sx + cand_x) / k
        my = (sy + cand_y) / k
        vx = np.maximum(0.0, (sx2 + cand_x * cand_x) / k - mx * mx)
        vy = np.maximum(0.0, (sy2 + cand_y * cand_y) / k - my * my)
        c_spread = np.maximum(0.0, 1.0 - (np.sqrt(vx) + np.sqrt(vy)) / max(board_diag, 1.0))

    # 3. Exact vectorized domain & electrical terms matching step_domain_costs()
    sem = getattr(env, "_semantics", None)
    rcfg = getattr(env, "_rule_cfg", None) or RuleConfig()
    components = st.design["components"]
    positions = st.design["placement"]["positions"]

    c_decap = np.zeros(n_leg, dtype=np.float64)
    c_bulk_cap = np.zeros(n_leg, dtype=np.float64)
    c_protection = np.zeros(n_leg, dtype=np.float64)
    c_crystal = np.zeros(n_leg, dtype=np.float64)
    c_domain_sep = np.zeros(n_leg, dtype=np.float64)
    c_diff_pair = np.zeros(n_leg, dtype=np.float64)

    if sem is not None:
        cs = sem.components[active_idx]

        # Precompute rotated local AABB half-extents for active_idx
        comp_a = components[active_idx]
        rot_dx0 = np.empty(len(angles), dtype=np.float64)
        rot_dy0 = np.empty(len(angles), dtype=np.float64)
        rot_dx1 = np.empty(len(angles), dtype=np.float64)
        rot_dy1 = np.empty(len(angles), dtype=np.float64)
        for ri, deg in enumerate(angles):
            x0, y0, x1, y1 = _comp_world_aabb(comp_a, {"position": [0.0, 0.0], "rotation_deg": deg}, 0.0)
            rot_dx0[ri], rot_dy0[ri], rot_dx1[ri], rot_dy1[ri] = x0, y0, x1, y1
        ax0 = cand_x + rot_dx0[rot_ids]
        ay0 = cand_y + rot_dy0[rot_ids]
        ax1 = cand_x + rot_dx1[rot_ids]
        ay1 = cand_y + rot_dy1[rot_ids]

        if cs.role == "decap":
            for link in sem.decap_links:
                if link.cap_idx != active_idx:
                    continue
                best_d = np.full(n_leg, np.inf, dtype=np.float64)
                for ic_idx, ic_pad_idx in link.parent_power_pads:
                    if ic_idx < len(positions) and positions[ic_idx] is not None:
                        px, py = _pad_world_xy(components[ic_idx], ic_pad_idx, positions[ic_idx])
                        np.minimum(best_d, np.hypot(cand_x - px, cand_y - py), out=best_d)
                finite = np.isfinite(best_d)
                if np.any(finite):
                    c_decap[finite] = np.maximum(0.0, best_d[finite] - rcfg.decap_radius_mm) / board_diag
                break

        if cs.role == "bulk_cap":
            for link in sem.bulk_cap_links:
                if link.cap_idx != active_idx:
                    continue
                best_d = np.full(n_leg, np.inf, dtype=np.float64)
                for pid in link.parent_indices:
                    if pid < len(positions) and positions[pid] is not None:
                        px0, py0, px1, py1 = _comp_world_aabb(components[pid], positions[pid], 0.0)
                        dx = np.maximum(0.0, np.maximum(px0 - ax1, ax0 - px1))
                        dy = np.maximum(0.0, np.maximum(py0 - ay1, ay0 - py1))
                        np.minimum(best_d, np.hypot(dx, dy), out=best_d)
                finite = np.isfinite(best_d)
                if np.any(finite):
                    c_bulk_cap[finite] = np.maximum(0.0, best_d[finite] - rcfg.bulk_cap_radius_mm) / board_diag
                break

        if cs.role in ("esd_tvs", "fuse"):
            p_acc = np.zeros(n_leg, dtype=np.float64)
            p_cnt = 0
            for link in sem.protection_links:
                if link.prot_idx != active_idx:
                    continue
                ci = link.connector_idx
                if ci >= len(positions) or positions[ci] is None:
                    continue
                ccx, ccy = _pad_world_xy(components[ci], link.connector_pad_idx, positions[ci])
                d_cp = np.hypot(cand_x - ccx, cand_y - ccy)
                term = np.maximum(0.0, d_cp - rcfg.protection_radius_mm) / board_diag
                min_d_ci = float("inf")
                for ic_idx in link.downstream_ic_indices:
                    if ic_idx < len(positions) and positions[ic_idx] is not None:
                        ic_xy = positions[ic_idx]["position"]
                        min_d_ci = min(min_d_ci, math.hypot(float(ic_xy[0]) - ccx, float(ic_xy[1]) - ccy))
                if math.isfinite(min_d_ci):
                    term = term + 0.5 * (d_cp > (min_d_ci + 1.0)).astype(np.float64)
                p_acc += term
                p_cnt += 1
            if p_cnt > 0:
                c_protection = p_acc / p_cnt
        elif cs.role in ("ic", "regulator", "rf_module"):
            v_acc = np.zeros(n_leg, dtype=np.float64)
            o_cnt = 0
            for link in sem.protection_links:
                if active_idx not in link.downstream_ic_indices:
                    continue
                pi, ci = link.prot_idx, link.connector_idx
                if pi >= len(positions) or positions[pi] is None or ci >= len(positions) or positions[ci] is None:
                    continue
                ccx, ccy = _pad_world_xy(components[ci], link.connector_pad_idx, positions[ci])
                px, py = float(positions[pi]["position"][0]), float(positions[pi]["position"][1])
                d_cp = math.hypot(px - ccx, py - ccy)
                d_ci = np.hypot(cand_x - ccx, cand_y - ccy)
                v_acc += (d_cp > (d_ci + 1.0)).astype(np.float64)
                o_cnt += 1
            if o_cnt > 0:
                c_protection = 0.5 * (v_acc / o_cnt)

        if cs.role == "crystal":
            for link in sem.crystal_links:
                if link.crystal_idx != active_idx:
                    continue
                ic_idx = link.parent_ic_idx
                if ic_idx < len(positions) and positions[ic_idx] is not None:
                    best_d = np.full(n_leg, np.inf, dtype=np.float64)
                    for pad_idx in link.ic_pad_indices:
                        px, py = _pad_world_xy(components[ic_idx], pad_idx, positions[ic_idx])
                        np.minimum(best_d, np.hypot(cand_x - px, cand_y - py), out=best_d)
                    finite = np.isfinite(best_d)
                    if np.any(finite):
                        c_crystal[finite] = np.maximum(0.0, best_d[finite] - rcfg.crystal_radius_mm) / board_diag
                break

        if cs.domain in ("analog", "power", "rf"):
            own_domains = ("analog",) if cs.domain == "analog" else ("power", "rf")
            opp_domains = ("power", "rf") if cs.domain == "analog" else ("analog",)
            own_prev_boxes = []
            opp_boxes = []
            for oi, op in enumerate(positions):
                if op is None or oi == active_idx:
                    continue
                dom = sem.components[oi].domain
                if dom in own_domains:
                    own_prev_boxes.append(_comp_world_aabb(components[oi], op, 0.0))
                elif dom in opp_domains:
                    opp_boxes.append(_comp_world_aabb(components[oi], op, 0.0))
            if opp_boxes:
                ox0 = min(b[0] for b in opp_boxes)
                oy0 = min(b[1] for b in opp_boxes)
                ox1 = max(b[2] for b in opp_boxes)
                oy1 = max(b[3] for b in opp_boxes)
                if own_prev_boxes:
                    px0 = min(b[0] for b in own_prev_boxes)
                    py0 = min(b[1] for b in own_prev_boxes)
                    px1 = max(b[2] for b in own_prev_boxes)
                    py1 = max(b[3] for b in own_prev_boxes)
                    prev_ov = _aabb_overlap_area((px0, py0, px1, py1), (ox0, oy0, ox1, oy1)) / board_area
                    nhx0 = np.minimum(px0, ax0)
                    nhy0 = np.minimum(py0, ay0)
                    nhx1 = np.maximum(px1, ax1)
                    nhy1 = np.maximum(py1, ay1)
                else:
                    prev_ov = 0.0
                    nhx0, nhy0, nhx1, nhy1 = ax0, ay0, ax1, ay1
                ov_w = np.maximum(0.0, np.minimum(nhx1, ox1) - np.maximum(nhx0, ox0))
                ov_h = np.maximum(0.0, np.minimum(nhy1, oy1) - np.maximum(nhy0, oy0))
                delta_ov = np.maximum(0.0, (ov_w * ov_h) / board_area - prev_ov)
                if len(opp_boxes) >= 2:
                    inside = (
                        (cand_x >= ox0) & (cand_x <= ox1) & (cand_y >= oy0) & (cand_y <= oy1)
                    ).astype(np.float64)
                else:
                    inside = 0.0
                c_domain_sep = 0.5 * delta_ov + 0.5 * inside

        nets_all = st.design.get("nets", [])
        if nets_all:
            dp_acc = np.zeros(n_leg, dtype=np.float64)
            dp_cnt = 0
            net_by_name_local: dict[str, dict[str, Any]] | None = None
            for net in nets_all:
                partner_name = net.get("diff_pair_id")
                if not partner_name:
                    continue
                pads_a = net.get("pads", [])
                active_local_pads = [
                    int(pr[1]) for pr in pads_a
                    if isinstance(pr, (list, tuple)) and len(pr) >= 2 and int(pr[0]) == active_idx
                ]
                if not active_local_pads:
                    continue
                if net_by_name_local is None:
                    net_by_name_local = {n.get("name", ""): n for n in nets_all if n.get("name")}
                partner_net = net_by_name_local.get(partner_name)
                if partner_net is None:
                    continue
                pts_b = [
                    _pad_world_xy(components[int(pr[0])], int(pr[1]), positions[int(pr[0])])
                    for pr in partner_net.get("pads", [])
                    if isinstance(pr, (list, tuple)) and len(pr) >= 2
                    and 0 <= int(pr[0]) < len(positions) and positions[int(pr[0])] is not None
                ]
                if len(pts_b) < 2:
                    continue
                hb = (max(p[0] for p in pts_b) - min(p[0] for p in pts_b)) + (
                    max(p[1] for p in pts_b) - min(p[1] for p in pts_b)
                )
                other_pts_a = [
                    _pad_world_xy(components[int(pr[0])], int(pr[1]), positions[int(pr[0])])
                    for pr in pads_a
                    if isinstance(pr, (list, tuple)) and len(pr) >= 2
                    and int(pr[0]) != active_idx
                    and 0 <= int(pr[0]) < len(positions) and positions[int(pr[0])] is not None
                ]
                if len(other_pts_a) + len(active_local_pads) < 2:
                    continue
                if other_pts_a:
                    nx0 = np.full(n_leg, min(p[0] for p in other_pts_a), dtype=np.float64)
                    nx1 = np.full(n_leg, max(p[0] for p in other_pts_a), dtype=np.float64)
                    ny0 = np.full(n_leg, min(p[1] for p in other_pts_a), dtype=np.float64)
                    ny1 = np.full(n_leg, max(p[1] for p in other_pts_a), dtype=np.float64)
                else:
                    nx0 = np.full(n_leg, np.inf, dtype=np.float64)
                    nx1 = np.full(n_leg, -np.inf, dtype=np.float64)
                    ny0 = np.full(n_leg, np.inf, dtype=np.float64)
                    ny1 = np.full(n_leg, -np.inf, dtype=np.float64)
                comp_pads = comp_a.get("pads", [])
                for pi in active_local_pads:
                    if 0 <= pi < len(comp_pads):
                        lp = comp_pads[pi].get("position", [0.0, 0.0])
                        lx, ly = float(lp[0]), float(lp[1])
                        wx = cand_x + (lx * c_arr - ly * s_arr)
                        wy = cand_y + (lx * s_arr + ly * c_arr)
                        np.minimum(nx0, wx, out=nx0)
                        np.maximum(nx1, wx, out=nx1)
                        np.minimum(ny0, wy, out=ny0)
                        np.maximum(ny1, wy, out=ny1)
                ha = (nx1 - nx0) + (ny1 - ny0)
                dp_acc += np.abs(ha - hb) / board_diag
                dp_cnt += 1
            if dp_cnt > 0:
                c_diff_pair = dp_acc / dp_cnt

    w_t2 = float(getattr(env.cfg, "tier2_shaping_weight", 0.15))
    r_tier2 = (
        float(getattr(env.cfg, "tier2_w_crystal", 1.0)) * c_crystal
        + float(getattr(env.cfg, "tier2_w_bulk_cap", 0.5)) * c_bulk_cap
        + float(getattr(env.cfg, "tier2_w_diff_pair", 1.0)) * c_diff_pair
    )
    shaped_cost = (
        c_hpwl
        + w_spr * c_spread
        + w_t2 * r_tier2
        + float(w_soft) * (c_decap + c_protection + c_domain_sep)
    )

    center_x = bx + 0.5 * bw
    center_y = by + 0.5 * bh
    center_dist = np.hypot(cand_x - center_x, cand_y - center_y)
    if not has_connected_placed_net and float(np.max(np.abs(shaped_cost))) < 1e-12:
        score = center_dist
    else:
        score = shaped_cost + 1e-6 * center_dist
    best_pos = int(np.argmin(score))
    return int(legal_flat[best_pos])


# ---------------------------------------------------------------------------
# Baseline runners
# ---------------------------------------------------------------------------

def _finalize_board_record(
    env: PcbPlacementEnv,
    design: dict[str, Any],
    ep_metrics: dict[str, Any],
    wall_s: float,
    extra: dict[str, Any] | None = None,
    route: bool = False,
    route_iterations: int = 4,
    route_grid_scale: int = 2,
    expert_route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rules = evaluate_board_rules(design, semantics=env._semantics, cfg=env._rule_cfg)
    rec: dict[str, Any] = {
        "board": str(env.board_path),
        "board_name": Path(env.board_path).stem,
        "n_placeable": int(env.n_placeable),
        "n_locked": int(env.n_locked),
        "size_tier": size_tier(env.n_placeable),
        "wall_s": float(wall_s),
        "final_hpwl_mm": ep_metrics.get("final_hpwl_mm"),
        "expert_hpwl_mm": ep_metrics.get("expert_hpwl_mm"),
        "hpwl_ratio": ep_metrics.get("hpwl_ratio"),
        "final_overlap_mm2": ep_metrics.get("final_overlap_mm2"),
        "expert_overlap_mm2": ep_metrics.get("expert_overlap_mm2"),
        "final_pad_overlap_mm2": ep_metrics.get("final_pad_overlap_mm2"),
        "infeasible": bool(ep_metrics.get("infeasible", False)),
        "mask_tier_counts": ep_metrics.get("mask_tier_counts", {}),
        "scorecard": {k: rules.get(k) for k in CALIBRATED_SCORECARD_KEYS if k in rules},
    }
    if extra:
        rec.update(extra)
    if route and not rec["infeasible"]:
        design_json = json.dumps(design)
        cand_route = route_design_detailed(
            design_json, num_iterations=route_iterations, grid_scale=route_grid_scale
        )
        rec["routing"] = compare_routing_common_nets(cand_route, expert_route)
    return rec


def run_expert_native(
    env: PcbPlacementEnv,
    route: bool = False,
    route_iterations: int = 4,
    route_grid_scale: int = 2,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    expert_design = json.loads(env._expert_json)
    expert_route = (
        route_design_detailed(env._expert_json, num_iterations=route_iterations, grid_scale=route_grid_scale)
        if route
        else None
    )
    ep_metrics = {
        "final_hpwl_mm": env.expert_hpwl_mm,
        "expert_hpwl_mm": env.expert_hpwl_mm,
        "hpwl_ratio": 1.0,
        "final_overlap_mm2": env.expert_overlap_mm2,
        "expert_overlap_mm2": env.expert_overlap_mm2,
        "final_pad_overlap_mm2": env.expert_pad_overlap_mm2,
        "infeasible": False,
        "mask_tier_counts": {},
    }
    rec = _finalize_board_record(
        env, expert_design, ep_metrics, wall_s=0.0,
        route=False,
    )
    if expert_route is not None:
        rec["routing"] = compare_routing_common_nets(expert_route, expert_route)
    return rec, expert_route


def run_expert_legalized(
    env: PcbPlacementEnv,
    route: bool = False,
    route_iterations: int = 4,
    route_grid_scale: int = 2,
    expert_route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay expert layout under courtyard_fallback; snap rejected moves to nearest legal cell."""
    expert_design = json.loads(env._expert_json)
    exp_positions = expert_design["placement"]["positions"]

    t0 = time.perf_counter()
    obs, _ = env.reset()
    bounds = env.state.design["board"]["bounds"]
    bx, by = float(bounds["x"]), float(bounds["y"])
    res = float(env.grid_resolution_mm)
    H, W = env.H, env.W
    n_cells = H * W

    n_steps = 0
    n_rejected = 0
    snap_dists_mm: list[float] = []
    info: dict[str, Any] = {}
    done = False

    while not done:
        active_idx = env.current_active_index()
        if active_idx is None:
            break
        mask = obs["action_mask"]
        epos = exp_positions[active_idx]
        ex, ey = float(epos["position"][0]), float(epos["position"][1])
        erot = float(epos.get("rotation_deg", 0.0))
        rot_idx = nearest_rotation_index(erot, env.n_rotations)
        cx = max(0, min(W - 1, int(round((ex - bx) / res - 0.5))))
        cy = max(0, min(H - 1, int(round((ey - by) / res - 0.5))))
        exp_action = encode_action(cy, cx, rot_idx, H, W)
        n_steps += 1

        if mask[exp_action] > 0.5:
            action = exp_action
            snap_dists_mm.append(0.0)
        else:
            n_rejected += 1
            # Prefer nearest legal cell at same rotation; else across all rotations.
            same_rot_slice = mask[rot_idx * n_cells : (rot_idx + 1) * n_cells]
            same_rot_legal = np.flatnonzero(same_rot_slice > 0.5)
            if same_rot_legal.size > 0:
                ly = same_rot_legal // W
                lx = same_rot_legal % W
                wx = bx + (lx + 0.5) * res
                wy = by + (ly + 0.5) * res
                d = np.hypot(wx - ex, wy - ey)
                bi = int(np.argmin(d))
                action = int(rot_idx * n_cells + same_rot_legal[bi])
                snap_dists_mm.append(float(d[bi]))
            else:
                all_legal = np.flatnonzero(mask > 0.5)
                if all_legal.size == 0:
                    action = exp_action
                else:
                    cell_ids = all_legal % n_cells
                    ly = cell_ids // W
                    lx = cell_ids % W
                    wx = bx + (lx + 0.5) * res
                    wy = by + (ly + 0.5) * res
                    d = np.hypot(wx - ex, wy - ey)
                    bi = int(np.argmin(d))
                    action = int(all_legal[bi])
                    snap_dists_mm.append(float(d[bi]))

        obs, _r, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    wall_s = time.perf_counter() - t0
    ep_metrics = info.get("episode_metrics", {})
    return _finalize_board_record(
        env, env.current_design(), ep_metrics, wall_s=wall_s,
        extra={
            "expert_moves_total": n_steps,
            "expert_moves_rejected": n_rejected,
            "expert_rejection_rate": n_rejected / max(n_steps, 1),
            "mean_snap_dist_mm": float(np.mean(snap_dists_mm)) if snap_dists_mm else 0.0,
        },
        route=route, route_iterations=route_iterations, route_grid_scale=route_grid_scale,
        expert_route=expert_route,
    )


def run_random_legal(
    env: PcbPlacementEnv,
    seed: int = 42,
    route: bool = False,
    route_iterations: int = 4,
    route_grid_scale: int = 2,
    expert_route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    obs, _ = env.reset()
    done = False
    info: dict[str, Any] = {}
    while not done:
        legal = np.flatnonzero(obs["action_mask"] > 0.5)
        action = int(rng.choice(legal)) if legal.size > 0 else 0
        obs, _r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    wall_s = time.perf_counter() - t0
    return _finalize_board_record(
        env, env.current_design(), info.get("episode_metrics", {}), wall_s=wall_s,
        extra={"seed": seed},
        route=route, route_iterations=route_iterations, route_grid_scale=route_grid_scale,
        expert_route=expert_route,
    )


def run_greedy_hpwl(
    env: PcbPlacementEnv,
    route: bool = False,
    route_iterations: int = 4,
    route_grid_scale: int = 2,
    expert_route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    obs, _ = env.reset()
    done = False
    info: dict[str, Any] = {}
    while not done:
        action = _greedy_min_hpwl_action(env, obs["action_mask"])
        obs, _r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    wall_s = time.perf_counter() - t0
    return _finalize_board_record(
        env, env.current_design(), info.get("episode_metrics", {}), wall_s=wall_s,
        route=route, route_iterations=route_iterations, route_grid_scale=route_grid_scale,
        expert_route=expert_route,
    )


def run_greedy_shaped(
    env: PcbPlacementEnv,
    w_soft: float = 1.0,
    route: bool = False,
    route_iterations: int = 4,
    route_grid_scale: int = 2,
    expert_route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cost-aware Greedy minimizing exact CMDP step cost (HPWL + spread + Tier-2 + soft rules)."""
    t0 = time.perf_counter()
    obs, _ = env.reset()
    done = False
    info: dict[str, Any] = {}
    while not done:
        action = _greedy_shaped_action(env, obs["action_mask"], w_soft=w_soft)
        obs, _r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    wall_s = time.perf_counter() - t0
    return _finalize_board_record(
        env, env.current_design(), info.get("episode_metrics", {}), wall_s=wall_s,
        route=route, route_iterations=route_iterations, route_grid_scale=route_grid_scale,
        expert_route=expert_route,
    )


def _design_hpwl_fast(env: PcbPlacementEnv, positions: list[dict | None]) -> float:
    """Exact full-board HPWL in Python without JSON serialization (fast inner SA loop)."""
    inf = float("inf")
    n_nets = env._n_nets
    x0 = [inf] * n_nets
    x1 = [-inf] * n_nets
    y0 = [inf] * n_nets
    y1 = [-inf] * n_nets
    cnt = [0] * n_nets
    for ci, pos in enumerate(positions):
        if pos is None:
            continue
        px, py = float(pos["position"][0]), float(pos["position"][1])
        rot = float(pos.get("rotation_deg", 0.0))
        rad = math.radians(-rot)
        c, s = math.cos(rad), math.sin(rad)
        for ni, lx, ly in env._comp_net_pads[ci]:
            wx = px + lx * c - ly * s
            wy = py + lx * s + ly * c
            if wx < x0[ni]:
                x0[ni] = wx
            if wx > x1[ni]:
                x1[ni] = wx
            if wy < y0[ni]:
                y0[ni] = wy
            if wy > y1[ni]:
                y1[ni] = wy
            cnt[ni] += 1
    total = 0.0
    for ni in range(n_nets):
        if cnt[ni] >= 2:
            total += (x1[ni] - x0[ni]) + (y1[ni] - y0[ni])
    return total


def _component_nets_hpwl(
    env: PcbPlacementEnv,
    positions: list[dict | None],
    net_indices: set[int],
    net_to_comp_pads: list[list[tuple[int, float, float]]],
) -> float:
    """Exact HPWL summed over only ``net_indices`` (O(touched_nets) SA delta)."""
    total = 0.0
    for ni in net_indices:
        x0, x1 = float("inf"), float("-inf")
        y0, y1 = float("inf"), float("-inf")
        c_cnt = 0
        for ci, lx, ly in net_to_comp_pads[ni]:
            pos = positions[ci]
            if pos is None:
                continue
            px, py = float(pos["position"][0]), float(pos["position"][1])
            rot = float(pos.get("rotation_deg", 0.0))
            rx, ry = _rotate_xy(lx, ly, rot)
            wx, wy = px + rx, py + ry
            if wx < x0:
                x0 = wx
            if wx > x1:
                x1 = wx
            if wy < y0:
                y0 = wy
            if wy > y1:
                y1 = wy
            c_cnt += 1
        if c_cnt >= 2:
            total += (x1 - x0) + (y1 - y0)
    return total


def run_sa_under_mask(
    env: PcbPlacementEnv,
    time_budget_s: float,
    seed: int = 42,
    init_mode: str = "random",
    init_design: dict[str, Any] | None = None,
    route: bool = False,
    route_iterations: int = 4,
    route_grid_scale: int = 2,
    expert_route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulated Annealing with every proposal filtered by the exact courtyard_fallback mask."""
    import pcb_parser

    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    # 1. Legal constructive initialization under identical mask (or precomputed design)
    if init_design is not None:
        env.reset()
        design = copy.deepcopy(init_design)
    else:
        obs, _ = env.reset()
        done = False
        while not done:
            if init_mode == "greedy":
                action = _greedy_min_hpwl_action(env, obs["action_mask"])
            elif init_mode == "greedy_shaped":
                action = _greedy_shaped_action(env, obs["action_mask"])
            else:
                legal = np.flatnonzero(obs["action_mask"] > 0.5)
                action = int(rng.choice(legal)) if legal.size > 0 else 0
            obs, _r, terminated, truncated, _info = env.step(action)
            done = terminated or truncated
        design = copy.deepcopy(env.current_design())
    init_wall_s = time.perf_counter() - t_start
    positions = design["placement"]["positions"]
    placeable = list(env._placement_order)
    if any(positions[ci] is None for ci in placeable):
        ep_metrics = env._compute_episode_metrics(infeasible=True)
        return _finalize_board_record(
            env, design, ep_metrics, wall_s=time.perf_counter() - t_start,
            extra={
                "seed": seed,
                "sa_init": init_mode,
                "sa_budget_s": float(time_budget_s),
                "sa_init_wall_s": float(init_wall_s),
                "sa_loop_s": 0.0,
                "sa_proposals": 0,
                "sa_accepted": 0,
                "sa_accept_rate": 0.0,
                "sa_proposals_per_s": 0.0,
            },
            route=route, route_iterations=route_iterations, route_grid_scale=route_grid_scale,
            expert_route=expert_route,
        )
    if not placeable:
        ep_metrics = env._compute_episode_metrics(infeasible=False)
        return _finalize_board_record(
            env, design, ep_metrics, wall_s=time.perf_counter() - t_start,
            route=route, route_iterations=route_iterations, route_grid_scale=route_grid_scale,
            expert_route=expert_route,
        )

    # Precompute net -> [(comp_idx, lx, ly)] for O(deg) HPWL delta
    net_to_comp_pads: list[list[tuple[int, float, float]]] = [[] for _ in range(env._n_nets)]
    comp_touched_nets: dict[int, set[int]] = {}
    for ci, pad_list in enumerate(env._comp_net_pads):
        t_nets: set[int] = set()
        for ni, lx, ly in pad_list:
            net_to_comp_pads[ni].append((ci, lx, ly))
            t_nets.add(ni)
        comp_touched_nets[ci] = t_nets

    cur_hpwl = _design_hpwl_fast(env, positions)
    best_hpwl = cur_hpwl
    best_positions = copy.deepcopy(positions)

    bounds = design["board"]["bounds"]
    bx, by = float(bounds["x"]), float(bounds["y"])
    bw, bh = float(bounds["w"]), float(bounds["h"])
    res = float(env.grid_resolution_mm)
    H, W = env.H, env.W
    n_rot = env.n_rotations
    n_cells = H * W
    hv_cr = float(env.cfg.hv_creepage_mm) if env.cfg.enforce_hv_creepage else 0.0

    t0_temp = max(env.expert_hpwl_mm * 0.05, 1.0)
    t_min_temp = max(env.expert_hpwl_mm * 1e-4, 1e-3)
    deadline = t_start + max(float(time_budget_s), 0.05)

    n_proposals = 0
    n_accepted = 0
    tier_counts: dict[str, int] = defaultdict(int)

    while time.perf_counter() < deadline:
        frac = min(1.0, max(0.0, (time.perf_counter() - t_start) / max(time_budget_s, 1e-6)))
        temp = t0_temp * ((t_min_temp / t0_temp) ** frac)

        ci = int(placeable[int(rng.integers(0, len(placeable)))])
        old_pos = positions[ci]
        if old_pos is None:
            continue
        touched = comp_touched_nets.get(ci, set())
        old_sub = _component_nets_hpwl(env, positions, touched, net_to_comp_pads)

        # Remove ci temporarily and compute exact legal mask on remaining parts
        positions[ci] = None
        active_bot = bool(old_pos.get("bottom_layer", False))
        mask, tier_name = compute_action_mask(
            design, ci, H, W, res, env.cfg.min_spacing_mm,
            n_rotations=n_rot,
            active_bottom_layer=active_bot,
            mask_geometry=env.cfg.mask_geometry,
            semantics=env._semantics,
            edge_clearance_mm=float(env.cfg.edge_clearance_mm),
            enforce_keepouts=bool(env.cfg.enforce_keepouts),
            enforce_edge_parts=bool(env.cfg.enforce_edge_parts),
            edge_io_band_mm=float(env.cfg.edge_io_band_mm),
            hv_creepage_mm=hv_cr,
            enforce_parent_rings=bool(env.cfg.enforce_parent_rings),
            decap_ring_mm=float(env.cfg.decap_ring_mm),
            crystal_ring_mm=float(env.cfg.crystal_ring_mm),
            protection_ring_mm=float(env.cfg.protection_ring_mm),
            diff_pair_ring_mm=float(env.cfg.diff_pair_ring_mm),
            return_tier=True,
        )
        tier_counts[tier_name] += 1
        legal = np.flatnonzero(mask > 0.5)
        if legal.size == 0:
            positions[ci] = old_pos
            continue

        # Mixture proposal: 50% local neighborhood perturbation (radius cools with frac),
        # 50% uniform global legal move (helps escape local optima).
        if rng.random() < 0.5:
            ox, oy = float(old_pos["position"][0]), float(old_pos["position"][1])
            radius = max(3.0 * res, (1.0 - 0.85 * frac) * 0.35 * math.hypot(bw, bh))
            cell_ids = legal % n_cells
            ly = cell_ids // W
            lx = cell_ids % W
            wx = bx + (lx + 0.5) * res
            wy = by + (ly + 0.5) * res
            near = legal[((wx - ox) ** 2 + (wy - oy) ** 2) <= radius * radius]
            cand_action = int(rng.choice(near)) if near.size > 0 else int(rng.choice(legal))
        else:
            cand_action = int(rng.choice(legal))

        cy, cx, _ri, rot_deg = decode_action(cand_action, H, W, n_rot)
        nx = bx + (cx + 0.5) * res
        ny = by + (cy + 0.5) * res
        cand_pos = {
            "component_idx": ci,
            "position": [nx, ny],
            "rotation_deg": rot_deg,
            "bottom_layer": active_bot,
        }
        positions[ci] = cand_pos
        new_sub = _component_nets_hpwl(env, positions, touched, net_to_comp_pads)
        delta = new_sub - old_sub
        n_proposals += 1

        if delta <= 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
            cur_hpwl += delta
            n_accepted += 1
            if cur_hpwl < best_hpwl:
                best_hpwl = cur_hpwl
                best_positions = copy.deepcopy(positions)
        else:
            positions[ci] = old_pos

    wall_s = time.perf_counter() - t_start
    design["placement"]["positions"] = best_positions
    design_json = json.dumps(design)
    raw_hpwl = float(pcb_parser.hpwl(design_json))
    final_ov = float(pcb_parser.clearance_cost(design_json, 0.0))
    final_pad_ov = float(pcb_parser.pad_overlap_cost(design_json, 0.0)) if hasattr(pcb_parser, "pad_overlap_cost") else 0.0
    ep_metrics = {
        "final_hpwl_mm": raw_hpwl,
        "expert_hpwl_mm": env.expert_hpwl_mm,
        "hpwl_ratio": (raw_hpwl / env.expert_hpwl_mm) if env.expert_hpwl_mm > 1e-6 else None,
        "final_overlap_mm2": final_ov,
        "expert_overlap_mm2": env.expert_overlap_mm2,
        "final_pad_overlap_mm2": final_pad_ov,
        "infeasible": False,
        "mask_tier_counts": dict(tier_counts),
    }
    sa_loop_s = max(wall_s - init_wall_s, 1e-6)
    return _finalize_board_record(
        env, design, ep_metrics, wall_s=wall_s,
        extra={
            "seed": seed,
            "sa_init": init_mode,
            "sa_budget_s": float(time_budget_s),
            "sa_init_wall_s": float(init_wall_s),
            "sa_loop_s": float(sa_loop_s),
            "sa_proposals": n_proposals,
            "sa_accepted": n_accepted,
            "sa_accept_rate": n_accepted / max(n_proposals, 1),
            "sa_proposals_per_s": n_proposals / sa_loop_s,
        },
        route=route, route_iterations=route_iterations, route_grid_scale=route_grid_scale,
        expert_route=expert_route,
    )


def run_checkpoint_policy(
    ckpt_path: str,
    cfg: SimpleNamespace,
    envs: list[PcbPlacementEnv],
    route: bool = False,
    route_iterations: int = 4,
    route_grid_scale: int = 2,
    route_max_parts: int = 250,
    expert_routes: dict[str, dict[str, Any] | None] | None = None,
    return_designs: bool = False,
) -> Any:
    """Evaluate a trained SCPT-RL checkpoint with strict fp32 greedy inference + wall-clock timing."""
    import torch
    from scripts.eval import _build_and_load
    from scpt.training.eval_utils import evaluate_episode

    encoder, policy, _vh, _lam, _cnames, model_d, model_pair_dim, _n_rot = _build_and_load(ckpt_path, cfg)
    policy.eval()
    if encoder is not None:
        encoder.eval()

    records: list[dict[str, Any]] = []
    designs_by_board: dict[str, dict[str, Any]] = {}
    for env in envs:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ep = evaluate_episode(
            policy, encoder, env, model_d, model_pair_dim,
            stochastic=False, precision="fp32",
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        bp = str(env.board_path)
        placed_design = copy.deepcopy(env.current_design())
        designs_by_board[bp] = placed_design
        do_route = bool(route) and (route_max_parts <= 0 or env.n_placeable <= route_max_parts)
        rec = _finalize_board_record(
            env,
            placed_design,
            ep,
            wall_s=wall_s,
            route=do_route,
            route_iterations=route_iterations,
            route_grid_scale=route_grid_scale,
            expert_route=(expert_routes or {}).get(bp),
        )
        records.append(rec)
    if return_designs:
        return records, designs_by_board
    return records


# ---------------------------------------------------------------------------
# Aggregation with bootstrap 95% CIs + Markdown table export
# ---------------------------------------------------------------------------

def aggregate_method(
    records: list[dict[str, Any]],
    expert_records: list[dict[str, Any]],
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Group multi-seed records per board, then compute stratified stats & bootstrap 95% CIs."""
    by_board: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_board[r["board"]].append(r)

    # Collapse multiple seeds per board to per-board means before bootstrapping over boards
    board_summary: list[dict[str, Any]] = []
    tier_totals: dict[str, int] = defaultdict(int)
    for bp, runs in by_board.items():
        hpwls = [r["hpwl_ratio"] for r in runs if r.get("hpwl_ratio") is not None and not r.get("infeasible")]
        ovs = [r["final_overlap_mm2"] for r in runs if r.get("final_overlap_mm2") is not None]
        pad_ovs = [r["final_pad_overlap_mm2"] for r in runs if r.get("final_pad_overlap_mm2") is not None]
        walls = [r["wall_s"] for r in runs]
        c_wl = [r["routing"]["common_wl_ratio"] for r in runs if r.get("routing", {}).get("common_wl_ratio") is not None]
        c_via = [r["routing"]["common_via_ratio"] for r in runs if r.get("routing", {}).get("common_via_ratio") is not None]
        comp = [r["routing"]["cand_completion_rate"] for r in runs if r.get("routing", {}).get("cand_completion_rate") is not None]
        for r in runs:
            for k, v in (r.get("mask_tier_counts") or {}).items():
                tier_totals[k] += int(v)
        sc_avg: dict[str, float] = {}
        for k in CALIBRATED_SCORECARD_KEYS:
            vals = [r["scorecard"][k] for r in runs if k in r.get("scorecard", {}) and r["scorecard"][k] is not None]
            if vals:
                sc_avg[k] = float(np.mean(vals))
        board_summary.append({
            "board": bp,
            "board_name": runs[0]["board_name"],
            "n_placeable": runs[0]["n_placeable"],
            "size_tier": runs[0]["size_tier"],
            "hpwl_ratio": float(np.mean(hpwls)) if hpwls else None,
            "overlap_mm2": float(np.mean(ovs)) if ovs else None,
            "pad_overlap_mm2": float(np.mean(pad_ovs)) if pad_ovs else None,
            "wall_s": float(np.mean(walls)) if walls else 0.0,
            "common_wl_ratio": float(np.mean(c_wl)) if c_wl else None,
            "common_via_ratio": float(np.mean(c_via)) if c_via else None,
            "completion_rate": float(np.mean(comp)) if comp else None,
            "infeasible_rate": float(np.mean([1.0 if r.get("infeasible") else 0.0 for r in runs])),
            "scorecard": sc_avg,
        })

    # Expert scorecard means for policy/expert ratios
    exp_sc: dict[str, float] = {}
    for k in CALIBRATED_SCORECARD_KEYS:
        vals = [r["scorecard"][k] for r in expert_records if k in r.get("scorecard", {}) and r["scorecard"][k] is not None]
        if vals:
            exp_sc[k] = float(np.mean(vals))

    sc_ratios: dict[str, float | None] = {}
    for k in CALIBRATED_SCORECARD_KEYS:
        vals = [b["scorecard"][k] for b in board_summary if k in b["scorecard"]]
        if not vals:
            continue
        p_mean = float(np.mean(vals))
        e_mean = exp_sc.get(k, 0.0)
        sc_ratios[k] = (p_mean / e_mean) if e_mean > 1e-9 else p_mean

    by_tier: dict[str, dict[str, Any]] = {}
    for tier in ("small", "medium", "large", "ood_mega"):
        t_vals = [b["hpwl_ratio"] for b in board_summary if b["size_tier"] == tier and b["hpwl_ratio"] is not None]
        if t_vals:
            by_tier[tier] = bootstrap_ci(t_vals, geomean, n_boot=n_boot)

    all_non_ood = [b["hpwl_ratio"] for b in board_summary if b["size_tier"] != "ood_mega" and b["hpwl_ratio"] is not None]
    all_vals = [b["hpwl_ratio"] for b in board_summary if b["hpwl_ratio"] is not None]
    c_wl_vals = [b["common_wl_ratio"] for b in board_summary if b["common_wl_ratio"] is not None]
    c_via_vals = [b["common_via_ratio"] for b in board_summary if b["common_via_ratio"] is not None]

    total_tier_steps = sum(tier_totals.values())
    tier_fracs = {k: v / max(total_tier_steps, 1) for k, v in sorted(tier_totals.items())}

    return {
        "n_boards": len(board_summary),
        "hpwl_gmean_all": bootstrap_ci(all_vals, geomean, n_boot=n_boot),
        "hpwl_gmean_in_dist": bootstrap_ci(all_non_ood, geomean, n_boot=n_boot),
        "hpwl_by_tier": by_tier,
        "mean_overlap_mm2": float(np.mean([b["overlap_mm2"] for b in board_summary if b["overlap_mm2"] is not None])) if board_summary else None,
        "mean_pad_overlap_mm2": float(np.mean([b["pad_overlap_mm2"] for b in board_summary if b["pad_overlap_mm2"] is not None])) if board_summary else None,
        "deadlock_rate": float(np.mean([b["infeasible_rate"] for b in board_summary])) if board_summary else 0.0,
        "mean_wall_s": float(np.mean([b["wall_s"] for b in board_summary])) if board_summary else 0.0,
        "common_routed_wl_ratio": bootstrap_ci(c_wl_vals, geomean, n_boot=n_boot),
        "common_routed_via_ratio": bootstrap_ci(c_via_vals, geomean, n_boot=n_boot),
        "mean_completion_rate": float(np.mean([b["completion_rate"] for b in board_summary if b["completion_rate"] is not None])) if any(b["completion_rate"] is not None for b in board_summary) else None,
        "scorecard_ratio_to_expert": sc_ratios,
        "mask_tier_counts": dict(tier_totals),
        "mask_tier_fracs": tier_fracs,
        "per_board": board_summary,
    }


def _fmt_ci(ci: dict[str, Any]) -> str:
    if not ci or ci.get("point") is None:
        return "–"
    p = ci["point"]
    lo, hi = ci.get("ci_lo"), ci.get("ci_hi")
    if lo is not None and hi is not None and ci.get("n", 0) > 1:
        return f"{p:.2f}× [{lo:.2f}, {hi:.2f}]"
    return f"{p:.2f}×"


def write_markdown_summary(summary_by_method: dict[str, dict[str, Any]], out_path: Path) -> None:
    lines = [
        "# SCPT-RL Baselines, Legality Audit & Common-Net Routing Summary",
        "",
        "## 1. Stratified HPWL / Native Expert (Geomean + 95% Bootstrap CI)",
        "",
        "| Method | All (in-dist) | Small (≤12) | Medium (20–69) | Large (84–177) | OOD Mega | Courtyard Ov. (mm²) | Mean Time (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, agg in summary_by_method.items():
        bt = agg["hpwl_by_tier"]
        ov = f"{agg['mean_overlap_mm2']:.2f}" if agg["mean_overlap_mm2"] is not None else "–"
        lines.append(
            f"| {name} | {_fmt_ci(agg['hpwl_gmean_in_dist'])} | {_fmt_ci(bt.get('small', {}))} | "
            f"{_fmt_ci(bt.get('medium', {}))} | {_fmt_ci(bt.get('large', {}))} | "
            f"{_fmt_ci(bt.get('ood_mega', {}))} | {ov} | {agg['mean_wall_s']:.2f} |"
        )

    lines += [
        "",
        "## 2. Common-Net Routed Wirelength, Vias & Mask Tier 1–4 Firing Rates",
        "",
        "| Method | Common WL / Exp | Common Vias / Exp | Completion (%) | Tier-1 Full (%) | Tier-4 Pad Fallback (%) |",
        "|---|---|---|---|---|---|",
    ]
    for name, agg in summary_by_method.items():
        comp = f"{agg['mean_completion_rate']*100:.1f}%" if agg["mean_completion_rate"] is not None else "–"
        tf = agg.get("mask_tier_fracs", {})
        t1 = f"{tf.get('tier1_full', 0.0)*100:.1f}%" if tf else "–"
        t4 = f"{(tf.get('tier4_pad_fallback', 0.0) + tf.get('tier4_pad_ko', 0.0))*100:.2f}%" if tf else "–"
        lines.append(
            f"| {name} | {_fmt_ci(agg['common_routed_wl_ratio'])} | {_fmt_ci(agg['common_routed_via_ratio'])} | {comp} | {t1} | {t4} |"
        )

    lines += [
        "",
        "## 3. Calibrated 10-Rule Scorecard (Policy Mean ÷ Expert Mean, lower is better)",
        "",
        "| Rule | " + " | ".join(summary_by_method.keys()) + " |",
        "|---|" + "|".join(["---"] * len(summary_by_method)) + "|",
    ]
    for k in CALIBRATED_SCORECARD_KEYS:
        row = [k]
        for agg in summary_by_method.values():
            v = agg["scorecard_ratio_to_expert"].get(k)
            row.append(f"{v:.2f}" if v is not None else "–")
        lines.append("| " + " | ".join(row) + " |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    logger.info("Wrote Markdown summary to %s", out_path)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def _resolve_board_paths(cfg: SimpleNamespace, split: str, explicit_boards: list[str] | None) -> list[str]:
    if explicit_boards:
        return list(explicit_boards)
    val_paths = list(getattr(getattr(cfg, "eval", None), "board_paths", []) or [])
    test_paths = list(getattr(getattr(cfg, "eval", None), "test_board_paths", []) or [])
    ood_paths = list(getattr(getattr(cfg, "eval", None), "ood_board_paths", []) or [])
    train_paths = list(getattr(getattr(cfg, "env", None), "board_paths", []) or [])
    if split == "val":
        return val_paths
    if split == "test":
        return test_paths if test_paths else val_paths
    if split == "ood":
        return ood_paths
    if split == "test_ood":
        return test_paths + ood_paths
    if split == "val_test":
        return val_paths + test_paths
    if split == "all_eval":
        return val_paths + test_paths + ood_paths
    if split == "all":
        return train_paths + val_paths + test_paths + ood_paths
    raise ValueError(f"Unknown split: {split}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate PCB placement baselines & checkpoints under identical mask")
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/kaggle_ijcai.yaml)")
    parser.add_argument(
        "--split", default="test_ood",
        choices=["val", "test", "ood", "test_ood", "val_test", "all_eval", "all"],
        help="Which board split to evaluate",
    )
    parser.add_argument("--boards", nargs="+", default=None, help="Explicit list of .kicad_pcb paths")
    parser.add_argument(
        "--methods", nargs="+",
        default=["expert", "expert_legalized", "random_legal", "greedy", "sa_matched", "sa_10x"],
        help="Baselines to run",
    )
    parser.add_argument(
        "--checkpoints", nargs="*", default=[],
        help="Optional checkpoints as label=path (e.g. bc=runs/s42/checkpoints/iter_000000.pt)",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456], help="Seeds for stochastic baselines")
    parser.add_argument("--sa-init", default="random", choices=["random", "greedy", "greedy_shaped"], help="SA initial legal placement")
    parser.add_argument(
        "--sa-base-seconds", type=float, default=None,
        help="Override matched SA budget (seconds/board); defaults to measured SCPT time or max(0.5, 0.04*N)",
    )
    parser.add_argument(
        "--sa-budget-json", default=None,
        help="Optional JSON mapping board_name -> matched SA seconds/board",
    )
    parser.add_argument(
        "--sa-from-checkpoints", action="store_true",
        help="Also run matched (1x) SA refinement initialized from each --checkpoints layout",
    )
    parser.add_argument("--no-parent-rings", action="store_true", help="Disable Guard 5 parent proximity rings")
    parser.add_argument("--decap-ring-mm", type=float, default=None, help="Override Guard 5 decap ring radius (mm)")
    parser.add_argument("--route", action="store_true", help="Run deterministic pcb_router common-net verification")
    parser.add_argument("--route-iterations", type=int, default=4, help="pcb_router rip-up iterations")
    parser.add_argument("--route-grid-scale", type=int, default=2, help="pcb_router grid scale")
    parser.add_argument(
        "--route-max-parts", type=int, default=250,
        help="Skip pcb_router on OOD mega-boards above this placeable part count (0 = route all)",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000, help="Bootstrap resamples for 95% CIs")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--summary-md", default=None, help="Optional Markdown summary path")
    args = parser.parse_args(argv)

    cfg = load_cfg(args.config)
    seed_everything(42)
    configure_torch_backends(allow_tf32=False)

    board_paths = _resolve_board_paths(cfg, args.split, args.boards)
    env_cfg = env_config_from_ns(cfg.env)
    if args.no_parent_rings:
        env_cfg.enforce_parent_rings = False
    if args.decap_ring_mm is not None:
        env_cfg.decap_ring_mm = float(args.decap_ring_mm)
    sa_budget_map: dict[str, float] = {}
    if args.sa_budget_json and Path(args.sa_budget_json).exists():
        sa_budget_map = {str(k): float(v) for k, v in json.loads(Path(args.sa_budget_json).read_text()).items()}
    envs: list[PcbPlacementEnv] = []
    for bp in board_paths:
        if not Path(bp).exists():
            logger.warning("Skipping missing board: %s", bp)
            continue
        envs.append(PcbPlacementEnv(bp, env_cfg))
    logger.info("Loaded %d boards for split=%s", len(envs), args.split)

    all_records: dict[str, list[dict[str, Any]]] = {}
    expert_routes: dict[str, dict[str, Any] | None] = {}

    def _should_route(env: PcbPlacementEnv) -> bool:
        return bool(args.route) and (args.route_max_parts <= 0 or env.n_placeable <= args.route_max_parts)

    # Always compute native expert reference first (for scorecard ratios & common-net routing)
    logger.info("=== Running native expert reference ===")
    exp_recs = []
    for env in envs:
        rec, er = run_expert_native(
            env, route=_should_route(env),
            route_iterations=args.route_iterations,
            route_grid_scale=args.route_grid_scale,
        )
        exp_recs.append(rec)
        expert_routes[str(env.board_path)] = er
    if "expert" in args.methods:
        all_records["expert"] = exp_recs

    # Evaluate checkpoints first so we have measured SCPT inference time for matched-time SA!
    scpt_wall_by_board: dict[str, float] = {}
    ckpt_designs: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in args.checkpoints:
        if "=" not in spec:
            raise ValueError(f"Expected label=path for --checkpoints, got {spec!r}")
        label, ckpt_path = spec.split("=", 1)
        logger.info("=== Evaluating checkpoint %s (%s) ===", label, ckpt_path)
        recs, designs = run_checkpoint_policy(
            ckpt_path, cfg, envs,
            route=args.route,
            route_iterations=args.route_iterations,
            route_grid_scale=args.route_grid_scale,
            route_max_parts=args.route_max_parts,
            expert_routes=expert_routes,
            return_designs=True,
        )
        all_records[label] = recs
        ckpt_designs[label] = designs
        for r in recs:
            scpt_wall_by_board[r["board"]] = r["wall_s"]
        if args.sa_from_checkpoints:
            sa_lbl = f"{label}_sa_matched"
            logger.info("=== Running %s (SCPT-initialized SA, %d seeds) ===", sa_lbl, len(args.seeds))
            sa_recs = []
            for s in args.seeds:
                for env in envs:
                    bp = str(env.board_path)
                    bname = Path(bp).stem
                    base_s = (
                        float(args.sa_base_seconds)
                        if args.sa_base_seconds is not None
                        else sa_budget_map.get(bname, scpt_wall_by_board.get(bp, max(0.5, 0.04 * env.n_placeable)))
                    )
                    sa_recs.append(run_sa_under_mask(
                        env, time_budget_s=base_s, seed=s, init_mode=f"ckpt:{label}",
                        init_design=designs[bp],
                        route=_should_route(env),
                        route_iterations=args.route_iterations,
                        route_grid_scale=args.route_grid_scale,
                        expert_route=expert_routes[bp],
                    ))
            all_records[sa_lbl] = sa_recs

    if "expert_legalized" in args.methods:
        logger.info("=== Running expert_legalized under %s ===", env_cfg.mask_geometry)
        all_records["expert_legalized"] = [
            run_expert_legalized(
                env, route=_should_route(env),
                route_iterations=args.route_iterations,
                route_grid_scale=args.route_grid_scale,
                expert_route=expert_routes[str(env.board_path)],
            )
            for env in envs
        ]

    if "random_legal" in args.methods:
        logger.info("=== Running random_legal (%d seeds) ===", len(args.seeds))
        recs = []
        for s in args.seeds:
            for env in envs:
                recs.append(run_random_legal(
                    env, seed=s, route=_should_route(env),
                    route_iterations=args.route_iterations,
                    route_grid_scale=args.route_grid_scale,
                    expert_route=expert_routes[str(env.board_path)],
                ))
        all_records["random_legal"] = recs

    if "greedy" in args.methods:
        logger.info("=== Running greedy min-ΔHPWL constructive baseline ===")
        all_records["greedy"] = [
            run_greedy_hpwl(
                env, route=_should_route(env),
                route_iterations=args.route_iterations,
                route_grid_scale=args.route_grid_scale,
                expert_route=expert_routes[str(env.board_path)],
            )
            for env in envs
        ]

    if "greedy_shaped" in args.methods:
        logger.info("=== Running greedy_shaped (exact CMDP cost-aware) constructive baseline ===")
        all_records["greedy_shaped"] = [
            run_greedy_shaped(
                env, route=_should_route(env),
                route_iterations=args.route_iterations,
                route_grid_scale=args.route_grid_scale,
                expert_route=expert_routes[str(env.board_path)],
            )
            for env in envs
        ]

    for sa_name, mult in (("sa_matched", 1.0), ("sa_10x", 10.0)):
        if sa_name not in args.methods:
            continue
        logger.info("=== Running %s (%.0fx matched budget, %d seeds, init=%s) ===", sa_name, mult, len(args.seeds), args.sa_init)
        recs = []
        for s in args.seeds:
            for env in envs:
                bp = str(env.board_path)
                bname = Path(bp).stem
                base_s = (
                    float(args.sa_base_seconds)
                    if args.sa_base_seconds is not None
                    else sa_budget_map.get(bname, scpt_wall_by_board.get(bp, max(0.5, 0.04 * env.n_placeable)))
                )
                recs.append(run_sa_under_mask(
                    env, time_budget_s=base_s * mult, seed=s, init_mode=args.sa_init,
                    route=_should_route(env),
                    route_iterations=args.route_iterations,
                    route_grid_scale=args.route_grid_scale,
                    expert_route=expert_routes[bp],
                ))
        all_records[sa_name] = recs

    summaries = {
        name: aggregate_method(recs, exp_recs, n_boot=args.bootstrap_samples)
        for name, recs in all_records.items()
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": args.config,
        "split": args.split,
        "n_boards": len(envs),
        "seeds": args.seeds,
        "route_enabled": bool(args.route),
        "summaries": summaries,
        "raw_records": all_records,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    logger.info("Saved baseline evaluation JSON to %s", out_path)

    md_path = Path(args.summary_md) if args.summary_md else out_path.with_suffix(".md")
    write_markdown_summary(summaries, md_path)


if __name__ == "__main__":
    main()
