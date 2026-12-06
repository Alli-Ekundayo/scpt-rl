"""Tests for the SCPT-RL Gymnasium env."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scpt.env.pcb_env import EnvConfig, PcbPlacementEnv

FIXTURE = Path(__file__).parent / "fixtures" / "minimal.kicad_pcb"


def test_reset_returns_obs_and_info():
    env = PcbPlacementEnv(FIXTURE)
    obs, info = env.reset(seed=42)
    assert isinstance(obs, dict)
    assert "action_mask" in obs
    assert "grid_xy" in obs
    assert "placed_comp_indices" in obs
    assert isinstance(info, dict)


def test_observation_shapes():
    env = PcbPlacementEnv(FIXTURE)
    obs, _ = env.reset(seed=42)
    # Grid is 100mm x 100mm board at 0.5mm resolution → 200x200 = 40000 cells
    assert obs["action_mask"].shape == (env.H * env.W,)
    assert obs["grid_xy"].shape == (env.H * env.W, 2)
    assert obs["placed_comp_indices"].shape == (10_000,)


def test_action_space_is_discrete():
    env = PcbPlacementEnv(FIXTURE)
    env.reset(seed=42)
    assert env.action_space.n == env.H * env.W


def test_step_returns_five_tuple():
    env = PcbPlacementEnv(FIXTURE)
    obs, _ = env.reset(seed=42)
    # Pick a legal action.
    legal = (obs["action_mask"] > 0).nonzero()[0]
    if len(legal) == 0:
        pytest.skip("no legal actions in fixture")
    result = env.step(int(legal[0]))
    assert len(result) == 5  # (obs, reward, terminated, truncated, info)


def test_step_returns_cost_dict():
    env = PcbPlacementEnv(FIXTURE)
    obs, _ = env.reset(seed=42)
    legal = (obs["action_mask"] > 0).nonzero()[0]
    if len(legal) == 0:
        pytest.skip("no legal actions")
    _, _, _, _, info = env.step(int(legal[0]))
    assert "costs" in info
    costs = info["costs"]
    assert "c_clearance" in costs
    assert "c_hpwl" in costs
    assert "r_tier2" in costs


def test_episode_terminates_when_all_placed():
    env = PcbPlacementEnv(FIXTURE)
    obs, _ = env.reset(seed=42)
    done = False
    steps = 0
    max_steps = 100  # guard against infinite loops
    while not done and steps < max_steps:
        legal = (obs["action_mask"] > 0).nonzero()[0]
        if len(legal) == 0:
            break  # infeasible mask
        obs, _, terminated, truncated, _ = env.step(int(legal[0]))
        done = terminated or truncated
        steps += 1
    assert done, "episode should terminate after placing all components"


def test_reset_reloads_fresh_placement():
    env = PcbPlacementEnv(FIXTURE)
    env.reset(seed=42)
    # Take a step to advance.
    obs, _ = env.reset(seed=42)
    legal = (obs["action_mask"] > 0).nonzero()[0]
    if len(legal) > 0:
        env.step(int(legal[0]))
    # Reset again — should be back to an empty, unplaced board at step_idx=0.
    obs2, _ = env.reset(seed=42)
    assert env.state.step_idx == 0
    assert all(p is None for p in env.state.design["placement"]["positions"])
    assert (obs2["action_mask"] > 0).any()


def test_custom_max_components():
    cfg = EnvConfig(max_components=50)
    env = PcbPlacementEnv(FIXTURE, cfg=cfg)
    obs, _ = env.reset(seed=42)
    assert env.observation_space["placed_comp_indices"].shape == (50,)
    assert obs["placed_comp_indices"].shape == (50,)


def test_mask_forbids_board_edge_placements():
    """Legal cells must not push the active component's courtyard off the board.

    Directly exercises the Guard-1 boundary fix in ``_compute_mask``.  For
    every cell the mask marks as legal we assert that its (row, col) index is
    at least ``a_half_{h,w}`` away from each board edge, where those values
    mirror the exclusion band the new guard zeroes out.

    The fixture has no courtyard polygons so the fallback path (2 + margin)
    is exercised.  The 100mm / 0.5mm = 200×200 grid is large enough that a
    3-cell border should still leave legal cells inside.  If the mask is
    all-zero (every cell blocked by already-placed components) the test skips
    rather than giving a false pass.
    """
    import math

    env = PcbPlacementEnv(FIXTURE)
    obs, _ = env.reset(seed=42)

    mask = obs["action_mask"]
    legal_flat = (mask > 0).nonzero()[0]
    if len(legal_flat) == 0:
        pytest.skip("no legal actions in fixture — boundary test not applicable")

    # Reproduce the half-extents the same way _compute_mask does.
    st = env.state
    active_order_idx = st.step_idx if st.step_idx < len(st.placement_order) else 0
    active_comp_idx = st.placement_order[active_order_idx]
    active_comp = st.design["components"][active_comp_idx]
    from scpt.env.pcb_env import _get_component_half_extents, _mask_margin_cells

    res = env.cfg.grid_resolution_mm
    margin = _mask_margin_cells(env.cfg.min_spacing_mm, res)
    a_half_w, a_half_h = _get_component_half_extents(active_comp, res, margin)
    a_half_h = min(a_half_h, max(0, (env.H - 1) // 2))
    a_half_w = min(a_half_w, max(0, (env.W - 1) // 2))

    rows, cols = np.unravel_index(legal_flat, (env.H, env.W))

    assert (rows >= a_half_h).all(), (
        f"Legal cell(s) within {a_half_h} rows of top edge — boundary guard broken."
    )
    assert (rows < env.H - a_half_h).all(), (
        f"Legal cell(s) within {a_half_h} rows of bottom edge."
    )
    assert (cols >= a_half_w).all(), (
        f"Legal cell(s) within {a_half_w} cols of left edge."
    )
    assert (cols < env.W - a_half_w).all(), (
        f"Legal cell(s) within {a_half_w} cols of right edge."
    )


def test_env_with_4_rotations_applies_rotation_and_emits_episode_metrics():
    """n_rotations=4 expands action space 4x, writes rotation_deg, normalizes c_hpwl,
    and attaches completed-episode metrics including zero true overlap."""
    board = Path(__file__).parent.parent / "dataset" / "base_raw" / "PModBoard.kicad_pcb"
    if not board.exists():
        board = FIXTURE
    cfg = EnvConfig(grid_resolution_mm=0.5, min_spacing_mm=0.2, n_rotations=4)
    env = PcbPlacementEnv(board, cfg=cfg)
    obs, _ = env.reset(seed=42)

    n_cells = env.H * env.W
    assert env.action_space.n == 4 * n_cells
    assert obs["action_mask"].shape == (4 * n_cells,)

    # Pick a legal action specifically from rotation slice 1 (90 deg).
    rot1_legal = (obs["action_mask"][n_cells : 2 * n_cells] > 0.5).nonzero()[0]
    assert len(rot1_legal) > 0
    action_90 = int(n_cells + rot1_legal[0])
    active_first = env.current_active_index()
    obs, reward, terminated, truncated, info = env.step(action_90)
    assert env.state.design["placement"]["positions"][active_first]["rotation_deg"] == 90.0
    assert "c_hpwl" in info["costs"]

    # Finish the episode using legal actions and check episode_metrics.
    rng = np.random.default_rng(7)
    done = terminated or truncated
    while not done:
        legal = np.flatnonzero(obs["action_mask"] > 0.5)
        assert len(legal) > 0
        obs, reward, terminated, truncated, info = env.step(int(rng.choice(legal)))
        done = terminated or truncated

    assert "episode_metrics" in info
    em = info["episode_metrics"]
    assert em["infeasible"] is False
    assert em["final_pad_overlap_mm2"] == 0.0, f"Pad-hull mask should prevent copper overlap, got {em['final_pad_overlap_mm2']}"
    assert em["final_overlap_mm2"] >= 0.0
    assert em["final_hpwl_mm"] >= 0.0
    assert em["expert_hpwl_mm"] >= 0.0
    assert em["placed_fraction"] == 1.0
