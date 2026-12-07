"""Comprehensive v3 regression tests covering all 8 recommendations from the v2 report."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pcb_parser
import pytest
import torch

from scpt.env.pcb_env import (
    EnvConfig,
    PcbPlacementEnv,
    compute_action_mask,
    encode_action,
    nearest_rotation_index,
)
from scpt.model.gnn_encoder import HeteroPCBEncoder
from scpt.model.scpt_transformer import SCPTPolicy
from scpt.model.value_heads import ValueHeads
from scpt.training.bc_pretrain import BCDataset, augment_design_d4, bc_pretrain, eval_bc_loss
from scpt.training.data import build_pair_features
from scpt.training.eval_utils import evaluate_episode, evaluate_policy_on_boards

DATASET_DIR = Path(__file__).parent.parent / "dataset" / "base_raw"


# ---------------------------------------------------------------------------
# Rec 1: fp32 logit_head & deterministic greedy evaluation
# ---------------------------------------------------------------------------

def test_policy_logit_head_returns_fp32_under_bf16_autocast():
    torch.manual_seed(0)
    policy = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1, n_rotations=4)
    z_star = torch.randn(32)
    Z_placed = torch.randn(3, 32)
    F_pair = torch.randn(3, 14)
    grid_xy = torch.randn(64, 2)
    action_mask = torch.ones(4 * 64)
    placed_xy = torch.randn(3, 2)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = policy(z_star, Z_placed, F_pair, grid_xy, action_mask, placed_xy=placed_xy)

    assert logits.dtype == torch.float32, f"Expected float32 logits under bf16 autocast, got {logits.dtype}"
    assert torch.isfinite(logits).all()


def test_greedy_evaluation_is_strictly_deterministic():
    board = DATASET_DIR / "tc_logger_max232.kicad_pcb"
    if not board.exists():
        pytest.skip("dataset board missing")

    torch.manual_seed(42)
    env = PcbPlacementEnv(board, EnvConfig(grid_resolution_mm=1.0, n_rotations=4))
    encoder = HeteroPCBEncoder(hidden=32, n_mp_layers=1).eval()
    policy = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1, n_rotations=4).eval()

    r1 = evaluate_episode(policy, encoder, env, d=32, pair_dim=14, stochastic=False, precision="fp32")
    r2 = evaluate_episode(policy, encoder, env, d=32, pair_dim=14, stochastic=False, precision="fp32")
    assert r1["final_hpwl_mm"] == r2["final_hpwl_mm"]
    assert r1["reward"] == r2["reward"]
    assert r1["steps"] == r2["steps"]


# ---------------------------------------------------------------------------
# Rec 2: Dense-board feasibility, bottom_layer, AABB order, expert replay
# ---------------------------------------------------------------------------

def test_bottom_layer_mask_allows_opposite_side_and_blocks_same_side():
    comp = {
        "ref_des": "U1",
        "value": "X",
        "footprint": {
            "pads": [{"local_pos": [-0.5, 0.0], "size": [0.4, 0.4]}, {"local_pos": [0.5, 0.0], "size": [0.4, 0.4]}],
            "courtyard": {"points": [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]},
        },
    }
    design = {
        "board": {"bounds": {"x": 0.0, "y": 0.0, "w": 10.0, "h": 10.0}},
        "components": [comp, {**comp, "ref_des": "C1"}],
        "placement": {
            "positions": [
                {"component_idx": 0, "position": [5.25, 5.25], "rotation_deg": 0.0, "bottom_layer": False},
                None,
            ],
            "placement_order": [0, 1],
        },
    }
    W = H = 20
    cx = cy = 10  # cell center (5.25, 5.25)
    mask_same = compute_action_mask(design, 1, H, W, 0.5, 0.2, n_rotations=1, active_bottom_layer=False)
    mask_opp = compute_action_mask(design, 1, H, W, 0.5, 0.2, n_rotations=1, active_bottom_layer=True)
    assert mask_same[cy * W + cx] == 0.0, "Same-side cell at placed component must be blocked"
    assert mask_opp[cy * W + cx] == 1.0, "Opposite-side cell directly underneath must be legal"


def test_ciaa_acc_layer31_bottom_and_atmega_via_filtering():
    ciaa = DATASET_DIR / "ciaa_acc.kicad_pcb"
    atmega = DATASET_DIR / "ATMEGA328_Motor_Board.kicad_pcb"
    if not (ciaa.exists() and atmega.exists()):
        pytest.skip("dataset boards missing")

    d_ciaa = json.loads(pcb_parser.load_kicad_pcb(str(ciaa)))
    n_bot = sum(1 for p in d_ciaa["placement"]["positions"] if p and p.get("bottom_layer"))
    assert n_bot == 344, f"Expected 344 BOT_L12.Sig bottom parts on ciaa_acc, got {n_bot}"

    env_atm = PcbPlacementEnv(
        atmega, EnvConfig(grid_resolution_mm=0.5, max_grid_cells=12000, n_rotations=4)
    )
    # 84 Gnd-Via stitching vias + 4 zero-pad graphic logos are filtered out.
    assert 150 <= env_atm.n_placeable <= 180, f"Unexpected placeable count on ATMEGA: {env_atm.n_placeable}"
    n_bot_atm = sum(1 for i in env_atm._placement_order if env_atm._comp_bottom_layer[i])
    assert n_bot_atm >= 8, f"ATMEGA bottom-side diodes must retain bottom_layer=True, got {n_bot_atm}"


@pytest.mark.parametrize(
    "board_name,max_illegal",
    [
        ("PModBoard.kicad_pcb", 0),
        ("tc_logger_mcu.kicad_pcb", 0),
        ("Driverino-Shield.kicad_pcb", 0),
        ("Blixten.kicad_pcb", 2),
        ("gw.kicad_pcb", 2),
        ("ATMEGA328_Motor_Board.kicad_pcb", 0),
    ],
)
def test_expert_replay_legality_telescoping_and_zero_random_deadlock(board_name: str, max_illegal: int):
    board = DATASET_DIR / board_name
    if not board.exists():
        pytest.skip(f"{board_name} missing")

    cfg = EnvConfig(
        grid_resolution_mm=0.5,
        max_grid_cells=12000,
        min_spacing_mm=0.2,
        n_rotations=4,
        mask_geometry="pad_hull",
    )
    env = PcbPlacementEnv(board, cfg)
    obs, _ = env.reset(seed=42)
    exp_pos = json.loads(env._expert_json)["placement"]["positions"]
    b = env.board_bounds
    res = env.grid_resolution_mm

    illegal = 0
    sum_c_hpwl = 0.0
    for ci in env._placement_order:
        ep = exp_pos[ci]
        ex, ey = ep["position"]
        r_idx = nearest_rotation_index(ep["rotation_deg"], 4)
        cx = max(0, min(env.W - 1, int((ex - b["x"]) / res)))
        cy = max(0, min(env.H - 1, int((ey - b["y"]) / res)))
        act = encode_action(cy, cx, r_idx, env.H, env.W)
        if obs["action_mask"][act] < 0.5:
            illegal += 1
        obs, _, term, trunc, info = env.step(act)
        sum_c_hpwl += info["costs"]["c_hpwl"]
        if term or trunc:
            break

    em = info["episode_metrics"]
    assert illegal <= max_illegal, f"{board_name}: {illegal} illegal expert steps (max {max_illegal})"
    assert not em["infeasible"]
    assert 0.94 <= em["hpwl_ratio"] <= 1.08, f"{board_name}: expert replay ratio {em['hpwl_ratio']}"
    # Exact telescoping: sum(c_hpwl) / N == hpwl_ratio!
    assert abs(sum_c_hpwl / env.n_placeable - em["hpwl_ratio"]) < 1e-6
    # Incremental clearance matches Rust clearance_cost to float precision!
    assert abs(env.state.running_clearance_mm2 - em["final_clearance_mm2"]) < 1e-6

    # Random-legal rollouts must NOT deadlock and must have 0.0 mm^2 physical pad overlap!
    rng = np.random.default_rng(123)
    for _ in range(3):
        o, _ = env.reset()
        done = False
        while not done:
            legal = np.flatnonzero(o["action_mask"] > 0.5)
            assert len(legal) > 0, f"{board_name}: random-legal deadlocked!"
            o, _, t, tr, inf = env.step(int(rng.choice(legal)))
            done = t or tr
        rem = inf["episode_metrics"]
        assert not rem["infeasible"], f"{board_name}: random-legal terminated infeasible!"
        assert rem["final_pad_overlap_mm2"] < 1e-9


# ---------------------------------------------------------------------------
# Rec 3: Infeasible episodes must report None HPWL and be flagged in plots
# ---------------------------------------------------------------------------

def test_infeasible_metrics_and_visualize_filtering(tmp_path):
    from scripts.train import _summarize_completed_episodes
    from scripts.visualize import plot_episode_quality_curves

    board = DATASET_DIR / "tc_logger_mcu.kicad_pcb"
    if not board.exists():
        pytest.skip("dataset board missing")

    env = PcbPlacementEnv(board, EnvConfig(grid_resolution_mm=1.0, n_rotations=1))
    env.reset()
    em_inf = env._compute_episode_metrics(infeasible=True)
    assert em_inf["infeasible"] is True
    assert em_inf["final_hpwl_mm"] is None
    assert em_inf["hpwl_ratio"] is None
    assert em_inf["partial_hpwl_mm"] is not None

    # _summarize_completed_episodes ignores infeasible runs for HPWL mean.
    summary = _summarize_completed_episodes([
        {"return": -15.0, "final_hpwl_mm": None, "hpwl_ratio": None, "final_overlap_mm2": 0.0, "infeasible": True, "placed_fraction": 0.98},
        {"return": -16.0, "final_hpwl_mm": 10.0, "hpwl_ratio": 0.5, "final_overlap_mm2": 0.0, "infeasible": True, "placed_fraction": 0.98},
    ])
    assert summary["episode_hpwl_ratio_mean"] is None
    assert summary["episode_hpwl_mm_mean"] is None
    assert summary["episode_infeasible_rate"] == 1.0

    # visualize.py must handle 100%-infeasible boards without plotting partial HPWL.
    records = [
        {"iter": 1, "board": "Blixten", "ppo/episode_hpwl_ratio_mean": 1.01, "ppo/episode_infeasible_rate": 1.0, "ppo/episode_overlap_mm2_mean": 0.0},
        {"iter": 2, "board": "PModBoard", "ppo/episode_hpwl_ratio_mean": 0.70, "ppo/episode_infeasible_rate": 0.0, "ppo/episode_overlap_mm2_mean": 0.0},
    ]
    out_png = plot_episode_quality_curves(records, tmp_path)
    assert out_png is not None and out_png.exists()


# ---------------------------------------------------------------------------
# Rec 5 & 6: Full-episode rollouts, weighted scheduler, KL early stop, run_seeds
# ---------------------------------------------------------------------------

def test_ppo_v3_full_episode_scheduler_and_target_kl():
    from scpt.agent.ppo_eal import PPOEALTrainer
    from scripts.run_seeds import aggregate_seed_results
    from scripts.train import _SmoothWeightedBoardScheduler

    # 1. Weighted board scheduler gives large board proportionally more turns.
    fake_envs = [SimpleNamespace(n_placeable=5), SimpleNamespace(n_placeable=166)]
    sched = _SmoothWeightedBoardScheduler(fake_envs, mode="proportional", power=0.75)
    picks = [sched.next_env(i) is fake_envs[1] for i in range(100)]
    big_share = sum(picks) / len(picks)
    expected = (166 ** 0.75) / (5 ** 0.75 + 166 ** 0.75)
    assert abs(big_share - expected) < 0.03

    # 2. Full-episode rollout + target_kl early stopping on a real tiny board.
    board = DATASET_DIR / "tc_logger_mcu.kicad_pcb"
    if not board.exists():
        pytest.skip("dataset board missing")
    env = PcbPlacementEnv(board, EnvConfig(grid_resolution_mm=2.0, n_rotations=4))
    torch.manual_seed(0)
    enc = HeteroPCBEncoder(hidden=32, n_mp_layers=1)
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1, n_rotations=4)
    vh = ValueHeads(d=32, constraint_names=["c_hpwl", "c_clearance"])
    ppo_cfg = SimpleNamespace(
        d=32, pair_dim=14, clip_eps=0.2, gamma=0.99, gae_lambda=0.95, sigma=1.0,
        constraint_names=["c_hpwl", "c_clearance"],
        constraint_budgets={"c_hpwl": 1.0, "c_clearance": 0.002},
        lr=1e-2, critic_lr=1e-2, constraint_critic_lr=1e-2,
        critic_warmup_iters=0, kl_coef=0.0, epochs=6, minibatch_size=4,
        finish_episode=True, max_steps_per_iter=32, target_kl=1e-5,
        dual_alpha={"c_hpwl": 0.05, "c_clearance": 1.0}, dual_ema_decay=0.9,
        dual_max_lambda=5.0, precision="fp32",
    )
    trainer = PPOEALTrainer(pol, vh, ppo_cfg, encoder=enc)
    # Board has 4 parts, n_steps=6 -> finish_episode collects 2 full episodes = 8 steps!
    diag = trainer.update(env, n_steps=6)
    assert diag["rollout_steps"] == 8
    assert len(diag["completed_episodes"]) == 2
    assert id(env) not in trainer._env_carry
    assert diag["early_stopped_kl"] is True
    assert diag["epochs_run"] < 6

    # 3. Multi-seed aggregation.
    agg = aggregate_seed_results([
        {"seed": 42, "hpwl_ratio_gmean": 0.50, "mean_overlap_mm2": 0.0, "infeasible_rate": 0.0, "per_board": [{"board": "a.kicad_pcb", "hpwl_ratio": 0.50}]},
        {"seed": 43, "hpwl_ratio_gmean": 0.60, "mean_overlap_mm2": 0.0, "infeasible_rate": 0.0, "per_board": [{"board": "a.kicad_pcb", "hpwl_ratio": 0.60}]},
        {"seed": 44, "hpwl_ratio_gmean": 0.70, "mean_overlap_mm2": 0.0, "infeasible_rate": 0.0, "per_board": [{"board": "a.kicad_pcb", "hpwl_ratio": 0.70}]},
    ])
    assert abs(agg["hpwl_ratio_gmean"]["mean"] - 0.60) < 1e-9
    assert abs(agg["hpwl_ratio_gmean"]["std"] - 0.10) < 1e-9


# ---------------------------------------------------------------------------
# Rec 8: D4 dihedral symmetry invariance, origin-invariant F_pair, smoothed BC
# ---------------------------------------------------------------------------

def test_d4_augmentation_exact_invariance_and_origin_invariant_pair_features():
    board = DATASET_DIR / "Blixten.kicad_pcb"
    if not board.exists():
        pytest.skip("Blixten missing")

    raw_json = pcb_parser.load_kicad_pcb(str(board))
    design = json.loads(raw_json)
    base_hpwl = pcb_parser.hpwl(raw_json)
    base_ov = pcb_parser.clearance_cost(raw_json, 0.0)
    base_pad_ov = pcb_parser.pad_overlap_cost(raw_json, 0.0)

    for flip_x in (False, True):
        for k_rot in range(4):
            aug = augment_design_d4(design, k_rot=k_rot, flip_x=flip_x)
            aug_json = json.dumps(aug)
            assert abs(pcb_parser.hpwl(aug_json) - base_hpwl) < 1e-5, f"HPWL drifted on D4(k={k_rot}, flip={flip_x})"
            assert abs(pcb_parser.clearance_cost(aug_json, 0.0) - base_ov) < 1e-4
            assert abs(pcb_parser.pad_overlap_cost(aug_json, 0.0) - base_pad_ov) < 1e-4

    # Origin translation invariance of build_pair_features when active component is unplaced.
    d_part = json.loads(raw_json)
    d_part["placement"]["positions"][1] = None
    f1 = build_pair_features(d_part, active_idx=1, placed_indices=[0, 2])
    d_shifted = json.loads(json.dumps(d_part))
    d_shifted["board"]["bounds"]["x"] += 500.0
    d_shifted["board"]["bounds"]["y"] -= 300.0
    for p in d_shifted["placement"]["positions"]:
        if p is not None:
            p["position"][0] += 500.0
            p["position"][1] -= 300.0
    f2 = build_pair_features(d_shifted, active_idx=1, placed_indices=[0, 2])
    assert torch.allclose(f1, f2, atol=1e-5), "Pair features must be invariant to board origin shift"


def test_bc_d4_augmentation_and_spatial_smoothing_with_early_stopping():
    board_tr = DATASET_DIR / "PModBoard.kicad_pcb"
    board_va = DATASET_DIR / "tc_logger_max232.kicad_pcb"
    if not (board_tr.exists() and board_va.exists()):
        pytest.skip("dataset boards missing")

    torch.manual_seed(0)
    cfg = SimpleNamespace(
        grid_resolution_mm=2.0, min_spacing_mm=0.2, n_rotations=4,
        d=32, pair_dim=14, epochs=4, lr=3e-3, weight_decay=1e-4,
        bc_batch_size=16, augment_d4=True, spatial_label_sigma_cells=1.5,
        patience=2, precision="fp32",
    )
    ds_tr = BCDataset([board_tr], cfg)
    assert len(ds_tr) == 8, f"D4 augmentation should create 8 episodes per board, got {len(ds_tr)}"

    val_cfg = SimpleNamespace(**vars(cfg))
    val_cfg.augment_d4 = False
    val_cfg.spatial_label_sigma_cells = 0.0
    ds_va = BCDataset([board_va], val_cfg)

    enc = HeteroPCBEncoder(hidden=32, n_mp_layers=1)
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1, n_rotations=4)
    init_tr = eval_bc_loss(pol, ds_tr, val_cfg, encoder=enc)
    history = bc_pretrain(pol, ds_tr, cfg, encoder=enc, val_dataset=ds_va)
    assert len(history) >= 1
    assert math.isfinite(eval_bc_loss(pol, ds_va, val_cfg, encoder=enc))
    assert eval_bc_loss(pol, ds_tr, val_cfg, encoder=enc) < init_tr
