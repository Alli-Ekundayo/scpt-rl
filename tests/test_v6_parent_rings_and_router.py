"""Tests for SCPT-RL v6 upgrades: deterministic router, parent-ring masks,
diff-pair costs, BC aux anchor, seamless resume, and routability selection score.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pcb_parser
import pcb_router
import pytest
import torch

from scpt.agent.lagrangian import MomentumDualUpdater
from scpt.agent.ppo_eal import PPOEALTrainer
from scpt.env.pcb_env import EnvConfig, PcbPlacementEnv, compute_action_mask
from scpt.model.gnn_encoder import HeteroPCBEncoder
from scpt.model.scpt_transformer import SCPTPolicy
from scpt.model.value_heads import ValueHeads
from scpt.rules import RuleConfig, step_domain_costs
from scpt.semantics import annotate_design_semantics
from scpt.training.bc_pretrain import BCDataset
from scpt.training.data import DEFAULT_PAIR_DIM
from scpt.training.eval_utils import evaluate_policy_on_boards, expert_routing_baselines
from tests.test_v5_domain_rules import _make_synthetic_pcb

BASE_DIR = Path(__file__).parent.parent / "dataset" / "base_raw"


def test_pcb_router_bit_deterministic():
    """Repeated pcb_router.route() calls must be bit-for-bit identical and 100% routed."""
    for name, expected_nets in [("PModBoard.kicad_pcb", 6), ("tc_logger_silabs.kicad_pcb", 8)]:
        board = BASE_DIR / name
        if not board.exists():
            pytest.skip(f"{name} missing")
        raw = pcb_parser.load_kicad_pcb(str(board))
        runs = [json.loads(pcb_router.route(raw, 2, 2))["routes"]["stats"] for _ in range(5)]
        assert all(r == runs[0] for r in runs), f"Non-deterministic routing on {name}: {runs}"
        assert runs[0]["num_routed_nets"] == expected_nets


def test_parent_ring_masks_constrain_decap_crystal_protection_with_fallback():
    design = _make_synthetic_pcb()
    sem = annotate_design_semantics(design)
    H, W, res = 80, 100, 1.0

    # Place only U1 (MCU at 35,40) and J1 (USB at 4,40)
    partial = json.loads(json.dumps(design))
    partial["placement"]["positions"] = [None] * len(design["components"])
    partial["placement"]["positions"][0] = design["placement"]["positions"][0]  # J1 at (4, 40)
    partial["placement"]["positions"][3] = design["placement"]["positions"][3]  # U1 at (35, 40)

    # 1. Decap C1 (idx 4) must be constrained within decap_ring_mm=8.0 of U1's VDD pad at (30.5, 38.0)
    m_decap = compute_action_mask(
        partial, 4, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard_fallback",
        semantics=sem, enforce_parent_rings=True, decap_ring_mm=8.0,
    ).reshape(H, W)
    assert m_decap.sum() > 0
    assert m_decap[38, 26] == 1.0   # ~4.5 mm from VDD pad -> legal
    assert m_decap[70, 90] == 0.0   # far corner -> masked out!

    # 2. Crystal Y1 (idx 5) must be constrained within crystal_ring_mm=10.0 of U1's XTAL pad at (39.5, 42.0)
    m_xtal = compute_action_mask(
        partial, 5, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard_fallback",
        semantics=sem, enforce_parent_rings=True, crystal_ring_mm=10.0,
    ).reshape(H, W)
    assert m_xtal.sum() > 0
    assert m_xtal[42, 43] == 1.0    # ~3.5 mm from XTAL pad -> legal
    assert m_xtal[10, 10] == 0.0    # far away -> masked out!

    # 3. ESD diode D1 (idx 1) must be constrained within protection_ring_mm=12.0 of J1's USB_DP pad at (4, 40)
    m_prot = compute_action_mask(
        partial, 1, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard_fallback",
        semantics=sem, enforce_parent_rings=True, protection_ring_mm=12.0,
    ).reshape(H, W)
    assert m_prot.sum() > 0
    assert m_prot[40, 11] == 1.0    # ~7 mm from J1 -> legal
    assert m_prot[40, 80] == 0.0    # far right -> masked out!

    # 4. Tiny impossible ring (0.5mm inside U1 body) must gracefully widen/relax -> never 0 legal cells!
    m_fallback = compute_action_mask(
        partial, 4, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard_fallback",
        semantics=sem, enforce_parent_rings=True, decap_ring_mm=0.5,
    )
    assert m_fallback.sum() > 0


def test_esd_signal_priority_eliminates_spurious_power_rail_links_and_diff_pair_step_cost():
    gw = BASE_DIR / "gw.kicad_pcb"
    if gw.exists():
        d_gw = json.loads(pcb_parser.load_kicad_pcb(str(gw)))
        sem_gw = annotate_design_semantics(d_gw)
        # U10 (Ethernet ESD array) must NOT link to J3 via board-wide P3V3 rail!
        for lk in sem_gw.protection_links:
            pref = d_gw["components"][lk.prot_idx]["ref_des"]
            net_nm = sem_gw.nets[lk.net_idx].name
            assert not (pref == "U10" and net_nm == "P3V3"), "Spurious P3V3 ESD link should be skipped"

    # Diff-pair incremental step cost fires cleanly when both legs have >=2 placed pads
    design = _make_synthetic_pcb()
    # Add a second USB_DM net paired with USB_DP
    design["nets"][2]["diff_pair_id"] = "USB_DM"
    design["nets"].append({
        "name": "USB_DM",
        "role": "signal",
        "role_confidence": 0.8,
        "diff_pair_id": "USB_DP",
        "pads": [[0, 2], [3, 4]],
    })
    sem = annotate_design_semantics(design)
    dc = step_domain_costs(design, active_idx=3, semantics=sem, cfg=RuleConfig())
    assert dc["c_diff_pair_active"] == 1.0
    assert dc["c_diff_pair"] >= 0.0


def test_bc_aux_anchor_and_seamless_resume_preserves_iter0_ref(tmp_path: Path):
    import sys
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.train import load_checkpoint, save_checkpoint

    board = BASE_DIR / "tc_logger_max232.kicad_pcb"
    if not board.exists():
        pytest.skip("tc_logger_max232 missing")

    cfg = SimpleNamespace(
        model=SimpleNamespace(d=32, pair_dim=DEFAULT_PAIR_DIM, n_heads=2, n_layers=1, gnn_layers=1),
        env=SimpleNamespace(grid_resolution_mm=1.0, min_spacing_mm=0.2, n_rotations=4),
        ppo=SimpleNamespace(constraint_names=["c_clearance"]),
    )
    enc = HeteroPCBEncoder(hidden=32, n_mp_layers=1)
    pol = SCPTPolicy(d=32, pair_dim=DEFAULT_PAIR_DIM, n_heads=2, n_layers=1, n_rotations=4)
    vh = ValueHeads(d=32, constraint_names=["c_clearance"])
    ppo_cfg = SimpleNamespace(
        d=32, pair_dim=DEFAULT_PAIR_DIM, clip_eps=0.2, gamma=0.99, gae_lambda=0.95, sigma=1.0,
        constraint_names=["c_clearance"], constraint_budgets={"c_clearance": 0.001},
        lr=2e-4, critic_lr=3e-4, constraint_critic_lr=1e-4,
        epochs=1, minibatch_size=4, finish_episode=True, max_steps_per_iter=16,
        dual_alpha=1.0, dual_ema_decay=0.9, dual_max_lambda=15.0,
        kl_coef=0.08, bc_aux_coef=0.05, bc_aux_batch_size=4, bc_aux_sigma_cells=1.5,
        normalize_loss_by_lambda=False, precision="fp32", seed=42,
    )
    trainer = PPOEALTrainer(pol, vh, ppo_cfg, encoder=enc)

    # Save iter_000000.pt (true BC weights)
    iter0 = save_checkpoint(tmp_path, enc, pol, vh, trainer.dual_updater, 0, cfg, optimizer=trainer.optimizer)
    w0_before = pol.logit_head.weight.detach().clone()

    # Attach BC aux steps and run one PPO update (modifies weights & optimizer state)
    bc_cfg = SimpleNamespace(
        grid_resolution_mm=1.0, min_spacing_mm=0.2, n_rotations=4,
        mask_geometry="courtyard_fallback", filter_non_components=True,
        lock_mechanical_parts=True, parent_first_ordering=True,
        enforce_parent_rings=True, d=32, pair_dim=DEFAULT_PAIR_DIM, augment_d4=False,
    )
    ds = BCDataset([str(board)], bc_cfg)
    trainer.set_bc_reference()
    trainer.set_bc_aux_steps(ds.all_steps())
    env = PcbPlacementEnv(board, EnvConfig(grid_resolution_mm=1.0, n_rotations=4, enforce_parent_rings=True))
    diag = trainer.update(env, n_steps=8)
    assert diag["bc_aux_loss"] > 0.0

    # Save iter_000001.pt with optimizer + bc_ref_path pointing to iter_000000.pt
    iter1 = save_checkpoint(
        tmp_path, enc, pol, vh, trainer.dual_updater, 1, cfg,
        optimizer=trainer.optimizer, bc_ref_path=str(iter0),
    )

    # Resume into a brand-new trainer and verify optimizer state + iter-0 BC reference
    enc2 = HeteroPCBEncoder(hidden=32, n_mp_layers=1)
    pol2 = SCPTPolicy(d=32, pair_dim=DEFAULT_PAIR_DIM, n_heads=2, n_layers=1, n_rotations=4)
    vh2 = ValueHeads(d=32, constraint_names=["c_clearance"])
    trainer2 = PPOEALTrainer(pol2, vh2, ppo_cfg, encoder=enc2)
    meta: dict = {}
    loaded_iter = load_checkpoint(iter1, enc2, pol2, vh2, trainer2.dual_updater, optimizer=trainer2.optimizer, out_meta=meta)
    assert loaded_iter == 1
    assert meta["bc_ref_path"] == str(iter0)
    assert len(trainer2.optimizer.state) > 0, "Optimizer momentum state must be restored on resume"
    assert trainer2.set_bc_reference_from_checkpoint(meta["bc_ref_path"])
    assert torch.allclose(trainer2._ref_policy.logit_head.weight, w0_before)


def test_routability_aware_selection_score():
    board = BASE_DIR / "tc_logger_max232.kicad_pcb"
    if not board.exists():
        pytest.skip("tc_logger_max232 missing")

    env = PcbPlacementEnv(
        board,
        EnvConfig(grid_resolution_mm=1.0, n_rotations=4, mask_geometry="courtyard_fallback", enforce_parent_rings=True),
    )
    cache = expert_routing_baselines([env], num_iterations=2, grid_scale=2)
    assert str(env.board_path) in cache
    assert cache[str(env.board_path)]["num_routed_nets"] == cache[str(env.board_path)]["total_nets"]

    enc = HeteroPCBEncoder(hidden=32, n_mp_layers=1).eval()
    pol = SCPTPolicy(d=32, pair_dim=DEFAULT_PAIR_DIM, n_heads=2, n_layers=1, n_rotations=4).eval()
    summary = evaluate_policy_on_boards(
        pol, enc, [env], None, d=32, pair_dim=DEFAULT_PAIR_DIM,
        route_eval=True, route_iterations=2, route_grid_scale=2,
        expert_route_cache=cache, route_wl_weight=0.30, route_via_weight=0.05,
    )
    assert summary["routed_wl_ratio_gmean"] is not None and summary["routed_wl_ratio_gmean"] > 0.0
    assert summary["routed_via_ratio_mean"] is not None
    assert summary["per_board"][0]["routing"] is not None
    assert np.isfinite(summary["selection_score"])


def test_hpwl_potential_end_to_end_bc_ppo_and_eval_mask_tiers():
    """End-to-end check: ΔHPWL potential through BC, PPO-EAL, evaluate_episode + mask_tier_counts."""
    board = BASE_DIR / "tc_logger_max232.kicad_pcb"
    if not board.exists():
        pytest.skip("tc_logger_max232 missing")

    from types import SimpleNamespace
    from scripts.train import _build_bc_cfg
    from scpt.agent.ppo_eal import PPOEALTrainer
    from scpt.model.value_heads import ValueHeads
    from scpt.training.bc_pretrain import BCDataset, bc_pretrain
    from scpt.training.eval_utils import evaluate_episode
    from scpt.utils import load_cfg

    # 1. Verify bc.enforce_parent_rings overrides env.enforce_parent_rings
    master_cfg = load_cfg("configs/kaggle_ijcai.yaml")
    bc_ns = _build_bc_cfg(master_cfg)
    assert master_cfg.env.enforce_parent_rings is True
    assert bc_ns.enforce_parent_rings is False
    assert bc_ns.use_hpwl_potential is True

    # 2. Build tiny policy with use_hpwl_potential=True
    env = PcbPlacementEnv(
        board,
        EnvConfig(grid_resolution_mm=1.0, n_rotations=4, mask_geometry="courtyard_fallback", enforce_parent_rings=True),
    )
    enc = HeteroPCBEncoder(hidden=32, n_mp_layers=1)
    pol = SCPTPolicy(
        d=32, pair_dim=DEFAULT_PAIR_DIM, n_heads=2, n_layers=1,
        n_rotations=4, use_hpwl_potential=True,
    )
    vh = ValueHeads(d=32, constraint_names=["c_clearance", "c_decap"])

    # 3. BC dataset & 1 epoch with use_hpwl_potential=True + rings OFF
    tiny_bc_cfg = SimpleNamespace(
        grid_resolution_mm=1.0, max_grid_cells=None, min_spacing_mm=0.2,
        n_rotations=4, mask_geometry="courtyard_fallback",
        filter_non_components=True, lock_mechanical_parts=True,
        parent_first_ordering=True, edge_clearance_mm=0.5,
        enforce_keepouts=True, enforce_edge_parts=True, edge_io_band_mm=3.5,
        enforce_hv_creepage=True, hv_creepage_mm=2.0,
        enforce_parent_rings=False, use_hpwl_potential=True,
        d=32, pair_dim=DEFAULT_PAIR_DIM, epochs=1, lr=1e-3,
        bc_batch_size=8, augment_d4=False, spatial_label_sigma_cells=1.5,
        precision="fp32",
    )
    ds = BCDataset([str(board)], tiny_bc_cfg)
    steps = ds.all_steps()
    assert steps and any("hpwl_map" in s["obs"] for s in steps)
    hist = bc_pretrain(pol, ds, tiny_bc_cfg, encoder=enc)
    assert len(hist) == 1 and np.isfinite(hist[0])

    # 4. PPO-EAL update with KL-to-BC reference + ΔHPWL potential
    ppo_cfg = SimpleNamespace(
        d=32, pair_dim=DEFAULT_PAIR_DIM, clip_eps=0.2, gamma=0.99, gae_lambda=0.95,
        sigma=1.0, constraint_names=["c_clearance", "c_decap"],
        constraint_budgets={"c_clearance": 0.001, "c_decap": 0.04},
        lr=1e-4, critic_lr=3e-4, constraint_critic_lr=1e-4, critic_warmup_iters=0,
        kl_coef=0.02, bc_aux_coef=0.0, normalize_loss_by_lambda=False,
        epochs=1, minibatch_size=8, finish_episode=True, max_steps_per_iter=64,
        target_kl=0.05, dual_alpha=0.15, dual_ema_decay=0.9, dual_max_lambda=2.5,
        precision="fp32",
    )
    trainer = PPOEALTrainer(pol, vh, ppo_cfg, encoder=enc)
    trainer.set_bc_reference()
    diag = trainer.update(env, n_steps=16)
    assert np.isfinite(diag["policy_loss"]) and np.isfinite(diag["kl_to_bc"])

    # 5. evaluate_episode must populate mask_tier_counts for Table 2
    ep = evaluate_episode(pol.eval(), enc.eval(), env, d=32, pair_dim=DEFAULT_PAIR_DIM)
    assert isinstance(ep.get("mask_tier_counts"), dict) and sum(ep["mask_tier_counts"].values()) > 0
    assert ep["hpwl_ratio"] is not None and np.isfinite(ep["hpwl_ratio"])

