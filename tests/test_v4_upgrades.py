"""Comprehensive v4 regression tests covering all recommendations from the v3 report."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pcb_parser
import pcb_router
import pytest
import torch

from scpt.agent.ppo_eal import PPOEALTrainer
from scpt.env.pcb_env import EnvConfig, PcbPlacementEnv
from scpt.model.gnn_encoder import HeteroPCBEncoder
from scpt.model.scpt_transformer import SCPTPolicy
from scpt.model.value_heads import ValueHeads
from scpt.training.eval_utils import evaluate_policy_on_boards
from scpt.utils import load_cfg, validate_cfg

BASE_RAW = REPO_ROOT / "dataset" / "base_raw"
OPEN_SOURCE = REPO_ROOT / "dataset" / "open_source"


# ---------------------------------------------------------------------------
# Rec 1: Hard courtyard_fallback mask enforces 0 courtyard & 0 pad overlap
#        wherever feasible, and falls back to pad_hull (never deadlocks) on
#        ultra-dense / oversized-module boards.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "board_path,expect_zero_courtyard",
    [
        (BASE_RAW / "PModBoard.kicad_pcb", True),
        (BASE_RAW / "Driverino-Shield.kicad_pcb", True),
        (BASE_RAW / "gw.kicad_pcb", True),
        (OPEN_SOURCE / "twonkie.kicad_pcb", True),
        (OPEN_SOURCE / "ESP32-PoE_Rev_L1.kicad_pcb", True),
        (BASE_RAW / "Blixten.kicad_pcb", False),
        (OPEN_SOURCE / "ethersweep.kicad_pcb", False),
        (OPEN_SOURCE / "upsy-desky.kicad_pcb", False),
    ],
)
def test_courtyard_fallback_zero_pad_overlap_and_zero_deadlock(
    board_path: Path, expect_zero_courtyard: bool
):
    if not board_path.exists():
        pytest.skip(f"{board_path.name} missing")

    cfg = EnvConfig(
        grid_resolution_mm=0.5,
        max_grid_cells=12000,
        min_spacing_mm=0.2,
        n_rotations=4,
        mask_geometry="courtyard_fallback",
        filter_non_components=True,
        parent_first_ordering=False,
    )
    env = PcbPlacementEnv(board_path, cfg)
    for seed in (10, 11):
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        done = False
        info = {}
        while not done:
            legal = np.flatnonzero(obs["action_mask"] > 0.5)
            assert len(legal) > 0, f"{board_path.name} deadlocked under courtyard_fallback!"
            obs, _, term, trunc, info = env.step(int(rng.choice(legal)))
            done = term or trunc
        em = info["episode_metrics"]
        assert not em["infeasible"]
        assert em["placed_fraction"] == 1.0
        assert em["final_pad_overlap_mm2"] < 1e-9, (
            f"{board_path.name}: expected 0 pad overlap, got {em['final_pad_overlap_mm2']}"
        )
        if expect_zero_courtyard:
            assert em["final_overlap_mm2"] < 1e-9, (
                f"{board_path.name}: expected 0 courtyard overlap, got {em['final_overlap_mm2']}"
            )


# ---------------------------------------------------------------------------
# Rec 2 & 3: Single-constraint PPO-EAL without (1+λ) reward gradient muting
#            and hard-gated checkpoint selection score.
# ---------------------------------------------------------------------------

def test_ppo_eal_single_constraint_without_lambda_loss_division():
    board = BASE_RAW / "PModBoard.kicad_pcb"
    if not board.exists():
        pytest.skip("PModBoard missing")

    env = PcbPlacementEnv(
        board,
        EnvConfig(grid_resolution_mm=2.0, n_rotations=4, mask_geometry="courtyard_fallback"),
    )
    torch.manual_seed(0)
    enc = HeteroPCBEncoder(hidden=32, n_mp_layers=1)
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1, n_rotations=4)
    vh = ValueHeads(d=32, constraint_names=["c_clearance"])
    ppo_cfg = SimpleNamespace(
        d=32,
        pair_dim=14,
        clip_eps=0.2,
        gamma=0.99,
        gae_lambda=0.95,
        sigma=1.0,
        constraint_names=["c_clearance"],
        constraint_budgets={"c_clearance": 0.001},
        lr=6e-5,
        critic_lr=3e-4,
        constraint_critic_lr=1e-4,
        critic_warmup_iters=0,
        kl_coef=0.02,
        normalize_loss_by_lambda=False,
        epochs=2,
        minibatch_size=8,
        finish_episode=True,
        max_steps_per_iter=32,
        target_kl=0.015,
        dual_alpha={"c_clearance": 1.0},
        dual_ema_decay=0.9,
        dual_max_lambda=10.0,
        precision="fp32",
    )
    trainer = PPOEALTrainer(pol, vh, ppo_cfg, encoder=enc)
    trainer.set_bc_reference()
    assert trainer.normalize_loss_by_lambda is False
    diag = trainer.update(env, n_steps=10)
    assert list(diag["lambdas"].keys()) == ["c_clearance"]
    assert diag["rollout_steps"] >= 10
    assert np.isfinite(diag["policy_loss"])


def test_hard_gated_selection_score_rejects_excess_overlap(monkeypatch):
    """Any courtyard-compliant checkpoint MUST strictly beat an overlapping one,
    even when the overlapping layout has much lower HPWL."""
    from scpt.training import eval_utils

    class _DummyEnv:
        def __init__(self, name: str):
            self.board_path = name

    def _fake_eval_clean(policy, encoder, env, d, pair_dim, stochastic=False, precision="fp32"):
        return {
            "reward": -5.0,
            "mean_step_reward": -1.0,
            "steps": 5,
            "costs": {},
            "terminated_normally": True,
            "stochastic": False,
            "final_hpwl_mm": 120.0,
            "expert_hpwl_mm": 100.0,
            "hpwl_ratio": 1.20,
            "final_overlap_mm2": 0.0,
            "expert_overlap_mm2": 0.0,
            "final_pad_overlap_mm2": 0.0,
            "expert_pad_overlap_mm2": 0.0,
            "board_area_mm2": 1000.0,
            "placed_count": 5,
            "total_components": 5,
            "placed_fraction": 1.0,
            "infeasible": False,
        }

    def _fake_eval_cheating(policy, encoder, env, d, pair_dim, stochastic=False, precision="fp32"):
        r = _fake_eval_clean(policy, encoder, env, d, pair_dim)
        r["final_hpwl_mm"] = 60.0
        r["hpwl_ratio"] = 0.60
        r["final_overlap_mm2"] = 100.0  # 10% of board area!
        return r

    # Patch PcbPlacementEnv check so _DummyEnv passes through cleanly.
    dummy_pol = torch.nn.Linear(2, 2)
    monkeypatch.setattr(eval_utils, "PcbPlacementEnv", _DummyEnv)

    monkeypatch.setattr(eval_utils, "evaluate_episode", _fake_eval_clean)
    s_clean = evaluate_policy_on_boards(
        dummy_pol, None, [_DummyEnv("b1.kicad_pcb")], None, d=32, pair_dim=14,
        max_excess_overlap_frac=0.002,
    )
    monkeypatch.setattr(eval_utils, "evaluate_episode", _fake_eval_cheating)
    s_cheat = evaluate_policy_on_boards(
        dummy_pol, None, [_DummyEnv("b1.kicad_pcb")], None, d=32, pair_dim=14,
        max_excess_overlap_frac=0.002,
    )

    assert s_clean["overlap_compliant"] is True
    assert s_cheat["overlap_compliant"] is False
    assert s_clean["selection_score"] == pytest.approx(1.20)
    assert s_cheat["selection_score"] > 100.0
    assert s_clean["selection_score"] < s_cheat["selection_score"]


# ---------------------------------------------------------------------------
# Rec 4: KiCad 4/5 numeric pad numbers + pcb_router routes all multi-pad nets
#        + scripts/eval.py --route routes the greedy layout.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "board_name,expected_nets",
    [
        ("tc_logger_silabs.kicad_pcb", 8),
        ("voltage_datalogger_afe.kicad_pcb", 9),
        ("PModBoard.kicad_pcb", 6),
    ],
)
def test_parser_pad_indices_and_router_all_nets(board_name: str, expected_nets: int):
    board = BASE_RAW / board_name
    if not board.exists():
        pytest.skip(f"{board_name} missing")

    raw = pcb_parser.load_kicad_pcb(str(board))
    design = json.loads(raw)
    hpwl = float(pcb_parser.hpwl(raw))

    # Every pad referenced by a net must map uniquely (no collapsing all pins to last pad).
    seen_pad_refs = set()
    multi_pad_nets = 0
    for net in design["nets"]:
        if len(net["pads"]) >= 2:
            multi_pad_nets += 1
        for pr in net["pads"]:
            key = (int(pr[0]), int(pr[1]))
            assert key not in seen_pad_refs, f"{board_name}: pad {key} assigned to multiple nets!"
            seen_pad_refs.add(key)
    assert multi_pad_nets == expected_nets

    routed = json.loads(pcb_router.route(raw, 5, 2))
    stats = routed["routes"]["stats"]
    assert stats["total_nets"] == expected_nets, (
        f"{board_name}: router saw {stats['total_nets']}/{expected_nets} nets"
    )
    assert stats["num_routed_nets"] == expected_nets
    assert stats["completion_rate"] == pytest.approx(1.0)
    assert stats["wirelength_mm"] >= 0.9 * hpwl, (
        f"{board_name}: routed WL ({stats['wirelength_mm']:.1f}mm) should be >= ~HPWL ({hpwl:.1f}mm)"
    )


# ---------------------------------------------------------------------------
# Rec 5: Zero repo AND zero base_raw project-family leakage in expanded.yaml
# ---------------------------------------------------------------------------

def test_expanded_config_zero_repo_and_family_leakage():
    cfg = load_cfg(str(REPO_ROOT / "configs" / "expanded.yaml"))
    validate_cfg(cfg, [
        "env.board_paths", "env.mask_geometry", "bc.board_paths",
        "bc.val_board_paths", "eval.board_paths", "eval.max_excess_overlap_frac",
        "ppo.constraint_names", "ppo.normalize_loss_by_lambda",
    ])
    assert cfg.env.mask_geometry == "courtyard_fallback"
    assert "c_clearance" in cfg.ppo.constraint_names
    assert "c_hpwl" not in cfg.ppo.constraint_names
    assert cfg.ppo.normalize_loss_by_lambda is False

    train_paths = set(cfg.env.board_paths) | set(cfg.bc.board_paths)
    val_paths = set(cfg.bc.val_board_paths) | set(cfg.eval.board_paths)
    assert train_paths.isdisjoint(val_paths)

    # Zero project-family leakage in base_raw: tc_logger_* and voltage_datalogger_* must not cross splits.
    for family in ("tc_logger_", "voltage_datalogger_"):
        in_train = [p for p in train_paths if family in Path(p).name]
        in_val = [p for p in val_paths if family in Path(p).name]
        assert not (in_train and in_val), f"Family leakage for {family}: train={in_train}, val={in_val}"

    # Zero GitHub repository leakage in dataset/open_source/.
    manifest = {
        m["path"]: m["source_repo"]
        for m in json.loads((OPEN_SOURCE / "MANIFEST.json").read_text())
    }
    train_repos = {manifest[p] for p in train_paths if p in manifest}
    val_repos = {manifest[p] for p in val_paths if p in manifest}
    assert train_repos.isdisjoint(val_repos)


# ---------------------------------------------------------------------------
# Plot hygiene: visualize.py handles 58+ boards cleanly without legend overflow
# ---------------------------------------------------------------------------

def test_visualize_many_boards_clean_legend(tmp_path: Path):
    from scripts.visualize import plot_episode_quality_curves, plot_reward_curve

    records = []
    for i in range(1, 61):
        b = f"board_{i:02d}"
        records.append({
            "iter": i,
            "board": b,
            "ppo/reward_mean": -1.2 + 0.005 * i,
            "ppo/episode_hpwl_ratio_mean": 1.3 - 0.004 * i,
            "ppo/episode_overlap_mm2_mean": 0.5,
            "ppo/episode_infeasible_rate": 0.0,
        })
    p1 = plot_reward_curve(records, tmp_path)
    p2 = plot_episode_quality_curves(records, tmp_path)
    assert p1 is not None and p1.exists()
    assert p2 is not None and p2.exists()
