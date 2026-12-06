"""Tests for seeding, held-out evaluation utilities, and best-checkpoint selection."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scpt.env.pcb_env import EnvConfig, PcbPlacementEnv
from scpt.model.gnn_encoder import HeteroPCBEncoder
from scpt.model.scpt_transformer import SCPTPolicy
from scpt.training.eval_utils import evaluate_policy_on_boards, evaluate_random_baseline
from scpt.utils import resolve_amp_dtype, seed_everything


def test_seed_everything_is_deterministic():
    seed_everything(123)
    a_np = np.random.rand(5)
    a_th = torch.randn(5)

    seed_everything(123)
    b_np = np.random.rand(5)
    b_th = torch.randn(5)

    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_th, b_th)


def test_resolve_amp_dtype_cpu_is_fp32():
    cpu = torch.device("cpu")
    assert resolve_amp_dtype(cpu, "auto") is None
    assert resolve_amp_dtype(cpu, "bf16") is None
    assert resolve_amp_dtype(cpu, "fp32") is None


def test_evaluate_policy_on_boards_and_random_baseline():
    board = Path(__file__).parent.parent / "dataset" / "base_raw" / "tc_logger_max232.kicad_pcb"
    if not board.exists():
        board = Path(__file__).parent / "fixtures" / "minimal.kicad_pcb"

    seed_everything(42)
    env_cfg = EnvConfig(grid_resolution_mm=1.0, min_spacing_mm=0.2, n_rotations=4)
    env = PcbPlacementEnv(board, env_cfg)

    encoder = HeteroPCBEncoder(hidden=32, n_mp_layers=1)
    policy = SCPTPolicy(d=32, pair_dim=4, n_heads=2, n_layers=1, n_rotations=4)

    summary = evaluate_policy_on_boards(
        policy=policy,
        encoder=encoder,
        envs_or_paths=[env],
        env_cfg=None,
        d=32,
        pair_dim=4,
        stochastic=False,
        n_episodes=1,
    )
    assert summary["n_boards"] == 1
    assert summary["infeasible_rate"] == 0.0
    assert summary["mean_pad_overlap_mm2"] < 1e-9
    assert summary["mean_overlap_mm2"] >= 0.0
    assert summary["selection_score"] < 5.0
    b0 = summary["per_board"][0]
    assert b0["final_hpwl_mm"] >= 0.0
    assert b0["final_pad_overlap_mm2"] < 1e-9

    rand = evaluate_random_baseline(env, n_episodes=2, seed=42)
    assert rand["n_episodes"] == 2
    assert rand["mean_pad_overlap_mm2"] < 1e-9
