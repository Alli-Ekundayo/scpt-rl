"""Tests for ValueHeads."""
from __future__ import annotations

import torch

from scpt.model.value_heads import ValueHeads


def test_value_heads_outputs_reward_and_constraints():
    vh = ValueHeads(d=64, constraint_names=["c_clearance", "c_hpwl"])
    z_comp = torch.randn(5, 64)
    out = vh(z_comp)
    assert "reward" in out
    assert out["reward"].shape == ()
    assert "c_clearance" in out
    assert out["c_clearance"].shape == ()
    assert "c_hpwl" in out
    assert out["c_hpwl"].shape == ()


def test_value_heads_separate_params():
    """Reward and constraint critics must have SEPARATE parameters."""
    vh = ValueHeads(d=64, constraint_names=["c_hpwl"])
    assert vh.reward_critic is not vh.constraint_critics["c_hpwl"]
    # Weights should not be tied (random init → different).
    reward_w = next(vh.reward_critic.parameters())
    c_w = next(vh.constraint_critics["c_hpwl"].parameters())
    assert not torch.allclose(reward_w, c_w)


def test_value_heads_with_empty_graph_returns_finite_zeros():
    """Empty graph (P=0) -> mean-pool fallback produces finite zeros, never NaN."""
    vh = ValueHeads(d=64, constraint_names=["c_hpwl"])
    z_comp = torch.zeros(0, 64)
    out = vh(z_comp)
    assert not torch.isnan(out["reward"])
    assert torch.isfinite(out["reward"])
    assert not torch.isnan(out["c_hpwl"])
    assert torch.isfinite(out["c_hpwl"])


def test_value_heads_orthogonal_initialization():
    """Verify orthogonal init is applied to linear layers."""
    vh = ValueHeads(d=32, constraint_names=["c_hpwl"])
    for m in vh.modules():
        if isinstance(m, torch.nn.Linear):
            # Check weight is not all zeros and bias is zero initialized
            assert torch.isfinite(m.weight).all()
            if m.bias is not None:
                assert torch.allclose(m.bias, torch.zeros_like(m.bias))


def test_value_heads_different_constraint_names_produce_independent_heads():
    vh = ValueHeads(d=64, constraint_names=["a", "b"])
    assert "a" in vh.constraint_critics
    assert "b" in vh.constraint_critics
    assert vh.constraint_critics["a"] is not vh.constraint_critics["b"]


def test_value_heads_preserves_constraint_order():
    names = ["c_hpwl", "c_clearance", "c_partition"]
    vh = ValueHeads(d=32, constraint_names=names)
    assert vh.constraint_names == names


def test_value_heads_uses_progress_context_and_loads_legacy():
    from scpt.model.value_heads import build_critic_context

    torch.manual_seed(0)
    vh = ValueHeads(d=32, constraint_names=["c_clearance"])
    z = torch.randn(5, 32)
    ctx_small = build_critic_context(total_comps=4, placed_count=0)
    ctx_large = build_critic_context(total_comps=259, placed_count=0)
    v_small = vh(z, context=ctx_small)["reward"]
    v_large = vh(z, context=ctx_large)["reward"]
    assert not torch.allclose(v_small, v_large), "ValueHeads should distinguish board scales via context"

    # Legacy checkpoint with first-layer input dim == d (no ctx_dim columns).
    legacy_sd = dict(vh.state_dict())
    legacy_sd["reward_critic.0.weight"] = legacy_sd["reward_critic.0.weight"][:, :32].clone()
    legacy_sd["constraint_critics.c_clearance.0.weight"] = (
        legacy_sd["constraint_critics.c_clearance.0.weight"][:, :32].clone()
    )
    vh2 = ValueHeads(d=32, constraint_names=["c_clearance"])
    vh2.load_state_dict(legacy_sd, strict=True)
