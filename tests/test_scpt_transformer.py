"""Tests for SCPT transformer policy."""
from __future__ import annotations

import torch

from scpt.model.scpt_transformer import SCPTPolicy


def test_forward_shape():
    pol = SCPTPolicy(d=64, pair_dim=14, n_heads=4, n_layers=2)
    L = 16  # 4x4 grid
    P = 3
    z_star = torch.randn(64)
    Z_placed = torch.randn(P, 64)
    F_pair = torch.randn(P, 14)
    grid_xy = torch.randn(L, 2)
    mask = torch.ones(L)
    logits = pol(z_star, Z_placed, F_pair, grid_xy, mask)
    assert logits.shape == (L,)


def test_forward_masks_illegal_cells_to_neg_inf():
    pol = SCPTPolicy(d=64, pair_dim=14, n_heads=4, n_layers=2)
    L = 16
    P = 3
    z_star = torch.randn(64)
    Z_placed = torch.randn(P, 64)
    F_pair = torch.randn(P, 14)
    grid_xy = torch.randn(L, 2)
    mask = torch.ones(L)
    mask[0] = 0.0  # cell 0 illegal
    mask[5] = 0.0  # cell 5 illegal
    logits = pol(z_star, Z_placed, F_pair, grid_xy, mask)
    assert torch.isinf(logits[0]) and logits[0] < 0
    assert torch.isinf(logits[5]) and logits[5] < 0
    # Legal cells should have finite logits
    assert torch.isfinite(logits[1:5]).all()
    assert torch.isfinite(logits[6:]).all()


def test_forward_when_no_placed_components():
    """P=0 → empty context path. Should still produce valid logits."""
    pol = SCPTPolicy(d=64, pair_dim=14, n_heads=4, n_layers=2)
    L = 16
    z_star = torch.randn(64)
    grid_xy = torch.randn(L, 2)
    mask = torch.ones(L)
    Z_placed = torch.zeros(0, 64)
    F_pair = torch.zeros(0, 14)
    logits = pol(z_star, Z_placed, F_pair, grid_xy, mask)
    assert logits.shape == (L,)
    assert torch.isfinite(logits).all()


def test_forward_gradient_flow():
    """Check gradients flow back through the policy (sanity)."""
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=4, n_layers=1)
    L = 9
    P = 2
    z_star = torch.randn(32, requires_grad=True)
    Z_placed = torch.randn(P, 32)
    F_pair = torch.randn(P, 14)
    grid_xy = torch.randn(L, 2)
    mask = torch.ones(L)
    logits = pol(z_star, Z_placed, F_pair, grid_xy, mask)
    # Pick a legal cell and backprop its logit.
    loss = logits[0]
    loss.backward()
    # z_star should have gradients.
    assert z_star.grad is not None
    assert torch.isfinite(z_star.grad).all()


def test_forward_output_does_not_depend_on_masked_cell_inputs():
    """Changing the grid_xy of an illegal cell should NOT change any logits
    (since the cell's logit gets -inf anyway, and other cells' logits don't
    attend to it — cross-attention is over placed components, not grid cells).
    """
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1)
    torch.manual_seed(0)
    L = 4
    P = 1
    z_star = torch.randn(32)
    Z_placed = torch.randn(P, 32)
    F_pair = torch.randn(P, 14)
    grid_xy_a = torch.randn(L, 2)
    grid_xy_b = grid_xy_a.clone()
    grid_xy_b[0] = torch.tensor([999.0, 999.0])  # huge change to illegal cell
    mask = torch.ones(L)
    mask[0] = 0.0
    logits_a = pol(z_star, Z_placed, F_pair, grid_xy_a, mask)
    logits_b = pol(z_star, Z_placed, F_pair, grid_xy_b, mask)
    # Illegal cell [0] is -inf in both cases. Legal cells should be identical.
    assert torch.allclose(logits_a[1:], logits_b[1:], atol=1e-6)


def test_forward_all_cells_illegal_returns_all_neg_inf():
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1)
    L = 4
    z_star = torch.randn(32)
    Z_placed = torch.randn(1, 32)
    F_pair = torch.randn(1, 14)
    grid_xy = torch.randn(L, 2)
    mask = torch.zeros(L)  # all illegal
    logits = pol(z_star, Z_placed, F_pair, grid_xy, mask)
    assert (logits == float("-inf")).all()


def test_forward_empty_context_gradient_flow():
    """When P=0, gradients must flow through both empty_context_k and empty_context_v.

    F15 fix: the parameter was split into separate K and V vectors so the network
    can learn distinct lookup-key vs. read-value behaviours for the first step.
    """
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1)
    L = 4
    z_star = torch.randn(32, requires_grad=True)
    Z_placed = torch.zeros(0, 32)
    F_pair = torch.zeros(0, 14)
    grid_xy = torch.randn(L, 2)
    mask = torch.ones(L)

    logits = pol(z_star, Z_placed, F_pair, grid_xy, mask)
    loss = logits[0]
    loss.backward()

    # Both empty-context parameters must receive gradients when P=0.
    assert pol.empty_context_k.grad is not None
    assert torch.isfinite(pol.empty_context_k.grad).all()
    assert pol.empty_context_v.grad is not None
    assert torch.isfinite(pol.empty_context_v.grad).all()
    assert z_star.grad is not None
    assert torch.isfinite(z_star.grad).all()


def test_load_legacy_state_dict_with_empty_context():
    """Verify that legacy checkpoints containing single 'empty_context' can be loaded cleanly."""
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1)
    sd = pol.state_dict()
    # Simulate legacy state dict by removing empty_context_k/v and inserting empty_context
    del sd["empty_context_k"]
    del sd["empty_context_v"]
    legacy_tensor = torch.ones(32) * 0.42
    sd["empty_context"] = legacy_tensor

    # Should load without raising RuntimeError
    pol.load_state_dict(sd)
    assert torch.allclose(pol.empty_context_k, legacy_tensor)
    assert torch.allclose(pol.empty_context_v, legacy_tensor)


def test_forward_chunking_equivalence():
    """Verify that chunked forward pass produces identical logits and gradients to unchunked."""
    torch.manual_seed(42)
    pol_unchunked = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1, max_query_tokens=None)
    pol_chunked = SCPTPolicy(d=32, pair_dim=14, n_heads=2, n_layers=1, max_query_tokens=64)
    pol_chunked.load_state_dict(pol_unchunked.state_dict())

    B, L, P = 4, 100, 3
    z_star = torch.randn(B, 32)
    Z_placed = torch.randn(B, P, 32)
    F_pair = torch.randn(B, P, 14)
    grid_xy = torch.randn(B, L, 2)
    mask = torch.ones(B, L)
    mask[:, 10:20] = 0.0

    logits_u = pol_unchunked(z_star, Z_placed, F_pair, grid_xy, mask)
    logits_c = pol_chunked(z_star, Z_placed, F_pair, grid_xy, mask)

    # Valid positions must match to within floating-point tolerance.
    valid = mask > 0.5
    assert torch.allclose(logits_u[valid], logits_c[valid], atol=1e-5)
    # Masked positions must both be -inf
    assert torch.isneginf(logits_u[~valid]).all()
    assert torch.isneginf(logits_c[~valid]).all()

    # Verify gradients match
    loss_u = torch.where(valid, logits_u, torch.zeros_like(logits_u)).sum()
    loss_c = torch.where(valid, logits_c, torch.zeros_like(logits_c)).sum()
    loss_u.backward()
    loss_c.backward()

    for p_u, p_c in zip(pol_unchunked.parameters(), pol_chunked.parameters()):
        if p_u.grad is not None:
            assert torch.allclose(p_u.grad, p_c.grad, atol=1e-4)


def test_dist_alpha_raw_finite_at_init():
    """Regression: inverse softplus for small min_length_scale must not overflow float32."""
    pol = SCPTPolicy(d=64, pair_dim=14, n_heads=8, n_layers=2, min_length_scale=0.03)
    for name, p in pol.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter {name} at init"


def test_placed_xy_affects_logits_and_gradients_flow():
    """Distance-aware attention uses placed_xy and trains dist_alpha_raw + null_bias."""
    torch.manual_seed(7)
    pol = SCPTPolicy(d=32, pair_dim=14, n_heads=4, n_layers=1)
    L, P = 16, 2
    z_star = torch.randn(32)
    Z_placed = torch.randn(P, 32)
    F_pair = torch.randn(P, 14)
    grid_xy = torch.stack(
        torch.meshgrid(torch.linspace(0, 10, 4), torch.linspace(0, 10, 4), indexing="xy"),
        dim=-1,
    ).reshape(L, 2)
    mask = torch.ones(L)
    xy_a = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    xy_b = torch.tensor([[9.0, 9.0], [8.0, 8.0]])

    logits_a = pol(z_star, Z_placed, F_pair, grid_xy, mask, placed_xy=xy_a)
    logits_b = pol(z_star, Z_placed, F_pair, grid_xy, mask, placed_xy=xy_b)
    assert torch.isfinite(logits_a).all()
    assert not torch.allclose(logits_a, logits_b, atol=1e-4)

    loss = logits_a.sum()
    loss.backward()
    assert pol.dist_alpha_raw.grad is not None and torch.isfinite(pol.dist_alpha_raw.grad).all()
    assert pol.null_bias.grad is not None and torch.isfinite(pol.null_bias.grad).all()


def test_forward_chunking_equivalence_with_placed_xy_and_kv_mask():
    """Chunked vs unchunked must match with placed_xy and kv_mask (including all-padded row)."""
    torch.manual_seed(11)
    pol_u = SCPTPolicy(d=32, pair_dim=14, n_heads=4, n_layers=1, max_query_tokens=None)
    pol_c = SCPTPolicy(d=32, pair_dim=14, n_heads=4, n_layers=1, max_query_tokens=64)
    pol_c.load_state_dict(pol_u.state_dict())

    B, L, P = 3, 64, 3
    z_star = torch.randn(B, 32)
    Z_placed = torch.randn(B, P, 32)
    F_pair = torch.randn(B, P, 14)
    grid_xy = torch.randn(B, L, 2) * 50.0 + 100.0
    placed_xy = torch.randn(B, P, 2) * 50.0 + 100.0
    mask = torch.ones(B, L)
    mask[:, :5] = 0.0
    kv_mask = torch.tensor([
        [False, False, False],
        [False, True, True],
        [True, True, True],  # P_j == 0 sample in a padded batch (attends to null key)
    ])

    lu = pol_u(z_star, Z_placed, F_pair, grid_xy, mask, kv_mask=kv_mask, placed_xy=placed_xy)
    lc = pol_c(z_star, Z_placed, F_pair, grid_xy, mask, kv_mask=kv_mask, placed_xy=placed_xy)
    valid = mask > 0.5
    assert torch.isfinite(lu[valid]).all()
    assert torch.allclose(lu[valid], lc[valid], atol=1e-5)

    torch.where(valid, lu, torch.zeros_like(lu)).sum().backward()
    torch.where(valid, lc, torch.zeros_like(lc)).sum().backward()
    for p_u, p_c in zip(pol_u.parameters(), pol_c.parameters()):
        if p_u.grad is not None:
            assert torch.isfinite(p_u.grad).all()
            assert torch.allclose(p_u.grad, p_c.grad, atol=1e-4)


def test_forward_4_rotations_shape_masking_and_chunking():
    """SCPTPolicy(n_rotations=4) produces (4*L,) logits, masks per-rotation, and chunks identically."""
    torch.manual_seed(17)
    pol_u = SCPTPolicy(d=32, pair_dim=14, n_heads=4, n_layers=1, max_query_tokens=None, n_rotations=4)
    pol_c = SCPTPolicy(d=32, pair_dim=14, n_heads=4, n_layers=1, max_query_tokens=32, n_rotations=4)
    pol_c.load_state_dict(pol_u.state_dict())

    B, L, P = 2, 48, 3
    z_star = torch.randn(B, 32)
    Z_placed = torch.randn(B, P, 32)
    F_pair = torch.randn(B, P, 14)
    grid_xy = torch.randn(B, L, 2) * 20.0
    placed_xy = torch.randn(B, P, 2) * 20.0
    mask = torch.ones(B, 4 * L)
    # Mask cell 0 ONLY for rotation 0, keep rotations 1..3 legal.
    mask[:, 0] = 0.0
    mask[:, L + 5] = 0.0

    lu = pol_u(z_star, Z_placed, F_pair, grid_xy, mask, placed_xy=placed_xy)
    lc = pol_c(z_star, Z_placed, F_pair, grid_xy, mask, placed_xy=placed_xy)
    assert lu.shape == (B, 4 * L)
    assert torch.isneginf(lu[:, 0]).all()
    assert torch.isfinite(lu[:, L]).all()  # same cell 0 at rotation 1 is legal
    assert torch.isneginf(lu[:, L + 5]).all()

    valid = mask > 0.5
    assert torch.allclose(lu[valid], lc[valid], atol=1e-5)

    # Single-sample unbatched path too.
    l_single = pol_u(z_star[0], Z_placed[0], F_pair[0], grid_xy[0], mask[0], placed_xy=placed_xy[0])
    assert l_single.shape == (4 * L,)
    assert torch.allclose(l_single[valid[0]], lu[0][valid[0]], atol=1e-5)


def test_hpwl_potential_chunking_gradients_and_direction():
    """SCPTPolicy(use_hpwl_potential=True) lowers logits for high-ΔHPWL cells and chunks identically."""
    torch.manual_seed(23)
    pol_u = SCPTPolicy(
        d=32, pair_dim=14, n_heads=4, n_layers=1,
        max_query_tokens=None, n_rotations=4, use_hpwl_potential=True,
    )
    pol_c = SCPTPolicy(
        d=32, pair_dim=14, n_heads=4, n_layers=1,
        max_query_tokens=32, n_rotations=4, use_hpwl_potential=True,
    )
    pol_c.load_state_dict(pol_u.state_dict())

    B, L, P = 2, 40, 3
    z_star = torch.randn(B, 32)
    Z_placed = torch.randn(B, P, 32)
    F_pair = torch.randn(B, P, 14)
    grid_xy = torch.randn(B, L, 2) * 20.0
    placed_xy = torch.randn(B, P, 2) * 20.0
    mask = torch.ones(B, 4 * L)
    mask[:, 0] = 0.0
    hpwl_map = torch.rand(B, 4 * L) * 2.0
    hpwl_map[:, 0] = 0.0

    # Zero-HPWL vs high-HPWL shift must strictly reduce logits (beta > 0)
    lu_zero = pol_u(z_star, Z_placed, F_pair, grid_xy, mask, placed_xy=placed_xy, hpwl_map=torch.zeros_like(hpwl_map))
    lu = pol_u(z_star, Z_placed, F_pair, grid_xy, mask, placed_xy=placed_xy, hpwl_map=hpwl_map)
    lc = pol_c(z_star, Z_placed, F_pair, grid_xy, mask, placed_xy=placed_xy, hpwl_map=hpwl_map)

    valid = mask > 0.5
    assert torch.allclose(lu[valid], lc[valid], atol=1e-5)
    assert (lu[valid] < lu_zero[valid]).all()
    assert torch.isneginf(lu[:, 0]).all()

    # Gradients flow cleanly through both hpwl_beta_head and hpwl_query_proj and match across chunking
    torch.where(valid, lu, torch.zeros_like(lu)).sum().backward()
    torch.where(valid, lc, torch.zeros_like(lc)).sum().backward()
    assert pol_u.hpwl_beta_head.weight.grad is not None and torch.isfinite(pol_u.hpwl_beta_head.weight.grad).all()
    assert pol_u.hpwl_query_proj.weight.grad is not None and torch.isfinite(pol_u.hpwl_query_proj.weight.grad).all()
    for p_u, p_c in zip(pol_u.parameters(), pol_c.parameters()):
        if p_u.grad is not None:
            assert torch.allclose(p_u.grad, p_c.grad, atol=1e-4)

    # Single-sample unbatched path too.
    l_s = pol_u(
        z_star[0], Z_placed[0], F_pair[0], grid_xy[0], mask[0],
        placed_xy=placed_xy[0], hpwl_map=hpwl_map[0],
    )
    assert l_s.shape == (4 * L,)
    assert torch.allclose(l_s[valid[0]], lu[0][valid[0]], atol=1e-5)




