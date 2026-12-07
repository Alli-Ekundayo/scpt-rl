"""Tests for GNN encoder + feature construction."""
from __future__ import annotations

import torch

from scpt.model.gnn_encoder import HeteroPCBEncoder, build_node_features


def _make_design():
    """Minimal design dict for feature construction tests."""
    return {
        "components": [
            {
                "ref_des": "R1",
                "footprint": {
                    "pads": [
                        {"local_pos": [-0.5, 0.0], "net_name": "N1",
                         "electrical_proxy_confidence": 1.0},
                        {"local_pos": [0.5, 0.0], "net_name": "N1",
                         "electrical_proxy_confidence": 1.0},
                    ],
                    "courtyard": {"points": [[-0.8, -0.4], [0.8, -0.4], [0.8, 0.4], [-0.8, 0.4]]},
                    "silkscreen": [],
                },
                "value": "10k",
                "netclass_hint": None,
            },
            {
                "ref_des": "C1",
                "footprint": {
                    "pads": [
                        {"local_pos": [-0.3, 0.0], "net_name": "N1",
                         "electrical_proxy_confidence": 1.0},
                        {"local_pos": [0.3, 0.0], "net_name": "GND",
                         "electrical_proxy_confidence": 1.0},
                    ],
                    "courtyard": {"points": [[-1.0, -0.5], [1.0, -0.5], [1.0, 0.5], [-1.0, 0.5]]},
                    "silkscreen": [],
                },
                "value": "100nF",
                "netclass_hint": None,
            },
        ],
        "nets": [
            {"name": "N1", "pads": [[0, 0], [0, 1], [1, 0]], "netclass": "Default",
             "role": "signal", "role_confidence": 0.5, "diff_pair_id": None},
            {"name": "GND", "pads": [[1, 1]], "netclass": "Power",
             "role": "ground", "role_confidence": 1.0, "diff_pair_id": None},
        ],
        "board": {"bounds": {"x": 0, "y": 0, "w": 10, "h": 10}, "outline": {}, "keepouts": []},
        "placement": {
            "positions": [
                {"component_idx": 0, "position": [5.0, 5.0], "rotation_deg": 0.0, "bottom_layer": False},
                None,
            ],
            "placement_order": [1, 0],
        },
    }


# ---------------------------------------------------------------------------
# build_node_features
# ---------------------------------------------------------------------------

def test_build_features_shape():
    from scpt.model.gnn_encoder import DEFAULT_NODE_DIMS
    d = _make_design()
    feats = build_node_features(d)
    assert "component" in feats
    assert "pad" in feats
    assert "net" in feats
    assert feats["component"].shape == (2, DEFAULT_NODE_DIMS["component"])
    assert feats["pad"].shape == (4, DEFAULT_NODE_DIMS["pad"])
    assert feats["net"].shape == (2, DEFAULT_NODE_DIMS["net"])


def test_component_features_include_placed_flag():
    d = _make_design()
    feats = build_node_features(d)
    # Component 0 is placed at 0 deg (cos=1, sin=0), component 1 is unplaced (cos=0, sin=0)
    assert feats["component"][0, 0] == 1.0
    assert abs(feats["component"][0, 6].item() - 1.0) < 1e-6
    assert abs(feats["component"][0, 7].item() - 0.0) < 1e-6
    assert feats["component"][1, 0] == 0.0
    assert feats["component"][1, 6].item() == 0.0
    assert feats["component"][1, 7].item() == 0.0


def test_component_and_pad_features_reflect_rotation():
    d = _make_design()
    d["placement"]["positions"][0]["rotation_deg"] = 90.0
    feats = build_node_features(d)
    # cos(90)=0, sin(90)=1
    assert abs(feats["component"][0, 6].item() - 0.0) < 1e-5
    assert abs(feats["component"][0, 7].item() - 1.0) < 1e-5
    # Pad 0 of R1 had local_pos (-0.5, 0.0); rotated +90 deg in KiCad y-down CCW -> (0.0, +0.5)
    assert abs(feats["pad"][0, 0].item() - 0.0) < 1e-5
    assert abs(feats["pad"][0, 1].item() - 0.5) < 1e-5


def test_pad_features_include_local_pos():
    d = _make_design()
    feats = build_node_features(d)
    # First pad of R1: local_pos = (-0.5, 0.0)
    assert abs(feats["pad"][0, 0].item() - (-0.5)) < 1e-6
    assert abs(feats["pad"][0, 1].item() - 0.0) < 1e-6


def test_net_features_role_onehot():
    d = _make_design()
    feats = build_node_features(d)
    # N1 is signal → one-hot index 0
    # GND is ground → one-hot index 2
    n1_feats = feats["net"][0]
    gnd_feats = feats["net"][1]
    assert n1_feats[0] == 1.0 and n1_feats[1] == 0.0  # signal
    assert gnd_feats[2] == 1.0 and gnd_feats[0] == 0.0  # ground


def test_empty_design():
    from scpt.model.gnn_encoder import DEFAULT_NODE_DIMS
    d = {"components": [], "nets": [], "placement": {"positions": []}}
    feats = build_node_features(d)
    assert feats["component"].shape == (0, DEFAULT_NODE_DIMS["component"])
    assert feats["pad"].shape == (0, DEFAULT_NODE_DIMS["pad"])
    assert feats["net"].shape == (0, DEFAULT_NODE_DIMS["net"])


# ---------------------------------------------------------------------------
# HeteroPCBEncoder
# ---------------------------------------------------------------------------

def test_encoder_output_shapes():
    enc = HeteroPCBEncoder(hidden=32)
    feats = build_node_features(_make_design())
    out = enc(feats)
    assert out["component"].shape == (2, 32)
    assert out["pad"].shape == (4, 32)
    assert out["net"].shape == (2, 32)


def test_encoder_gradients_flow():
    enc = HeteroPCBEncoder(node_dims={"component": 5, "pad": 4}, hidden=16)
    feats = {
        "component": torch.randn(2, 5, requires_grad=True),
        "pad": torch.randn(3, 4, requires_grad=True),
    }
    out = enc(feats)
    loss = out["component"].sum() + out["pad"].sum()
    loss.backward()
    assert feats["component"].grad is not None
    assert feats["pad"].grad is not None


def test_encoder_unknown_node_type_raises():
    enc = HeteroPCBEncoder(node_dims={"component": 5}, hidden=16)
    feats = {"unknown": torch.randn(2, 3)}
    try:
        enc(feats)
        assert False, "should have raised"
    except KeyError:
        pass


# ---------------------------------------------------------------------------
# _hash_float determinism (N7)
# ---------------------------------------------------------------------------

def test_hash_float_is_deterministic():
    """N7 regression: _hash_float must return the same value across calls.

    Python's built-in hash() is PYTHONHASHSEED-dependent, meaning it can differ
    between processes.  The md5-based implementation must be stable so that
    net-name features are identical between training and evaluation runs.
    """
    from scpt.model.gnn_encoder import _hash_float

    net_names = ["VDD", "GND", "CLK_P", "CLK_N", "DATA_SDA", "", "N00001"]
    for name in net_names:
        v1 = _hash_float(name)
        v2 = _hash_float(name)
        assert v1 == v2, f"_hash_float not idempotent for '{name}': {v1} != {v2}"
        assert 0.0 <= v1 <= 1.0, f"_hash_float out of [0,1] for '{name}': {v1}"

    # Different strings should produce different hashes (collision-free for short list).
    values = [_hash_float(n) for n in net_names if n]
    # Allow at most 1 collision in this small set.
    assert len(set(values)) >= len(values) - 1, "Too many hash collisions in test set"


def test_encoder_output_norm_is_bounded_and_legacy_loads():
    """Output LayerNorm keeps ||z|| bounded O(sqrt(d)) and loads legacy checkpoints."""
    torch.manual_seed(0)
    enc = HeteroPCBEncoder(hidden=32)
    # Artificially scale linear weights by 100x — LayerNorm must still keep RMS ~1.
    with torch.no_grad():
        enc.projections["component"][2].weight.mul_(100.0)
    out = enc(build_node_features(_make_design()))["component"]
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)

    # Simulate legacy checkpoint without `.3.` LayerNorm keys, with 6/4/6-dim
    # projections, and without `mp_layers.*` keys.
    legacy_sd = {
        k: v for k, v in enc.state_dict().items()
        if ".3." not in k and not k.startswith("mp_layers.")
    }
    legacy_sd["projections.component.0.weight"] = legacy_sd["projections.component.0.weight"][:, :6].clone()
    legacy_sd["projections.pad.0.weight"] = legacy_sd["projections.pad.0.weight"][:, :4].clone()
    legacy_sd["projections.net.0.weight"] = legacy_sd["projections.net.0.weight"][:, :6].clone()
    enc2 = HeteroPCBEncoder(hidden=32)
    enc2.load_state_dict(legacy_sd, strict=True)


def test_encoder_message_passing_propagates_across_pad_and_net_graph():
    """With edge_index, net/neighbor features must influence component embeddings
    and gradients must flow into component, pad, net projections, and mp_layers."""
    from scpt.model.gnn_encoder import build_graph_edges, encode_design

    torch.manual_seed(42)
    enc = HeteroPCBEncoder(hidden=32, n_mp_layers=2)
    d1 = _make_design()
    d2 = _make_design()
    # Change R1's placed position (comp 0); C1 (comp 1) shares net N1 with R1.
    d2["placement"]["positions"][0]["position"] = [9.0, 9.0]

    edges = build_graph_edges(d1)
    assert edges["pad_to_comp"].tolist() == [0, 0, 1, 1]
    assert edges["pad_to_net"].shape == (4, 2)

    z1, _, _ = encode_design(d1, enc, active_idx=1, placed_indices=[0])
    z2, _, _ = encode_design(d2, enc, active_idx=1, placed_indices=[0])
    # Through 2 layers of Component <-> Pad <-> Net message passing, moving R1
    # must change C1's embedding even though C1's own raw features are identical!
    assert not torch.allclose(z1[1], z2[1], atol=1e-5), (
        "Component 1 embedding did not change when connected neighbor moved"
    )

    # Gradients from z_comp must flow into pad, net, and mp_layers parameters.
    # Use a non-uniform random projection rather than z1.sum(): the sum of a
    # LayerNorm output is analytically constant (zero gradient through norm).
    enc.zero_grad()
    proj = torch.randn_like(z1)
    (z1 * proj).sum().backward()
    for node_type in ("component", "pad", "net"):
        grad_norm = sum(
            p.grad.abs().sum().item()
            for p in enc.projections[node_type].parameters()
            if p.grad is not None
        )
        assert grad_norm > 1e-5, f"No meaningful gradient reached projections[{node_type}] (norm={grad_norm})"
    mp_grad_norm = sum(
        p.grad.abs().sum().item()
        for p in enc.mp_layers.parameters()
        if p.grad is not None
    )
    assert mp_grad_norm > 1e-5, f"No meaningful gradient reached mp_layers (norm={mp_grad_norm})"
