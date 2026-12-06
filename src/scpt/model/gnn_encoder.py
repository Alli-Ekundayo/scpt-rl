"""Heterogeneous message-passing GNN encoder for PCB designs.

Encodes the tripartite PCB netlist graph:
  component <-> pad <-> net

Each node type is first projected from its raw features into a shared hidden
dimension ``d`` via a 2-layer MLP + LayerNorm. When graph edges are supplied
(via ``build_graph_edges`` / ``encode_design``), ``n_mp_layers`` rounds of
heterogeneous message passing propagate connectivity and pad geometry across
the full netlist:
  1. Pad <- owning Component + connected Net(s)
  2. Net <- member Pads (mean-aggregated so high-fanout power/GND nets stay bounded)
  3. Component <- owning Pads

Pure PyTorch (zero torch-geometric dependency), fast on both CPU and GPU, and
backward-compatible with callers that pass only ``node_features`` (no edges).
"""
from __future__ import annotations

import hashlib
import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Default raw feature dimensions produced by `build_node_features()`.
DEFAULT_NODE_DIMS: dict[str, int] = {
    "component": 8,  # placed, half_w, half_h, log1p(n_pads), x_norm, y_norm, cos_rot, sin_rot
    "pad": 4,        # local_x (rotated if placed), local_y, net_hash, electrical_proxy_conf
    "net": 6,        # role one-hot (4), log1p(n_pads), role_confidence
}


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Mean-aggregate ``src`` rows into ``dim_size`` buckets given by ``index``."""
    out = src.new_zeros((dim_size, src.shape[-1]))
    if index.numel() == 0 or dim_size == 0 or src.shape[0] == 0:
        return out
    out.index_add_(0, index, src)
    deg = src.new_zeros((dim_size, 1))
    deg.index_add_(0, index, src.new_ones((index.numel(), 1)))
    return out / deg.clamp(min=1.0)


class _HeteroMPLayer(nn.Module):
    """Single heterogeneous Component <-> Pad <-> Net message-passing layer."""

    def __init__(self, hidden: int):
        super().__init__()
        # Pad <- Component + Net
        self.pad_self = nn.Linear(hidden, hidden)
        self.c2p = nn.Linear(hidden, hidden, bias=False)
        self.n2p = nn.Linear(hidden, hidden, bias=False)
        self.pad_norm = nn.LayerNorm(hidden)

        # Net <- Pad
        self.net_self = nn.Linear(hidden, hidden)
        self.p2n = nn.Linear(hidden, hidden, bias=False)
        self.net_norm = nn.LayerNorm(hidden)

        # Component <- Pad
        self.comp_self = nn.Linear(hidden, hidden)
        self.p2c = nn.Linear(hidden, hidden, bias=False)
        self.comp_norm = nn.LayerNorm(hidden)

    def forward(
        self,
        h_comp: torch.Tensor,
        h_pad: torch.Tensor,
        h_net: torch.Tensor,
        pad_to_comp: torch.Tensor,
        pad_to_net: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_comp = h_comp.shape[0]
        n_pad = h_pad.shape[0]
        n_net = h_net.shape[0]

        has_p2c = n_pad > 0 and n_comp > 0 and pad_to_comp.numel() == n_pad
        has_p2n = pad_to_net.numel() > 0 and n_pad > 0 and n_net > 0
        if has_p2n:
            pad_idx = pad_to_net[:, 0]
            net_idx = pad_to_net[:, 1]
        else:
            pad_idx = None
            net_idx = None

        # 1. Pad <- self + Component + Net
        if n_pad > 0:
            pad_msg = self.pad_self(h_pad)
            if has_p2c:
                pad_msg = pad_msg + self.c2p(h_comp)[pad_to_comp]
            if has_p2n:
                m_n2p = _scatter_mean(self.n2p(h_net)[net_idx], pad_idx, n_pad)
                pad_msg = pad_msg + m_n2p
            h_pad = self.pad_norm(h_pad + F.gelu(pad_msg))

        # 2. Net <- self + Pad
        if n_net > 0:
            net_msg = self.net_self(h_net)
            if has_p2n:
                m_p2n = _scatter_mean(self.p2n(h_pad)[pad_idx], net_idx, n_net)
                net_msg = net_msg + m_p2n
            h_net = self.net_norm(h_net + F.gelu(net_msg))

        # 3. Component <- self + Pad
        if n_comp > 0:
            comp_msg = self.comp_self(h_comp)
            if has_p2c:
                m_p2c = _scatter_mean(self.p2c(h_pad), pad_to_comp, n_comp)
                comp_msg = comp_msg + m_p2c
            h_comp = self.comp_norm(h_comp + F.gelu(comp_msg))

        return h_comp, h_pad, h_net


class HeteroPCBEncoder(nn.Module):
    """Heterogeneous GNN encoder over Component, Pad, and Net nodes.

    Args:
        node_dims: dict mapping node type name -> input feature dimension.
            Defaults to :data:`DEFAULT_NODE_DIMS`.
        hidden: shared hidden dimension (output for all node types).
        n_mp_layers: number of Component <-> Pad <-> Net message-passing layers
            applied when ``edge_index`` is supplied to :meth:`forward` (default 2).
    """

    def __init__(
        self,
        node_dims: dict[str, int] | None = None,
        hidden: int = 256,
        n_mp_layers: int = 2,
    ):
        super().__init__()
        self.node_dims = dict(node_dims) if node_dims is not None else dict(DEFAULT_NODE_DIMS)
        self.hidden = hidden
        self.n_mp_layers = max(0, int(n_mp_layers))
        self.projections = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                # Bound node embedding norms to O(sqrt(d)) so z_star can never
                # grow unboundedly and swamp Fourier spatial features.
                nn.LayerNorm(hidden),
            )
            for name, in_dim in self.node_dims.items()
        })
        has_tripartite = all(k in self.node_dims for k in ("component", "pad", "net"))
        if has_tripartite and self.n_mp_layers > 0:
            self.mp_layers = nn.ModuleList([_HeteroMPLayer(hidden) for _ in range(self.n_mp_layers)])
        else:
            self.mp_layers = nn.ModuleList()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Backward compatibility 1: legacy checkpoints without final LayerNorm `.3.*`.
        for name in self.projections:
            w_key = f"{prefix}projections.{name}.3.weight"
            b_key = f"{prefix}projections.{name}.3.bias"
            if f"{prefix}projections.{name}.2.weight" in state_dict:
                if w_key not in state_dict:
                    state_dict[w_key] = torch.ones(self.hidden)
                if b_key not in state_dict:
                    state_dict[b_key] = torch.zeros(self.hidden)

        # Backward compatibility 2: legacy 6-dim component projection loaded into 8-dim encoder.
        comp_w_key = f"{prefix}projections.component.0.weight"
        if comp_w_key in state_dict and "component" in self.node_dims:
            w = state_dict[comp_w_key]
            expected_in = self.node_dims["component"]
            if w.ndim == 2 and w.shape[1] < expected_in:
                pad = w.new_zeros((w.shape[0], expected_in - w.shape[1]))
                state_dict[comp_w_key] = torch.cat([w, pad], dim=1)

        # Backward compatibility 3: legacy MLP-only checkpoints without `mp_layers.*`.
        if len(self.mp_layers) > 0:
            mp_prefix = f"{prefix}mp_layers."
            has_any_mp = any(k.startswith(mp_prefix) for k in state_dict)
            if not has_any_mp:
                own_sd = self.state_dict()
                for k, v in own_sd.items():
                    if k.startswith("mp_layers."):
                        state_dict[f"{prefix}{k}"] = v.clone()

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self,
        node_features: dict[str, torch.Tensor],
        edge_index: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode nodes and optionally run heterogeneous message passing.

        Args:
            node_features: dict mapping node type name -> (N_type, in_dim) tensor.
            edge_index: optional dict with keys ``"pad_to_comp"`` ((N_p,) int64)
                and ``"pad_to_net"`` ((E, 2) int64). When supplied and
                ``n_mp_layers > 0``, runs Component <-> Pad <-> Net message passing.

        Returns:
            dict mapping node type name -> (N_type, hidden) tensor.
        """
        out: dict[str, torch.Tensor] = {}
        for name, feats in node_features.items():
            if name not in self.projections:
                raise KeyError(
                    f"node type '{name}' not registered; expected one of "
                    f"{list(self.projections.keys())}"
                )
            out[name] = self.projections[name](feats)

        if (
            edge_index is not None
            and len(self.mp_layers) > 0
            and "component" in out
            and "pad" in out
            and "net" in out
        ):
            h_comp = out["component"]
            h_pad = out["pad"]
            h_net = out["net"]
            pad_to_comp = edge_index["pad_to_comp"].to(device=h_comp.device, dtype=torch.long)
            pad_to_net = edge_index["pad_to_net"].to(device=h_comp.device, dtype=torch.long)
            for layer in self.mp_layers:
                h_comp, h_pad, h_net = layer(h_comp, h_pad, h_net, pad_to_comp, pad_to_net)
            out["component"] = h_comp
            out["pad"] = h_pad
            out["net"] = h_net

        return out


# ---------------------------------------------------------------------------
# Graph & feature construction (pure functions, no model weights)
# ---------------------------------------------------------------------------

def build_graph_edges(design: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Build static heterogeneous incidence edges from a SCPT PcbDesign dict.

    Returns:
        dict with:
          - ``"pad_to_comp"``: ``(N_p,)`` int64 tensor mapping global pad index -> comp index.
          - ``"pad_to_net"``: ``(E, 2)`` int64 tensor of ``(pad_global_idx, net_idx)`` edges.
    """
    components = design.get("components", [])
    nets = design.get("nets", [])

    comp_pad_offsets: list[int] = []
    comp_pad_counts: list[int] = []
    pad_to_comp_list: list[int] = []
    offset = 0
    for c_idx, comp in enumerate(components):
        pads = comp.get("footprint", {}).get("pads", [])
        n_p = len(pads)
        comp_pad_offsets.append(offset)
        comp_pad_counts.append(n_p)
        pad_to_comp_list.extend([c_idx] * n_p)
        offset += n_p

    pad_to_comp = (
        torch.tensor(pad_to_comp_list, dtype=torch.long)
        if pad_to_comp_list
        else torch.zeros((0,), dtype=torch.long)
    )

    edge_pairs: list[tuple[int, int]] = []
    n_comps = len(components)
    ref_to_idx = {
        comp.get("ref_des"): idx
        for idx, comp in enumerate(components)
        if comp.get("ref_des") is not None
    }
    for n_idx, net in enumerate(nets):
        for pad_ref in net.get("pads", []):
            if not isinstance(pad_ref, (list, tuple)) or len(pad_ref) < 2:
                continue
            try:
                c_idx = int(pad_ref[0])
            except (ValueError, TypeError):
                c_idx = ref_to_idx.get(pad_ref[0], -1)
            try:
                local_p_idx = int(pad_ref[1])
            except (ValueError, TypeError):
                continue
            if 0 <= c_idx < n_comps and 0 <= local_p_idx < comp_pad_counts[c_idx]:
                global_p_idx = comp_pad_offsets[c_idx] + local_p_idx
                edge_pairs.append((global_p_idx, n_idx))

    pad_to_net = (
        torch.tensor(edge_pairs, dtype=torch.long)
        if edge_pairs
        else torch.zeros((0, 2), dtype=torch.long)
    )
    return {
        "pad_to_comp": pad_to_comp,
        "pad_to_net": pad_to_net,
    }


def _rotate_2d(x: float, y: float, rot_deg: float) -> tuple[float, float]:
    """Rotate (x, y) by `rot_deg` in KiCad's PCB convention (+x right, +y down, CCW)."""
    if rot_deg == 0.0:
        return x, y
    rad = math.radians(-rot_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return x * c - y * s, x * s + y * c


def build_node_features(
    design: dict[str, Any],
    hidden_for_placed: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Build per-node-type feature tensors from a SCPT PcbDesign dict.

    Features:
    - component (8-dim): placed_flag, local half_w, local half_h, log1p(n_pads),
      board-normalised x_norm, y_norm, cos(rot_deg), sin(rot_deg).
    - pad (4-dim): local_pos (rotated into board frame when owning component is
      placed), net_name hash, electrical_proxy_confidence.
    - net (6-dim): role one-hot (signal/power/ground/unknown), log1p(pad count),
      role_confidence.

    Returns:
        dict with keys "component", "pad", "net" mapping to (N_type, feat_dim) tensors.
    """
    components = design.get("components", [])
    nets = design.get("nets", [])
    placement = design.get("placement", {})
    positions = placement.get("positions", [None] * len(components))
    bounds = design.get("board", {}).get("bounds", {}) or {}
    bx, by = float(bounds.get("x", 0.0)), float(bounds.get("y", 0.0))
    bw, bh = float(bounds.get("w", 0.0)), float(bounds.get("h", 0.0))
    cx0, cy0 = bx + bw / 2.0, by + bh / 2.0
    pos_scale = max(bw, bh) / 2.0 if max(bw, bh) > 0 else 1.0

    # --- Component features ---
    comp_feats = []
    comp_rots: list[float | None] = []
    for i, comp in enumerate(components):
        pos_entry = positions[i] if i < len(positions) else None
        placed = pos_entry is not None
        courtyard_pts = comp.get("footprint", {}).get("courtyard", {}).get("points", [])
        pads = comp.get("footprint", {}).get("pads", [])
        if courtyard_pts:
            cxs = [pt[0] for pt in courtyard_pts]
            cys = [pt[1] for pt in courtyard_pts]
            half_w = (max(cxs) - min(cxs)) / 2.0
            half_h = (max(cys) - min(cys)) / 2.0
        elif pads:
            pxs = [p["local_pos"][0] for p in pads if "local_pos" in p]
            pys = [p["local_pos"][1] for p in pads if "local_pos" in p]
            if pxs and pys:
                half_w = (max(pxs) - min(pxs) + 0.5) / 2.0
                half_h = (max(pys) - min(pys) + 0.5) / 2.0
            else:
                half_w = half_h = 0.0
        else:
            half_w = half_h = 0.0
        n_pads = len(pads)
        if placed:
            x, y = pos_entry["position"]
            x = (float(x) - cx0) / pos_scale
            y = (float(y) - cy0) / pos_scale
            rot_deg = float(pos_entry.get("rotation_deg", 0.0))
            rad = math.radians(rot_deg)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            comp_rots.append(rot_deg)
        else:
            x, y = 0.0, 0.0
            cos_r, sin_r = 0.0, 0.0
            comp_rots.append(None)
        # 8-dim: placed_flag, half_w, half_h, log1p(n_pads), x_norm, y_norm, cos_rot, sin_rot
        comp_feats.append([
            1.0 if placed else 0.0,
            half_w,
            half_h,
            math.log1p(n_pads),
            x,
            y,
            cos_r,
            sin_r,
        ])
    comp_tensor = torch.tensor(comp_feats, dtype=torch.float32) if comp_feats else torch.zeros((0, 8))

    # --- Pad features ---
    # Flatten across all components. Each pad has: local_pos (2, rotated into board
    # frame if its owning component is already placed), net_name hash (1),
    # electrical_proxy_confidence (1) -> 4-dim.
    pad_feats = []
    for i, comp in enumerate(components):
        rot_deg = comp_rots[i]
        for pad in comp.get("footprint", {}).get("pads", []):
            lx, ly = pad.get("local_pos", (0.0, 0.0))
            lx, ly = float(lx), float(ly)
            if rot_deg is not None and rot_deg != 0.0:
                lx, ly = _rotate_2d(lx, ly, rot_deg)
            net_hash = _hash_float(pad.get("net_name", ""))
            conf = float(pad.get("electrical_proxy_confidence", 0.1))
            pad_feats.append([lx, ly, net_hash, conf])
    pad_tensor = torch.tensor(pad_feats, dtype=torch.float32) if pad_feats else torch.zeros((0, 4))

    # --- Net features ---
    # role one-hot (signal, power, ground, unknown), log1p(pad count), confidence -> 6-dim.
    role_to_idx = {"signal": 0, "power": 1, "ground": 2, "unknown": 3}
    net_feats = []
    for net in nets:
        role = net.get("role", "unknown")
        one_hot = [0.0, 0.0, 0.0, 0.0]
        idx = role_to_idx.get(role, 3)
        one_hot[idx] = 1.0
        n_pads = len(net.get("pads", []))
        conf = float(net.get("role_confidence", 0.1))
        net_feats.append(one_hot + [math.log1p(n_pads), conf])
    net_tensor = torch.tensor(net_feats, dtype=torch.float32) if net_feats else torch.zeros((0, 6))

    return {
        "component": comp_tensor,
        "pad": pad_tensor,
        "net": net_tensor,
    }


def encode_node_features(
    node_features: dict[str, torch.Tensor],
    encoder: HeteroPCBEncoder,
    active_idx: int,
    placed_indices: list[int],
    edge_index: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run `encoder` on pre-built node feature tensors (and optional edges) and slice embeddings.

    Returns:
        z_comp_all: (N, d) component embeddings for the whole design.
        z_star: (d,) embedding for the active component.
        Z_placed: (P, d) embeddings for already placed components.
    """
    device = next(encoder.parameters()).device
    nf_on_device = {
        name: feats.to(device=device)
        for name, feats in node_features.items()
    }
    ei_on_device = (
        {name: idx.to(device=device) for name, idx in edge_index.items()}
        if edge_index is not None
        else None
    )
    encoded = encoder(nf_on_device, edge_index=ei_on_device)
    z_comp_all = encoded["component"]

    if z_comp_all.shape[0] == 0:
        hidden = encoder.hidden
        empty = torch.zeros(hidden, dtype=z_comp_all.dtype, device=z_comp_all.device)
        return z_comp_all, empty, z_comp_all.new_zeros((0, hidden))

    if active_idx < 0 or active_idx >= z_comp_all.shape[0]:
        z_star = torch.zeros(z_comp_all.shape[-1], dtype=z_comp_all.dtype, device=z_comp_all.device)
    else:
        z_star = z_comp_all[active_idx]

    if placed_indices:
        valid = [idx for idx in placed_indices if 0 <= idx < z_comp_all.shape[0]]
        Z_placed = z_comp_all[valid] if valid else z_comp_all.new_zeros((0, z_comp_all.shape[-1]))
    else:
        Z_placed = z_comp_all.new_zeros((0, z_comp_all.shape[-1]))

    return z_comp_all, z_star, Z_placed


def encode_design(
    design: dict[str, Any],
    encoder: HeteroPCBEncoder,
    active_idx: int,
    placed_indices: list[int],
    edge_index: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a design into component embeddings for policy/value use.

    Automatically builds heterogeneous netlist edges when ``edge_index`` is not
    precomputed, so Component <-> Pad <-> Net message passing is always active.

    Returns:
        z_comp_all: (N, d) component embeddings for the whole design.
        z_star: (d,) embedding for the active component.
        Z_placed: (P, d) embeddings for already placed components.
    """
    edges = edge_index if edge_index is not None else build_graph_edges(design)
    return encode_node_features(
        build_node_features(design),
        encoder,
        active_idx,
        placed_indices,
        edge_index=edges,
    )


def placed_positions_xy(design: dict[str, Any], placed_indices: list[int]) -> torch.Tensor:
    """(P, 2) raw board coordinates (mm) of the given placed components.

    Same frame as the env's ``grid_xy`` so the policy can normalise both with
    one board frame. Components without a recorded position map to (0, 0).
    """
    positions = design.get("placement", {}).get("positions", [])
    out = torch.zeros((len(placed_indices), 2), dtype=torch.float32)
    for row, idx in enumerate(placed_indices):
        if 0 <= idx < len(positions) and positions[idx] is not None:
            px, py = positions[idx].get("position", (0.0, 0.0))
            out[row, 0] = float(px)
            out[row, 1] = float(py)
    return out


def _hash_float(s: str) -> float:
    """Deterministic string -> float in [0, 1] for feature hashing."""
    digest = hashlib.md5(s.encode(), usedforsecurity=False).digest()
    uint32 = int.from_bytes(digest[:4], "big")
    return (uint32 % 10_000) / 10_000.0
