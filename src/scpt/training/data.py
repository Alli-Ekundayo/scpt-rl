"""Union-Find functional clustering and BC/RL placement ordering.

Two jobs:
1. `functional_clusters(design)` — union components that share a non-power,
   non-ground net. Power/ground nets are excluded because they connect
   everything and would collapse the clustering to one blob.
2. `area_descending_cluster_order(design, cluster_ids)` — deterministic
   placement order used by both BC pretraining and RL rollouts. Matching
   the two is what makes BC warm-start transfer.

Both functions operate on the parsed SCPT IR (a dict from `load_kicad_pcb`).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from scpt.semantics import DesignSemantics, annotate_design_semantics
from scpt.utils import polygon_area

DEFAULT_PAIR_DIM = 20


# ---------------------------------------------------------------------------
# Union-Find
# ---------------------------------------------------------------------------

class _UnionFind:
    """Weighted quick-union with path compression."""

    def __init__(self, n: int):
        self._parent = list(range(n))
        self._rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        # Path compression
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1


def functional_clusters(design: dict[str, Any]) -> list[int]:
    """Return cluster id (0..n-1) per component.

    Two components union iff they share a net that is neither Power nor Ground.
    Components that share no qualifying net stay in their own singleton cluster.
    Cluster ids are the find-root of each component, so identical ids mean
    same cluster.
    """
    components = design["components"]
    n = len(components)
    uf = _UnionFind(n)
    for net in design.get("nets", []):
        role = net.get("role", "signal")
        if role in ("power", "ground"):
            continue
        # Union all components referenced by this net's pads.
        comp_indices = {pad_ref[0] for pad_ref in net.get("pads", [])}
        comp_indices_list = list(comp_indices)
        for i in range(1, len(comp_indices_list)):
            uf.union(comp_indices_list[0], comp_indices_list[i])
    return [uf.find(i) for i in range(n)]


# ---------------------------------------------------------------------------
# BC/RL ordering
# ---------------------------------------------------------------------------

def _courtyard_area(component: dict[str, Any]) -> float:
    pts = component.get("footprint", {}).get("courtyard", {}).get("points", [])
    return polygon_area(pts)


def _cluster_total_area(cluster_ids: list[int], component_areas: list[float]) -> dict[int, float]:
    """Sum of courtyard area per cluster."""
    totals: dict[int, float] = {}
    for cid, area in zip(cluster_ids, component_areas):
        totals[cid] = totals.get(cid, 0.0) + area
    return totals


def area_descending_cluster_order(
    design: dict[str, Any],
    cluster_ids: list[int],
) -> list[int]:
    """Cluster-major, area-minor ordering.

    Determinism (same input → same order across runs):
    - Clusters sorted by total courtyard area descending; ties by cluster id ascending.
    - Within a cluster, components sorted by courtyard area descending; ties by
      ref_des ascending (lexicographic).
    """
    components = design["components"]
    comp_areas = [_courtyard_area(c) for c in components]
    cluster_totals = _cluster_total_area(cluster_ids, comp_areas)

    # Build per-cluster component lists.
    per_cluster: dict[int, list[int]] = {}
    for i, cid in enumerate(cluster_ids):
        per_cluster.setdefault(cid, []).append(i)

    # Sort clusters by total area desc, then cid asc.
    sorted_cids = sorted(
        per_cluster.keys(),
        key=lambda cid: (-cluster_totals[cid], cid),
    )

    order: list[int] = []
    for cid in sorted_cids:
        members = per_cluster[cid]
        # Within cluster: area desc, then ref_des asc.
        members.sort(key=lambda i: (-comp_areas[i], components[i]["ref_des"]))
        order.extend(members)
    return order


def find_symmetry_pairs(
    design: dict[str, Any],
    cluster_ids: list[int],
) -> list[tuple[str, str]]:
    """Return pairs of components that should be symmetric:
    - diff-pair partners (from nets with `diff_pair_id` set)
    - adjacent resistor/capacitor pairs within the same cluster (same ref_des
      prefix letter 'R' or 'C', e.g. R1+R2, C3+C4).  Note: v1 does NOT
      filter by component value — two R's in the same cluster are paired
      regardless of resistance value.  Matching on value is a v2 improvement.
    """
    seen_pairs: set[tuple[str, str]] = set()

    # Diff pair partners
    net_by_name: dict[str, dict] = {n["name"]: n for n in design.get("nets", [])}
    diff_partners: dict[str, str] = {}
    for net in design.get("nets", []):
        partner = net.get("diff_pair_id")
        if partner:
            diff_partners[net["name"]] = partner

    # Find components on diff-pair nets.
    comp_idx_to_ref: dict[int, str] = {
        i: c["ref_des"] for i, c in enumerate(design["components"])
    }
    for net_name, partner_name in diff_partners.items():
        if partner_name not in net_by_name:
            continue
        comp_indices_a = {comp_idx for comp_idx, _ in net_by_name[net_name].get("pads", [])}
        comp_indices_b = {comp_idx for comp_idx, _ in net_by_name[partner_name].get("pads", [])}
        # Pair up components on the P-side with components on the N-side.
        # Diff-pair relationships override cluster boundaries — even if R1
        # and R2 are in different functional clusters, if they carry CLK_P
        # and CLK_N respectively they should be mirrored.
        for ci in comp_indices_a:
            for cj in comp_indices_b:
                if ci in comp_idx_to_ref and cj in comp_idx_to_ref:
                    ra, rb = comp_idx_to_ref[ci], comp_idx_to_ref[cj]
                    pair = tuple(sorted((ra, rb)))
                    seen_pairs.add(pair)

    # Matched R/C pairs in same cluster
    by_cluster_prefix: dict[tuple[int, str], list[str]] = defaultdict(list)
    for i, comp in enumerate(design["components"]):
        ref = comp["ref_des"]
        # Extract prefix letter(s): R1 → R, C12 → C, U3 → U
        prefix = ""
        for ch in ref:
            if ch.isalpha():
                prefix += ch
            else:
                break
        if prefix in ("R", "C"):  # only resistors + capacitors for v1
            by_cluster_prefix[(cluster_ids[i], prefix)].append(ref)
    for (cid, _), refs in by_cluster_prefix.items():
        refs_sorted = sorted(refs)
        # Pair them up in order: (R1, R2), (R3, R4), etc.
        for i in range(0, len(refs_sorted) - 1, 2):
            pair = tuple(sorted((refs_sorted[i], refs_sorted[i + 1])))
            seen_pairs.add(pair)

    return [tuple(p) for p in sorted(seen_pairs)]


def build_pair_features(
    design: dict[str, Any],
    active_idx: int,
    placed_indices: list[int],
    semantics: DesignSemantics | None = None,
) -> torch.Tensor:
    """Build the 20-dim live pair feature tensor used by the policy.

    First 14 channels match legacy v1–v4 verbatim (so older ``pair_dim=14``
    checkpoints slice cleanly); channels 14..19 add PCB domain relationships:
      - [14] is_decap_for_ic (decap <-> parent IC on same power rail)
      - [15] is_bulk_for_parent (bulk cap <-> regulator / power connector)
      - [16] is_protection_link (ESD/TVS/fuse <-> connector or downstream IC)
      - [17] is_crystal_for_ic (crystal <-> parent IC)
      - [18] same_domain (both parts in the same functional domain)
      - [19] cross_noisy_sensitive (analog <-> power/RF separation cue)
    """
    if not placed_indices:
        return torch.zeros((0, DEFAULT_PAIR_DIM), dtype=torch.float32)

    sem = semantics if semantics is not None else annotate_design_semantics(design)
    components = design.get("components", [])
    nets = design.get("nets", [])
    cluster_ids = functional_clusters(design) if components else []

    comp_net_info = _component_net_info(design)
    diff_pair_map = {
        net.get("name"): net.get("diff_pair_id")
        for net in nets
        if net.get("name")
    }

    # Pre-index semantic parent-child relationships involving active_idx -> O(1) lookup.
    decap_partners: set[int] = set()
    for link in sem.decap_links:
        if link.cap_idx == active_idx:
            decap_partners.update(link.parent_ic_indices)
        elif active_idx in link.parent_ic_indices:
            decap_partners.add(link.cap_idx)

    bulk_partners: set[int] = set()
    for link in sem.bulk_cap_links:
        if link.cap_idx == active_idx:
            bulk_partners.update(link.parent_indices)
        elif active_idx in link.parent_indices:
            bulk_partners.add(link.cap_idx)

    prot_partners: set[int] = set()
    for link in sem.protection_links:
        if link.prot_idx == active_idx:
            prot_partners.add(link.connector_idx)
            prot_partners.update(link.downstream_ic_indices)
        elif link.connector_idx == active_idx or active_idx in link.downstream_ic_indices:
            prot_partners.add(link.prot_idx)

    xtal_partners: set[int] = set()
    for link in sem.crystal_links:
        if link.crystal_idx == active_idx:
            xtal_partners.add(link.parent_ic_idx)
        elif link.parent_ic_idx == active_idx:
            xtal_partners.add(link.crystal_idx)

    active_domain = (
        sem.components[active_idx].domain
        if 0 <= active_idx < len(sem.components)
        else "digital"
    )

    # Build {net_name: role} once — O(|nets|) — so per-component lookups are O(1)
    # instead of the previous O(|active_nets| * |all_nets|) linear scan.
    net_role_map: dict[str, str] = {
        net["name"]: net.get("role", "signal")
        for net in nets
        if net.get("name")
    }

    active_nets = comp_net_info.get(active_idx, {})
    active_net_names = set(active_nets)
    active_role_counts = _net_role_counts(active_nets, net_role_map)
    active_pos = _component_position(design, active_idx)
    board_scale = _board_scale(design)
    active_netclass = (
        _component_netclass(components[active_idx])
        if 0 <= active_idx < len(components)
        else None
    )

    out = torch.zeros((len(placed_indices), DEFAULT_PAIR_DIM), dtype=torch.float32)
    for row, placed_idx in enumerate(placed_indices):
        if placed_idx >= len(components):
            continue

        placed_nets = comp_net_info.get(placed_idx, {})
        placed_net_names = set(placed_nets)
        shared_names = active_net_names & placed_net_names
        placed_role_counts = _net_role_counts(placed_nets, net_role_map)
        placed_pos = _component_position(design, placed_idx)
        dx = placed_pos[0] - active_pos[0]
        dy = placed_pos[1] - active_pos[1]
        manhattan = abs(dx) + abs(dy)
        euclidean = (dx * dx + dy * dy) ** 0.5

        shared_signal = _role_overlap(shared_names, net_role_map, "signal")
        shared_power = _role_overlap(shared_names, net_role_map, "power")
        shared_ground = _role_overlap(shared_names, net_role_map, "ground")
        shared_diff_pair = _diff_pair_overlap(active_net_names, placed_net_names, diff_pair_map)
        same_cluster = 0.0
        if 0 <= active_idx < len(cluster_ids) and 0 <= placed_idx < len(cluster_ids):
            same_cluster = 1.0 if cluster_ids[active_idx] == cluster_ids[placed_idx] else 0.0
        same_netclass = 1.0 if active_netclass and active_netclass == _component_netclass(components[placed_idx]) else 0.0

        placed_domain = (
            sem.components[placed_idx].domain
            if 0 <= placed_idx < len(sem.components)
            else "digital"
        )
        same_domain = 1.0 if active_domain == placed_domain else 0.0
        cross_noisy_sensitive = (
            1.0
            if (
                (active_domain == "analog" and placed_domain in ("power", "rf"))
                or (placed_domain == "analog" and active_domain in ("power", "rf"))
            )
            else 0.0
        )

        out[row] = torch.tensor(
            [
                1.0 if shared_names else 0.0,
                shared_signal,
                shared_power,
                shared_ground,
                shared_diff_pair,
                same_cluster,
                min(len(shared_names) / max(len(active_net_names | placed_net_names), 1), 1.0),
                min(active_role_counts["signal"] / board_scale, 1.0),
                min(placed_role_counts["signal"] / board_scale, 1.0),
                manhattan / board_scale,
                euclidean / board_scale,
                dx / board_scale,
                dy / board_scale,
                same_netclass,
                1.0 if placed_idx in decap_partners else 0.0,
                1.0 if placed_idx in bulk_partners else 0.0,
                1.0 if placed_idx in prot_partners else 0.0,
                1.0 if placed_idx in xtal_partners else 0.0,
                same_domain,
                cross_noisy_sensitive,
            ],
            dtype=torch.float32,
        )
    return out


def _component_net_info(design: dict[str, Any]) -> dict[int, dict[str, dict[str, Any]]]:
    """Map component index → net name → net metadata."""
    comp_info: dict[int, dict[str, dict[str, Any]]] = {}
    for net in design.get("nets", []):
        net_name = net.get("name")
        if not net_name:
            continue
        for pad_ref in net.get("pads", []):
            if not isinstance(pad_ref, (list, tuple)) or len(pad_ref) < 1:
                continue
            comp_idx = int(pad_ref[0])
            comp_info.setdefault(comp_idx, {})[net_name] = net
    return comp_info


def _component_position(design: dict[str, Any], component_idx: int) -> tuple[float, float]:
    positions = design.get("placement", {}).get("positions", [])
    if 0 <= component_idx < len(positions):
        pos = positions[component_idx]
        if pos:
            xy = pos.get("position", [0.0, 0.0])
            return float(xy[0]), float(xy[1])
    # For unplaced active components, measure placed offsets relative to the
    # board center rather than raw KiCad origin (0, 0) so pair features are
    # translation-invariant across boards and D4 augmentations.
    bounds = design.get("board", {}).get("bounds", {}) or {}
    bx = float(bounds.get("x", 0.0))
    by = float(bounds.get("y", 0.0))
    bw = float(bounds.get("w", 0.0))
    bh = float(bounds.get("h", 0.0))
    return bx + bw * 0.5, by + bh * 0.5


def _board_scale(design: dict[str, Any]) -> float:
    bounds = design.get("board", {}).get("bounds", {})
    w = float(bounds.get("w", 1.0))
    h = float(bounds.get("h", 1.0))
    return max((w * w + h * h) ** 0.5, 1.0)


def _component_netclass(component: dict[str, Any]) -> str | None:
    netclass_hint = component.get("netclass_hint")
    return str(netclass_hint) if netclass_hint is not None else None


def _net_role_counts(
    nets_by_name: dict[str, dict[str, Any]],
    net_role_map: dict[str, str],
) -> dict[str, float]:
    """Count signal/power/ground nets for a component using a pre-built role map.

    Accepts a ``net_role_map`` dict (``{net_name: role}``) built once per
    call-site so each lookup is O(1) rather than a linear scan over all nets.
    """
    counts = {"signal": 0.0, "power": 0.0, "ground": 0.0}
    for net_name in nets_by_name:
        role = net_role_map.get(net_name, "signal")
        if role in counts:
            counts[role] += 1.0
    return counts


def _role_overlap(
    shared_names: set[str],
    net_role_map: dict[str, str],
    role: str,
) -> float:
    """Return 1.0 if any shared net has the given role, else 0.0."""
    for name in shared_names:
        if net_role_map.get(name) == role:
            return 1.0
    return 0.0


def _diff_pair_overlap(
    active_net_names: set[str],
    placed_net_names: set[str],
    diff_pair_map: dict[str, str | None],
) -> float:
    for name in active_net_names:
        partner = diff_pair_map.get(name)
        if partner and partner in placed_net_names:
            return 1.0
    for name in placed_net_names:
        partner = diff_pair_map.get(name)
        if partner and partner in active_net_names:
            return 1.0
    return 0.0
