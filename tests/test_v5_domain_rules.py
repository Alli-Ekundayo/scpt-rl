"""Tests for SCPT-RL v5 domain-aware PCB placement rules, semantics, and scorecard."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scpt.agent.lagrangian import MomentumDualUpdater
from scpt.agent.ppo_eal import PPOEALTrainer
from scpt.env.pcb_env import (
    EnvConfig,
    PcbPlacementEnv,
    compute_action_mask,
    encode_action,
    nearest_rotation_index,
    resolve_placement_schedule,
)
from scpt.model.gnn_encoder import (
    DEFAULT_NODE_DIMS,
    HeteroPCBEncoder,
    build_graph_edges,
    build_node_features,
)
from scpt.model.scpt_transformer import SCPTPolicy
from scpt.model.value_heads import ValueHeads
from scpt.rules import RuleConfig, evaluate_board_rules, placement_keepout_boxes, step_domain_costs
from scpt.semantics import (
    annotate_design_semantics,
    parent_first_placement_order,
    parse_capacitance_uf,
)
from scpt.training.bc_pretrain import BCDataset, augment_design_d4
from scpt.training.data import DEFAULT_PAIR_DIM, build_pair_features

BASE_DIR = Path(__file__).parent.parent / "dataset" / "base_raw"
OS_DIR = Path(__file__).parent.parent / "dataset" / "open_source"


def _rect_pts(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_synthetic_pcb() -> dict:
    """Rich synthetic board exercising every v5 semantic role, link, and hard rule."""
    comps = [
        # 0: USB-C connector (edge-mounted, enclosure-locked)
        {
            "ref_des": "J1",
            "value": "USB_C_Receptacle",
            "footprint_name": "Connector_USB:USB_C_Receptacle",
            "footprint": {
                "courtyard": {"points": _rect_pts(-4.0, -3.0, 4.0, 3.0)},
                "pads": [
                    {"local_pos": [-2.0, 0.0], "size": [0.8, 1.2], "net_name": "VBUS", "electrical_proxy": "passive"},
                    {"local_pos": [0.0, 0.0], "size": [0.8, 1.2], "net_name": "USB_DP", "electrical_proxy": "passive"},
                    {"local_pos": [2.0, 0.0], "size": [0.8, 1.2], "net_name": "GND", "electrical_proxy": "passive"},
                ],
            },
        },
        # 1: ESD protection diode on USB_DP
        {
            "ref_des": "D1",
            "value": "USBLC6-2SC6",
            "footprint_name": "Package_TO_SOT_SMD:SOT-23-6",
            "footprint": {
                "courtyard": {"points": _rect_pts(-1.5, -1.5, 1.5, 1.5)},
                "pads": [
                    {"local_pos": [-1.0, 0.0], "size": [0.5, 0.5], "net_name": "USB_DP", "electrical_proxy": "passive"},
                    {"local_pos": [1.0, 0.0], "size": [0.5, 0.5], "net_name": "GND", "electrical_proxy": "passive"},
                ],
            },
        },
        # 2: Polyfuse on VBUS
        {
            "ref_des": "F1",
            "value": "Polyfuse_500mA",
            "footprint_name": "Fuse:Fuse_1206",
            "footprint": {
                "courtyard": {"points": _rect_pts(-1.8, -1.0, 1.8, 1.0)},
                "pads": [
                    {"local_pos": [-1.2, 0.0], "size": [0.6, 0.8], "net_name": "VBUS", "electrical_proxy": "passive"},
                    {"local_pos": [1.2, 0.0], "size": [0.6, 0.8], "net_name": "VBUS_PROT", "electrical_proxy": "passive"},
                ],
            },
        },
        # 3: MCU IC
        {
            "ref_des": "U1",
            "value": "STM32F405",
            "footprint_name": "Package_QFP:LQFP-64",
            "footprint": {
                "courtyard": {"points": _rect_pts(-5.0, -5.0, 5.0, 5.0)},
                "pads": [
                    {"local_pos": [-4.5, -2.0], "size": [0.5, 0.5], "net_name": "+3V3", "electrical_proxy": "power_in", "pin_name": "VDD"},
                    {"local_pos": [-4.5, 2.0], "size": [0.5, 0.5], "net_name": "GND", "electrical_proxy": "power_in", "pin_name": "VSS"},
                    {"local_pos": [4.5, -2.0], "size": [0.5, 0.5], "net_name": "USB_DP", "electrical_proxy": "bidirectional", "pin_name": "PA12"},
                    {"local_pos": [4.5, 2.0], "size": [0.5, 0.5], "net_name": "XTAL_IN", "electrical_proxy": "input", "pin_name": "OSC_IN"},
                    {"local_pos": [0.0, -4.5], "size": [0.5, 0.5], "net_name": "SIG1", "electrical_proxy": "bidirectional"},
                    {"local_pos": [0.0, 4.5], "size": [0.5, 0.5], "net_name": "SIG2", "electrical_proxy": "bidirectional"},
                ],
            },
        },
        # 4: Decoupling cap (100nF on +3V3/GND)
        {
            "ref_des": "C1",
            "value": "100nF",
            "footprint_name": "Capacitor_SMD:C_0603",
            "footprint": {
                "courtyard": {"points": _rect_pts(-1.0, -0.6, 1.0, 0.6)},
                "pads": [
                    {"local_pos": [-0.7, 0.0], "size": [0.5, 0.6], "net_name": "+3V3", "electrical_proxy": "passive"},
                    {"local_pos": [0.7, 0.0], "size": [0.5, 0.6], "net_name": "GND", "electrical_proxy": "passive"},
                ],
            },
        },
        # 5: Crystal on XTAL_IN
        {
            "ref_des": "Y1",
            "value": "16MHz",
            "footprint_name": "Crystal:Crystal_SMD_3225",
            "footprint": {
                "courtyard": {"points": _rect_pts(-1.8, -1.4, 1.8, 1.4)},
                "pads": [
                    {"local_pos": [-1.2, 0.0], "size": [0.6, 0.6], "net_name": "XTAL_IN", "electrical_proxy": "passive"},
                    {"local_pos": [1.2, 0.0], "size": [0.6, 0.6], "net_name": "GND", "electrical_proxy": "passive"},
                ],
            },
        },
        # 6: LDO regulator
        {
            "ref_des": "U2",
            "value": "AMS1117-3.3",
            "footprint_name": "Package_TO_SOT_SMD:SOT-223",
            "footprint": {
                "courtyard": {"points": _rect_pts(-3.5, -3.5, 3.5, 3.5)},
                "pads": [
                    {"local_pos": [-2.5, 0.0], "size": [0.8, 1.0], "net_name": "VBUS_PROT", "electrical_proxy": "power_in"},
                    {"local_pos": [2.5, 0.0], "size": [0.8, 1.0], "net_name": "+3V3", "electrical_proxy": "power_out"},
                    {"local_pos": [0.0, 2.5], "size": [0.8, 1.0], "net_name": "PGND", "electrical_proxy": "power_in"},
                ],
            },
        },
        # 7: Bulk cap (47uF electrolytic on +3V3/PGND)
        {
            "ref_des": "C2",
            "value": "47uF",
            "footprint_name": "Capacitor_SMD:CP_Elec_6.3x5.4",
            "footprint": {
                "courtyard": {"points": _rect_pts(-3.3, -3.3, 3.3, 3.3)},
                "pads": [
                    {"local_pos": [-2.0, 0.0], "size": [1.0, 1.0], "net_name": "+3V3", "electrical_proxy": "passive"},
                    {"local_pos": [2.0, 0.0], "size": [1.0, 1.0], "net_name": "PGND", "electrical_proxy": "passive"},
                ],
            },
        },
        # 8: Analog ADC on AGND
        {
            "ref_des": "U3",
            "value": "ADS1220",
            "footprint_name": "Package_SO:TSSOP-16",
            "footprint": {
                "courtyard": {"points": _rect_pts(-2.5, -2.5, 2.5, 2.5)},
                "pads": [
                    {"local_pos": [-2.0, 0.0], "size": [0.5, 0.5], "net_name": "AGND", "electrical_proxy": "power_in"},
                    {"local_pos": [2.0, 0.0], "size": [0.5, 0.5], "net_name": "AIN0", "electrical_proxy": "input"},
                ],
            },
        },
        # 9: ESP32 RF module with pad-free antenna overhang on the top (-y) side (y in [-12, -4])
        {
            "ref_des": "U4",
            "value": "ESP32-WROOM-32",
            "footprint_name": "RF_Module:ESP32-WROOM-32",
            "footprint": {
                "courtyard": {"points": _rect_pts(-9.0, -12.0, 9.0, 12.0)},
                "pads": [
                    {"local_pos": [-8.0, -2.0], "size": [0.8, 0.8], "net_name": "+3V3", "electrical_proxy": "power_in"},
                    {"local_pos": [8.0, -2.0], "size": [0.8, 0.8], "net_name": "GND", "electrical_proxy": "power_in"},
                    {"local_pos": [-8.0, 10.0], "size": [0.8, 0.8], "net_name": "SIG1", "electrical_proxy": "bidirectional"},
                    {"local_pos": [8.0, 10.0], "size": [0.8, 0.8], "net_name": "SIG2", "electrical_proxy": "bidirectional"},
                ],
            },
        },
        # 10: Mounting hole (mechanical, locked)
        {
            "ref_des": "H1",
            "value": "MountingHole_3.2mm",
            "footprint_name": "MountingHole:MountingHole_3.2mm_M3",
            "footprint": {
                "courtyard": {"points": _rect_pts(-2.0, -2.0, 2.0, 2.0)},
                "pads": [{"local_pos": [0.0, 0.0], "size": [3.2, 3.2], "net_name": "GND", "electrical_proxy": "passive"}],
            },
        },
        # 11: Edge button (unlocked is_edge_part)
        {
            "ref_des": "SW1",
            "value": "SW_Push",
            "footprint_name": "Button_Switch_SMD:SW_SPST",
            "footprint": {
                "courtyard": {"points": _rect_pts(-1.5, -1.5, 1.5, 1.5)},
                "pads": [
                    {"local_pos": [-1.0, 0.0], "size": [0.6, 0.6], "net_name": "SIG1", "electrical_proxy": "passive"},
                    {"local_pos": [1.0, 0.0], "size": [0.6, 0.6], "net_name": "GND", "electrical_proxy": "passive"},
                ],
            },
        },
        # 12: High-voltage relay/terminal part on /MAINS_230V
        {
            "ref_des": "R99",
            "value": "HV_Snubber",
            "footprint_name": "Resistor_SMD:R_1206",
            "footprint": {
                "courtyard": {"points": _rect_pts(-1.8, -1.0, 1.8, 1.0)},
                "pads": [
                    {"local_pos": [-1.2, 0.0], "size": [0.6, 0.8], "net_name": "MAINS_230V", "electrical_proxy": "passive"},
                    {"local_pos": [1.2, 0.0], "size": [0.6, 0.8], "net_name": "PGND", "electrical_proxy": "passive"},
                ],
            },
        },
    ]

    nets = [
        {"name": "VBUS", "role": "power", "role_confidence": 0.95, "pads": [[0, 0], [2, 0]]},
        {"name": "VBUS_PROT", "role": "power", "role_confidence": 0.9, "pads": [[2, 1], [6, 0]]},
        {"name": "USB_DP", "role": "signal", "role_confidence": 0.8, "pads": [[0, 1], [1, 0], [3, 2]]},
        {"name": "+3V3", "role": "power", "role_confidence": 0.98, "pads": [[3, 0], [4, 0], [6, 1], [7, 0], [9, 0]]},
        {"name": "GND", "role": "ground", "role_confidence": 0.98, "pads": [[0, 2], [1, 1], [3, 1], [4, 1], [5, 1], [9, 1], [10, 0], [11, 1]]},
        {"name": "PGND", "role": "ground", "role_confidence": 0.95, "pads": [[6, 2], [7, 1], [12, 1]]},
        {"name": "AGND", "role": "ground", "role_confidence": 0.95, "pads": [[8, 0]]},
        {"name": "AIN0", "role": "signal", "role_confidence": 0.8, "pads": [[8, 1]]},
        {"name": "XTAL_IN", "role": "signal", "role_confidence": 0.8, "pads": [[3, 3], [5, 0]]},
        {"name": "SIG1", "role": "signal", "role_confidence": 0.8, "pads": [[3, 4], [9, 2], [11, 0]]},
        {"name": "SIG2", "role": "signal", "role_confidence": 0.8, "pads": [[3, 5], [9, 3]]},
        {"name": "MAINS_230V", "role": "power", "role_confidence": 0.95, "netclass": "HV_Mains", "pads": [[12, 0]]},
    ]

    # Clean expert layout on a 100 x 80 mm board
    positions = [
        {"component_idx": 0, "position": [4.0, 40.0], "rotation_deg": 0.0, "bottom_layer": False},   # J1 on left edge
        {"component_idx": 1, "position": [11.0, 40.0], "rotation_deg": 0.0, "bottom_layer": False},  # D1 next to J1
        {"component_idx": 2, "position": [11.0, 34.0], "rotation_deg": 0.0, "bottom_layer": False},  # F1 next to J1
        {"component_idx": 3, "position": [35.0, 40.0], "rotation_deg": 0.0, "bottom_layer": False},  # U1 MCU
        {"component_idx": 4, "position": [28.0, 38.0], "rotation_deg": 0.0, "bottom_layer": False},  # C1 beside U1 VDD
        {"component_idx": 5, "position": [42.0, 42.0], "rotation_deg": 0.0, "bottom_layer": False},  # Y1 beside U1 OSC
        {"component_idx": 6, "position": [22.0, 65.0], "rotation_deg": 0.0, "bottom_layer": False},  # U2 LDO (power zone)
        {"component_idx": 7, "position": [30.0, 65.0], "rotation_deg": 0.0, "bottom_layer": False},  # C2 bulk cap beside U2
        {"component_idx": 8, "position": [75.0, 65.0], "rotation_deg": 0.0, "bottom_layer": False},  # U3 ADC (analog zone)
        {"component_idx": 9, "position": [50.0, 12.0], "rotation_deg": 0.0, "bottom_layer": False},  # U4 RF at top edge
        {"component_idx": 10, "position": [5.0, 5.0], "rotation_deg": 0.0, "bottom_layer": False},   # H1 corner mounting hole
        {"component_idx": 11, "position": [98.0, 40.0], "rotation_deg": 0.0, "bottom_layer": False}, # SW1 on right edge
        {"component_idx": 12, "position": [15.0, 72.0], "rotation_deg": 0.0, "bottom_layer": False}, # R99 HV part
    ]

    return {
        "board": {
            "bounds": {"x": 0.0, "y": 0.0, "w": 100.0, "h": 80.0},
            "outline": {"points": _rect_pts(0.0, 0.0, 100.0, 80.0)},
            "keepouts": [
                {
                    "polygon": {"points": _rect_pts(80.0, 5.0, 95.0, 20.0)},
                    "layers": ["F_Cu"],
                    "forbids_tracks": True,
                    "forbids_vias": True,
                    "forbids_pads": True,
                    "forbids_copperpour": True,
                    "forbids_footprints": True,
                    "forbids_placement": True,
                }
            ],
        },
        "components": comps,
        "nets": nets,
        "netclasses": {"Default": {"clearance": 0.15}, "HV_Mains": {"clearance": 1.5}},
        "placement": {"positions": positions, "placement_order": list(range(len(comps)))},
    }


def test_semantics_tagging_and_links():
    assert abs(parse_capacitance_uf("100nF") - 0.1) < 1e-9
    assert abs(parse_capacitance_uf("4u7") - 4.7) < 1e-9
    assert abs(parse_capacitance_uf("104") - 0.1) < 1e-9
    assert abs(parse_capacitance_uf("22pF") - 22e-6) < 1e-12

    design = _make_synthetic_pcb()
    sem = annotate_design_semantics(design)

    roles = [c.role for c in sem.components]
    assert roles[0] == "connector"
    assert roles[1] == "esd_tvs"
    assert roles[2] == "fuse"
    assert roles[3] == "ic"
    assert roles[4] == "decap"
    assert roles[5] == "crystal"
    assert roles[6] == "regulator"
    assert roles[7] == "bulk_cap"
    assert roles[8] == "ic"
    assert roles[9] == "rf_module"
    assert roles[10] == "mechanical"
    assert roles[11] == "led_button"
    assert all(0.5 <= c.role_confidence <= 1.0 for c in sem.components)

    # Domains & net splits
    assert sem.components[6].domain == "power"
    assert sem.components[8].domain == "analog"
    assert sem.components[9].domain == "rf"
    assert sem.components[12].has_high_voltage is True
    assert sem.nets[5].ground_domain == "pgnd"
    assert sem.nets[6].ground_domain == "agnd"
    assert sem.nets[2].is_high_speed is True
    assert sem.nets[11].is_high_voltage is True

    # Pin roles
    assert sem.pins[(3, 0)].pin_role == "ic_power"
    assert sem.pins[(3, 1)].pin_role == "ic_ground"
    assert sem.pins[(0, 0)].pin_role == "connector_pin"

    # RF antenna keep-out derived on top (-y) overhang of ESP32-WROOM-32
    assert sem.components[9].antenna_keepout is not None
    assert sem.components[9].antenna_keepout.outward_normal == (0.0, -1.0)

    # Parent-child attachment links
    assert any(l.cap_idx == 4 and 3 in l.parent_ic_indices for l in sem.decap_links)
    assert any(l.cap_idx == 7 and 6 in l.parent_indices for l in sem.bulk_cap_links)
    assert any(l.prot_idx == 1 and l.connector_idx == 0 and 3 in l.downstream_ic_indices for l in sem.protection_links)
    assert any(l.prot_idx == 2 and l.connector_idx == 0 for l in sem.protection_links)
    assert any(l.crystal_idx == 5 and l.parent_ic_idx == 3 for l in sem.crystal_links)


def test_parent_first_ordering_and_locking():
    design = _make_synthetic_pcb()
    sem = annotate_design_semantics(design)

    locked, active = resolve_placement_schedule(
        design, sem, lock_mechanical_parts=True, parent_first_ordering=True
    )
    # J1 (0) and H1 (10) are enclosure-locked
    assert set(locked) == {0, 10}
    assert 0 not in active and 10 not in active
    # Protection parts D1 (1) and F1 (2) attached to locked J1 must be scheduled FIRST
    assert set(active[:2]) == {1, 2}
    # Crystal Y1 (5) and decap C1 (4) must follow right after MCU U1 (3)
    u1_pos = active.index(3)
    assert set(active[u1_pos + 1 : u1_pos + 3]) == {4, 5}
    # Bulk cap C2 (7) must follow right after regulator U2 (6)
    u2_pos = active.index(6)
    assert active[u2_pos + 1] == 7

    # Tiny all-connector board fallback must still leave >= 1 placeable component
    tiny = _make_synthetic_pcb()
    tiny["components"] = [tiny["components"][0]]
    tiny["placement"]["positions"] = [tiny["placement"]["positions"][0]]
    tiny["placement"]["placement_order"] = [0]
    tiny["nets"] = []
    tiny_sem = annotate_design_semantics(tiny)
    tiny_locked, tiny_active = resolve_placement_schedule(
        tiny, tiny_sem, lock_mechanical_parts=True, parent_first_ordering=True
    )
    assert tiny_locked == [] and tiny_active == [0]


def test_hard_rules_edge_keepout_rf_edgeio_hv_and_d4_keepouts():
    design = _make_synthetic_pcb()
    sem = annotate_design_semantics(design)
    H, W, res = 80, 100, 1.0

    # Clear positions to isolate each guard
    empty_design = json.loads(json.dumps(design))
    empty_design["placement"]["positions"] = [None] * len(design["components"])

    # 1. Edge clearance blocks border cells for interior passive C1 (idx 4, half_w=1, half_h=0.6)
    m_no_edge = compute_action_mask(
        empty_design, 4, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard",
        semantics=sem, edge_clearance_mm=0.0,
    ).reshape(H, W)
    m_with_edge = compute_action_mask(
        empty_design, 4, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard",
        semantics=sem, edge_clearance_mm=2.0,
    ).reshape(H, W)
    assert m_no_edge[40, 1] == 1.0
    assert m_with_edge[40, 1] == 0.0  # center at x=1.5 -> left edge 0.5 < 2.0mm clearance
    assert m_with_edge[40, 5] == 1.0

    # 2. Board F.Cu keep-out [80..95, 5..20] blocks top-side C1, allows bottom-side C1
    m_ko_top = compute_action_mask(
        empty_design, 4, H, W, res, 0.2, n_rotations=1, active_bottom_layer=False,
        mask_geometry="courtyard", semantics=sem, enforce_keepouts=True,
    ).reshape(H, W)
    m_ko_bot = compute_action_mask(
        empty_design, 4, H, W, res, 0.2, n_rotations=1, active_bottom_layer=True,
        mask_geometry="courtyard", semantics=sem, enforce_keepouts=True,
    ).reshape(H, W)
    assert m_ko_top[12, 87] == 0.0
    assert m_ko_bot[12, 87] == 1.0

    # 3. RF module U4 (idx 9) placed at (50, 15, rot=0) creates dual-side antenna keep-out above it
    rf_design = json.loads(json.dumps(empty_design))
    rf_design["placement"]["positions"][9] = {
        "component_idx": 9, "position": [50.0, 15.0], "rotation_deg": 0.0, "bottom_layer": False,
    }
    m_ant_bot = compute_action_mask(
        rf_design, 4, H, W, res, 0.2, n_rotations=1, active_bottom_layer=True,
        mask_geometry="courtyard", semantics=sem, enforce_keepouts=True,
    ).reshape(H, W)
    # Antenna overhang y in [3, 13] + front clearance -> cell (y=5.5, x=50.5) blocked even on bottom layer!
    assert m_ant_bot[5, 50] == 0.0
    assert m_ant_bot[60, 50] == 1.0

    # RF module itself with 4 rotations must orient its antenna toward the nearest edge
    m_rf = compute_action_mask(
        empty_design, 9, H, W, res, 0.2, n_rotations=4, mask_geometry="courtyard",
        semantics=sem, enforce_keepouts=True,
    ).reshape(4, H, W)
    # rot=0 has antenna normal (0, -1) -> must sit near top edge, blocked at bottom (y=60)
    assert m_rf[0, 14, 50] == 1.0
    assert m_rf[0, 60, 50] == 0.0
    # rot=180 (idx 2) has antenna normal (0, +1) -> must sit near bottom edge, blocked at top
    assert m_rf[2, 65, 50] == 1.0
    assert m_rf[2, 14, 50] == 0.0

    # 4. Unlocked edge part SW1 (idx 11) cannot be placed in board interior
    m_edge_io = compute_action_mask(
        empty_design, 11, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard",
        semantics=sem, enforce_edge_parts=True, edge_io_band_mm=3.5,
    ).reshape(H, W)
    assert m_edge_io[40, 50] == 0.0  # center of board blocked!
    assert m_edge_io[40, 2] == 1.0   # left perimeter legal!
    assert m_edge_io[40, 97] == 1.0  # right perimeter legal!

    # 5. HV-LV creepage enlarges exclusion around HV part R99 (idx 12) for LV part C1 (idx 4)
    hv_design = json.loads(json.dumps(empty_design))
    hv_design["placement"]["positions"][12] = {
        "component_idx": 12, "position": [50.0, 40.0], "rotation_deg": 0.0, "bottom_layer": False,
    }
    m_hv_off = compute_action_mask(
        hv_design, 4, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard",
        semantics=sem, hv_creepage_mm=0.0,
    ).reshape(H, W)
    m_hv_on = compute_action_mask(
        hv_design, 4, H, W, res, 0.2, n_rotations=1, mask_geometry="courtyard",
        semantics=sem, hv_creepage_mm=4.0,
    ).reshape(H, W)
    # Distance from R99 right edge (51.8) to C1 left edge at x=54.5 (53.5) is 1.7 mm (< 4.0 mm creepage)
    assert m_hv_off[40, 54] == 1.0
    assert m_hv_on[40, 54] == 0.0
    assert m_hv_on[40, 58] == 1.0

    # 6. D4 augmentation rotates/flips board keep-outs identically
    aug = augment_design_d4(design, k_rot=1, flip_x=True)
    ko_orig = placement_keepout_boxes(design, include_rf_antenna_keepouts=False)[0][0]
    ko_aug = placement_keepout_boxes(aug, include_rf_antenna_keepouts=False)[0][0]
    assert ko_orig != ko_aug
    orig_area = (ko_orig[2] - ko_orig[0]) * (ko_orig[3] - ko_orig[1])
    aug_area = (ko_aug[2] - ko_aug[0]) * (ko_aug[3] - ko_aug[1])
    assert abs(orig_area - aug_area) < 1e-6


def test_gnn_semantic_dims_legacy_ckpt_load_and_pair_features():
    assert DEFAULT_NODE_DIMS == {"component": 29, "pad": 8, "net": 11}

    design = _make_synthetic_pcb()
    sem = annotate_design_semantics(design)
    nf = build_node_features(design, semantics=sem)
    assert nf["component"].shape == (len(design["components"]), 29)
    assert nf["pad"].shape[1] == 8
    assert nf["net"].shape == (len(design["nets"]), 11)

    # Backward-compatible load: legacy 8/4/6 encoder state_dict loads cleanly into 29/8/11 encoder
    legacy_enc = HeteroPCBEncoder(node_dims={"component": 8, "pad": 4, "net": 6}, hidden=32, n_mp_layers=1)
    new_enc = HeteroPCBEncoder(node_dims=DEFAULT_NODE_DIMS, hidden=32, n_mp_layers=1)
    new_enc.load_state_dict(legacy_enc.state_dict())

    # Zero-padded weights produce identical output on legacy prefix channels
    edges = build_graph_edges(design)
    legacy_nf = {
        "component": nf["component"][:, :8],
        "pad": nf["pad"][:, :4],
        "net": nf["net"][:, :6],
    }
    padded_nf = {
        "component": torch.cat([legacy_nf["component"], torch.zeros(len(design["components"]), 21)], dim=1),
        "pad": torch.cat([legacy_nf["pad"], torch.zeros(legacy_nf["pad"].shape[0], 4)], dim=1),
        "net": torch.cat([legacy_nf["net"], torch.zeros(len(design["nets"]), 5)], dim=1),
    }
    with torch.no_grad():
        out_old = legacy_enc(legacy_nf, edge_index=edges)["component"]
        out_new = new_enc(padded_nf, edge_index=edges)["component"]
    assert torch.allclose(out_old, out_new, atol=1e-5)

    # 20-dim pair features expose decap, protection, crystal, and domain cues
    fp_decap = build_pair_features(design, active_idx=4, placed_indices=[3, 6, 8], semantics=sem)
    assert fp_decap.shape == (3, DEFAULT_PAIR_DIM)
    assert fp_decap[0, 14].item() == 1.0  # C1 is decap for U1 (idx 3)

    fp_prot = build_pair_features(design, active_idx=1, placed_indices=[0, 3], semantics=sem)
    assert fp_prot[0, 16].item() == 1.0   # D1 protects J1 (idx 0)
    assert fp_prot[1, 16].item() == 1.0   # D1 protects downstream U1 (idx 3)

    fp_domain = build_pair_features(design, active_idx=8, placed_indices=[6, 9, 3], semantics=sem)
    assert fp_domain[0, 19].item() == 1.0  # analog U3 vs power U2 -> cross_noisy_sensitive
    assert fp_domain[1, 19].item() == 1.0  # analog U3 vs rf U4 -> cross_noisy_sensitive
    assert fp_domain[2, 19].item() == 0.0  # analog U3 vs digital U1


def test_enclosure_locking_telescoping_and_bc_parity():
    board = BASE_DIR / "Driverino-Shield.kicad_pcb"
    if not board.exists():
        pytest.skip("Driverino-Shield missing")

    cfg = EnvConfig(
        grid_resolution_mm=0.5,
        max_grid_cells=12000,
        min_spacing_mm=0.2,
        n_rotations=4,
        mask_geometry="courtyard_fallback",
        lock_mechanical_parts=True,
        parent_first_ordering=True,
        edge_clearance_mm=0.5,
        enforce_keepouts=True,
        enforce_edge_parts=True,
        enforce_hv_creepage=True,
    )
    env = PcbPlacementEnv(board, cfg)
    assert env.n_locked > 0, "Driverino-Shield has connectors/mounting holes that should lock"
    obs, _ = env.reset(seed=42)
    # Locked parts must be pre-placed BEFORE step 0 and visible in current_placed_indices()
    assert len(env.current_placed_indices()) == env.n_locked
    for li in env._locked_indices:
        assert env.current_design()["placement"]["positions"][li] is not None

    # Exact telescoping with locked parts under expert replay
    exp_pos = json.loads(env._expert_json)["placement"]["positions"]
    b = env.board_bounds
    res = env.grid_resolution_mm
    sum_raw_delta = 0.0
    for ci in env._placement_order:
        ep = exp_pos[ci]
        ex, ey = ep["position"]
        r_idx = nearest_rotation_index(ep["rotation_deg"], 4)
        cx = max(0, min(env.W - 1, int((ex - b["x"]) / res)))
        cy = max(0, min(env.H - 1, int((ey - b["y"]) / res)))
        act = encode_action(cy, cx, r_idx, env.H, env.W)
        obs, _, term, trunc, info = env.step(act)
        sum_raw_delta += info["costs"]["c_hpwl"] * env.expert_step_hpwl_mm
        if term or trunc:
            break

    em = info["episode_metrics"]
    assert not em["infeasible"]
    assert abs((env.locked_base_hpwl_mm + sum_raw_delta) - em["final_hpwl_mm"]) < 1e-5

    # BC dataset must match env's locked parts and parent-first order identically
    bc_cfg = SimpleNamespace(
        grid_resolution_mm=0.5,
        max_grid_cells=12000,
        min_spacing_mm=0.2,
        n_rotations=4,
        mask_geometry="courtyard_fallback",
        filter_non_components=True,
        lock_mechanical_parts=True,
        parent_first_ordering=True,
        edge_clearance_mm=0.5,
        enforce_keepouts=True,
        enforce_edge_parts=True,
        edge_io_band_mm=3.5,
        enforce_hv_creepage=True,
        hv_creepage_mm=2.0,
        d=32,
        pair_dim=DEFAULT_PAIR_DIM,
        augment_d4=False,
    )
    ds = BCDataset([str(board)], bc_cfg)
    assert len(ds) == 1
    first_step = ds[0].steps[0]
    assert first_step["obs"]["active_idx"] == env._placement_order[0]
    assert set(first_step["obs"]["placed_indices"]) == set(env._locked_indices)


def test_applicability_gated_dual_updates_and_rule_scorecard():
    # 1. Dual updater freezes EMA & lambda for non-applicable constraints
    du = MomentumDualUpdater(
        constraint_names=["c_clearance", "c_decap", "c_protection"],
        alpha=1.0,
        ema_decay=0.5,
        max_lambda=15.0,
    )
    du.update({"c_clearance": 0.2, "c_decap": 0.4, "c_protection": 0.6})
    lam_before = dict(du.lambdas)
    ema_before = dict(du._ema)
    # Next board has NO protection parts and NO decaps -> freeze both!
    du.update(
        {"c_clearance": 0.2, "c_decap": 0.0, "c_protection": 0.0},
        applicable={"c_clearance": True, "c_decap": False, "c_protection": False},
    )
    assert du.lambdas["c_decap"] == lam_before["c_decap"]
    assert du._ema["c_decap"] == ema_before["c_decap"]
    assert du.lambdas["c_protection"] == lam_before["c_protection"]
    assert du.lambdas["c_clearance"] > lam_before["c_clearance"]

    # 2. Scorecard detects violations cleanly vs. good layout
    good = _make_synthetic_pcb()
    sem = annotate_design_semantics(good)
    s_good = evaluate_board_rules(good, sem, RuleConfig())
    assert s_good["keepout_overlap_mm2"] == 0.0
    assert s_good["protection_order_viol_rate"] == 0.0
    assert s_good["decap_mean_dist_mm"] < 5.0

    # Corrupt: drop D1 behind U1, drop C1 far from U1, drop SW1 inside keep-out
    bad = json.loads(json.dumps(good))
    bad["placement"]["positions"][1]["position"] = [60.0, 40.0]  # behind U1 (35,40)!
    bad["placement"]["positions"][4]["position"] = [90.0, 70.0]  # far from U1 VDD!
    bad["placement"]["positions"][11]["position"] = [87.0, 12.0] # inside F.Cu keep-out!
    s_bad = evaluate_board_rules(bad, sem, RuleConfig())
    assert s_bad["protection_order_viol_rate"] == 1.0
    assert s_bad["decap_mean_dist_mm"] > 50.0
    assert s_bad["keepout_overlap_mm2"] > 0.0
    assert s_bad["c_decap"] > s_good["c_decap"]
    assert s_bad["c_protection"] > s_good["c_protection"]

    # Step domain costs emit exact active flags
    dc_decap = step_domain_costs(bad, 4, sem, RuleConfig())
    assert dc_decap["c_decap_active"] == 1.0
    assert dc_decap["c_decap"] > 0.1
    dc_prot = step_domain_costs(bad, 1, sem, RuleConfig())
    assert dc_prot["c_protection_active"] == 1.0
    assert dc_prot["c_protection"] > 0.5
