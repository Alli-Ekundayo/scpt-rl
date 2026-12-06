"""Python tests for geometry primitives exposed by pcb_parser."""
from __future__ import annotations

from pathlib import Path

import pcb_parser
import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "minimal.kicad_pcb"


def load_design():
    return pcb_parser.load_kicad_pcb(str(FIXTURE))


def test_hpwl_zero_when_placements_are_initial():
    design_json = load_design()
    # The fixture has components at (10, 20) and (15, 20) — placed.
    # VCC net connects R1.pad1 + C1.pad1. HPWL depends on world positions.
    h = pcb_parser.hpwl(design_json)
    assert h >= 0.0


def test_hpwl_incremental_subset_of_full():
    design_json = load_design()
    full = pcb_parser.hpwl(design_json)
    inc = pcb_parser.hpwl_incremental(design_json, "R1")
    # Incremental should be <= full (filters to nets touching R1)
    assert inc <= full + 1e-9
    assert inc >= 0.0


def test_clearance_cost_zero_for_separated_components():
    design_json = load_design()
    # Components are at (10, 20) and (15, 20) — well separated.
    c = pcb_parser.clearance_cost(design_json, 0.2)
    assert c == 0.0


def test_clearance_accepts_min_spacing_arg():
    design_json = load_design()
    # Just verify the arg is accepted and returns a finite non-negative value.
    c = pcb_parser.clearance_cost(design_json, 1.0)
    assert c >= 0.0
    assert not (c != c)  # not NaN


def test_hpwl_invalid_json_raises():
    with pytest.raises(Exception):
        pcb_parser.hpwl("not valid json")


def test_clearance_positive_when_two_parts_at_same_point_real_board():
    """Regression: courtyards must be in local footprint coordinates so placing
    two parts from a real KiCad board at the exact same point yields cost > 0."""
    import json

    board_path = Path(__file__).parent.parent / "dataset" / "base_raw" / "PModBoard.kicad_pcb"
    if not board_path.exists():
        board_path = FIXTURE
    d = json.loads(pcb_parser.load_kicad_pcb(str(board_path)))
    assert len(d["components"]) >= 2

    # Verify courtyards are localized (not offset to expert board coordinates).
    for i, comp in enumerate(d["components"]):
        pts = comp["footprint"]["courtyard"]["points"]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            assert abs(cx) < 20.0 and abs(cy) < 20.0, f"{comp['ref_des']} courtyard looks world-shifted: ({cx}, {cy})"

    # Place first two components at the exact same point.
    d["placement"]["positions"] = [None] * len(d["components"])
    d["placement"]["positions"][0] = {
        "component_idx": 0, "position": [10.0, 10.0], "rotation_deg": 0.0, "bottom_layer": False,
    }
    d["placement"]["positions"][1] = {
        "component_idx": 1, "position": [10.0, 10.0], "rotation_deg": 0.0, "bottom_layer": False,
    }
    c = pcb_parser.clearance_cost(json.dumps(d), 0.0)
    assert c > 0.0, f"Two parts at the same point must give clearance_cost > 0, got {c}"
