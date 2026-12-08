//! Adapter from SCPT's `PcbDesign` IR to the router's `KicadPcbDatabase`.
//!
//! The router's internal type (`KicadPcbDatabase`) is intentionally separate
//! from SCPT's IR: it carries a `kiutils_rs::PcbDocument` for round-trip
//! writes, plus a few router-specific fields (e.g. `new_segments`, `new_vias`).
//! This adapter bridges the two at the PyO3 boundary, so Python callers can
//! pass SCPT's JSON-encoded design and get a routed design back.
//!
//! v1 limitation: since the adapter doesn't have the original KiCad document,
//! the `doc` field is `None` and `write_to_file` will not work. A future pass
//! can thread the original document through the env if round-trip writes are
//! needed.

use std::collections::HashMap;

use crate::kicad_parser::types::{
    BoardBounds, Instance, Layer, LayerType, Net, Netclass, Pad,
};
use crate::kicad_parser::KicadPcbDatabase;

/// A JSON-serializable representation of a SCPT `PcbDesign`, matching the
/// shape produced by `pcb_parser::ir::PcbDesign::to_json()`. We deserialize
/// into this rather than importing `pcb_parser::ir::PcbDesign` directly to
/// keep the two crates decoupled — pcb_router doesn't need to depend on
/// pcb_parser, just consume its JSON output.
#[derive(serde::Deserialize)]
struct ScptDesign {
    board: ScptBoard,
    components: Vec<ScptComponent>,
    nets: Vec<ScptNet>,
    netclasses: HashMap<String, ScptNetclass>,
    placement: ScptPlacement,
}

#[derive(serde::Deserialize)]
struct ScptBoard {
    #[allow(dead_code)]
    outline: serde_json::Value,
    #[allow(dead_code)]
    keepouts: Vec<serde_json::Value>,
    bounds: ScptRect,
}

#[derive(serde::Deserialize)]
struct ScptRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(serde::Deserialize)]
struct ScptComponent {
    ref_des: String,
    footprint: ScptFootprint,
    #[allow(dead_code)]
    value: String,
    #[allow(dead_code)]
    netclass_hint: Option<String>,
}

#[derive(serde::Deserialize)]
struct ScptFootprint {
    pads: Vec<ScptPad>,
    #[allow(dead_code)]
    courtyard: serde_json::Value,
    #[allow(dead_code)]
    silkscreen: Vec<serde_json::Value>,
}

#[derive(serde::Deserialize)]
struct ScptPad {
    #[allow(dead_code)]
    net_name: String,
    shape: String,
    local_pos: (f64, f64),
    #[serde(default)]
    size: Option<(f64, f64)>,
    #[serde(default)]
    drill: Option<f64>,
    layers: ScptLayerSet,
    #[allow(dead_code)]
    electrical_proxy: String,
    #[allow(dead_code)]
    electrical_proxy_confidence: f64,
}

#[derive(serde::Deserialize)]
struct ScptLayerSet(Vec<String>);

#[derive(serde::Deserialize)]
struct ScptNet {
    name: String,
    pads: Vec<(usize, usize)>, // (component_idx, pad_idx)
    netclass: String,
    #[allow(dead_code)]
    role: String,
    #[allow(dead_code)]
    role_confidence: f64,
    #[allow(dead_code)]
    diff_pair_id: Option<String>,
}

#[derive(serde::Deserialize)]
struct ScptNetclass {
    name: String,
    clearance: f64,
    trace_width: f64,
}

#[derive(serde::Deserialize)]
struct ScptPlacement {
    positions: Vec<Option<ScptPlacementEntry>>,
    #[allow(dead_code)]
    placement_order: Vec<usize>,
}

#[derive(serde::Deserialize)]
struct ScptPlacementEntry {
    #[allow(dead_code)]
    component_idx: usize,
    position: (f64, f64),
    rotation_deg: f64,
    bottom_layer: bool,
}

// ---------------------------------------------------------------------------
// Coordinate helpers
// ---------------------------------------------------------------------------

fn rotate(v: (f64, f64), rotation_deg: f64) -> (f64, f64) {
    // KiCad PCB convention: +x right, +y down, positive rotation is CCW on screen.
    let rad = (-rotation_deg).to_radians();
    let c = rad.cos();
    let s = rad.sin();
    (v.0 * c - v.1 * s, v.0 * s + v.1 * c)
}

fn normalize_copper_layers(raw_layers: &[String], bottom_layer: bool, is_thru_hole: bool) -> Vec<String> {
    if is_thru_hole {
        return vec!["F.Cu".to_string(), "B.Cu".to_string()];
    }
    let mut mapped: Vec<String> = Vec::new();
    for raw in raw_layers {
        let trimmed = raw.trim();
        let canonical = match trimmed {
            "F_Cu" | "F.Cu" => Some("F.Cu"),
            "B_Cu" | "B.Cu" => Some("B.Cu"),
            "*.Cu" | "*" | "ALL_CU" => {
                if !mapped.iter().any(|l| l == "F.Cu") {
                    mapped.push("F.Cu".to_string());
                }
                if !mapped.iter().any(|l| l == "B.Cu") {
                    mapped.push("B.Cu".to_string());
                }
                None
            }
            other if other.ends_with("_Cu") => {
                let converted = format!("{}.Cu", &other[..other.len() - 3]);
                if !mapped.iter().any(|l| l == &converted) {
                    mapped.push(converted);
                }
                None
            }
            other if other.ends_with(".Cu") => {
                if !mapped.iter().any(|l| l == other) {
                    mapped.push(other.to_string());
                }
                None
            }
            _ => None,
        };
        if let Some(name) = canonical {
            if !mapped.iter().any(|l| l == name) {
                mapped.push(name.to_string());
            }
        }
    }
    // Single-sided SMD pads in SCPT default to F_Cu; mirror to B.Cu when the
    // component is placed on the bottom side of the board.
    if mapped.len() == 1 && mapped[0] == "F.Cu" && bottom_layer {
        mapped[0] = "B.Cu".to_string();
    }
    if mapped.is_empty() {
        mapped.push(if bottom_layer { "B.Cu".to_string() } else { "F.Cu".to_string() });
    }
    mapped
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Convert a SCPT `PcbDesign` (as JSON string) into a `KicadPcbDatabase` the
/// router can consume.
pub fn scpt_json_to_kicad_db(design_json: &str) -> Result<KicadPcbDatabase, String> {
    let d: ScptDesign = serde_json::from_str(design_json)
        .map_err(|e| format!("deserialize SCPT design: {e}"))?;

    // Build layers: standard 2-layer copper stack. The router's layer mapping
    // is set up from these.
    let layers = vec![
        Layer { id: 0, name: "F.Cu".into(), layer_type: LayerType::Copper },
        Layer { id: 31, name: "B.Cu".into(), layer_type: LayerType::Copper },
    ];
    let mut layer_id_to_name = HashMap::new();
    for l in &layers {
        layer_id_to_name.insert(l.id, l.name.clone());
    }

    // Build netclasses in deterministic alphabetical order.
    let mut netclasses: Vec<Netclass> = d.netclasses.values().map(|nc| Netclass {
        name: nc.name.clone(),
        description: String::new(),
        clearance: nc.clearance,
        trace_width: nc.trace_width,
        via_dia: 0.8,
        via_drill: 0.4,
        uvia_dia: 0.3,
        uvia_drill: 0.1,
    }).collect();
    netclasses.sort_by(|a, b| a.name.cmp(&b.name));

    // O(1) pad -> net_id lookup (1-based; router uses net_id > 0 filter).
    let mut pad_to_net_id: HashMap<(usize, usize), i32> = HashMap::new();
    for (i, n) in d.nets.iter().enumerate() {
        let nid = (i + 1) as i32;
        for &(ci, pi) in &n.pads {
            pad_to_net_id.entry((ci, pi)).or_insert(nid);
        }
    }

    // Build instances + pads from placed components only (skip unplaced /
    // filtered non-components so they don't drop ghost pads at (0, 0)).
    let mut instances = Vec::with_capacity(d.components.len());
    let mut pads = Vec::new();
    for (comp_idx, comp) in d.components.iter().enumerate() {
        let Some(p) = d.placement.positions.get(comp_idx).and_then(|p| p.as_ref()) else {
            continue;
        };
        let (pos_x, pos_y, rot, bottom_layer) =
            (p.position.0, p.position.1, p.rotation_deg, p.bottom_layer);
        let layer = if bottom_layer { "B.Cu".to_string() } else { "F.Cu".to_string() };
        instances.push(Instance {
            reference: comp.ref_des.clone(),
            position: (pos_x, pos_y),
            rotation: rot,
            layer,
        });
        for (pad_idx, pad) in comp.footprint.pads.iter().enumerate() {
            let local = pad.local_pos;
            let rotated = rotate(local, rot);
            let world = (rotated.0 + pos_x, rotated.1 + pos_y);
            let net_id = pad_to_net_id.get(&(comp_idx, pad_idx)).copied().unwrap_or(-1);
            let pad_number = format!("{}", pad_idx + 1);
            let is_thru_hole = pad.drill.map(|dr| dr > 0.0).unwrap_or(false)
                || (pad.layers.0.iter().any(|l| l == "F_Cu" || l == "F.Cu")
                    && pad.layers.0.iter().any(|l| l == "B_Cu" || l == "B.Cu"));
            let pad_type = if is_thru_hole { "thru_hole" } else { "smd" };
            let pad_size = match pad.size {
                Some((w, h)) if w > 0.0 && h > 0.0 => (w, h),
                _ => (0.5, 0.5),
            };
            let pad_layers = normalize_copper_layers(&pad.layers.0, bottom_layer, is_thru_hole);
            pads.push(Pad {
                reference: comp.ref_des.clone(),
                number: pad_number,
                pad_type: pad_type.into(),
                shape: pad.shape.clone(),
                position: world,
                size: pad_size,
                net_id,
                layers: pad_layers,
                instance_position: (pos_x, pos_y),
            });
        }
    }

    // Build nets.
    let nets: Vec<Net> = d.nets.iter().enumerate().map(|(i, n)| {
        // Collect pad refs as "<ref_des>.<pad_number>" strings, matching the
        // router's expected format.
        let pin_labels: Vec<String> = n.pads.iter().filter_map(|(comp_idx, pad_idx)| {
            let comp = d.components.get(*comp_idx)?;
            Some(format!("{}.{}", comp.ref_des, pad_idx + 1))
        }).collect();
        Net {
            id: (i + 1) as i32,
            name: n.name.clone(),
            netclass_name: n.netclass.clone(),
            pins: pin_labels,
        }
    }).collect();

    let mut db = KicadPcbDatabase::new();
    db.layers = layers;
    db.layer_id_to_name = layer_id_to_name;
    db.netclasses = netclasses;
    db.nets = nets;
    db.instances = instances;
    db.pads = pads;
    db.board_bounds = Some(BoardBounds {
        x: d.board.bounds.x,
        y: d.board.bounds.y,
        w: d.board.bounds.w,
        h: d.board.bounds.h,
    });
    Ok(db)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scpt_json_to_kicad_db_board_bounds() {
        let json_data = r#"{
            "board": {
                "outline": {},
                "keepouts": [],
                "bounds": { "x": 10.0, "y": 20.0, "w": 50.0, "h": 40.0 }
            },
            "components": [],
            "nets": [],
            "netclasses": {},
            "placement": { "positions": [], "placement_order": [] }
        }"#;

        let db = scpt_json_to_kicad_db(json_data).expect("failed to parse JSON");
        assert!(db.board_bounds.is_some());
        let bounds = db.board_bounds.unwrap();
        assert_eq!(bounds.x, 10.0);
        assert_eq!(bounds.y, 20.0);
        assert_eq!(bounds.w, 50.0);
        assert_eq!(bounds.h, 40.0);
    }

    #[test]
    fn test_scpt_adapter_normalizes_layers_sizes_thru_hole_and_skips_unplaced() {
        let json_data = r#"{
            "board": {
                "outline": {},
                "keepouts": [],
                "bounds": { "x": 0.0, "y": 0.0, "w": 30.0, "h": 20.0 }
            },
            "components": [
                {
                    "ref_des": "R1",
                    "value": "10k",
                    "netclass_hint": null,
                    "footprint": {
                        "pads": [
                            { "net_name": "N1", "shape": "rect", "local_pos": [-1.0, 0.0], "size": [0.8, 0.9], "drill": null, "layers": ["F_Cu"], "electrical_proxy": "passive", "electrical_proxy_confidence": 1.0 },
                            { "net_name": "N2", "shape": "circle", "local_pos": [1.0, 0.0], "size": [1.6, 1.6], "drill": 0.8, "layers": ["F_Cu", "B_Cu"], "electrical_proxy": "passive", "electrical_proxy_confidence": 1.0 }
                        ],
                        "courtyard": {},
                        "silkscreen": []
                    }
                },
                {
                    "ref_des": "R2",
                    "value": "10k",
                    "netclass_hint": null,
                    "footprint": {
                        "pads": [
                            { "net_name": "N1", "shape": "rect", "local_pos": [-1.0, 0.0], "size": [0.7, 0.8], "drill": null, "layers": ["F_Cu"], "electrical_proxy": "passive", "electrical_proxy_confidence": 1.0 },
                            { "net_name": "N2", "shape": "rect", "local_pos": [1.0, 0.0], "size": [0.7, 0.8], "drill": null, "layers": ["F_Cu"], "electrical_proxy": "passive", "electrical_proxy_confidence": 1.0 }
                        ],
                        "courtyard": {},
                        "silkscreen": []
                    }
                },
                {
                    "ref_des": "GHOST",
                    "value": "",
                    "netclass_hint": null,
                    "footprint": {
                        "pads": [
                            { "net_name": "N1", "shape": "circle", "local_pos": [0.0, 0.0], "size": [0.4, 0.4], "drill": null, "layers": ["F_Cu"], "electrical_proxy": "unknown", "electrical_proxy_confidence": 0.1 }
                        ],
                        "courtyard": {},
                        "silkscreen": []
                    }
                }
            ],
            "nets": [
                { "name": "N1", "pads": [[0, 0], [1, 0]], "netclass": "Default", "role": "signal", "role_confidence": 0.5, "diff_pair_id": null },
                { "name": "N2", "pads": [[0, 1], [1, 1]], "netclass": "Default", "role": "signal", "role_confidence": 0.5, "diff_pair_id": null }
            ],
            "netclasses": {
                "Default": { "name": "Default", "clearance": 0.15, "trace_width": 0.25 }
            },
            "placement": {
                "positions": [
                    { "component_idx": 0, "position": [8.0, 10.0], "rotation_deg": 0.0, "bottom_layer": false },
                    { "component_idx": 1, "position": [22.0, 10.0], "rotation_deg": 0.0, "bottom_layer": true },
                    null
                ],
                "placement_order": [0, 1]
            }
        }"#;

        let db = scpt_json_to_kicad_db(json_data).expect("adapter failed");
        assert_eq!(db.instances.len(), 2, "unplaced GHOST must be skipped");
        assert_eq!(db.pads.len(), 4);
        // R1 pad 1: top SMD, real size (0.8, 0.9), F.Cu
        assert_eq!(db.pads[0].pad_type, "smd");
        assert_eq!(db.pads[0].size, (0.8, 0.9));
        assert_eq!(db.pads[0].layers, vec!["F.Cu".to_string()]);
        assert_eq!(db.pads[0].net_id, 1);
        // R1 pad 2: thru_hole with drill, F.Cu + B.Cu
        assert_eq!(db.pads[1].pad_type, "thru_hole");
        assert_eq!(db.pads[1].size, (1.6, 1.6));
        assert_eq!(db.pads[1].layers, vec!["F.Cu".to_string(), "B.Cu".to_string()]);
        assert_eq!(db.pads[1].net_id, 2);
        // R2 pad 1: bottom-side SMD flips F_Cu -> B.Cu
        assert_eq!(db.pads[2].pad_type, "smd");
        assert_eq!(db.pads[2].layers, vec!["B.Cu".to_string()]);
        assert_eq!(db.pads[2].net_id, 1);
        assert_eq!(db.pads[3].net_id, 2);
    }
}
