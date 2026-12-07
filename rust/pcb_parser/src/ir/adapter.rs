//! Adapter from `kicad_parser::BoardOutput` → SCPT's canonical `PcbDesign` IR.
//!
//! This module is the single place where the external parser's types are
//! translated into the canonical IR. It is pure (no I/O, no side effects) and
//! fully tested. Downstream code (geometry, PyO3 bindings, Python env) only
//! sees `crate::ir::PcbDesign`.

use std::collections::HashMap;

use kicad_parser::{
    BoardOutput, ComponentRecord, ElectricalPinType, KeepoutZoneRecord, NetCategory, NetRecord,
    PinRecord, Point2D,
};

use super::{
    BoardGeometry, Component, Footprint, Keepout, Layer, LayerSet, Net, NetRole, Netclass, Pad,
    PadRef, PadShape, PcbDesign, PinElectricalProxy, Placement, PlacementState, Polygon, Rect,
    Vec2,
};

// ---------------------------------------------------------------------------
// Top-level entry point
// ---------------------------------------------------------------------------

/// Convert a parsed `BoardOutput` (kicad_parser's native IR) into SCPT's
/// canonical `PcbDesign`. The adapter:
/// - maps geometry types (Point2D → Vec2, polygons, bounding boxes)
/// - maps enums (ElectricalPinType → PinElectricalProxy, NetCategory → NetRole)
/// - builds a ref_des → component_idx lookup so `PinReference` nets resolve
///   to `PadRef(component_idx, pad_idx)`
/// - treats each component's parsed position/rotation/layer as an initial
///   `Placement`, so the RL env can start from the human-authored placement
///   (useful for behavioral cloning warm-start)
/// - computes `placement_order` as area-descending courtyard sort
pub fn board_output_to_pcb_design(bo: BoardOutput) -> PcbDesign {
    let board = convert_board_geometry(&bo);
    let components = bo
        .components
        .iter()
        .map(convert_component)
        .collect::<Vec<_>>();

    // Build direct pad-to-net index from `bo.components[i].pins[j].net_id`.
    // Resolving directly from `(comp_idx, pad_idx)` avoids collisions when
    // multiple pads share a pin number (e.g. QFN thermal/GND pads or empty
    // pin numbers) and guarantees every pad maps to its exact index.
    let mut pads_by_net_id: HashMap<u32, Vec<PadRef>> = HashMap::new();
    for (i, c) in bo.components.iter().enumerate() {
        for (j, p) in c.pins.iter().enumerate() {
            if p.net_id != 0 {
                pads_by_net_id
                    .entry(p.net_id)
                    .or_default()
                    .push(PadRef(i, j));
            }
        }
    }

    // Fallback lookup from `(ref_des, pin_number)` -> `pad_idx` for any
    // synthetic BoardOutput fixtures that populate `member_pins` without `pin.net_id`.
    let ref_des_to_comp_idx: HashMap<&str, usize> = components
        .iter()
        .enumerate()
        .map(|(i, c)| (c.ref_des.as_str(), i))
        .collect();
    let pad_idx_by_pin_number: HashMap<(usize, &str), usize> = bo
        .components
        .iter()
        .enumerate()
        .flat_map(|(i, c)| {
            c.pins
                .iter()
                .enumerate()
                .map(move |(j, p)| ((i, p.pin_number.as_str()), j))
        })
        .collect();

    let nets = bo
        .nets
        .iter()
        .map(|n| convert_net(n, &pads_by_net_id, &ref_des_to_comp_idx, &pad_idx_by_pin_number))
        .collect::<Vec<_>>();

    // Netclasses: kicad_parser doesn't surface class *definitions*
    // (clearance, trace_width) — only the class *name* per net. For v1 we
    // synthesize a default netclass per unique name seen. Real netclass
    // values would require extending kicad_parser.
    let netclasses = synthesize_netclasses(&bo.nets);

    // Diff pairs: collect unique partner pairs from nets with diff_pair_partner.
    let diff_pairs = collect_diff_pairs(&bo.nets);

    let placement = build_placement_state(
        &bo.components,
        &components,
        bo.metadata.bottom_copper_layer.as_deref(),
    );

    PcbDesign {
        board,
        components,
        nets,
        netclasses,
        diff_pairs,
        placement,
    }
}

// ---------------------------------------------------------------------------
// Sub-adapters
// ---------------------------------------------------------------------------

fn convert_board_geometry(bo: &BoardOutput) -> BoardGeometry {
    let outline = polygon_from_points(&bo.board_geometry.outline_polygon);
    let bounds = rect_from_bbox(&bo.board_geometry.bounding_box);
    let keepouts = bo
        .board_geometry
        .keepout_zones
        .iter()
        .map(|kz| {
            // A zone forbids component placement if it explicitly disallows footprints
            // or pads (KiCad 6+), OR (KiCad 5 fallback) disallows all three of
            // tracks, vias, and copper pours (typical antenna / mechanical keepout).
            let forbids_placement = kz.keepout_footprints
                || kz.keepout_pads
                || (kz.keepout_tracks && kz.keepout_vias && kz.keepout_copperpour);
            Keepout {
                polygon: polygon_from_points(&kz.polygon),
                layers: layer_set_from_keepout(kz),
                forbids_tracks: kz.keepout_tracks,
                forbids_vias: kz.keepout_vias,
                forbids_pads: kz.keepout_pads,
                forbids_copperpour: kz.keepout_copperpour,
                forbids_footprints: kz.keepout_footprints,
                forbids_placement,
            }
        })
        .collect();
    BoardGeometry {
        outline,
        keepouts,
        bounds,
    }
}

fn convert_component(cr: &ComponentRecord) -> Component {
    Component {
        ref_des: cr.ref_des.clone(),
        footprint: Footprint {
            pads: cr.pins.iter().map(convert_pad).collect(),
            // kicad_parser stores courtyard_polygon in world coordinates
            // (already rotated + translated by cr.orientation_deg and cr.position).
            // SCPT IR stores footprint geometry (pads AND courtyard) in the local
            // footprint frame so geometry.rs can transform by any candidate placement.
            courtyard: world_to_local_polygon(
                &cr.courtyard_polygon,
                cr.position,
                cr.orientation_deg,
            ),
            silkscreen: vec![], // v1: not extracted from kicad_parser
        },
        value: cr.value.clone(),
        netclass_hint: Some(cr.attributes.join(",")).filter(|s| !s.is_empty()),
        footprint_name: Some(cr.footprint_name.clone()).filter(|s| !s.is_empty()),
    }
}

fn convert_pad(pr: &PinRecord) -> Pad {
    Pad {
        net_name: pr.net_name.clone(),
        shape: pad_shape_from_str(&pr.pad_shape),
        local_pos: Vec2(pr.local_position.x, pr.local_position.y),
        size: Some(Vec2(pr.size_mm.x, pr.size_mm.y)),
        drill: pr.drill_mm.map(|d| d.x), // v1: circular drill only
        layers: layers_from_pad_type(&pr.pad_type, &pr.pad_shape),
        electrical_proxy: pin_electrical_proxy(&pr.electrical_type),
        electrical_proxy_confidence: confidence_for(&pr.electrical_type),
        pin_number: Some(pr.pin_number.clone()).filter(|s| !s.is_empty()),
        pin_name: pr.pin_name.clone().filter(|s| !s.is_empty()),
    }
}

fn convert_net(
    nr: &NetRecord,
    pads_by_net_id: &HashMap<u32, Vec<PadRef>>,
    ref_des_to_idx: &HashMap<&str, usize>,
    pad_idx_by_pin_number: &HashMap<(usize, &str), usize>,
) -> Net {
    let pads: Vec<PadRef> = if let Some(direct) = pads_by_net_id.get(&nr.id) {
        direct.clone()
    } else {
        nr.member_pins
            .iter()
            .filter_map(|pr| {
                let &comp_idx = ref_des_to_idx.get(pr.ref_des.as_str())?;
                let key = (comp_idx, pr.pin_number.as_str());
                let &pad_idx = pad_idx_by_pin_number.get(&key)?;
                Some(PadRef(comp_idx, pad_idx))
            })
            .collect()
    };
    let (role, confidence) = net_role_from_category(&nr.category);
    Net {
        name: nr.name.clone(),
        pads,
        netclass: nr.net_class.clone(),
        role,
        role_confidence: confidence,
        diff_pair_id: nr.differential_pair_partner.clone(),
    }
}

// ---------------------------------------------------------------------------
// Enum / primitive mappers
// ---------------------------------------------------------------------------

fn polygon_from_points(pts: &[Point2D]) -> Polygon {
    Polygon {
        points: pts.iter().map(|p| Vec2(p.x, p.y)).collect(),
    }
}

/// Inverse-transform world-space courtyard points back into the component's
/// local footprint frame (undoing `kicad_parser::geometry::transform_local_to_world`,
/// which rotates by `-orientation_deg` in KiCad's y-down CCW convention).
fn world_to_local_polygon(pts: &[Point2D], pos: Point2D, orientation_deg: f64) -> Polygon {
    let rad = orientation_deg.to_radians();
    let c = rad.cos();
    let s = rad.sin();
    Polygon {
        points: pts
            .iter()
            .map(|p| {
                let dx = p.x - pos.x;
                let dy = p.y - pos.y;
                Vec2(dx * c - dy * s, dx * s + dy * c)
            })
            .collect(),
    }
}

fn rect_from_bbox(bb: &kicad_parser::BoundingBox) -> Rect {
    Rect {
        x: bb.min_x,
        y: bb.min_y,
        w: bb.max_x - bb.min_x,
        h: bb.max_y - bb.min_y,
    }
}

fn layer_set_from_keepout(kz: &KeepoutZoneRecord) -> LayerSet {
    let mut s = std::collections::BTreeSet::new();
    let low = kz.layer.to_ascii_lowercase();
    if low.contains("all") || low.contains('*') || low.contains("f&b") {
        s.insert(Layer("F_Cu".into()));
        s.insert(Layer("B_Cu".into()));
    } else {
        if low.contains("f.cu") || low.contains("front") || low.contains("top") {
            s.insert(Layer("F_Cu".into()));
        }
        if low.contains("b.cu") || low.contains("back") || low.contains("bot") {
            s.insert(Layer("B_Cu".into()));
        }
        if s.is_empty() {
            s.insert(Layer("F_Cu".into()));
            s.insert(Layer("B_Cu".into()));
        }
    }
    LayerSet(s)
}

fn pad_shape_from_str(s: &str) -> PadShape {
    match s.to_lowercase().as_str() {
        "circle" => PadShape::Circle,
        "rect" => PadShape::Rect,
        "oval" => PadShape::Oval,
        "roundrect" => PadShape::RoundedRect,
        _ => PadShape::RoundedRect, // v1: conservative default
    }
}

fn layers_from_pad_type(pad_type: &str, _pad_shape: &str) -> LayerSet {
    match pad_type {
        "smd" => {
            // SMD pads live on one copper layer; we don't have layer info on
            // the pad itself in v1 of kicad_parser's PinRecord, so default
            // to F_Cu. A future pass can thread the footprint's `layer` field
            // through to disambiguate.
            let mut s = std::collections::BTreeSet::new();
            s.insert(Layer("F_Cu".into()));
            LayerSet(s)
        }
        "thru_hole" | "np_thru_hole" => LayerSet::all_copper(),
        _ => LayerSet::all_copper(),
    }
}

fn pin_electrical_proxy(t: &ElectricalPinType) -> PinElectricalProxy {
    match t {
        ElectricalPinType::Passive => PinElectricalProxy::Passive,
        ElectricalPinType::Input => PinElectricalProxy::Input,
        ElectricalPinType::Output => PinElectricalProxy::Output,
        ElectricalPinType::Bidirectional => PinElectricalProxy::Bidirectional,
        ElectricalPinType::PowerIn => PinElectricalProxy::PowerIn,
        ElectricalPinType::PowerOut => PinElectricalProxy::PowerOut,
        ElectricalPinType::OpenCollector => PinElectricalProxy::OpenCollector,
        ElectricalPinType::OpenEmitter => PinElectricalProxy::OpenEmitter,
        ElectricalPinType::NoConnect => PinElectricalProxy::NotConnected,
        // TriState, Free, Unspecified, or any future variant → Unknown
        _ => PinElectricalProxy::Unknown,
    }
}

fn confidence_for(t: &ElectricalPinType) -> f64 {
    match t {
        // Specific types are high-confidence
        ElectricalPinType::Passive
        | ElectricalPinType::Input
        | ElectricalPinType::Output
        | ElectricalPinType::Bidirectional
        | ElectricalPinType::PowerIn
        | ElectricalPinType::PowerOut
        | ElectricalPinType::OpenCollector
        | ElectricalPinType::OpenEmitter
        | ElectricalPinType::NoConnect => 1.0,
        // Unspecified / free / tristate / any future variant → low confidence
        _ => 0.1,
    }
}

fn net_role_from_category(c: &NetCategory) -> (NetRole, f64) {
    match c {
        NetCategory::Power => (NetRole::Power, 1.0),
        NetCategory::Ground => (NetRole::Ground, 1.0),
        NetCategory::Signal => (NetRole::Signal, 0.5), // 0.5 because heuristic-derived
        NetCategory::NoConnect => (NetRole::Unknown, 1.0),
        // Any future variant → Unknown with low confidence
        _ => (NetRole::Unknown, 0.1),
    }
}

fn synthesize_netclasses(nets: &[NetRecord]) -> HashMap<String, Netclass> {
    let mut out: HashMap<String, Netclass> = HashMap::new();
    for n in nets {
        if n.net_class.is_empty() {
            continue;
        }
        out.entry(n.net_class.clone()).or_insert_with(|| Netclass {
            name: n.net_class.clone(),
            // Defaults: conservative for placement. Real values would come
            // from extending kicad_parser to surface (net_class ...) blocks.
            clearance: 0.15,
            trace_width: 0.25,
        });
    }
    out
}

fn collect_diff_pairs(nets: &[NetRecord]) -> Vec<String> {
    // Return one entry per unique diff pair, named by the "_P" side.
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for n in nets {
        if !n.is_differential_pair {
            continue;
        }
        // Canonical name: alphabetically first of (n.name, n.partner)
        if let Some(ref partner) = n.differential_pair_partner {
            let key = if n.name < *partner {
                format!("{}:{}", n.name, partner)
            } else {
                format!("{}:{}", partner, n.name)
            };
            if seen.insert(key.clone()) {
                out.push(key);
            }
        }
    }
    out
}

fn is_bottom_copper_layer(layer: &str, bottom_copper_layer: Option<&str>) -> bool {
    if layer.eq_ignore_ascii_case("B.Cu") || layer.eq_ignore_ascii_case("Back") {
        return true;
    }
    if let Some(bl) = bottom_copper_layer {
        if !bl.is_empty() && layer.eq_ignore_ascii_case(bl) {
            return true;
        }
    }
    false
}

fn points_aabb_area(pts: &[Point2D]) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in pts {
        if p.x < min_x { min_x = p.x; }
        if p.x > max_x { max_x = p.x; }
        if p.y < min_y { min_y = p.y; }
        if p.y > max_y { max_y = p.y; }
    }
    ((max_x - min_x).max(0.0)) * ((max_y - min_y).max(0.0))
}

fn build_placement_state(
    original_components: &[ComponentRecord],
    _scpt_components: &[Component],
    bottom_copper_layer: Option<&str>,
) -> PlacementState {
    let positions: Vec<Option<Placement>> = original_components
        .iter()
        .enumerate()
        .map(|(i, c)| {
            Some(Placement {
                component_idx: i,
                position: Vec2(c.position.x, c.position.y),
                rotation_deg: c.orientation_deg,
                bottom_layer: is_bottom_copper_layer(&c.layer, bottom_copper_layer),
            })
        })
        .collect();

    // Area-descending placement order, ties broken by ref_des ascending.
    // Use AABB area of courtyard points (NOT shoelace polygon area, which cancels
    // to ~0 on unordered fp_line segment pairs and previously scheduled large QFNs
    // like Blixten U4 dead last). Fall back to bounding_box area when courtyard is empty.
    let comp_area = |c: &ComponentRecord| -> f64 {
        let crtyd_aabb = points_aabb_area(&c.courtyard_polygon);
        if crtyd_aabb > 0.0 {
            crtyd_aabb
        } else {
            let w = (c.bounding_box.max_x - c.bounding_box.min_x).max(0.0);
            let h = (c.bounding_box.max_y - c.bounding_box.min_y).max(0.0);
            w * h
        }
    };
    let mut order: Vec<usize> = (0..original_components.len()).collect();
    order.sort_by(|&a, &b| {
        let area_a = comp_area(&original_components[a]);
        let area_b = comp_area(&original_components[b]);
        area_b
            .partial_cmp(&area_a)
            .unwrap()
            .then_with(|| original_components[a].ref_des.cmp(&original_components[b].ref_des))
    });

    PlacementState {
        positions,
        placement_order: order,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use kicad_parser::parse_pcb_to_output;

    const MINIMAL_PCB: &str = r#"
(kicad_pcb (version 20240101) (generator pcbnew)
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (net 0 "")
  (net 1 "VCC")
  (net 2 "GND")
  (net 3 "SIG")
  (footprint "Resistor_SMD:R_0805"
    (layer "F.Cu")
    (at 10.0 20.0 90)
    (property "Reference" "R1")
    (property "Value" "10k")
    (pad "1" smd rect (at -1.0 0) (size 1.0 1.2) (net 1 "VCC") (layers "F.Cu" "F.Paste" "F.Mask"))
    (pad "2" smd rect (at 1.0 0) (size 1.0 1.2) (net 3 "SIG") (layers "F.Cu" "F.Paste" "F.Mask"))
  )
  (footprint "Capacitor_SMD:C_0805"
    (layer "F.Cu")
    (at 15.0 20.0 0)
    (property "Reference" "C1")
    (property "Value" "100nF")
    (pad "1" smd rect (at -0.5 0) (size 0.8 1.0) (net 1 "VCC") (layers "F.Cu" "F.Paste" "F.Mask"))
    (pad "2" smd rect (at 0.5 0) (size 0.8 1.0) (net 2 "GND") (layers "F.Cu" "F.Paste" "F.Mask"))
  )
  (gr_rect (start 0 0) (end 100 100) (layer "Edge.Cuts") (width 0.05))
)
"#;

    fn parsed() -> PcbDesign {
        let bo = parse_pcb_to_output(MINIMAL_PCB, "test.kicad_pcb", None, None).unwrap();
        board_output_to_pcb_design(bo)
    }

    #[test]
    fn test_adapter_produces_components() {
        let d = parsed();
        assert_eq!(d.components.len(), 2);
        assert_eq!(d.components[0].ref_des, "R1");
        assert_eq!(d.components[1].ref_des, "C1");
        assert_eq!(d.components[0].value, "10k");
    }

    #[test]
    fn test_adapter_produces_nets_with_pad_refs() {
        let d = parsed();
        // VCC net: R1 pad 1 + C1 pad 1
        let vcc = d.nets.iter().find(|n| n.name == "VCC").unwrap();
        assert_eq!(vcc.pads.len(), 2);
        assert_eq!(vcc.role, NetRole::Power);
        assert_eq!(vcc.role_confidence, 1.0);
    }

    #[test]
    fn test_adapter_maps_pad_shapes() {
        let d = parsed();
        assert_eq!(d.components[0].footprint.pads[0].shape, PadShape::Rect);
    }

    #[test]
    fn test_adapter_placement_state() {
        let d = parsed();
        assert_eq!(d.placement.positions.len(), 2);
        assert!(d.placement.positions[0].is_some());
        let p = d.placement.positions[0].unwrap();
        assert!((p.position.0 - 10.0).abs() < 1e-9);
        assert!((p.position.1 - 20.0).abs() < 1e-9);
        assert!((p.rotation_deg - 90.0).abs() < 1e-9);
        assert!(!p.bottom_layer);
    }

    #[test]
    fn test_adapter_placement_order_area_descending() {
        let d = parsed();
        // Both components have similar courtyard areas (kicad_parser computes
        // these from pads+bbox); the order should be deterministic.
        assert_eq!(d.placement.placement_order.len(), 2);
    }

    #[test]
    fn test_adapter_ground_role() {
        let d = parsed();
        let gnd = d.nets.iter().find(|n| n.name == "GND").unwrap();
        assert_eq!(gnd.role, NetRole::Ground);
    }

    #[test]
    fn test_adapter_netclasses_synthesized() {
        let d = parsed();
        // At least one netclass should exist (from any net with a class name)
        assert!(!d.netclasses.is_empty());
    }

    #[test]
    fn test_adapter_localizes_courtyard_and_same_pos_gives_positive_clearance() {
        // Two footprints at distant expert positions with rotated F.CrtYd graphics.
        const PCB_WITH_CRTYD: &str = r#"
(kicad_pcb (version 20240101) (generator pcbnew)
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (net 0 "")
  (net 1 "N1")
  (footprint "Resistor_SMD:R_0805"
    (layer "F.Cu")
    (at 50.0 80.0 90)
    (property "Reference" "R1")
    (property "Value" "10k")
    (fp_line (start -2.0 -1.0) (end 2.0 -1.0) (layer "F.CrtYd") (width 0.05))
    (fp_line (start 2.0 -1.0) (end 2.0 1.0) (layer "F.CrtYd") (width 0.05))
    (fp_line (start 2.0 1.0) (end -2.0 1.0) (layer "F.CrtYd") (width 0.05))
    (fp_line (start -2.0 1.0) (end -2.0 -1.0) (layer "F.CrtYd") (width 0.05))
    (pad "1" smd rect (at -1.0 0) (size 1.0 1.2) (net 1 "N1") (layers "F.Cu"))
  )
  (footprint "Resistor_SMD:R_0805"
    (layer "F.Cu")
    (at 10.0 20.0 0)
    (property "Reference" "R2")
    (property "Value" "10k")
    (fp_line (start -2.0 -1.0) (end 2.0 -1.0) (layer "F.CrtYd") (width 0.05))
    (fp_line (start 2.0 -1.0) (end 2.0 1.0) (layer "F.CrtYd") (width 0.05))
    (fp_line (start 2.0 1.0) (end -2.0 1.0) (layer "F.CrtYd") (width 0.05))
    (fp_line (start -2.0 1.0) (end -2.0 -1.0) (layer "F.CrtYd") (width 0.05))
    (pad "1" smd rect (at -1.0 0) (size 1.0 1.2) (net 1 "N1") (layers "F.Cu"))
  )
  (gr_rect (start 0 0) (end 100 100) (layer "Edge.Cuts") (width 0.05))
)
"#;
        let bo = parse_pcb_to_output(PCB_WITH_CRTYD, "crtyd.kicad_pcb", None, None).unwrap();
        let mut d = board_output_to_pcb_design(bo);

        // Courtyards must be in local coordinates (centered near 0,0, NOT at 50,80).
        for c in &d.components {
            assert!(!c.footprint.courtyard.points.is_empty());
            for pt in &c.footprint.courtyard.points {
                assert!(
                    pt.0.abs() <= 2.01 && pt.1.abs() <= 1.01,
                    "courtyard point not in local frame for {}: ({}, {})",
                    c.ref_des, pt.0, pt.1
                );
            }
        }

        // At expert positions (50, 80) and (10, 20): zero overlap.
        assert_eq!(crate::geometry::clearance_cost(&d, 0.2), 0.0);

        // Move both components to the exact same point (30, 30) at 0 deg:
        // must produce positive overlap (4 x 2 = 8.0 mm^2 at min_spacing=0).
        d.placement.positions[0] = Some(Placement {
            component_idx: 0,
            position: Vec2(30.0, 30.0),
            rotation_deg: 0.0,
            bottom_layer: false,
        });
        d.placement.positions[1] = Some(Placement {
            component_idx: 1,
            position: Vec2(30.0, 30.0),
            rotation_deg: 0.0,
            bottom_layer: false,
        });
        let overlap = crate::geometry::clearance_cost(&d, 0.0);
        assert!(
            (overlap - 8.0).abs() < 1e-6,
            "two 4x2 parts at the exact same point must give overlap 8.0 mm^2, got {overlap}"
        );
    }

    #[test]
    fn test_adapter_custom_bottom_layer_31_and_unordered_fp_line_aabb_order() {
        // Layer 31 has a custom name ("BOT_L12.Sig"), and U_BIG has 4 unordered
        // fp_line courtyard segments whose shoelace polygon area cancels to ~0.
        const PCB_CUSTOM: &str = r#"
(kicad_pcb (version 20240101) (generator pcbnew)
  (layers
    (0 TOP_L1.Sig mixed)
    (31 BOT_L12.Sig mixed hide)
  )
  (net 1 "N1")
  (module Small:R_0402 (layer BOT_L12.Sig) (at 10 10 0)
    (fp_text reference R_SMALL (at 0 0) (layer F.SilkS))
    (fp_line (start -0.5 -0.5) (end 0.5 -0.5) (layer F.CrtYd) (width 0.05))
    (fp_line (start 0.5 -0.5) (end 0.5 0.5) (layer F.CrtYd) (width 0.05))
    (fp_line (start 0.5 0.5) (end -0.5 0.5) (layer F.CrtYd) (width 0.05))
    (fp_line (start -0.5 0.5) (end -0.5 -0.5) (layer F.CrtYd) (width 0.05))
    (pad 1 smd rect (at -0.3 0) (size 0.4 0.4) (net 1 "N1"))
  )
  (module Big:QFN_32 (layer TOP_L1.Sig) (at 30 30 0)
    (fp_text reference U_BIG (at 0 0) (layer F.SilkS))
    (fp_line (start -3 -3) (end -3 3) (layer F.CrtYd) (width 0.05))
    (fp_line (start 3 -3) (end 3 3) (layer F.CrtYd) (width 0.05))
    (fp_line (start -3 -3) (end 3 -3) (layer F.CrtYd) (width 0.05))
    (fp_line (start -3 3) (end 3 3) (layer F.CrtYd) (width 0.05))
    (pad 1 smd rect (at -2.5 0) (size 0.5 0.5) (net 1 "N1"))
    (pad 2 smd rect (at 2.5 0) (size 0.5 0.5) (net 1 "N1"))
  )
  (gr_rect (start 0 0) (end 100 100) (layer "Edge.Cuts") (width 0.05))
)
"#;
        let bo = parse_pcb_to_output(PCB_CUSTOM, "custom.kicad_pcb", None, None).unwrap();
        let d = board_output_to_pcb_design(bo);
        assert_eq!(d.components.len(), 2);
        // R_SMALL (idx 0) is on layer 31 (BOT_L12.Sig) -> bottom_layer = true
        assert!(d.placement.positions[0].unwrap().bottom_layer);
        // U_BIG (idx 1) is on layer 0 (TOP_L1.Sig) -> bottom_layer = false
        assert!(!d.placement.positions[1].unwrap().bottom_layer);
        // U_BIG (6x6 = 36 mm^2) MUST be placed before R_SMALL (1x1 = 1 mm^2)
        // despite unordered fp_line courtyard segments.
        assert_eq!(d.placement.placement_order, vec![1, 0]);
    }

    #[test]
    fn test_unquoted_numeric_pad_numbers_preserve_distinct_pad_indices() {
        // KiCad 4/5 files emit unquoted integer pad numbers: `(pad 1 smd ...)`, `(pad 2 smd ...)`.
        // Previously `get_string_arg(0)` returned "" for numeric tokens and collapsed every
        // net reference to the component's last pad index.
        const KICAD5_PCB: &str = r#"
(kicad_pcb (version 20171130) (host pcbnew)
  (layers
    (0 F.Cu signal)
    (31 B.Cu signal)
  )
  (net 0 "")
  (net 1 N_A)
  (net 2 N_B)
  (module Resistors_SMD:R_0603 (layer F.Cu) (at 10 10 0)
    (fp_text reference R1 (at 0 0) (layer F.SilkS))
    (fp_text value 100 (at 0 1) (layer F.Fab))
    (pad 1 smd rect (at -1 0) (size 0.8 0.8) (layers F.Cu F.Paste F.Mask) (net 1 N_A))
    (pad 2 smd rect (at 1 0) (size 0.8 0.8) (layers F.Cu F.Paste F.Mask) (net 2 N_B))
  )
  (module Resistors_SMD:R_0603 (layer F.Cu) (at 20 10 0)
    (fp_text reference R2 (at 0 0) (layer F.SilkS))
    (fp_text value 220 (at 0 1) (layer F.Fab))
    (pad 1 smd rect (at -1 0) (size 0.8 0.8) (layers F.Cu F.Paste F.Mask) (net 1 N_A))
    (pad 2 smd rect (at 1 0) (size 0.8 0.8) (layers F.Cu F.Paste F.Mask) (net 2 N_B))
  )
  (gr_line (start 0 0) (end 30 0) (layer Edge.Cuts) (width 0.1))
  (gr_line (start 30 0) (end 30 20) (layer Edge.Cuts) (width 0.1))
  (gr_line (start 30 20) (end 0 20) (layer Edge.Cuts) (width 0.1))
  (gr_line (start 0 20) (end 0 0) (layer Edge.Cuts) (width 0.1))
)
"#;
        let bo = parse_pcb_to_output(KICAD5_PCB, "kicad5.kicad_pcb", None, None).unwrap();
        assert_eq!(bo.components[0].pins[0].pin_number, "1");
        assert_eq!(bo.components[0].pins[1].pin_number, "2");
        assert_eq!(bo.components[0].value, "100");
        let d = board_output_to_pcb_design(bo);
        let na = d.nets.iter().find(|n| n.name == "N_A").unwrap();
        let nb = d.nets.iter().find(|n| n.name == "N_B").unwrap();
        assert_eq!(na.pads, vec![PadRef(0, 0), PadRef(1, 0)]);
        assert_eq!(nb.pads, vec![PadRef(0, 1), PadRef(1, 1)]);
    }
}
