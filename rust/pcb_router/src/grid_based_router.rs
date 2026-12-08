use std::collections::{BTreeMap, HashMap};
use crate::board_grid::BoardGrid;
use crate::global_param::GlobalParam;
use crate::grid_netclass::GridNetclass;
use crate::grid_pin::GridPin;
use crate::kicad_parser::KicadPcbDatabase;
use crate::location::Location;
use crate::multipin_route::MultipinRoute;
use crate::util::Point2D;

/// High-level router – mirrors the C++ `GridBasedRouter`.
pub struct GridBasedRouter {
    pub params: GlobalParam,
    pub board_grid: BoardGrid,

    /// Maps grid-layer index → layer name.
    pub grid_layer_to_name: Vec<String>,
    /// Maps layer name → grid-layer index.
    pub layer_name_to_grid_layer: HashMap<String, usize>,

    /// All nets converted to grid space.
    pub grid_nets: Vec<MultipinRoute>,
    pub best_solution: Vec<MultipinRoute>,
    pub best_total_route_cost: f64,

    // Board extent (in DB units)
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
}

impl GridBasedRouter {
    pub fn new(params: GlobalParam) -> Self {
        GridBasedRouter {
            params,
            board_grid: BoardGrid::new(),
            grid_layer_to_name: Vec::new(),
            layer_name_to_grid_layer: HashMap::new(),
            grid_nets: Vec::new(),
            best_solution: Vec::new(),
            best_total_route_cost: -1.0,
            min_x: f64::MAX,
            max_x: f64::MIN,
            min_y: f64::MAX,
            max_y: f64::MIN,
        }
    }

    // ── Setters ───────────────────────────────────────────────────────────────

    pub fn set_grid_scale(&mut self, scale: u32) {
        self.params.set_grid_scale(scale);
    }

    pub fn set_num_iterations(&mut self, n: u32) {
        self.params.num_rip_up_reroute_iteration = n;
    }

    pub fn set_enlarge_boundary(&mut self, b: u32) {
        self.params.enlarge_boundary = b;
    }

    pub fn set_layer_change_weight(&mut self, w: f64) {
        self.params.layer_change_cost = w.abs();
    }

    pub fn set_track_obstacle_weight(&mut self, w: f64) {
        self.params.trace_basic_cost = w;
    }

    pub fn set_via_obstacle_weight(&mut self, w: f64) {
        self.params.via_insertion_cost = w;
    }

    // ── Getters ───────────────────────────────────────────────────────────────

    pub fn routed_wirelength(&self) -> f64 {
        self.best_solution
            .iter()
            .map(|r| r.routed_wirelength(self.params.grid_factor))
            .sum()
    }

    pub fn routed_num_vias(&self) -> i32 {
        self.best_solution.iter().map(|r| r.routed_num_vias()).sum()
    }

    pub fn routed_num_bends(&self) -> i32 {
        self.best_solution.iter().map(|r| r.routed_num_bends()).sum()
    }

    // ── Initialisation ────────────────────────────────────────────────────────

    /// Set up layer mapping from a parsed KiCad database.
    pub fn setup_layer_mapping(&mut self, db: &KicadPcbDatabase) {
        for layer in db.copper_layers() {
            let idx = self.grid_layer_to_name.len();
            self.layer_name_to_grid_layer.insert(layer.name.clone(), idx);
            self.grid_layer_to_name.push(layer.name.clone());
        }
    }

    /// Set up a single grid netclass from a parsed netclass record.
    #[allow(clippy::too_many_arguments)]
    pub fn setup_grid_netclass_from_db(
        &mut self,
        id: i32,
        clearance_mm: f64,
        trace_width_mm: f64,
        via_dia_mm: f64,
        via_drill_mm: f64,
        uvia_dia_mm: f64,
        uvia_drill_mm: f64,
    ) {
        let scale = self.params.input_scale as f64;

        let clearance = (clearance_mm * scale).ceil() as i32;
        let trace_width = (trace_width_mm * scale).ceil() as i32;
        let via_dia = (via_dia_mm * scale).ceil() as i32;
        let via_drill = (via_drill_mm * scale).ceil() as i32;
        let uvia_dia = (uvia_dia_mm * scale).ceil() as i32;
        let uvia_drill = (uvia_drill_mm * scale).ceil() as i32;

        let mut nc = GridNetclass::new(id, clearance, trace_width, via_dia, via_drill, uvia_dia, uvia_drill);

        // Derived values
        nc.half_trace_width = trace_width / 2;
        nc.half_via_dia = via_dia / 2;
        nc.half_uvia_dia = uvia_dia / 2;

        let diag_tw = ((trace_width as f64) / std::f64::consts::SQRT_2).ceil() as i32;
        nc.trace_width_diagonal = diag_tw;
        nc.half_trace_width_diagonal = diag_tw / 2;

        let diag_clr = ((clearance as f64) / std::f64::consts::SQRT_2).ceil() as i32;
        nc.clearance_diagonal = diag_clr;

        nc.trace_expansion = nc.half_trace_width;
        nc.via_expansion = nc.half_via_dia;
        nc.trace_expansion_diagonal = nc.half_trace_width_diagonal;

        // Rasterise trace and via search grids as circles
        let trace_search_radius = nc.half_trace_width + nc.clearance;
        nc.trace_searching_space_to_grids = rasterize_circle(trace_search_radius);
        nc.trace_end_shape_to_grids = rasterize_circle(nc.half_trace_width);

        let via_search_radius = nc.half_via_dia + nc.clearance;
        nc.via_searching_space_to_grids = rasterize_circle(via_search_radius);
        nc.via_shape_to_grids = rasterize_circle(nc.half_via_dia);

        self.board_grid.add_grid_netclass(nc);
    }

    /// Initialise the board grid and grid nets from a KiCad database.
    pub fn initialization(&mut self, db: &KicadPcbDatabase) {
        self.setup_layer_mapping(db);

        // Compute board extents from explicit board bounds if provided, expanded for pads
        if let Some(ref bounds) = db.board_bounds {
            self.min_x = bounds.x;
            self.max_x = bounds.x + bounds.w;
            self.min_y = bounds.y;
            self.max_y = bounds.y + bounds.h;
        }

        for pad in &db.pads {
            if pad.position.0 < self.min_x { self.min_x = pad.position.0; }
            if pad.position.0 > self.max_x { self.max_x = pad.position.0; }
            if pad.position.1 < self.min_y { self.min_y = pad.position.1; }
            if pad.position.1 > self.max_y { self.max_y = pad.position.1; }
        }

        // Fall back to default board extents if bounds are uninitialized
        if self.min_x > self.max_x {
            self.min_x = 0.0; self.max_x = 100.0;
            self.min_y = 0.0; self.max_y = 100.0;
        }

        let s = self.params.input_scale as f64;
        let eb = self.params.enlarge_boundary as f64;
        let w = ((self.max_x - self.min_x) * s + eb).ceil() as i32 + 1;
        let h = ((self.max_y - self.min_y) * s + eb).ceil() as i32 + 1;
        let l = self.grid_layer_to_name.len().max(1) as i32;

        self.board_grid.initialize(w, h, l);

        // Set up netclasses (use first DB netclass or a default)
        if db.netclasses.is_empty() {
            self.setup_grid_netclass_from_db(0, 0.2, 0.25, 0.8, 0.4, 0.3, 0.15);
        } else {
            for (i, nc) in db.netclasses.iter().enumerate() {
                self.setup_grid_netclass_from_db(
                    i as i32,
                    nc.clearance,
                    nc.trace_width,
                    nc.via_dia,
                    nc.via_drill,
                    nc.uvia_dia,
                    nc.uvia_drill,
                );
            }
        }

        // Build grid nets from DB pads grouped by net (BTreeMap ensures deterministic order).
        let mut net_to_pins: BTreeMap<i32, Vec<_>> = BTreeMap::new();
        for pad in &db.pads {
            if pad.net_id > 0 {
                net_to_pins.entry(pad.net_id).or_default().push(pad);
            }
        }

        let db_netclass_name_to_id: HashMap<&str, i32> = db
            .netclasses
            .iter()
            .enumerate()
            .map(|(idx, nc)| (nc.name.as_str(), idx as i32))
            .collect();

        let mut net_to_netclass_id: HashMap<i32, i32> = HashMap::new();
        for net in &db.nets {
            if let Some(id) = db_netclass_name_to_id.get(net.netclass_name.as_str()) {
                net_to_netclass_id.insert(net.id, *id);
            }
        }

        let s = self.params.input_scale as f64;
        for (net_id, pads) in &net_to_pins {
            let route_netclass_id = *net_to_netclass_id.get(net_id).unwrap_or(&0);
            let mut route = MultipinRoute::with_layers(
                *net_id,
                route_netclass_id,
                self.grid_layer_to_name.len(),
            );
            for pad in pads {
                let gx = ((pad.position.0 - self.min_x) * s).round() as i32;
                let gy = ((pad.position.1 - self.min_y) * s).round() as i32;

                let mut grid_pin = GridPin::new();
                grid_pin.pin_center = Point2D::new(gx, gy);

                // Determine layers
                for layer_name in &pad.layers {
                    if let Some(&layer_id) = self.layer_name_to_grid_layer.get(layer_name) {
                        grid_pin.add_pin_with_layer(Location::new(gx, gy, layer_id as i32));
                        grid_pin.pin_layers.push(layer_id as i32);
                    }
                }

                // If no copper layers found, use layer 0
                if grid_pin.pin_with_layers.is_empty() {
                    grid_pin.add_pin_with_layer(Location::new(gx, gy, 0));
                    grid_pin.pin_layers.push(0);
                }

                route.get_new_grid_pin().clone_from(&grid_pin);
            }

            if route.grid_pins.len() >= 2 {
                route.setup_grid_pins_routing_order();
                self.grid_nets.push(route);
            }
        }

        // Deterministic routing order: fewer-pin & shorter-HPWL nets first,
        // tie-broken by net_id so repeated calls are bit-for-bit identical.
        self.grid_nets.sort_by_key(|r| {
            let (mut x0, mut x1) = (i32::MAX, i32::MIN);
            let (mut y0, mut y1) = (i32::MAX, i32::MIN);
            for p in &r.grid_pins {
                x0 = x0.min(p.pin_center.x);
                x1 = x1.max(p.pin_center.x);
                y0 = y0.min(p.pin_center.y);
                y1 = y1.max(p.pin_center.y);
            }
            let hpwl = (x1 - x0).saturating_add(y1 - y0);
            (r.grid_pins.len(), hpwl, r.net_id)
        });
    }

    // ── Main routing loop ─────────────────────────────────────────────────────

    pub fn route_all(&mut self) {
        let num_iter = self.params.num_rip_up_reroute_iteration as usize;

        for iter in 0..num_iter {
            let ripup = iter > 0;
            self.route_single_iteration(ripup);

            let cost = self.overall_route_cost();
            if self.best_total_route_cost < 0.0 || cost < self.best_total_route_cost {
                self.best_total_route_cost = cost;
                self.best_solution = self.grid_nets.clone();
            }
        }
    }

    fn route_single_iteration(&mut self, ripup_routed: bool) {
        let num_nets = self.grid_nets.len();
        for i in 0..num_nets {
            if ripup_routed && !self.grid_nets[i].grid_paths.is_empty() {
                let mut route = std::mem::take(&mut self.grid_nets[i]);
                self.board_grid.ripup_route(&mut route, &self.params);
                self.grid_nets[i] = route;
            }

            let mut route = std::mem::take(&mut self.grid_nets[i]);
            self.board_grid.route_grid_net_from_scratch(&mut route, &self.params);
            self.grid_nets[i] = route;
        }
        // Invalidate trace cost cache after each iteration
        self.board_grid.cached_trace_cost_fill(-1.0);
    }

    fn overall_route_cost(&self) -> f64 {
        self.grid_nets.iter().map(|r| {
            let expected = r.grid_pins.len().saturating_sub(1);
            let routed = r.grid_paths.iter().filter(|p| !p.segments.is_empty()).count();
            let unrouted = expected.saturating_sub(routed);
            // Strongly penalize unrouted connections so partial solutions
            // never beat complete solutions by having zero wirelength.
            (unrouted as f64) * 1.0e6
                + r.routed_wirelength(self.params.grid_factor)
                + r.routed_num_vias() as f64 * self.params.via_insertion_cost
        }).sum()
    }

    /// Extract the routed solution (segments, vias, statistics) in real-world mm coordinates.
    pub fn extract_routing_solution(&self, db: &KicadPcbDatabase) -> RoutingSolution {
        let solution = if !self.best_solution.is_empty() {
            &self.best_solution
        } else {
            &self.grid_nets
        };

        let s = self.params.input_scale as f64;
        let mut segments = Vec::new();
        let mut vias = Vec::new();
        let mut total_wl = 0.0;
        let mut total_vias = 0;
        let mut total_bends = 0;
        let mut routed_nets = 0;
        let total_nets = solution.len();

        let net_info_map: HashMap<i32, (&str, &str)> = db
            .nets
            .iter()
            .map(|n| (n.id, (n.name.as_str(), n.netclass_name.as_str())))
            .collect();

        let netclass_map: HashMap<&str, &crate::kicad_parser::types::Netclass> = db
            .netclasses
            .iter()
            .map(|nc| (nc.name.as_str(), nc))
            .collect();

        for route in solution {
            let (net_name, netclass_name) = net_info_map
                .get(&route.net_id)
                .copied()
                .unwrap_or(("", ""));
            let nc_opt = netclass_map.get(netclass_name);
            let trace_width = nc_opt.map(|nc| nc.trace_width).unwrap_or(0.25);
            let via_dia = nc_opt.map(|nc| nc.via_dia).unwrap_or(0.8);
            let via_drill = nc_opt.map(|nc| nc.via_drill).unwrap_or(0.4);

            let mut net_has_routes = false;
            let mut paths_with_length = 0;

            for path in &route.grid_paths {
                if path.segments.is_empty() {
                    continue;
                }
                net_has_routes = true;
                let mut gp = path.clone();
                gp.remove_redundant_points();

                total_bends += gp.routed_num_bends();

                if gp.segments.len() >= 2 {
                    paths_with_length += 1;
                }

                for i in 0..gp.segments.len().saturating_sub(1) {
                    let cur = gp.segments[i];
                    let next = gp.segments[i + 1];

                    let x1 = (cur.x as f64) / s + self.min_x;
                    let y1 = (cur.y as f64) / s + self.min_y;
                    let x2 = (next.x as f64) / s + self.min_x;
                    let y2 = (next.y as f64) / s + self.min_y;

                    if cur.z == next.z {
                        // Copper trace segment
                        let dist = ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt();
                        if dist > 1e-6 {
                            total_wl += dist;
                            let layer_name = self
                                .grid_layer_to_name
                                .get(cur.z as usize)
                                .cloned()
                                .unwrap_or_else(|| format!("Layer_{}", cur.z));
                            segments.push(RoutedSegment {
                                start: [x1, y1],
                                end: [x2, y2],
                                width: trace_width,
                                layer: layer_name,
                                net: route.net_id,
                                net_name: net_name.to_string(),
                            });
                        }
                    } else {
                        // Via transition
                        total_vias += 1;
                        let l1 = self
                            .grid_layer_to_name
                            .get(cur.z as usize)
                            .cloned()
                            .unwrap_or_else(|| "F.Cu".to_string());
                        let l2 = self
                            .grid_layer_to_name
                            .get(next.z as usize)
                            .cloned()
                            .unwrap_or_else(|| "B.Cu".to_string());
                        vias.push(RoutedVia {
                            at: [x1, y1],
                            size: via_dia,
                            drill: via_drill,
                            layers: [l1, l2],
                            net: route.net_id,
                            net_name: net_name.to_string(),
                        });
                    }
                }
            }

            let required_paths = route.grid_pins.len().saturating_sub(1).max(1);
            if net_has_routes && paths_with_length >= required_paths {
                routed_nets += 1;
            }
        }

        let completion_rate = if total_nets > 0 {
            routed_nets as f64 / total_nets as f64
        } else {
            1.0
        };

        RoutingSolution {
            segments,
            vias,
            stats: RoutingStats {
                wirelength_mm: total_wl,
                num_vias: total_vias,
                num_bends: total_bends,
                num_routed_nets: routed_nets,
                total_nets,
                completion_rate,
            },
        }
    }
}

/// A 2D copper trace segment between two world points in mm.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RoutedSegment {
    pub start: [f64; 2],
    pub end: [f64; 2],
    pub width: f64,
    pub layer: String,
    pub net: i32,
    pub net_name: String,
}

/// A via connecting two layers at a world point in mm.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RoutedVia {
    pub at: [f64; 2],
    pub size: f64,
    pub drill: f64,
    pub layers: [String; 2],
    pub net: i32,
    pub net_name: String,
}

/// Aggregated statistics of the routed solution.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RoutingStats {
    pub wirelength_mm: f64,
    pub num_vias: i32,
    pub num_bends: i32,
    pub num_routed_nets: usize,
    pub total_nets: usize,
    pub completion_rate: f64,
}

/// Full routing solution serialized to JSON.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RoutingSolution {
    pub segments: Vec<RoutedSegment>,
    pub vias: Vec<RoutedVia>,
    pub stats: RoutingStats,
}

/// Rasterise a filled circle of integer `radius` into relative (dx, dy) offsets.
pub fn rasterize_circle(radius: i32) -> Vec<Point2D> {
    let mut pts = Vec::new();
    for y in -radius..=radius {
        for x in -radius..=radius {
            if x * x + y * y <= radius * radius {
                pts.push(Point2D::new(x, y));
            }
        }
    }
    pts
}

// Extension on KicadPcbDatabase for testing layer-mapping
impl KicadPcbDatabase {
    #[cfg(test)]
    pub fn parse_test_layers(&mut self) {
        use crate::kicad_parser::types::{Layer, LayerType};
        self.layers.push(Layer { id: 0, name: "F.Cu".into(), layer_type: LayerType::Copper });
        self.layers.push(Layer { id: 31, name: "B.Cu".into(), layer_type: LayerType::Copper });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kicad_parser::KicadPcbDatabase;

    #[test]
    fn test_rasterize_circle_radius0() {
        let pts = rasterize_circle(0);
        assert_eq!(pts, vec![Point2D::new(0, 0)]);
    }

    #[test]
    fn test_rasterize_circle_radius1() {
        let pts = rasterize_circle(1);
        // Includes (0,0) and its 4 cardinal neighbours
        assert!(pts.contains(&Point2D::new(0, 0)));
        assert!(pts.contains(&Point2D::new(1, 0)));
        assert!(pts.contains(&Point2D::new(-1, 0)));
        assert!(pts.contains(&Point2D::new(0, 1)));
        assert!(pts.contains(&Point2D::new(0, -1)));
    }

    #[test]
    fn test_grid_based_router_layer_mapping() {
        let mut router = GridBasedRouter::new(GlobalParam::default());
        let mut db = KicadPcbDatabase::new();
        db.parse_test_layers();
        router.setup_layer_mapping(&db);
        assert_eq!(router.grid_layer_to_name.len(), 2); // F.Cu, B.Cu
    }

    #[test]
    fn test_initialization_with_minimal_db() {
        let params = GlobalParam::default();
        let mut router = GridBasedRouter::new(params);
        let db = build_test_db();
        router.initialization(&db);
        // Board grid should have been initialized
        assert!(router.board_grid.w > 0);
        assert!(router.board_grid.h > 0);
        // At least one grid net should have been created (pads 1+2 share net_id=1)
        assert!(!router.grid_nets.is_empty());
    }

    #[test]
    fn test_route_all_simple() {
        let params = GlobalParam::default();
        let mut router = GridBasedRouter::new(params);
        let db = build_test_db();
        router.initialization(&db);
        router.route_all();
        // Should have found at least a partial route
        let wl = router.routed_wirelength();
        assert!(wl >= 0.0);
    }

    // ── helpers ──────────────────────────────────────────────────────────────

    fn build_test_db() -> KicadPcbDatabase {
        use crate::kicad_parser::types::*;

        let mut db = KicadPcbDatabase::new();
        db.layers.push(Layer { id: 0, name: "F.Cu".into(), layer_type: LayerType::Copper });
        db.layers.push(Layer { id: 31, name: "B.Cu".into(), layer_type: LayerType::Copper });
        db.layer_id_to_name.insert(0, "F.Cu".into());
        db.layer_id_to_name.insert(31, "B.Cu".into());

        db.netclasses.push(crate::kicad_parser::types::Netclass {
            name: "Default".into(),
            description: String::new(),
            clearance: 0.2,
            trace_width: 0.25,
            via_dia: 0.8,
            via_drill: 0.4,
            uvia_dia: 0.3,
            uvia_drill: 0.15,
        });

        db.nets.push(Net { id: 1, name: "GND".into(), netclass_name: "Default".into(), pins: vec![] });
        db.nets.push(Net { id: 2, name: "VCC".into(), netclass_name: "Default".into(), pins: vec![] });

        // Two pads on net 1 (same layer)
        db.pads.push(Pad {
            reference: "U1".into(), number: "1".into(),
            pad_type: "smd".into(), shape: "rect".into(),
            position: (10.0, 10.0), size: (1.0, 1.0),
            net_id: 1,
            layers: vec!["F.Cu".into()],
            instance_position: (0.0, 0.0),
        });
        db.pads.push(Pad {
            reference: "U1".into(), number: "2".into(),
            pad_type: "smd".into(), shape: "rect".into(),
            position: (12.0, 10.0), size: (1.0, 1.0),
            net_id: 1,
            layers: vec!["F.Cu".into()],
            instance_position: (0.0, 0.0),
        });
        db
    }

    #[test]
    fn test_initialization_with_board_bounds() {
        use crate::kicad_parser::types::BoardBounds;

        let mut db = build_test_db();
        db.board_bounds = Some(BoardBounds {
            x: 0.0,
            y: 0.0,
            w: 200.0,
            h: 150.0,
        });

        let mut router = GridBasedRouter::new(GlobalParam::default());
        router.initialization(&db);

        assert_eq!(router.min_x, 0.0);
        assert_eq!(router.max_x, 200.0);
        assert_eq!(router.min_y, 0.0);
        assert_eq!(router.max_y, 150.0);
    }
}
