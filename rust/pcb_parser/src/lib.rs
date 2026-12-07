use pyo3::prelude::*;

pub mod geometry;
pub mod ir;

/// Load a KiCad `.kicad_pcb` file and return SCPT's canonical `PcbDesign` as
/// a JSON string. If a sibling `.kicad_sch` file exists (or `sch_path` is
/// supplied), schematic pin types and names are automatically merged in.
#[pyfunction]
#[pyo3(signature = (path, sch_path=None))]
fn load_kicad_pcb(path: &str, sch_path: Option<&str>) -> PyResult<String> {
    let src = std::fs::read_to_string(path)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{path}: {e}")))?;
    let inferred_sch = if sch_path.is_none() {
        let p = std::path::Path::new(path).with_extension("kicad_sch");
        if p.is_file() {
            Some(p.to_string_lossy().into_owned())
        } else {
            None
        }
    } else {
        None
    };
    let eff_sch_path = sch_path.or(inferred_sch.as_deref());
    let sch_content = eff_sch_path.and_then(|sp| std::fs::read_to_string(sp).ok());
    let bo = kicad_parser::parse_pcb_to_output(
        &src,
        path,
        sch_content.as_deref(),
        eff_sch_path,
    )
    .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("parse error: {e}")))?;
    let design = ir::adapter::board_output_to_pcb_design(bo);
    design
        .to_json()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("json: {e}")))
}

/// HPWL over all nets of a design. `design_json` is the JSON output of
/// `load_kicad_pcb`.
#[pyfunction]
fn hpwl(design_json: &str) -> PyResult<f64> {
    let d = deserialize_design(design_json)?;
    Ok(geometry::hpwl(&d))
}

/// HPWL recomputed only for nets touching the named component.
#[pyfunction]
fn hpwl_incremental(design_json: &str, moved_ref_des: &str) -> PyResult<f64> {
    let d = deserialize_design(design_json)?;
    Ok(geometry::hpwl_incremental(&d, moved_ref_des))
}

/// Exact telescoping partial-HPWL delta for placing `active_comp_idx`.
#[pyfunction]
fn hpwl_partial_delta(design_json: &str, active_comp_idx: usize) -> PyResult<f64> {
    let d = deserialize_design(design_json)?;
    Ok(geometry::hpwl_partial_delta(&d, active_comp_idx))
}

/// Clearance cost — sum of same-side pairwise courtyard overlaps after expansion.
#[pyfunction]
fn clearance_cost(design_json: &str, min_spacing: f64) -> PyResult<f64> {
    let d = deserialize_design(design_json)?;
    Ok(geometry::clearance_cost(&d, min_spacing))
}

/// Pad-hull overlap cost — sum of same-side pairwise pad-hull AABB overlaps.
#[pyfunction]
fn pad_overlap_cost(design_json: &str, min_spacing: f64) -> PyResult<f64> {
    let d = deserialize_design(design_json)?;
    Ok(geometry::pad_overlap_cost(&d, min_spacing))
}

fn deserialize_design(json: &str) -> PyResult<ir::PcbDesign> {
    serde_json::from_str(json)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("deserialize: {e}")))
}

#[pymodule]
fn pcb_parser(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(load_kicad_pcb, m)?)?;
    m.add_function(wrap_pyfunction!(hpwl, m)?)?;
    m.add_function(wrap_pyfunction!(hpwl_incremental, m)?)?;
    m.add_function(wrap_pyfunction!(hpwl_partial_delta, m)?)?;
    m.add_function(wrap_pyfunction!(clearance_cost, m)?)?;
    m.add_function(wrap_pyfunction!(pad_overlap_cost, m)?)?;
    Ok(())
}
