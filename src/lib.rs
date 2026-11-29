use pyo3::prelude::*;

pub mod types;

/// Smoke-test entrypoint: confirms the module builds and imports from Python.
#[pyfunction]
fn ping() -> PyResult<String> {
    Ok("sim_core alive".to_string())
}

#[pymodule]
fn sim_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    Ok(())
}
