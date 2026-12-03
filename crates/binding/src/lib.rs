//! The Python module `openmobinet._core`: the core's functions behind Python names, nothing but
//! argument conversion. For now one function, `version()`.

use pyo3::prelude::*;

/// The package's version as Python's packaging writes it (PEP 440), which is the version the
/// wheel carries: the workspace's version, a development release `X.Y.Z-dev` written
/// `X.Y.Z.dev0`.
#[pyfunction]
fn version() -> String {
    let cargo = openmobinet_core::version();
    match cargo.strip_suffix("-dev") {
        Some(release) => format!("{release}.dev0"),
        None => cargo.to_owned(),
    }
}

/// The compiled part of openmobinet.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
